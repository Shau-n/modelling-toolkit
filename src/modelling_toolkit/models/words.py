"""What each word of free text says about the target, for features such as ``words of notes``.

A penalised regression gives every common word an effect, and the feature is their sum for the words
that a row has. Rare words are left out, so names and numbers of single people are not saved.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.data.clean import as_text, tidy_values
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.models.ridge import one_blas_thread

LEAST_ROWS = 20  # with a word, for it to have an effect
MOST_WORDS = 1000
_ROWS_FOR_EACH = 5  # at least this many rows for every word, so fewer words with little data
PRIOR_SD = 0.2  # how far an effect may be from none, as a share of the target or in log odds
MOST_ROWS = 100_000  # more are slow and change little
_WORD = r"[\p{L}\p{N}]+"
_TYPICAL_WORDS = 3  # shorter text is more likely a name or a code
_AUTOMATIC = ("key", "text")  # reasons to leave a column out that say nothing against its words
_SAVED = ("a different value on every row", "text that rarely repeats")  # those in a decisions file


def find_text(data: Dataset, frame: pl.DataFrame, params: dict[str, Any]) -> list[str]:
    """Columns left out only because their text rarely repeats, whose words may still be used."""
    only, without = (
        [names] if isinstance(names, str) else names
        for names in (params.get("only"), params.get("without") or [])
    )
    found = []
    for name, reason in data.roles.excluded.items():
        automatic = reason.kind in _AUTOMATIC or (
            reason.kind == "saved" and reason.reason.startswith(_SAVED)
        )
        if not automatic or name in without or only is not None:
            continue
        if frame.schema[name] not in (pl.String, pl.Categorical):
            continue
        sizes = read_text(frame.head(MOST_ROWS), name).drop_nulls().str.extract_all(_WORD)
        if (sizes.list.unique().list.len().median() or 0) >= _TYPICAL_WORDS:
            found.append(name)
    return found


def learn_words(
    text: pl.Series, target: np.ndarray, weight: np.ndarray, objective: Objective
) -> dict[str, float]:
    """The effect of each common word, before the link. Empty if there is nothing to learn."""
    if len(text) > MOST_ROWS:
        some = np.sort(np.random.default_rng(0).choice(len(text), MOST_ROWS, replace=False))
        text, target, weight = text.gather(some), target[some], weight[some]
    found = _words_by_row(text)
    counts = (
        found.group_by("word").len()
        .filter(pl.col("len").is_between(LEAST_ROWS, len(text) - LEAST_ROWS))
        .sort(["len", "word"], descending=[True, False])
        .head(min(MOST_WORDS, len(text) // _ROWS_FOR_EACH))
    )  # fmt: skip
    if counts.is_empty() or target.min() == target.max():
        return {}
    words = counts["word"].to_list()
    places = pl.DataFrame({"word": words, "place": range(len(words))})
    found = found.join(places, on="word")
    effects = _fit(
        found["row"].to_numpy(), found["place"].to_numpy(), (len(text), len(words)),
        target, weight, objective,
    )  # fmt: skip
    return dict(zip(words, effects.tolist(), strict=True))


def add_up(text: pl.Series, effects: dict[str, float]) -> np.ndarray:
    """The total effect of the words in each row, with NaN where there is no text."""
    empty = text.is_null().to_numpy()
    if not effects:
        return np.where(empty, np.nan, 0.0)
    table = pl.DataFrame({"word": list(effects), "effect": list(effects.values())})
    # In a fixed order, because the last digits of a sum depend on it
    found = _words_by_row(text).join(table, on="word").sort("row", "word")
    total = np.bincount(found["row"].to_numpy(), found["effect"].to_numpy(), len(text))
    return np.where(empty, np.nan, total)


def read_text(frame: pl.DataFrame, name: str) -> pl.Series:
    if name not in frame.columns:
        return pl.Series(name, [None] * frame.height, dtype=pl.String)
    return as_text(tidy_values(frame.select(name))[name])


def _words_by_row(text: pl.Series) -> pl.DataFrame:
    """A row for each different word in each text, in lower case."""
    return (
        pl.DataFrame({"word": text})
        .with_row_index("row")
        .with_columns(pl.col("word").str.to_lowercase().str.extract_all(_WORD).list.unique())
        .explode("word")
        .drop_nulls("word")
    )


def _fit(
    rows: np.ndarray,
    places: np.ndarray,
    shape: tuple[int, int],
    target: np.ndarray,
    weight: np.ndarray,
    objective: Objective,
) -> np.ndarray:
    import glum
    from scipy.sparse import csc_matrix

    if objective.name != "poisson":  # as in FitModel, only the size of a count's weight matters
        weight = weight / weight.mean()
    mean = float(np.average(target, weights=weight))
    scale = 1.0
    if objective.name == "gaussian":
        scale = float(np.sqrt(np.average((target - mean) ** 2, weights=weight)))
        target, mean = (target - mean) / scale, 0.0
    elif objective.name in ("gamma", "tweedie"):
        target, mean = target / mean, 1.0
    squares = weight * (target - mean) ** 2 / objective.variance(np.full(len(target), mean))
    dispersion = float(squares.mean())
    family = {
        "gaussian": "normal", "poisson": "poisson", "gamma": "gamma", "binary": "binomial",
        "tweedie": glum.TweedieDistribution(objective.power or 1.5),
    }[objective.name]  # fmt: skip
    has = csc_matrix((np.ones(len(rows)), (rows, places)), shape=shape)
    model = glum.GeneralizedLinearRegressor(
        family=family,
        link={"gaussian": "identity", "binary": "logit"}.get(objective.name, "log"),
        alpha=dispersion / (PRIOR_SD**2 * weight.sum()),
        l1_ratio=0,
    )
    with one_blas_thread():
        model.fit(has, target, sample_weight=weight)
    return model.coef_ * scale


def describe_words(added: list[dict[str, Any]], kind: str) -> pl.DataFrame:
    """Every word with its effect, largest first."""
    rows = [
        (item["columns"][0], word, effect)
        for item in added
        if item["kind"] == kind
        for word, effect in item["learned"]["words"].items()
    ]
    schema = {"column": pl.String, "word": pl.String, "effect": pl.Float64}
    table = pl.DataFrame(rows, schema, orient="row")
    return table.sort(pl.col("effect").abs(), "word", descending=[True, False])
