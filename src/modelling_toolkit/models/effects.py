"""What each feature does to a model's predictions, as tables for ``plots.py``.

Models made of factors, such as a GLM, hold their own effects, which are read here from their saved
state. For any other engine, accumulated local effects are worked out from its predictions.

Effects are multipliers of the prediction, or of the odds for a yes or no. They are amounts to add,
in units of the target, if the target can be negative.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from modelling_toolkit.charts.words import number
from modelling_toolkit.core.cache import read_frame, run_stage
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.data.clean import as_text, tidy_values
from modelling_toolkit.models.corrections import separate_pairs
from modelling_toolkit.models.encoding import Encoding, Inputs, as_float, encode
from modelling_toolkit.models.engines import find_engine
from modelling_toolkit.models.features import Feature, add_features
from modelling_toolkit.models.interactions import MISSING, OTHER, interaction_effect, label
from modelling_toolkit.models.parts import part_shares
from modelling_toolkit.models.spatial import leave_out, surface_effect
from modelling_toolkit.models.tails import tail_parts

if TYPE_CHECKING:
    from modelling_toolkit.models.model import Model

CODE = ("core", "data", "models", "transforms")
FACTORS = ("glm", "gam", "ebm", "iblm")  # engines that add up one effect for each feature
AVERAGE = "the average"
# Accumulated local effects follow the predictions between these quantiles. The extra ones are for
# thin ends, such as the youngest drivers.
QUANTILES = np.unique([*np.linspace(0, 1, 41), 0.002, 0.005, 0.01, 0.99, 0.995, 0.998])
MOST_GROUPS = 30
_PREDICTIONS = 400_000  # for each feature, or this many for each row that a slow engine checks:
_PREDICTIONS_PER_CHECKED_ROW = 2
_MOST_ROWS = 1000  # between two quantiles, or in a group. More hardly change the average
_MOST_PLACES = 10  # along each side of a pair, before neighbouring numbers are put together
_MOST_LEVELS = 20

_Curve = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]


@dataclass(frozen=True)
class FeatureEffect:
    """What one feature does.

    table: one row for each point of a curve or each group, with "(missing)" last. It has ``level``,
        ``exposure_share``, ``effect`` and, if the engine has a range, ``low`` and ``high``.
    compared: what an effect of 1, or an amount of 0, stands for.
    partners: features whose pairs with this one change the prediction further.
    worked_out: whether it comes from predictions, and not from the model itself.
    places: where the points are, for a curve. None for groups.
    edges: the ends of the stretch around each point that its exposure lies in.
    curve: the effect, low and high at any values, to draw between the points.
    """

    feature: str
    table: pl.DataFrame
    compared: str = AVERAGE
    partners: tuple[str, ...] = ()
    worked_out: bool = False
    places: np.ndarray | None = None
    edges: np.ndarray | None = None
    curve: _Curve | None = None

    @property
    def has_range(self) -> bool:
        return "low" in self.table.columns


@dataclass(frozen=True)
class PairEffect:
    """The extra effect of each combination of two features, on top of each one alone."""

    first: str
    second: str
    first_levels: list[str]
    second_levels: list[str]
    effects: np.ndarray  # NaN where there were no rows
    share: np.ndarray  # of exposure
    explained: tuple[float, float, float] | None  # of deviance on unseen rows, and its 95% range


# --- Models made of factors -----------------------------------------------------------------------


class Factors:
    """The saved effects of a model that adds up one for each feature.

    Engines keep them on the scale of the link, and in units of ``scale`` for an amount.
    """

    def __init__(self, model: Model) -> None:
        if model.engine not in FACTORS:
            raise ValueError(f"{model.engine} is not made of factors.")
        if model.objective.link != model.objective.effect_link:
            raise ValueError(
                f"With link={model.objective.link!r}, the effect of a feature depends on the "
                "others, so there is no one relativity. For the average effect, pass data, as in "
                "model.plot_effect(feature, train)."
            )
        self.model = model
        self.pairs, state = separate_pairs(model._state)
        self.trees = b""
        if model.engine == "iblm":
            state, self.trees = state.split(b"\n", 1)
        self.saved = json.loads(state)
        self.pairs = [*self.saved.get("interactions", []), *self.pairs]
        self.surface = model.meta.get("spatial")
        # A surface takes the coordinates away from the engine.
        self.encoding = model.encoding
        if self.surface:
            nothing = Inputs(dict.fromkeys(model.encoding.numeric), {}, 0)
            self.encoding = leave_out(self.surface["columns"], nothing, model.encoding)[1]

    def of(self, name: str, values: np.ndarray) -> np.ndarray:
        """The effect of a feature by itself at some values, or codes for a category."""
        if self.model.engine == "ebm":
            place = self.encoding.features.index(name)
            for term in self.saved["terms"]:
                if term["features"] == [place]:
                    return self._scores(term, {place: values})
            return np.zeros(len(values))
        if name in self.saved["categorical"]:
            return np.array(self.saved["categorical"][name])[values]
        found = self.saved["numeric"][name]
        known = ~np.isnan(values)
        effect = np.full(len(values), found["unknown"], dtype=float)
        if self.model.engine == "gam":
            effect[known] = _spline(found)(np.array(found["effects"]), values[known])
        else:
            effect[known] = np.interp(values[known], found["knots"], found["effects"])
        return effect

    def of_rows(self, frame: pl.DataFrame) -> tuple[float, dict[str, np.ndarray]]:
        """What every row's prediction is made of: a starting point, then each part's effect.

        They add up to the prediction on the scale of the link.
        """
        model = self.model
        added = [Feature.from_dict(item) for item in model.meta.get("added", [])]
        whole = encode(add_features(frame, added), model.encoding)[0]
        inputs, encoding = whole, model.encoding
        if self.surface:
            inputs, encoding = leave_out(self.surface["columns"], whole, model.encoding)
        columns = {**inputs.numeric, **inputs.codes}
        parts = {name: self.of(name, columns[name]) for name in encoding.features}
        start = float(self.saved["intercept"])
        if self.trees:
            from modelling_toolkit.models.engines.iblm import _corrections

            corrections = _corrections(self.trees, inputs, encoding, by_feature=True)
            for i, name in enumerate(encoding.features):
                parts[name] = parts[name] + corrections[:, i]
            start += float(corrections[0, -1])
        for pair in self.pairs:
            names = label(pair["axes"][0][0], pair["axes"][1][0])
            parts[names] = interaction_effect(pair, inputs)
        if model.engine == "ebm":
            values = dict(enumerate(columns[name] for name in encoding.features))
            for term in self.saved["terms"]:
                if len(term["features"]) > 1:
                    names = label(*(encoding.features[i] for i in term["features"]))
                    parts[names] = self._scores(term, values)
        if self.surface:
            parts[" and ".join(self.surface["columns"])] = surface_effect(
                self.surface, whole.numeric
            )
            start += self.surface["level"]
        if tails := model.meta.get("tails"):
            parts |= tail_parts(tails, whole)
            start += tails["level"]
        for name in encoding.features:  # start from the average, not from each feature's base
            average = self._average(name)
            parts[name] = parts[name] - average
            start += average
        factor = model.meta["scale"] * model.meta["balance"]
        if model.objective.effect_link == "identity":
            return start * factor, {name: part * factor for name, part in parts.items()}
        return start + (np.log(factor) if model.objective.effect_link == "log" else 0.0), parts

    def rows(self, name: str) -> pl.DataFrame:
        """The feature's rows of ``terms``, with ``coefficient`` in units of the target."""
        table = self.model.terms.filter(pl.col("feature") == name)
        amounts = {"coefficient", "std_error", "glm_coefficient", "varies_from", "varies_to"}
        if self.model.objective.effect_link != "identity":
            amounts = set()
        return table.with_columns(pl.col(sorted(amounts & set(table.columns))) * self._unit)

    @property
    def _unit(self) -> float:
        """What turns the coefficients in ``terms`` into units of the target.

        Models saved by some versions have them in units of ``scale``, so compare the two.
        """
        if self.model.objective.effect_link != "identity":
            return 1.0
        column = "glm_coefficient" if self.model.engine == "iblm" else "coefficient"
        for name in self.encoding.features:
            table = self.model.terms.filter(pl.col("feature") == name)
            listed = table.filter(pl.col("level") != MISSING)[column].to_numpy()
            if len(listed) and np.abs(listed).max() > 0:
                row = int(np.abs(listed).argmax())
                return self.model.meta["scale"] * self._saved_at(name, row) / listed[row]
        return 1.0

    def _saved_at(self, name: str, row: int) -> float:
        if self.model.engine == "ebm":
            place = self.encoding.features.index(name)
            (term,) = (t for t in self.saved["terms"] if t["features"] == [place])
            return term["scores"][row + 1]  # the first is for gaps
        if name in self.saved["numeric"]:
            return self.saved["numeric"][name]["effects"][row]
        return self.saved["categorical"][name][row]

    def _average(self, name: str) -> float:
        column = "glm_coefficient" if self.model.engine == "iblm" else "coefficient"
        table = self.rows(name)
        average = float((table[column] * table["exposure_share"]).sum())
        return average / (self.model.meta["scale"] if self._adds else 1.0)

    @property
    def _adds(self) -> bool:
        return self.model.objective.effect_link == "identity"

    def _scores(self, term: dict[str, Any], columns: dict[int, np.ndarray]) -> np.ndarray:
        from modelling_toolkit.models.engines.ebm import _scores

        return _scores(term, columns)


def _spline(found: dict[str, Any]):
    from modelling_toolkit.models.engines.gam import _Curve as Spline

    return Spline(found["knots"], found["log"])


def own_effect(model: Model, feature: str) -> FeatureEffect:
    """A feature's effect as the model states it, for engines in ``FACTORS``."""
    if model.engine not in FACTORS:
        raise ValueError(
            f"{model.engine} has no relativities of its own, so its effects are worked out from "
            f"data. Pass some, as in model.plot_effect({feature!r}, train)."
        )
    factors = Factors(model)
    if feature not in factors.encoding.features:
        raise ValueError(
            f"{feature} is part of the model's surface over the map, so it has no curve of its "
            "own. See model.place_effect."
        )
    to_effect = _to_effect(model)
    rows = factors.rows(feature)
    ranged = "std_error" in rows.columns and rows["std_error"].null_count() == 0
    margin = 1.96 * pl.col("std_error") if ranged else None
    columns = {"effect": pl.col("coefficient")}
    if ranged:
        columns |= {"low": columns["effect"] - margin, "high": columns["effect"] + margin}
    table = rows.select("level", "exposure_share", **columns).with_columns(
        pl.col(list(columns)).map_batches(to_effect, pl.Float64)
    )
    compared = AVERAGE
    if "is_base" in rows.columns:
        compared = f"{feature} {rows.filter('is_base')['level'][0]}"
    partners = tuple(
        second if first == feature else first
        for first, second in pairs_of(model) if feature in (first, second)
    )  # fmt: skip
    if feature not in model.encoding.numeric:
        return FeatureEffect(feature, _missing_last(table), compared, partners)

    learned = model.encoding.numeric[feature]
    if model.engine == "ebm":
        place = factors.encoding.features.index(feature)
        (cuts,) = (t["axes"][0]["cuts"] for t in factors.saved["terms"] if t["features"] == [place])
        edges = np.maximum.accumulate([learned["low"], *cuts, max(learned["high"], *cuts)])
        places = (edges[1:] + edges[:-1]) / 2
    else:
        places = np.array(factors.saved["numeric"][feature]["knots"], dtype=float)
        edges = _around(places, learned)
    if _is_flag(places, learned):
        table = table.with_columns(level=pl.Series(["0", "1", *table["level"][2:]]))
        return FeatureEffect(feature, _missing_last(table), compared, partners)

    def curve(values: np.ndarray):
        factor = model.meta["scale"] if factors._adds else 1.0
        effect = factors.of(feature, values) * factor
        if not ranged:
            return to_effect(effect), None, None
        # The error is known at the points, and is close to a straight line between them.
        spline = _spline(factors.saved["numeric"][feature])
        errors = rows["std_error"].to_numpy()[: len(places)]
        margin = 1.96 * np.interp(spline._scaled(values), spline._scaled(places), errors)
        return to_effect(effect), to_effect(effect - margin), to_effect(effect + margin)

    return FeatureEffect(feature, table, compared, partners, False, places, edges, curve)


def _is_flag(places: np.ndarray, learned: dict[str, Any]) -> bool:
    """Whether a number is only ever 0 or 1, as far as the model can tell."""
    return len(places) == 2 and (learned.get("low"), learned.get("high")) == (0, 1)


def _around(places: np.ndarray, learned: dict[str, Any]) -> np.ndarray:
    """The ends of the stretch that is nearest to each point."""
    low, high = learned.get("low"), learned.get("high")
    low = places[0] if low is None else min(low, places[0])
    high = places[-1] if high is None else max(high, places[-1])
    return np.array([low, *(places[1:] + places[:-1]) / 2, high], dtype=float)


def _to_effect(model: Model) -> Callable[[Any], np.ndarray]:
    adds = model.objective.effect_link == "identity"
    return (lambda v: np.asarray(v, dtype=float)) if adds else (lambda v: np.exp(np.asarray(v)))


def _missing_last(table: pl.DataFrame) -> pl.DataFrame:
    return pl.concat([table.filter(pl.col("level") != MISSING),
                      table.filter(pl.col("level") == MISSING)])  # fmt: skip


# --- Any engine -----------------------------------------------------------------------------------


def local_effect(
    model: Model, feature: str, data: Dataset | pl.DataFrame, wanted: Sequence[str] = ()
) -> FeatureEffect:
    """Accumulated local effects (Apley and Zhu, 2020) of a feature on any engine's predictions.

    Each row's prediction is compared at the two ends of its own small stretch of the feature, and
    the average changes are added up. Nothing is predicted far from where rows are, unlike partial
    dependence, which would ask about 18-year-olds with a long record of no claims.

    Groups have no order to add up in. Every two are compared on the rows of those two only, and the
    effects are those that agree best with all of the comparisons.

    ``wanted`` names groups to keep, however small.
    """
    frame = data.frame if isinstance(data, Dataset) else data
    if feature not in frame.columns:
        added = feature in model.added_features
        hint = " It is made from other columns, so plot one of those." if added else ""
        raise ValueError(f"The data has no {feature} column.{hint}")

    def compute() -> tuple[pl.DataFrame, dict[str, Any]]:
        weight = np.ones(frame.height)
        if model.exposure is not None and model.exposure in frame.columns:
            weight = frame[model.exposure].cast(pl.Float64, strict=False).fill_null(0).to_numpy()
            weight = np.where(np.isfinite(weight), np.maximum(weight, 0), 0)
        used = frame.filter(weight > 0)
        if used.is_empty():
            raise ValueError("There are no rows with a positive exposure.")
        steps = _along if feature in model.encoding.numeric else _between_groups
        return steps(model, feature, used, weight[weight > 0], wanted), {}

    if isinstance(data, Dataset):
        wrapper = find_engine(model.engine)
        inputs = [model.fingerprint, data.fingerprint, feature, sorted(wanted), wrapper.source]
        artefact = run_stage("effect", inputs, compute, code=CODE, libraries=wrapper.depends_on)
        table = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
    else:
        table, _ = compute()
    if "place" not in table.columns:
        return FeatureEffect(feature, table, worked_out=True)
    known = table.filter(pl.col("place").is_not_null())
    places, effects = known["place"].to_numpy(), known["effect"].to_numpy()
    adds = model.objective.effect_link == "identity"
    table = table.drop("place")
    learned = {"low": places[0], "high": places[-1]}
    if _is_flag(places, learned):
        return FeatureEffect(feature, table, worked_out=True)

    def curve(values: np.ndarray):
        heights = np.interp(values, places, effects if adds else np.log(effects))
        return _to_effect(model)(heights), None, None

    edges = _around(places, learned)
    return FeatureEffect(feature, table, AVERAGE, (), True, places, edges, curve)


def _along(
    model: Model, feature: str, frame: pl.DataFrame, weight: np.ndarray, _: Sequence[str]
) -> pl.DataFrame:
    column = frame[feature]
    values = as_float(tidy_values(frame.select(feature))[feature]).to_numpy().astype(float)
    known = np.flatnonzero(np.isfinite(values))
    gaps = np.flatnonzero(~np.isfinite(values))
    if not len(known):
        raise ValueError(f"{feature} has no numbers in the data.")
    # Points are values from the data, so that whole numbers and dates stay as they are.
    order = known[np.argsort(values[known], kind="stable")]
    picked = order[np.unique(np.round(QUANTILES * (len(order) - 1)).astype(int))]
    places, first = np.unique(values[picked], return_index=True)
    picked = picked[first]
    effects = np.zeros(len(places))
    if len(places) > 1:
        stretch = np.clip(np.searchsorted(places, values[known]), 1, len(places) - 1) - 1
        rows = _some(stretch, _most(model, 2 * (len(places) - 1)))
        stretch, rows = stretch[rows], known[rows]
        ends = [_link(model, frame[rows], column[picked[stretch + side]]) for side in (0, 1)]
        size = len(places) - 1
        total = np.bincount(stretch, weight[rows], size)
        change = np.bincount(stretch, weight[rows] * (ends[1] - ends[0]), size)
        effects[1:] = np.cumsum(change / np.maximum(total, 1e-300))
    nearest = np.searchsorted((places[1:] + places[:-1]) / 2, values[known])
    share = np.bincount(nearest, weight[known], len(places)) / weight.sum()
    count = np.bincount(nearest, minlength=len(places))
    levels, places = [f"{place:g}" for place in places], places.tolist()
    if len(gaps):
        # The effect of a missing value against the middle value, on the rows with one missing, as
        # in the GLM
        rows = gaps[_some(np.zeros(len(gaps), int), _most(model, 2))]
        middle = order[len(order) // 2]
        change = _link(model, frame[rows], column[rows])
        change = change - _link(model, frame[rows], column[np.full(len(rows), middle)])
        at_middle = np.interp(values[middle], places, effects)
        effects = np.append(effects, at_middle + np.average(change, weights=weight[rows]))
        share, count = np.append(share, weight[gaps].sum() / weight.sum()), [*count, len(gaps)]
        levels, places = [*levels, MISSING], [*places, None]
    return _tabulate(model, levels, share, count, effects, place=places)


def _between_groups(
    model: Model, feature: str, frame: pl.DataFrame, weight: np.ndarray, wanted: Sequence[str]
) -> pl.DataFrame:
    text = as_text(tidy_values(frame.select(feature))[feature]).fill_null(MISSING)
    sizes = (
        pl.DataFrame({"level": text, "weight": weight, "row": np.arange(len(text))})
        .group_by("level")
        .agg(pl.col("weight").sum(), pl.len(), pl.col("row").first())
        .sort(["weight", "level"], descending=[True, False])
    )
    named = sizes.slice(MOST_GROUPS).filter(pl.col("level").is_in(list(wanted)))
    kept = pl.concat([sizes.head(MOST_GROUPS), named])
    levels, count = kept["level"].to_list(), kept.height
    group = text.replace_strict(levels, range(count), default=-1, return_dtype=pl.Int64).to_numpy()
    inside = np.flatnonzero(group >= 0)
    rows = inside[_some(group[inside], _most(model, count * count))]
    group, share = group[rows], weight[rows]
    # The prediction of every row as if it were in each group
    ends = np.column_stack([
        _link(model, frame[rows], frame[feature][np.full(len(rows), row)]) for row in kept["row"]
    ])  # fmt: skip
    ends -= ends[np.arange(len(rows)), group][:, None]
    total = np.bincount(group, share, count)
    change = np.column_stack([np.bincount(group, share * end, count) for end in ends.T])
    change /= total[:, None]
    size = kept["weight"].to_numpy()
    both = size[:, None] + size
    gap = (size[:, None] * change - size * change.T) / both  # from the row's group to the column's
    trust = size[:, None] * size / both
    np.fill_diagonal(trust, 0)
    effects = np.linalg.lstsq(np.diag(trust.sum(1)) - trust, -(trust * gap).sum(1), rcond=None)[0]
    table = _tabulate(model, levels, size / weight.sum(), kept["len"], effects)
    return _missing_last(table)


def _tabulate(
    model: Model, levels: list[str], share: Any, rows: Any, effects: np.ndarray, **extra: Any
) -> pl.DataFrame:
    average = np.average(effects, weights=share)
    return pl.DataFrame({
        "level": levels, "rows": np.asarray(rows, dtype=np.int64), "exposure_share": share,
        "effect": _to_effect(model)(effects - average), **extra,
    })  # fmt: skip


def _most(model: Model, predictions: int) -> int:
    """How many rows of each stretch or group to predict, given the predictions for one of each."""
    engines = [part.engine for part in (model.parts if model.meta.get("multiplied") else [model])]
    checked = [rows for rows in (find_engine(name).checked_rows for name in engines) if rows]
    limit = min(checked) * _PREDICTIONS_PER_CHECKED_ROW if checked else _PREDICTIONS
    return int(np.clip(limit // max(predictions, 1), 10, _MOST_ROWS))


def _some(part: np.ndarray, most: int) -> np.ndarray:
    """Up to ``most`` rows of each part, at random but the same every time."""
    mixed = np.random.default_rng(0).permutation(len(part))
    mixed = mixed[np.argsort(part[mixed], kind="stable")]
    sorted_part = part[mixed]
    place = np.arange(len(part)) - np.searchsorted(sorted_part, sorted_part)
    return np.sort(mixed[place < most])


def _link(model: Model, rows: pl.DataFrame, values: pl.Series) -> np.ndarray:
    """Predictions on the scale of the link, or in units of the target if effects add up, with one
    column changed."""
    expected, _ = model.score(rows.with_columns(values), per_unit=True)
    objective = model.objective
    if objective.link != objective.effect_link:
        objective = objective.with_link(None)
    return objective.link_of(expected.to_numpy())


# --- Pairs ----------------------------------------------------------------------------------------


def pairs_of(model: Model) -> list[tuple[str, str]]:
    """The pairs of features that the model uses together, strongest first."""
    found = model.interactions.sort("explained", descending=True, nulls_last=True)
    if model.engine == "ebm":  # it says how strong each pair is among its terms
        strength = dict(model.terms.select("feature", "importance").iter_rows())
        pairs = found.select("first", "second").rows()
        return sorted(pairs, key=lambda pair: -strength.get(" & ".join(pair), 0))
    return found.select("first", "second").rows()


def pair_effect(model: Model, first: str | None = None, second: str | None = None) -> PairEffect:
    """The extra effect of two features together. Neighbouring values share a cell if many.

    With one name or none, it is the strongest pair with that feature, or of all.
    """
    pairs, wanted = pairs_of(model), {first, second} - {None}
    if not pairs:
        raise ValueError(
            f"This {model.engine} model has no pairs of features. Add ' + interactions' to look "
            "for some, or name them with params={'interactions': [(first, second)]}."
        )
    for name in wanted:
        check_feature(model, name)
    found = next((pair for pair in pairs if wanted <= set(pair)), None)
    if found is None:
        listed = ", ".join(label(*pair) for pair in pairs)
        raise ValueError(f"The model does not use {' × '.join(sorted(wanted))}. It has {listed}.")
    if first is None or second is None:
        first, second = found
    factor = model.meta["scale"] if model.objective.effect_link == "identity" else 1.0
    if model.engine == "ebm":
        sides, effects, share = _ebm_pair(Factors(model), first, second)
    else:
        saved = Factors(model).pairs if model.engine in FACTORS else separate_pairs(model._state)[0]
        (pair,) = (p for p in saved if {p["axes"][0][0], p["axes"][1][0]} == {first, second})
        (one, rows, _), (two, columns, _) = pair["axes"]
        listed = model.terms.filter(pl.col("feature") == label(one, two))
        known = dict(listed.select("level", "exposure_share").iter_rows())
        effects = np.array(pair["effects"], dtype=float)
        share = np.array([[known.get(label(a, b), 0.0) for b in columns] for a in rows])
        sides = [rows, columns]
        if one != first:
            sides, effects, share = [columns, rows], effects.T, share.T
    effects = np.where(share > 0, effects * factor, np.nan)
    row = model.interactions.filter(
        pl.col("first").is_in([first, second]) & pl.col("second").is_in([first, second])
    )
    explained = row.select("explained", "low", "high").row(0)
    return PairEffect(
        first, second, *sides, _to_effect(model)(effects), share,
        None if explained[0] is None else explained,
    )  # fmt: skip


def _ebm_pair(
    factors: Factors, first: str, second: str
) -> tuple[list[list[str]], np.ndarray, np.ndarray]:
    features = factors.encoding.features
    wanted = [features.index(first), features.index(second)]
    (term,) = (t for t in factors.saved["terms"] if sorted(t["features"]) == sorted(wanted))
    effects, weights = np.array(term["scores"]), np.array(term["weights"])
    axes = term["axes"]
    if term["features"] != wanted:
        effects, weights, axes = effects.T, weights.T, axes[::-1]
    share = weights / weights.sum()
    sides = []
    for name, axis in zip((first, second), axes, strict=True):
        names, places = _merge(factors.encoding, name, axis, share.sum(1))
        joined = np.zeros((len(names), share.shape[1]))
        total = joined.copy()
        kept = places >= 0
        np.add.at(joined, places[kept], share[kept])
        np.add.at(total, places[kept], (share * effects)[kept])
        # Transposed each time, so that the second pass handles the other side
        share = joined.T
        effects = np.divide(total, joined, out=np.zeros_like(total), where=joined > 0).T
        sides.append(names)
    return sides, effects, share


def _merge(
    encoding: Encoding, name: str, axis: dict[str, Any], share: np.ndarray
) -> tuple[list[str], np.ndarray]:
    """Names for up to ``_MOST_PLACES`` or so places along one side, and the place of each bin."""
    places = np.full(len(share), -1)
    if "cuts" in axis:
        learned, count = encoding.numeric[name], len(axis["cuts"]) + 1
        edges = [learned["low"], *axis["cuts"], learned["high"]]
        inside = share[1 : count + 1]
        middle = (np.cumsum(inside) - inside / 2) / max(inside.sum(), 1e-300)
        band = np.arange(count)
        if count > _MOST_PLACES:
            band = np.unique(np.floor(middle * _MOST_PLACES), return_inverse=True)[1]
        places[1 : count + 1] = band
        ends = [np.flatnonzero(band == b)[[0, -1]] for b in range(band.max() + 1)]
        names = [f"{edges[low]:g} to {edges[high + 1]:g}" for low, high in ends]
    else:
        levels = encoding.categorical[name]["levels"]
        bins = sorted(axis["bins"].items(), key=lambda item: -share[item[1]])
        names = [levels[int(code)] for code, _ in bins[:_MOST_LEVELS]]
        for i, (_, place) in enumerate(bins):
            places[place] = min(i, _MOST_LEVELS)
        if len(bins) > _MOST_LEVELS:
            names.append(OTHER)
    if share[0] > 0:
        places[0] = len(names)
        names.append(MISSING)
    return names, places


# --- Summaries of a whole model -------------------------------------------------------------------


def importance(model: Model) -> tuple[pl.DataFrame, list[str]]:
    """Each feature's share of what the model does, and any parts that have no such share.

    Models made of factors are measured by the average size of each effect, so that they can be
    compared with one another. For the rest it is the engine's own measure.
    """
    if parts := model.parts:
        return _importance_of_parts(model, parts)
    terms = model.terms
    if model.objective.name == "quantile":
        columns = [name for name in terms.columns if name != "feature"]
        table = terms.with_columns(importance=pl.mean_horizontal(columns))
        return table.sort("importance", descending=True), []
    if "importance" not in terms.columns and "coefficient" not in terms.columns:
        raise ValueError(f"The {model.engine} model does not say how much each feature matters.")
    if model.engine not in FACTORS:
        known = pl.col("importance").is_not_null()
        table = terms.filter(known).select("feature", "importance")
        left_out = terms.filter(~known)["feature"].unique(maintain_order=True).to_list()
        return table.sort("importance", descending=True, maintain_order=True), left_out
    share, effect = pl.col("exposure_share"), pl.col("coefficient")
    average = (share * effect).sum() / share.sum()
    table = (
        terms.filter(effect.is_not_null())
        .group_by("feature", maintain_order=True)
        .agg(size=(share * (effect - average).abs()).sum())
    )
    if model.engine == "ebm":  # the effects of its pairs are not in ``terms``, but their size is
        table = _with_ebm_pairs(terms, table)
    total = table["size"].sum() or 1.0
    table = table.select("feature", importance=pl.col("size") / total)
    return table.sort("importance", descending=True, maintain_order=True), []


def _importance_of_parts(model: Model, parts: list[Model]) -> tuple[pl.DataFrame, list[str]]:
    """The importance in each part, weighted by how much of the prediction comes from it."""
    tables, left_out = [], []
    for part, share in zip(parts, part_shares(model), strict=True):
        if part.engine == "mean":
            continue  # it has no features
        table, others = importance(part)
        tables.append(table.with_columns(pl.col("importance") * share))
        left_out += others
    if not tables:
        raise ValueError(f"The {model.engine} model does not say how much each feature matters.")
    table = pl.concat(tables).group_by("feature", maintain_order=True).agg(pl.sum("importance"))
    table = table.with_columns(pl.col("importance") / (table["importance"].sum() or 1.0))
    table = table.sort("importance", descending=True, maintain_order=True)
    return table, list(dict.fromkeys(left_out))


def _with_ebm_pairs(terms: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    listed = terms.group_by("feature", maintain_order=True).agg(
        pl.col("importance").first(), alone=pl.col("coefficient").is_not_null().any()
    )
    alone = listed.filter("alone", pl.col("importance").is_not_null())
    both = table.join(alone, on="feature")
    ratio = both["size"].sum() / (both["importance"].sum() or 1.0)
    pairs = listed.filter(~pl.col("alone")).select(
        pl.col("feature").str.replace(" & ", " × ", literal=True),
        size=pl.col("importance") * ratio,
    )
    return pl.concat([table, pairs])


def corrections(model: Model, feature: str | None = None) -> tuple[str, pl.DataFrame, float]:
    """The GLM's effect of a feature, and after XGBoost's correction, for each level.

    Without a feature, it is the one that is corrected most. Also returns its share of the whole
    correction.
    """
    if model.engine != "iblm":
        raise ValueError('Only an "iblm" model has a GLM and corrections to it.')
    if feature is not None:
        check_feature(model, feature)
    size = model.terms.filter(pl.col("importance").is_not_null()).group_by(
        "feature", maintain_order=True
    ).agg(pl.col("importance").sum())  # fmt: skip
    if feature is None:
        feature = size.sort("importance", descending=True, maintain_order=True)["feature"][0]
    rows, to_effect = Factors(model).rows(feature), _to_effect(model)
    varies = [pl.col("varies_from"), pl.col("varies_to")]
    if model.objective.effect_link != "identity":
        varies = [column.log() for column in varies]
    table = rows.select(
        "level", "exposure_share", "is_base", glm="glm_coefficient", corrected="coefficient",
        varies_from=varies[0], varies_to=varies[1],
    ).with_columns(
        pl.col("glm", "corrected", "varies_from", "varies_to").map_batches(to_effect, pl.Float64)
    )  # fmt: skip
    return feature, _missing_last(table), size.filter(pl.col("feature") == feature)["importance"][0]


# --- One row --------------------------------------------------------------------------------------


def explain_row(model: Model, row: Any) -> tuple[float, float, pl.DataFrame]:
    """A typical prediction, this row's, and each part's effect on the way from one to the other.

    A typical row has the average effect of every feature. Predictions are per unit of exposure.
    """
    if model.engine not in FACTORS:
        raise ValueError(
            f"{model.engine} predictions are not made of one effect for each feature. "
            f"This works for {', '.join(FACTORS)}."
        )
    frame = pl.DataFrame([row]) if isinstance(row, dict) else read_data(row)[0]
    if isinstance(frame, Dataset):
        frame = frame.frame
    if frame.height != 1:
        raise ValueError(f"Pass one row, not {frame.height:,}. For the first, use frame[0].")
    start, parts = Factors(model).of_rows(frame)
    total = start + sum(float(part[0]) for part in parts.values())
    whole = add_features(frame, [Feature.from_dict(f) for f in model.meta.get("added", [])])
    values = [_written(whole[name][0]) if name in whole.columns else "" for name in parts]
    table = pl.DataFrame({
        "feature": list(parts), "value": values, "effect": [float(p[0]) for p in parts.values()],
    }).sort(pl.col("effect").abs(), descending=True, maintain_order=True)  # fmt: skip
    table = table.with_columns(pl.col("effect").map_batches(_to_effect(model), pl.Float64))
    back = model.objective.inverse_link
    return float(back(np.array(start))), float(back(np.array(total))), table


def _written(value: Any) -> str:
    if value is None or value != value:
        return MISSING
    return number(value) if isinstance(value, float) else str(value)


# --- Reading what was given -----------------------------------------------------------------------


def read_data(data: Any) -> tuple[Dataset | pl.DataFrame, str]:
    """A Dataset or a polars frame, and what to call it at the foot of a chart."""
    if isinstance(data, Dataset):
        return data, f"Data: {data.name} ({data.stage}), {len(data):,} rows"
    frame = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    return frame, f"Data: {frame.height:,} rows"


def check_feature(model: Model, feature: str) -> None:
    if model.objective.name == "quantile":
        raise ValueError("Effects are not available for quantiles. plot_importance is.")
    if feature in model.features:
        return
    close = difflib.get_close_matches(str(feature), model.features, 1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    raise ValueError(
        f"{feature!r} is not a feature of this model.{hint} Available: {', '.join(model.features)}."
    )
