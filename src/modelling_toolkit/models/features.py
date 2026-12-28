"""Features made from the columns of the data, such as ``income / debt``.

A feature is written as its name, so the ones that ``feature_search.py`` picks can be read, pasted
and edited. What it learns, such as the average of each group, comes from the rows the model is
fitted on and is saved with the model as JSON. Raw data is then scored in the same way.
"""

from __future__ import annotations

import itertools
import operator
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.data.clean import as_text, tidy_values
from modelling_toolkit.models.encoding import as_float
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.models.words import add_up, learn_words, read_text
from modelling_toolkit.transforms.ways import Learned

ARITHMETIC = {
    " / ": operator.truediv,
    " - ": operator.sub,
    " + ": operator.add,
    " * ": operator.mul,
}
# How each transform of one column is written, and its name in ``transforms/ways.py``
TRANSFORMS = {
    "log of ": "log",
    "root of ": "root",
    "arcsinh of ": "arcsinh",
    "box-cox of ": "box-cox",
    "yeo-johnson of ": "yeo-johnson",
    "normal score of ": "normal",
}
RELATIVE = " relative to "
AVERAGE = "average target by "
WORDS = "words of "
AND = " and "
WAYS = (
    "'a / b' (or -, +, *), 'a relative to b' for a number against its average in each group of b, "
    "'log of a' (or root, arcsinh, box-cox, yeo-johnson or normal score), 'words of a' for free "
    "text, and 'average target by a and b'"
)
_SEPARATOR = "\x1f"
_GAP = "(missing)"
# The average of a group counts for as much as this many of its rows.
_GROUP_PRIOR_ROWS = 5


@dataclass(frozen=True)
class Feature:
    """``kind`` is one of the constants above. ``learned`` is empty until ``learn`` fills it."""

    kind: str
    columns: tuple[str, ...]
    learned: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def name(self) -> str:
        if self.kind == AVERAGE:
            return AVERAGE + AND.join(self.columns)
        if self.kind in TRANSFORMS or self.kind == WORDS:
            return self.kind + self.columns[0]
        return self.kind.join(self.columns)

    @property
    def uses_target(self) -> bool:
        return self.kind in (AVERAGE, WORDS)

    def learn(
        self, frame: pl.DataFrame, target: np.ndarray, weight: np.ndarray, objective: Objective
    ) -> Feature:
        """Learn from training rows. ``target`` is per unit of ``weight``."""
        learned: dict[str, Any] = {}
        if self.kind == RELATIVE:
            learned = _group_averages(
                _number(frame, self.columns[0]), _keys(frame, self.columns[1:])
            )
        elif self.kind == AVERAGE:
            learned = _target_averages(_keys(frame, self.columns), target, weight)
        elif self.kind == WORDS:
            text = read_text(frame, self.columns[0])
            learned = {"words": learn_words(text, target, weight, objective)}
        elif self.kind in TRANSFORMS:
            learned = Learned.of(TRANSFORMS[self.kind], _number(frame, self.columns[0])).learned
        return Feature(self.kind, self.columns, learned)

    def build(self, frame: pl.DataFrame) -> np.ndarray:
        """The feature for any rows, with NaN where it is unknown."""
        if self.kind == AVERAGE:
            return _look_up(_keys(frame, self.columns), self.learned)
        if self.kind == WORDS:
            return add_up(read_text(frame, self.columns[0]), self.learned["words"])
        first = _number(frame, self.columns[0])
        if self.kind in TRANSFORMS:
            return Learned(TRANSFORMS[self.kind], self.learned).forward(first)
        with np.errstate(all="ignore"):
            if self.kind == RELATIVE:
                usual = _look_up(_keys(frame, self.columns[1:]), self.learned)
                values = first / usual if self.learned["ratio"] else first - usual
            else:
                values = ARITHMETIC[self.kind](first, _number(frame, self.columns[1]))
        return np.where(np.isfinite(values), values, np.nan)

    def build_unseen(
        self,
        frame: pl.DataFrame,
        target: np.ndarray,
        weight: np.ndarray,
        folds: np.ndarray,
        objective: Objective,
    ) -> np.ndarray:
        """The feature for training rows, where no row may see its own target.

        Whatever uses the target is learned from the other folds.
        """
        if not self.uses_target:
            return self.learn(frame, target, weight, objective).build(frame)
        frame = frame.select(name for name in self.columns if name in frame.columns)
        values = np.empty(len(target))
        for fold in np.unique(folds):
            rows = folds == fold
            others = frame.filter(pl.Series(~rows))
            learned = self.learn(others, target[~rows], weight[~rows], objective)
            values[rows] = learned.build(frame.filter(pl.Series(rows)))
        return values

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "columns": list(self.columns), "learned": self.learned}

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Feature:
        return cls(saved["kind"], tuple(saved["columns"]), saved["learned"])


def parse(name: str, columns: Iterable[str], texts: Iterable[str] = ()) -> Feature:
    """Read a feature's name. Columns whose own names contain an operator are understood.

    ``texts`` are columns that only ``words of`` may use.
    """
    known = set(columns)
    if name.startswith(WORDS) and name.removeprefix(WORDS) in known.union(texts):
        return Feature(WORDS, (name.removeprefix(WORDS),))
    if name.startswith(AVERAGE):
        words = name.removeprefix(AVERAGE).split(AND)
        for size in range(1, len(words) + 1):
            for cuts in itertools.combinations(range(1, len(words)), size - 1):
                edges = [0, *cuts, len(words)]
                parts = [AND.join(words[a:b]) for a, b in itertools.pairwise(edges)]
                if known.issuperset(parts):
                    return Feature(AVERAGE, tuple(parts))
    for kind in TRANSFORMS:
        if name.startswith(kind) and name.removeprefix(kind) in known:
            return Feature(kind, (name.removeprefix(kind),))
    for kind in (RELATIVE, *ARITHMETIC):
        words = name.split(kind)
        for cut in range(1, len(words)):
            pair = kind.join(words[:cut]), kind.join(words[cut:])
            if known.issuperset(pair):
                return Feature(kind, pair)
    raise ValueError(
        f"Cannot read the feature {name!r}. Write {WAYS}, using columns that the model may use: "
        f"{', '.join(sorted(known)[:20])}{', ...' if len(known) > 20 else ''}."
        + (f" The words of these can be used too: {', '.join(sorted(texts))}." if texts else "")
    )


def add_features(frame: pl.DataFrame, features: Iterable[Feature]) -> pl.DataFrame:
    return frame.with_columns(as_column(item.name, item.build(frame)) for item in features)


def as_column(name: str, values: np.ndarray) -> pl.Series:
    return pl.Series(name, values, nan_to_null=True)


def _number(frame: pl.DataFrame, name: str) -> np.ndarray:
    if name not in frame.columns:
        return np.full(frame.height, np.nan)
    return as_float(tidy_values(frame.select(name))[name]).to_numpy().astype(float)


def _keys(frame: pl.DataFrame, names: Iterable[str]) -> pl.Series:
    """The group each row belongs to. A gap is a group of its own."""
    parts = [
        as_text(tidy_values(frame.select(name))[name]).fill_null(_GAP)
        if name in frame.columns
        else pl.Series(name, [_GAP] * frame.height, dtype=pl.String)
        for name in names
    ]
    return pl.DataFrame(parts).select(key=pl.concat_str(pl.all(), separator=_SEPARATOR))["key"]


def _look_up(keys: pl.Series, learned: dict[str, Any]) -> np.ndarray:
    groups, overall = learned["groups"], learned["overall"]
    if not groups:
        return np.full(len(keys), overall)
    found = keys.replace_strict(
        list(groups), list(groups.values()), default=overall, return_dtype=pl.Float64
    )
    return found.to_numpy()


def _group_averages(values: np.ndarray, keys: pl.Series) -> dict[str, Any]:
    """The average of each group, drawn a little towards the overall one."""
    table = pl.DataFrame({"key": keys, "value": as_column("value", values)}).drop_nulls()
    overall = table["value"].mean() or 0.0
    groups = table.group_by("key").agg(pl.len().alias("n"), pl.col("value").sum()).sort("key")
    average = (pl.col("value") + _GROUP_PRIOR_ROWS * overall) / (pl.col("n") + _GROUP_PRIOR_ROWS)
    return {
        "groups": dict(groups.select("key", average).iter_rows()),
        "overall": overall,
        # A ratio means the same for large and small groups, but only makes sense for amounts.
        "ratio": (table["value"].min() or 0.0) > 0,
    }


def _target_averages(keys: pl.Series, target: np.ndarray, weight: np.ndarray) -> dict[str, Any]:
    """Bühlmann-Straub credibility: each group's average moves to the overall one when thin.

    With no sign that groups differ by more than chance, all get the overall average.
    """
    table = (
        pl.DataFrame({"key": keys, "w": weight, "wy": weight * target, "wyy": weight * target**2})
        .group_by("key").agg(pl.len().alias("n"), pl.all().sum()).sort("key")
    )  # fmt: skip
    total = table["w"].to_numpy()
    average = table["wy"].to_numpy() / total
    overall = float(np.average(target, weights=weight))
    spare = len(target) - table.height
    nothing = {"groups": {}, "overall": overall}
    if table.height < 2 or spare < 1:
        return nothing
    within = max(float((table["wyy"].to_numpy() - total * average**2).sum()) / spare, 0.0)
    between = float((total * (average - overall) ** 2).sum()) - (table.height - 1) * within
    between /= total.sum() - (total**2).sum() / total.sum()
    if between <= 0:
        return nothing
    # At least one row's worth, or a target with no noise would be trusted after a single row.
    prior = max(within / between, float(weight.mean()))
    shrunk = (total * average + prior * overall) / (total + prior)
    return {"groups": dict(zip(table["key"].to_list(), shrunk.tolist(), strict=True)),
            "overall": overall}  # fmt: skip
