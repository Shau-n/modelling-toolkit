"""Find features that add to what an engine already gets from the columns.

1. The engine is fitted without them, and predicts rows it has not seen.
2. Each candidate is tested alone: do the errors that are left rise or fall with it? A correction
   for it is learned on nine tenths of the rows and scored on the other tenth, ten times.
3. Those that help beyond chance are kept, largest gain first: one for each pair of columns, and no
   near copies.

Everything uses training rows only, and is repeated inside every fold of ``CompareModels``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding
from modelling_toolkit.models.engines import Engine, Task, find_engine
from modelling_toolkit.models.features import ARITHMETIC, AVERAGE, RELATIVE, WORDS, Feature
from modelling_toolkit.models.objectives import Objective

MOST_KEPT = 10
MOST_COLUMNS = 12  # of each type, the strongest alone. All their pairs are tested.
MOST_ROWS = 500_000  # rare events need many
LEAST_T = 2.0  # the gain must be this many standard errors above zero
SAME = 0.98  # rank correlation
_FEW_VALUES = 50  # a number with no more values than this can also define groups
_MOST_NUMERIC_GROUPS = 6
_FITS = 4
_BINS = 20
_PRIOR_ROWS = 20

Folds = Callable[[int], np.ndarray]


def find_features(
    engine: str,
    task: Task,
    frame: pl.DataFrame,
    rate: np.ndarray,
    make_folds: Folds,
    texts: Iterable[str] = (),
) -> list[Feature]:
    """The features worth adding, best first. ``make_folds`` numbers every row's fold.

    ``texts`` are columns of free text, which the engine does not see.
    """
    wrapper = find_engine(engine)
    folds = make_folds(10)
    most = min(MOST_ROWS, wrapper.checked_rows or MOST_ROWS)
    if len(rate) > most:
        rows = np.zeros(len(rate), dtype=bool)
        rows[np.random.default_rng(task.seed).choice(len(rate), most, replace=False)] = True
        task, frame = task.take(rows), frame.filter(pl.Series(rows))
        rate, folds = rate[rows], folds[rows]

    def values(feature: Feature) -> np.ndarray:
        return feature.build_unseen(frame, rate, task.weight, folds % 2, task.objective)

    none = np.full(len(rate), np.average(task.target, weights=task.weight))
    alone = _Errors(task, none, folds)
    strength = {name: alone.gain(column)[0] for name, column in task.inputs.numeric.items()}
    strength |= {
        name: alone.gain(values(Feature(AVERAGE, (name,))), halves=True)[0]
        for name in task.inputs.codes
    }
    left = _Errors(task, predict_unseen(wrapper, task, folds % _FITS), folds)
    options = candidates(task.encoding, task.inputs.numeric, strength)
    if wrapper.trees:
        # Trees find these for themselves. On public data, adding them did more harm than good.
        options = [option for option in options if option.kind != AVERAGE]
    options += [Feature(WORDS, (name,)) for name in texts]
    # Such a feature would also move with the held one, and so could turn its effect around.
    options = [option for option in options if not set(option.columns) & set(task.monotone)]
    ranked = []
    for candidate in options:
        column = values(candidate)
        gain, t = left.gain(column, halves=candidate.uses_target)
        if gain > 0 and t > LEAST_T:
            ranked.append((gain, candidate, column))
    ranked.sort(key=lambda item: -item[0])
    return _distinct((candidate, column) for _, candidate, column in ranked)


def candidates(
    encoding: Encoding, numeric: dict[str, np.ndarray], strength: dict[str, float]
) -> list[Feature]:
    """Pairs of the strongest columns."""
    strongest = sorted(strength, key=lambda name: -strength[name])
    numbers = [name for name in strongest if name in encoding.numeric][:MOST_COLUMNS]
    groups = [name for name in strongest if name in encoding.categorical][:MOST_COLUMNS]
    few = [name for name in numbers if len(np.unique(numeric[name])) <= _FEW_VALUES]
    groups += few[:_MOST_NUMERIC_GROUPS]
    pairs = itertools.combinations(numbers, 2)
    return [
        *(Feature(kind, pair) for pair in pairs for kind in ARITHMETIC),
        *(Feature(RELATIVE, (a, b)) for b in groups for a in numbers if a != b),
        *(Feature(AVERAGE, pair) for pair in itertools.combinations(groups, 2)),
    ]  # fmt: skip


class _Errors:
    """What a set of predictions gets wrong, as the slope and curvature of its deviance."""

    def __init__(self, task: Task, expected: np.ndarray, folds: np.ndarray) -> None:
        change = _change_with_link(task.objective, expected)
        per_variance = task.weight * change / task.objective.variance(expected)
        self._slope = per_variance * (task.target - expected)
        self._curvature = per_variance * change
        self._folds = folds
        self._count = int(folds.max()) + 1

    def gain(self, values: np.ndarray, *, halves: bool = False) -> tuple[float, float]:
        """How far correcting for ``values`` cuts the deviance of unseen rows, and its t value.

        An average of the target is learned on the odd folds for the even ones, and the reverse.
        With ``halves``, the correction for a fold comes from its own half. The other half's values
        were learned from this fold's targets, so they would give the answer away.
        """
        known = ~np.isnan(values)
        if not known.any():
            return 0.0, 0.0
        edges = np.unique(np.quantile(values[known], np.arange(1, _BINS) / _BINS))
        bins = np.where(known, np.searchsorted(edges, values, side="right"), len(edges) + 1)
        width = len(edges) + 2
        cell = self._folds * width + bins
        shape = (self._count, width)
        slope = np.bincount(cell, self._slope, self._count * width).reshape(shape)
        curvature = np.bincount(cell, self._curvature, self._count * width).reshape(shape)
        prior = _PRIOR_ROWS * self._curvature.mean()
        half = np.arange(self._count) % 2 if halves else np.zeros(self._count, dtype=int)
        used = (half[:, None] == half) & ~np.eye(self._count, dtype=bool)
        shift = (used @ slope) / (used @ curvature + prior)
        gains = (slope * shift - curvature * shift**2 / 2).sum(1)
        spread = gains.std(ddof=1)
        t = gains.mean() / (spread / np.sqrt(len(gains))) if spread > 0 else 0.0
        return float(gains.sum()), float(t)


def _change_with_link(objective: Objective, expected: np.ndarray) -> np.ndarray:
    """How fast the mean moves with the linear predictor."""
    if objective.link == "log":
        return expected
    return expected * (1 - expected) if objective.link == "logit" else np.ones_like(expected)


def predict_unseen(
    wrapper: Engine, task: Task, folds: np.ndarray, *, interactions: bool = False
) -> np.ndarray:
    """What the engine expects for each row, from fits without the row's fold."""
    params = {**task.params, **wrapper.quick}
    if not wrapper.own_interactions and not interactions:
        params.pop("interactions", None)  # these would refit the engine several times over
    task = replace(task, params=params)
    expected = np.empty(len(task.target))
    for fold in np.unique(folds):
        rows = folds == fold
        state = wrapper.fit(task.take(~rows)).state
        unseen = task.take(rows)
        part = wrapper.predict(state, unseen.inputs, task.encoding, task.objective)
        if task.objective.link == "log":
            # Boosting does not keep the total right, which would look like an error to explain.
            part = part * (unseen.target @ unseen.weight) / (part @ unseen.weight)
        expected[rows] = part
    if task.objective.link == "log":
        return np.maximum(expected, 1e-12)
    return np.clip(expected, 1e-6, 1 - 1e-6) if task.objective.link == "logit" else expected


def _distinct(ranked: Iterable[tuple[Feature, np.ndarray]]) -> list[Feature]:
    """The first of each pair of columns, without any that order the rows as an earlier one does."""
    kept: dict[frozenset[str], tuple[Feature, np.ndarray]] = {}
    for feature, values in ranked:
        pair = frozenset(feature.columns)
        if pair in kept:
            continue
        ranks = pl.Series(np.nan_to_num(values, nan=-np.inf)).rank().to_numpy()
        if all(abs(np.corrcoef(ranks, other)[0, 1]) <= SAME for _, other in kept.values()):
            kept[pair] = feature, ranks
        if len(kept) == MOST_KEPT:
            break
    return [feature for feature, _ in kept.values()]
