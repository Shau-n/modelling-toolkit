"""Two-way interactions: finding pairs, checking them on other rows, and their effects.

The search starts from a model without interactions. Each pair of features divides the rows into a
grid, and what the model gets wrong in each cell, beyond what the two features explain separately,
is learned on some rows and scored on others. Pairs that would not reduce the deviance there are
dropped. The strongest is added, and the rest are scored again on what is left, so that two pairs
with the same information are not both added.

Any engine can use this. ``WithInteractions`` adds a kept pair to an engine's predictions as a
correction. The GLM fits its pairs together with its main effects instead.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.checks import did_you_mean
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Task
from modelling_toolkit.models.ridge import Fitting, Rules, dispersion, working

KNOT_QUANTILES = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
MAX_PAIRS = 5
# A pair must reduce the deviance on other rows by this many standard errors, and by this share of
# the deviance of a model with no factors.
CLEAR = 2.0
WORTHWHILE = 0.0002
INTERACTION_SD = 0.5  # weaker evidence than a main effect, so shrunk harder
CELL_SD = 0.3  # the prior for the effect of a cell during the search, on the link scale
MOST_FEATURES = 40  # more would be slow, and more likely to find a false pair
_MAX_LEVELS = 20
_CHANCE = 0.05  # of any false pair, in a strict search
MISSING = "(missing)"
OTHER = "(other)"


@dataclass(frozen=True)
class Axis:
    """One side of a grid: a numeric feature at its knots, or a categorical one at its levels."""

    feature: str
    labels: list[str]
    knots: list[float] | None = None  # None for a categorical feature

    @property
    def size(self) -> int:
        return len(self.labels)

    @classmethod
    def numeric(cls, feature: str, knots: list[float], missing: bool) -> Axis:
        return cls(feature, [f"{k:g}" for k in knots] + [MISSING] * missing, knots)

    @classmethod
    def categorical(cls, feature: str, levels: list[str], missing: bool) -> Axis:
        """Rare levels share a place, as do missing values."""
        named = levels if len(levels) + missing <= _MAX_LEVELS else levels[: _MAX_LEVELS - 1]
        other = [OTHER] if len(named) < len(levels) else [MISSING] * missing
        return cls(feature, [*named, *other])

    def place(self, inputs: Inputs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The places on either side of each value, and how far it is towards the second.

        A value with no place of its own, such as a new category, gets ``size``.
        """
        size = self.size
        if self.knots is None:
            codes = inputs.codes[self.feature]
            shared = size - 1 if self.labels[-1] in (OTHER, MISSING) else size
            place = np.where((codes < 0) | (codes >= shared), shared, codes)
            return place, place, np.zeros(len(codes))
        values = inputs.numeric[self.feature]
        last = len(self.knots) - 1
        gap = np.isnan(values)
        position = np.interp(np.where(gap, self.knots[0], values), self.knots, np.arange(last + 1))
        lower = np.minimum(position.astype(int), max(last - 1, 0))
        share = np.where(gap, 0.0, position - lower)
        lower = np.where(gap, last + 1, lower)  # the missing place, or none if there is not one
        return lower, np.where(gap, lower, np.minimum(lower + 1, last)), share

    def spread(self, shift: np.ndarray, learned: dict[str, Any]) -> np.ndarray:
        """Turn an effect for each place into a change to the feature's own coefficients."""
        if self.knots is None:
            levels = len(learned["levels"]) + learned["missing"]
            return shift[np.minimum(np.arange(levels), self.size - 1)]
        curve = shift[: len(self.knots)]
        # Missing values follow the curve at the median, plus a coefficient of their own.
        return np.append(
            curve, shift[len(curve) :] - np.interp(learned["median"], self.knots, curve)
        )

    def nearest(self, inputs: Inputs) -> np.ndarray:
        lower, upper, share = self.place(inputs)
        return np.where(share > 0.5, upper, lower)


@dataclass(frozen=True)
class Found:
    """A pair, and how much deviance it removed on rows it was not learned from."""

    first: str
    second: str
    explained: float  # as a share of the deviance of a model with no factors
    margin: float  # of an approximate 95% range

    def as_row(self) -> dict[str, Any]:
        """Plain values for the model's metadata."""
        return {
            "first": self.first,
            "second": self.second,
            "explained": self.explained,
            "low": self.explained - self.margin,
            "high": self.explained + self.margin,
        }


def surface(first: Axis, second: Axis, inputs: Inputs):
    """Sparse columns, one for each cell: every row is spread over the corners around it."""
    from scipy.sparse import csc_matrix

    columns, shares = _corners(first, second, inputs)
    rows = np.tile(np.arange(inputs.n_rows), len(columns))
    size = (first.size + 1) * (second.size + 1)
    columns, shares = np.concatenate(columns), np.concatenate(shares)
    used = shares > 0
    return csc_matrix((shares[used], (rows[used], columns[used])), shape=(inputs.n_rows, size))


def fit_surfaces(
    fitting: Fitting,
    blocks: list,
    sides: list[tuple[Axis, Axis]],
    without: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    curves: dict[str, tuple[int, int]] | None = None,
) -> tuple[Any, list[np.ndarray]]:
    """Fit pairs together with ``blocks``. Returns the model and a table of effects for each.

    ``curves`` says where the coefficients of each number's own curve start in ``blocks``, and how
    many there are, so that a direction is kept by the curve and the pairs together. Without it, the
    pairs must keep it by themselves.
    """
    import tabmat

    surfaces = [surface(first, second, fitting.task.inputs) for first, second in sides]
    start = sum(block.shape[1] for block in blocks)
    rules = direction_rules(fitting.task.monotone, curves or {}, sides, start)
    ends = start + np.cumsum([columns.shape[1] for columns in surfaces])
    penalty = np.ones(ends[-1])
    penalty[start:] = (fitting.prior_sd / INTERACTION_SD) ** 2
    model = fitting.fit(
        [*blocks, *map(tabmat.SparseMatrix, surfaces)], without, penalty=penalty, offset=offset,
        rules=rules,
    )  # fmt: skip
    tables = []
    for (first, second), end in zip(sides, ends, strict=True):
        effects = model.coef_[start:end].reshape(first.size + 1, second.size + 1)
        tables.append(effects[:-1, :-1])
        start = end
    return model, tables


def direction_rules(
    directions: dict[str, int],
    curves: dict[str, tuple[int, int]],
    sides: list[tuple[Axis, Axis]],
    width: int,
) -> Rules | None:
    """What keeps each feature to its direction: from any knot to the next, no step the wrong way.

    That is enough between knots too, because effects are straight there. A feature's step is that
    of its own curve plus that of every pair it is in, wherever the other feature of the pair is. If
    it is in several pairs, each must make up for its share of the curve's step. That rules nothing
    out, because the curve's effect can be moved into the pairs.
    """
    sizes = [(first.size + 1) * (second.size + 1) for first, second in sides]
    total = width + sum(sizes)
    rows, inward = [], np.zeros(total)
    for name, way in directions.items():
        start, count = curves.get(name, (0, 0))
        steps = np.zeros((max(count - 1, 0), total))
        steps[np.arange(len(steps)), start + np.arange(len(steps))] = -way
        steps[np.arange(len(steps)), start + 1 + np.arange(len(steps))] = way
        shared = [i for i, pair in enumerate(sides) if name in (pair[0].feature, pair[1].feature)]
        if not shared:
            rows.append(steps)
        # Each share of the curve's step has to be at least 1
        inward[start : start + count] += way * np.arange(count) * max(len(shared), 1)
        for i in shared:
            first, second = sides[i]
            cells = width + sum(sizes[:i]) + np.arange(sizes[i])
            cells = cells.reshape(first.size + 1, second.size + 1)
            axis, other = (first, second) if first.feature == name else (second, first)
            if axis is second:
                cells = cells.T
            if axis.knots is None:
                continue
            for place in range(len(axis.knots) - 1):
                if not count:
                    inward[cells[place + 1]] += way * (place + 1)
                for column in range(other.size):
                    row = steps[place] / len(shared) if count else np.zeros(total)
                    row[cells[place, column]] -= way
                    row[cells[place + 1, column]] += way
                    rows.append(row[None])
    if not any(map(len, rows)):
        return None
    return Rules(np.concatenate(rows), inward)


def _corners(
    first: Axis, second: Axis, inputs: Inputs
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    low_a, high_a, share_a = first.place(inputs)
    low_b, high_b, share_b = second.place(inputs)
    width = second.size + 1
    columns, shares = [], []
    for a, part_a in ((low_a, 1 - share_a), (high_a, share_a)):
        for b, part_b in ((low_b, 1 - share_b), (high_b, share_b)):
            share = part_a * part_b
            if share.any():
                columns.append(a * width + b)
                shares.append(share)
    return columns, shares


def named_pairs(
    wanted: str | Iterable[Iterable[str]], axes: dict[str, Axis]
) -> list[tuple[str, str]] | None:
    """The pairs named by the user, or None to search for them."""
    if wanted == "auto":
        return None
    if isinstance(wanted, (str, bool)):
        raise ValueError("interactions must be 'auto', a list of pairs of features, or False.")
    pairs = [tuple(pair) for pair in wanted]
    for pair in pairs:
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError(f"An interaction needs two different features, not {pair}.")
        for name in pair:
            if name not in axes:
                hint = did_you_mean(name, axes)
                raise ValueError(f"{name!r} is not a feature.{hint} Available: {', '.join(axes)}.")
    if len({frozenset(pair) for pair in pairs}) < len(pairs):
        raise ValueError("The same interaction is listed twice.")
    return pairs


def find_pairs(
    axes: dict[str, Axis],
    task: Task,
    eta: np.ndarray,
    limits: tuple[float, float],
    folds: np.ndarray,
    scored: list[int],
    named: list[tuple[str, str]] | None = None,
    strict: bool = False,
) -> list[Found]:
    """Pairs that improve on ``eta``, a linear predictor fitted without each row's own fold.

    Args:
        limits: the range of ``eta`` to stay within, so that an unlucky cell cannot overflow.
        folds: a number for each row. Effects are learned on the other folds.
        scored: the folds that are scored.
        named: score these pairs in this order and keep them all, without a search.
        strict: ask for more standard errors when more pairs are searched, so that noise is unlikely
            to supply even one. For engines that already find interactions.
    """
    candidates = list(combinations(_strongest(axes, task), 2)) if named is None else named
    clear = CLEAR
    if strict and candidates:
        clear = max(CLEAR, NormalDist().inv_cdf(1 - _CHANCE / len(candidates)))
    used = dict.fromkeys(name for pair in candidates for name in pair)
    places = {name: axes[name].nearest(task.inputs) for name in used}
    prior_weight = dispersion(task) / CELL_SD**2  # where a cell's effect is shrunk by half
    mean = np.average(task.target, weights=task.weight)
    losses = task.weight * task.objective.unit_deviance(task.target, np.full(len(eta), mean))
    baseline = float(losses[np.isin(folds, scored)].sum())

    def score(pair: tuple[str, str], working: list[np.ndarray]) -> tuple[Found, np.ndarray]:
        a, b = pair
        shape = (int(folds.max()) + 1, axes[a].size, axes[b].size)
        cell = np.ravel_multi_index((folds, places[a], places[b]), shape)
        totals = [np.bincount(cell, v, minlength=np.prod(shape)).reshape(shape) for v in working]
        gain, error, effects = _score(*totals, scored, prior_weight)
        return Found(a, b, gain / baseline, 1.96 * error / baseline), effects

    found: list[Found] = []
    while candidates and (named is not None or len(found) < MAX_PAIRS):
        slope, information = working(task, np.clip(eta, *limits))
        tried = candidates[:1] if named is not None else candidates
        results = [score(pair, [slope, information, slope**2]) for pair in tried]
        if named is None:
            results = [result for result in results if _is_clear(result[0], clear)]
            if not results:
                break
            results.sort(key=lambda result: -result[0].explained)
        best, effects = results[0]
        found.append(best)
        eta = eta + effects[folds, places[best.first], places[best.second]]
        # Only pairs that looked useful once are tried again.
        candidates = candidates[1:] if named else [(r.first, r.second) for r, _ in results[1:]]
    return found


def _strongest(axes: dict[str, Axis], task: Task) -> list[str]:
    """The features that predict best alone, in their original order, if there are too many."""
    if len(axes) <= MOST_FEATURES:
        return list(axes)
    mean = np.average(task.target, weights=task.weight)
    error = task.weight * (task.target - mean)
    strength = {}
    for name, axis in axes.items():
        place = axis.nearest(task.inputs)
        weight = np.bincount(place, task.weight, minlength=axis.size)
        total = np.bincount(place, error, minlength=axis.size)
        strength[name] = float((total**2 / (weight + task.weight.sum() / 1000)).sum())
    chosen = set(sorted(axes, key=lambda name: -strength[name])[:MOST_FEATURES])
    return [name for name in axes if name in chosen]


def divide(task: Task) -> tuple[np.ndarray, list[int]]:
    """A fold for each row, as for early stopping, and the folds that judge a pair.

    With dates there are two folds, and the latest rows, fold 1, are the only judges.
    """
    marks = [task.validation(fold) for fold in range(4)]
    if (marks[0] == marks[1]).all():
        return marks[0].astype(int), [1]
    return np.select(marks, range(4), 4), list(range(5))


def _is_clear(pair: Found, clear: float) -> bool:
    return is_worthwhile(pair.explained, pair.margin / 1.96, clear)


def is_worthwhile(explained: float, error: float, clear: float = CLEAR) -> bool:
    return explained > max(clear * error, WORTHWHILE)


def _score(
    slope: np.ndarray,
    information: np.ndarray,
    squares: np.ndarray,
    scored: list[int],
    prior_weight: float,
) -> tuple[float, float, np.ndarray]:
    """Deviance removed on the scored folds, its standard error, and the effects by fold."""
    s, i = slope.sum(0) - slope, information.sum(0) - information
    additive = sum(_additive(s, i, prior_weight))
    joint = (s - i * additive) / (i + prior_weight)
    gain = joint * (2 * (slope - information * additive) - information * joint)
    spread = 4 * joint**2 * squares
    return float(gain[scored].sum()), float(np.sqrt(spread[scored].sum())), additive + joint


def _additive(
    slope: np.ndarray, information: np.ndarray, prior_weight: float, rounds: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """What the two features still explain separately, so that it is not credited to the pair."""
    rows = np.zeros((*slope.shape[:2], 1))
    columns = np.zeros((slope.shape[0], 1, slope.shape[2]))
    across, down = information.sum(2, keepdims=True), information.sum(1, keepdims=True)
    for _ in range(rounds):
        rows = (slope - information * columns).sum(2, keepdims=True) / (across + prior_weight)
        columns = (slope - information * rows).sum(1, keepdims=True) / (down + prior_weight)
    return rows, columns


def separate(effects: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a table into effects of the first feature, of the second, and of the combination.

    They add up to the table. The last part averages 0 over each row and each column, weighted by
    ``share``, so a combination is compared with what its two sides would suggest.
    """
    rows, columns = _additive((effects * share)[None], share[None], 1e-9, rounds=100)
    rows, columns = rows[0, :, 0], columns[0, 0]
    return rows, columns, effects - rows[:, None] - columns


def describe(first: Axis, second: Axis, effects: np.ndarray) -> dict[str, Any]:
    """What ``interaction_effect`` needs, as plain JSON."""
    axes = [[axis.feature, axis.labels, axis.knots] for axis in (first, second)]
    return {"axes": axes, "effects": effects.tolist()}


def interaction_effect(saved: dict[str, Any], inputs: Inputs) -> np.ndarray:
    """The effect of a pair on each row. Places not seen in training have none."""
    first, second = (Axis(*axis) for axis in saved["axes"])
    padded = np.pad(np.array(saved["effects"]), (0, 1)).ravel()
    columns, shares = _corners(first, second, inputs)
    return sum(padded[column] * share for column, share in zip(columns, shares, strict=True))


def shares(first: Axis, second: Axis, task: Task) -> np.ndarray:
    """The share of the exposure nearest to each combination."""
    cell = first.nearest(task.inputs) * second.size + second.nearest(task.inputs)
    total = np.bincount(cell, task.weight, minlength=first.size * second.size)
    return total.reshape(first.size, second.size) / task.weight.sum()


def cells(first: Axis, second: Axis, effects: np.ndarray, task: Task) -> pl.DataFrame:
    """Rows for ``terms``: the effect of each combination that has data."""
    share = shares(first, second, task).ravel()
    used = np.flatnonzero(share)
    levels = [label(a, b) for a in first.labels for b in second.labels]
    return pl.DataFrame(
        {
            "feature": [label(first.feature, second.feature)] * len(used),
            "level": [levels[i] for i in used],
            "exposure_share": share[used],
            "coefficient": effects.ravel()[used],
            "is_base": [False] * len(used),
        }
    )


def describe_search(found: list[Found], chosen: bool, total: float | None = None) -> str:
    """A note for the model. ``total`` is what the pairs explain together, if it was measured."""
    if not found:
        return "No two-way interactions were worth adding."
    names = ", ".join(label(pair.first, pair.second) for pair in found)
    verb = "Uses" if chosen else "Found"
    if total is None:
        total = sum(pair.explained for pair in found)
    return (
        f"{verb} two-way interactions {names}. Together they explain "
        f"{total:+.1%} of deviance on rows they were not learned "
        "from."
    )


def place_knots(values: np.ndarray, quantiles: tuple[float, ...]) -> list[float]:
    known = values[~np.isnan(values)]
    if not len(known):
        return [0.0, 1.0]
    knots = np.unique(np.quantile(known, quantiles, method="nearest"))
    if len(knots) < 2:
        knots = np.unique([known.min(), knots[0], known.max()])
    return knots.tolist()


def make_axes(encoding: Encoding, curves: dict[str, list[float]]) -> dict[str, Axis]:
    """An axis for each feature, numeric ones first."""
    axes = [
        *(Axis.numeric(n, knots, encoding.numeric[n]["missing"]) for n, knots in curves.items()),
        *(Axis.categorical(n, c["levels"], c["missing"]) for n, c in encoding.categorical.items()),
    ]
    return {axis.feature: axis for axis in axes}


def label(first: str, second: str) -> str:
    return f"{first} × {second}"
