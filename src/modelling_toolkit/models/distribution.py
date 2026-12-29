"""The distribution of results around a prediction, and a correction that assumes no shape.

An objective such as Poisson says how far results stray from what is expected. Real results often
stray further, most of all in the tails, because some policies are far worse than their features
show. Others stray less, so that very low results are rarer than the objective gives.

The correction has two parts, each kept only if it suits rows left out clearly better.

**The middle.** Averages can be wrong where the least or the most is expected. For counts, that is
often because claims do not grow in proportion to exposure. If this is not corrected first, it looks
like extra spread. So the average that results are spread around may move, along a line with a few
bends. The model's predictions do not move.

**The spread.** Each row has a hidden multiplier of its own. How multipliers are spread is learned
from the data as a list of points with a share each, so no shape is assumed for it (Laird, 1978).
They average 1. If the target can be negative, they are amounts to add, and average 0.

Multipliers can only spread results out. So they go around a narrower version of the objective, if
that suits the data better: a smaller dispersion or, for counts, a binomial.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.special import gammainc, gammaincc
from scipy.stats import binom, gamma, norm, poisson

from modelling_toolkit.models.objectives import Objective

LEVELS = (0.05, 0.35, 0.65, 0.95)  # quantiles of the prediction, where the spread may differ
KNOTS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)  # and where the line for the average bends
SHIFT_SD = 1.0  # the prior for how far the average moves, on a log scale
NARROWER = (1.0, 0.5, 0.25, 0.1, 0.03)  # sizes to try for what is left around each multiplier
LEAST_ROWS = 500
_POINTS, _LEAST_POINT, _MOST_POINT = 40, 0.02, 1000.0
_LEAST_SHARE = 1e-9  # a point with less is dropped
_MOST_DISTINCT, _STEPS = 5000, (0.02, 0.05, 0.1, 0.2)  # rows to learn from, and how to get there
_FOLDS = 5
_CLEAR = 2.45  # standard errors of the gain on rows left out: a 5% chance over seven tests


@dataclass(frozen=True)
class Distribution:
    """How results are spread. ``size`` is the dispersion.

    For counts it is 1 for a Poisson, and less for a binomial.

    ``points`` are the hidden multipliers. ``shares`` has a row for each size of prediction in
    ``levels``, and predictions in between take some of both. The default is none.

    ``shifts`` move the average, at each size of prediction in ``knots``.
    """

    objective: Objective
    size: float = 1.0
    points: tuple[float, ...] = ()
    shares: tuple[tuple[float, ...], ...] = ()
    levels: tuple[float, ...] = ()
    knots: tuple[float, ...] = ()
    shifts: tuple[float, ...] = ()

    @property
    def is_corrected(self) -> bool:
        return bool(self.points or self.knots)

    @classmethod
    def usual(
        cls, objective: Objective, rate: np.ndarray, mean: np.ndarray, weight: np.ndarray
    ) -> Distribution:
        """What the objective assumes, with the size that these results have."""
        if objective.name == "poisson":
            return cls(objective)
        size = float(np.mean(weight * (rate - mean) ** 2 / objective.variance(mean)))
        return cls(objective, size)

    @classmethod
    def from_dict(cls, objective: Objective, saved: dict[str, Any]) -> Distribution:
        shares = tuple(tuple(row) for row in saved["shares"])
        return cls(
            objective, saved["size"], tuple(saved["points"]), shares, tuple(saved["levels"]),
            tuple(saved["knots"]), tuple(saved["shifts"]),
        )  # fmt: skip

    def to_dict(self) -> dict[str, Any]:
        return {"size": self.size, "points": list(self.points),
                "shares": [list(row) for row in self.shares],
                "levels": list(self.levels), "knots": list(self.knots),
                "shifts": list(self.shifts)}  # fmt: skip

    def size_of(self, mean: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """What ``levels`` measures: the prediction, on a log scale if it is always positive."""
        if self.objective.name == "gaussian":
            return mean
        return np.log(
            np.maximum(mean * weight if self.objective.name == "poisson" else mean, 1e-300)
        )

    def centre(self, mean: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """The average that results are spread around."""
        if not self.knots:
            return mean
        return self._shift(mean, np.interp(self.size_of(mean, weight), self.knots, self.shifts))

    def _shift(self, mean: np.ndarray, shift: np.ndarray) -> np.ndarray:
        return mean + shift if self.objective.name == "gaussian" else mean * np.exp(shift)

    def _weights(self, mean: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """The share of each point, for each row."""
        near = _nearness(self.size_of(mean, weight), np.array(self.levels))
        return (near @ np.array(self.shares)).T

    def chances(
        self, rate: np.ndarray, mean: np.ndarray, weight: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The chances of less than ``rate``, of exactly that, and of more."""
        middle = self.centre(mean, weight)
        if not self.points:
            return self._chances(rate, middle, weight)
        total = np.zeros((3, len(rate)))
        for point, share in zip(self.points, self._weights(mean, weight), strict=True):
            total += share * np.array(self._chances(rate, self._move(middle, point), weight))
        return tuple(total)

    def likelihood(self, rate: np.ndarray, mean: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """The chance of each result, or its density if it is an amount."""
        middle = self.centre(mean, weight)
        if not self.points:
            return self._likelihood(rate, middle, weight)
        found = (self._likelihood(rate, self._move(middle, p), weight) for p in self.points)
        shares = self._weights(mean, weight)
        return sum(share * each for share, each in zip(shares, found, strict=True))

    def _move(self, mean: np.ndarray, point: float) -> np.ndarray:
        return mean + point if self.objective.name == "gaussian" else mean * point

    def _chances(self, rate: np.ndarray, mean: np.ndarray, weight: np.ndarray):
        name, none = self.objective.name, np.zeros(len(rate))
        if name == "poisson":
            count, expected = np.rint(rate * weight), mean * weight
            if self.size < 1:
                return tuple(
                    self._binomial(each, count + step, expected)
                    for each, step in ((binom.cdf, -1), (binom.pmf, 0), (binom.sf, 0))
                )
            return (
                poisson.cdf(count - 1, expected), poisson.pmf(count, expected),
                poisson.sf(count, expected),
            )  # fmt: skip
        if name == "gaussian":
            place = (rate - mean) * np.sqrt(weight / self.size)
            return norm.cdf(place), none, norm.sf(place)
        if name == "gamma":
            shape = weight / self.size
            return gammainc(shape, shape * rate / mean), none, gammaincc(shape, shape * rate / mean)
        claims, shape, scale = self._claims(mean, weight)
        nothing = np.exp(-claims)
        below, at, above = none.copy(), np.where(rate > 0, 0, nothing), 1 - nothing
        some = np.flatnonzero(rate > 0)
        below[some], above[some] = nothing[some], 0
        for number, chance in _numbers(claims[some]):
            amount = rate[some] / scale[some]
            below[some] += chance * gammainc(number * shape, amount)
            above[some] += chance * gammaincc(number * shape, amount)
        return below, at, above

    def _likelihood(self, rate: np.ndarray, mean: np.ndarray, weight: np.ndarray) -> np.ndarray:
        name = self.objective.name
        if name == "poisson":
            count, expected = np.rint(rate * weight), mean * weight
            if self.size < 1:
                return self._binomial(binom.pmf, count, expected)
            return poisson.pmf(count, expected)
        if name == "gaussian":
            return norm.pdf(rate, mean, np.sqrt(self.size / weight))
        if name == "gamma":
            shape = weight / self.size
            return gamma.pdf(rate, shape, scale=mean / shape)
        claims, shape, scale = self._claims(mean, weight)
        found, some = np.exp(-claims), np.flatnonzero(rate > 0)
        found[some] = 0
        for number, chance in _numbers(claims[some]):
            found[some] += chance * gamma.pdf(rate[some], number * shape, scale=scale[some])
        return found

    def _binomial(self, of: Callable, count: np.ndarray, expected: np.ndarray) -> np.ndarray:
        """A count with a variance of about ``size`` times its mean, which is exact.

        The number of trials is one of the two whole numbers around what would give that mean.
        """
        chance = 1 - self.size
        trials = np.floor(expected / chance)
        more = expected / chance - trials
        return (1 - more) * of(count, trials, chance) + more * of(count, trials + 1, chance)

    def _claims(self, mean: np.ndarray, weight: np.ndarray):
        """A Tweedie is a Poisson number of gamma amounts: how many, their shape and scale."""
        power, size = self.objective.power, self.size / weight
        mean = np.maximum(mean, 1e-300)
        claims = mean ** (2 - power) / (size * (2 - power))
        return claims, (2 - power) / (power - 1), size * (power - 1) * mean ** (power - 1)


def _numbers(claims: np.ndarray):
    """Likely numbers of claims for each row, and the chance of each."""
    first = np.maximum(np.floor(claims - 9 * np.sqrt(claims) - 9), 1)
    for step in range(int(np.ceil(18 * np.sqrt(claims.max(initial=0)))) + 40):
        yield first + step, poisson.pmf(first + step, claims)


def learn_distribution(
    objective: Objective,
    rate: np.ndarray,
    mean: np.ndarray,
    weight: np.ndarray,
    folds: np.ndarray,
    cluster: np.ndarray | None = None,
) -> tuple[Distribution, str]:
    """A corrected distribution if it suits rows left out clearly better, else the usual one.

    Also returns a note. ``mean`` is what is expected of rows that the model was not fitted on.
    ``folds`` has the part that each row is left out with, and ``cluster`` a number for each
    customer, if some have several rows.
    """
    name = objective.name.capitalize() if objective.name != "gamma" else "gamma"
    usual = Distribution.usual(objective, rate, mean, weight)
    if len(rate) < LEAST_ROWS or usual.size <= 0:
        return usual, f"The {name} distribution was not checked, because there are too few rows."
    size = usual.size_of(mean, weight)
    rows = _merge(objective, rate, mean, weight, size)
    folds = np.unique(folds, return_inverse=True)[1]
    count = len(rows.rate)
    counts = np.array([np.bincount(rows.place, folds == k, count) for k in range(folds.max() + 1)])
    whole = counts.sum(axis=0)

    def compare(after: list[np.ndarray], before: np.ndarray) -> tuple[float, float]:
        """The gain in log likelihood on rows left out, and how many standard errors it is."""
        gains = (np.array([_log(each) for each in after]) - _log(before))[folds, rows.place]
        if cluster is not None:
            gains = np.bincount(cluster, gains)
        spare = gains @ gains - gains.sum() ** 2 / len(gains)
        return float(gains.sum()), float(gains.sum() / np.sqrt(max(spare, 1e-300)))

    # Correct the average before the spread, because a wrong average would look like spread.
    base, before = usual, usual._likelihood(rows.rate, rows.mean, rows.weight)
    knots = np.unique(np.quantile(size, KNOTS))
    if len(knots) > 1:
        near = _nearness(rows.size, knots)
        moved = [
            usual._shift(rows.mean, near @ _learn_shifts(usual, rows, near, whole - left_out))
            for left_out in counts
        ]
        after = [usual._likelihood(rows.rate, each, rows.weight) for each in moved]
        if compare(after, before)[1] > _CLEAR:
            shifts = _learn_shifts(usual, rows, near, whole)
            middle = np.interp(size, knots, shifts)
            base = Distribution.usual(objective, rate, usual._shift(mean, middle), weight)
            base = replace(base, knots=tuple(knots.tolist()), shifts=tuple(shifts.tolist()))
            rows = replace(rows, mean=usual._shift(rows.mean, near @ shifts))
            before = base._likelihood(rows.rate, rows.mean, rows.weight)

    def attempt(narrower: float, levels: np.ndarray) -> _Attempt:
        inner = replace(base, size=base.size * narrower)
        points = _choose_points(inner, rows)
        table = np.column_stack([
            inner._likelihood(rows.rate, inner._move(rows.mean, p), rows.weight) for p in points
        ])  # fmt: skip
        near = _nearness(rows.size, levels)
        away = points if objective.name == "gaussian" else points - 1

        def learn(count: np.ndarray) -> np.ndarray:
            return _learn_shares(table, count, near, away)

        after = [(table * (near @ learn(whole - left_out))).sum(axis=1) for left_out in counts]
        return _Attempt(*compare(after, before), narrower, inner, points, levels, learn)

    several = _choose_levels(size)
    best = attempt(NARROWER[0], several[:1])
    for narrower in NARROWER[1:]:
        found = attempt(narrower, several[:1])
        if found.gain <= best.gain:
            break
        best = found
    if len(several) > 1:
        best = max(best, attempt(best.narrower, several), key=lambda one: one.gain)
    chosen = base
    if best.z > _CLEAR:
        shares = best.learn(whole)
        kept = shares.max(axis=0) > _LEAST_SHARE
        shares = shares[:, kept] / shares[:, kept].sum(axis=1, keepdims=True)
        chosen = replace(
            best.base, points=tuple(best.points[kept].tolist()),
            shares=tuple(map(tuple, shares.tolist())), levels=tuple(best.levels.tolist()),
        )  # fmt: skip
    return chosen, _describe(chosen, name)


def _describe(found: Distribution, name: str) -> str:
    if not found.is_corrected:
        return f"The spread of results shows no clear difference from the {name} distribution."
    notes = []
    if found.points:
        notes.append(f"Results are not spread as the {name} distribution gives.")
    if found.knots:
        low, high = found.shifts[0], found.shifts[-1]
        if found.objective.name == "gaussian":
            sizes = f"{low:+.3g} from expected where least is expected, and {high:+.3g}"
        else:
            sizes = f"{np.exp(low):.2g} times expected where least is expected, and "
            sizes += f"{np.exp(high):.2g} times"
        notes.append(f"They average {sizes} where most is.")
    return " ".join([*notes, "The chance of each result is corrected. Predictions do not change."])


@dataclass(frozen=True)
class _Attempt:
    """``gain`` is in log likelihood on rows left out, and ``z`` is in standard errors."""

    gain: float
    z: float
    narrower: float
    base: Distribution
    points: np.ndarray
    levels: np.ndarray
    learn: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class _Rows:
    """Rows that are nearly the same, put together. ``place`` is where each one went.

    ``size`` is the ``size_of`` each prediction.
    """

    rate: np.ndarray
    mean: np.ndarray
    weight: np.ndarray
    size: np.ndarray
    place: np.ndarray


def _merge(
    objective: Objective, rate: np.ndarray, mean: np.ndarray, weight: np.ndarray, size: np.ndarray
) -> _Rows:
    """Within about 2%, or more if that leaves many, so a large file is as quick as a small one."""
    if objective.name == "gaussian":  # only the gap matters
        rate, mean = rate - mean, np.zeros(len(mean))
    elif objective.name == "gamma":  # only the ratio
        rate, mean = rate / mean, np.ones(len(mean))
    elif objective.name == "poisson":  # only the totals
        rate, mean, weight = rate * weight, mean * weight, np.ones(len(weight))
    apart = max(np.ptp(size) / 30, 1e-300)
    size = np.rint(size / apart) * apart
    for step in _STEPS:
        if objective.name == "gaussian":
            unit = max(rate.std(), 1e-300) * step / 2
            near = np.rint(rate / unit) * unit
        elif objective.name == "poisson":
            near = np.rint(rate)
        else:
            near = _round_log(rate, step)
        table = np.column_stack([near, _round_log(mean, step), _round_log(weight, step), size])
        distinct, place = np.unique(table, axis=0, return_inverse=True)
        if len(distinct) <= _MOST_DISTINCT:
            break
    return _Rows(*distinct.T, place.ravel())


def _round_log(values: np.ndarray, step: float) -> np.ndarray:
    some = values > 0
    found = np.zeros(len(values))
    found[some] = np.exp(np.rint(np.log(values[some]) / step) * step)
    return found


def _choose_points(base: Distribution, rows: _Rows) -> np.ndarray:
    if base.objective.name == "gaussian":
        unit = np.sqrt(base.size)
        furthest = np.arcsinh(np.abs(rows.rate - rows.mean).max() / unit)
        return unit * np.sinh(np.linspace(-furthest, furthest, _POINTS + 1))
    ratio = rows.rate / rows.mean
    high = np.clip(ratio.max(), 3, _MOST_POINT)
    if base.objective.name == "gamma":
        return np.geomspace(max(ratio.min(), 1 / _MOST_POINT), high, _POINTS)
    return np.append(0.0, np.geomspace(_LEAST_POINT, high, _POINTS))


def _choose_levels(size: np.ndarray) -> np.ndarray:
    """A few sizes of prediction, or only one if there is too little data for more."""
    several = np.unique(np.quantile(size, LEVELS))
    return several if len(size) >= LEAST_ROWS * len(LEVELS) else several[:1]


def _nearness(size: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """How much each row takes from each level: a straight line between two, flat beyond them."""
    place = np.interp(size, levels, np.arange(len(levels)))
    return np.maximum(1 - np.abs(place[:, None] - np.arange(len(levels))), 0)


def _learn_shifts(
    usual: Distribution, rows: _Rows, near: np.ndarray, count: np.ndarray
) -> np.ndarray:
    """How far the average moves at each knot, by a penalised regression."""
    objective, found = usual.objective, np.zeros(near.shape[1])
    additive = objective.name == "gaussian"
    prior = (SHIFT_SD * (np.sqrt(usual.size) if additive else 1)) ** -2
    for _ in range(50):
        mean = usual._shift(rows.mean, near @ found)
        # The slope and information of a quasi-likelihood, whose link is the scale of the shifts
        change = np.ones(len(mean)) if additive else mean
        each = count * rows.weight * change / (objective.variance(mean) * usual.size)
        slope = near.T @ (each * (rows.rate - mean)) - prior * found
        curve = (near.T * (each * change)) @ near + prior * np.eye(len(found))
        step = np.linalg.solve(curve, slope)
        if not additive:
            step = np.clip(step, -1, 1)
        found = found + step
        if np.abs(step).max() < 1e-8 / np.sqrt(prior):
            break
    return found


def _learn_shares(
    table: np.ndarray, count: np.ndarray, near: np.ndarray, away: np.ndarray
) -> np.ndarray:
    """The most likely shares. A row for each level, each adding up to 1 and averaging nothing.

    There is one best answer, because the log likelihood is concave. An interior point method gets
    there in about 30 steps. The usual EM algorithm needs thousands, and until then it gives too
    much to distant points.
    """
    some = count > 0
    table, count, near = table[some], count[some] / count.sum(), near[some]
    levels, points = near.shape[1], len(away)
    number = levels * points
    table = table / np.maximum(table.max(axis=1, keepdims=True), 1e-300)
    columns = (near[:, :, None] * table[:, None, :]).reshape(len(table), number)
    each = np.kron(np.eye(levels), np.ones(points))
    limits = np.vstack([each, each * np.tile(away / np.abs(away).max(), levels)])
    wanted = np.repeat([1.0, 0.0], levels)
    share, bound, pull = np.full(number, 1 / points), np.ones(number), np.zeros(2 * levels)

    def longest(values: np.ndarray, step: np.ndarray) -> float:
        falls = step < 0
        return min(1.0, 0.95 * np.min(-values[falls] / step[falls], initial=np.inf))

    for _ in range(100):
        fit = np.maximum(columns @ share, 1e-300)
        slope = -columns.T @ (count / fit) + limits.T @ pull
        missed, gap = limits @ share - wanted, share @ bound
        if gap < 1e-7 and np.abs(missed).max() < 1e-9 and np.abs(slope - bound).max() < 1e-6:
            break
        scaled = columns * (np.sqrt(count) / fit)[:, None]
        target = 0.1 * gap / number
        curve = scaled.T @ scaled + np.diag(bound / share)
        whole = np.block([[curve, limits.T], [limits, -1e-13 * np.eye(2 * levels)]])
        step = np.linalg.solve(whole, -np.append(slope - target / share, missed))
        moved, turned = step[:number], step[number:]
        tighter = target / share - bound - bound / share * moved
        length = min(longest(share, moved), longest(bound, tighter))
        share, bound = share + length * moved, bound + length * tighter
        pull = pull + length * turned
    return share.reshape(levels, points)


def _log(chance: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(chance, 1e-300))
