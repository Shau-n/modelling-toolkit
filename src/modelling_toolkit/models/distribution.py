"""The distribution of results around a prediction, and a correction that assumes no shape.

An objective such as Poisson says how far results stray from what is expected. Real ones often stray
further, most of all in the tails: some policies are far worse than anything in the data can say.
Others stray less, so that very low results are rarer than the objective gives.

The correction lets each row have a hidden multiplier of its own. How multipliers are spread is
learned from the data as a list of points with a share each, so no shape is assumed for it (Laird,
1978). They average 1, so what is expected does not change, only the chance of straying from it. If
the target can be negative, they are amounts to add, and average 0.

Multipliers can only spread results out. So they go around a narrower version of the objective, if
that suits the data better: a smaller dispersion or, for counts, a binomial.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from scipy.special import gammainc, gammaincc
from scipy.stats import binom, gamma, norm, poisson

from modelling_toolkit.models.objectives import Objective

LEVELS = (0.05, 0.35, 0.65, 0.95)  # quantiles of the prediction
NARROWER = (1.0, 0.5, 0.25)  # sizes to try for what is left around each hidden multiplier
LEAST_ROWS = 500
_POINTS, _LEAST_POINT, _MOST_POINT = 60, 0.02, 1000.0
_LEAST_SHARE = 1e-6  # a point with less is dropped
_STEPS, _FOLDS = 300, 5
_CLEAR = 2.0  # standard errors of the gain on rows left out


@dataclass(frozen=True)
class Distribution:
    """How results are spread. ``size`` is the dispersion.

    For counts it is 1 for a Poisson, and less for a binomial.

    ``points`` are the hidden multipliers. ``shares`` has a row for each size of prediction in
    ``levels``, and predictions in between take some of both. The default is none.
    """

    objective: Objective
    size: float = 1.0
    points: tuple[float, ...] = ()
    shares: tuple[tuple[float, ...], ...] = ()
    levels: tuple[float, ...] = ()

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
        return cls(objective, saved["size"], tuple(saved["points"]), shares, tuple(saved["levels"]))

    def to_dict(self) -> dict[str, Any]:
        return {"size": self.size, "points": list(self.points),
                "shares": [list(row) for row in self.shares],
                "levels": list(self.levels)}  # fmt: skip

    def size_of(self, mean: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """What ``levels`` measures: the prediction, on a log scale if it is always positive."""
        if self.objective.name == "gaussian":
            return mean
        return np.log(
            np.maximum(mean * weight if self.objective.name == "poisson" else mean, 1e-300)
        )

    def _weights(self, mean: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """The share of each point, for each row."""
        near = _nearness(self.size_of(mean, weight), np.array(self.levels))
        return (near @ np.array(self.shares)).T

    def chances(
        self, rate: np.ndarray, mean: np.ndarray, weight: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The chances of less than ``rate``, of exactly that, and of more."""
        if not self.points:
            return self._chances(rate, mean, weight)
        total = np.zeros((3, len(rate)))
        for point, share in zip(self.points, self._weights(mean, weight), strict=True):
            total += share * np.array(self._chances(rate, self._move(mean, point), weight))
        return tuple(total)

    def likelihood(self, rate: np.ndarray, mean: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """The chance of each result, or its density if it is an amount."""
        if not self.points:
            return self._likelihood(rate, mean, weight)
        found = (self._likelihood(rate, self._move(mean, p), weight) for p in self.points)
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
    objective: Objective, rate: np.ndarray, mean: np.ndarray, weight: np.ndarray, seed: int
) -> tuple[Distribution, str]:
    """A corrected distribution if it suits rows left out clearly better, else the usual one.

    Also returns a note. ``mean`` is what is expected of rows that the model was not fitted on.
    """
    name = objective.name.capitalize() if objective.name != "gamma" else "gamma"
    usual = Distribution.usual(objective, rate, mean, weight)
    if len(rate) < LEAST_ROWS or usual.size <= 0:
        return usual, f"The {name} distribution was not checked, because there are too few rows."
    size = usual.size_of(mean, weight)
    rows = _merge(objective, rate, mean, weight, size)
    folds = np.random.default_rng(seed).integers(0, _FOLDS, len(rate))
    counts = np.array([np.bincount(rows.place, folds == k, len(rows.rate)) for k in range(_FOLDS)])
    whole = counts.sum(axis=0)
    before = _log(usual.likelihood(rows.rate, rows.mean, rows.weight))
    several = _choose_levels(size)

    def attempt(narrower: float, levels: np.ndarray) -> _Attempt:
        base = Distribution(objective, usual.size * narrower)
        points = _choose_points(base, rows)
        table = np.column_stack([
            base._likelihood(rows.rate, base._move(rows.mean, p), rows.weight) for p in points
        ])  # fmt: skip
        near = _nearness(rows.size, levels)
        learn = partial(_learn_shares, table, near=near, points=points, objective=objective)
        gains = np.array([
            _log((table * (near @ learn(count=whole - left_out))).sum(axis=1)) - before
            for left_out in counts
        ])  # fmt: skip
        total = float((counts * gains).sum())
        spare = (counts * gains**2).sum() - total**2 / len(rate)
        z = total / np.sqrt(max(spare, 1e-300))
        return _Attempt(total, z, narrower, base, points, levels, learn)

    best = max((attempt(each, several[:1]) for each in NARROWER), key=lambda one: one.gain)
    if len(several) > 1:
        best = max(best, attempt(best.narrower, several), key=lambda one: one.gain)
    if not best.z > _CLEAR:
        return usual, f"Results are spread as the {name} distribution gives, as far as can be told."
    points, shares = best.points, best.learn(count=whole)
    kept = shares.max(axis=0) > _LEAST_SHARE
    chosen = Distribution(
        objective, best.base.size, tuple(points[kept].tolist()),
        tuple(tuple(row) for row in _balance(shares[:, kept], points[kept], objective).tolist()),
        tuple(best.levels.tolist()),
    )  # fmt: skip
    return chosen, (
        f"Results are not spread as the {name} distribution gives, so the chance of each is "
        "corrected. Predictions do not change."
    )


@dataclass(frozen=True)
class _Attempt:
    """``gain`` is in log likelihood on rows left out, and ``z`` is in standard errors."""

    gain: float
    z: float
    narrower: float
    base: Distribution
    points: np.ndarray
    levels: np.ndarray
    learn: Callable[..., np.ndarray]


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
    """Within about 2%, which makes a large file as quick as a small one."""
    if objective.name == "gaussian":  # only the gap matters
        rate, mean = rate - mean, np.zeros(len(mean))
        step = 0.01 * max(rate.std(), 1e-300)
        near = np.rint(rate / step) * step
    elif objective.name == "gamma":  # only the ratio
        rate, mean = rate / mean, np.ones(len(mean))
        near = _round_log(rate)
    elif objective.name == "poisson":  # only the totals
        rate, mean, weight = rate * weight, mean * weight, np.ones(len(weight))
        near = np.rint(rate)
    else:
        near = _round_log(rate)
    step = max(np.ptp(size) / 15, 1e-300)
    size = np.rint(size / step) * step
    rows = np.column_stack([near, _round_log(mean), _round_log(weight), size])
    distinct, place = np.unique(rows, axis=0, return_inverse=True)
    return _Rows(*distinct.T, place.ravel())


def _round_log(values: np.ndarray, step: float = 0.02) -> np.ndarray:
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


def _learn_shares(
    table: np.ndarray, count: np.ndarray, near: np.ndarray, points: np.ndarray, objective: Objective
) -> np.ndarray:
    """Shares that make the results most likely, by the EM algorithm. A row for each level.

    It starts with most rows near "no difference", and stops early, so the result stays smooth.
    """
    some = count > 0
    table, count, near = table[some], count[some], near[some]
    if objective.name == "gaussian":
        far = np.abs(points) / np.median(np.abs(points))
    else:
        far = np.abs(np.log(np.maximum(points, _LEAST_POINT)))
    shares = _balance(np.tile(np.exp(-far), (near.shape[1], 1)), points, objective)
    for _ in range(_STEPS):
        likely = np.maximum((table * (near @ shares)).sum(axis=1), 1e-300)
        shares = _balance(
            shares * ((near * (count / likely)[:, None]).T @ table), points, objective
        )
    return shares


def _balance(shares: np.ndarray, points: np.ndarray, objective: Objective) -> np.ndarray:
    """The most likely shares that add up to 1 and leave the average alone (Owen, 1988)."""
    shares = shares / shares.sum(axis=1, keepdims=True)
    away = points if objective.name == "gaussian" else points - 1
    low = np.full(len(shares), -1 / away.max() * (1 - 1e-9))
    high = np.full(len(shares), -1 / away.min() * (1 - 1e-9))
    for _ in range(50):  # the average falls as ``pull`` rises
        pull = (low + high) / 2
        above = (shares * away / (1 + pull[:, None] * away)).sum(axis=1) > 0
        low, high = np.where(above, pull, low), np.where(above, high, pull)
    shares = shares / (1 + ((low + high) / 2)[:, None] * away)
    return shares / shares.sum(axis=1, keepdims=True)


def _log(chance: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(chance, 1e-300))
