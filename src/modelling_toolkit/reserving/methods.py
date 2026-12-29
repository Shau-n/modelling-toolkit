"""The reserving methods: each projects a triangle to its final cost."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t

from modelling_toolkit.reserving.triangles import increments, latest_values

_LEAST_GROWTH = 1e-6  # from one age to the next, to have a log worth fitting
_LEAST_FADE = 0.05  # with a slower fade, the tail depends on growth far beyond any triangle
_FURTHEST = 1000  # ages past the oldest, by when nothing is left


@dataclass(frozen=True)
class Development:
    """How a triangle develops, by the chain ladder.

    ``factors[j]`` takes the running total at age ``j`` to age ``j + 1``.
    """

    factors: np.ndarray
    variances: np.ndarray  # Mack's sigma squared
    weights: np.ndarray  # for each factor, the total it was averaged over
    tail: float
    used: np.ndarray | None = None  # which steps were averaged, by origin and age

    @property
    def developed(self) -> np.ndarray:
        """The share of the final cost that is known at each age."""
        after = np.append(self.factors, self.tail)[::-1].cumprod()[::-1]
        return np.divide(1, after, out=np.zeros_like(after), where=after != 0)


@dataclass(frozen=True)
class Projection:
    """``values`` is the completed triangle, before the tail."""

    values: np.ndarray
    ultimate: np.ndarray


def used_links(values: np.ndarray, recent: int | None) -> np.ndarray:
    """Which steps from one age to the next are averaged: all, or those of the latest periods."""
    known = ~np.isnan(values[:, 1:])
    if recent is None:
        return known
    rows, columns = np.indices(known.shape)
    # An origin's age is counted from the latest diagonal, wherever that is in the array.
    ends = (~np.isnan(values)).sum(axis=1) + np.arange(len(values))
    return known & (rows + columns + 2 > ends.max() - recent)


def develop(values: np.ndarray, recent: int | None = None, tail: float = 1.0) -> Development:
    """Volume-weighted factors and their variances (Mack, 1993)."""
    used = used_links(values, recent)
    before, after = np.where(used, values[:, :-1], 0), np.where(used, values[:, 1:], 0)
    weights = before.sum(axis=0)
    factors = np.divide(after.sum(axis=0), weights, out=np.ones_like(weights), where=weights > 0)
    ratios = np.divide(after, before, out=np.zeros_like(after), where=before > 0)
    squares = (before * (ratios - factors) ** 2 * (before > 0)).sum(axis=0)
    spare = ((before > 0).sum(axis=0) - 1).clip(min=0)
    variances = np.divide(squares, spare, out=np.full_like(squares, np.nan), where=spare > 0)
    for j in np.flatnonzero(np.isnan(variances)):  # too few origins to measure, as Mack suggests
        if j >= 2 and variances[j - 2] > 0:
            one, two = variances[j - 1], variances[j - 2]
            variances[j] = min(one**2 / two, one, two)
        else:
            variances[j] = variances[j - 1] if j else 0.0
    return Development(factors, variances, weights, tail, used)


@dataclass(frozen=True)
class Decay:
    """Growth of ``exp(start - speed * age)`` from each age to the next, which fades to nothing."""

    start: float
    speed: float
    ages: np.ndarray  # the ages it was fitted to
    tail: float  # all growth after the oldest age

    def growth(self, ages: np.ndarray) -> np.ndarray:
        return np.exp(self.start - self.speed * np.asarray(ages, dtype=float))


def fit_decay(factors: np.ndarray) -> Decay | None:
    """Continue the pattern of growth past the oldest age (Sherman, 1984).

    The log of growth is close to a straight line over age, once cost has started to settle. None
    if growth does not fade, or fewer than three ages have any.
    """
    ages = np.arange(1, len(factors) + 1)
    grew = factors > 1 + _LEAST_GROWTH
    if grew.sum() < 3:
        return None
    slope, start = np.polyfit(ages[grew], np.log(factors[grew] - 1), 1)
    if slope >= -_LEAST_FADE:
        return None
    after = np.arange(len(factors) + 1, len(factors) + 1 + _FURTHEST)
    tail = float(np.exp(np.log1p(np.exp(start + slope * after)).sum()))
    return Decay(float(start), float(-slope), ages[grew], tail)


def next_period_range(running: np.ndarray, ages: np.ndarray, development: Development) -> float:
    """How far cost in the next period can be from what the chain ladder expects, 95% of the time.

    ``running`` and ``ages`` are where each origin is now. The error is Mack's. Each variance comes
    from few origins, so the range uses a t distribution (Satterthwaite's approximation).
    """
    size = len(development.factors)
    growing = np.bincount(ages, weights=np.maximum(running, 0), minlength=size)[:size]
    weights = development.weights
    shared = np.divide(growing**2, weights, out=np.zeros(size), where=weights > 0)
    parts = development.variances * (growing + shared)
    if parts.sum() <= 0:
        return 0.0
    spare = np.maximum(development.used.sum(axis=0) - 1, 1)
    freedom = parts.sum() ** 2 / (parts**2 / spare).sum()
    return float(t.ppf(0.975, freedom) * np.sqrt(parts.sum()))


def chain_ladder(values: np.ndarray, development: Development) -> Projection:
    """Each origin's latest total, grown by the average factors."""
    complete = values.copy()
    for j, factor in enumerate(development.factors):
        ahead = np.isnan(complete[:, j + 1])
        complete[ahead, j + 1] = complete[ahead, j] * factor
    return Projection(complete, complete[:, -1] * development.tail)


def expected_cost(
    values: np.ndarray, development: Development, exposure: np.ndarray, expected: np.ndarray | None
) -> np.ndarray:
    """The cost per unit of exposure, by origin. Without one, the data's own average (Cape Cod)."""
    if expected is not None:
        return expected
    developed = _developed_now(values, development)
    average = latest_values(values).sum() / (exposure * developed).sum()
    return np.full(len(values), average)


def bornhuetter_ferguson(
    values: np.ndarray, development: Development, exposure: np.ndarray, expected: np.ndarray
) -> Projection:
    """What is known, plus the undeveloped share of the expected cost."""
    prior = exposure * expected
    developed = development.developed
    later = prior[:, None] * np.diff(developed, prepend=0)
    complete = fill_later(values, later)
    return Projection(complete, complete[:, -1] + prior * (1 - developed[-1]))


def average_cost(
    values: np.ndarray,
    count: np.ndarray,
    recent: int | None,
    tail: float,
    growth: float,
) -> tuple[Projection, np.ndarray, np.ndarray]:
    """Number of claims times average cost, one development period at a time.

    Also known as payments per claim incurred. ``growth`` is inflation per period, as 1.05.
    Returns the projection, the final number of claims and the average cost at each age, in the
    money of the latest period.
    """
    claims = chain_ladder(count, develop(count, recent)).ultimate
    rows, columns = np.indices(values.shape)
    latest = ((~np.isnan(values)).sum(axis=1) + np.arange(len(values))).max() - 1
    money = growth ** (rows + columns - latest).astype(float)  # relative to the latest period
    known = ~np.isnan(values)
    if recent is not None:
        known &= rows + columns > latest - recent
    paid = np.where(known, increments(values) / money, 0).sum(axis=0)
    exposed = np.where(known, claims[:, None], 0).sum(axis=0)
    averages = np.divide(paid, exposed, out=np.zeros_like(paid), where=exposed > 0)
    complete = fill_later(values, claims[:, None] * averages * money)
    return Projection(complete, complete[:, -1] * tail), claims, averages


def fill_later(values: np.ndarray, later: np.ndarray) -> np.ndarray:
    """Add expected amounts for each future period to what is known."""
    steps = np.where(np.isnan(values), later, increments(values))
    return steps.cumsum(axis=1)


def _developed_now(values: np.ndarray, development: Development) -> np.ndarray:
    return development.developed[(~np.isnan(values)).sum(axis=1) - 1]


def mack_errors(
    values: np.ndarray, development: Development, projection: Projection
) -> tuple[np.ndarray, float]:
    """The standard error of each origin's reserve, and of the total (Mack, 1993).

    The tail factor is taken as known, so its own uncertainty is not included.
    """
    factors, variances, weights = development.factors, development.variances, development.weights
    ultimate = projection.ultimate
    each = np.divide(variances, factors**2, out=np.zeros_like(factors), where=factors != 0)
    estimation = np.divide(each, weights, out=np.zeros_like(each), where=weights > 0)
    ahead = np.isnan(values[:, 1:])
    process = np.divide(
        each, projection.values[:, :-1], out=np.zeros(ahead.shape),
        where=ahead & (projection.values[:, :-1] > 0),
    )  # fmt: skip
    shared = (ahead * estimation).sum(axis=1)
    squares = ultimate**2 * (process.sum(axis=1) + shared)
    # Origins share the same factors, so errors in those add up. A factor that two origins both
    # need is one that the older of them still needs.
    between = np.minimum.outer(shared, shared) * np.outer(ultimate, ultimate)
    total = squares.sum() + between.sum() - np.diag(between).sum()
    return np.sqrt(squares), float(np.sqrt(max(total, 0)))
