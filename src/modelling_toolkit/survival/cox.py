"""The Cox model: relative risks from who ended, among those who could have, at each time.

Rows may start late, stop and start again, or belong to strata with a baseline each. Ties are
handled by Efron's method. A normal prior on each effect pulls it towards no effect when there is
little data (credibility), as in the GLM. Everything is worked out from sums over the rows at risk
at each time, so that the cost grows with the number of rows and not with the number of pairs.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.special import gammaln

_MOST_STEPS = 50
_CLOSE = 1e-9
_NUMBERS = 4_000_000  # held in memory at once for each block of endings
_LARGEST = 30.0  # keeps a relative risk from overflowing while the fit settles


class RiskSets:
    """Which rows are at risk at each time that something ended.

    ``first`` and ``last`` are positions among the distinct times: a row is at risk from ``first``
    up to but not including ``last``. Each stratum has times of its own.
    """

    def __init__(
        self,
        entry: np.ndarray,
        stop: np.ndarray,
        ended: np.ndarray,
        strata: np.ndarray | None = None,
    ) -> None:
        self.ended = ended
        strata = np.zeros(len(stop), dtype=int) if strata is None else strata
        values, place = np.unique(np.concatenate([entry, stop]), return_inverse=True)
        # A place for each time within each stratum, in order, so that strata never mix.
        begin, finish = (strata * len(values) + p for p in np.split(place, 2))
        self._places, self.at, self.count = np.unique(
            finish[ended], return_inverse=True, return_counts=True
        )
        self.times = values[self._places % len(values)]
        self.strata = self._places // len(values)
        self.first = np.searchsorted(self._places, begin, side="right")
        self.last = np.searchsorted(self._places, finish, side="right")

    def __len__(self) -> int:
        return len(self.times)

    def at_risk(self, weight: np.ndarray) -> np.ndarray:
        """The total weight at risk at each time."""
        size = len(self)
        # Added up from the end, so that small totals there are not lost in rounding.
        total = np.bincount(self.last, weight, size + 1)[::-1].cumsum()[::-1][1:]
        late = self.first > 0
        if late.any():
            total = total - np.bincount(self.first[late], weight[late], size + 1)[::-1].cumsum()[
                ::-1
            ][1:]  # fmt: skip
        return total

    @cached_property
    def order(self) -> np.ndarray:
        """Each ending's time, and its place among those that share it."""
        return np.repeat(np.arange(len(self)), self.count)

    @cached_property
    def share(self) -> np.ndarray:
        """Efron: how much of the tied endings has already left, for each ending in turn."""
        start = np.repeat(np.cumsum(self.count) - self.count, self.count)
        return (np.arange(len(self.order)) - start) / self.count[self.order]

    def denominators(self, weight: np.ndarray) -> np.ndarray:
        """The weight at risk for each ending, with ties by Efron's method."""
        tied = np.bincount(self.at, weight[self.ended], len(self))
        found = self.at_risk(weight)[self.order] - self.share * tied[self.order]
        return np.maximum(found, 1e-300)

    def baseline(self, weight: np.ndarray) -> np.ndarray:
        """How much the cumulative hazard of a row with weight 1 rises at each time."""
        return np.bincount(self.order, 1 / self.denominators(weight), len(self))

    def counted(self, weight: np.ndarray) -> np.ndarray:
        """The rises for which all rows together are expected to end as often as they did.

        ``baseline`` is higher where many end at one time, because it lets each of them leave
        before the next. It is right for a chance, and this is right for a count.
        """
        return self.count / self.at_risk(weight)

    def passed(self, rises: np.ndarray) -> np.ndarray:
        """The total of ``rises`` over the times that each row is at risk."""
        total = np.concatenate([np.zeros((1, *rises.shape[1:])), np.cumsum(rises, axis=0)])
        return total[self.last] - total[self.first]


@dataclass(frozen=True)
class Sums:
    """The log partial likelihood, its slope and its curvature at one set of effects."""

    log_likelihood: float
    slope: np.ndarray
    curvature: np.ndarray


def sum_up(
    sets: RiskSets, x: sparse.csr_matrix, effects: np.ndarray, offset: np.ndarray,
    trend: np.ndarray | None = None,
) -> Sums:  # fmt: skip
    """``trend`` weights each time, for the test of whether effects change. It has mean zero."""
    eta = np.clip(x @ effects + offset, -_LARGEST * 10, _LARGEST * 10)
    eta = eta - eta.max(initial=0) if eta.max(initial=0) > _LARGEST else eta
    weight = np.exp(eta)
    below = sets.denominators(weight)
    size = x.shape[1]
    scale = np.ones(len(below)) if trend is None else trend[sets.order]
    # How much each row's own spread counts: its share of the risk, over the times it was at risk.
    rises = np.bincount(sets.order, scale / below, len(sets))
    tied = np.bincount(sets.order, scale * sets.share / below, len(sets))
    own = sets.passed(rises)
    own[sets.ended] -= tied[sets.at]
    inside = x.T @ x.multiply((weight * own)[:, None])
    curvature = inside.toarray() if sparse.issparse(inside) else np.asarray(inside)
    between = np.zeros((size, size))
    for rows, means in _means(sets, x, weight, below):
        between += (means * scale[rows, None]).T @ means
    curvature -= between
    marked = np.zeros(len(eta))
    marked[sets.ended] = 1.0 if trend is None else trend[sets.at]
    slope = x.T @ (marked - weight * own)
    fit = float((scale * -np.log(below)).sum() + (marked @ eta))
    return Sums(fit, np.asarray(slope).ravel(), curvature)


def _means(
    sets: RiskSets, x: sparse.csr_matrix, weight: np.ndarray, below: np.ndarray
) -> Iterator[tuple[slice, np.ndarray]]:
    """The average of each column over the rows at risk, for each ending, in blocks."""
    size, count = x.shape[1], len(sets)
    weighted = x.multiply(weight[:, None]).tocsr()
    rows = np.arange(x.shape[0])
    ones = np.ones(len(rows))

    def by_time(place: np.ndarray, chosen: np.ndarray) -> sparse.csr_matrix:
        picked = sparse.csr_matrix((ones[chosen], (place[chosen], rows[chosen])),
                                   shape=(count + 1, len(rows)))  # fmt: skip
        return (picked @ weighted).tocsr()

    leaving = by_time(sets.last, rows)
    late = np.flatnonzero(sets.first > 0)
    joining = by_time(sets.first, late) if len(late) else None
    ends = np.flatnonzero(sets.ended)
    tied = sparse.csr_matrix((ones[ends], (sets.at, ends)), shape=(count, len(rows))) @ weighted
    tied = tied.tocsr()
    starts = np.cumsum(sets.count) - sets.count  # the first ending at each time
    # From the last time back to the first, as rows join the risk set.
    total = np.zeros(size)
    step = max(1, _NUMBERS // max(size, 1) // 2)
    for stop in range(count, 0, -step):
        start = max(0, stop - step)
        change = leaving[start + 1 : stop + 1].toarray()
        if joining is not None:
            change -= joining[start + 1 : stop + 1].toarray()
        sums = total + np.cumsum(change[::-1], axis=0)[::-1]
        total = sums[0].copy()
        inside = slice(starts[start], starts[stop - 1] + sets.count[stop - 1])
        times = sets.order[inside] - start
        means = sums[times]
        if (sets.count[start:stop] > 1).any():
            means = means - sets.share[inside, None] * tied[start:stop].toarray()[times]
        yield inside, means / below[inside, None]


@dataclass(frozen=True)
class CoxFit:
    effects: np.ndarray
    covariance: np.ndarray
    log_likelihood: float
    without: float  # the log likelihood with no effects
    steps: int


def fit_cox(
    sets: RiskSets, x: sparse.csr_matrix, prior: float, offset: np.ndarray | None = None,
    start: np.ndarray | None = None, most: int = _MOST_STEPS,
) -> CoxFit:  # fmt: skip
    """The most likely effects under a normal prior with precision ``prior``, by Newton's method."""
    offset = np.zeros(x.shape[0]) if offset is None else offset
    effects = np.zeros(x.shape[1]) if start is None else start.copy()
    sums = sum_up(sets, x, effects, offset)
    without = sums.log_likelihood if start is None else np.nan

    def score(found: Sums, at: np.ndarray) -> float:
        return found.log_likelihood - 0.5 * prior * float(at @ at)

    best, steps = score(sums, effects), 0
    for steps in range(1, most + 1):  # noqa: B007
        slope = sums.slope - prior * effects
        move = invert(sums.curvature, prior) @ slope
        gain = float(move @ slope)
        if gain < _CLOSE * (abs(best) + 1):
            break
        for _ in range(20):
            tried = effects + move
            found = sum_up(sets, x, tried, offset)
            if score(found, tried) >= best - 1e-10 * abs(best):
                break
            move = move / 2
        effects, sums, best = tried, found, score(found, tried)
    return CoxFit(effects, invert(sums.curvature, prior), sums.log_likelihood, without, steps)


def invert(curvature: np.ndarray, prior: float) -> np.ndarray:
    """The inverse, leaving out directions that change nothing, such as a feature's levels all
    rising together, which only a prior can settle."""  # fmt: skip
    values, vectors = np.linalg.eigh(curvature)
    largest = max(values[-1], 1e-300) if len(values) else 1.0
    kept = np.maximum(values, 0) + prior
    known = kept > max(1e-10 * largest, 1e-300)
    return (vectors[:, known] / kept[known]) @ vectors[:, known].T


def robust_covariance(
    sets: RiskSets, x: sparse.csr_matrix, fit: CoxFit, offset: np.ndarray, subject: np.ndarray
) -> np.ndarray:
    """The covariance when rows of one subject may go together (Lin and Wei, 1989)."""
    seen, expected = _residuals(sets, x, fit.effects, offset)
    together = _add_up(seen - expected, subject)
    return fit.covariance @ (together.T @ together) @ fit.covariance


def _add_up(rows: np.ndarray, group: np.ndarray) -> np.ndarray:
    total = np.zeros((group.max() + 1, rows.shape[1]))
    np.add.at(total, group, rows)
    return total


def _residuals(
    sets: RiskSets, x: sparse.csr_matrix, effects: np.ndarray, offset: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """What each row adds to the slope: from its own ending, and from the time it was at risk."""
    eta = x @ effects + offset
    weight = np.exp(np.clip(eta - max(eta.max() - _LARGEST, 0), -300, None))
    below = sets.denominators(weight)
    size, count = x.shape[1], len(sets)
    rise, tied = np.zeros((count, size)), np.zeros((count, size))
    middle = np.zeros((count, size))
    for rows, means in _means(sets, x, weight, below):
        at = sets.order[rows]
        share = means / below[rows, None]
        np.add.at(rise, at, share)
        np.add.at(tied, at, share * sets.share[rows, None])
        np.add.at(middle, at, means / sets.count[at, None])
    own = sets.passed(np.bincount(sets.order, 1 / below, count))
    own[sets.ended] -= np.bincount(sets.order, sets.share / below, count)[sets.at]
    around = sets.passed(rise)
    around[sets.ended] -= tied[sets.at]
    expected = x.multiply((weight * own)[:, None]).toarray() - weight[:, None] * around
    seen = np.zeros_like(expected)
    seen[sets.ended] = x[sets.ended].toarray() - middle[sets.at]
    return seen, expected


def test_changes(
    sets: RiskSets, x: sparse.csr_matrix, fit: CoxFit, offset: np.ndarray, owners: np.ndarray,
    trend: np.ndarray, prior: float,
) -> list[tuple[str, float, int]]:  # fmt: skip
    """Whether each feature's effect changes with time: a statistic and its degrees of freedom.

    This is the score test of an extra effect that grows with ``trend`` (Grambsch and Therneau,
    1994, without their approximation that the spread of the features is the same at all times).
    ``owners`` names the feature that each column belongs to, and "" stands for all of them.
    """
    plain = sum_up(sets, x, fit.effects, offset)
    once = sum_up(sets, x, fit.effects, offset, trend)
    twice = sum_up(sets, x, fit.effects, offset, trend**2)
    settle = invert(plain.curvature, prior)
    slope = once.slope - once.curvature @ settle @ plain.slope
    spread = twice.curvature - once.curvature @ settle @ once.curvature
    found = []
    for name in ["", *dict.fromkeys(owners.tolist())]:
        chosen = np.ones(len(owners), bool) if name == "" else owners == name
        values, vectors = np.linalg.eigh(spread[np.ix_(chosen, chosen)])
        kept = values > 1e-8 * max(values.max(initial=0), 1e-300)
        along = vectors[:, kept].T @ slope[chosen]
        found.append((name, float((along**2 / values[kept]).sum()), int(kept.sum())))
    return found


test_changes.__test__ = False  # pytest would otherwise run it as a test, because of its name


# --- Frailty: a risk that rows of one group share -------------------------------------------------


@dataclass(frozen=True)
class Frailty:
    """Gamma frailties with mean 1 and this variance. ``ended`` and ``hazard`` add up each group."""

    variance: float
    ended: np.ndarray
    hazard: np.ndarray
    gain: float  # in log likelihood over having none

    @property
    def level(self) -> np.ndarray:
        return (self.ended + 1 / self.variance) / (self.hazard + 1 / self.variance)


def fit_frailty(
    sets: RiskSets, x: sparse.csr_matrix, prior: float, group: np.ndarray, most: int = 500
) -> tuple[CoxFit, Frailty | None]:
    """Alternate between the effects, the hazard of each group and the variance between groups."""
    from scipy.optimize import minimize_scalar

    size = group.max() + 1
    ended = np.bincount(group[sets.ended], minlength=size).astype(float)
    alone = fit_cox(sets, x, prior)

    def hazards(effects: np.ndarray, level: np.ndarray) -> tuple[np.ndarray, float]:
        """Each group's total hazard before its frailty, and the endings' part of the likelihood."""
        weight = np.exp(x @ effects)
        below = sets.denominators(weight * level[group])
        rises = np.bincount(sets.order, 1 / below, len(sets))
        own = np.bincount(group, weight * sets.passed(rises), size)
        # Each ending adds the log of its own hazard. Ties share the rise at their time.
        each = np.log(rises[sets.at] / sets.count[sets.at]) + (x @ effects)[sets.ended]
        return own, float(each.sum())

    def marginal(log_variance: float, hazard: np.ndarray) -> float:
        shape = np.exp(-log_variance)
        return float(
            (gammaln(ended + shape) - gammaln(shape) + shape * np.log(shape)
             - (ended + shape) * np.log(hazard + shape)).sum()
        )  # fmt: skip

    level = np.ones(size)
    hazard, endings = hazards(alone.effects, level)
    base = endings - hazard.sum()
    fit, log_variance, before = alone, np.log(0.5), -np.inf
    for _ in range(most):
        found = minimize_scalar(
            lambda v, h=hazard: -marginal(v, h), bounds=(-12, 4), method="bounded",
            options={"xatol": 1e-6},
        )  # fmt: skip
        log_variance = float(found.x)
        shape = np.exp(-log_variance)
        level = (ended + shape) / (hazard + shape)
        fit = fit_cox(sets, x, prior, np.log(level)[group], fit.effects, most=2)
        hazard, endings = hazards(fit.effects, level)
        now = endings + marginal(log_variance, hazard)
        if abs(now - before) < 1e-7 * (abs(now) + 1):
            break
        before = now
    if log_variance < -9 or now <= base:
        return alone, None
    offset = np.log(level)[group]
    settled = fit_cox(sets, x, prior, offset, fit.effects)
    # Not knowing the frailties leaves less known about the effects (Louis, 1982).
    parts = _add_up(_residuals(sets, x, settled.effects, offset)[1], group)
    lost = (parts / (ended + shape)[:, None]).T @ parts
    curvature = sum_up(sets, x, settled.effects, offset).curvature - lost
    settled = CoxFit(settled.effects, invert(curvature, prior), now, base, settled.steps)
    return settled, Frailty(float(np.exp(log_variance)), ended, hazard, now - base)
