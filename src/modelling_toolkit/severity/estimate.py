"""Fit a severity curve by maximum likelihood, allowing for deductibles and limits."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import logit

from modelling_toolkit.severity.curves import SeverityCurve

# Chosen on ten public sets of claims. See docs/design/claim_sizes.md.
TAIL_SHARE = 0.05
FEWEST_IN_TAIL = 30
FEWEST_FOR_TAIL = 100
SHAPE_PRIOR = (0.3, 0.25)

# Stops parameters from growing without limit when a curve turns into a simpler one, such as a
# Pareto with no tail.
_LOOSE_PRIOR = 5.0
_PROPOSALS = 4000
_AT_ONCE = 2_000_000  # numbers held in memory while drawing
_SPREAD = 1.3  # draws are proposed a little too widely, then thinned to match the likelihood
_FREEDOM = 5
_IMPOSSIBLE = 1e10


@dataclass(frozen=True)
class Claims:
    """Distinct claims, each with how often it occurs.

    ``amount`` is the full loss. ``censored`` marks one that reached its limit, so that only a
    minimum is known. A loss below ``deductible`` would not have been recorded.
    """

    amount: np.ndarray
    deductible: np.ndarray
    censored: np.ndarray
    count: np.ndarray

    @classmethod
    def of(cls, amount: np.ndarray, deductible: np.ndarray, censored: np.ndarray) -> Claims:
        rows = np.column_stack([amount, deductible, censored])
        distinct, count = np.unique(rows, axis=0, return_counts=True)
        return cls(distinct[:, 0], distinct[:, 1], distinct[:, 2] > 0, count.astype(float))

    def where(self, keep: np.ndarray) -> Claims:
        return Claims(*(x[keep] for x in (self.amount, self.deductible, self.censored, self.count)))

    def scaled(self, size: float) -> Claims:
        return Claims(self.amount / size, self.deductible / size, self.censored, self.count)


@dataclass(frozen=True)
class Peak:
    """The most likely parameters, their log likelihood, and the inverse curvature around them."""

    best: np.ndarray
    log_likelihood: float
    covariance: np.ndarray
    cost: Callable[[np.ndarray], np.ndarray]


def tail_start(claims: Claims) -> float:
    """The amount above which claims are large: the top 5%, but at least 30.

    Claims that reached their limit are not counted, because their size is not known.
    """
    known = claims.where(~claims.censored)
    total = known.count.sum()
    if total < FEWEST_FOR_TAIL:
        return np.inf
    order = np.argsort(-known.amount)
    above = np.cumsum(known.count[order])
    wanted = max(TAIL_SHARE * total, FEWEST_IN_TAIL)
    # Claims equal to the start belong below it, so take the amount after the last one wanted.
    place = min(np.searchsorted(above, wanted) + 1, len(above) - 1)
    return float(known.amount[order][place])


def fit_body(claims: Claims, curve: str, start: float) -> Peak | None:
    """Fit a curve to claims up to ``start``, and the share of claims beyond it."""
    known = ~claims.censored
    split = np.isfinite(start)
    in_tail = claims.amount > start
    at_once = claims.deductible < start  # a higher deductible says nothing about the body
    inside, weight = claims.where(at_once), claims.count[at_once]
    exact, large = known[at_once], in_tail[at_once]

    def log_likelihood(values: np.ndarray) -> float:
        # The tail's own parameters do not matter below its start.
        row = np.concatenate([values, [0.0, 0.0]]) if split else values
        version = SeverityCurve(curve, start, row[None, :])
        body = version.body
        seen = np.log(version.share_above(inside.deductible)[0])
        small = exact & ~large
        parts = np.zeros(len(weight))
        parts[small] = body.log_density(inside.amount[small])[0]
        if split:
            share = version.share_above([start])[0, 0]
            parts[small] += np.log1p(-share) - np.log(body.share_below(start)[0, 0])
            parts[large] = np.log(share)
        cut = ~exact & ~large
        parts[cut] = np.log(version.share_above(inside.amount[cut])[0])
        return float(weight @ (parts - seen))

    logs = np.log(claims.amount)
    middle = np.average(logs, weights=claims.count)
    spread = max(np.sqrt(np.average((logs - middle) ** 2, weights=claims.count)), 0.05)
    first = {
        "lognormal": [middle, np.log(spread)],
        "gamma": [middle, 0.0],
        "weibull": [middle, -np.log(spread)],
        "pareto": [middle, 1.0],
        "burr": [middle, np.log(1.5 / spread), np.log(1.5 / spread)],
    }[curve]
    if split:
        first = [*first, logit(np.average(in_tail, weights=claims.count))]
    return _climb(log_likelihood, np.array(first), np.zeros(len(first)), _LOOSE_PRIOR)


def fit_tail(claims: Claims, start: float, *, lean: bool = True) -> Peak | None:
    """Fit a generalised Pareto to the part of each claim above ``start``.

    ``lean=False`` leaves out the pull of the shape towards a typical value.
    """
    large = claims.where(claims.amount > start)
    excess = large.amount - start
    hidden = np.maximum(large.deductible - start, 0)
    exact = ~large.censored

    def log_likelihood(values: np.ndarray) -> np.ndarray:
        """For one set of parameters, or for many in rows."""
        shape, log_scale = values[..., [0]], values[..., [1]]
        shape = np.where(np.abs(shape) < 1e-6, 1e-6, shape)
        growth, unseen = (np.log1p(shape * x * np.exp(-log_scale)) for x in (excess, hidden))
        parts = (unseen - growth) / shape - exact * (growth + log_scale)
        return parts @ large.count

    middle, width = SHAPE_PRIOR if lean else (SHAPE_PRIOR[0], _LOOSE_PRIOR)
    size = np.log(np.average(excess, weights=large.count))
    first = np.array([middle, size + np.log(1 - middle)])
    return _climb(log_likelihood, first, np.array([middle, size]), np.array([width, _LOOSE_PRIOR]))


def _climb(log_likelihood: Callable, first: np.ndarray, middle: np.ndarray, width) -> Peak | None:
    """Find the peak of the likelihood times a normal prior, or None if there is not one."""

    def cost(values: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            found = log_likelihood(values)
        penalty = 0.5 * np.sum(((values - middle) / width) ** 2, axis=-1)
        return np.where(np.isfinite(found), penalty - found, _IMPOSSIBLE)

    options = {"xatol": 1e-4, "fatol": 1e-4, "maxiter": 2000, "adaptive": True}
    result = minimize(cost, first, method="Nelder-Mead", options=options)
    if result.fun >= _IMPOSSIBLE:
        return None
    curvature = find_curvature(cost, result.x)
    try:
        covariance = np.linalg.inv(curvature)
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        return None
    return Peak(result.x, float(log_likelihood(result.x)), covariance, cost)


def find_curvature(cost: Callable, at: np.ndarray, step: float = 1e-3) -> np.ndarray:
    size = len(at)
    moves = np.eye(size) * step
    found = np.empty((size, size))
    for i in range(size):
        for j in range(i, size):
            a, b = moves[i], moves[j]
            corners = cost(at + a + b) - cost(at + a - b) - cost(at - a + b) + cost(at - a - b)
            found[i, j] = found[j, i] = corners / (4 * step**2)
    return found


def draw_body(peak: Peak, size: int, rng: np.random.Generator) -> np.ndarray:
    """Versions of the parameters that would also fit the claims, from a normal distribution."""
    return rng.multivariate_normal(peak.best, peak.covariance, size, method="cholesky")


def draw_tail(peak: Peak, claims: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """The same for the tail, whose ranges are lopsided.

    Versions are proposed from a wide Student t distribution, then kept in proportion to their
    likelihood.
    """
    wide = stats.multivariate_t(peak.best, _SPREAD**2 * peak.covariance, df=_FREEDOM)
    proposed = wide.rvs(_PROPOSALS, random_state=rng)
    parts = np.array_split(proposed, 1 + _PROPOSALS * claims // _AT_ONCE)
    support = -np.concatenate([peak.cost(part) for part in parts]) - wide.logpdf(proposed)
    weight = np.exp(support - support.max())
    return proposed[rng.choice(_PROPOSALS, size, p=weight / weight.sum())]
