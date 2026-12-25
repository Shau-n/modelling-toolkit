"""What chance alone can do: ranges for actual totals, and simulated totals.

Every total is treated as a Poisson number of equal amounts, whose size is the variance divided by
the mean. That is exact for claim counts. For amounts it matches the mean and the variance, never
goes below zero, and still gives an upper limit for a group with no claims.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaincinv
from scipy.stats import chi2, norm

LEVEL = 0.95
# Fixed, so that a chart never changes. Data made with a seed of 0 would share its random numbers.
SEED = 7_304_511
_TINY = 1e-300


def likely_totals(
    actual: np.ndarray, expected: np.ndarray, variance: np.ndarray, *, signed: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The averages that each actual total is consistent with, at ``LEVEL``.

    ``variance`` is that of the actual total. ``signed`` is for targets that can be negative, which
    get a plain margin either side. A group with nothing expected has no range.
    """
    actual, expected, variance = (np.asarray(v, dtype=float) for v in (actual, expected, variance))
    tail = (1 - LEVEL) / 2
    if signed:
        margin = norm.isf(tail) * np.sqrt(variance)
        return actual - margin, actual + margin
    usable = expected > 0
    size = np.maximum(np.where(usable, variance, 1) / np.where(usable, expected, 1), _TINY)
    count = np.maximum(actual, 0) / size
    low = np.where(count > 0, size * gammaincinv(np.maximum(count, _TINY), tail), 0)
    high = size * gammaincinv(count + 1, 1 - tail)
    return np.where(usable, low, np.nan), np.where(usable, high, np.nan)


def simulate_totals(
    mean: np.ndarray, variance: np.ndarray, times: int, *, signed: bool = False
) -> np.ndarray:
    """``times`` sets of totals with this mean and variance, one set to a row."""
    rng = np.random.default_rng(SEED)
    shape = (times, len(mean))
    if signed:
        return rng.normal(mean, np.sqrt(variance), shape)
    size = np.where(mean > 0, variance / np.maximum(mean, _TINY), 1)
    size = np.maximum(size, 1e-9 * np.maximum(mean, _TINY))  # numpy's limit for a Poisson mean
    return size * rng.poisson(np.maximum(mean, 0) / size, shape)


@dataclass(frozen=True)
class TypicalGap:
    """The usual distance between actual and expected across the bands of one feature.

    ``low`` and ``high`` hold what chance alone gives at ``LEVEL``, and ``chance`` is how often it
    gives this much or more. ``beyond`` is what is left after taking off what chance gives.
    """

    size: float
    low: float
    high: float
    beyond: float
    chance: float


def typical_gap(gaps: np.ndarray, variance: np.ndarray, weight: np.ndarray) -> TypicalGap | None:
    """The root mean square of ``gaps`` around their weighted average.

    By chance, its square is close to a scaled chi-square, matched here on its mean and variance.
    """
    share = weight / weight.sum()
    if len(gaps) < 2:
        return None
    square = float(share @ (gaps - share @ gaps) ** 2)
    part = share * variance
    middle = float(share @ part)
    mean = float(part.sum() - middle)
    spread = 2 * float(np.sum(part**2) - 2 * share @ part**2 + middle**2)
    if mean <= 0 or spread <= 0:
        return None
    scale, freedom = spread / (2 * mean), 2 * mean**2 / spread
    tail = (1 - LEVEL) / 2
    low, high = np.sqrt(scale * chi2.ppf([tail, 1 - tail], freedom))
    return TypicalGap(
        square**0.5, float(low), float(high), max(square - mean, 0) ** 0.5,
        float(chi2.sf(square / scale, freedom)),
    )  # fmt: skip
