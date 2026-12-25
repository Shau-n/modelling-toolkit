"""Severity curves: five for ordinary claims, joined to a generalised Pareto tail for large ones.

Amounts are in units of the median claim. Parameters are rows of an array, so that one call can work
out a curve and the draws that give its range. All are on a scale without limits (mostly logs).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import expit

# The family, the number of parameters, and what they mean to scipy: any shapes, then the scale.
# The Pareto's scale is given relative to its shape, and the Burr's second shape through the weight
# of its tail. Otherwise two parameters can move together without changing the curve, which spoils
# the ranges.
CURVES: dict[str, tuple[Any, int, Callable]] = {
    "lognormal": (stats.lognorm, 2, lambda a, b: (np.exp(b), 0, np.exp(a))),
    "gamma": (stats.gamma, 2, lambda a, b: (np.exp(b), 0, np.exp(a))),
    "weibull": (stats.weibull_min, 2, lambda a, b: (np.exp(b), 0, np.exp(a))),
    "pareto": (stats.lomax, 2, lambda a, b: (np.exp(b), 0, np.exp(a + b))),
    "burr": (stats.burr12, 3, lambda a, b, c: (np.exp(b), np.exp(c - b), 0, np.exp(a))),
}

_NODES, _NODE_WEIGHTS = np.polynomial.legendre.leggauss(200)
_POWER = 4  # crowds the nodes towards zero, where most claims are

_quiet = np.errstate(over="ignore")  # a steep Burr curve overflows on its way to zero


@dataclass(frozen=True)
class Body:
    """One curve with its parameters. scipy's own version of this is slow to make."""

    family: Any
    arguments: tuple

    def log_density(self, amounts: np.ndarray) -> np.ndarray:
        return self.family.logpdf(amounts, *self.arguments)

    def share_below(self, amounts: np.ndarray | float) -> np.ndarray:
        return self.family.cdf(amounts, *self.arguments)

    def share_above(self, amounts: np.ndarray) -> np.ndarray:
        return self.family.sf(amounts, *self.arguments)

    def quantile(self, levels: np.ndarray) -> np.ndarray:
        return self.family.ppf(levels, *self.arguments)

    def mean(self) -> np.ndarray:
        return self.family.mean(*self.arguments)


@dataclass(frozen=True)
class SeverityCurve:
    """A curve below ``start`` and a tail above it, or one curve throughout if it is infinite.

    ``values`` has one row for each version of the curve: the curve's own parameters, then the
    share of claims in the tail (as log odds), and the tail's shape and log scale. Methods take a
    list of amounts and return an array of versions by amounts.
    """

    curve: str
    start: float
    values: np.ndarray

    @property
    def has_tail(self) -> bool:
        return np.isfinite(self.start)

    @cached_property
    def body(self) -> Body:
        family, count, arguments = CURVES[self.curve]
        return Body(family, arguments(*(self.values[:, [i]] for i in range(count))))

    def _tail(self):
        """The share of claims in the tail, and its shape and scale."""
        share, shape, scale = (self.values[:, [i]] for i in (-3, -2, -1))
        return expit(share), shape, np.exp(scale)

    @_quiet
    def share_above(self, amounts: np.ndarray) -> np.ndarray:
        amounts = np.atleast_1d(np.asarray(amounts, dtype=float))
        body = self.body
        if not self.has_tail:
            return body.share_above(amounts)
        share, shape, scale = self._tail()
        below = 1 - (1 - share) * body.share_below(amounts) / body.share_below(self.start)
        above = share * stats.genpareto.sf(np.maximum(amounts - self.start, 0), shape, scale=scale)
        return np.where(amounts <= self.start, below, above)

    @_quiet
    def quantile(self, levels: np.ndarray) -> np.ndarray:
        levels = np.atleast_1d(np.asarray(levels, dtype=float))
        body = self.body
        if not self.has_tail:
            return body.quantile(levels)
        share, shape, scale = self._tail()
        within = np.minimum(levels / (1 - share), 1)
        below = body.quantile(within * body.share_below(self.start))
        beyond = np.clip((levels - (1 - share)) / share, 0, 1)
        above = self.start + stats.genpareto.ppf(beyond, shape, scale=scale)
        return np.where(levels <= 1 - share, below, above)

    @_quiet
    def limited_mean(self, amounts: np.ndarray) -> np.ndarray:
        """The mean of each claim or the amount, whichever is smaller. It may be infinite."""
        amounts = np.atleast_1d(np.asarray(amounts, dtype=float))
        if not self.has_tail:
            unlimited = np.isinf(amounts)
            limited = self._body_area(np.where(unlimited, 1, amounts))
            return np.where(unlimited, self.body.mean(), limited)
        share, shape, scale = self._tail()
        low = np.minimum(amounts, self.start)
        # The area under the body's share_above, once it is cut off at the start of the tail.
        cut = self.body.share_below(self.start)
        below = low - (1 - share) / cut * (low - self._body_area(low))
        return below + share * _tail_area(np.maximum(amounts - self.start, 0), shape, scale)

    def _body_area(self, amounts: np.ndarray) -> np.ndarray:
        """The limited mean of the body's own curve, as the area under its survival function."""
        steps = (_NODES + 1) / 2
        weights = _NODE_WEIGHTS / 2 * _POWER * steps ** (_POWER - 1)
        body = self.body
        areas = [
            amount * (body.share_above(amount * steps**_POWER) @ weights) for amount in amounts
        ]
        return np.column_stack(areas)


def _tail_area(excess: np.ndarray, shape: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The limited mean of a generalised Pareto, which is infinite without a limit from shape 1."""
    shape = np.where(np.abs(shape) < 1e-6, 1e-6, shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        growth = np.log(np.maximum(1 + shape * excess / scale, 0))
        power = (
            1 - 1 / shape
        )  # the exponent of the area under (1 + shape * x / scale) ** (-1/shape)
        limited = np.where(
            np.abs(power) < 1e-9, scale * growth, scale / shape * np.expm1(power * growth) / power
        )
        mean = np.where(shape < 1, scale / (1 - shape), np.inf)
    beyond = np.isinf(excess) | (1 + shape * excess / scale <= 0)
    return np.where(beyond, mean, limited)
