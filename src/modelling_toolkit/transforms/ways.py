"""The transforms themselves: what each one learns, its arithmetic, and how to reverse it.

What a transform learns is JSON, so that a model can keep it. Amounts are divided by a typical size
first, so that the units of the data do not change a power or its stability.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, logit, ndtr, ndtri

_POWERS = (-3.0, 3.0)
_KNOTS = 1000  # places at which "uniform" and "normal" remember the data
_ALMOST_ZERO = 1e-8  # a power this small is a log
_LIKELIHOOD_DROP = 1.920729  # half of the 95% point of chi-squared with one degree of freedom


@dataclass(frozen=True)
class Way:
    """One kind of transform. ``learn`` returns what the other two functions need."""

    learn: Callable[[np.ndarray], dict[str, Any]]
    forward: Callable[[np.ndarray, dict[str, Any]], np.ndarray]
    back: Callable[[np.ndarray, dict[str, Any]], np.ndarray]
    needs: str = ""  # which values it cannot take, in words
    allows: Callable[[np.ndarray], np.ndarray] = np.isfinite
    # The log of the slope, which puts likelihoods on one scale. None if there is no smooth curve.
    log_slope: Callable[[np.ndarray, dict[str, Any]], np.ndarray] | None = None


@dataclass(frozen=True)
class Learned:
    """A transform and what it learned."""

    way: str
    learned: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, way: str, values: np.ndarray) -> Learned:
        """Learn from values, leaving out those it cannot take."""
        usable = values[np.isfinite(values)]
        return cls(way, WAYS[way].learn(usable[WAYS[way].allows(usable)]))

    def forward(self, values: np.ndarray) -> np.ndarray:
        """The new scale, with NaN for a value that the transform cannot take."""
        way = WAYS[self.way]
        with np.errstate(all="ignore"):
            known = np.isfinite(values) & way.allows(values)
            return np.where(known, way.forward(values, self.learned), np.nan)

    def back(self, values: np.ndarray) -> np.ndarray:
        """The original scale.

        A value beyond the most that a power can give is treated as that most.
        """
        with np.errstate(all="ignore"):
            return np.where(np.isnan(values), np.nan, WAYS[self.way].back(values, self.learned))

    def log_likelihood(self, values: np.ndarray) -> float:
        """How well a normal distribution fits the new scale, comparable between transforms."""
        moved = self.forward(values)
        slope = WAYS[self.way].log_slope(values, self.learned)
        return float(-0.5 * len(values) * np.log(moved.var()) + slope.sum())


# --- Powers ---------------------------------------------------------------------------------------


def power(values: np.ndarray, p: float) -> np.ndarray:
    """(x^p - 1) / p, which becomes log(x) at 0. ``expm1`` keeps the digits that p near 0 needs."""
    logs = np.log(values)
    return logs if abs(p) < _ALMOST_ZERO else np.expm1(p * logs) / p


def power_back(values: np.ndarray, p: float) -> np.ndarray:
    if abs(p) < _ALMOST_ZERO:
        return np.exp(values)
    # A power only reaches as far as -1/p, so anything further is at the end.
    return np.exp(np.log1p(np.maximum(p * values, -1.0)) / p)


def _two_sided(values: np.ndarray, p: float) -> np.ndarray:
    """Yeo and Johnson's power, which takes zero and negative values."""
    size = 1 + np.abs(values)
    return np.where(values >= 0, power(size, p), -power(size, 2 - p))


def _two_sided_back(values: np.ndarray, p: float) -> np.ndarray:
    return np.where(
        values >= 0,
        power_back(np.maximum(values, 0), p) - 1,
        1 - power_back(np.maximum(-values, 0), 2 - p),
    )


def _learn_power(name: str) -> Callable[[np.ndarray], dict[str, Any]]:
    """The power that comes closest to a normal distribution, with its 95% range."""

    def learn(values: np.ndarray) -> dict[str, Any]:
        size = _typical(values)
        if len(values) < 3 or np.ptp(values) == 0:
            return {"size": size, "power": 1.0, "low": None, "high": None}

        def miss(p: float) -> float:
            with np.errstate(all="ignore"):
                found = Learned(name, {"size": size, "power": p}).log_likelihood(values)
            return -found if np.isfinite(found) else np.inf

        low, high = _POWERS
        best = float(minimize_scalar(miss, bounds=_POWERS, method="bounded").x)
        most = miss(best) + _LIKELIHOOD_DROP
        ends = [
            float(brentq(lambda p: min(miss(p), 1e300) - most, *sorted((best, end)), xtol=1e-4))
            if miss(end) > most
            else end
            for end in (low, high)
        ]
        return {"size": size, "power": best, "low": ends[0], "high": ends[1]}

    return learn


def _typical(values: np.ndarray) -> float:
    """The median size of the values that are not zero."""
    sizes = np.abs(values[values != 0])
    return float(np.median(sizes)) if len(sizes) else 1.0


def _size_only(values: np.ndarray) -> dict[str, Any]:
    return {"size": _typical(values)}


# --- By rank --------------------------------------------------------------------------------------


def _learn_ranks(values: np.ndarray) -> dict[str, Any]:
    """The share of values below each of up to 1,000 places, counting half of those equal to it."""
    if not len(values):
        return {"at": [0.0], "share": [0.5]}
    at, counts = np.unique(values, return_counts=True)
    share = (np.cumsum(counts) - counts / 2) / len(values)
    if len(at) > _KNOTS:
        # Even steps on the normal scale keep every one of the values furthest out.
        wanted = ndtri(share)
        places = np.linspace(wanted[0], wanted[-1], _KNOTS)
        keep = np.unique(np.searchsorted(wanted, places).clip(0, len(at) - 1))
        at, share = at[keep], share[keep]
    return {"at": at.tolist(), "share": share.tolist()}


def _share_below(values: np.ndarray, learned: dict[str, Any]) -> np.ndarray:
    return np.interp(values, learned["at"], learned["share"])


def _at_share(shares: np.ndarray, learned: dict[str, Any]) -> np.ndarray:
    return np.interp(shares, learned["share"], learned["at"])


# --- The list -------------------------------------------------------------------------------------

_POSITIVE = {"needs": "values above 0", "allows": lambda x: x > 0}

WAYS: dict[str, Way] = {
    "none": Way(lambda x: {}, lambda x, _: x, lambda z, _: z, log_slope=lambda x, _: 0 * x),
    "log": Way(
        lambda x: {}, lambda x, _: np.log(x), lambda z, _: np.exp(z), **_POSITIVE,
        log_slope=lambda x, _: -np.log(x),
    ),
    "root": Way(
        lambda x: {}, lambda x, _: np.sqrt(x), lambda z, _: np.maximum(z, 0) ** 2,
        "values of 0 or more", lambda x: x >= 0,
        lambda x, _: -0.5 * np.log(4 * np.maximum(x, 1e-300)),
    ),
    "arcsinh": Way(
        _size_only, lambda x, k: np.arcsinh(x / k["size"]), lambda z, k: np.sinh(z) * k["size"],
        log_slope=lambda x, k: -0.5 * np.log(x**2 + k["size"] ** 2),
    ),
    "box-cox": Way(
        _learn_power("box-cox"), lambda x, k: power(x / k["size"], k["power"]),
        lambda z, k: power_back(z, k["power"]) * k["size"], **_POSITIVE,
        log_slope=lambda x, k: (k["power"] - 1) * np.log(x / k["size"]) - np.log(k["size"]),
    ),
    "yeo-johnson": Way(
        _learn_power("yeo-johnson"), lambda x, k: _two_sided(x / k["size"], k["power"]),
        lambda z, k: _two_sided_back(z, k["power"]) * k["size"],
        log_slope=lambda x, k: np.sign(x) * (k["power"] - 1) * np.log1p(np.abs(x) / k["size"])
        - np.log(k["size"]),
    ),
    "logit": Way(
        lambda x: {}, lambda x, _: logit(x), lambda z, _: expit(z), "values between 0 and 1",
        lambda x: (x > 0) & (x < 1), lambda x, _: -np.log(x * (1 - x)),
    ),
    "uniform": Way(_learn_ranks, _share_below, _at_share),
    "normal": Way(
        _learn_ranks, lambda x, k: ndtri(_share_below(x, k)), lambda z, k: _at_share(ndtr(z), k)
    ),
}  # fmt: skip
