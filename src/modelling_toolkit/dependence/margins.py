"""One column at a time: the rank of each value as a share, and how to turn shares back into
amounts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from modelling_toolkit.dependence.pairs import Seen

STEP = 0.01  # a value shared by at least this share of rows is a step, not a chance match


@dataclass(frozen=True)
class Ranks:
    """The values that a column takes, and the share of rows at or below each."""

    values: np.ndarray
    share: np.ndarray

    def quantile(self, shares: np.ndarray) -> np.ndarray:
        place = np.searchsorted(self.share, shares, side="left")
        return self.values[np.minimum(place, len(self.values) - 1)]

    @property
    def steps(self) -> list[tuple[float, float, float]]:
        """Values that many rows share: each one, and the shares below and up to it."""
        below = np.concatenate([[0.0], self.share[:-1]])
        many = np.flatnonzero(self.share - below >= STEP)
        return [(float(self.values[i]), float(below[i]), float(self.share[i])) for i in many]


def rank(values: np.ndarray, cut_off: np.ndarray) -> tuple[Ranks, Seen]:
    """Where each value stands, allowing for those that were cut off at a limit.

    A value that many rows share, such as zero, takes up a range. So does one that was cut off, from
    its limit upwards. Limits are allowed for by the product-limit (Kaplan-Meier) estimate.
    """
    at, place = np.unique(values, return_inverse=True)
    ended = np.bincount(place, ~cut_off)
    every = np.bincount(place)
    at_risk = len(values) - np.concatenate([[0], np.cumsum(every)[:-1]])
    share = 1 - np.cumprod(1 - ended / at_risk)
    below = np.concatenate([[0.0], share[:-1]])
    many = share - below >= STEP
    middle = (share + below) / 2
    low, high = np.where(many, below, middle)[place], np.where(many, share, middle)[place]
    low, high = np.where(cut_off, share[place], low), np.where(cut_off, 1.0, high)
    # Past the last value that was seen in full, nothing more is known.
    low = np.minimum(low, 1 - 0.5 / len(values))
    return Ranks(at[ended > 0], share[ended > 0]), Seen(low, high)


def as_margin(name: str, given: Any) -> Any:
    """Turn what someone has for one risk into a function from shares to amounts.

    It can be the result of ``FitSeverity`` or ``EstimateReserves``, simulated amounts, an average
    and coefficient of variation, or a distribution from scipy.
    """
    if hasattr(given, "ppf"):
        return given.ppf
    if hasattr(given, "simulated") and hasattr(given, "by_origin"):  # Reserves
        if not given.simulated:
            raise ValueError(f"{name}: these reserves have no simulations to draw from.")
        chosen = "bayesian" if "bayesian" in given.simulated else "chain_ladder"
        return _from_draws(given.simulated[chosen].sum(axis=1))
    if hasattr(given, "limited_mean"):  # Severity
        return given.quantiles
    if isinstance(given, Mapping):
        if set(given) != {"mean", "cv"} or given["mean"] <= 0 or given["cv"] <= 0:
            raise ValueError(
                f"{name}: give an average and a coefficient of variation, both above 0, such as "
                '{"mean": 100, "cv": 0.12}.'
            )
        spread = np.sqrt(np.log1p(given["cv"] ** 2))
        return stats.lognorm(spread, scale=given["mean"] / np.exp(spread**2 / 2)).ppf
    draws = given.to_numpy() if isinstance(given, pl.Series) else np.asarray(given)
    if draws.ndim != 1 or draws.dtype.kind not in "iuf" or len(draws) < 100:
        raise TypeError(
            f"{name}: give at least 100 simulated amounts, an average and coefficient of variation "
            'such as {"mean": 100, "cv": 0.12}, a result of FitSeverity or EstimateReserves, or a '
            "distribution from scipy."
        )
    if not np.isfinite(draws).all():
        raise ValueError(f"{name}: some of the simulated amounts are missing or infinite.")
    return _from_draws(draws)


def average_of(given: Any) -> float:
    """The average of what ``as_margin`` takes, if its formula could be infinite, or else 0."""
    if hasattr(given, "ppf"):
        return float(given.mean()) if hasattr(given, "mean") else 0.0
    return float(given.limited_mean()) if hasattr(given, "limited_mean") else 0.0


def _from_draws(draws: np.ndarray) -> Any:
    ordered = np.sort(draws.astype(float))
    places = (np.arange(len(ordered)) + 0.5) / len(ordered)
    return lambda shares: np.interp(shares, places, ordered)
