"""Accelerated failure time models: a curve for how long things last, stretched by the features.

Unlike the Cox model, the curve goes on past the data. If ``z = (log t - eta) / sigma``, each curve
is given by its cumulative hazard in terms of z. The Weibull is also a proportional hazards model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr

_HALF_LOG_TAU = 0.5 * np.log(2 * np.pi)
_STEP = 1e-4
_LOOSE = 1e-4  # a precision that stops sigma growing without limit, and hardly changes it otherwise


def _weibull(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hazard = np.exp(np.minimum(z, 700))
    return hazard, z, np.ones_like(z)


def _lognormal(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    above = log_ndtr(-z)
    log_rise = -0.5 * z**2 - _HALF_LOG_TAU - above
    return -above, log_rise, np.exp(log_rise) - z


def _loglogistic(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.logaddexp(0, z), z - np.logaddexp(0, z), expit(-z)


# Each gives the cumulative hazard, the log of its slope in z, and the slope of that log.
CURVES: dict[str, Callable] = {
    "weibull": _weibull, "lognormal": _lognormal, "loglogistic": _loglogistic,
}  # fmt: skip


@dataclass(frozen=True)
class AcceleratedFit:
    """``effects`` holds the intercept, then the effect of each column on log time."""

    effects: np.ndarray
    log_sigma: float
    covariance: np.ndarray  # of the effects without the intercept, allowing for the others
    log_likelihood: float


def cumulative(curve: str, eta: np.ndarray, sigma: float, times: np.ndarray) -> np.ndarray:
    """The cumulative hazard at each time, for a middle ``eta`` on the scale of log time."""
    with np.errstate(divide="ignore"):
        z = (np.log(times) - eta) / sigma
    return np.where(times > 0, CURVES[curve](np.maximum(z, -700))[0], 0.0)


def fit_accelerated(
    curve: str, x: sparse.csr_matrix, entry: np.ndarray, stop: np.ndarray, ended: np.ndarray,
    prior: float,
) -> AcceleratedFit:  # fmt: skip
    """Maximum likelihood under the same normal prior on each effect as the Cox model."""
    shape = CURVES[curve]
    x = sparse.hstack([sparse.csr_matrix(np.ones((x.shape[0], 1))), x]).tocsr()
    size = x.shape[1]
    # Time in units of its usual length, so that the search starts near the answer.
    unit = float(np.log(stop).mean())
    log_stop, event = np.log(stop) - unit, ended.astype(float)
    late = entry > 0
    log_entry, late_x = np.log(entry[late]) - unit, x[late]
    pull = np.concatenate([[0.0], np.full(size - 1, prior), [_LOOSE]])

    def cost(values: np.ndarray) -> tuple[float, np.ndarray]:
        effects, log_sigma = values[:-1], values[-1]
        sigma = np.exp(log_sigma)
        z = (log_stop - x @ effects) / sigma
        hazard, log_rise, bend = shape(z)
        rise = np.exp(np.minimum(log_rise, 700))
        total = (event * (log_rise - log_sigma) - hazard).sum()
        by_z = event * bend - rise
        slope = -(x.T @ by_z) / sigma
        by_sigma = -(by_z @ z) - event.sum()
        if late.any():
            z = (log_entry - late_x @ effects) / sigma
            hazard, log_rise, _ = shape(z)
            rise = np.exp(np.minimum(log_rise, 700))
            total += hazard.sum()
            slope -= late_x.T @ rise / sigma
            by_sigma -= rise @ z
        gradient = np.append(slope, by_sigma) - pull * values
        return -(total - 0.5 * (pull * values**2).sum()), -gradient

    rate = event.sum() / np.exp(log_stop).sum()
    first = np.zeros(size + 1)
    first[0] = -np.log(max(rate, 1e-12))
    found = minimize(cost, first, jac=True, method="L-BFGS-B", options={"maxiter": 2000,
                     "maxfun": 4000, "ftol": 1e-13, "gtol": 1e-7})  # fmt: skip
    values = found.x
    if not np.isfinite(found.fun):
        raise ValueError(f"The {curve} curve could not be fitted to these times.")
    curvature = np.empty((size + 1, size + 1))
    for i in range(size + 1):
        move = np.eye(1, size + 1, i)[0] * _STEP
        curvature[i] = (cost(values + move)[1] - cost(values - move)[1]) / (2 * _STEP)
    curvature = (curvature + curvature.T) / 2
    # A few of Newton's steps finish what the search left.
    from modelling_toolkit.survival.cox import invert

    covariance = invert(curvature, 0.0)
    for _ in range(3):
        moved = values - covariance @ cost(values)[1]
        if cost(moved)[0] >= cost(values)[0]:
            break
        values = moved
    fit = -(cost(values)[0] - 0.5 * (pull * values**2).sum())
    # The density of the time itself, and not of its log.
    log_likelihood = fit - float((event * np.log(stop)).sum())
    effects = values[:-1].copy()
    effects[0] += unit
    return AcceleratedFit(effects, float(values[-1]), covariance[1:-1, 1:-1], log_likelihood)
