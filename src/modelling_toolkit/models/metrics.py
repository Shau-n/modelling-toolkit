"""Summary statistics of predictions, all weighted by exposure."""

from __future__ import annotations

import numpy as np

from modelling_toolkit.models.objectives import Objective

_TIE = 1e-12


def summarise(
    objective: Objective,
    actual: np.ndarray,
    expected: np.ndarray,
    weight: np.ndarray,
    baseline: float,
) -> dict[str, float | None]:
    """Compare actual and expected rates per unit of weight.

    ``baseline`` is the training mean, which ``deviance_explained`` measures against.
    """
    deviance = objective.deviance(actual, expected, weight)
    null = objective.deviance(actual, np.full_like(expected, baseline), weight)
    total = float(expected @ weight)
    gini = None if actual.min() < 0 else gini_index(actual, expected, weight)
    best = None if gini is None else gini_index(actual, actual, weight)
    return {
        "actual_vs_expected": float(actual @ weight) / total if total > 0 else None,
        "deviance": deviance,
        "deviance_explained": 1 - deviance / null if null > 0 else None,
        "gini": gini,
        "gini_normalised": gini / best if gini is not None and best else None,
        "rmse": float(np.sqrt(np.average((actual - expected) ** 2, weights=weight))),
        "mae": float(np.average(np.abs(actual - expected), weights=weight)),
    }


def gini_index(actual: np.ndarray, score: np.ndarray, weight: np.ndarray) -> float | None:
    """How well the score ranks risks: 0 is random. Tied scores share one step of the curve.

    For a binary target, the normalised value equals 2 x AUC - 1.
    """
    total = float(actual @ weight)
    if total <= 0:
        return None
    order = np.argsort(score, kind="stable")
    ranked = score[order]
    # Multiplying and dividing by exposure leaves rounding noise, which must not break ties.
    steps = np.diff(ranked) > _TIE * np.abs(ranked[1:])
    group = np.empty(len(score), dtype=np.int64)
    group[order] = np.concatenate([[0], np.cumsum(steps)])
    share = np.bincount(group, weights=weight) / weight.sum()
    losses = np.bincount(group, weights=weight * actual) / total
    lorenz = np.cumsum(losses)
    area = float(np.sum(share * (lorenz - losses / 2)))
    return 1 - 2 * area
