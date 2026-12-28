"""Penalised regressions with the glum package, for the GLM and for interactions."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from modelling_toolkit.models.engines import Task, arguments_of
from modelling_toolkit.models.links import for_glum

_MOST_STEPS, _MOST_HALVINGS = 50, 20
_SETTLED = 1e-10  # stop when the loss falls by less than this share


@contextmanager
def one_blas_thread() -> Iterator[None]:
    """Keep numpy's and scipy's matrix routines to one thread, and leave glum's own alone.

    The matrices here have a row for each coefficient, so threads cost more than they save. They
    also compete with glum's threads, which made a GAM on 40,000 rows take five times as long.
    """
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        yield


def glum_settings() -> set[str]:
    import glum

    # These two belong to the objective. Passed here, they would change the fit but not predictions.
    return arguments_of(glum.GeneralizedLinearRegressor.__init__) - {"family", "link"}


@dataclass(frozen=True)
class Rules:
    """What the coefficients must satisfy: every row of ``matrix`` times them is at least 0.

    ``inward`` is a set of coefficients for which every row gives at least 1. A little of it takes
    a solution that is on an edge, give or take rounding, to the right side of it.
    """

    matrix: np.ndarray
    inward: np.ndarray


class Fitting:
    """Fits glum to blocks of columns, with the settings that every fit shares."""

    def __init__(self, task: Task, prior_sd: float, params: dict[str, Any]) -> None:
        self.task, self.prior_sd, self.params = task, prior_sd, params
        self.dispersion = dispersion(task)
        self._joined: tuple[list, np.ndarray, Any] | None = None

    def alpha(self, weight: np.ndarray) -> float:
        return float(self.dispersion / (self.prior_sd**2 * weight.sum()))

    def fit(
        self,
        blocks: list,
        without: np.ndarray | None = None,
        *,
        start: np.ndarray | None = None,
        penalty: np.ndarray | None = None,
        offset: np.ndarray | None = None,
        rules: Rules | None = None,
    ):
        """Fit to all rows, or leave some out by giving them no weight, which avoids a copy.

        With ``rules``, a fit that breaks none of them is the answer. If it does, the fit is
        repeated from there under the rules.

        Without those rows, a feature may have a single value. glum would divide by its spread,
        which is only rounding error, so such a feature is left out with coefficients of 0.
        """
        import glum

        task = self.task
        weight = task.weight if without is None else np.where(without, 0.0, task.weight)
        used, x = self._join(blocks, weight) if without is not None else self.join(blocks)
        family = {
            "gaussian": "normal", "poisson": "poisson", "gamma": "gamma", "binary": "binomial",
            "tweedie": glum.TweedieDistribution(task.objective.power or 1.5),
        }[task.objective.name]  # fmt: skip
        settings = {
            "family": family,
            "link": task.objective.link
            if task.objective.chosen_link is None
            else for_glum(task.objective.link),
            "alpha": self.alpha(weight),
            "l1_ratio": 0,
        }
        if start is not None:
            settings["start_params"] = start[np.append(True, used)]
        if penalty is not None:
            settings["P2"] = penalty[used]
        settings |= self.params
        model = glum.GeneralizedLinearRegressor(**settings)
        # Rows without weight have infinite variance
        with one_blas_thread(), np.errstate(divide="ignore"):
            model.fit(x, task.target, sample_weight=weight, offset=offset)
        coefficients = np.zeros(len(used))
        coefficients[used] = model.coef_
        if rules is not None and (rules.matrix @ coefficients).min(initial=0.0) < 0:
            if np.any(np.asarray(settings["l1_ratio"]) != 0):
                raise ValueError("monotone needs l1_ratio=0, which is the default.")
            strength = np.ones(len(used)) if penalty is None else penalty
            with one_blas_thread(), np.errstate(divide="ignore", invalid="ignore"):
                model.intercept_, coefficients[used] = _keep_rules(
                    replace(task, weight=weight), x, 0.0 if offset is None else offset,
                    np.append(model.intercept_, model.coef_),
                    settings["alpha"] * weight.sum() * strength[used], rules.matrix[:, used],
                )  # fmt: skip
            short = -(rules.matrix @ coefficients).min(initial=0.0)
            coefficients += short * (1 + 1e-9) * rules.inward
        model.coef_ = coefficients
        return model

    def join(self, blocks: list) -> tuple[np.ndarray, Any]:
        """Which columns vary, and those columns as one matrix. Kept for the next fit to them."""
        if self._joined is None or self._joined[0] is not blocks:
            self._joined = (blocks, *self._join(blocks, self.task.weight))
        return self._joined[1:]

    def _join(self, blocks: list, weight: np.ndarray) -> tuple[np.ndarray, Any]:
        import tabmat

        counted = np.flatnonzero(weight)
        varies = [_varies(block, weight, counted) for block in blocks]
        used = np.repeat(varies, [block.shape[1] for block in blocks])
        kept = [block for block, keep in zip(blocks, varies, strict=True) if keep]
        return used, tabmat.SplitMatrix(kept)


def working(task: Task, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First derivative of the log likelihood for each row, and its information."""
    target, weight, objective = task.target, task.weight, task.objective
    mean = objective.inverse_link(eta)
    if objective.link == "identity":
        steep = np.ones_like(mean)
    else:
        steep = mean if objective.link == "log" else mean * (1 - mean)
    variance = np.maximum(objective.variance(mean), 1e-12)
    return weight * (target - mean) * steep / variance, weight * steep**2 / variance


def _keep_rules(
    task: Task,
    x: Any,
    offset: np.ndarray | float,
    start: np.ndarray,
    penalty: np.ndarray,
    rules: np.ndarray,
) -> tuple[float, np.ndarray]:
    """The best intercept and coefficients for which every one of ``rules`` gives at least 0.

    Newton's method, with the rules kept exactly in each step. A step costs as much as one of
    glum's, because the rules only involve a matrix with a row for each coefficient. glum's own
    solver for this adds a large penalty instead, which did not settle for the GAM.
    """
    from scipy.linalg import cholesky, solve_triangular

    rules = np.column_stack([np.zeros(len(rules)), rules])
    penalty = np.append(0.0, penalty)
    used = task.weight > 0

    def loss(found: np.ndarray) -> tuple[float, np.ndarray]:
        eta = offset + found[0] + x.matvec(found[1:])
        mean = task.objective.inverse_link(eta)
        deviance = task.objective.unit_deviance(task.target, mean)
        total = (task.weight * deviance)[used].sum() / 2 + (penalty * found**2).sum() / 2
        return float(total), eta

    found, lowest = start, np.inf
    eta = loss(start)[1]
    for _ in range(_MOST_STEPS):
        slope, information = working(task, eta)
        slope, information = np.where(used, slope, 0.0), np.where(used, information, 0.0)
        curve = np.empty((len(found), len(found)))
        curve[0, 0] = information.sum()
        curve[0, 1:] = curve[1:, 0] = x.transpose_matvec(information)
        curve[1:, 1:] = x.sandwich(information)
        curve[np.diag_indices_from(curve)] += penalty
        gradient = np.append(slope.sum(), x.transpose_matvec(slope)) - penalty * found
        root = cholesky(curve, lower=True)
        free = found + solve_triangular(root.T, solve_triangular(root, gradient, lower=True))
        # In units where the curve is the same in every direction, this is the nearest point allowed
        directions = solve_triangular(root, rules.T, lower=True).T
        target = free + solve_triangular(root.T, nearest(directions, -rules @ free))
        step, before = target - found, lowest
        for _ in range(_MOST_HALVINGS):  # the first step always counts, as the start breaks a rule
            total, eta = loss(found + step)
            if total <= lowest:
                break
            step = step / 2
        else:
            break
        found, lowest = found + step, total
        if before - lowest < _SETTLED * abs(lowest):
            break
    return float(found[0]), found[1:]


def nearest(directions: np.ndarray, least: np.ndarray) -> np.ndarray:
    """The shortest ``z`` for which ``directions @ z >= least``, by Lawson and Hanson's method."""
    from scipy.optimize import nnls

    size = np.abs(least).max()
    if not size or least.max() <= 0:
        return np.zeros(directions.shape[1])
    lengths = np.linalg.norm(directions, axis=1)
    kept = lengths > 0
    least = least[kept] / (size * lengths[kept])
    matrix = np.vstack([(directions[kept] / lengths[kept, None]).T, least])
    goal = np.append(np.zeros(directions.shape[1]), 1.0)
    weights, _ = nnls(matrix, goal, maxiter=30 * matrix.shape[1])
    rest = matrix @ weights - goal
    return -size * rest[:-1] / rest[-1]


def _varies(block, weight: np.ndarray, counted: np.ndarray) -> bool:
    """Whether no column is 1 on every row that has weight. Columns hold values from 0 to 1."""
    for rows in (counted[:1000].astype(np.int32), None):  # a few rows usually settle it
        total = weight.sum() if rows is None else weight[rows].sum()
        if block.transpose_matvec(weight, rows=rows).max() < total * (1 - 1e-10):
            return True
    return False


def dispersion(task: Task) -> float:
    """Pearson estimate of the dispersion around the mean, for scaling the prior."""
    mean = np.average(task.target, weights=task.weight)
    squares = task.weight * (task.target - mean) ** 2 / task.objective.variance(mean)
    return float(squares.sum() / max(len(squares) - 1, 1))
