"""Penalised regressions with glum, for the GLM and for interactions."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from modelling_toolkit.models.engines import Task, arguments_of
from modelling_toolkit.models.links import for_glum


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
    ):
        """Fit to all rows, or leave some out by giving them no weight, which avoids a copy.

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
        model = glum.GeneralizedLinearRegressor(**{**settings, **self.params})
        # Rows without weight have infinite variance
        with one_blas_thread(), np.errstate(divide="ignore"):
            model.fit(x, task.target, sample_weight=weight, offset=offset)
        coefficients = np.zeros(len(used))
        coefficients[used] = model.coef_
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
