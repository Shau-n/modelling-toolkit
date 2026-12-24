"""What the boosting engines share, so that a comparison is between libraries and not settings."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding
from modelling_toolkit.models.engines import Task

MAX_TREES = 3000
PATIENCE = 50


def smallest_leaf(task: Task) -> float:
    """Ask each leaf for about 10 claims' (or rows') worth of information, or less if data is thin.

    This is measured in units of the second derivative of the loss.
    """
    mean = np.average(task.target, weights=task.weight)
    per_row = {"poisson": mean, "binary": mean * (1 - mean)}.get(task.objective.name, 1.0)
    return float(np.clip(per_row * task.weight.sum() / 100, 1, 10))


def importance_table(encoding: Encoding, gains: Sequence[float]) -> pl.DataFrame:
    """Share of the total improvement in the loss that comes from each feature."""
    shares = np.asarray(gains, dtype=float) / (sum(gains) or 1.0)
    table = pl.DataFrame({"feature": encoding.features, "importance": shares})
    return table.sort("importance", descending=True)
