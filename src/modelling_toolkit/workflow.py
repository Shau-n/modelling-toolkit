"""BuildModel: the whole workflow in one call."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.data.clean import CleanData
from modelling_toolkit.data.load import LoadData
from modelling_toolkit.data.split import SplitData
from modelling_toolkit.evaluation.compare import CompareModels, Comparison, Specification
from modelling_toolkit.evaluation.evaluate import EvaluateModel, Evaluation
from modelling_toolkit.models.fit import FitModel
from modelling_toolkit.models.model import Model


@dataclass(frozen=True, repr=False)
class Build:
    """What each step of ``BuildModel`` returned, to look into or carry on from."""

    data: Dataset  # as loaded
    train: Dataset
    test: Dataset
    holdout: Dataset  # not used yet
    comparison: Comparison
    model: Model  # the best in the comparison
    results: Evaluation  # on the test set

    def __repr__(self) -> str:
        return f"{self.comparison!r}\n{self.results!r}"


def BuildModel(
    source: str | Path | pl.DataFrame | Any,
    target: str | None = None,
    *,
    models: Sequence[str] | Mapping[str, Specification] = ("glm", "xgboost"),
    force: bool = False,
    **load_options: Any,
) -> Build:
    """Load, clean and split the data, compare models, then fit and test the best one.

    This is the same as calling each step with its defaults, and shares their cache, so you can
    start here and take over any step later. The holdout set is left alone for your final check.

    Args:
        source: a file or a frame, as in ``LoadData``.
        target: the column to predict. It can be left out if a ``decisions`` file names it.
        models: what to compare, as in ``CompareModels``.
        force: ignore the cache in every step.
        load_options: anything else ``LoadData`` takes, such as ``exposure``, ``exclude``,
            ``keep`` or ``decisions``.
    """
    data = LoadData(source, target, force=force, **load_options)
    if data.roles.target is None:
        raise ValueError("Name the column to predict, such as BuildModel(source, target='Claims').")
    train, test, holdout = SplitData(CleanData(data, force=force), force=force)
    comparison = CompareModels(train, models, force=force)
    engine, params = comparison.specifications[comparison.best]
    model = FitModel(train, engine, params=params, force=force)
    return Build(data, train, test, holdout, comparison, model, EvaluateModel(model, test))
