"""BuildModel: the whole workflow in one call."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from modelling_toolkit.core.checks import did_you_mean
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.data.clean import CleanData
from modelling_toolkit.data.load import LoadData
from modelling_toolkit.data.split import SplitData
from modelling_toolkit.evaluation.compare import CompareModels, Comparison, Specification
from modelling_toolkit.evaluation.evaluate import EvaluateModel, Evaluation
from modelling_toolkit.models.model import Model


@dataclass(frozen=True, repr=False)
class Build:
    """What each step of ``BuildModel`` returned, so that you can inspect any step or continue from
    it.
    """

    data: Dataset  # as loaded
    train: Dataset
    test: Dataset
    holdout: Dataset  # not used yet
    comparison: Comparison
    model: Model  # the best in the comparison
    results: Evaluation  # on the test set

    def explain(self) -> str:
        """The result in plain words: how good it is, where it is weak, and what to do next."""
        from modelling_toolkit.explain import explain_build

        return explain_build(self)

    def save_tables(self, path: str | Path) -> Path:
        """Write the summary and every table to an Excel workbook, one sheet for each."""
        from modelling_toolkit.explain import save_tables

        return save_tables(self, Path(path))

    def report(
        self, path: str | Path, *, title: str | None = None, labels: Mapping[str, str] | None = None
    ) -> Path:
        """Write one .html page that says how good the model is, and charts why.

        It opens in any browser without the internet, and holds totals, not rows of your data. Check
        it before you share it, because a group of a few rows could still reveal someone.

        Args:
            path: a name that ends with .html.
            title: heads the page.
            labels: readable names, such as ``{"DrivAge": "Driver age"}``.
        """
        from modelling_toolkit.report import write_build_report

        return write_build_report(self, Path(path), title, labels or {})

    def __repr__(self) -> str:
        return self.explain()


def BuildModel(
    source: str | Path | pl.DataFrame | Dataset | Any,
    target: str | None = None,
    *,
    models: Sequence[str] | Mapping[str, Specification] = ("glm", "xgboost"),
    objective: str = "auto",
    tweedie_power: float = 1.5,
    monotone: Mapping[str, str] | None = None,
    method: str = "auto",
    test: float = 0.2,
    holdout: float = 0.2,
    folds: int = 5,
    seed: int | None = None,
    force: bool = False,
    **load_options: Any,
) -> Build:
    """Load, clean and split the data, compare models, then fit and test the best one.

    This is the same as calling each step with its defaults, and shares their cache, so you can
    start here and take over any step later. The holdout set is left alone for your final check.

    Args:
        source: a file or a frame, as in ``LoadData``, or the result of ``LoadData`` or
            ``CleanData``, such as one that you added features to.
        target: the column to predict. It can be left out if a ``decisions`` file names it.
        models: what to compare, as in ``CompareModels``.
        objective, tweedie_power: the distribution of the target, as in ``FitModel``. The default is
            inferred from the target.
        monotone: features that may only move predictions one way, as in ``CompareModels``.
        method: how to split the data and to make folds: "auto", "time", "group" or "random".
        test, holdout: shares of rows. The rest is training data.
        folds: how many times each model is fitted in the comparison.
        seed: the default is ``settings.seed``.
        force: ignore the cache in every step.
        load_options: anything else ``LoadData`` takes, such as ``exposure``, ``exclude``,
            ``keep`` or ``decisions``.
    """
    known = inspect.signature(LoadData).parameters
    if unknown := [name for name in load_options if name not in known]:
        options = [*known, *inspect.signature(BuildModel).parameters]
        raise TypeError(
            f"BuildModel has no option {', '.join(map(repr, unknown))}."
            f"{did_you_mean(unknown, options)} help(BuildModel) and help(LoadData) list them."
        )
    if isinstance(source, Dataset):
        if target is not None or load_options:
            raise ValueError(
                "This data is already loaded, so pass the target and other column choices to "
                "LoadData instead."
            )
        if source.stage not in ("loaded", "cleaned"):
            raise ValueError(f"This is the {source.stage} set. Pass the data before it was split.")
        data = source
    else:
        data = LoadData(source, target, force=force, **load_options)
    if data.roles.target is None:
        raise ValueError("Name the column to predict, such as BuildModel(source, target='Claims').")
    cleaned = CleanData(data, force=force) if data.stage == "loaded" else data
    parts = SplitData(cleaned, test=test, holdout=holdout, method=method, seed=seed, force=force)
    comparison = CompareModels(
        parts[0], models, folds=folds, method=method, objective=objective,
        tweedie_power=tweedie_power, monotone=monotone, seed=seed, force=force,
    )  # fmt: skip
    model = comparison.fit(force=force)
    build = Build(data, *parts, comparison, model, EvaluateModel(model, parts[1]))
    announce(f"\n{build.explain()}")
    return build
