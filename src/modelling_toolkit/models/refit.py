"""``Model.refit``: the model that was tested, fitted again on more data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from modelling_toolkit.core.checks import expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce

if TYPE_CHECKING:
    from modelling_toolkit.models.model import Model


def refit(model: Model, data: Dataset, force: bool = False) -> Model:
    from modelling_toolkit.data.clean import CleanData
    from modelling_toolkit.models.fit import FitModel

    expect_dataset(data, "refit")
    if data.stage not in ("loaded", "cleaned"):
        raise ValueError(
            f"This is the {data.stage} set. Pass all the data, before it was split, such as "
            "build.data."
        )
    record = model.meta.get("record")
    if not record:
        raise ValueError(
            "This model does not say how it was fitted. Fit it again with FitModel or FitQuantiles."
        )
    data = CleanData(data) if data.stage == "loaded" else data
    params = _same_choices(model, record["params"])
    params = _same_columns(model, data, params)
    refitted = FitModel(
        data,
        model.engine,
        objective=model.objective.name,
        tweedie_power=model.objective.power if model.objective.name == "tweedie" else 1.5,
        params=params,
        seed=record["seed"],
        force=force,
    )
    refitted.meta["record"]["refit_of"] = model.fingerprint
    announce(
        f"Refitted on {refitted.meta['n_rows']:,} rows. The model before had "
        f"{model.meta['n_rows']:,}. {_describe_change(model, refitted, data)}Quote the test "
        "results of the model before, because no rows are left to test this one."
    )
    return refitted


def _same_choices(model: Model, params: dict[str, Any]) -> dict[str, Any]:
    """The settings that were asked for, and the results of any search, which is not repeated."""
    params = {**model.tuned, **params}
    params.pop("tuning", None)
    if params.get("features"):
        params["features"] = model.added_features
    pairs = model.meta["info"].get("interactions")
    if params.get("interactions") == "auto" and pairs is not None:
        params["interactions"] = [[p["first"], p["second"]] for p in pairs] or False
    return params


def _same_columns(model: Model, data: Dataset, params: dict[str, Any]) -> dict[str, Any]:
    """Stop if the data lacks a feature of the model, and leave out any that it did not use."""
    used = [name for name in model.features if name not in model.added_features]
    if lost := [name for name in used if name not in data.features]:
        raise ValueError(
            f"The model uses {', '.join(lost)}, which this data does not have or leaves out. Load "
            "it with the same decisions, or pass keep= to LoadData."
        )
    known = {*used, *model.meta["record"]["excluded"]}
    new = [name for name in data.features if name not in known]
    if not new or params.get("only") is not None:
        return params
    announce(f"Not used, because the model before did not have them: {', '.join(new)}.")
    without = params.get("without") or []
    return {**params, "without": [*([without] if isinstance(without, str) else without), *new]}


def _describe_change(before: Model, after: Model, data: Dataset) -> str:
    """How far predictions moved. Nothing if they can be negative or none."""
    first, second = (m.score(data.frame, per_unit=True)[0].to_numpy() for m in (before, after))
    some = (first > 0) & (second > 0)
    if before.objective.link == "identity" or not some.any():
        return ""
    moved = np.abs(second[some] / first[some] - 1)
    return (
        f"Half of the predictions moved by less than {np.median(moved):.1%}, and one in twenty by "
        f"more than {np.quantile(moved, 0.95):.1%}. "
    )
