"""MultiplyModels: one price from how often claims happen and how much each one costs."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, NoReturn, Unpack

import polars as pl

from modelling_toolkit.charts.options import ChartOptions
from modelling_toolkit.core.cache import fingerprint, this_system
from modelling_toolkit.core.checks import as_frame
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.models.boosting import join_states, separate_states
from modelling_toolkit.models.model import Model, read_model
from modelling_toolkit.models.quantiles import QuantileModel

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart


def MultiplyModels(frequency: Model, severity: Model) -> PriceModel:
    """Multiply a model of how often by a model of how much, and get one model of the cost.

    ``EvaluateModel`` then tests the price, with every chart. The test set needs the cost of every
    policy, with 0 for those that had no claim::

        frequency = FitModel(train, "glm")  # the number of claims
        severity = FitModel(claims_train, "glm")  # the cost of each claim
        price = MultiplyModels(frequency, severity)
        EvaluateModel(price, costs_test)

    Split every table with ``SplitData(..., like=train)``. Otherwise the price is tested on some
    claims that the severity model was fitted on.

    Args:
        frequency: a model of a number of claims, or of whether there was one.
        severity: a model of the cost, fitted only on rows with a claim. If its exposure is the
            number of claims, it gives the cost of each claim. With no exposure, it gives the cost
            of one row, such as one claim. If the frequency model has no exposure, this can have
            one of its own, such as the sum insured.
    """
    for role, model in (("frequency", frequency), ("severity", severity)):
        if not isinstance(model, Model) or isinstance(model, (QuantileModel, PriceModel)):
            raise TypeError(
                f"{role} should be a model from FitModel, not a {type(model).__name__}."
            )
    if frequency.objective.name not in ("poisson", "binary"):
        raise ValueError(
            f"frequency should be a model of a count or a yes or no, but {frequency.target} was "
            f"modelled as {frequency.objective.name}. The order is MultiplyModels(frequency, "
            "severity)."
        )
    if severity.objective.name in ("poisson", "binary"):
        raise ValueError(
            f"severity should be a model of an amount, but {severity.target} was modelled as "
            f"{severity.objective.name}."
        )
    by_claim = severity.exposure in (None, frequency.target)
    if not by_claim and frequency.exposure is not None:
        raise ValueError(
            f"The frequency is for each unit of {frequency.exposure} and the severity for each "
            f"unit of {severity.exposure}, so there is no one exposure for the price. Fit the "
            f"severity with the number of claims as its exposure, and use a copy of "
            f"{severity.exposure} as a feature."
        )
    parts = {"frequency": frequency, "severity": severity}
    numeric: dict[str, Any] = {}
    categorical: dict[str, Any] = {}
    for model in parts.values():
        known = {*numeric, *categorical}
        numeric |= {n: item for n, item in model.meta["numeric"].items() if n not in known}
        categorical |= {n: item for n, item in model.meta["categorical"].items() if n not in known}
    notes = [f"{role}: {note}" for role, model in parts.items() for note in model.meta["notes"]]
    if not by_claim:
        # An average chance for each row times an average cost for each unit of exposure is not the
        # average price, because rows with more exposure may claim more or less often.
        notes.append(
            "The two models do not give the average price in training. So EvaluateModel measures "
            "what the price explains against the average of the rows it is tested on."
        )
    meta = {
        "multiplied": True,
        "engine": f"{frequency.engine} x {severity.engine}",
        "system": this_system(),
        "objective": "tweedie",
        "power": 1.5,
        "target": severity.target,
        "positive_class": None,
        "exposure": frequency.exposure if by_claim else severity.exposure,
        "numeric": numeric,
        "categorical": categorical,
        "mean": frequency.meta["mean"] * severity.meta["mean"] if by_claim else None,
        "n_rows": frequency.meta["n_rows"],
        "info": {},
        "notes": notes,
        "open_decisions": list(dict.fromkeys(
            [*frequency.meta["open_decisions"], *severity.meta["open_decisions"]]
        )),
        "training_metrics": {},
        "record": _join_records({role: model.meta.get("record") for role, model in parts.items()}),
    }  # fmt: skip
    tables = [
        model.terms.select(pl.lit(role).alias("part"), pl.all()) for role, model in parts.items()
    ]
    price = PriceModel(
        fingerprint("price", frequency.fingerprint, severity.fingerprint), meta,
        pl.concat(tables, how="diagonal_relaxed"),
        join_states([model.to_bytes() for model in parts.values()]),
    )  # fmt: skip
    announce(repr(price))
    return price


def _join_records(records: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    """How both models were fitted, for ``save_record``."""
    if not all(records.values()):
        return {}

    def both(key: str) -> str:
        return ", ".join(f"{role}: {record.get(key)}" for role, record in records.items())

    return {
        **{key: both(key) for key in ("data", "data_fingerprint", "seed", "fitted_at")},
        "excluded": {
            f"{name} ({role})": why for role, record in records.items()
            for name, why in record.get("excluded", {}).items()
        },
        "data_notes": [f"{role}: {note}" for role, record in records.items()
                       for note in record.get("data_notes", [])],
        "params": {role: record["params"] for role, record in records.items()
                   if record.get("params")},
        "versions": {name: version for record in records.values()
                     for name, version in record.get("versions", {}).items()},
    }  # fmt: skip


class PriceModel(Model):
    """A frequency model times a severity model. ``parts`` has the two, with their own charts."""

    @cached_property
    def _pair(self) -> tuple[Model, Model]:
        frequency, severity = (read_model(each, "part") for each in separate_states(self._state))
        return frequency, severity

    @property
    def parts(self) -> list[Model]:
        """The frequency model and the severity model."""
        return list(self._pair)

    def predict(self, data: Dataset | pl.DataFrame | Any, *, per_unit: bool = False) -> pl.Series:
        """Expected cost for each row, or for each unit of its exposure with ``per_unit``."""
        expected, notes = self.score(_frame_of(data), per_unit)
        for note in notes:
            announce(f"Scoring: {note}")
        return expected

    def score(self, frame: pl.DataFrame, per_unit: bool = False) -> tuple[pl.Series, list[str]]:
        """``predict`` for a table. Returns the notes, not announcing them."""
        (often, much), notes = self._score_parts(frame, per_unit)
        return (often * much).alias("expected"), notes

    def _score_parts(
        self, frame: pl.DataFrame, per_unit: bool
    ) -> tuple[tuple[pl.Series, pl.Series], list[str]]:
        frequency, severity = self._pair
        often, notes = frequency.score(frame, per_unit)
        each_claim = severity.exposure == frequency.target
        much, more = severity.score(frame, per_unit or each_claim)
        return (often, much), list(dict.fromkeys([*notes, *more]))

    def predict_parts(
        self, data: Dataset | pl.DataFrame | Any, *, per_unit: bool = False
    ) -> pl.DataFrame:
        """The ``frequency``, the ``severity`` and their product, ``expected``, for each row."""
        (often, much), _ = self._score_parts(_frame_of(data), per_unit)
        return pl.DataFrame({"frequency": often, "severity": much, "expected": often * much})

    def plot_effect(
        self,
        feature: str,
        data: Dataset | pl.DataFrame | Any = None,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """What a feature does to the price, through both models. ``data`` is needed here."""
        if data is None:
            raise ValueError(
                "Pass data=, such as the training set, to see an effect on the price. For the "
                "effect in one model, use price.parts[0] or price.parts[1]."
            )
        return super().plot_effect(feature, _frame_of(data), **options)

    def _ask_a_part(self, *_: Any, **__: Any) -> NoReturn:
        """Not for a price. Use it on one of ``parts``, the frequency or the severity model."""
        raise ValueError(
            "This works on one model at a time. Use price.parts[0] for the frequency or "
            "price.parts[1] for the severity."
        )

    plot_importance = plot_interaction = plot_corrections = plot_prediction = _ask_a_part
    plot_places = plot_tuning = place_effect = chance_above = _ask_a_part

    def refit(self, data: Dataset, *, force: bool = False) -> NoReturn:
        """Not for a price. Refit the two models, and multiply them again."""
        raise ValueError(
            "Refit the two models, each on its own data, and multiply them again: "
            "MultiplyModels(frequency.refit(...), severity.refit(...))."
        )

    def __repr__(self) -> str:
        frequency, severity = self._pair
        per = f" per unit of {self.exposure}" if self.exposure else ""
        return "\n".join([
            f"Price {self.engine}: {self.target}{per}",
            f"  frequency: {frequency.target}, {frequency.engine}, "
            f"{frequency.meta['n_rows']:,} rows",
            f"  severity: {severity.target}, {severity.engine}, {severity.meta['n_rows']:,} rows",
            *(f"  note: {note}" for note in self.meta["notes"]),
        ])  # fmt: skip


def _frame_of(data: Dataset | pl.DataFrame | Any) -> pl.DataFrame:
    return data.frame if isinstance(data, Dataset) else as_frame(data)
