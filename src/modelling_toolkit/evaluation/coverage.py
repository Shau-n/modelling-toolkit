"""How well predicted quantiles hold on data the model has not seen."""

from __future__ import annotations

import numpy as np
import polars as pl

from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.evaluation.bins import equal_bins, range_label
from modelling_toolkit.models.quantiles import QuantileModel, pinball_loss

_MAX_EXACT_LEVELS = 20
_Z = 1.96


class QuantileEvaluation:
    """Actual amounts beside the predicted quantiles.

    ``frame`` holds the data plus ``actual`` and a column for each quantile.
    ``table`` has a row for each quantile: ``share_below`` is the share of actual amounts at or
    below it, with an approximate 95% interval, and should be close to ``level``. It is rightly
    higher where many amounts equal the quantile, as when most are zero. ``explained`` is the share
    of the pinball loss removed, compared with one quantile for every row.
    """

    def __init__(self, model: QuantileModel, data: Dataset) -> None:
        self.model = model
        self.name = f"{data.name} ({data.stage})"
        usable = pl.col(model.target).is_not_null()
        if model.exposure is not None:
            usable &= pl.col(model.exposure) > 0
        source = data.frame.filter(usable)
        if source.is_empty():
            raise ValueError("There are no rows with a target (and a positive exposure).")
        added = model.predict(source).with_columns(actual=model.actual(source))
        clash = [name for name in added.columns if name in source.columns]
        self._features = [
            name for name in source.columns if name != model.target and name not in clash
        ]
        self.frame = pl.concat([source.drop(clash), added], how="horizontal")
        self.table = self._summarise()

    def coverage_by(self, column: str, bins: int = 10) -> pl.DataFrame:
        """The share of actual amounts at or below each quantile, by the values of any column.

        Numeric columns with many values are cut into bins with similar numbers of rows. A share
        well below its level means that the quantile is too low for those rows.
        """
        if column not in self._features:
            raise ValueError(f"{column!r} is not in the data. Columns: {self._features}")
        values = self.frame[column]
        frame = self.frame.select(
            value=values, **{name: pl.col("actual") <= pl.col(name) for name in self.model.levels}
        )
        shares = [pl.len().alias("rows"), *(pl.col(name).mean() for name in self.model.levels)]
        if values.dtype.is_numeric() and values.n_unique() > _MAX_EXACT_LEVELS:
            ends = pl.struct(low=pl.col("value").min(), high=pl.col("value").max())
            order = equal_bins(values, pl.repeat(1.0, len(values), eager=True), bins)
            table = (
                frame.with_columns(order=order).group_by("order").agg(ends.alias("value"), *shares)
            )
            table = table.sort("order").drop("order")
            return table.with_columns(pl.col("value").map_elements(range_label, pl.String)).rename(
                {"value": column}
            )
        table = frame.group_by("value").agg(*shares)
        if values.dtype.is_numeric() or values.dtype.is_temporal():
            table = table.sort("value", nulls_last=True)
        else:
            table = table.sort("rows", descending=True)
        return table.with_columns(pl.col("value").cast(pl.String).fill_null("(missing)")).rename(
            {"value": column}
        )

    def _summarise(self) -> pl.DataFrame:
        actual, rows = self.frame["actual"].to_numpy(), []
        overall = self.model.meta["overall"]
        for (name, level), constant in zip(self.model.levels.items(), overall, strict=True):
            quantile = self.frame[name].to_numpy()
            share = float(np.mean(actual <= quantile))
            margin = _Z * np.sqrt(level * (1 - level) / len(actual))
            loss = float(pinball_loss(actual, quantile, level).mean())
            none = float(pinball_loss(actual, np.full_like(quantile, constant), level).mean())
            rows.append({
                "quantile": name, "level": level, "share_below": share,
                "share_low": max(share - margin, 0.0), "share_high": min(share + margin, 1.0),
                "pinball_loss": loss, "explained": 1 - loss / none if none else None,
            })  # fmt: skip
        return pl.DataFrame(rows, schema_overrides={"explained": pl.Float64})

    def __repr__(self) -> str:
        lines = [f"Tested quantiles of {self.model.target} on {self.name}:"]
        for row in self.table.iter_rows(named=True):
            line = "{quantile}: {share_below:.1%} of rows are at or below it"
            line += " ({share_low:.1%} to {share_high:.1%})"
            if row["explained"] is not None:
                line += ", explains {explained:.1%}"
            lines.append(line.format(**row))
        return "\n  ".join([*lines, *self.model.meta["open_decisions"]])
