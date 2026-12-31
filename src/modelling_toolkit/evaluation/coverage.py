"""How well predicted quantiles hold on data the model has not seen."""

from __future__ import annotations

from typing import TYPE_CHECKING, Unpack

import numpy as np
import polars as pl
from scipy.stats import beta

from modelling_toolkit.core.checks import expect_columns
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.evaluation.bins import equal_bins, range_label
from modelling_toolkit.models.quantiles import QuantileModel, pinball_loss

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

_MAX_EXACT_LEVELS = 20


class QuantileEvaluation:
    """Actual amounts beside the predicted quantiles.

    ``frame`` holds the data plus ``actual`` and a column for each quantile.
    ``table`` has a row for each quantile: ``share_below`` is the share of actual amounts at or
    below it, with a 95% range, and should be close to ``level``. It is rightly higher where many
    amounts equal the quantile, as when most are zero: ``share_equal`` is how many do. ``explained``
    is the share of the pinball loss removed, compared with one quantile for every row.
    """

    def __init__(self, model: QuantileModel, data: Dataset) -> None:
        self.model = model
        self.name: str = f"{data.name} ({data.stage})"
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
        self.frame: pl.DataFrame = pl.concat([source.drop(clash), added], how="horizontal")
        self.table: pl.DataFrame = self._summarise()

    def coverage_by(self, column: str, bins: int = 10) -> pl.DataFrame:
        """The share of actual amounts at or below each quantile, by the values of any column.

        Numeric columns with many values are cut into bins with similar numbers of rows. A share
        well below its level means that the quantile is too low for those rows.
        """
        counts = self._count_by(column, bins)
        return counts.select(
            column, "rows", **{n: pl.col(f"{n}_below") / pl.col("rows") for n in self.model.levels}
        )

    def coverage_ranges(self, column: str, bins: int = 10) -> pl.DataFrame:
        """``coverage_by`` with a row for each quantile and group, and a 95% range for each."""
        counts = self._count_by(column, bins)
        parts = []
        for name, level in self.model.levels.items():
            rows, below, equal = (
                counts[n].to_numpy() for n in ("rows", f"{name}_below", f"{name}_equal")
            )
            low, high = share_range(below, rows)
            parts.append(pl.DataFrame({
                column: counts[column], "quantile": name, "level": level, "rows": rows,
                "share_below": below / rows, "share_low": low, "share_high": high,
                "share_equal": equal / rows,
            }))  # fmt: skip
        return pl.concat(parts)

    # --- Charts. The options are the same for every chart. See docs/charts.md ---

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """Whether each quantile holds: how far the share of rows below it is from its level."""
        from modelling_toolkit.evaluation.coverage_plots import plot_coverage

        return plot_coverage(
            self.table, options=options, target=self.model.target, source=self._source()
        )

    def plot_coverage_by(
        self, column: str, bins: int = 10, **options: Unpack[ChartOptions]
    ) -> Chart:
        """Whether quantiles hold in each group: ``coverage_ranges``, a panel for each quantile."""
        from modelling_toolkit.evaluation.coverage_plots import plot_coverage_by

        dtype = self.frame.schema.get(column)
        return plot_coverage_by(
            self.coverage_ranges(column, bins), column, options=options, target=self.model.target,
            ordered=dtype is not None and (dtype.is_numeric() or dtype.is_temporal()),
            source=self._source(),
        )  # fmt: skip

    def _source(self) -> str:
        rows = self.frame.height
        return f"Data: {self.name}, {rows:,} {'row' if rows == 1 else 'rows'}"

    def _count_by(self, column: str, bins: int) -> pl.DataFrame:
        """Rows in each group, and how many are at or below, and equal to, each quantile."""
        expect_columns([column], self._features)
        values = self.frame[column]
        names = list(self.model.levels)
        frame = self.frame.select(
            value=values,
            **{f"{name}_below": pl.col("actual") <= pl.col(name) for name in names},
            **{f"{name}_equal": pl.col("actual") == pl.col(name) for name in names},
        )
        counts = [pl.len().alias("rows"), pl.exclude("value", "order").sum()]
        if values.dtype.is_numeric() and values.n_unique() > _MAX_EXACT_LEVELS:
            ends = pl.struct(low=pl.col("value").min(), high=pl.col("value").max())
            order = equal_bins(values, pl.repeat(1.0, len(values), eager=True), bins)
            table = frame.with_columns(order=order).group_by("order")
            table = table.agg(ends.alias("value"), *counts).sort("order").drop("order")
            label = pl.col("value").map_elements(range_label, pl.String)
        else:
            table = frame.group_by("value").agg(*counts)
            if values.dtype.is_numeric() or values.dtype.is_temporal():
                table = table.sort("value", nulls_last=True)
            else:
                table = table.sort("rows", descending=True)
            label = pl.col("value").cast(pl.String).fill_null("(missing)")
        return table.with_columns(label).rename({"value": column})

    def _summarise(self) -> pl.DataFrame:
        actual, rows = self.frame["actual"].to_numpy(), []
        overall = self.model.meta["overall"]
        for (name, level), constant in zip(self.model.levels.items(), overall, strict=True):
            quantile = self.frame[name].to_numpy()
            below = int((actual <= quantile).sum())
            low, high = share_range(below, len(actual))
            loss = float(pinball_loss(actual, quantile, level).mean())
            none = float(pinball_loss(actual, np.full_like(quantile, constant), level).mean())
            rows.append({
                "quantile": name, "level": level, "rows": len(actual),
                "share_below": below / len(actual),
                "share_low": float(low), "share_high": float(high),
                "share_equal": float(np.mean(actual == quantile)),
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


def share_range(count: np.ndarray | int, rows: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
    """The exact 95% range for a share (Clopper and Pearson), which is safe near 0 and 1."""
    count, rows = np.asarray(count, dtype=float), np.asarray(rows, dtype=float)
    low = np.where(count == 0, 0, beta.ppf(0.025, np.maximum(count, 1), rows - count + 1))
    high = np.where(count == rows, 1, beta.ppf(0.975, count + 1, np.maximum(rows - count, 1)))
    return low, high


def nearest_share(table: pl.DataFrame) -> np.ndarray:
    """The share to compare with each level, when some amounts equal the quantile.

    A quantile holds if its level lies between the share below it and the share at or below it.
    Rows that equal it may count on either side, so this takes what is closest to the level.
    """
    below, equal, level = (
        table[name].to_numpy() for name in ("share_below", "share_equal", "level")
    )
    return np.clip(level, below - equal, below)
