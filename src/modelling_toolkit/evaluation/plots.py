"""Charts of actual vs expected for one model."""

from __future__ import annotations

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import (
    band_positions,
    name_bands,
    name_rows,
    number_axis,
    row_positions,
)
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    dot_look,
    dots,
    exposure_below,
    exposure_beside,
    key,
    line,
    line_look,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.words import number

_BIN = "bin"


@draws
def plot_actual_expected(
    table: pl.DataFrame,
    column: str,
    *,
    options: Options,
    title: str,
    subtitle: str,
    source: str,
    rate: str,
    weight: str | None,
) -> Chart:
    """Rates by ordered band, with exposure in its own panel. ``weight`` names it, if wanted."""
    names, count = table[column].to_list(), table.height
    shown = "Bin of equal exposure, low to high" if column == _BIN else options.name(column)
    below = "" if weight is None else ", above bars of exposure"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=source,
        reads=f"Dots for actual and a line for expected, in {count} bands of {shown}{below}",
        table=table,
        rows=1 if weight is None else 2,
        heights=None if weight is None else [3.4, 1],
        share_x=True,
        groups=names,
    )
    top, bottom = chart.panels[0], chart.panels[-1]
    colours = chart.palette
    x = band_positions(names)
    line(chart, top, x, table["expected_rate"], colours.expected, names=names)
    line(chart, top, x, table["actual_rate"], colours.actual, names=names, width=1.2, lone=False)
    each = [chart.colour(name, colours.actual) for name in names]
    dots(chart, top, x, table["actual_rate"], each)
    looks = [("Actual", line_look(colours.actual, marker="o"))]
    key(chart, top, [*looks, ("Expected", line_look(colours.expected))])
    top.set_ylabel(rate)
    number_axis(top, zero=_from_zero(table))
    _add_tips(chart, top, table, column, x, table["actual_rate"], weight)
    if weight is not None:
        exposure_below(chart, bottom, x, table["exposure"], weight)
    name_bands(chart, bottom, x, names, shown)
    return chart


@draws
def plot_actual_expected_groups(
    table: pl.DataFrame,
    column: str,
    *,
    options: Options,
    title: str,
    subtitle: str,
    source: str,
    rate: str,
    weight: str,
) -> Chart:
    """One row for each group, because nothing joins one group to the next."""
    every = table.height
    names = table[column].to_list()
    table = table[options.rows_to_show(names)]
    if table.height < every:
        subtitle += f". Largest {table.height} of {every} groups"
    kept = table[column].to_list()
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=source,
        reads=f"Two dots, actual and expected, for each of {table.height} groups of "
        f"{options.name(column)}, beside bars of exposure",
        table=table,
        columns=2,
        widths=[4.5, 1],
        share_y=True,
        height=options.rows_height(table.height),
        groups=kept,
    )
    left, right = chart.panels
    colours = chart.palette
    y = row_positions(kept)
    dots(chart, left, table["expected_rate"], y, colours.expected, marker="D", size=6.5)
    each = [chart.colour(name, colours.actual) for name in kept]
    dots(chart, left, table["actual_rate"], y, each)
    key(chart, left, [("Actual", dot_look(colours.actual)),
                      ("Expected", dot_look(colours.expected, "D"))])  # fmt: skip
    left.set_xlabel(rate)
    number_axis(left, "x")
    _add_tips(chart, left, table, column, table["actual_rate"], y, weight)
    exposure_beside(chart, right, y, table["exposure"], weight)
    name_rows(chart, left, y, kept)
    return chart


def _from_zero(table: pl.DataFrame) -> bool:
    lowest = pl.min_horizontal(pl.col("actual_rate", "expected_rate").min())
    return (table.select(lowest).item() or 0) >= 0


def _add_tips(chart: Chart, panel, table: pl.DataFrame, column: str, x, y, weight) -> None:
    name = "Bin" if column == _BIN else chart.name(column)
    for row, across, up in zip(
        table.iter_rows(named=True), np.asarray(x), np.asarray(y), strict=True
    ):
        lines = [f"{name} {chart.name(row[column])}", f"Actual {number(row['actual_rate'])}",
                 f"Expected {number(row['expected_rate'])}"]  # fmt: skip
        if row["ae"] is not None:
            ends = f"{number(row['ae_low'])} to {number(row['ae_high'])}"
            lines.append(f"A/E {row['ae']:.2f} (95% range {ends})")
        lines.append(f"{weight or 'Exposure'} {number(row['exposure'])}")
        chart.tip(panel, across, up, lines)
