"""Charts that compare models."""

from __future__ import annotations

import polars as pl

from modelling_toolkit.charts.axes import band_positions, name_bands, number_axis
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import dots, key, line, line_look
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.words import number


@draws
def plot_double_lift(
    table: pl.DataFrame,
    first: str,
    second: str,
    *,
    options: Options,
    title: str,
    subtitle: str,
    source: str,
    rate: str,
) -> Chart:
    """Actual rates and those of two models, across bins of their disagreement."""
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=source,
        reads=f"Three lines over {table.height} bins: actual, {first} and {second}",
        table=table,
        groups=[first, second],
    )
    panel = chart.panels[0]
    label = "ratio" if "ratio" in table.columns else "difference"
    names = table[label].to_list()
    x = band_positions(names)
    colours = chart.palette
    looks = []
    for name, colour, marker in (
        (second, chart.colour(second, colours.second), "s"),
        (first, chart.colour(first, colours.expected), "D"),
        ("actual", colours.actual, "o"),
    ):
        shown = "Actual" if name == "actual" else chart.name(name)
        rates = table[f"{name}_rate"]
        line(chart, panel, x, rates, colour, names=names)
        dots(chart, panel, x, rates, colour, marker=marker, size=7)
        looks.insert(0, (shown, line_look(colour, marker=marker)))
    key(chart, panel, looks)
    for i, row in enumerate(table.iter_rows(named=True)):
        lines = [f"{label.capitalize()} {row[label]}", f"Actual {number(row['actual_rate'])}"]
        lines += [f"{chart.name(n)} {number(row[f'{n}_rate'])}" for n in (first, second)]
        chart.tip(panel, x[i], row["actual_rate"], [*lines, f"Exposure {number(row['exposure'])}"])
    panel.set_ylabel(rate)
    number_axis(panel, zero=table["actual_rate"].min() >= 0)
    sign = "÷" if label == "ratio" else "minus"
    name_bands(
        chart, panel, x, names,
        f"{chart.name(first)} {sign} {chart.name(second)}, bins of equal exposure",
    )  # fmt: skip
    return chart
