"""The chart of link functions, by how well a GLM fits with each."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from modelling_toolkit.charts.axes import name_rows, number_axis, row_positions
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import callout, dots, line, shade
from modelling_toolkit.charts.marks import mark as reference
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.words import number, sign
from modelling_toolkit.models.link_search import CLOSE

if TYPE_CHECKING:
    from modelling_toolkit.models.link_search import LinkComparison

_HEIGHT = 4.6


@draws
def plot_links(compared: LinkComparison, *, options: Options) -> Chart:
    curve = compared.curve()
    if curve is None:
        return _rows(compared, options)
    return _curve(compared, curve, options)


def _title(compared: LinkComparison) -> str:
    usual = compared.table.filter("usual")["link"][0]
    if compared.usual_is_fine:
        return f"The usual link, {usual}, fits about as well as any"
    if compared.best_power is not None and compared.low is not None and compared.high is not None:
        return (
            f"A power of {_two(compared.best_power)} fits better than {usual} "
            f"(95% range {_two(compared.low)} to {_two(compared.high)})"
        )
    return f"{compared.best} fits better than {usual}"


def _two(value: float) -> str:
    return f"{sign(value)}{abs(value):.2f}"


def _source(compared: LinkComparison) -> str:
    return f"Data: {compared.name}, {compared.n_rows:,} rows"


def _tip(chart: Chart, panel, x: float, y: float, row: dict) -> None:
    chart.tip(panel, x, y, [
        str(row["link"]), f"Behind the best by {number(row['behind'])}",
        f"Explains {row['explained']:.2%}",
    ])  # fmt: skip


def _curve(compared: LinkComparison, curve, options: Options) -> Chart:
    """The profile of a power link, as in the well-known chart for a Box-Cox transform."""
    table = compared.table.sort("power")
    chart = Chart(
        options,
        title=_title(compared),
        subtitle=f"How far each link is behind the best for {options.name(compared.target)}, in "
        "units of chance. Effects multiply at a power of 0 and add at 1. The shaded range is 95%",
        source=_source(compared),
        reads=f"A curve through dots for {table.height} powers of the mean, lowest where the link "
        "fits best",
        table=table,
        height=_HEIGHT,
    )
    panel, colours = chart.panels[0], chart.palette
    power, behind = curve["power"].to_numpy(), curve["behind"].to_numpy()
    low = power[0] if compared.low is None else compared.low
    high = power[-1] if compared.high is None else compared.high
    # A very narrow range would otherwise be invisible.
    least = 0.004 * np.ptp(power)
    shade(
        chart, panel, min(low, compared.best_power - least), max(high, compared.best_power + least)
    )
    line(chart, panel, power, behind, colours.expected)
    dots(chart, panel, table["power"], table["behind"], colours.actual)
    top = max(float(behind.max()), 2 * CLOSE)
    names = table.filter(table["link"].is_in(["log", "root", "identity"]))
    for row in names.iter_rows(named=True):
        callout(chart, panel, row["power"], row["behind"], row["link"], strong=row["usual"])
    for row in table.iter_rows(named=True):
        _tip(chart, panel, row["power"], row["behind"], row)
    number_axis(panel, "y")
    panel.set_ylim(-0.03 * top, 1.12 * top)
    number_axis(panel, "x")
    panel.grid(False, axis="x")
    panel.set_xlabel("Power of the mean that effects add up on")
    panel.set_ylabel("Behind the best")
    return chart


def _rows(compared: LinkComparison, options: Options) -> Chart:
    table = compared.table
    names = table["link"].to_list()
    chart = Chart(
        options,
        title=_title(compared),
        subtitle=f"How far each link is behind the best for {options.name(compared.target)}, in "
        f"units of chance. A gap under {CLOSE:.0f}, left of the line, is not clear",
        source=_source(compared),
        reads=f"One dot for each of {len(names)} links, by how far it is behind the best",
        table=table,
        height=options.rows_height(len(names)),
        groups=names,
    )
    panel = chart.panels[0]
    y = row_positions(names)
    reference(chart, panel, CLOSE, dashed=True)
    colours = [chart.colour(name, chart.palette.actual) for name in names]
    dots(chart, panel, table["behind"], y, colours, across=True)
    number_axis(panel, "x")
    top = max(table["behind"].max(), 2 * CLOSE)
    panel.set_xlim(-0.03 * top, 1.08 * top)
    name_rows(chart, panel, y, names)
    panel.set_xlabel("Behind the best")
    for place, row in zip(y, table.iter_rows(named=True), strict=True):
        _tip(chart, panel, row["behind"], place, row)
    return chart
