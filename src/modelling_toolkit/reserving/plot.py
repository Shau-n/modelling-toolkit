"""Charts of the total reserve and its range, reserves by origin period, and development by age."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import name_bands, name_rows, number_axis, panel_title
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import dots, label_ends, line, mark
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import LINE, RANGE
from modelling_toolkit.charts.words import number
from modelling_toolkit.reserving.triangles import latest_values

if TYPE_CHECKING:
    from modelling_toolkit.reserving.estimate import Reserves

# Each method keeps its colour and marker, whichever others are shown: a place in the series.
_LOOKS = {
    "chain_ladder": ("Chain ladder", 0, "o"),
    "average_cost": ("Average cost", 1, "D"),
    "bornhuetter_ferguson": ("Bornhuetter-Ferguson", 2, "s"),
    "bayesian": ("Bayesian", 3, "^"),
}
_MOST_ORIGINS = 25
_BESIDE = 10  # inches from which the two panels fit side by side


@draws
def plot_reserves(reserves: Reserves, *, options: Options) -> Chart:
    """Each method's total and its range, with its reserve by origin period."""
    methods = reserves.summary["method"].to_list()
    names = {m: options.labels.get(m, _LOOKS[m][0]) for m in methods}
    by_origin = reserves.by_origin.tail(_MOST_ORIGINS)
    period = reserves.triangles.period
    ranges = {m: np.percentile(reserves.simulated[m].sum(axis=1), [5, 25, 75, 95])
              for m in methods if m in reserves.simulated}  # fmt: skip

    subtitle = f"From {reserves.basis} cost"
    if ranges:
        subtitle += ". Thick bars hold half of the simulations, and thin ones 90%"
        without = [names[m] for m in methods if m not in ranges]
        subtitle += f". No range for {' or '.join(without)}" if without else ""
    beside = options.width >= _BESIDE
    chart = Chart(
        options,
        title="Reserve by method",
        subtitle=subtitle,
        source=f"Data: {reserves.triangles.name}",
        reads=f"One row for each of {len(methods)} methods with its total and range, and dots for "
        f"{by_origin.height} origin periods",
        table=_reserves_table(reserves, methods, ranges),
        height=5 if beside else 4.4 + 0.42 * len(methods),
        rows=1 if beside else 2,
        columns=2 if beside else 1,
        heights=None if beside else [0.42 * len(methods) + 0.3, 2.6],
        widths=[2, 3] if beside else None,
        groups=methods,
    )
    total, origins = chart.panels
    colours = {m: chart.colour(m, chart.palette.series[_LOOKS[m][1]]) for m in methods}

    places = np.arange(len(methods))[::-1]
    for method, y, amount in zip(methods, places, reserves.summary["reserve"], strict=True):
        lines = [names[method], f"Reserve {number(amount)}"]
        if method in ranges:
            ends = ranges[method]
            for low, high, width, strength in (
                (ends[0], ends[3], RANGE, 0.55),
                (ends[1], ends[2], 8, 0.35),
            ):
                total.plot([low, high], [y, y], color=colours[method], linewidth=width,
                           alpha=strength, solid_capstyle="butt")  # fmt: skip
            lines += [f"Half of simulations {number(ends[1])} to {number(ends[2])}",
                      f"90% of simulations {number(ends[0])} to {number(ends[3])}"]  # fmt: skip
        dots(chart, total, [amount], [y], colours[method], marker=_LOOKS[method][2], size=8.5)
        total.annotate(number(amount), (amount, y), xytext=(0, 7), textcoords="offset points",
                       ha="center", va="bottom")  # fmt: skip
        chart.tip(total, amount, y, lines)
    name_rows(chart, total, places, [names[m] for m in methods])
    total.set_ylim(-0.5, len(methods) - 0.35)
    number_axis(total, "x", ticks=5)
    total.margins(x=0.08)
    panel_title(total, "Total")

    x = np.arange(by_origin.height)
    mark(chart, origins, 0, across=True)
    for i, method in enumerate(methods):
        place = x + 0.18 * (i - (len(methods) - 1) / 2)
        dots(chart, origins, place, by_origin[method], colours[method], marker=_LOOKS[method][2],
             size=6.5)  # fmt: skip
        for origin, at, amount in zip(by_origin["origin"], place, by_origin[method], strict=True):
            chart.tip(origins, at, amount, [f"{names[method]}, {origin}", number(amount)])
    heading = f"By origin {period}"
    if by_origin.height < reserves.by_origin.height:
        heading += f", latest {_MOST_ORIGINS}"
    panel_title(origins, heading)
    number_axis(origins)
    name_bands(chart, origins, x, by_origin["origin"].to_list())
    return chart


def _reserves_table(reserves: Reserves, methods: list[str], ranges: dict) -> pl.DataFrame:
    rows = []
    for method, amount in reserves.summary.select("method", "reserve").iter_rows():
        ends = ranges.get(method, [None] * 4)
        limits = dict(zip(("low_90", "low_50", "high_50", "high_90"), ends, strict=True))
        rows.append({"origin": "Total", "method": method, "reserve": amount, **limits})
    limits = dict.fromkeys(("low_90", "low_50", "high_50", "high_90"))
    for row in reserves.by_origin.tail(_MOST_ORIGINS).iter_rows(named=True):
        rows += [{"origin": str(row["origin"]), "method": m, "reserve": row[m], **limits}
                 for m in methods]  # fmt: skip
    numbers = {name: pl.Float64 for name in ("reserve", *limits)}
    return pl.DataFrame(rows, schema_overrides=numbers)


@draws
def plot_development(reserves: Reserves, method: str, *, options: Options) -> Chart:
    """Cost by age for each origin period, solid when known and dashed when projected.

    Lines for recent periods that sit apart from the older ones show a change, in cost or in speed.
    """
    triangles = reserves.triangles
    known, complete = triangles.values[reserves.basis], reserves.projected[method]
    size = 1 if triangles.exposure is None else triangles.exposure[:, None]
    known, complete = (np.divide(v, size, out=np.full(v.shape, np.nan), where=np.broadcast_to(
        size, v.shape) != 0) for v in (known, complete))  # fmt: skip
    first = max(0, len(known) - _MOST_ORIGINS)
    ages = np.arange(1, known.shape[1] + 1)
    names = [str(origin) for origin in triangles.origins]
    unit = "" if triangles.exposure is None else " per unit of exposure"
    cost = f"{reserves.basis.capitalize()} cost{unit}"
    projected = np.isnan(known)
    chart = Chart(
        options,
        title=f"{cost} by age",
        subtitle="Dashed lines are projected by "
        f"{options.labels.get(method, _LOOKS[method][0])}. Darker is more recent",
        source=f"Data: {triangles.name}",
        reads=f"A line for each of {len(known) - first} origin periods, from pale for the oldest "
        "to dark for the latest",
        table=pl.DataFrame(
            {
                "origin": np.repeat(names[first:], len(ages)),
                "age": np.tile(ages, len(known) - first),
                "cost": np.where(projected, complete, known)[first:].ravel(),
                "projected": projected[first:].ravel(),
            }
        ),  # fmt: skip
        groups=names[first:],
    )
    panel = chart.panels[0]
    shades = chart.palette.shades(len(known) - first)
    ends = []
    for i in range(first, len(known)):
        name, last = names[i], int((~projected[i]).sum()) - 1
        colour = chart.colour(name, shades[i - first])
        layer = 3 if chart.is_lit(name) else 2
        if last < len(ages) - 1:
            line(chart, panel, ages[last:], complete[i, last:], colour, dashed=True, width=1.4,
                 layer=layer)  # fmt: skip
        line(chart, panel, ages[: last + 1], known[i, : last + 1], colour, marker="o",
             width=LINE - 0.4, layer=layer)  # fmt: skip
        if chart.is_lit(name) if options.highlight else i in (first, len(known) - 1):
            finish = complete[i, -1] if np.isfinite(complete[i, -1]) else known[i, last]
            ends.append((ages[-1], finish, chart.name(name), colour))
        for age, seen, guess in zip(ages, known[i], complete[i], strict=True):
            value = guess if np.isnan(seen) else seen
            if np.isfinite(value):
                kind = "projected" if np.isnan(seen) else "known"
                chart.tip(panel, age, value, [f"{name}, age {age}", f"{number(value)}, {kind}"])
    label_ends(chart, panel, ends)
    panel.set_xlabel(f"Development {triangles.period}")
    panel.set_ylabel(cost)
    number_axis(panel, "x", whole=True, ticks=10)
    panel.grid(False, axis="x")
    number_axis(panel, zero=latest_values(triangles.values[reserves.basis]).min() >= 0)
    return chart
