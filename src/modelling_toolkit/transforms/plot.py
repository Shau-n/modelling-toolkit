"""Charts of transforms: what one does to the values, and which comes closest to normal."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy import stats

from modelling_toolkit.charts.axes import number_axis, panel_title
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    area_look,
    band,
    histogram,
    key,
    line,
    line_look,
)
from modelling_toolkit.charts.marks import mark as reference
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import LINE
from modelling_toolkit.charts.words import number, percent, shorten

if TYPE_CHECKING:
    from modelling_toolkit.transforms.fit import Transform

_FURTHEST = 0.02  # share of values at each end that go into the last bar
_BINS = 36
_MOST_WAYS = 4


def _source(transform: Transform) -> str:
    return f"Data: {transform.origin}{len(transform._values):,} values"


def _counts(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Edges and shares, with the furthest values in the end bars, and whether any were moved."""
    low, high = np.quantile(values, [_FURTHEST, 1 - _FURTHEST])
    if high <= low:
        low, high = values.min(), values.max()
    # Room to keep all of them if they are not much further out
    if values.max() - high < 0.15 * (high - low):
        high = values.max()
    if low - values.min() < 0.15 * (high - low):
        low = values.min()
    edges = np.linspace(low, high, _BINS + 1)
    counts, _ = np.histogram(np.clip(values, low, high), edges)
    return edges, counts / len(values), bool(values.max() > high or values.min() < low)


@draws
def plot_transform(transform: Transform, *, options: Options) -> Chart:
    """Before, the curve between the two, and after with the normal distribution it aims for."""
    values, name = transform._values, options.name(transform.name)
    moved = transform(values)
    edges, shares, cut = _counts(values)
    edges_after, shares_after, cut_after = _counts(moved)
    grid = np.linspace(edges[0], edges[-1], 200)
    table = pl.DataFrame({
        "from": edges[:-1], "to": edges[1:], "share": shares,
        "new_from": edges_after[:-1], "new_to": edges_after[1:], "new_share": shares_after,
    })  # fmt: skip
    ends = ". The bars at the ends hold all values beyond them" if cut or cut_after else ""
    aim = "" if transform.way == "uniform" else ". The line is a normal distribution"
    chart = Chart(
        options,
        title=_transform_title(transform, shorten(name)),
        subtitle=f"Share of values before and after, and the curve that turns one into the "
        f"other{aim}{ends}",
        source=_source(transform),
        reads="A histogram of the values, the curve of the transform, and a histogram of the "
        "transformed values",
        table=table,
        height=8.2 if options.is_narrow else 3.9,
        rows=3 if options.is_narrow else 1,
        columns=1 if options.is_narrow else 3,
    )
    before, curve, after = chart.panels
    colours = chart.palette
    for panel, at, share, title in (
        (before, edges, shares, "Before"), (after, edges_after, shares_after, "After"),
    ):  # fmt: skip
        histogram(chart, panel, at, share, colours.actual)
        panel_title(panel, title)
        number_axis(panel, "y", percent=True, zero=True, ticks=4)
        number_axis(panel, "x", ticks=4)
        panel.grid(False, axis="x")
        for low, high, part in zip(at[:-1], at[1:], share, strict=True):
            chart.tip(panel, (low + high) / 2, part / 2,
                      [f"{number(low)} to {number(high)}", f"{percent(part, 1)} of values"],
                      width=high - low, height=max(part, 1e-9))  # fmt: skip
    if transform.way != "uniform":
        for panel, at, data in ((before, edges, values), (after, edges_after, moved)):
            middle = np.linspace(at[0], at[-1], 200)
            height = stats.norm(data.mean(), data.std()).pdf(middle) * (at[1] - at[0])
            if panel is after:
                line(chart, panel, middle, height, colours.expected, width=LINE * 0.8)
                panel.set_ylim(0, 1.1 * max(height.max(), panel.dataLim.y1))
    line(chart, curve, grid, transform(grid), colours.expected)
    panel_title(curve, f"The transform: {transform.way}")
    number_axis(curve, "y", ticks=4)
    number_axis(curve, "x", ticks=4)
    before.set_xlabel(chart.wrap(shorten(name), 0.27 * options.width))
    curve.set_xlabel("Before")
    curve.set_ylabel("After")
    after.set_xlabel("New scale")
    return chart


def _transform_title(transform: Transform, name: str) -> str:
    if transform.way == "none":
        return f"{name} is about as close to normal as a transform would make it"
    if transform.way == "uniform":
        return f"{name} as the share of values below it"
    if transform.way == "normal":
        return f"{name} as normal scores, by rank"
    table = transform.ways
    before, after = (
        table.row(by_predicate=pl.col("way") == way, named=True)["miss"]
        for way in ("none", transform.way)
    )
    way = transform.way
    if "power" in transform.learned:
        way = f"{way} with a power of {number(transform.learned['power'], 2)}"
    if after < before:
        less = 1 - after / before
        return f"{name}: {way} takes away {percent(less)} of the distance from normal"
    return f"{name} after {way}, which is no closer to normal"


@draws
def plot_ways(transform: Transform, *, options: Options) -> Chart:
    """Each transform's distance from normal along its range. A flat line at zero is normal.

    This is a Q-Q plot with the diagonal taken out, so that small gaps can be seen.
    """
    ways = transform.ways["way"].to_list()
    shown = [*ways[: _MOST_WAYS - 1], *(["none"] if "none" not in ways[: _MOST_WAYS - 1] else [])]
    if transform.way in ways and transform.way not in shown:
        shown[-2 if len(shown) > 1 else 0] = transform.way
    shown = [*dict.fromkeys(shown), *(w for w in options.highlight if w in ways and w not in shown)]
    table = transform.compare_to_normal(shown)
    best = transform.ways.row(0, named=True)
    chart = Chart(
        options,
        title=f"{shorten(options.name(transform.name))}: {best['way']} comes closest to normal",
        subtitle="How far transformed values are from where a normal distribution would put them. "
        "Level at zero is a perfect fit. The shaded range is where 95% would be by chance",
        source=_source(transform),
        reads=f"A line for each of {len(shown)} transforms, around a level line for normal",
        table=table,
        height=4.9,
        groups=shown,
    )
    panel = chart.panels[0]
    first = table.filter(pl.col("way") == shown[0])
    band(chart, panel, first["normal"], first["low"], first["high"], chart.palette.expected)
    reference(chart, panel, 0, across=True)
    series = list(chart.palette.series)
    colours = {
        way: chart.palette.exposure if way == "none" else series[i % len(series)]
        for i, way in enumerate(shown)
    }
    inside = table.filter(pl.col("normal").abs() <= 3.2)
    limit = float(np.clip(np.abs(inside["gap"].to_numpy()).max(), 0.3, 2.0)) * 1.08
    ends = []
    for way in shown:
        rows = table.filter(pl.col("way") == way)
        colour = chart.colour(way, "#8c8c8c" if way == "none" else colours[way])
        gap = rows["gap"].to_numpy()
        line(chart, panel, rows["normal"], np.where(np.abs(gap) <= limit, gap, np.nan), colour,
             dashed=way == "none", lone=False)  # fmt: skip
        ends.append((way, colour))
        for at, value in list(rows.select("normal", "gap").iter_rows())[::6]:
            if abs(value) <= limit:
                chart.tip(panel, at, value, [way, f"Normal score {at:.2f}", f"Gap {value:+.2f}"])
    key(chart, panel, [*((way, line_look(colour, dashed=way == "none")) for way, colour in ends),
                       ("95% by chance", area_look(chart.palette.expected, 0.18))])  # fmt: skip
    number_axis(panel, "y")
    number_axis(panel, "x")
    panel.set_ylim(-limit, limit)
    panel.grid(False, axis="x")
    label = "Where a normal distribution would put the value, in standard deviations"
    panel.set_xlabel(chart.wrap(label, 0.8 * options.width))
    panel.set_ylabel("Gap, in standard deviations")
    return chart
