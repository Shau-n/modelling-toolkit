"""Charts of one model's calibration, ranking and assumed distribution."""

from __future__ import annotations

import numpy as np
import polars as pl
from matplotlib.axes import Axes

from modelling_toolkit.charts.axes import log_axis, number_axis
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    area_look,
    band,
    diagonal,
    dot_look,
    dots,
    histogram,
    key,
    line,
    line_look,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import INK, MUTED, RULE, SMALL
from modelling_toolkit.charts.words import find_misses, number, percent
from modelling_toolkit.evaluation.curves import Calibration, Lorenz, Residuals
from modelling_toolkit.evaluation.plots import About

_WIDE_SPREAD = 8  # the highest prediction over the lowest, beyond which log scales are clearer
_BARS = 40


@draws
def plot_calibration(found: Calibration, *, about: About, options: Options) -> Chart:
    """Actual against predicted at every level, with the spread of predictions below."""
    table = found.table
    title = f"Actual vs predicted {about.rate}, at every level"
    if found.chance < 0.05 and found.stretch is not None:
        first, last = found.stretch
        part = table[first : last + 1]
        actual, expected = part["actual_total"].sum(), part["expected_total"].sum()
        gap = (actual - expected) / part["exposure"].sum()
        if about.ratio and expected > 0:
            gap = actual / expected
        ends = [number(part["predicted"][i], 2) for i in (0, -1)]
        where = ends[0] if ends[0] == ends[1] else " to ".join(ends)
        title = f"Where {about.model} predicts {about.rate} of {where}, actual is "
        title += about.in_words(gap)
    x, y, low, high = (table[n].to_numpy() for n in
                       ("predicted", "actual", "low_by_chance", "high_by_chance"))  # fmt: skip
    logs = x[0] > 0 and x[-1] > _WIDE_SPREAD * x[0]
    chart = Chart(
        options,
        title=title,
        subtitle=f"{about.subtitle}{', on log scales' if logs else ''}. "
        "The curve is the best fit that never falls. The band is where "
        "it would be 95% of the time at each level, if the model were right",
        source=about.source,
        reads="A curve of actual against predicted, over a band around the line where they are "
        "equal, above a histogram of predictions",
        table=table,
        rows=2,
        heights=[3.4, 1],
        share_x=True,
        height=5.6,
    )
    top, bottom = chart.panels
    colours = chart.palette
    start, end = x[0], x[-1] if x[-1] > x[0] else x[0] + 1
    if logs:
        # Nothing at all has no place on a log scale, so it goes below the edge of the panel.
        floor = max(min(x[0], y[y > 0].min(initial=x[0])) / 1.2, x[0] / 5)
        y, low = np.maximum(y, floor / 10), np.maximum(low, floor / 10)
    band(chart, top, x, low, high, colours.expected)
    if logs:
        line(chart, top, x, x, RULE, width=1.2, layer=2)
    else:
        diagonal(chart, top)
    line(chart, top, x, y, colours.actual)
    looks = [("Actual", line_look(colours.actual)),
             ("If the model were right", area_look(colours.expected, 0.18)),
             ("Actual = predicted", line_look(RULE))]  # fmt: skip
    key(chart, top, looks)
    top.set_ylabel(f"Actual {about.rate}")
    if logs:
        log_axis(top, "y", floor, 1.1 * max(y.max(), high.max()))
        edges = np.geomspace(start, end, _BARS + 1)
    else:
        number_axis(top, zero=min(y.min(), low.min()) >= 0)
        number_axis(bottom, "x")
        edges = np.linspace(start, end, _BARS + 1)
    counts = _spread_out(x, table["exposure"].to_numpy(), edges)
    histogram(chart, bottom, edges, counts, colours.exposure)
    if logs:
        log_axis(bottom, "x", start, end)
    number_axis(bottom, zero=True, ticks=3)
    bottom.set_ylabel(about.weight)
    bottom.set_xlabel(f"Predicted {about.rate}")
    for i in np.unique(np.linspace(0, len(x) - 1, 25).astype(int)):
        chart.tip(top, x[i], y[i], [f"Predicted {number(x[i])}", f"Actual {number(y[i])}",
                                    f"By chance {number(low[i])} to {number(high[i])}"
                                    ])  # fmt: skip
    return chart


def _spread_out(x: np.ndarray, weight: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """A histogram of bins. Each one is spread as far as its neighbours, unless there are few."""
    if len(x) < 2 * len(edges):
        return np.histogram(x, edges, weights=weight)[0]
    ends = np.concatenate([[x[0]], (x[1:] + x[:-1]) / 2, [x[-1]]])
    return np.diff(np.interp(edges, ends, np.concatenate([[0], np.cumsum(weight)])))


@draws
def plot_gini(found: Lorenz, *, about: About, options: Options) -> Chart:
    """The Lorenz curve, with the Gini in its title."""
    table = found.table
    x, y, best = (table[n].to_numpy() for n in ("exposure_share", "target_share", "best_share"))
    fifth = 1 - float(np.interp(0.8, x, y))
    title = f"How well {about.model} ranks {about.target}: Gini {found.gini:.2f}"
    clear = found.low > 0
    if clear:
        title = f"Gini {found.gini:.2f}: the riskiest fifth has {percent(fifth)} of {about.target}"
    exposure = "rows" if about.weight == "Rows" else about.weight
    chart = Chart(
        options,
        title=title,
        subtitle=f"{about.subtitle}. The Gini's 95% range is {found.low:.2f} to {found.high:.2f}, "
        "and the band is the same for the curve. A model that cannot rank has 0",
        source=about.source,
        reads=f"A curve of the share of {about.target} against the share of {exposure}, lowest "
        "prediction first, below a straight line for no ranking",
        table=table,
        height=5.6,
    )
    panel = chart.panels[0]
    colours = chart.palette
    line(chart, panel, x, best, MUTED, dashed=True, width=1.4)
    line(chart, panel, [0, 1], [0, 1], RULE, width=1.2, layer=2)
    band(chart, panel, x, table["low"], table["high"], colours.expected)
    line(chart, panel, x, y, colours.expected)
    key(chart, panel, [(about.model, line_look(colours.expected)),
                       ("No ranking", line_look(RULE)),
                       ("Perfect ranking", line_look(MUTED, dashed=True))])  # fmt: skip
    if clear:
        dots(chart, panel, [0.8], [1 - fifth], colours.expected)
    if clear and not options.is_narrow and np.interp(0.97, x, best) < 0.8 - fifth:
        panel.annotate(
            f"Riskiest 20%:\n{percent(fifth)} of {about.target}", (0.8, 1 - fifth),
            xytext=(9, -5), textcoords="offset points", ha="left", va="top", fontsize=SMALL,
            color=INK, zorder=6,
        )  # fmt: skip
    panel.set_xlim(0, 1)
    panel.set_ylim(0, 1)
    number_axis(panel, percent=True)
    number_axis(panel, "x", percent=True)
    panel.set_ylabel(f"Share of {about.target}")
    panel.set_xlabel(f"Share of {exposure}, lowest prediction first")
    for i in np.unique(np.linspace(1, len(x) - 1, 20).astype(int)):
        chart.tip(panel, x[i], y[i], [f"Lowest {percent(x[i])} of {exposure}",
                                      f"{percent(y[i], 1)} of {about.target}"])  # fmt: skip
    return chart


@draws
def plot_residuals(
    found: Residuals,
    *,
    distribution: str,
    about: About,
    corrected: Residuals | None = None,
    options: Options,
) -> Chart:
    """Residuals against what the assumed distribution gives, with a range for chance.

    ``corrected`` has the same results by a corrected distribution, for a second panel.
    """
    table, narrow = found.table, options.is_narrow
    distribution = distribution if distribution in ("gamma",) else distribution.capitalize()
    title = f"Does the {distribution} distribution suit {about.target}?"
    if found.tails.height:
        misses = find_misses(*(found.tails[n] for n in ("times", "low", "high")))
        if misses.clear:
            tail, times = found.tails.row(misses.clear[0])[:2]
            size = f"{times:.1f} times as common as" if times > 1 else "rarer than"
            title = f"Very {tail} values of {about.target} are {size} "
            title += f"the {distribution} distribution gives"
            if corrected is not None and corrected.tails.height:
                after = corrected.tails["times"][misses.clear[0]]
                alike = "" if times > 1 else "as common "
                title += f", and {after:.1f} times {alike}after correction"
    subtitle = f"{about.subtitle}. The band is where each point would be 95% of the time"
    if found.tails.height:
        subtitle += f'. "Very high" or "very low" should be 1 result in {found.one_in:,}'
    reads = (
        "Dots for how unusual results are, against how unusual they should be, beside a "
        "line where the two are equal"
    )
    if corrected is not None:
        reads += ", before and after correcting the distribution"
        table = pl.concat([
            part.table.with_columns(distribution=pl.lit(name))
            for part, name in ((found, distribution), (corrected, "Corrected"))
        ])  # fmt: skip
    both = corrected is not None
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=about.source,
        reads=reads,
        table=table,
        height=9 if both and narrow else 5.6,
        rows=2 if both and narrow else 1,
        columns=2 if both and not narrow else 1,
        share_x=both,
        share_y=both,
    )
    given_by, band_name = f"the {distribution} distribution", f"If {distribution} were right"
    if corrected is None:
        _draw_residuals(chart, chart.panels[0], found, given_by, "Results", band_name)
        return chart
    _draw_residuals(chart, chart.panels[0], found, given_by, "Before", band_name)
    given_by, band_name = "the corrected distribution", "If this were right"
    _draw_residuals(chart, chart.panels[1], corrected, given_by, "After", band_name)
    if not narrow:
        chart.panels[1].set_ylabel("")
    return chart


def _draw_residuals(
    chart: Chart, panel: Axes, found: Residuals, given_by: str, dots_name: str, band_name: str
) -> None:
    x, y, low, high = (found.table[n].to_numpy() for n in
                       ("expected", "residual", "low_by_chance", "high_by_chance"))  # fmt: skip
    colours = chart.palette
    band(chart, panel, x, low, high, colours.expected)
    diagonal(chart, panel)
    dots(chart, panel, x, y, colours.actual, size=5)
    key(chart, panel, [(dots_name, dot_look(colours.actual)),
                       (band_name, area_look(colours.expected, 0.18))
                       ])  # fmt: skip
    number_axis(panel)
    number_axis(panel, "x")
    panel.set_ylabel("Residual (standard normal)")
    panel.set_xlabel(f"What {given_by} gives")
    for i in np.unique(np.linspace(0, len(x) - 1, 25).astype(int)):
        chart.tip(panel, x[i], y[i], [f"Residual {y[i]:.2f}", f"Should be near {x[i]:.2f}",
                                      f"By chance {low[i]:.2f} to {high[i]:.2f}"])  # fmt: skip
