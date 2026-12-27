"""Charts of copulas, and of the total of several risks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from matplotlib.ticker import FixedFormatter, FixedLocator
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr, ndtri
from scipy.stats import norm

from modelling_toolkit.charts.axes import (
    log_axis,
    name_rows,
    number_axis,
    panel_title,
    row_positions,
)
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    area_look,
    band,
    dot_look,
    dots,
    key,
    line,
    line_look,
    mark,
    steps,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import INK, MUTED, SMALL
from modelling_toolkit.charts.words import number, percent, shorten
from modelling_toolkit.dependence.pairs import written

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.dependence.combine import Combined
    from modelling_toolkit.dependence.fit import Copula

_MOST_DOTS = 2500
_SHARES = (0.95, 0.75, 0.5, 0.25)  # of rows that each contour holds
_FURTHEST = 3.3  # standard deviations
_GRID = 121
_LARGE = 0.95
_TICKS = (0.01, 0.1, 0.5, 0.9, 0.99)
_RAREST = 1000  # draw totals out to 1 in this many


def _source(copula: Copula, shown: int = 0) -> str:
    rows = copula.meta["n_rows"]
    some = f", of which {shown:,} are drawn" if shown and shown < rows else ""
    return f"Data: {copula.meta['name']}, {rows:,} rows{some}"


def _rows(copula: Copula, names: Sequence[str], most: int = _MOST_DOTS) -> pl.DataFrame:
    """Some of the rows, the same ones each time, with where each value stands."""
    seen = copula.seen
    if seen.height > most:
        seen = seen.sample(most, seed=0)
    return seen.select(*names, *(f"{name}|middle" for name in names))


def _heights(copula: Copula, first: str, second: str) -> tuple[np.ndarray, np.ndarray]:
    """The copula's density for two columns that are each normal, on a square grid."""
    at = np.linspace(-_FURTHEST, _FURTHEST, _GRID)
    i, j = copula.columns.index(first), copula.columns.index(second)
    if len(copula.columns) == 2:
        x, y = np.meshgrid(at, at)
        pair = copula.vine.pairs[1, 0]
        places = {copula.vine.order[0]: ndtr(x), copula.vine.order[1]: ndtr(y)}
        if copula.vine.order[0] != i:
            places = {copula.vine.order[0]: ndtr(y), copula.vine.order[1]: ndtr(x)}
        density = pair.log_density(places[copula.vine.order[0]], places[copula.vine.order[1]])
        return at, np.exp(density) * norm.pdf(x) * norm.pdf(y)
    # Columns that are not neighbours in the vine have no formula, so smooth simulated rows.
    drawn = ndtri(copula._drawn(copula.vine, 400_000)[:, [i, j]])
    step = at[1] - at[0]
    edges = np.append(at, at[-1] + step) - step / 2
    counts, _, _ = np.histogram2d(drawn[:, 1], drawn[:, 0], bins=[edges, edges])
    return at, gaussian_filter(counts, 4) / counts.sum() / step**2


def _contours(chart: Chart, panel: Axes, copula: Copula, first: str, second: str) -> None:
    at, heights = _heights(copula, first, second)
    ordered = np.sort(heights.ravel())[::-1]
    held = np.cumsum(ordered) / ordered.sum()
    levels = [ordered[min(np.searchsorted(held, share), len(held) - 1)] for share in _SHARES]
    levels = sorted(set(levels))
    panel.contour(at, at, heights, levels=levels, colors=chart.palette.expected, linewidths=1.6,
                  zorder=5)  # fmt: skip


def _amount_axis(panel: Axes, axis: str, copula: Copula, name: str) -> None:
    """Name places on a normal scale by the amounts that are there."""
    amounts = copula._ranks[name].quantile(np.array(_TICKS))
    kept = [i for i, amount in enumerate(amounts) if i == 0 or amount != amounts[i - 1]]
    scale = panel.xaxis if axis == "x" else panel.yaxis
    scale.set_major_locator(FixedLocator([float(ndtri(_TICKS[i])) for i in kept]))
    scale.set_major_formatter(FixedFormatter([number(amounts[i]) for i in kept]))
    (panel.set_xlim if axis == "x" else panel.set_ylim)(-_FURTHEST, _FURTHEST)


# --- Copulas --------------------------------------------------------------------------------------


@draws
def plot_pair(copula: Copula, *, options: Options) -> Chart:
    """The shape shows how two columns move together: an oval is a Gaussian copula, and a point at
    one corner means that the largest or the smallest come together."""
    first, second = copula.columns
    rows = _rows(copula, copula.columns)
    row = copula.pairs.row(0, named=True)
    names = [shorten(options.name(name)) for name in (first, second)]
    table = rows.select(first, second)
    chart = Chart(
        options,
        title=_pair_title(copula, names),
        subtitle="Each value is placed by its rank, on a normal scale that spreads out both ends "
        f"and is marked with the amounts there. The {written(copula.family)} copula's curves hold "
        f"{', '.join(f'{s:.0%}' for s in _SHARES[::-1][:-1])} and {_SHARES[0]:.0%} of rows",
        source=_source(copula, rows.height),
        reads=f"Dots for rows by {names[0]} and {names[1]}, under the contours of the copula. "
        f"Kendall's tau is {row['tau']:.2f}",
        table=table,
        height=6.6 if not options.is_narrow else 5.4,
    )
    panel = chart.panels[0]
    _dots(chart, panel, rows, first, second)
    _contours(chart, panel, copula, first, second)
    for axis, name in (("x", first), ("y", second)):
        _amount_axis(panel, axis, copula, name)
    for values in list(rows.iter_rows())[:: max(1, rows.height // 400)]:
        chart.tip(panel, float(ndtri(values[2])), float(ndtri(values[3])),
                  [f"{names[0]} {number(values[0])}", f"{names[1]} {number(values[1])}",
                   f"Larger than {values[2]:.0%} and {values[3]:.0%} of rows"])  # fmt: skip
    key(chart, panel, [("Rows", dot_look(chart.palette.actual)),
                       ("Copula", line_look(chart.palette.expected))])  # fmt: skip
    panel.set_xlabel(names[0])
    panel.set_ylabel(names[1])
    return chart


def _dots(
    chart: Chart, panel: Axes, rows: pl.DataFrame, first: str, second: str, size: float = 3.2
) -> None:
    x, y = (ndtri(rows[f"{name}|middle"].to_numpy()) for name in (first, second))
    panel.scatter(x, y, s=size**2, color=chart.palette.actual, alpha=0.45, linewidths=0, zorder=2,
                  rasterized=len(x) > 1000)  # fmt: skip


def _pair_title(copula: Copula, names: list[str]) -> str:
    row = copula.pairs.row(0, named=True)
    both = f"{names[0]} and {names[1]}"
    if row["low"] <= 0 <= row["high"]:
        return f"{both} show no clear link"
    if row["tau"] < 0:
        return f"{both} move in opposite directions"
    small, large = row["small_together"], row["large_together"]
    if large > 1.25 * small:
        return f"{both} are more closely linked when they are large"
    if small > 1.25 * large:
        return f"{both} are more closely linked when they are small"
    return f"{both} move together, about as much at both ends"


@draws
def plot_grid(copula: Copula, *, options: Options) -> Chart:
    """Every two columns: contours over the rows below the diagonal, and Kendall's tau above it."""
    names, count = copula.columns, len(copula.columns)
    rows = _rows(copula, names, 1200)
    chart = Chart(
        options,
        title=f"How {count} columns move together",
        subtitle="Below the diagonal, rows placed by rank on a normal scale, and the copula's "
        "contours. Above it, Kendall's tau with its 95% range, and how often one is among its "
        "largest 5% when the other is",
        source=_source(copula, rows.height),
        reads=f"A grid of {count} by {count} panels",
        table=copula.pairs,
        height=1.6 + options.width * 0.88,
        rows=count,
        columns=count,
    )
    grid = np.array(chart.panels).reshape(count, count)
    inside = 0.8 * options.width / count
    for i in range(count):
        for j in range(count):
            panel = grid[i, j]
            panel.set(xticks=[], yticks=[], xlim=(-_FURTHEST, _FURTHEST),
                      ylim=(-_FURTHEST, _FURTHEST))  # fmt: skip
            panel.spines[:].set_visible(i > j)
            panel.grid(False)
            if i > j:
                _dots(chart, panel, rows, names[j], names[i], 2.4)
                _contours(chart, panel, copula, names[j], names[i])
                continue
            if i == j:
                name = chart.wrap(shorten(options.name(names[i]), 24), inside)
                panel.text(0, 0, name, ha="center", va="center", fontweight="semibold", color=INK)
                continue
            row = copula.pairs.row(
                by_predicate=(pl.col("first") == names[i]) & (pl.col("second") == names[j]),
                named=True,
            )
            tau, ends = _tau(row["tau"]), f"{_tau(row['low'])} to {_tau(row['high'])}"
            words = [(tau, 14, 12, INK)]
            if inside > 0.85:
                large = f"largest: {row['large_together']:.0%}"
                words += [(ends, SMALL, -5, MUTED), (large, SMALL, -18, MUTED)]
            for text, size, up, colour in words:
                panel.annotate(text, (0, 0), xytext=(0, up), textcoords="offset points",
                               ha="center", va="center", fontsize=size, color=colour)  # fmt: skip
            lines = [f"{options.name(names[i])} and {options.name(names[j])}",
                     f"Tau {tau} ({ends})",
                     f"Largest 5% together: {row['large_together']:.0%}"]  # fmt: skip
            chart.tip(panel, 0, 0, lines, width=6, height=6)
    return chart


def _tau(value: float) -> str:
    return f"{'−' if round(value, 2) < 0 else ''}{abs(value):.2f}"


@draws
def plot_spaces(copula: Copula, first: str, second: str, *, options: Options) -> Chart:
    """The same rows in three spaces. Only the margins change, and the copula stays the same."""
    rows = _rows(copula, [first, second])
    names = [shorten(options.name(name)) for name in (first, second)]
    amounts = rows.select(first, second).to_numpy()
    shares = rows.select(f"{first}|middle", f"{second}|middle").to_numpy()
    both = (shares > _LARGE).all(axis=1)
    chart = Chart(
        options,
        title=f"{names[0]} and {names[1]} as amounts, as shares and as normal scores",
        subtitle="The same rows three times. Shares take away the shape of each column and leave "
        "only how the two move together. Normal scores then spread out the ends. The marked rows "
        f"are in the largest {1 - _LARGE:.0%} of both",
        source=_source(copula, rows.height),
        reads=f"Three scatters of the same {rows.height:,} rows, with {both.sum()} marked",
        table=rows,
        height=12.6 if options.is_narrow else 1.7 + options.width / 3,
        rows=3 if options.is_narrow else 1,
        columns=1 if options.is_narrow else 3,
    )
    spaces = (("Amounts", amounts), ("Shares", shares), ("Normal scores", ndtri(shares)))
    for panel, (title, points) in zip(chart.panels, spaces, strict=True):
        for some, colour, size, strength in (
            (~both, chart.palette.actual, 3.2, 0.4), (both, chart.palette.expected, 4.6, 0.95),
        ):  # fmt: skip
            panel.scatter(*points[some].T, s=size**2, color=colour, alpha=strength, linewidths=0,
                          zorder=2 + (size > 4), rasterized=len(points) > 1000)  # fmt: skip
        for axis, values in zip("xy", points.T, strict=True):
            if title == "Amounts" and values.min() > 0 and values.max() > 30 * np.median(values):
                log_axis(panel, axis, values.min() / 1.2, values.max() * 1.2)
            else:
                number_axis(panel, axis, ticks=4, percent=title == "Shares")
        if title == "Shares":
            panel.set(xlim=(0, 1), ylim=(0, 1))
        panel.grid(False)
        panel_title(panel, title)
        panel.set_xlabel(chart.wrap(names[0], 0.27 * options.width))
    chart.panels[0].set_ylabel(names[1])
    if options.is_narrow:
        for panel in chart.panels[1:]:
            panel.set_ylabel(names[1])
    return chart


@draws
def plot_tails(copula: Copula, table: pl.DataFrame, *, options: Options) -> Chart:
    """The share of extreme rows that are extreme in both columns, from one end to the other."""
    names = [shorten(options.name(table[end][0])) for end in ("first", "second")]
    chance = table["chance"][0]
    both = f"{names[0]} and {names[1]}"
    title = (
        f"{both}: the {written(copula.family)} copula fits at both ends"
        if chance >= 0.05
        else f"{both} stray from the {written(copula.family)} copula"
    )
    chart = Chart(
        options,
        title=title,
        subtitle="How often the second is beyond a level when the first is. The left half is for "
        "small values, and the right half for large ones. The shaded range is where 95% of samples "
        "from the copula would be",
        source=_source(copula),
        reads="Dots for the data around a line with a shaded range for the copula, and a dashed "
        "line for unrelated columns",
        table=table,
        height=5,
    )
    panel, colours = chart.panels[0], chart.palette
    top = 0.5
    for end in ("small", "large"):
        rows = table.filter(pl.col("end") == end).drop_nans(["expected", "actual"])
        if rows.is_empty():
            continue
        level = rows["level"].to_numpy()
        band(chart, panel, level, rows["low"], rows["high"], colours.expected)
        line(chart, panel, level, rows["expected"], colours.expected)
        line(chart, panel, level, level if end == "small" else 1 - level, "#8c8c8c", dashed=True)
        dots(chart, panel, level, rows["actual"], colours.actual)
        top = max(top, rows["high"].max(), rows["actual"].max())
        for row in rows.iter_rows(named=True):
            side = "smallest" if end == "small" else "largest"
            part = row["level"] if end == "small" else 1 - row["level"]
            chart.tip(panel, row["level"], row["actual"],
                      [f"In the {side} {part:.0%}", f"Data {row['actual']:.0%}",
                       f"Copula {row['expected']:.0%} ({row['low']:.0%} to {row['high']:.0%})",
                       f"{row['rows']:,} rows in both"])  # fmt: skip
    mark(chart, panel, 0.5)
    key(chart, panel, [("Data", dot_look(colours.actual)), ("Copula", line_look(colours.expected)),
                       ("95% of samples", area_look(colours.expected, 0.18)),
                       ("Unrelated", line_look("#8c8c8c", dashed=True))])  # fmt: skip
    number_axis(panel, "y", percent=True)
    number_axis(panel, "x", percent=True)
    panel.grid(False, axis="x")
    panel.set(xlim=(0, 1), ylim=(0, min(1.0, top * 1.12)))
    panel.set_xlabel("Level, as a share of rows at or below it")
    panel.set_ylabel("Both beyond the level")
    return chart


# --- Totals ---------------------------------------------------------------------------------------


@draws
def plot_total(combined: Combined, *, options: Options) -> Chart:
    """The chance of passing each amount, on a log scale so that rare years can be read."""
    looks = (
        ("independent", "Independent", False), ("assumed", "As assumed", False),
        ("together", "All bad at once", True),
    )  # fmt: skip
    count = len(combined._drawn)
    rarest = max(1 / _RAREST, 10 / count)
    above = np.geomspace(1, rarest, 240)
    ranks = (1 - above) * count - 0.5
    totals = {
        name: np.interp(ranks, np.arange(count), ordered)
        for name, ordered in combined._totals.items()
    }
    row = combined.compare([0.995]).row(0, named=True)
    more = row["total"] / row["independent"] - 1 if row["independent"] > 0 else 0.0
    title = f"1 time in 200, the total passes {number(row['total'])}"
    if combined.words.startswith("independent"):
        looks = looks[1:]
    elif abs(more) >= 0.005:
        side = "more" if more > 0 else "less"
        title += f", {percent(abs(more))} {side} than if risks were independent"
    risks = [shorten(options.name(name), 24) for name in combined.names]
    chart = Chart(
        options,
        title=title,
        subtitle=f"The chance that the total of {len(combined.names)} risks passes each amount, "
        f"{combined.words}. Rare outcomes are lower down, on a log scale",
        source=f"{count:,} simulations of {', '.join(risks)}",
        reads=f"{len(looks)} falling curves, for more and less dependence",
        table=pl.DataFrame({"above": above, **totals}),
        height=5,
    )
    panel, colours = chart.panels[0], chart.palette
    shades = {
        "independent": colours.second,
        "assumed": colours.actual,
        "together": colours.expected,
    }
    for name, words, dashed in looks:
        line(chart, panel, totals[name], above, shades[name], dashed=dashed)
        for amount, share in list(zip(totals[name], above, strict=True))[::12]:
            chart.tip(panel, amount, share, [words, f"Passes {number(amount)}",
                                             f"1 time in {number(1 / share)}"])  # fmt: skip
    mark(chart, panel, 1 / 200, "1 in 200", across=True)
    dots(chart, panel, [row["total"]], [1 / 200], colours.actual, size=8, layer=6)
    # The lowest outcomes would stretch the chart and say nothing about capital.
    low = min(np.interp(0.02 * count, np.arange(count), v) for v in combined._totals.values())
    high = max(values[-1] for values in totals.values())
    log_axis(panel, "y", rarest, 1.3, one_in=True)
    number_axis(panel, "x")
    panel.set_xlim(low, high + 0.03 * (high - low))
    key(chart, panel, [(words, line_look(shades[name], dashed=dashed))
                       for name, words, dashed in looks])  # fmt: skip
    panel.set_xlabel("Total")
    panel.set_ylabel("Chance of more")
    return chart


@draws
def plot_diversification(combined: Combined, level: float, *, options: Options) -> Chart:
    """A waterfall from each risk's own percentile to the total's."""
    start = np.interp(level * len(combined._ordered) - 0.5, np.arange(len(combined._ordered)),
                      np.arange(len(combined._ordered)))  # fmt: skip
    alone = np.array(
        [np.interp(start, np.arange(len(column)), column) for column in combined._ordered.T]
    )
    row = combined.compare([level]).row(0, named=True)
    order = np.argsort(-alone, kind="stable")
    levels = [*np.cumsum(alone[order]), row["total"]]
    names = [shorten(options.name(combined.names[i])) for i in order]
    names = [*names, "Diversification", "Total"]
    saved = row["together"] - row["total"]
    amounts = [*alone[order], -saved, row["total"]]
    part = f", or {percent(row['saved'])} of the margin above the mean" if row["saved"] else ""
    verb = "takes off" if saved >= 0 else "adds"
    chart = Chart(
        options,
        title=f"Diversification {verb} {number(abs(saved))}{part}",
        subtitle=f"Each risk at its own {_ordinal(100 * level)} percentile, and the total at the "
        f"same one, {combined.words}",
        source=f"{len(combined._drawn):,} simulations",
        reads=f"A waterfall of {len(alone)} risks, the diversification between them and the total",
        table=pl.DataFrame({"step": names, "amount": amounts}),
        height=1.9 + 0.42 * len(names),
    )
    panel = chart.panels[0]
    places = row_positions(names)
    steps(chart, panel, places, levels)
    name_rows(chart, panel, places, names)
    ends = [*np.maximum(levels[:-1], np.append(0, levels[:-2])), max(levels[-2:]), levels[-1]]
    for place, end, amount, name in zip(places, ends, amounts, names, strict=True):
        panel.annotate(number(amount), (end, place), xytext=(5, 0), textcoords="offset points",
                       va="center", fontsize=SMALL)  # fmt: skip
        chart.tip(panel, end / 2, place, [name, number(amount)], width=abs(end), height=0.6)
    number_axis(panel, "x", zero=min(levels) >= 0)
    panel.set_xlim(right=max(levels) * 1.0 + 0.1 * (max(levels) - min(0, *levels)))
    panel.set_ylim(-0.6, len(names) - 0.4)
    return chart


def _ordinal(value: float) -> str:
    text = f"{value:g}"
    ending = {"1": "st", "2": "nd", "3": "rd"}.get(text[-1], "th")
    return text + ("th" if text[-2:] in ("11", "12", "13") else ending)
