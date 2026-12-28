"""Charts of actual vs expected for one model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

from modelling_toolkit.charts.axes import (
    band_positions,
    bare,
    log_axis,
    name_bands,
    name_rows,
    number_axis,
    panel_title,
    ratio_limits,
    row_positions,
)
from modelling_toolkit.charts.cells import cells, colour_key, colour_scale
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    bars,
    callout,
    dot_look,
    dots,
    exposure_below,
    exposure_beside,
    key,
    line,
    line_look,
    mark,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import DOT, FAINT, INK, MUTED, SMALL
from modelling_toolkit.charts.words import (
    Misses,
    find_misses,
    number,
    percent,
    shorten,
    signed,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_MOST_CALLOUTS = 5
_CALLOUT = 0.26  # inches that a few words need above or below a range
_MOST_CELLS = 12  # across or down
_FURTHEST = 4  # ranges may run past this many times expected, but do not stretch the scale to fit


@dataclass(frozen=True)
class About:
    """What to call things, and whether gaps are ratios.

    A target that can be negative has no sensible ratio, so ``ratio=False`` shows differences.
    """

    target: str
    rate: str
    weight: str
    model: str
    source: str
    ratio: bool = True

    @property
    def none(self) -> int:
        """The value that means no difference."""
        return 1 if self.ratio else 0

    @property
    def axis(self) -> str:
        return "Actual ÷ expected, log scale" if self.ratio else "Actual minus expected"

    @property
    def subtitle(self) -> str:
        return f"{self.rate}, by the {self.model} model"

    def values(self, table: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each gap and the ends of its range."""
        name = "ae" if self.ratio else "difference"
        columns = (table[n].cast(pl.Float64) for n in (name, f"{name}_low", f"{name}_high"))
        return tuple(column.to_numpy() for column in columns)

    def misses(self, table: pl.DataFrame) -> Misses:
        return find_misses(*self.values(table), none=self.none)

    def short(self, value: float) -> str:
        """For a label on the chart."""
        return f"A/E {value:.2f}" if self.ratio else signed(number(value))

    def in_words(self, value: float) -> str:
        """For a title, after the name of the target."""
        side = "above" if value > self.none else "below"
        if not self.ratio:
            return f"{number(abs(value))} {side} expected"
        if value >= 3:
            return f"{number(value, 2)} times expected"
        return f"{percent(abs(value - 1))} {side} expected"

    def lines(self, row: dict[str, Any]) -> list[str]:
        """What web pages show for one band."""
        shown = [f"Actual {number(row['actual_rate'])}", f"Expected {number(row['expected_rate'])}"]
        name, words = ("ae", "A/E") if self.ratio else ("difference", "Difference")
        if row[name] is not None:
            low, high = number(row[f"{name}_low"]), number(row[f"{name}_high"])
            value = f"{row[name]:.2f}" if self.ratio else signed(number(row[name]))
            shown.append(f"{words} {value} (95% range {low} to {high})")
        return [*shown, f"{self.weight} {number(row['exposure'])}"]


def _headline(
    about: About, found: Misses, places: Sequence[str], values: np.ndarray, by: str, kind: str
) -> str:
    """The furthest miss, but only if it is clear. Otherwise, what the chart shows."""
    if not found.clear:
        return f"Actual vs expected {about.target} by {by}"
    first = found.clear[0]
    place, miss = places[first], f"{about.target} {about.in_words(values[first])}"
    if len(found.clear) == 1:
        return f"{place}: {miss}"
    return f"{len(found.clear)} of {found.count} {kind} clearly miss, {place} most: {miss}"


def _subtitle(about: About, found: Misses) -> str:
    return f"{about.subtitle}. {found.by_chance}" if found.count else f"{about.subtitle}. No ranges"


@draws
def plot_actual_expected(
    table: pl.DataFrame, column: str, *, about: About, options: Options
) -> Chart:
    """Rates by ordered band, with exposure in its own panel."""
    label, names = options.name(column), table[column].to_list()
    found = about.misses(table)
    places = [f"{label} {options.name(name)}" for name in names]
    title = _headline(about, found, places, about.values(table)[0], label, "bands")
    return _draw_rates(
        table, names, found, label=label, about=about, options=options, tip=label,
        title=title, exposure=True,
        reads=f"Dots with ranges for actual and a line for expected, in {table.height} bands of "
        f"{label}, above bars of exposure",
    )  # fmt: skip


@draws
def plot_lift(table: pl.DataFrame, *, about: About, options: Options) -> Chart:
    """Rates in bins of equal exposure, from the lowest prediction to the highest."""
    names, found = table["bin"].to_list(), about.misses(table)
    average = table["actual"].sum() / table["exposure"].sum()
    top = table.row(-1, named=True)
    title = f"{about.target} by predicted level, low to high"
    if about.ratio and average > 0 and top["actual_rate_low"] is not None:
        share = percent(top["exposure"] / table["exposure"].sum())
        times = f"{top['actual_rate'] / average:.1f}"
        if table.height > 1 and top["actual_rate_low"] > average and float(times) > 1:
            title = f"The {share} predicted highest have {times} times the average {about.rate}"
    return _draw_rates(
        table, names, found, label="Bin of equal exposure, low to high", about=about,
        options=options, title=title, exposure=False, tip="Bin",
        reads=f"Dots with ranges for actual and a line for expected, in {table.height} bins of "
        "equal exposure, from the lowest prediction to the highest",
    )  # fmt: skip


def _draw_rates(
    table: pl.DataFrame, names: list[str], found: Misses, *, label: str, about: About,
    options: Options, title: str, reads: str, tip: str, exposure: bool,
) -> Chart:  # fmt: skip
    chart = Chart(
        options,
        title=title,
        subtitle=_subtitle(about, found),
        source=about.source,
        reads=reads,
        table=table,
        rows=2 if exposure else 1,
        heights=[3.4, 1] if exposure else None,
        share_x=True,
        groups=names,
    )
    top, bottom = chart.panels[0], chart.panels[-1]
    colours = chart.palette
    x = band_positions(names)
    low, high = (table[f"actual_rate_{end}"].cast(pl.Float64).to_numpy() for end in ("low", "high"))
    rates = table["actual_rate"].to_numpy()
    line(chart, top, x, table["expected_rate"], colours.expected, names=names)
    each = [chart.colour(name, colours.actual) for name in names]
    strong = np.isin(np.arange(len(names)), found.outside)
    dots(chart, top, x, rates, each, low=low, high=high, strong=strong)
    key(chart, top, [("Actual, 95% range", dot_look(colours.actual)),
                     ("Expected", line_look(colours.expected))])  # fmt: skip
    top.set_ylabel(about.rate)
    number_axis(top, zero=min(rates.min(), table["expected_rate"].min()) >= 0)
    _name_misses(chart, top, x, low, high, about.values(table)[0], found, about)
    for i, row in enumerate(table.iter_rows(named=True)):
        chart.tip(top, x[i], rates[i], [f"{tip} {chart.name(names[i])}", *about.lines(row)])
    if exposure:
        exposure_below(chart, bottom, x, table["exposure"], about.weight)
    name_bands(chart, bottom, x, names, label)
    return chart


def _name_misses(
    chart: Chart, panel: Axes, x: np.ndarray, low: np.ndarray, high: np.ndarray, gaps: np.ndarray,
    found: Misses, about: About, *, named: bool = True,
) -> None:  # fmt: skip
    """Write the size of the misses beside their ranges, furthest first, where there is room.

    ``named=False`` leaves out "A/E", where the axis says it.
    """
    room = (chart.options.width - 1) / (np.ptp(x) + 1)  # inches for each band
    taken: list[int] = []
    for i in found.outside:
        text = about.short(gaps[i]).removeprefix("" if named else "A/E ")
        need = (chart.text_width(text, SMALL, "semibold") + 0.08) / room
        if need > 1.2 and i not in found.clear:
            continue  # it would run into the ranges on either side
        if len(taken) < _MOST_CALLOUTS and all(abs(x[i] - x[other]) >= need for other in taken):
            taken.append(i)

    def write() -> None:
        """Place the words, and widen the scale so that they stay inside the panel."""
        scale = panel.yaxis.get_transform()
        bottom, top = start, end = scale.transform(panel.get_ylim())
        share = _CALLOUT / (panel.get_window_extent().height / panel.figure.dpi)
        for i in taken:
            below = gaps[i] < about.none
            spot = float(scale.transform(low[i] if below else high[i]))
            if below and panel.get_ylim()[0] == 0 and spot - start < share * (end - start):
                below, spot = False, float(scale.transform(high[i]))  # no room above zero
            spot = min(max(spot, start), end)  # a range that runs off the panel
            text = about.short(gaps[i]).removeprefix("" if named else "A/E ")
            callout(chart, panel, x[i], float(scale.inverted().transform(spot)), text,
                    below=below, strong=i in found.clear)  # fmt: skip
            if below:
                bottom = min(bottom, (spot - share * top) / (1 - share))
            else:
                top = max(top, (spot - share * bottom) / (1 - share))
        panel.set_ylim(*scale.inverted().transform(np.array([bottom, top])))

    if taken:
        chart.before_layout(write)


@draws
def plot_actual_expected_groups(
    table: pl.DataFrame, column: str, *, about: About, options: Options
) -> Chart:
    """One row for each group, because nothing joins one group to the next."""
    every, label = table.height, options.name(column)
    found = about.misses(table)
    names = table[column].to_list()
    places = [f"{label} {shorten(options.name(name))}" for name in names]
    title = _headline(about, found, places, about.values(table)[0], label, "groups")
    # Clear misses are always shown, then the largest groups.
    # A slide loses a row to a title of two lines.
    most = 25 if options.fixed_height is None else max(1, int((options.fixed_height - 2.4) / 0.3))
    ranked = found.clear + [i for i in range(every) if i not in set(found.clear)]
    chosen = sorted(ranked[i] for i in options.rows_to_show([names[i] for i in ranked], most))
    outside = np.isin(chosen, found.outside)
    table, names = table[chosen], [names[i] for i in chosen]
    subtitle = _subtitle(about, found)
    if table.height < every:
        others = "Clear misses and the largest groups" if found.clear else "The largest groups"
        subtitle += f". {others}, {table.height} of {every}"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=about.source,
        reads=f"One dot with a range for each of {table.height} groups of {label}, beside bars of "
        "exposure",
        table=table,
        columns=2,
        widths=[4, 1],
        share_y=True,
        height=options.rows_height(table.height) + (0.8 if options.is_narrow else 0.3),
        groups=names,
    )
    left, right = chart.panels
    y = row_positions(names)
    colours = [chart.colour(name, chart.palette.actual) for name in names]
    _gap_dots(chart, left, table, y, colours, outside, about, across=True)
    past = [(table[f"ae{end}"] < left.get_xlim()[0]) | (table[f"ae{end}"] > left.get_xlim()[1])
            for end in ("_low", "_high")] if about.ratio else []  # fmt: skip
    gap = "\n" if options.is_narrow else ". "
    arrows = f"{gap}Arrows are on ranges that go further" if any(p.any() for p in past) else ""
    left.set_xlabel(about.axis + arrows)
    shown = np.clip(np.nan_to_num(about.values(table)[0], nan=about.none), *left.get_xlim())
    for i, row in enumerate(table.iter_rows(named=True)):
        chart.tip(left, shown[i], y[i], [chart.name(names[i]), *about.lines(row)])
    exposure_beside(chart, right, y, table["exposure"], about.weight)
    name_rows(chart, left, y, names)
    return chart


def _gap_dots(
    chart: Chart, panel: Axes, table: pl.DataFrame, places: Any, colours: Sequence[str],
    strong: np.ndarray, about: About, *, across: bool = False,
) -> None:  # fmt: skip
    """Dots with ranges around "no difference", with an arrow on ranges that leave the panel."""
    values, low, high = about.values(table)
    axis = "x" if across else "y"
    mark(chart, panel, about.none, across=not across)
    if about.ratio:
        furthest = np.nanmax(np.append(np.where(values > 0, np.maximum(values, 1), 1), 1))
        least = np.nanmin(np.append(np.where(values > 0, np.minimum(values, 1), 1), 1))
        most = max(_FURTHEST, 1.3 * furthest, 1.3 / least)
        start, end = ratio_limits(values, low, high, most=min(most, 100))
        # A group with nothing at all has a ratio of 0, which a log scale puts at the very edge.
        edge = (end / start) ** 0.035
        values = np.where(values < start * edge, start * edge, values)
        log_axis(panel, axis, start, end, ratio=True)
    else:
        known = np.concatenate([values, low, high, [0]])
        reach = [np.nanmin(known), np.nanmax(known)]
        space = 0.06 * (np.ptp(reach) or 1)
        start, end = reach[0] - space, reach[1] + space
        number_axis(panel, axis)
        (panel.set_xlim if across else panel.set_ylim)(start, end)
    place = np.asarray(panel.convert_xunits(places) if not across else places, dtype=float)
    ends = np.where(low < start, start, low), np.where(high > end, end, high)
    pair = (values, place) if across else (place, values)
    dots(chart, panel, *pair, colours, low=ends[0], high=ends[1], strong=strong, across=across)
    for past, side, marker in ((low < start, 0.008, "<" if across else "v"),
                               (high > end, 0.992, ">" if across else "^")):  # fmt: skip
        at = end**side * start ** (1 - side) if about.ratio else end
        for i in np.flatnonzero(past):
            spot = (at, place[i]) if across else (place[i], at)
            panel.plot(*spot, marker, color=colours[i], markersize=DOT - 1, markeredgewidth=0,
                       alpha=1 if strong[i] else FAINT, clip_on=False, zorder=4)  # fmt: skip
    (panel.set_xlim if across else panel.set_ylim)(start, end)


@draws
def plot_actual_expected_over_time(
    table: pl.DataFrame, column: str, *, about: About, options: Options
) -> Chart:
    """Actual against expected by period, above bars of exposure."""
    names, found = table[column].to_list(), about.misses(table)
    places = [options.name(name) for name in names]
    title = _headline(about, found, places, about.values(table)[0], options.name(column), "periods")
    chart = Chart(
        options,
        title=title,
        subtitle=_subtitle(about, found),
        source=about.source,
        reads=f"One dot with a range for each of {table.height} periods, above bars of exposure",
        table=table,
        rows=2,
        heights=[3.4, 1],
        share_x=True,
        groups=names,
    )
    top, bottom = chart.panels
    x = band_positions(names)
    colours = [chart.colour(name, chart.palette.actual) for name in names]
    values, low, high = about.values(table)
    strong = np.isin(np.arange(len(names)), found.outside)
    drawn = np.where(values > 0, values, np.nan) if about.ratio else values
    line(chart, top, x, drawn, chart.palette.actual, names=names, width=1, lone=False)
    _gap_dots(chart, top, table, x, colours, strong, about)
    _name_misses(chart, top, x, low, high, values, found, about, named=False)
    top.set_ylabel(about.axis)
    shown = np.clip(np.nan_to_num(values, nan=about.none), *top.get_ylim())
    for i, row in enumerate(table.iter_rows(named=True)):
        chart.tip(top, x[i], shown[i], [places[i], *about.lines(row)])
    exposure_below(chart, bottom, x, table["exposure"], about.weight)
    name_bands(chart, bottom, x, names)
    return chart


@draws
def plot_worst_features(
    table: pl.DataFrame, *, about: About, overall: float | None, options: Options
) -> Chart:
    """Features ranked by how far their bands stray from expected, beyond what chance gives."""
    every, names = table.height, table["feature"].to_list()
    limit = 1 - 0.95 ** (1 / every)
    clear = table.filter(pl.col("chance") < limit)
    title = "How far actual is from expected, by feature"
    if clear.height:
        worst = clear.row(0, named=True)
        gap, low, high = (percent(worst[n]) if about.ratio else number(worst[n], 2)
                          for n in ("typical_gap", "chance_low", "chance_high"))  # fmt: skip
        title = f"{options.name(worst['feature'])} fits worst: a typical gap of {gap}, "
        title += f"where chance gives {low} to {high}"
    table = table[options.rows_to_show(names)]
    names = table["feature"].to_list()
    subtitle = (
        f"{about.subtitle}. The typical gap across the bands of each feature, once the totals "
        "match. Grey is what chance alone gives 95% of the time"
    )
    if table.height < every:
        subtitle += f". The worst {table.height} of {every}"
    narrow = options.is_narrow
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=about.source + ("" if overall is None else f". A/E in total is {overall:.3f}"),
        reads=f"One dot for each of {table.height} features, on a grey bar for what chance gives",
        table=table,
        columns=1 if narrow else 2,
        widths=None if narrow else [3, 1.3],
        share_y=True,
        height=options.rows_height(table.height) + (1.2 if narrow else 0),
        groups=names,
    )
    panel = chart.panels[0]
    y = row_positions(names)
    low, high, size = (table[n].to_numpy() for n in ("chance_low", "chance_high", "typical_gap"))
    bars(chart, panel, y, high - low, chart.palette.exposure, across=True, width=0.5, base=low)
    beyond, short = size > high, size < low
    dots(chart, panel, size, y,
         [chart.colour(n, chart.palette.actual if b else MUTED)
          for n, b in zip(names, beyond, strict=True)], hollow=short)  # fmt: skip
    looks = [("More than chance", dot_look(chart.palette.actual)),
             ("Less than chance", dot_look(MUTED, hollow=True)),
             ("Within chance", dot_look(MUTED))]  # fmt: skip
    used = beyond.any(), short.any(), not (beyond | short).all()
    key(chart, panel, [look for look, is_used in zip(looks, used, strict=True) if is_used])
    panel.use_sticky_edges = False
    number_axis(panel, "x", percent=about.ratio, zero=True)
    panel.set_xlabel("Typical gap between actual and expected")
    name_rows(chart, panel, y, names)
    show = percent if about.ratio else number
    notes = []
    for i, row in enumerate(table.iter_rows(named=True)):
        lines = [chart.name(names[i]), f"Typical gap {_fine(show, size[i])}",
                 f"By chance {_fine(show, low[i])} to {_fine(show, high[i])}",
                 f"{row['bands']} bands"]  # fmt: skip
        note = ""
        if row["furthest"] is not None:
            worst = about.short(row["ae" if about.ratio else "difference"])
            note = f"{shorten(chart.name(row['furthest']), 16)} ({worst})"
            lines.append(f"Furthest: {chart.name(row['furthest'])} ({worst})")
        notes.append(note)
        chart.tip(panel, size[i], y[i], lines)
    if not narrow:
        beside = chart.panels[1]
        bare(beside)
        panel_title(beside, "Furthest clear miss")
        for place, note in zip(y, notes, strict=True):
            beside.text(0, place, note or "None", va="center", fontsize=SMALL,
                        color=INK if note else MUTED)  # fmt: skip
    return chart


def _fine(show, value: float) -> str:
    return show(value, 1) if show is percent else show(value)


@draws
def plot_actual_expected_pair(
    table: pl.DataFrame, first: str, second: str, *, orders: list[list[str]], about: About,
    options: Options,
) -> Chart:  # fmt: skip
    """A heatmap of actual against expected for two columns. Cells within their range are pale."""
    # Names on two lines need taller rows, and names that stand up need a taller chart.
    longest = [max(len(options.name(name)) for name in order[:_MOST_CELLS]) for order in orders]
    row = 0.5 if longest[1] > (14 if options.is_narrow else 30) else 0.38
    around = 2.8 + (
        1.5 if longest[0] > (20 if options.is_narrow or len(orders[0]) > 6 else 40) else 0
    )
    most = [6 if options.is_narrow else _MOST_CELLS] * 2
    if options.fixed_height is not None:
        most[1] = min(most[1], max(1, int((options.fixed_height - around) / row)))
    kept = [order[:count] for order, count in zip(orders, most, strict=True)]
    left_out = [
        f"{len(order) - count} more of {options.name(name)}"
        for name, order, count in zip((first, second), orders, most, strict=True)
        if len(order) > count
    ]
    table = table.filter(pl.col(first).is_in(kept[0]), pl.col(second).is_in(kept[1]))
    found = about.misses(table)
    across, down = options.name(first), options.name(second)
    places = [f"{across} {options.name(a)} with {down} {options.name(b)}"
              for a, b in table.select(first, second).iter_rows()]  # fmt: skip
    title = _headline(about, found, places, about.values(table)[0], f"{across} and {down}", "pairs")
    subtitle = (
        f"{'Actual ÷ expected' if about.ratio else 'Actual minus expected'} {about.subtitle}. "
        f"Pale cells are inside their 95% range. {found.by_chance if found.count else ''}"
    ).rstrip(". ")
    if found.clear:
        subtitle += ". Outlined cells are clear misses"
    if left_out:
        subtitle += f". Not shown: {' and '.join(left_out)}"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=about.source,
        reads=f"A heatmap of {len(kept[1])} bands of {down} by {len(kept[0])} of {across}",
        table=table,
        height=max(4.2, around + row * len(kept[1])),
    )
    panel = chart.panels[0]
    values = np.full((len(kept[1]), len(kept[0])), np.nan)
    faded = np.zeros(values.shape, bool)
    spots = [(kept[1].index(b), kept[0].index(a))
             for a, b in table.select(first, second).iter_rows()]  # fmt: skip
    for i, spot in enumerate(spots):
        values[spot] = about.values(table)[0][i]
        faded[spot] = i not in found.outside
    # One cell with little data should not make the others look pale, so only misses set the scale.
    telling = values[~faded & np.isfinite(values)]
    if about.ratio:
        logs = np.abs(np.log(telling[telling > 0]))
        reach = np.exp(np.clip(logs.max(initial=0), np.log(1.25), np.log(_FURTHEST)))
        scale = colour_scale(chart, values, ratio=True, limits=(1 / reach, reach))
    else:
        scale = colour_scale(chart, telling if len(telling) else values, centre=0)
    show = (
        (lambda v: f"{v:.2f}" if v < 10 else number(v))
        if about.ratio
        else (lambda v: signed(number(v, 2)))
    )
    cells(chart, panel, values, scale, rows=kept[1], columns=kept[0], faded=faded, show=show,
          ordered=False)  # fmt: skip
    if found.clear:
        boxes = [Rectangle((spots[i][1] - 0.5, spots[i][0] - 0.5), 1, 1) for i in found.clear]
        panel.add_collection(
            PatchCollection(boxes, facecolor="none", edgecolor=INK, linewidth=1.6, zorder=3)
        )
    panel.set_xlabel(across)
    panel_title(panel, down, left_of_axis=True)
    colour_key(chart, panel, scale, about.axis.replace(", log scale", ""))
    for place, spot, row in zip(places, spots, table.iter_rows(named=True), strict=True):
        chart.tip(panel, spot[1], spot[0], [place, *about.lines(row)], width=1, height=1)
    return chart
