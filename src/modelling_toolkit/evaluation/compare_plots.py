"""Charts that compare models."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from matplotlib.ticker import FixedLocator, FuncFormatter

from modelling_toolkit.charts.axes import (
    band_positions,
    bare,
    log_axis,
    name_bands,
    name_rows,
    number_axis,
    panel_title,
    row_positions,
)
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    area_look,
    dot_look,
    dots,
    histogram,
    key,
    line,
    line_look,
    mark,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import BODY, INK, RULE
from modelling_toolkit.charts.words import find_misses, listed, number, percent, shorten, signed
from modelling_toolkit.evaluation.differences import fixed

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_FIRST, _SECOND = "D", "s"  # the marker of each model, on every chart of two
# Where to label changes, for the widest scale that has room for them (highest over lowest).
_CHANGES = {
    2: (-0.3, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3),
    4: (-0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1),
    20: (-0.9, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 4, 9),
    np.inf: (-0.999, -0.99, -0.9, -0.5, 0, 1, 9, 99, 999),
}
_SIDE_LABEL = 1.9  # inches, before the label beside a chart goes onto a second line


def _short(options: Options, name: str) -> str:
    return shorten(options.name(name), 24)


def _label(chart: Chart, panel: Axes, text: str) -> None:
    """Name the bottom axis, on two lines if it is long and the chart is not."""
    panel.set_xlabel(chart.wrap(text, 0.72 * chart.options.width))


def _extra_height(options: Options, title: str, subtitle: str) -> float:
    """Inches to add when the words above a chart take more than the usual three lines."""
    room = options.width - 0.24
    lines = [
        math.ceil(len(text if given is None else given) * letter / room)
        for text, given, letter in (
            (title, options.title, 0.105),
            (subtitle, options.subtitle, 0.074),
        )
    ]
    return 0.23 * max(0, lines[0] - 1) + 0.17 * max(0, lines[1] - 2)


# --- Which model is best --------------------------------------------------------------------------


@draws
def plot_ranking(table: pl.DataFrame, baseline: str, *, options: Options, source: str) -> Chart:
    """One row for each model, best first, with the range of its gap to the best."""
    best, top = table["model"][0], table["explained"][0]
    level = table.filter(pl.col("verdict") == "no clear difference")["model"].to_list()
    about = "Share of deviance explained on unseen rows"
    # With good models, the one with no factors is so far behind that it squeezes them together.
    others = table.filter(pl.col("model") != baseline)
    if best != baseline and baseline not in level and others.height > 1:
        table = others
        about += f", where using no factors ({options.name(baseline)}) scores 0%"
    every = table.height
    table = table[options.rows_to_show(table["model"].to_list())]
    ranges = " Bars are 95% ranges for the gap to the best, pale if there may be none"
    left_out = f". Best {table.height} of {every} models" if table.height < every else ""
    names = table["model"].to_list()
    title = _ranking_title(options, best, level, baseline)
    subtitle = f"{about}.{ranges}{left_out}"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=source,
        reads=f"One dot for each of {table.height} models, best first. All but the best have a "
        "range",
        table=table,
        columns=2 if options.is_narrow else 3,
        widths=[2.4, 1] if options.is_narrow else [5, 0.8, 1.1],
        share_y=True,
        height=options.rows_height(table.height) + _extra_height(options, title, subtitle),
        groups=names,
    )
    panel = chart.panels[0]
    y = row_positions(names)
    behind = [table[name].to_numpy() for name in ("behind", "behind_low", "behind_high")]
    explained, low, high = (100 * (top - gap) for gap in (behind[0], behind[2], behind[1]))
    colours = [chart.colour(name, chart.palette.expected) for name in names]
    mark(chart, panel, 100 * top, dashed=True)
    strong = table["verdict"] != "no clear difference"
    dots(chart, panel, explained, y, colours, low=low, high=high, strong=strong, across=True)
    number_axis(panel, "x")
    panel.set_xlabel("Deviance explained, %")
    gaps = 100 * behind[0][np.array([name != best for name in names], dtype=bool)]
    places = 1 if gaps.min(initial=1) >= 0.1 else 2
    lagging = ["best" if name == best else fixed(100 * gap, places)
               for name, gap in zip(names, behind[0], strict=True)]  # fmt: skip
    if not options.is_narrow:
        _column(chart, 1, y, [f"{fixed(value, places)}%" for value in explained], "Explained")
    _column(chart, -1, y, lagging, "Points behind")
    name_rows(chart, panel, y, names)
    for i, row in enumerate(table.iter_rows(named=True)):
        lines = [chart.name(row["model"]), f"Explains {fixed(explained[i], places)}%"]
        if row["model"] != best:
            ends = " to ".join(fixed(100 * row[end], places) for end in
                               ("behind_low", "behind_high"))  # fmt: skip
            lines.append(f"{lagging[i]} points behind (95% range {ends})")
        if row["actual_vs_expected"] is not None:
            lines.append(f"A/E {row['actual_vs_expected']:.3f}")
        chart.tip(panel, explained[i], y[i], lines)
    return chart


def _ranking_title(options: Options, best: str, level: list[str], baseline: str) -> str:
    """The best is only called clear if it beats every other, so chance has one way in, not many."""
    if best == baseline or baseline in level:
        return "No model is clearly better than using no factors"
    if level:
        tied = listed([options.name(name) for name in level])
        return f"{options.name(best)} explains the most, but not clearly more than {tied}"
    return f"{options.name(best)} explains the most, by a clear margin"


def _column(chart: Chart, place: int, y: np.ndarray, texts: list[str], title: str) -> None:
    """A column of numbers beside the rows, in line with them."""
    panel = chart.panels[place]
    for up, text in zip(y, texts, strict=True):
        panel.text(0, up, text, transform=panel.get_yaxis_transform(), va="center", fontsize=BODY,
                   color=INK)  # fmt: skip
    bare(panel)
    panel_title(panel, title)


# --- Whether the win is consistent ----------------------------------------------------------------


@draws
def plot_folds(
    table: pl.DataFrame, first: str, second: str, *, options: Options, source: str
) -> Chart:
    """One row for each fold, then one for all of them, with the gap between two models."""
    dated = table["period"].is_not_null().any()
    folds = [row["period"] or f"Fold {row['fold']}" for row in table[:-1].iter_rows(named=True)]
    names = [*folds, "All folds"]
    gap, low, high = (100 * table[name].cast(pl.Float64).to_numpy()
                      for name in ("gap", "gap_low", "gap_high"))  # fmt: skip
    found = find_misses(gap[:-1], low[:-1], high[:-1], none=0)
    one, two = options.name(first), options.name(second)
    order = ". Folds run from old to recent" if dated else ""
    title = _folds_title((one, two), gap, low, high, found.clear)
    subtitle = (
        f"How much more deviance {one} explains than {two}, on unseen rows{order}. Bars are 95% "
        f"ranges, pale if there may be no difference. {found.by_chance}"
    )
    # Dates take two lines on a phone.
    spare = 0.12 * len(names) if options.is_narrow and dated else 0
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=source,
        reads=f"One dot with a range for each of {len(folds)} folds, and one for all of them",
        table=table,
        height=options.rows_height(len(names) + 2)
        + spare
        + _extra_height(options, title, subtitle),
        groups=folds,
    )
    panel = chart.panels[0]
    y = np.append(row_positions(folds) + 1.5, 0)  # all of them together are set apart
    panel.axhline(0.75, color=RULE, linewidth=0.8, zorder=1)
    mark(chart, panel, 0)
    strong = (low > 0) | (high < 0)
    looks = [(first, chart.palette.expected, _FIRST, ~(gap < 0)),
             (second, chart.palette.second, _SECOND, gap < 0)]  # fmt: skip
    for _, colour, marker, wins in looks:
        colours = [chart.colour(name, colour) if name in folds else colour
                   for name, won in zip(names, wins, strict=True) if won]  # fmt: skip
        dots(chart, panel, gap[wins], y[wins], colours, low=low[wins], high=high[wins],
             strong=strong[wins], marker=marker, across=True)  # fmt: skip
    key(chart, panel, [(f"{_short(options, name)} ahead", dot_look(colour, marker))
                       for name, colour, marker, _ in looks])  # fmt: skip
    number_axis(panel, "x")
    _label(chart, panel, "Difference in deviance explained, percentage points")
    name_rows(chart, panel, y, names)
    for i, row in enumerate(table.iter_rows(named=True)):
        lines = [names[i]]
        if row["gap"] is None:
            lines.append("No deviance to explain")
        else:
            lines += [f"{chart.name(n)} explains {row[f'{n}_explained']:.1%}"
                      for n in (first, second)]  # fmt: skip
            ends = f"{fixed(low[i], 1)} to {fixed(high[i], 1)}"
            lines.append(f"Difference {fixed(gap[i], 1)} points (95% range {ends})")
        chart.tip(panel, gap[i], y[i], [*lines, f"{row['rows']:,} rows"])
    return chart


def _folds_title(
    names: tuple[str, str], gap: np.ndarray, low: np.ndarray, high: np.ndarray, clear: list[int]
) -> str:
    """Led by all folds together, so that one unusual fold never becomes the headline alone."""
    if min(gap[clear], default=0) < 0 < max(gap[clear], default=0):
        return f"{names[0]} and {names[1]} are each clearly better in some folds"
    if not (low[-1] > 0 or high[-1] < 0):
        return f"No clear difference between {names[0]} and {names[1]} over all folds"
    better, worse = names if gap[-1] > 0 else names[::-1]
    known = gap[:-1][np.isfinite(gap[:-1])]
    against = int((known * np.sign(gap[-1]) < 0).sum())
    if len(clear) == len(known):
        return f"{better} is clearly better than {worse} in every fold"
    if against:
        return (
            f"{better} is better than {worse} overall, but not in {against} of {len(known)} folds"
        )
    return f"{better} explains more than {worse} in every fold, and clearly so overall"


# --- Which is right where they disagree -----------------------------------------------------------


@draws
def plot_double_lift(
    table: pl.DataFrame, first: str, second: str, *, options: Options, target: str,
    exposure: str | None, source: str,
) -> Chart:  # fmt: skip
    """Actual rates and those of two models, across bins of their disagreement."""
    rate = f"Mean {options.name(target)}"
    if exposure:
        rate = f"{options.name(target)} per {options.name(exposure)}"
    actual, low, high, one, two = (
        table[name].cast(pl.Float64).to_numpy()
        for name in ("actual_rate", "actual_low", "actual_high", f"{first}_rate", f"{second}_rate")
    )
    # Actual is closer to one model or the other by which side of the middle it is on.
    middle = (one + two) / 2
    ends = [0, table.height - 1] if table.height > 1 else []
    found = find_misses(*(v[ends] - middle[ends] for v in (actual, low, high)), none=0)
    winners = {ends[i]: (first, second)[int((actual[ends[i]] > middle[ends[i]])
                                            != (one[ends[i]] > two[ends[i]]))]
               for i in found.clear if one[ends[i]] != two[ends[i]]}  # fmt: skip
    label = "ratio" if "ratio" in table.columns else "difference"
    names = table[label].to_list()
    title = _double_lift_title(options, (first, second), winners, one, two, target)
    subtitle = (
        f"{rate}. The better model stays closer to actual at both ends. Bars are 95% ranges for "
        "actual. By chance alone, about 1 in 20 would miss a model that is right"
    )
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=source,
        reads=f"Three lines over {table.height} bins: actual with ranges, "
        f"{options.name(first)} and {options.name(second)}",
        table=table,
        height=5 + _extra_height(options, title, subtitle),
        groups=[first, second],
    )
    panel = chart.panels[0]
    x = band_positions(names)
    colours = chart.palette
    looks = []
    for name, rates, colour, marker in (
        (second, two, chart.colour(second, colours.second), _SECOND),
        (first, one, chart.colour(first, colours.expected), _FIRST),
    ):
        line(chart, panel, x, rates, colour, names=names, lone=False)
        dots(chart, panel, x, rates, colour, marker=marker, size=7)
        looks.insert(0, (chart.name(name), line_look(colour, marker=marker)))
    line(chart, panel, x, actual, colours.actual, names=names, width=1.2, lone=False)
    dots(chart, panel, x, actual, colours.actual, low=low, high=high, layer=4.4)
    key(chart, panel, [("Actual", line_look(colours.actual, marker="o")), *looks])
    for i, row in enumerate(table.iter_rows(named=True)):
        spread = (
            ""
            if row["actual_low"] is None
            else (f" (95% range {number(row['actual_low'])} to {number(row['actual_high'])})")
        )
        lines = [f"{label.capitalize()} {names[i]}", f"Actual {number(row['actual_rate'])}{spread}"]
        lines += [f"{chart.name(n)} {number(row[f'{n}_rate'])}" for n in (first, second)]
        weight = chart.name(exposure) if exposure else "Rows"
        chart.tip(panel, x[i], actual[i], [*lines, f"{weight} {number(row['exposure'])}"])
    per = f" per {_short(options, exposure)}" if exposure else ""
    label_text = f"{'' if exposure else 'Mean '}{_short(options, target)}{per}"
    panel.set_ylabel(chart.wrap(label_text, _SIDE_LABEL))
    number_axis(panel, zero=np.nanmin([actual, low, one, two]) >= 0)
    sign = "÷" if label == "ratio" else "minus"
    name_bands(chart, panel, x, names)
    _label(chart, panel, f"{_short(options, first)} {sign} {_short(options, second)}, "
           "bins of equal exposure")  # fmt: skip
    return chart


def _double_lift_title(
    options: Options, pair: tuple[str, str], winners: dict[int, str], one: np.ndarray,
    two: np.ndarray, target: str,
) -> str:  # fmt: skip
    """Names a model only if chance does not easily explain it, allowing for the two ends."""
    names = {name: options.name(name) for name in pair}
    if not winners:
        first, second = names.values()
        return f"{options.name(target)} where {first} and {second} disagree"
    if len(set(winners.values())) == 2:
        return f"{names[pair[0]]} and {names[pair[1]]} are each closer to actual at one end"
    better = next(iter(winners.values()))
    other = pair[better == pair[0]]
    if len(winners) == 2:
        return f"{names[better]} is closer to actual where it and {names[other]} disagree most"
    (end,) = winners
    more = (one[end] > two[end]) == (better == pair[0])
    return (
        f"{names[better]} is closer to actual where it predicts {'more' if more else 'less'} than "
        f"{names[other]}"
    )


# --- Who gets a different price -------------------------------------------------------------------


@draws
def plot_differences(
    table: pl.DataFrame, first: str, second: str, *, options: Options, beyond: float,
    overall: float, source: str,
) -> Chart:  # fmt: skip
    """Rows by how far one model's prediction is from the other's."""
    one, two = options.name(first), options.name(second)
    shares = {name: table.filter(pl.col("group") == name)["share"].sum()
              for name in ("lower", "within", "higher")}  # fmt: skip
    moved = shares["lower"] + shares["higher"]
    limit = _share(beyond)
    if abs(overall) < 0.0005:
        total = f"In total, {one} predicts the same as {two}"
    else:
        direction = "more" if overall > 0 else "less"
        total = f"In total, {one} predicts {abs(overall):.1%} {direction} than {two}"
    title = f"{one} and {two} differ by more than {limit} on {_share(moved)} of rows"
    if not moved:
        title = f"{one} and {two} never differ by more than {limit}"
    subtitle = f"{total}. The bars at each end include anything further out"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=source,
        reads=f"A histogram of {one} relative to {two}, with {_share(shares['lower'])} of rows "
        f"more than {limit} lower and {_share(shares['higher'])} more than {limit} higher",
        table=table,
        height=5 + _extra_height(options, title, subtitle),
    )
    panel = chart.panels[0]
    colours = {"lower": chart.palette.actual, "within": chart.palette.exposure,
               "higher": chart.palette.expected}  # fmt: skip
    edges = 1 + np.append(table["change_low"].to_numpy(), table["change_high"][-1])
    histogram(chart, panel, edges, table["share"], [colours[name] for name in table["group"]])
    log_axis(panel, "x", edges[0], edges[-1], ratio=True)
    changes = next(c for widest, c in _CHANGES.items() if edges[-1] / edges[0] <= widest)
    ticks = [1 + change for change in changes if edges[0] <= 1 + change <= edges[-1]]
    panel.xaxis.set_major_locator(FixedLocator(ticks))
    panel.xaxis.set_major_formatter(FuncFormatter(lambda ratio, _: _change(ratio - 1)))
    panel.grid(False, axis="x")
    number_axis(panel, percent=True, zero=True)
    texts = {"lower": f"More than {limit} lower", "within": f"Within {limit}",
             "higher": f"More than {limit} higher"}  # fmt: skip
    key(chart, panel, [(f"{text}: {_share(shares[name])}", area_look(colours[name]))
                       for name, text in texts.items()])  # fmt: skip
    panel.set_ylabel("Share of rows")
    _label(chart, panel, f"{_short(options, first)} relative to {_short(options, second)}, "
           "log scale")  # fmt: skip
    last = table.height - 1
    for i, row in enumerate(table.iter_rows(named=True)):
        ends = [_change(row["change_low"], 1), _change(row["change_high"], 1)]
        name = " to ".join(ends)
        if i in (0, last):
            name = f"{ends[1]} or lower" if i == 0 else f"{ends[0]} or higher"
        lines = [name, f"{row['share']:.1%} of rows", f"{row['rows']:,} rows"]
        middle = (edges[i] + edges[i + 1]) / 2
        chart.tip(panel, middle, row["share"] / 2, lines, width=edges[i + 1] - edges[i],
                  height=row["share"])  # fmt: skip
    return chart


def _share(share: float) -> str:
    """A whole percentage, unless that would hide a small one or turn most into all."""
    share = round(share, 12)  # shares added up can miss 0% and 100% by a hair
    if 0 < share < 0.01 or 0.99 < share < 1:
        return "under 0.1%" if share < 0.001 else "over 99.9%" if share > 0.999 else f"{share:.1%}"
    return percent(share)


def _change(change: float, digits: int = 0) -> str:
    if abs(change) < 1e-9:
        return "0%"
    return signed(percent(change, digits))
