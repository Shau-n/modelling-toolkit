"""Charts of suggested causes, and of the effect of a change."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from modelling_toolkit.causal.suggest import STRONG
from modelling_toolkit.charts.axes import (
    bare,
    log_axis,
    name_rows,
    number_axis,
    panel_title,
    ratio_limits,
    row_positions,
    time_axis,
)
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    DASHES,
    area_look,
    band,
    bars,
    beyond,
    dot_look,
    dots,
    key,
    label_ends,
    line,
    line_look,
    mark,
    shade,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import BODY, DOT, INK, MUTED, REST, RULE
from modelling_toolkit.charts.words import find_misses, listed, number, percent, shorten, signed

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.causal.change import ChangeEffect
    from modelling_toolkit.causal.suggest import Causes

_BOX, _DIRECT = "#f4f4f4", "#e4eefb"
_LINK = "#b5b5b5"
_SWEEPS = 10
_LONGEST_NAME = 20  # letters on one line of a box
_BETWEEN = 0.75  # inches between two boxes, for the arrow
_WEAK, _FADED = 0.05, 0.4  # links that explain less than this share are pale
_SHADE = 0.18
_MARKERS = {"direct": "o", "indirect": "D", "related": "s", "none": "X"}
_ROLE_NAMES = {"direct": "Direct", "indirect": "Indirect", "related": "Related", "none": "No sign"}


@draws
def plot_causes(causes: Causes, *, options: Options) -> Chart:
    """Arrows are suggested directions. Plain dashed lines are links that could go either way.

    Direct columns are shaded instead of joined to it, which would hide the rest.
    """
    from matplotlib.patches import FancyArrowPatch

    target = options.name(causes.meta["target"])
    links = [row for row in causes.links.to_dicts() if row["effect"] != causes.meta["target"]]
    roles = causes.drivers.filter(causes.drivers["role"] == "direct")
    direct = set(roles["column"])
    linked = {name for row in links for name in (row["cause"], row["effect"])}
    names = [name for name in causes.drivers["column"] if name in linked | direct]
    places = _layout(names, links)
    columns = int(max((x for x, _ in places.values()), default=0)) + 1
    tallest = max(sum(x == column for x, _ in places.values()) for column in range(columns))
    boxes = {name: _box_words(options.name(name)) for name in names}
    longest = max((len(part) for text in boxes.values() for part in text.split("\n")), default=0)

    chart = Chart(
        options,
        title=f"What adds information about {target}",
        subtitle="Possible causes to check, not proof. Thicker is stronger, and pale links explain "
        f"under {_WEAK:.0%} of the variation",
        source=f"Data: {causes.meta['name']}, {causes.meta['n_rows']:,} rows",
        reads=f"A graph of {len(names)} columns, joined by {len(links)} links. Shaded columns add "
        "information directly",
        table=causes.links,
        height=max(4.5, 0.75 * tallest + 1.9),
        width=(0.075 * longest + 0.3 + _BETWEEN) * columns,
        groups=names,
        zoom=True,
    )
    panel, blue = chart.panels[0], chart.palette.actual
    labels = {
        name: panel.text(
            *places[name], boxes[name], ha="center", va="center", fontsize=9, zorder=3,
            linespacing=1, color=INK if chart.is_lit(name) else MUTED,
            bbox={
                "boxstyle": "round,pad=0.45",
                "edgecolor": chart.colour(name, blue) if name in direct else REST,
                "facecolor": _DIRECT if name in direct and chart.is_lit(name) else _BOX,
            },
        )
        for name in names
    }  # fmt: skip
    for row in links:
        settled = row["direction"] != "unsettled"
        start, end = row["cause"], row["effect"]
        lit = not options.highlight or chart.is_lit(start) or chart.is_lit(end)
        panel.add_patch(FancyArrowPatch(
            places[start], places[end],
            patchA=labels[start].get_bbox_patch(), patchB=labels[end].get_bbox_patch(),
            connectionstyle="arc3,rad=0.12", shrinkA=2, shrinkB=2, mutation_scale=13,
            arrowstyle="-|>" if settled else "-", linestyle="-" if settled else DASHES,
            color=blue if settled and lit else _LINK, linewidth=1 + 2 * row["strength"] ** 0.5,
            zorder=2 if settled else 1, alpha=1 if lit and row["strength"] >= _WEAK else _FADED,
        ))  # fmt: skip
        middle = [sum(ends) / 2 for ends in zip(places[start], places[end], strict=True)]
        chart.tip(panel, *middle, [
            f"{options.name(start)} {'to' if settled else 'and'} {options.name(end)}",
            f"Direction: {row['direction']}", f"Strength {number(row['strength'])}",
        ])  # fmt: skip
    for row in causes.drivers.iter_rows(named=True):
        if row["column"] in places:
            name = options.name(row["column"])
            chart.tip(panel, *places[row["column"]], [
                name, f"Role: {row['role']}", f"Strength {number(row['strength'])}",
                f"In {row['stability']:.0%} of random halves of the data",
            ], width=0.6, height=0.6)  # fmt: skip
    low = min((y for _, y in places.values()), default=0)
    high = max((y for _, y in places.values()), default=0)
    panel.set_xlim(-0.55, columns - 0.45)
    panel.set_ylim(low - 0.6, high + 0.6)
    bare(panel)
    direct_look = {"area": True, "facecolor": _DIRECT, "edgecolor": blue, "linewidth": 1}
    key(chart, panel, [("Adds information directly", direct_look),
                       ("Suggested direction", {"color": blue, "linewidth": 2, "marker": ">",
                                                "markevery": [1]}),
                       ("Linked, direction unknown", line_look(_LINK, dashed=True))])  # fmt: skip
    return chart


def _box_words(name: str) -> str:
    """A name on up to two lines, broken where one word ends."""
    name = shorten(name, 2 * _LONGEST_NAME)
    if len(name) <= _LONGEST_NAME:
        return name
    breaks = [i for i, letter in enumerate(name) if letter in " _-." and 0 < i < len(name) - 1]
    middle = min(breaks, key=lambda i: abs(i - len(name) / 2), default=len(name) // 2)
    return f"{name[: middle + 1].rstrip()}\n{name[middle + 1 :]}"


def _layout(names: list[str], links: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Causes to the left of their effects, each near the average height of what it links to."""
    layer = dict.fromkeys(names, 0)
    for _ in names:
        for row in links:
            if row["direction"] != "unsettled":
                layer[row["effect"]] = max(layer[row["effect"]], layer[row["cause"]] + 1)
    neighbours: dict[str, list[str]] = {name: [] for name in names}
    for row in links:
        neighbours[row["cause"]].append(row["effect"])
        neighbours[row["effect"]].append(row["cause"])
    height = dict.fromkeys(names, 0.0)
    for sweep in range(_SWEEPS):
        for column in range(max(layer.values(), default=0) + 1):
            members = [name for name in names if layer[name] == column]
            if sweep:
                members.sort(key=lambda n: np.mean([height[m] for m in neighbours[n]] or [0]))
            for i, name in enumerate(members):
                height[name] = i - (len(members) - 1) / 2
    # Neighbouring columns sit at slightly different heights, so that long links miss the boxes.
    return {name: (layer[name], height[name] + 0.3 * (layer[name] % 2)) for name in names}


# --- How strong and repeatable each driver is -----------------------------------------------------


@draws
def plot_drivers(causes: Causes, *, options: Options) -> Chart:
    """One row for each feature: what it adds, what it says alone, and how repeatable that is."""
    target, every = options.name(causes.meta["target"]), causes.drivers
    kept = options.rows_to_show(every["column"].to_list())
    table = every[kept]
    names, roles = table["column"].to_list(), table["role"].to_list()
    subtitle = (
        "Share of the variation explained, which is small for rare events. Pale dots are each "
        "column alone. The others are what it adds once the direct ones are known. Bars are the "
        "share of random halves of the data in which it is direct"
    )
    if len(kept) < every.height:
        subtitle += f". {len(kept)} of {every.height} columns are shown"
    chart = Chart(
        options,
        title=_drivers_title(every, options, target),
        subtitle=f"{subtitle}. Possible causes to check, not proof",
        source=f"Data: {causes.meta['name']}, {causes.meta['n_rows']:,} rows",
        reads=f"Two dots for each of {len(names)} columns, for what it explains alone and what it "
        "adds, beside the share of random halves of the data in which it was direct",
        table=table,
        columns=2,
        widths=[2.6, 1.1] if options.is_narrow else [4, 1],
        share_y=True,
        height=options.rows_height(len(names)) + 0.3,
        groups=every["column"].to_list(),
    )
    (panel, beside), blue = chart.panels, chart.palette.actual
    y = row_positions(names)
    dots(chart, panel, table["strength_alone"], y, REST, size=DOT - 1)
    for role, marker in _MARKERS.items():
        rows = [i for i, each in enumerate(roles) if each == role]
        colours = [chart.colour(names[i], blue if role == "direct" else MUTED) for i in rows]
        if rows:
            dots(chart, panel, table["strength"].gather(rows), y[rows], colours, marker=marker,
                 layer=5)  # fmt: skip
    number_axis(panel, "x", percent=True, ticks=5)
    panel.set_xlim(left=-0.03 * max(panel.get_xlim()[1], 1e-12))
    panel.set_xlabel(f"Share of the variation in {shorten(target, 24)}")
    key(chart, panel, [
        (_ROLE_NAMES[role], dot_look(blue if role == "direct" else MUTED, marker))
        for role, marker in _MARKERS.items() if role in roles
    ] + [("Alone", dot_look(REST))])  # fmt: skip
    colours = [chart.colour(name, chart.palette.exposure) for name in names]
    bars(chart, beside, y, table["stability"], colours, across=True, width=0.5)
    beyond(chart, beside, table["stability"], y, [f"{each:.0%}" for each in table["stability"]])
    bare(beside)
    panel_title(beside, "Direct in")
    name_rows(chart, panel, y, names)
    for place, row in zip(y, table.iter_rows(named=True), strict=True):
        lines = [chart.name(row["column"]), f"Role: {_ROLE_NAMES[row['role']].lower()}"]
        if row["through"]:
            lines.append(f"Through {listed([chart.name(name) for name in row['through']])}")
        lines += [
            f"Adds {_share(row['strength'])}",
            f"Alone {_share(row['strength_alone'])}",
            f"Direct in {row['stability']:.0%} of random halves of the data",
        ]
        chart.tip(panel, row["strength"], place, lines)
    return chart


def _drivers_title(drivers: pl.DataFrame, options: Options, target: str) -> str:
    """Names only columns that nearly every half of the data agrees on."""
    direct = drivers.filter(pl.col("role") == "direct")
    firm = direct.filter(pl.col("stability") >= STRONG)["column"].to_list()
    if not firm:
        return f"No column clearly adds information about {target}"
    if len(firm) == 1:
        return f"Only {options.name(firm[0])} clearly adds information about {target}"
    title = f"{len(firm)} columns clearly add information about {target}"
    if firm[0] == direct["column"][0]:  # the strongest might not be repeatable
        title += f", {options.name(firm[0])} the most"
    return title


def _share(value: float) -> str:
    return f"{100 * value:.2g}%"


# --- What a change did ----------------------------------------------------------------------------


@draws
def plot_change(change: ChangeEffect, *, options: Options) -> Chart:
    """Actual and expected rates of the affected group, with the time since the change shaded."""
    meta, table = change.meta, change.periods
    target, since = options.name(meta["target"]), table.filter("after")
    rate = f"{target} per {options.name(meta['exposure'])}" if meta["exposure"] else target
    method = meta["method"].replace("_", " ").capitalize()
    chance = "" if change.is_clear else ", which could be chance"
    chart = Chart(
        options,
        title=f"Effect on {target}: {_minus(change.describe())}{chance}",
        subtitle=f"{rate}. {method}. Ranges are 95%, and the shaded one is for each period alone"
        f"{_warning(change)}",
        source=f"Data: {meta['name']}",
        reads=f"Two lines over {table.height} periods, actual and expected without the change, "
        f"which came at {meta['since']}, with a range around what was expected from then on",
        table=table,
    )
    panel, colours = chart.panels[0], chart.palette
    x = table["period"]
    if since.height == 1:
        dots(chart, panel, since["period"], since["expected_rate"], colours.expected,
             low=since["expected_low"], high=since["expected_high"], layer=3)  # fmt: skip
    else:
        low, high = (since[name].cast(float).to_numpy() for name in _EXPECTED)
        band(chart, panel, since["period"], low, high, colours.expected, strength=_SHADE)
    line(chart, panel, x, table["expected_rate"], colours.expected)
    line(chart, panel, x, table["actual_rate"], colours.actual)
    dots(chart, panel, x, table["actual_rate"], colours.actual, size=5.5)
    _shade_since(chart, panel, change)
    key(chart, panel, [("Actual", line_look(colours.actual, marker="o")),
                       ("Expected without it", line_look(colours.expected)),
                       ("Its 95% range", area_look(colours.expected, _SHADE))])  # fmt: skip
    for row in table.iter_rows(named=True):
        lines = [row["period"], f"Actual {number(row['actual_rate'])}",
                 f"Expected {number(row['expected_rate'])}"]  # fmt: skip
        if row["expected_low"] is not None:
            lines.append(f"95% range {_ends(row, *_EXPECTED)}")
        chart.tip(panel, row["period"], row["actual_rate"], lines)
    panel.set_ylabel(rate)
    lowest = min(table[name].min() for name in ("actual_rate", "expected_rate"))
    number_axis(panel, zero=lowest >= 0)
    time_axis(panel, x)
    return chart


@draws
def plot_build_up(change: ChangeEffect, *, options: Options) -> Chart:
    """The gap in each period above, and the gap so far since the change below."""
    meta, table = change.meta, change.build_up
    target, since = options.name(meta["target"]), table.filter("after")
    counted, last = meta["counted"], since.row(-1, named=True)
    misses = find_misses(since["gap"], since["gap_low"], since["gap_high"], none=0)
    unit = target if counted else f"average {target}"
    chart = Chart(
        options,
        title=_build_up_title(change, target, since.height),
        subtitle=f"Gap in {unit} against what was expected without the change. Ranges are 95%. "
        f"{misses.by_chance}{_warning(change)}",
        source=f"Data: {meta['name']}",
        reads=f"Dots for the gap in each of {table.height} periods, with ranges for the "
        f"{since.height} since {meta['since']}, above a line of the "
        f"{'total' if counted else 'average'} so far",
        table=table,
        rows=2,
        share_x=True,
        height=6,
    )
    (each, total), blue = chart.panels, chart.palette.actual
    before = table.filter(~pl.col("after"))
    dots(chart, each, before["period"], before["gap"], RULE, size=5.5)
    strong = np.isin(np.arange(since.height), misses.outside)
    dots(chart, each, since["period"], since["gap"], blue, low=since["gap_low"].cast(float),
         high=since["gap_high"].cast(float), strong=strong)  # fmt: skip
    ranges = [since[name].cast(float).to_numpy() for name in ("so_far_low", "so_far_high")]
    if since.height == 1:
        dots(chart, total, since["period"], since["so_far"], blue, low=ranges[0], high=ranges[1])
    else:
        band(chart, total, since["period"], *ranges, blue, strength=_SHADE)
        line(chart, total, since["period"], since["so_far"], blue)
    words = signed(number(last["so_far"]))
    if last["so_far_low"] is not None:
        words += f"\n{_ends(last, 'so_far_low', 'so_far_high')}"
    for panel, title in (
        (each, "In each period. Grey is before the change, which the method was fitted to"),
        (total, "Total so far" if counted else "Average so far"),
    ):
        mark(chart, panel, 0, across=True)
        end = _shade_since(chart, panel, change, named=panel is each)
        number_axis(panel, ticks=5)
        panel_title(panel, chart.wrap(title, 0.8 * options.width))
    label_ends(chart, total, [(end, last["so_far"], words, blue)])
    for row in table.iter_rows(named=True):
        lines = [row["period"], f"Gap {signed(number(row['gap']))}"]
        if row["gap_low"] is not None:
            lines.append(f"95% range {_ends(row, 'gap_low', 'gap_high')}")
        chart.tip(each, row["period"], row["gap"], lines)
        if row["so_far"] is not None:
            lines = [row["period"], f"So far {signed(number(row['so_far']))}"]
            if row["so_far_low"] is not None:
                lines.append(f"95% range {_ends(row, 'so_far_low', 'so_far_high')}")
            chart.tip(total, row["period"], row["so_far"], lines)
    time_axis(total, table["period"])
    return chart


def _build_up_title(change: ChangeEffect, target: str, periods: int) -> str:
    size = change.build_up["so_far"][-1]
    if not change.is_clear or change.check_failed:
        doubt = "the check failed" if change.check_failed else "it could be chance"
        return f"{target} against expected since the change: {signed(number(size))}, but {doubt}"
    side = "above" if size > 0 else "below"
    over = "in the first period" if periods == 1 else f"over {periods} periods"
    average = "" if change.meta["counted"] else " on average"
    return f"{target}: {number(abs(size))} {side} expected{average} {over} since the change"


@draws
def plot_check(change: ChangeEffect, *, options: Options) -> Chart:
    """The effect, and what the same method finds before there was any change."""
    meta, check = change.meta, change.meta["check"]
    target = options.name(meta["target"])
    found = [("Effect", meta)] + ([] if check is None else [("Check", check)])
    table = pl.DataFrame([
        {"what": what, "since": each["since"], "effect": each["effect"], "low": each["low"],
         "high": each["high"]} for what, each in found
    ])  # fmt: skip
    subtitle = f"Effect on {target}. Bars are 95% ranges. "
    if check is None:
        subtitle += "There are too few periods before the change to check the method on them"
    else:
        subtitle += (
            "The check runs the same method on the time before the change, where there is nothing "
            "to find. It fails by chance about 1 time in 15"
        )
    chart = Chart(
        options,
        title=_check_title(change, target),
        subtitle=subtitle,
        source=f"Data: {meta['name']}",
        reads=f"A dot with a range for the effect since {meta['since']}"
        + ("" if check is None else f", above one for a pretend change at {check['since']}"),
        table=table,
        height=3.2,
    )
    panel, blue = chart.panels[0], chart.palette.actual
    names = [f"Since the change, {meta['since']}"]
    names += [] if check is None else [f"Check: pretend it was {check['since']}"]
    y = row_positions(names)
    # A ratio is drawn on a log scale, so that halving and doubling are equally far from nothing.
    shift = 1 if change.is_ratio else 0
    value, low, high = (table[name].to_numpy() + shift for name in ("effect", "low", "high"))
    mark(chart, panel, shift)
    clear = (table["low"] > 0) | (table["high"] < 0)
    dots(chart, panel, value, y, [blue, MUTED][: len(y)], low=low, high=high, strong=clear,
         across=True)  # fmt: skip
    if change.is_ratio:
        log_axis(panel, "x", *ratio_limits(value, low, high), ratio=True)
        panel.xaxis.set_major_formatter(lambda v, _: _percent_change(v))
    else:
        number_axis(panel, "x", percent=meta["binary"])
    name_rows(chart, panel, y, names)
    for place, at, row in zip(y, value, table.iter_rows(named=True), strict=True):
        words = _minus(change.describe(row))
        _write_above(chart, panel, at, place, words)
        chart.tip(panel, at, place, [row["what"], f"From {row['since']}", words])
    return chart


def _write_above(chart: Chart, panel: Axes, x: float, y: float, words: str) -> None:
    """Words over a dot, moved sideways if they would leave the panel."""
    note = panel.annotate(
        words, (x, y), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom",
        fontsize=BODY, color=INK, zorder=6, annotation_clip=False,
        bbox={"facecolor": "white", "linewidth": 0, "pad": 1},
    )  # fmt: skip

    def move() -> None:
        box, room = note.get_window_extent(), panel.get_window_extent()
        shift = max(room.x0 - box.x0, 0) + min(room.x1 - box.x1, 0)
        note.xyann = (shift * 72 / panel.figure.dpi, 9)

    chart.after_layout(move)


def _check_title(change: ChangeEffect, target: str) -> str:
    """Says that the check supports an effect only if it could have noticed one of that size."""
    check, effect = change.meta["check"], change.effect
    if change.check_failed:
        return f"The check failed, so do not rely on the effect on {target}"
    if not change.is_clear:
        return f"No clear effect on {target}"
    if check is None:
        return f"The effect on {target} is clear, but could not be checked"
    if check["low"] <= effect <= check["high"]:
        return f"The effect on {target} is clear, but the check is too uncertain to support it"
    return f"The effect on {target} is clear, and the check finds nothing before it"


@draws
def plot_comparison(change: ChangeEffect, *, options: Options) -> Chart:
    """Ranked bars of what each group counts for in a synthetic control."""
    every = change.comparison
    if every is None:
        raise ValueError(
            "Only synthetic control gives each comparison group a share. Pass "
            "method='synthetic_control' to MeasureChange."
        )
    groups = every["group"].to_list()
    table = every[options.rows_to_show(groups)]
    names = table["group"].to_list()
    subtitle = "Share of what was expected without the change that comes from each group"
    if table.height < every.height:
        subtitle += f". {table.height} of {every.height} groups are shown"
    chart = Chart(
        options,
        title=_comparison_title(every, options),
        subtitle=f"{subtitle}. If something else happened to a large one, the effect is wrong",
        source=f"Data: {change.meta['name']}",
        reads=f"One bar for each of {len(names)} comparison groups, largest first",
        table=table,
        height=options.rows_height(len(names)),
        groups=groups,
    )
    panel = chart.panels[0]
    y = row_positions(names)
    texts = [_share(each) if each < 0.01 else percent(each) for each in table["share"]]
    colours = [chart.colour(name, chart.palette.expected) for name in names]
    bars(chart, panel, y, table["share"], colours, across=True)
    beyond(chart, panel, table["share"], y, texts, BODY)
    bare(panel)
    panel.tick_params(labelleft=True)
    name_rows(chart, panel, y, names)
    for place, name, share, text in zip(y, names, table["share"], texts, strict=True):
        chart.tip(panel, share / 2, place, [chart.name(name), f"{text} of the comparison"],
                  width=share, height=0.72)  # fmt: skip
    return chart


def _comparison_title(table: pl.DataFrame, options: Options) -> str:
    """Names up to three groups if they make up most of the comparison."""
    names = [shorten(options.name(name), 24) for name in table["group"]]
    if len(names) == 1:
        return f"The comparison is {names[0]} alone"
    running = table["share"].cum_sum()
    most = next((i + 1 for i in range(min(3, len(names))) if running[i] >= 0.5), None)
    if most is None:
        return f"The comparison is spread over {len(names)} groups"
    verb = "makes" if most == 1 else "make"
    return f"{listed(names[:most])} {verb} up {running[most - 1]:.0%} of the comparison"


# --- Helpers --------------------------------------------------------------------------------------

_EXPECTED = ("expected_low", "expected_high")


def _shade_since(chart: Chart, panel: Axes, change: ChangeEffect, *, named: bool = True) -> float:
    """Shade the time since the change, to half a period past the last one, and return where."""
    at = np.asarray(panel.convert_xunits(change.periods["period"].to_list()), dtype=float)
    half = (at[-1] - at[0]) / (len(at) - 1) / 2
    start = at[change.periods["after"].arg_max()]
    words = "Change" if chart.options.is_narrow else f"Change from {change.meta['since']}"
    mark(chart, panel, start, words if named else "", dashed=True)
    shade(chart, panel, start, at[-1] + half)
    panel.set_xlim(at[0] - half, at[-1] + half)
    return float(at[-1] + half)


def _warning(change: ChangeEffect) -> str:
    if not change.check_failed:
        return ""
    return ". Do not rely on this: the check also finds an effect before the change"


def _ends(row: dict[str, Any], low: str, high: str) -> str:
    return f"{number(row[low])} to {number(row[high])}"


def _minus(text: str) -> str:
    return text.replace("-", "−")


def _percent_change(ratio: float) -> str:
    change = round(100 * (ratio - 1), 6)
    return "0%" if change == 0 else signed(f"{number(change)}%")
