"""Draw suggested causes, and the effect of a change."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from modelling_toolkit.charts.axes import bare, number_axis, time_axis
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import DASHES, dots, key, line, line_look, mark
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import INK, MUTED, REST, RULE
from modelling_toolkit.charts.words import number, shorten

if TYPE_CHECKING:
    from modelling_toolkit.causal.change import ChangeEffect
    from modelling_toolkit.causal.suggest import Causes

_BOX, _DIRECT = "#f4f4f4", "#e4eefb"
_LINK = "#b5b5b5"
_SWEEPS = 10
_LONGEST_NAME = 20  # letters on one line of a box
_BETWEEN = 0.75  # inches between two boxes, for the arrow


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
        subtitle="Possible causes to check, not proof. Thicker is stronger",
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
            zorder=2 if settled else 1, alpha=1 if lit else 0.4,
        ))  # fmt: skip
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


@draws
def plot_change(change: ChangeEffect, *, options: Options) -> Chart:
    """Actual and expected rates of the affected group, with a line where the change began."""
    meta, table = change.meta, change.periods
    target = options.name(meta["target"])
    rate = f"{target} per {options.name(meta['exposure'])}" if meta["exposure"] else target
    method = meta["method"].replace("_", " ").capitalize()
    chart = Chart(
        options,
        title=f"Effect on {target}: {change.describe().replace('-', '−')}",
        subtitle=f"{rate}. {method}. The range in the title is 95%",
        source=f"Data: {meta['name']}",
        reads=f"Two lines over {table.height} periods, actual and expected without the change, "
        f"which came at {meta['since']}",
        table=table,
    )
    panel, colours = chart.panels[0], chart.palette
    x, first = table["period"], table["after"].arg_max()
    line(chart, panel, x, table["expected_rate"], colours.expected)
    line(chart, panel, x, table["actual_rate"], colours.actual)
    dots(chart, panel, x, table["actual_rate"], colours.actual, size=5.5)
    mark(chart, panel, x[first], f"Change from {meta['since']}", dashed=True, colour=RULE)
    key(chart, panel, [("Actual", line_look(colours.actual, marker="o")),
                       ("Expected without it", line_look(colours.expected))])  # fmt: skip
    for row in table.iter_rows(named=True):
        chart.tip(panel, row["period"], row["actual_rate"],
                  [row["period"], f"Actual {number(row['actual_rate'])}",
                   f"Expected {number(row['expected_rate'])}"])  # fmt: skip
    panel.set_ylabel(rate)
    lowest = min(table["actual_rate"].min(), table["expected_rate"].min())
    number_axis(panel, zero=lowest >= 0)
    time_axis(panel, x)
    return chart
