"""Draw suggested links between features, and mark the likely causes of the target."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from modelling_toolkit.causal.suggest import Causes

_ARROW, _INK, _MUTED, _LINE = "#257de0", "#191919", "#666666", "#b5b5b5"
_BOX, _BOX_EDGE, _DIRECT = "#f4f4f4", "#c2c2c2", "#d6e7fa"
_SWEEPS = 10


def plot_causes(causes: Causes):
    """Arrows are suggested directions. Plain dashed lines are links that could go either way.

    Direct causes of the target are shaded instead of joined to it, which would hide the rest.
    """
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Patch

    target = causes.meta["target"]
    links = [row for row in causes.links.to_dicts() if row["effect"] != target]
    roles = causes.drivers.filter(causes.drivers["role"] == "direct")
    direct = set(roles["column"])
    linked = {name for row in links for name in (row["cause"], row["effect"])}
    names = [name for name in causes.drivers["column"] if name in linked | direct]
    places = _layout(names, links)
    columns = max((x for x, _ in places.values()), default=0) + 1
    tallest = max(sum(x == column for x, _ in places.values()) for column in range(columns))

    size = (max(7, 2.1 * columns), max(4.5, 1.1 * tallest + 1.5))
    figure = Figure(figsize=size, layout="constrained")
    figure.set_facecolor("white")
    panel = figure.subplots()
    labels = {
        name: panel.text(
            *places[name], name, ha="center", va="center", fontsize=9, zorder=3, color=_INK,
            bbox={
                "boxstyle": "round,pad=0.45", "edgecolor": _ARROW if name in direct else _BOX_EDGE,
                "facecolor": _DIRECT if name in direct else _BOX,
            },
        )
        for name in names
    }  # fmt: skip
    for row in links:
        settled = row["direction"] != "unsettled"
        start, end = row["cause"], row["effect"]
        panel.add_patch(FancyArrowPatch(
            places[start], places[end],
            patchA=labels[start].get_bbox_patch(), patchB=labels[end].get_bbox_patch(),
            connectionstyle="arc3,rad=0.12", shrinkA=2, shrinkB=2, mutation_scale=13,
            arrowstyle="-|>" if settled else "-", linestyle="-" if settled else (0, (4, 3)),
            color=_ARROW if settled else _LINE, linewidth=1 + 2 * row["strength"] ** 0.5,
            zorder=2 if settled else 1,
        ))  # fmt: skip
    low = min((y for _, y in places.values()), default=0)
    high = max((y for _, y in places.values()), default=0)
    panel.set_xlim(-0.6, columns - 0.4)
    panel.set_ylim(low - 0.6, high + 0.6)
    panel.set_axis_off()
    panel.set_title(f"Likely causes of {target}\n", loc="left", color=_INK, fontsize=12,
                    fontweight="bold")  # fmt: skip
    panel.text(0, 1.02, f"{causes.meta['name']}. Suggestions from data, not proof. Thicker is "
               "stronger.", transform=panel.transAxes, color=_MUTED, fontsize=9)  # fmt: skip
    panel.legend(
        [Patch(facecolor=_DIRECT, edgecolor=_ARROW),
         Line2D([], [], color=_ARROW, linewidth=2, marker=">", markevery=[1]),
         Line2D([], [], color=_LINE, linewidth=2, linestyle=(0, (4, 3)))],
        [f"Likely direct cause of {target}", "Suggested direction", "Linked, direction unknown"],
        frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, 0), labelcolor=_MUTED,
    )  # fmt: skip
    return figure


def _layout(names: list[str], links: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Causes to the left of their effects, each near the average height of what it links to."""
    after: dict[str, set[str]] = {name: set() for name in names}
    for row in links:  # strongest first, leaving out any arrow that would close a circle
        cause, effect = row["cause"], row["effect"]
        if row["direction"] != "unsettled" and cause not in _reach(effect, after):
            after[cause].add(effect)
    layer = dict.fromkeys(names, 0)
    for _ in names:
        for cause, effects in after.items():
            for effect in effects:
                layer[effect] = max(layer[effect], layer[cause] + 1)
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


def _reach(start: str, after: dict[str, set[str]]) -> set[str]:
    found, waiting = {start}, [start]
    while waiting:
        new = after[waiting.pop()] - found
        found |= new
        waiting += new
    return found
