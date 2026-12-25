"""Charts of reserves by origin period, and of the simulated total."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from modelling_toolkit.reserving.estimate import Reserves

_LOOKS = {
    "chain_ladder": ("Chain ladder", "#257de0", "o"),
    "average_cost": ("Average cost", "#f47230", "D"),
    "bornhuetter_ferguson": ("Bornhuetter-Ferguson", "#0f9d76", "s"),
}
_INK, _MUTED, _GRID, _AXIS, _BARS = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d4d4d4"
_MOST_ORIGINS = 25


def plot_reserves(reserves: Reserves):
    """Each method's reserve by origin period, beside the simulated total if there is one."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    simulated = reserves.simulated
    figure = Figure(figsize=(7 if simulated is None else 12, 5), layout="constrained")
    figure.set_facecolor("white")
    panels = np.atleast_1d(
        figure.subplots(1, 1 if simulated is None else 2, width_ratios=[1] if simulated is None
                        else [3, 2])
    )  # fmt: skip
    table = reserves.by_origin.tail(_MOST_ORIGINS)
    left, x = panels[0], np.arange(table.height)
    methods = reserves.summary["method"].to_list()
    for i, method in enumerate(methods):
        label, colour, marker = _LOOKS[method]
        place = x + 0.22 * (i - (len(methods) - 1) / 2)
        if method == "chain_ladder":
            left.errorbar(
                place, table[method], yerr=table["standard_error"], color=colour, linewidth=0,
                elinewidth=2, alpha=0.45, zorder=1,
            )  # fmt: skip
        left.plot(
            place, table[method], marker, color=colour, markersize=8, markeredgecolor="white",
            markeredgewidth=1.5, label=label,
        )  # fmt: skip
    names = table["origin"].to_list()
    crowded = sum(len(name) for name in names) > 60
    left.set_xticks(x, names, **({"rotation": 45, "ha": "right"} if crowded else {}))
    left.axhline(0, color=_AXIS, linewidth=1, zorder=0)
    title = f"Reserve by origin {reserves.triangles.period}"
    if table.height < reserves.by_origin.height:
        title += f", latest {_MOST_ORIGINS}"
    bars = ". Bars are one standard error" if "chain_ladder" in methods else ""
    _dress(left, title, f"{reserves.triangles.name}, from {reserves.basis} cost{bars}")
    if len(methods) > 1:
        left.legend(frameon=False, loc="upper left", labelcolor=_MUTED)
    left.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _compact(value)))

    if simulated is not None:
        right, totals = panels[1], simulated.sum(axis=1)
        # The far tail would squeeze the rest into a few bars.
        shown = np.percentile(totals, [0.1, 99.9])
        right.hist(totals, bins=40, range=tuple(shown), color=_BARS, edgecolor="white")
        top = right.get_ylim()[1]
        right.set_ylim(0, top * 1.22)
        marks = [("Average", totals.mean()), *((f"{p}%", reserves.percentile(p)) for p in (75, 95))]
        for i, (label, value) in enumerate(marks):
            height = top * (1.17 - 0.07 * i)
            right.plot([value, value], [0, height], color=_INK, linewidth=1.5)
            right.text(
                value, height, f" {label}: {_compact(value)}", va="top", color=_INK, fontsize=9
            )
        subtitle = f"Chain ladder, {len(totals):,} simulations. 75% is enough in 75% of them"
        _dress(right, "Simulated total reserve", subtitle)
        right.set_yticks([])
        right.grid(False)
        right.spines["left"].set_visible(False)
        right.xaxis.set_major_locator(MaxNLocator(5))
        right.xaxis.set_major_formatter(FuncFormatter(lambda value, _: _compact(value)))
    return figure


def _dress(panel, title: str, subtitle: str) -> None:
    panel.set_title(f"{title}\n", loc="left", color=_INK, fontsize=12, fontweight="bold")
    panel.text(0, 1.02, subtitle, transform=panel.transAxes, color=_MUTED, fontsize=9)
    panel.grid(axis="y", color=_GRID, linewidth=1)
    panel.set_axisbelow(True)
    panel.spines[["top", "right"]].set_visible(False)
    panel.spines[["left", "bottom"]].set_color(_AXIS)
    panel.tick_params(colors=_MUTED, length=0)


def _compact(value: float) -> str:
    for size, suffix in ((1e9, "bn"), (1e6, "m"), (1e3, "k")):
        if abs(value) >= size:
            return f"{value / size:.3g}{suffix}"
    return f"{value:.3g}"
