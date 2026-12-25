"""Charts of reserves by origin period, their total and range, and development by age."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from modelling_toolkit.reserving.triangles import latest_values

if TYPE_CHECKING:
    from modelling_toolkit.reserving.estimate import Reserves

_LOOKS = {
    "chain_ladder": ("Chain ladder", "#257de0", "o"),
    "average_cost": ("Average cost", "#f47230", "D"),
    "bornhuetter_ferguson": ("Bornhuetter-Ferguson", "#0f9d76", "s"),
    "bayesian": ("Bayesian", "#b0307a", "^"),
}
_INK, _MUTED, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_OLDEST, _LATEST = (0.70, 0.83, 0.96), (0.05, 0.24, 0.48)  # one blue, from light to dark
_MOST_ORIGINS = 25


def plot_reserves(reserves: Reserves):
    """Each method's reserve by origin period, beside the totals and their ranges."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    figure = Figure(figsize=(12, 5), layout="constrained")
    figure.set_facecolor("white")
    left, right = figure.subplots(1, 2, width_ratios=[3, 2])
    money = FuncFormatter(lambda value, _: _compact(value))

    table = reserves.by_origin.tail(_MOST_ORIGINS)
    x, methods = np.arange(table.height), reserves.summary["method"].to_list()
    for i, method in enumerate(methods):
        label, colour, marker = _LOOKS[method]
        place = x + 0.18 * (i - (len(methods) - 1) / 2)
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
    _dress(left, title, f"{reserves.triangles.name}, from {reserves.basis} cost")
    if len(methods) > 1:
        left.legend(frameon=False, loc="upper left", labelcolor=_MUTED)
    left.yaxis.set_major_formatter(money)

    for i, row in enumerate(reserves.summary.iter_rows(named=True)):
        method = row["method"]
        _, colour, marker = _LOOKS[method]
        if method in reserves.simulated:
            totals = reserves.simulated[method].sum(axis=1)
            far, near = np.percentile(totals, [5, 95]), np.percentile(totals, [25, 75])
            right.plot(far, [i, i], color=colour, linewidth=2, alpha=0.6)
            right.plot(near, [i, i], color=colour, linewidth=7, alpha=0.35, solid_capstyle="butt")
        right.plot(
            row["reserve"], i, marker, color=colour, markersize=9, markeredgecolor="white",
            markeredgewidth=1.5,
        )  # fmt: skip
        right.annotate(
            _compact(row["reserve"]), (row["reserve"], i), xytext=(0, 9), ha="center",
            textcoords="offset points", color=_INK, fontsize=9,
        )  # fmt: skip
    right.set_yticks(range(len(methods)), [_LOOKS[method][0] for method in methods])
    right.set_ylim(len(methods) - 0.5, -0.6)
    subtitle = "Thick bars hold half of the simulations, and thin ones 90%"
    _dress(right, "Total reserve", subtitle if reserves.simulated else "")
    right.grid(False, axis="y")
    right.grid(True, axis="x", color=_GRID, linewidth=1)
    right.spines["left"].set_visible(False)
    right.xaxis.set_major_locator(MaxNLocator(5))
    right.xaxis.set_major_formatter(money)
    right.margins(x=0.1)
    return figure


def plot_development(reserves: Reserves, method: str):
    """Cost by age for each origin period, solid when known and dashed when projected.

    Lines for recent periods that sit apart from the older ones show a change, in cost or in speed.
    """
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    triangles = reserves.triangles
    known, complete = triangles.values[reserves.basis], reserves.projected[method]
    size = 1 if triangles.exposure is None else triangles.exposure[:, None]
    known, complete = (np.divide(v, size, out=np.full(v.shape, np.nan), where=np.broadcast_to(
        size, v.shape) != 0) for v in (known, complete))  # fmt: skip
    first = max(0, len(known) - _MOST_ORIGINS)
    ages = np.arange(1, known.shape[1] + 1)
    figure = Figure(figsize=(8, 5), layout="constrained")
    figure.set_facecolor("white")
    panel = figure.subplots()
    for i in range(first, len(known)):
        share = (i - first) / max(1, len(known) - 1 - first)
        colour = [a + (b - a) * share for a, b in zip(_OLDEST, _LATEST, strict=True)]
        last = (~np.isnan(known[i])).sum() - 1
        panel.plot(
            ages[last:], complete[i, last:], color=colour, linewidth=1.5, linestyle=(0, (3, 3))
        )
        ends = i in (first, len(known) - 1)
        panel.plot(
            ages[: last + 1], known[i, : last + 1], color=colour, linewidth=2, marker="o",
            markersize=5, label=triangles.origins[i] if ends else None,
        )  # fmt: skip
    unit = "" if triangles.exposure is None else " per unit of exposure"
    name = _LOOKS[method][0]
    _dress(
        panel, f"{reserves.basis.capitalize()} cost{unit} by age",
        f"{triangles.name}. Dashed lines are projected by {name}. Darker is more recent",
    )  # fmt: skip
    panel.legend(frameon=False, loc="lower right", labelcolor=_MUTED)
    panel.set_xlabel(f"Development {triangles.period}", color=_MUTED)
    panel.xaxis.set_major_locator(MaxNLocator(integer=True))
    panel.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _compact(value)))
    if latest_values(triangles.values[reserves.basis]).min() >= 0:
        panel.set_ylim(bottom=0)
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
