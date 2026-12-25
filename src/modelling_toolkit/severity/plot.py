"""Draw the share of claims above each amount, with the fitted curve and its range."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from modelling_toolkit.severity.fit import Severity

_ACTUAL, _FITTED = "#257de0", "#f47230"
_INK, _MUTED, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_POINTS = 200
_FURTHER = 10  # draw the curve to amounts ten times rarer than the largest claim


def plot_severity(severity: Severity):
    """Both scales are logs, so that large claims show and a heavy tail is a straight line."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    meta = severity.meta
    seen = severity.observed.filter(pl.col("share_above") > 0)
    rarest = 1 / (meta["n_claims"] * _FURTHER)
    # The smallest 1% of claims would stretch the chart and say little about cost.
    low = max(severity.quantile(0.01), float(seen["amount"].min()))
    amounts = np.geomspace(low, severity.quantile(1 - rarest), _POINTS)
    fitted = [severity.share_above(amount) for amount in amounts]
    bottom, top = severity.range_above(amounts)
    seen = seen.filter(seen["amount"] >= low)
    # Points evenly spread along the scale, so that a large file stays quick to draw.
    picked = np.unique(np.searchsorted(seen["amount"], np.geomspace(low, seen["amount"].max(), 80)))
    seen = seen[picked[picked < seen.height].tolist()]

    figure = Figure(figsize=(8, 5), layout="constrained")
    figure.set_facecolor("white")
    panel = figure.subplots()
    panel.fill_between(
        amounts, np.maximum(bottom, rarest / 10), top, color=_FITTED, alpha=0.18, linewidth=0,
        label="95% range",
    )  # fmt: skip
    panel.plot(amounts, fitted, color=_FITTED, linewidth=2, label="Fitted")
    panel.plot(
        seen["amount"], seen["share_above"], color=_ACTUAL, linewidth=0, marker="o", markersize=5,
        markeredgecolor="white", markeredgewidth=0.6, label="Claims",
    )  # fmt: skip
    panel.set_xscale("log")
    panel.set_yscale("log")
    panel.set_ylim(rarest, 1.5)
    panel.set_xlim(low, amounts[-1])
    if meta["large_from"] is not None:
        panel.axvline(meta["large_from"], color=_AXIS, linewidth=1)
        panel.annotate(
            "Large claims", (meta["large_from"], 1), xytext=(5, 0), textcoords="offset points",
            color=_MUTED, fontsize=9, va="center",
        )  # fmt: skip
    panel.xaxis.set_major_formatter(FuncFormatter(_amount))
    panel.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"1 in {1 / value:,.0f}"))
    panel.set_xlabel(meta["target"], color=_MUTED)
    panel.set_ylabel("Share of claims above", color=_MUTED)
    panel.set_title(f"How often {meta['target']} is above each amount\n", loc="left", color=_INK,
                    fontsize=12, fontweight="bold")  # fmt: skip
    panel.text(0, 1.03, f"{meta['name']}, {meta['n_claims']:,} claims", transform=panel.transAxes,
               color=_MUTED, fontsize=9)  # fmt: skip
    panel.legend(frameon=False, loc="lower left", labelcolor=_MUTED)
    panel.grid(color=_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.minorticks_off()
    panel.tick_params(colors=_MUTED, length=0)
    panel.spines[["top", "right", "left"]].set_visible(False)
    panel.spines["bottom"].set_color(_AXIS)
    return figure


def _amount(value: float, _: int) -> str:
    return f"{value:,.0f}" if value >= 1 else f"{value:g}"
