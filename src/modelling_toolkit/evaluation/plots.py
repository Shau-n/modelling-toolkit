"""Charts of actual vs expected, for one model or two."""

from __future__ import annotations

import polars as pl

_ACTUAL, _EXPECTED, _SECOND = "#257de0", "#f47230", "#0f9d76"
_INK, _MUTED, _GRID, _AXIS, _BARS = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d4d4d4"
_MAX_LEVELS = 25


def plot_actual_expected(
    table: pl.DataFrame,
    column: str,
    title: str,
    labels: tuple[str, str, str],
    weights: bool = True,
    joined: bool = True,
):
    """Draw actual and expected rates, with exposure in its own panel rather than a second axis.

    ``joined`` draws lines between points, which only makes sense for ordered values.
    """
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    subtitle, rate_label, weight_label = labels
    if table.height > _MAX_LEVELS:
        subtitle += f", largest {_MAX_LEVELS} of {table.height} levels"
        table = table.head(_MAX_LEVELS)
    x = range(table.height)
    names = table[column].to_list()

    # A bare Figure works without a display and is not kept alive by pyplot.
    figure = Figure(figsize=(max(7, min(13, 0.55 * table.height + 3)), 5), layout="constrained")
    figure.set_facecolor("white")
    if weights:
        top, bottom = figure.subplots(2, 1, sharex=True, height_ratios=[3, 1])
        bottom.bar(x, table["exposure"], width=0.5, color=_BARS)
        bottom.set_ylabel(weight_label, color=_MUTED)
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _compact(value)))
        panels = [top, bottom]
    else:
        top = bottom = figure.subplots()
        panels = [top]

    for name, colour in (("expected", _EXPECTED), ("actual", _ACTUAL)):
        top.plot(
            x, table[f"{name}_rate"], color=colour, linewidth=2 if joined else 0,
            label=name.capitalize(),
            marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5,
        )  # fmt: skip
    _dress(top, title, subtitle, rate_label, table["actual_rate"].min() >= 0)

    crowded = sum(len(name) for name in names) > 80
    angle = {"rotation": 45, "ha": "right"} if crowded else {}
    bottom.set_xticks(list(x), names, **angle)
    bottom.set_xlabel("Bin, equal exposure" if column == "bin" else column, color=_MUTED)
    _tidy(panels)
    return figure


def plot_double_lift(
    table: pl.DataFrame, first: str, second: str, *, title: str, subtitle: str, rate_label: str
):
    """Draw actual rates and those of two models, across bins of their disagreement."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(max(7, min(13, 0.55 * table.height + 3)), 5), layout="constrained")
    figure.set_facecolor("white")
    panel = figure.subplots()
    x = range(table.height)
    lines = ((second, _SECOND, "s"), (first, _EXPECTED, "D"), ("actual", _ACTUAL, "o"))
    for name, colour, marker in lines:
        panel.plot(
            x, table[f"{name}_rate"], color=colour, linewidth=2,
            label="Actual" if name == "actual" else name,
            marker=marker, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
        )  # fmt: skip
    _dress(panel, title, subtitle, rate_label, table["actual_rate"].min() >= 0)
    label = table.columns[1]
    names = table[label].to_list()
    crowded = sum(len(name) for name in names) > 80
    panel.set_xticks(list(x), names, **({"rotation": 45, "ha": "right"} if crowded else {}))
    sign = "÷" if label == "ratio" else "minus"
    panel.set_xlabel(f"{first} {sign} {second}, bins of equal exposure", color=_MUTED)
    _tidy([panel])
    return figure


def _dress(panel, title: str, subtitle: str, rate_label: str, from_zero: bool) -> None:
    panel.set_ylabel(rate_label, color=_MUTED)
    if from_zero:
        panel.set_ylim(bottom=0)
    panel.set_title(f"{title}\n", loc="left", color=_INK, fontsize=12, fontweight="bold")
    panel.text(0, 1.03, subtitle, transform=panel.transAxes, color=_MUTED, fontsize=9)
    handles, texts = panel.get_legend_handles_labels()
    panel.legend(
        handles[::-1], texts[::-1], frameon=False, ncols=3, loc="lower right",
        bbox_to_anchor=(1, 1), labelcolor=_MUTED,
    )  # fmt: skip


def _tidy(panels: list) -> None:
    for panel in panels:
        panel.grid(axis="y", color=_GRID, linewidth=0.8)
        panel.set_axisbelow(True)
        panel.tick_params(colors=_MUTED, length=0)
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.spines["bottom"].set_color(_AXIS)


def _compact(value: float) -> str:
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e4, "K")):
        if abs(value) >= size:
            return f"{value / (1e3 if suffix == 'K' else size):g}{suffix}"
    return f"{value:,g}"
