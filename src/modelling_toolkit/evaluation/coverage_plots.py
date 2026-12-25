"""Charts of how well predicted quantiles hold."""

from __future__ import annotations

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import (
    bare,
    name_rows,
    number_axis,
    panel_title,
    row_positions,
)
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import dots, mark
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import BODY, INK
from modelling_toolkit.charts.words import Misses, find_misses, listed, shorten
from modelling_toolkit.evaluation.coverage import nearest_share, share_range

_MANY_EQUAL = 0.005  # share of rows equal to a quantile that is worth a sentence
_ACROSS = 3  # panels side by side on a page
_BANDS = 12  # ordered bands that fit on any size of chart
_TIES = "Amounts equal to a quantile, such as zeros, count on the side that suits it"


@draws
def plot_coverage(table: pl.DataFrame, *, options: Options, target: str, source: str) -> Chart:
    """One row for each quantile, on a scale of points from its target."""
    names = table["quantile"].to_list()
    gap, low, high, found = _gaps(table)
    subtitle = (
        f"Share of {options.name(target)} at or below each predicted quantile, less its target. "
        f"Bars are 95% ranges, pale if they include the target. {found.by_chance}"
    )
    if (table["share_equal"] > _MANY_EQUAL).any():
        subtitle += f". {_TIES}"
    chart = Chart(
        options,
        title=_coverage_title(options, target, table, gap, found),
        subtitle=subtitle,
        source=source,
        reads=f"One dot with a range for each of {len(names)} quantiles, against a line at zero",
        table=table,
        columns=3,
        widths=[4, 0.8, 1.1],
        share_y=True,
        height=options.rows_height(len(names)) + 0.3,
        groups=names,
    )
    panel = chart.panels[0]
    y = row_positions(names)
    mark(chart, panel, 0)
    colours = [chart.colour(name, chart.palette.actual) for name in names]
    strong = np.isin(np.arange(len(names)), found.outside)
    dots(chart, panel, 100 * gap, y, colours, low=100 * low, high=100 * high, strong=strong,
         across=True)  # fmt: skip
    number_axis(panel, "x")
    panel.set_xlabel(chart.wrap("Points from target. Left: quantile too low", 0.5 * options.width))
    levels = table["level"].to_list()
    _column(chart, 1, y, [_target(level) for level in levels], "Target")
    _column(chart, 2, y, [_actual(row) for row in table.iter_rows(named=True)], "Actual")
    name_rows(chart, panel, y, names)
    for place, points, row in zip(y, 100 * gap, table.iter_rows(named=True), strict=True):
        lines = [chart.name(row["quantile"]), *_tip(row)]
        if row["explained"] is not None:
            lines.append(f"Explains {row['explained']:.1%}")
        chart.tip(panel, points, place, lines)
    return chart


@draws
def plot_coverage_by(
    table: pl.DataFrame, column: str, *, options: Options, target: str, ordered: bool, source: str
) -> Chart:
    """A panel for each quantile, each with a scale of its own around its target."""
    names = table[column].unique(maintain_order=True).to_list()
    every, quantiles = len(names), table["quantile"].unique(maintain_order=True).to_list()
    kept = [names[i] for i in options.rows_to_show(names)]
    if ordered and every <= _BANDS:
        kept = names  # a scale without its top bands would mislead
    table = table.filter(pl.col(column).is_in(kept))
    _, _, _, found = _gaps(table)
    shown = options.name(column)
    subtitle = (
        f"Share of {options.name(target)} at or below each predicted quantile, by {shown}. Dots "
        "left of the line mean that the quantile is too low. Bars are 95% ranges, pale if they "
        f"include the target. {found.by_chance}"
    )
    if len(kept) < every:
        which = "First" if ordered else "Largest"
        subtitle += f". {which} {len(kept)} of {every} groups"
    if (table["share_equal"] > _MANY_EQUAL).any():
        subtitle += f". {_TIES}"
    across = 1 if options.is_narrow else min(len(quantiles), _ACROSS)
    down = -(-len(quantiles) // across)
    each = options.rows_height(len(kept)) - 0.9
    chart = Chart(
        options,
        title=_groups_title(options, column, table, found),
        subtitle=subtitle,
        source=source,
        reads=f"{len(quantiles)} panels, one for each quantile, with a dot and range for each of "
        f"{len(kept)} groups of {shown}",
        table=table,
        rows=down,
        columns=across,
        share_y=True,
        height=each * down + 1.2,
        groups=kept,
    )
    y = row_positions(kept)
    position = 0
    for panel, quantile in zip(chart.panels, quantiles, strict=False):
        part = table.filter(pl.col("quantile") == quantile)
        gap, low, high, _ = _gaps(part)
        level = part["level"][0]
        strong = np.isin(np.arange(position, position + part.height), found.outside)
        position += part.height
        mark(chart, panel, 100 * level)
        colours = [chart.colour(name, chart.palette.actual) for name in kept]
        dots(chart, panel, 100 * (level + gap), y, colours, low=100 * (level + low),
             high=100 * (level + high), strong=strong, across=True)  # fmt: skip
        number_axis(panel, "x", ticks=4)
        panel_title(panel, f"{chart.name(quantile)}, target {_target(level)}")
        for place, share, row in zip(y, level + gap, part.iter_rows(named=True), strict=True):
            chart.tip(panel, 100 * share, place, [
                f"{chart.name(row[column])}, {chart.name(quantile)}", *_tip(row),
                f"{row['rows']:,} rows",
            ])  # fmt: skip
        name_rows(chart, panel, y, kept)
    for panel in chart.panels[len(quantiles) :]:
        panel.set_visible(False)
    for i in range(len(quantiles)):
        if i + across >= len(quantiles):
            chart.panels[i].set_xlabel("% at or below")
    return chart


# --- What the title may claim ---------------------------------------------------------------------


def _gaps(table: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, Misses]:
    """How far each share is from its level, with its range, and which are misses."""
    level, rows = table["level"].to_numpy(), table["rows"].to_numpy()
    share = nearest_share(table)
    low, high = share_range(share * rows, rows)
    gap, low, high = share - level, low - level, high - level
    return gap, low, high, find_misses(gap, low, high, none=0)


def _coverage_title(
    options: Options, target: str, table: pl.DataFrame, gap: np.ndarray, found: Misses
) -> str:
    if not found.clear:
        return "No predicted quantile is clearly off its target"
    clear = sorted(found.clear)
    names = [options.name(table["quantile"][i]) for i in clear]
    if len(clear) > 1:
        sides = {_side(gap[i]) for i in clear}
        if len(sides) == 1:
            return f"{listed(names)} are too {sides.pop()}"
        return f"{listed(names)} are clearly off target, some too low and some too high"
    (i,) = clear
    level = table["level"][i]
    share, where, wanted = level + gap[i], "below", level
    if level >= 0.5:
        share, where, wanted = 1 - share, "above", 1 - level
    actual = f"{_share(share, level)} of {options.name(target)}"
    return f"{names[0]} is too {_side(gap[i])}: {actual} is {where} it, not {_target(wanted)}"


def _groups_title(options: Options, column: str, table: pl.DataFrame, found: Misses) -> str:
    shown = options.name(column)
    if not found.clear:
        return f"No predicted quantile is clearly off its target for any {shown}"
    gap = _gaps(table)[0]
    rows = [(options.name(table["quantile"][i]), _side(gap[i]), options.name(table[column][i]))
            for i in found.clear]  # fmt: skip
    kinds = {row[:2] for row in rows}
    if len(kinds) == 1:
        ((quantile, side),) = kinds
        groups = listed([shorten(group, 24) for *_, group in rows])
        return f"{quantile} is too {side} for {shown} {groups}"
    quantile, side, group = rows[0]
    return (
        f"{len(rows)} of {found.count} shares are clearly off target, most clearly {quantile} for "
        f"{shown} {shorten(group, 24)}, which is too {side}"
    )


def _side(gap: float) -> str:
    return "low" if gap < 0 else "high"


# --- Words ----------------------------------------------------------------------------------------


def _share(share: float, level: float) -> str:
    """With enough decimals for the level: 50.2%, but 99.95% for a level of 99.9%."""
    tail = min(level, 1 - level)
    places = 1 if tail >= 0.005 else 1 - int(np.floor(np.log10(tail * 100 + 1e-12)))
    return f"{100 * share:.{places}f}%"


def _target(level: float) -> str:
    return f"{100 * level:.6g}%"


def _actual(row: dict) -> str:
    """The share at or below, from the share below if many amounts are equal to the quantile."""
    text = _share(row["share_below"], row["level"])
    if row["share_equal"] <= _MANY_EQUAL:
        return text
    return (
        f"{100 * (row['share_below'] - row['share_equal']):.0f} to {100 * row['share_below']:.0f}%"
    )


def _tip(row: dict) -> list[str]:
    level = row["level"]
    ends = f"{_share(row['share_low'], level)} to {_share(row['share_high'], level)}"
    lines = [f"Target {_target(level)}",
             f"At or below {_share(row['share_below'], level)} (95% range {ends})"]  # fmt: skip
    if row["share_equal"] > _MANY_EQUAL:
        lines.append(f"Equal to it {row['share_equal']:.1%}")
    return lines


def _column(chart: Chart, place: int, y: np.ndarray, texts: list[str], title: str) -> None:
    """A column of numbers beside the rows, in line with them."""
    panel = chart.panels[place]
    for up, text in zip(y, texts, strict=True):
        panel.text(0, up, text, transform=panel.get_yaxis_transform(), va="center", fontsize=BODY,
                   color=INK)  # fmt: skip
    bare(panel)
    panel_title(panel, title)
