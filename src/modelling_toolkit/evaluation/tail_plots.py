"""A chart of actual vs expected at the ends of each feature, for one model or before and after."""

from __future__ import annotations

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import (
    log_axis,
    name_rows,
    number_axis,
    ratio_limits,
    row_positions,
)
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    dot_look,
    dots,
    exposure_beside,
    key,
    line,
    line_look,
    mark,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import INK, MUTED, SMALL
from modelling_toolkit.charts.words import find_misses, number, shorten
from modelling_toolkit.evaluation.plots import About, _gap_dots, _headline

_MOST_ROWS = 16
_MOST_SEGMENTS = 25
_MOST_NAMED = 3
_APART = 0.17  # of a row, between before and after


@draws
def plot_tails(
    table: pl.DataFrame,
    earlier: pl.DataFrame | None,
    *,
    about: About,
    before: str | None,
    share: str,
    options: Options,
) -> Chart:
    """A row for each tail, with the clearest misses first. ``earlier`` has the same rows."""
    found = about.misses(table)
    names = [_name(row, options) for row in table.iter_rows(named=True)]
    values = about.values(table)
    if earlier is None:
        title = _headline(about, found, names, values[0], "tail", "tails")
        clear, order = found.clear, found.outside
    else:
        old = find_misses(*about.values(earlier), none=about.none)
        title = (
            f"Clear misses in the tails: {len(old.clear)} of {old.count} before, "
            f"{len(found.clear)} after"
        )
        clear, order = [*found.clear, *old.clear], [*found.outside, *old.outside]
    # The clearest misses, then those furthest from expected
    gaps = np.abs(np.log(np.maximum(values[0], 1e-9))) if about.ratio else np.abs(values[0])
    ranked = dict.fromkeys([*clear, *order, *np.argsort(-np.nan_to_num(gaps), kind="stable")])
    ranked = [int(i) for i in ranked]
    most = _MOST_ROWS
    if options.fixed_height is not None:
        most = max(1, int((options.fixed_height - 2.7) / 0.3))
    chosen = [ranked[i] for i in options.rows_to_show([names[i] for i in ranked], most)]
    every, table, names = table.height, table[chosen], [names[i] for i in chosen]
    subtitle = (
        f"{about.rate}, in the {share} of {_plural(about.weight)} at each end of each number. "
        f"{found.by_chance}"
    )
    if table.height < every:
        subtitle += f". The furthest {table.height} of {every}"
    narrow = options.is_narrow
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=about.source,
        reads=f"A dot with a range for each of {table.height} tails"
        + ("" if earlier is None else ", before and after"),
        table=table if earlier is None else _side_by_side(table, earlier[chosen]),
        columns=2,
        widths=[4, 1.2 if narrow else 1],
        share_y=True,
        height=options.rows_height(table.height) + (1.1 if narrow else 0.6),
        groups=names,
    )
    left, right = chart.panels
    y = np.asarray(row_positions(names), dtype=float)
    after = chart.palette.actual
    if earlier is not None:
        part, y_old = earlier[chosen], y + _APART
        # Both in one call, so that the scale has room for either
        both = pl.concat([part, table], how="vertical")
        strong = np.concatenate([np.isin(chosen, old.outside), np.isin(chosen, found.outside)])
        colours = [chart.colour(n, MUTED) for n in names] + [chart.colour(n, after) for n in names]
        places = np.concatenate([y_old, y - _APART])
        _gap_dots(chart, left, both, places, colours, strong, about, across=True)
        looks = ["Before", "After"]
        if not narrow:
            looks = [f"Before: {before}", f"After: {about.model}"]
        key(chart, left, list(zip(looks, map(dot_look, (MUTED, after)), strict=True)))
        y_new = y - _APART
    else:
        strong, y_new = np.isin(chosen, found.outside), y
        colours = [chart.colour(name, after) for name in names]
        _gap_dots(chart, left, table, y, colours, strong, about, across=True)
    left.set_xlabel(about.axis)
    limits = left.get_xlim()

    def tip(rows: pl.DataFrame, places: np.ndarray, which: str) -> None:
        shown = np.clip(np.nan_to_num(about.values(rows)[0], nan=about.none), *limits)
        for i, row in enumerate(rows.iter_rows(named=True)):
            chart.tip(left, shown[i], places[i], [names[i] + which, *about.lines(row)])

    if earlier is not None:
        tip(part, y_old, ", before")
    tip(table, y_new, "" if earlier is None else ", after")
    exposure_beside(chart, right, y, table["exposure"], about.weight)
    name_rows(chart, left, y, names)
    return chart


@draws
def plot_tail_corrections(table: pl.DataFrame, *, about: About, options: Options) -> Chart:
    """The correction to each segment against what it needed, like a check of residuals."""
    every = table.height
    if every > _MOST_SEGMENTS:  # those with the narrowest ranges, which say the most
        width = pl.col("needed_high") - pl.col("needed_low")
        if about.ratio:
            width = width / pl.col("applied")
        table = table.sort(width, nulls_last=True).head(_MOST_SEGMENTS)
    applied, needed, low, high = (
        table[n].cast(pl.Float64).to_numpy()
        for n in ("applied", "needed", "needed_low", "needed_high")
    )
    old = find_misses(needed, low, high, none=about.none)
    if about.ratio:
        new = find_misses(needed / applied, low / applied, high / applied)
    else:
        new = find_misses(needed - applied, low - applied, high - applied, none=0)
    unit = "Multiplier" if about.ratio else "Amount added"
    subtitle = (
        f"{unit} for each segment of a tail in the {about.model} + tails model, against what would "
        "have made expected equal actual. On the line, the two agree. Bars are 95% ranges, "
        "solid where they miss it"
    )
    if table.height < every:
        subtitle += f". The {table.height} surest of {every} segments"
    chart = Chart(
        options,
        title=f"Tail corrections: {len(old.clear)} of {old.count} segments clearly missed before, "
        f"{len(new.clear)} after",
        subtitle=subtitle,
        source=about.source,
        reads=f"A dot with a range for each of {table.height} segments, beside a line where the "
        "correction applied is the one needed",
        table=table,
        height=5.6,
    )
    panel, colours = chart.panels[0], chart.palette
    if about.ratio:
        x_ends = ratio_limits(applied)
        y_ends = ratio_limits(applied, needed, low, high, most=5)
        log_axis(panel, "x", *x_ends, ratio=True)
        log_axis(panel, "y", *y_ends, ratio=True)
    else:
        x_ends, y_ends = (_around(values) for values in (applied, [*applied, *low, *high]))
        number_axis(panel)
        number_axis(panel, "x")
        panel.set_xlim(*x_ends)
        panel.set_ylim(*y_ends)
    mark(chart, panel, about.none, "No correction needed", across=True, dashed=True)
    line(chart, panel, x_ends, x_ends, colours.expected)
    shown = np.clip(needed, *y_ends)
    dots(chart, panel, applied, shown, colours.actual, low=np.maximum(low, y_ends[0]),
         high=np.minimum(high, y_ends[1]), strong=np.isin(np.arange(len(applied)), new.outside),
         size=7)  # fmt: skip
    key(chart, panel, [("What results called for", dot_look(colours.actual)),
                       ("What was applied", line_look(colours.expected))])  # fmt: skip
    middle = np.sqrt(x_ends[0] * x_ends[1]) if about.ratio else sum(x_ends) / 2
    for i in new.clear[:_MOST_NAMED]:
        name = f"{options.name(table['correction'][i])}: {table['segment'][i]}"
        right = applied[i] > middle  # names run towards the middle, where there is room
        panel.annotate(
            chart.wrap(name, 0.35 * options.width), (applied[i], shown[i]),
            xytext=(-9 if right else 9, 0), textcoords="offset points", va="center",
            ha="right" if right else "left", fontsize=SMALL, color=INK, zorder=6,
        )  # fmt: skip
    panel.set_xlabel("Correction applied")
    panel.set_ylabel("Correction needed")
    sign = "×" if about.ratio else ""
    for i, row in enumerate(table.iter_rows(named=True)):
        chart.tip(panel, applied[i], shown[i], [
            f"{row['correction']}: {row['segment']}",
            f"Applied {sign}{number(row['applied'])}",
            f"Needed {sign}{number(row['needed'])} (95% range {number(row['needed_low'])} to "
            f"{number(row['needed_high'])})",
            f"Actual {number(row['actual'])}. Expected {number(row['before'])} before, "
            f"{number(row['after'])} after",
        ])  # fmt: skip
    return chart


def _around(values) -> tuple[float, float]:
    low, high = min(*values, 0.0), max(*values, 0.0)
    space = 0.06 * (high - low) or 1.0
    return low - space, high + space


def _name(row: dict, options: Options) -> str:
    name = f"{shorten(options.name(row['feature']))} {row['tail']}"
    return f"{name}, {shorten(options.name(row['group']))}" if row.get("group") else name


def _plural(weight: str) -> str:
    return "rows" if weight == "Rows" else weight


def _side_by_side(table: pl.DataFrame, earlier: pl.DataFrame) -> pl.DataFrame:
    kept = ("expected", "expected_rate", "ae", "ae_low", "ae_high", "difference",
            "difference_low", "difference_high")  # fmt: skip
    return table.with_columns(earlier[name].alias(f"{name}_before") for name in kept)
