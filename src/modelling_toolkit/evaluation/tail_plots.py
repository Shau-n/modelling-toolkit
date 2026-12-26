"""A chart of actual vs expected at the ends of each feature, for one model or before and after."""

from __future__ import annotations

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import name_rows, row_positions
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import dot_look, exposure_beside, key
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import MUTED
from modelling_toolkit.charts.words import find_misses, shorten
from modelling_toolkit.evaluation.plots import About, _gap_dots, _headline

_MOST_ROWS = 16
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


def _name(row: dict, options: Options) -> str:
    name = f"{shorten(options.name(row['feature']))} {row['tail']}"
    return f"{name}, {shorten(options.name(row['group']))}" if row.get("group") else name


def _plural(weight: str) -> str:
    return "rows" if weight == "Rows" else weight


def _side_by_side(table: pl.DataFrame, earlier: pl.DataFrame) -> pl.DataFrame:
    kept = ("expected", "expected_rate", "ae", "ae_low", "ae_high", "difference",
            "difference_low", "difference_high")  # fmt: skip
    return table.with_columns(earlier[name].alias(f"{name}_before") for name in kept)
