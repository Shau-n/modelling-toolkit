"""Charts for understanding a dataset before any model. ``summaries.py`` makes their tables."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from matplotlib.dates import date2num

from modelling_toolkit.charts.axes import (
    band_positions,
    bare,
    log_axis,
    name_bands,
    name_rows,
    number_axis,
    panel_title,
    row_positions,
    time_axis,
)
from modelling_toolkit.charts.cells import cells, colour_key, colour_scale
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    bars,
    beyond,
    dot_look,
    dots,
    exposure_below,
    exposure_beside,
    histogram,
    key,
    line,
    line_look,
    mark,
    pairs,
    small_histogram,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import INK, MUTED, REST, RULE, SMALL
from modelling_toolkit.charts.words import (
    MISSING,
    Misses,
    find_misses,
    listed,
    number,
    percent,
    sign,
    signed,
)
from modelling_toolkit.data import summaries
from modelling_toolkit.data.summaries import LEVEL, share_text, unit_of

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.core.dataset import Dataset

_MOST_ROWS = 40  # in the chart of every column
_MOST_RELATED = 20
_NEARLY_THE_SAME = 0.9
_WIDE_ENOUGH = 7  # inches, for a column that has a range in words
_LONGEST_RANGE = 2.5  # times the highest dot, beyond which a range runs off the chart


def _source(data: Dataset) -> str:
    return f"Data: {data.name} ({data.stage}), {data.n_rows:,} rows"


def _height(options: Options, rows: int) -> float:
    """More for a phone, where words take more lines and most names take two."""
    return options.rows_height(rows) + (1 + 0.06 * rows if options.is_narrow else 0)


def _joined(sentences: Sequence[str]) -> str:
    return ". ".join(sentence for sentence in sentences if sentence)


# --- Every column ---------------------------------------------------------------------------------


@draws
def plot_overview(data: Dataset, columns: Sequence[str] | None, *, options: Options) -> Chart:
    """A row for each column: its shape, range, share missing and distinct values."""
    every = summaries.real_columns(data) if columns is None else list(columns)
    kept = [every[i] for i in options.rows_to_show(every, _MOST_ROWS)]
    table = summaries.overview(data, kept)
    used = table["role"].str.starts_with("excluded")
    words = ["Numbers and dates run from low to high, and groups from the most to the least common"]
    if table["log"].any():
        words.append("“log” marks a log scale")
    if table["cut"].any():
        words.append("Shapes leave out zeros on a log scale, and values far beyond the rest")
    if used.any():
        words.append("Grey columns are left out of models")
    if len(kept) < len(every):
        words.append(f"Showing {len(kept)} of {len(every)} columns")
    rows, count = f"{data.n_rows:,} row{'s' * (data.n_rows != 1)}", len(every)
    narrow = options.is_narrow
    chart = Chart(
        options,
        title=f"{count} column{'s' * (count != 1)} and {rows}",
        subtitle=_joined(words),
        source=_source(data),
        reads=f"For each of {len(kept)} columns: a small histogram, its range or most common "
        "group, the share missing, and the number of distinct values",
        table=table,
        columns=3 if narrow else 4,
        widths=[1.5, 0.9, 0.8] if narrow else [2, 2.1, 1.1, 0.8],
        share_y=True,
        height=_height(options, len(kept)) + 0.1 * len(kept),
        groups=kept,
    )
    shapes, gaps, counts = chart.panels[0], chart.panels[-2], chart.panels[-1]
    y = row_positions(kept)
    for place, row in zip(y, table.iter_rows(named=True), strict=True):
        chart.tip(shapes, 0.5, place, _overview_tip(chart, row), width=1, height=0.8)
        if not row["shape"]:
            continue
        colour = REST if row["role"].startswith("excluded") else chart.palette.actual
        colour = chart.colour(row["column"], colour)
        shape = row["shape"]
        width = min(1, 0.07 * len(shape))  # so that a few bars are not huge
        small_histogram(chart, shapes, (0, place - 0.36), (width, 0.72), shape, colour)
    shapes.set_xlim(0, 1)
    bare(shapes)
    panel_title(shapes, "Shape")
    if not narrow:
        _column_of_words(
            chart, chart.panels[1], y, [_typical(row) for row in table.rows(named=True)]
        )
        panel_title(chart.panels[1], "Range, or most common")
    _share_bars(chart, gaps, y, table["missing"])
    panel_title(gaps, "Missing")
    distinct = ["" if n is None else number(n) for n in table["distinct"]]
    _column_of_words(chart, counts, y, distinct)
    panel_title(counts, "Distinct")
    name_rows(chart, shapes, y, [_with_role(chart, row) for row in table.rows(named=True)])
    shapes.tick_params(labelleft=True)
    return chart


def _with_role(chart: Chart, row: dict[str, Any]) -> str:
    special = row["role"] in ("target", "exposure", "time")
    return chart.name(row["column"]) + (f" ({row['role']})" if special else "")


def _typical(row: dict[str, Any]) -> str:
    return (row["typical"] or "") + (" (log)" if row["log"] else "")


def _overview_tip(chart: Chart, row: dict[str, Any]) -> list[str]:
    lines = [chart.name(row["column"]), f"{row['type'].capitalize()}, {row['role']}"]
    if row["typical"]:
        lines.append(row["typical"])
    if row["distinct"] is not None:
        lines.append(f"{number(row['distinct'])} distinct")
    return [*lines, f"{share_text(row['missing'])} missing"]


def _column_of_words(chart: Chart, panel: Axes, places: Any, texts: Sequence[str]) -> None:
    """A column of a table, cut to fit once the panel has a size."""
    written = [panel.text(0, y, text, va="center", fontsize=SMALL, color=INK)
               for y, text in zip(places, texts, strict=True)]  # fmt: skip
    for each in written:
        each.set_in_layout(False)  # they are cut to fit the panel, and do not widen it
    panel.set_xlim(0, 1)
    bare(panel)

    def fit() -> None:
        width = panel.get_window_extent().width / panel.figure.dpi
        for each in written:
            text = each.get_text()
            while len(text) > 4 and chart.text_width(each.get_text(), SMALL) > width:
                text = text[:-1]
                each.set_text(text.rstrip() + "…")

    chart.after_layout(fit)


def _share_bars(chart: Chart, panel: Axes, places: Any, shares: Any) -> None:
    """Grey bars on a scale from 0 to 100%, so that a small share looks small."""
    shares = np.asarray(shares, dtype=float)
    bars(chart, panel, places, shares, chart.palette.exposure, across=True, width=0.5)
    texts = [share_text(share) for share in shares]
    beyond(chart, panel, shares, places, texts)
    room = max((chart.text_width(text, SMALL) for text in texts), default=0) + 0.1

    def widen() -> None:
        width = panel.get_window_extent().width / panel.figure.dpi
        panel.set_xlim(0, 1 / max(0.25, 1 - room / width))

    chart.before_layout(widen)
    bare(panel)


# --- One column -----------------------------------------------------------------------------------


@draws
def plot_spread(data: Dataset, column: str, log: bool | None, *, options: Options) -> Chart:
    """A histogram of numbers or dates, or ranked bars of groups."""
    dtype = data.frame.schema[column]
    if dtype.is_nested():
        raise ValueError(f"{column} holds lists, which have no single spread to draw.")
    values = summaries.read_columns(data, [column])[column]
    found = summaries.spread(values, log=log)
    if log and found.kind in ("groups", "dates"):
        raise ValueError(f"A log scale needs numbers, and {column} holds {found.kind}.")
    name = options.name(column)
    name += unit_of(dtype)
    title, facts = _describe_spread(values, found, name)
    if found.kind == "groups":
        return _draw_groups(data, column, found, title, facts, name, options)
    middle = values.median() if found.kind == "numbers" and found.distinct > 1 else None
    return _draw_histogram(data, column, found, title, facts, name, options, middle)


def _describe_spread(
    values: pl.Series, found: summaries.Spread, name: str
) -> tuple[str, list[str]]:
    """A title that states a fact about these rows, which needs no range because it is exact."""
    known = values.drop_nulls()
    gaps = f"{share_text(found.missing)} missing" if found.missing else "None missing"
    if not len(known):
        return f"{name} is missing on every row", []
    if found.distinct == 1:
        only = summaries._typical(found, known)
        only = known.cast(pl.String)[0] if found.kind == "groups" else only
        return f"{name} has one value, {only}", [gaps]
    if found.kind == "groups":
        top = found.table.filter(pl.col(values.name) != MISSING).row(0, named=True)
        title = f"{name}: {top[values.name]} is the most common, at {share_text(top['share'])}"
        return title, [f"Share of rows. {found.distinct:,} groups. {gaps}"]
    if found.kind == "dates":
        return f"{name}: {summaries._typical(found, known)}", [gaps]
    write = summaries.writer(known)
    low, high = (write(float(known.quantile(q, "nearest"))) for q in (0.25, 0.75))
    ends = f"All are from {write(known.min())} to {write(known.max())}. {gaps}"
    zeros = (known == 0).sum() / len(values)
    if zeros > 0.5:
        title = f"{name} is zero on {share_text(zeros)} of rows"
    elif low == high:
        title = f"At least half of {name} values are {low}"
    else:
        title = f"Half of {name} values are from {low} to {high}"
    return title, [ends, *found.left_out]


def _draw_groups(
    data: Dataset, column: str, found: summaries.Spread, title: str, facts: list[str], name: str,
    options: Options,
) -> Chart:  # fmt: skip
    every = found.table[column].to_list()
    table = found.table[options.rows_to_show(every)]
    if table.height < len(every):
        shown = share_text(table["share"].sum())
        facts = [*facts, f"Showing {table.height} of {len(every)}, with {shown} of rows"]
    kept = table[column].to_list()
    chart = Chart(
        options, title=title, subtitle=_joined(facts), source=_source(data),
        reads=f"Bars for {table.height} groups of {name}, the largest first", table=table,
        height=_height(options, table.height), groups=kept,
    )  # fmt: skip
    panel = chart.panels[0]
    y = row_positions(kept)
    base = [REST if group == MISSING else chart.palette.actual for group in kept]
    colours = [chart.colour(group, colour) for group, colour in zip(kept, base, strict=True)]
    bars(chart, panel, y, table["share"], colours, across=True)
    beyond(chart, panel, table["share"], y, [_fine_share(share) for share in table["share"]])
    bare(panel)
    name_rows(chart, panel, y, kept)
    panel.tick_params(labelleft=True)
    for place, group, rows, share in zip(y, *table[column, "rows", "share"], strict=True):
        lines = [f"{name} {chart.name(group)}", f"{rows:,} rows", f"{_fine_share(share)} of rows"]
        chart.tip(panel, share / 2, place, lines, width=share, height=0.8)
    return chart


def _fine_share(share: float) -> str:
    """One decimal below 10%, where whole percentages would make different bars look the same."""
    return percent(share, 1) if 0.0005 <= share < 0.0995 else share_text(share)


def _draw_histogram(
    data: Dataset, column: str, found: summaries.Spread, title: str, facts: list[str], name: str,
    options: Options, median: float | None,
) -> Chart:  # fmt: skip
    table = found.table
    names = table[column].to_list() if found.kind == "values" else None
    chart = Chart(
        options, title=title, subtitle=_joined(facts), source=_source(data),
        reads=f"A histogram of {name} with {table.height} bars", table=table, groups=names,
        height=4.2,
    )  # fmt: skip
    panel = chart.panels[0]
    if names is not None:
        x = band_positions(names)
        colours = [chart.colour(each, chart.palette.actual) for each in names]
        bars(chart, panel, x, table["rows"], colours)
        name_bands(chart, panel, x, names, name)
        for place, each, rows, share in zip(x, names, *table["rows", "share"], strict=True):
            _bar_tip(chart, panel, place, rows, 0.8, f"{name} {each}", share)
    else:
        edges = found.edges
        dates = found.kind == "dates"
        places = date2num(edges) if dates else np.asarray(edges, dtype=float)
        histogram(chart, panel, places, table["rows"])
        labels = _bar_names(found, table)
        for i, (rows, share) in enumerate(table["rows", "share"].iter_rows()):
            middle = (places[i] + places[i + 1]) / 2
            _bar_tip(chart, panel, middle, rows, places[i + 1] - places[i], labels[i], share)
        panel.set_xlabel(name + (", log scale" if found.log else ""))
        if dates:
            panel.xaxis_date()
            time_axis(panel, edges)
        elif found.log:
            log_axis(panel, "x", places[0], places[-1])
        else:
            number_axis(panel, "x")
            if summaries.writer(pl.Series(edges[:1] + edges[-1:]).round()) is not number:
                panel.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
            panel.grid(False, axis="x")
        if median is not None and places[0] < median < places[-1]:
            write = summaries.writer(pl.Series([places[0], places[-1]]).round())
            mark(chart, panel, median, f"Median {write(median)}", dashed=True, colour=INK)
            panel.lines[-1].set_zorder(3)  # over the bars
    panel.set_ylabel("Rows")
    number_axis(panel, zero=True, whole=True)
    return chart


def _bar_names(found: summaries.Spread, table: pl.DataFrame) -> list[str]:
    if found.kind == "dates":
        whole_days = all(f"{start:%H%M%S}" == "000000" for start in table["from"])
        day = [f"{start.day} {start:%b %Y}" for start in table["from"]]
        if whole_days:
            return [f"From {name}" for name in day]
        return [f"From {t:%H:%M} on {name}" for t, name in zip(table["from"], day, strict=True)]
    edges = np.asarray(found.edges)
    if ((edges * 2) % 2 == 1).all():  # whole numbers, with edges halfway between them
        ends = zip(edges[:-1] + 0.5, edges[1:] - 0.5, strict=True)
        return [number(a) if a == b else f"{number(a)} to {number(b)}" for a, b in ends]
    return [f"{number(a)} to {number(b)}" for a, b in zip(edges[:-1], edges[1:], strict=True)]


def _bar_tip(
    chart: Chart, panel: Axes, x: float, rows: int, width: float, name: str, share: float
) -> None:
    if rows:
        lines = [name, f"{rows:,} rows", f"{_fine_share(share)} of rows"]
        chart.tip(panel, x, rows / 2, lines, width=width, height=rows)


# --- The target by one factor ---------------------------------------------------------------------


@draws
def plot_target(data: Dataset, column: str, bins: int, *, options: Options) -> Chart:
    """The average target in each band or group, before any model."""
    found = summaries.target_by(data, column, bins)
    table, every = found.table, found.table.height
    factor = options.name(column) + unit_of(data.frame.schema[column])
    if not found.ordered:
        table = table[options.rows_to_show(table[column].to_list())]
    names = table[column].to_list()
    low, high = (table[end].fill_null(np.nan) for end in ("low", "high"))
    misses = find_misses(table["rate"], low, high, none=found.average, level=LEVEL)
    rate, weight = _rate_words(data, found.outcome, options)
    words = [
        "Before any model, so other factors are not allowed for",
        f"Bars are approximate {LEVEL:.0%} ranges, which are pale if they include the average",
        misses.by_chance if misses.count > 1 else "",
        f"Largest {len(names)} of {every} groups" if len(names) < every else "",
    ]
    top = _axis_end(table, found.average)
    if (table["high"] > top).any():
        words.append("Ranges that reach the edge go further")
    chart = Chart(
        options,
        title=_target_title(table, misses, found, rate, factor, options),
        subtitle=_joined(words),
        source=_source(data),
        reads=f"Dots with ranges for {len(names)} {'bands' if found.ordered else 'groups'} of "
        f"{factor}, {'above' if found.ordered else 'beside'} bars of {weight}",
        table=table,
        groups=names,
        **_target_layout(found.ordered, len(names), options),
    )
    main, side = chart.panels
    colours = [chart.colour(name, chart.palette.actual) for name in names]
    strong = np.isin(np.arange(len(names)), misses.outside)
    ends = {"low": low, "high": high}
    start = _axis_start(table, found.ordered, top)
    average = f"Average, {_rate(found.average, found.outcome.kind)}"
    share = found.outcome.kind == "share"
    if found.ordered:
        places = band_positions(names)
        line(chart, main, places, table["rate"], REST, names=names, width=1.2, lone=False)
        mark(chart, main, found.average, across=True, dashed=True)
        dots(chart, main, places, table["rate"], colours, strong=strong, **ends)
        number_axis(main, percent=share)
        main.set_ylim(start, top)
        main.set_ylabel(rate)
        exposure_below(chart, side, places, table["exposure"], weight)
        name_bands(chart, side, places, names, factor)
    else:
        places = row_positions(names)
        mark(chart, main, found.average, dashed=True)
        dots(chart, main, table["rate"], places, colours, strong=strong, across=True, **ends)
        number_axis(main, "x", percent=share)
        main.set_xlim(start, top)
        main.set_xlabel(rate)
        exposure_beside(chart, side, places, table["exposure"], weight)
        name_rows(chart, main, places, names)
    # Above the panel, because a name on the line could cover a dot.
    key(chart, main, [(average, line_look(RULE, dashed=True))])
    for place, row in zip(places, table.iter_rows(named=True), strict=True):
        spot = (place, row["rate"]) if found.ordered else (row["rate"], place)
        lines = [f"{factor} {chart.name(row[column])}",
                 f"{rate} {_rate(row['rate'], found.outcome.kind)}"]  # fmt: skip
        if row["low"] is not None:
            low_end, high_end = (_rate(row[end], found.outcome.kind) for end in ("low", "high"))
            lines.append(f"{LEVEL:.0%} range {low_end} to {high_end}")
        lines.append(f"{weight} {number(row['exposure'])}")
        chart.tip(main, *spot, lines)
    return chart


def _target_layout(ordered: bool, rows: int, options: Options) -> dict[str, Any]:
    if ordered:
        return {"rows": 2, "heights": [3.4, 1], "share_x": True}
    return {"columns": 2, "widths": [4.5, 1], "share_y": True,
            "height": _height(options, rows) + 0.3}  # fmt: skip


def _rate_words(data: Dataset, found: summaries.Outcome, options: Options) -> tuple[str, str]:
    """What the average and the amount behind it are called."""
    target, exposure = options.name(data.roles.target), data.roles.exposure
    if found.kind == "share":
        event = "" if found.event is None else f" = {options.name(found.event)}"
        return f"Share with {target}{event}", "Rows"
    if exposure is None:
        return f"Mean {target}", "Rows"
    return f"{target} per {options.name(exposure)}", options.name(exposure)


def _rate(value: float, kind: str) -> str:
    return _fine_share(value) if kind == "share" else number(value)


def _axis_end(table: pl.DataFrame, average: float) -> float:
    """The top of the scale. One thin band cannot flatten the rest with its long range."""
    highest = max(float(table["rate"].max()), average)
    ranges = float(table["high"].max() or highest)
    if highest <= 0:
        return max(ranges, 0) * 1.05 or 1.0
    return 1.05 * min(max(ranges, highest), _LONGEST_RANGE * highest)


def _axis_start(table: pl.DataFrame, ordered: bool, top: float) -> float:
    """Zero, unless something is below it, or dots in rows would all be far from it."""
    lowest = float(table.select(pl.min_horizontal("low", "rate").min()).item())
    if lowest < 0:
        return lowest - 0.05 * (top - lowest)
    return 0.0 if ordered or lowest < 0.3 * top else lowest - 0.05 * (top - lowest)


def _target_title(
    table: pl.DataFrame, misses: Misses, found: summaries.TargetTable, rate: str, factor: str,
    options: Options,
) -> str:  # fmt: skip
    """Name the clear band that is furthest from the average, or only say what is shown."""
    if not misses.clear:
        return f"{rate} by {factor}"
    average, rates = found.average, table["rate"].to_list()
    positive = average > 0 and found.outcome.kind != "any"

    def far(i: int) -> float:
        return abs(np.log(max(rates[i], 1e-300) / average)) if positive else abs(rates[i] - average)

    furthest = max(misses.clear, key=far)
    band = options.name(table[table.columns[0]][furthest])
    where = f"{factor} is {'missing' if band == MISSING else band}"
    if not positive:
        side = "above" if rates[furthest] > average else "below"
        return f"{rate} is furthest {side} the average where {where}"
    ratio = rates[furthest] / average
    if ratio == 0:
        return f"{rate} is zero where {where}"
    if ratio >= 1.95:
        return f"{rate} is {ratio:.1f} times the average where {where}"
    side = "above" if ratio > 1 else "below"
    return f"{rate} is {percent(abs(ratio - 1))} {side} average where {where}"


# --- Missing values -------------------------------------------------------------------------------


@draws
def plot_missing(data: Dataset, *, options: Options) -> Chart:
    """Where values are missing: a row for each column, and a cell for each block of rows."""
    found = summaries.missing_blocks(data)
    some = found.table.filter(pl.col("missing") > 0).height
    every = found.table.height
    names = found.table["column"].to_list()
    kept = options.rows_to_show(names[: some or every])
    table, shares = found.table[kept], found.shares[kept]
    names = table["column"].to_list()
    along = "the rows in order" if found.along is None else options.name(found.along)
    words = [f"Darker blocks have more missing, and pale grey ones have no gaps. Along {along}"]
    if some > len(kept):
        words.append(f"Showing {len(kept)} of the {some} columns with gaps")
    elif 0 < some < every:
        words.append(f"The other {every - some} columns have no gaps")
    beside = [] if options.is_narrow or not some else [2.2]
    chart = Chart(
        options, title=_missing_title(found.table, some, options), subtitle=_joined(words),
        source=_source(data),
        reads=f"A grid of {len(kept)} columns by {len(found.blocks)} blocks of rows, darker where "
        "more is missing, beside bars of the share missing in each column",
        table=table, columns=2 + len(beside), widths=[4, 0.9, *beside],
        height=_height(options, len(kept)) + 0.9, share_y=True,
    )  # fmt: skip
    grid, totals = chart.panels[:2]
    scale = colour_scale(chart, shares, limits=(0, 1))
    grid.set_facecolor("#f4f4f4")
    gaps = np.where(shares > 0, shares, np.nan)  # so that even one gap in a block shows
    cells(chart, grid, gaps, scale, rows=names, columns=found.blocks, show=None, gaps=False)
    colour_key(chart, chart.panels, scale, "Share missing", percent=True)
    y = np.arange(len(names))
    _share_bars(chart, totals, y, table["missing"])
    panel_title(totals, "Missing")
    if beside:
        _column_of_words(chart, chart.panels[2], y, [
            "" if row["also_missing"] is None
            else f"{share_text(row['also_share'])} with {chart.name(row['also_missing'])}"
            for row in table.iter_rows(named=True)
        ])  # fmt: skip
        panel_title(chart.panels[2], "Gaps in common")
    name_rows(chart, grid, y, names)
    grid.set_ylim(len(names) - 0.5, -0.5)
    grid.tick_params(labelleft=True)
    for i, name in enumerate(names):
        for j, block in enumerate(found.blocks):
            where = f"From row {block}" if found.along is None else block
            lines = [chart.name(name), where, f"{share_text(shares[i, j])} missing"]
            chart.tip(grid, j, i, lines, width=1, height=1)
    return chart


def _missing_title(table: pl.DataFrame, some: int, options: Options) -> str:
    if not some:
        return "No column has missing values"
    top = table.row(0, named=True)
    if some == 1:
        return (
            f"Only {options.name(top['column'])} has gaps, on {share_text(top['missing'])} of rows"
        )
    other = table.filter(pl.col("column") == (top["also_missing"] or ""))
    if other.height and other["also_missing"][0] == top["column"]:
        both = listed([options.name(top["column"]), options.name(top["also_missing"])])
        shares = (top["also_share"], other["also_share"][0])
        if min(shares) == 1:
            return f"{both} are missing on the same rows"
        if min(shares) >= _NEARLY_THE_SAME:
            return f"{both} are nearly always missing together"
    return (f"{some} of {table.height} columns have gaps, led by {options.name(top['column'])} "
            f"at {share_text(top['missing'])}")  # fmt: skip


# --- Related columns ------------------------------------------------------------------------------


@draws
def plot_related(data: Dataset, *, options: Options) -> Chart:
    """How closely each pair of features moves together, with related ones side by side."""
    found = summaries.related(data)
    strength = found.strength - np.eye(len(found.names))
    kept = np.sort(np.argsort(-strength.max(axis=0), kind="stable")[:_MOST_RELATED])
    names = [found.names[i] for i in kept]
    strength = strength[np.ix_(kept, kept)]
    order = summaries.similar_together(strength)
    names, strength = [names[i] for i in order], strength[np.ix_(order, order)]
    below = np.tril_indices(len(names), -1)
    table = pl.DataFrame({
        "one": [names[i] for i in below[0]], "other": [names[j] for j in below[1]],
        "association": strength[below],
    }).sort("association", descending=True, maintain_order=True)  # fmt: skip
    one, other, most = table.row(0)
    pair = listed([options.name(one), options.name(other)])
    title = f"{pair} are the most closely related, at {most:.2f}"
    if most >= _NEARLY_THE_SAME:
        title = f"{pair} are very closely related, at {most:.2f}"
    words = ["Association from 0 to 1, on the scale of a correlation. It has no range"]
    if len(names) < len(found.names):
        words.append(f"The {len(names)} of {len(found.names)} columns with the strongest links")
    if found.sampled:
        words.append(f"Based on {found.sampled:,} rows chosen at random")
    shown = np.full(strength.shape, np.nan)
    shown[below] = strength[below]
    shown = shown[1:, :-1]
    count = len(names)
    chart = Chart(
        options, title=title, subtitle=_joined(words), source=_source(data),
        reads=f"A grid of {table.height} pairs of {count} columns, darker where they are more "
        "closely related, with related columns side by side",
        table=table, height=max(3.4, 2.4 + 0.3 * count),
    )  # fmt: skip
    panel = chart.panels[0]
    scale = colour_scale(chart, shown, limits=(0, 1))
    cells(chart, panel, shown, scale, rows=names[1:], columns=names[:-1], gaps=False,
          show=lambda value: f"{value:.2f}", ordered=False)  # fmt: skip
    colour_key(chart, panel, scale, "Association")
    for i, j in np.argwhere(np.isfinite(shown)):
        lines = [f"{chart.name(names[i + 1])} and {chart.name(names[j])}",
                 f"Association {shown[i, j]:.2f}"]  # fmt: skip
        chart.tip(panel, j, i, lines, width=1, height=1)
    return chart


# --- A changed mix --------------------------------------------------------------------------------


@draws
def plot_mix(
    data: Dataset, other: Dataset | None, columns: Sequence[str] | None, bins: int, *,
    options: Options,
) -> Chart:  # fmt: skip
    """Shares of each band or group in two sets, joined by a line, the largest change first."""
    found = summaries.mix(data, other, columns, bins)
    whole = found.table
    several = whole["column"].n_unique() > 1 or columns is None
    labels = [_level(options, row, several) for row in whole.iter_rows(named=True)]
    kept = options.rows_to_show(labels, 20)
    misses = find_misses(whole["change"], whole["low"], whole["high"], none=0, level=LEVEL)
    table, names = whole[kept], [labels[i] for i in kept]
    outside = np.isin(kept, misses.outside)
    before, after = found.names
    brief = options.width < _WIDE_ENOUGH
    of = "rows" if found.weight is None else options.name(found.weight)
    ranges = "" if brief else f", with approximate {LEVEL:.0%} ranges"
    words = [f"Share of {of}", found.when, f"Changes are in percentage points{ranges}"]
    words.append("Grey changes could be chance" if not outside.all() else "")
    words.append(misses.by_chance if misses.count > 1 else "")
    if table.height < whole.height:
        words.append(f"The {table.height} largest changes of {whole.height}")
    chart = Chart(
        options, title=_mix_title(whole, labels, misses, found, other is None),
        subtitle=_joined(words),
        source=f"Data: {found.source}",
        reads=f"Two joined dots, {before} and {after}, for each of {table.height} levels, beside "
        "the change in words",
        table=table, columns=2, widths=[4, 1] if brief else [4, 1.35], share_y=True,
        height=_height(options, table.height) + 0.3, groups=names,
    )  # fmt: skip
    left, right = chart.panels
    y = row_positions(names)
    colours = tuple(
        [chart.colour(name, colour) if clear else REST
         for name, clear in zip(names, outside, strict=True)]
        for colour in chart.palette.series[:2]
    )  # fmt: skip
    pairs(chart, left, y, table["before"], table["after"], colours)
    number_axis(left, "x", percent=True)
    left.set_xlim(left=min(0, left.get_xlim()[0]))
    key(chart, left, [(before, dot_look(chart.palette.actual)),
                      (after, dot_look(chart.palette.expected, "D"))])  # fmt: skip
    _column_of_words(chart, right, y, [
        _points(row["change"]) if brief
        else f"{_points(row['change'])} ({_points(row['low'])} to {_points(row['high'])})"
        for row in table.iter_rows(named=True)
    ])  # fmt: skip
    for text, clear in zip(right.texts, outside, strict=True):
        text.set_color(INK if clear else MUTED)
    panel_title(right, "Change")
    name_rows(chart, left, y, names)
    for place, name, row in zip(y, names, table.iter_rows(named=True), strict=True):
        middle, width = (row["before"] + row["after"]) / 2, abs(row["change"])
        lines = [name, f"{before} {_fine_share(row['before'])}",
                 f"{after} {_fine_share(row['after'])}",
                 f"Change {_points(row['change'])} points ({_points(row['low'])} to "
                 f"{_points(row['high'])})"]  # fmt: skip
        chart.tip(left, middle, place, lines, width=width, height=0.8)
    return chart


def _level(options: Options, row: dict[str, Any], several: bool) -> str:
    level = options.name(row["level"])
    return f"{options.name(row['column'])}: {level}" if several else level


def _points(change: float) -> str:
    """Percentage points, with a second decimal for those that one would round to nothing."""
    size = f"{100 * abs(change):.{1 if abs(change) >= 0.0005 else 2}f}"
    return signed(sign(change) + size) if float(size) else "0.0"


def _mix_title(
    table: pl.DataFrame, labels: list[str], misses: Misses, found: summaries.MixTable, by_time: bool
) -> str:
    before, after = ("earlier", "later") if by_time else found.names
    if not misses.clear:
        return f"No clear change in the mix from {before} to {after}{' rows' * by_time}"
    largest = min(misses.clear)  # rows are in order of the size of the change
    row = table.row(largest, named=True)
    ends = f"{_fine_share(row['before'])} to {_fine_share(row['after'])}"
    verb = "rises" if row["change"] > 0 else "falls"
    return f"{labels[largest]} {verb} from {ends} in {f'the {after} rows' if by_time else after}"
