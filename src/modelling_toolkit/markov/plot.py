"""Charts of moves between states: how likely they are, where they lead, and whether they fit."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import ScaledTranslation

from modelling_toolkit.charts.axes import (
    bare,
    log_axis,
    name_bands,
    name_rows,
    number_axis,
    panel_title,
    row_positions,
)
from modelling_toolkit.charts.cells import cells, colour_scale
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    area_look,
    band,
    dot_look,
    dots,
    key,
    label_ends,
    line,
    line_look,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import BODY, INK, MUTED, REST, SMALL
from modelling_toolkit.charts.words import find_misses, number, percent, shorten
from modelling_toolkit.markov.matrices import average_stay
from modelling_toolkit.markov.transitions import lasting, plural

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.text import Text

    from modelling_toolkit.markov.fit import MarkovChain

_SHADE = 0.18
_FEW = 30  # chances to move, below which a cell is pale
_MOST_PANELS = 6
_MOST_BOXES = 12
_BOX, _ENDING = "#e4eefb", "#f4f4f4"
_LEAST_ARROWS = (0.005, 0.05)  # of the moves from a state, to draw one: with few, and with many
_MANY = 16  # arrows
_ALONG = (0.42, 0.35, 0.5, 0.28, 0.58, 0.66, 0.74)  # an arrow, where its share could go


def _source(chain: MarkovChain) -> str:
    if chain.transitions is None:
        return f"Chances given for {chain.name}"
    rows = chain.transitions.rows
    if rows["_subject"].null_count():
        return f"Data: {chain.name}, {rows['_weight'].sum():,.0f} moves and stays"
    return f"Data: {chain.name}, {rows['_subject'].n_unique():,} subjects"


def _share(value: float) -> str:
    """A percentage with enough digits to tell a small one from none."""
    if value <= 0:
        return "0%"
    if value > 0.995 and value < 1:
        return ">99%"
    return (
        percent(value) if value >= 0.0995 else f"{100 * value:.2g}%" if value >= 1e-3 else "<0.1%"
    )


# --- Where each state leads -----------------------------------------------------------------------


@draws
def plot_matrix(chain: MarkovChain, periods: float, start: float, *, options: Options) -> Chart:
    """States now as rows, and later as columns. Endings have no row, because nothing follows."""
    table = chain.matrix(periods, start=start)
    rows = [name for name in chain.states if name not in chain.endings]
    table = table.filter(pl.col("from").is_in(rows))
    values = table.drop("from").to_numpy()
    later = lasting(periods, chain.unit)
    faded = None
    subtitle = f"Chance of each state after {later}, from each state now"
    if chain.steps.cuts:
        subtitle += f", {lasting(start, chain.unit)} after the origin"
    if chain.fit is not None:
        people = np.bincount(chain.transitions.arrays().first,
                             chain.transitions.rows["_weight"].to_numpy(),
                             minlength=len(chain.states))  # fmt: skip
        thin = np.array([people[chain.states.index(name)] < _FEW for name in rows])
        if thin.any():
            faded = np.repeat(thin[:, None], values.shape[1], axis=1)
            subtitle += f". Rows with fewer than {_FEW} chances to move are pale"
    chart = Chart(
        options,
        title=_matrix_title(chain, rows, values, later, options),
        subtitle=subtitle,
        source=_source(chain),
        reads=f"A heatmap of {len(rows)} states now by {len(chain.states)} states later",
        table=table,
        height=max(3.2, 2.0 + 0.5 * len(rows)),
    )
    panel = chart.panels[0]
    scale = colour_scale(chart, values, limits=(0, 1))
    most = 16 if options.is_narrow else 40  # letters
    names = [shorten(options.name(name), most) for name in chain.states]
    cells(chart, panel, values, scale, rows=[names[chain.states.index(name)] for name in rows],
          columns=names, show=_share, faded=faded, ordered=False)  # fmt: skip
    panel.set_xlabel(f"State after {later}")
    panel.set_ylabel("State now")
    for y, name in enumerate(rows):
        for x, into in enumerate(chain.states):
            chart.tip(panel, x, y, [
                f"{options.name(name)} to {options.name(into)}",
                f"{_share(values[y, x])} after {later}",
            ], width=1, height=1)  # fmt: skip
    return chart


def _matrix_title(
    chain: MarkovChain, rows: list[str], values: np.ndarray, later: str, options: Options
) -> str:
    """The likeliest change of state."""
    apart = values.copy()
    for y, name in enumerate(rows):
        apart[y, chain.states.index(name)] = 0
    y, x = np.unravel_index(int(apart.argmax()), apart.shape)
    if not apart[y, x]:
        return f"Nobody changes state in {later}"
    return (
        f"In {later}, {_share(apart[y, x])} go from {options.name(rows[y])} to "
        f"{options.name(chain.states[x])}"
    )


# --- The states and the moves between them --------------------------------------------------------


@draws
def plot_moves(chain: MarkovChain, *, options: Options) -> Chart:
    """States around a ring, in order from the left, with each move as a curved arrow."""
    states, size = chain.states, len(chain.states)
    if size > _MOST_BOXES:
        raise ValueError(f"{size} states are too many for arrows. Use plot(), which has cells.")
    values = np.where(np.eye(size, dtype=bool), 0, chain.steps.values[0])
    total = values.sum(axis=1, keepdims=True)
    share = np.divide(values, total, out=np.zeros_like(values), where=total > 0)
    stay = average_stay(chain.steps)
    least = _LEAST_ARROWS[int((share >= _LEAST_ARROWS[0]).sum() > _MANY)]
    moves = [(i, j) for i, j in np.argwhere(share >= least)]
    subtitle = "Of those who leave a state, the share who go to each other. Boxes give the average "
    subtitle += "time in the state"
    if (share > 0).sum() > len(moves):
        subtitle += f". Moves under {least:.1%} are left out"
    if len(moves) > _MANY:
        subtitle += ". Shares are left out where there is no room"
    if chain.steps.cuts:
        subtitle += f". Chances are those up to {lasting(chain.steps.cuts[0], chain.unit)}"
    live = [i for i in range(size) if np.isfinite(stay[i])]
    longest = max(live, key=lambda i: stay[i], default=None)
    title = "Moves between states"
    if longest is not None and len(live) > 1:
        title = (f"{options.name(states[longest])} lasts longest, "
                 f"{lasting(stay[longest], chain.unit)} on average")  # fmt: skip
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=_source(chain),
        reads=f"A graph of {size} states as boxes, joined by {len(moves)} arrows",
        table=chain.moves,
        height=4.6 if size < 5 else 6,
        groups=states,
        zoom=True,
    )
    panel, blue = chart.panels[0], chart.palette.actual
    angle = np.pi - 2 * np.pi * np.arange(size) / size
    if size == 2:
        angle = np.array([np.pi, 0])
    places = np.stack([np.cos(angle), 0.8 * np.sin(angle)], axis=1)
    boxes, shares = [], []
    for i, name in enumerate(states):
        words = chart.wrap(shorten(options.name(name), 30), 1.1)
        gone = "never left" if name in chain.endings else "some never leave"
        words += f"\n{lasting(stay[i], chain.unit) if np.isfinite(stay[i]) else gone}"
        boxes.append(panel.text(
            *places[i], words, ha="center", va="center", fontsize=BODY, zorder=4, linespacing=1.1,
            color=INK if chart.is_lit(name) else MUTED,
            bbox={"boxstyle": "round,pad=0.5", "edgecolor": chart.colour(name, blue),
                  "facecolor": _BOX if np.isfinite(stay[i]) else _ENDING},
        ))  # fmt: skip
        chart.tip(panel, *places[i], [options.name(name), words.split("\n")[-1]],
                  width=0.4, height=0.25)  # fmt: skip
    for i, j in moves:
        lit = chart.is_lit(states[i])
        bend = 0.2 if (j, i) in moves else 0  # apart from the one that comes back
        panel.add_patch(FancyArrowPatch(
            places[i], places[j], patchA=boxes[i].get_bbox_patch(),
            patchB=boxes[j].get_bbox_patch(), connectionstyle=f"arc3,rad={bend}", shrinkA=2,
            shrinkB=3, mutation_scale=13, arrowstyle="-|>", color=blue if lit else REST,
            linewidth=0.8 + 3 * share[i, j], zorder=2, alpha=0.75,
        ))  # fmt: skip
        written = panel.text(
            *places[i], _share(share[i, j]), ha="center", va="center", fontsize=SMALL, zorder=3,
            color=INK if lit else MUTED,
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none"},
        )  # fmt: skip
        shares.append((written, places[i], places[j], bend))
        middle = (places[i] + places[j]) / 2
        middle = middle + bend / 2 * (places[j] - places[i])[::-1] * [1, -1]
        chart.tip(panel, *middle, [
            f"{options.name(states[i])} to {options.name(states[j])}",
            f"{_share(share[i, j])} of moves",
            f"{chain.measure.capitalize()} {number(values[i, j])} each {chain.unit}",
        ])  # fmt: skip
    chart.after_layout(partial(_place_shares, panel, boxes, shares))
    panel.set_xlim(-1.35, 1.35)
    panel.set_ylim(-1.05, 1.05) if size > 2 else panel.set_ylim(-0.6, 0.6)
    bare(panel)
    return chart


def _place_shares(panel: Axes, boxes: list[Text], shares: list[tuple]) -> None:
    """Put each share on its arrow, nearer to where the move starts, if there is room for it."""
    taken = [box.get_window_extent().padded(3) for box in boxes]
    for written, start, stop, bend in shares:
        a, b = panel.transData.transform([start, stop])
        control = (a + b) / 2 + bend * np.array([b[1] - a[1], a[0] - b[0]])
        for t in _ALONG:
            at = (1 - t) ** 2 * a + 2 * t * (1 - t) * control + t**2 * b
            written.set_position(panel.transData.inverted().transform(at))
            here = written.get_window_extent()
            if not any(here.overlaps(other) for other in taken):
                taken.append(here)
                break
        else:
            written.set_visible(False)


# --- Each chance or rate, and how sure it is ------------------------------------------------------


@draws
def plot_rates(chain: MarkovChain, *, options: Options) -> Chart:
    table = chain.moves.filter(pl.col("from") != pl.col("to"))
    if table.is_empty():
        raise ValueError("No state is ever left, so there are no moves to draw.")
    if chain.steps.cuts:
        return _rates_by_time(chain, table, options)
    return _rates_in_rows(chain, table, options)


def _rates_in_rows(chain: MarkovChain, table: pl.DataFrame, options: Options) -> Chart:
    measure = chain.measure
    table = table.sort(measure, descending=True)
    names = [_arrow(options, a, b) for a, b in table.select("from", "to").iter_rows()]
    kept = options.rows_to_show(names)
    subtitle = f"{measure.capitalize()} of each move in one {chain.unit}"
    ranged = "low_95" in table.columns
    subtitle += ". Bars are 95% ranges" if ranged else ". It has no ranges"
    if len(kept) < len(names):
        subtitle += f". {len(kept)} of {len(names)} moves are shown"
    first = table.row(0, named=True)
    chart = Chart(
        options,
        title=f"{names[0]} is the likeliest move, with a {measure} of {number(first[measure])} "
        f"each {chain.unit}",
        subtitle=subtitle,
        source=_source(chain),
        reads=f"One dot with a range for each of {len(kept)} moves, on a log scale",
        table=table,
        height=options.rows_height(len(kept)),
        groups=names,
    )
    panel, shown = chart.panels[0], table[kept]
    names = [names[i] for i in kept]
    y = row_positions(names)
    colours = [chart.colour(name, chart.palette.actual) for name in names]
    values = shown[measure].to_numpy()
    low = shown["low_95"].to_numpy() if ranged else None
    high = shown["high_95"].to_numpy() if ranged else None
    ends = [values, *([low[low > 0], high] if ranged else [])]
    least = max(min(part.min(initial=np.inf) for part in ends), values.min() / 30)
    most = max(part.max(initial=0) for part in ends)
    low = None if low is None else np.maximum(low, least / 2)
    dots(chart, panel, values, y, colours, low=low, high=high, across=True)
    top = most * 1.3 if chain.steps.rates else min(most * 1.3, 1.05)
    log_axis(panel, "x", least / 1.3, max(top, least * 1.5))
    name_rows(chart, panel, y, names)
    panel.set_xlabel(f"{measure.capitalize()} each {chain.unit}, log scale")
    for place, name, row in zip(y, names, shown.iter_rows(named=True), strict=True):
        chart.tip(panel, row[measure], place, [name, *_rate_lines(row, measure)])
    return chart


def _rate_lines(row: dict, measure: str) -> list[str]:
    text = f"{measure.capitalize()} {number(row[measure])}"
    if "low_95" in row:
        text += f" (95% range {number(row['low_95'])} to {number(row['high_95'])})"
    seen = row.get("moves", row.get("seen_next"))
    return [text] if seen is None else [text, f"Seen {seen:,.0f} times"]


def _arrow(options: Options, a: str, b: str) -> str:
    return f"{options.name(a)} to {options.name(b)}"


def _rates_by_time(chain: MarkovChain, table: pl.DataFrame, options: Options) -> Chart:
    """A panel for each of the commonest moves, with a dot for each band of time."""
    measure = chain.measure
    order = "moves" if "moves" in table.columns else measure
    common = table.group_by("from", "to", maintain_order=True).agg(pl.col(order).sum())
    common = common.sort(order, descending=True, maintain_order=True).head(_MOST_PANELS)
    pairs = common.select("from", "to").rows()
    total = table.select("from", "to").n_unique()
    ranged = "low_95" in table.columns
    subtitle = f"{measure.capitalize()} each {chain.unit}, by {plural(chain.unit)} since the origin"
    subtitle += ". Bars are 95% ranges. Scales differ" if ranged else ". Scales differ"
    if total > len(pairs):
        subtitle += f". The {len(pairs)} commonest of {total} moves"
    rows, columns = _grid(len(pairs), options)
    a, b = pairs[0]
    first = table.filter(pl.col("from") == a, pl.col("to") == b)[measure].to_list()
    title = f"{measure.capitalize()} of each move by time since the origin"
    if ranged and len(first) > 1:
        ends = table.filter(pl.col("from") == a, pl.col("to") == b)
        early, late = ends.row(0, named=True), ends.row(-1, named=True)
        if early["low_95"] > late["high_95"] or late["low_95"] > early["high_95"]:
            way = "falls" if late[measure] < early[measure] else "rises"
            title = (f"{_arrow(options, a, b)} {way} from {number(early[measure])} to "
                     f"{number(late[measure])} with time")  # fmt: skip
    chart = Chart(
        options, title=title, subtitle=subtitle, source=_source(chain),
        reads=f"{len(pairs)} panels, one for each move, with a dot and range for each time",
        table=table, rows=rows, columns=columns, height=1.6 + 2.0 * rows,
    )  # fmt: skip
    bands = [name for name in chain.moves["elapsed"].unique(maintain_order=True)]
    for panel, (a, b) in zip(chart.panels, pairs, strict=False):
        part = table.filter(pl.col("from") == a, pl.col("to") == b)
        x = np.array([bands.index(name) for name in part["elapsed"]], dtype=float)
        values = part[measure].to_numpy()
        line(chart, panel, x, values, chart.palette.actual, width=1.2, lone=False)
        dots(chart, panel, x, values, chart.palette.actual,
             low=part["low_95"] if ranged else None,
             high=part["high_95"] if ranged else None)  # fmt: skip
        name_bands(chart, panel, np.arange(len(bands)), bands)
        panel.set_xlim(-0.5, len(bands) - 0.5)
        number_axis(panel, percent=not chain.steps.rates, zero=True, ticks=4)
        panel_title(panel, _arrow(options, a, b))
        for place, row in zip(x, part.iter_rows(named=True), strict=True):
            head = f"{_arrow(options, a, b)}, {row['elapsed']}"
            chart.tip(panel, place, row[measure], [head, *_rate_lines(row, measure)])
    _hide_unused(chart, len(pairs))
    return chart


def _grid(count: int, options: Options) -> tuple[int, int]:
    columns = 1 if options.is_narrow or count == 1 else 3 if count > 4 else 2
    return int(np.ceil(count / columns)), columns


def _hide_unused(chart: Chart, used: int) -> None:
    for panel in chart.panels[used:]:
        panel.set_visible(False)


# --- How many will be in each state ---------------------------------------------------------------


@draws
def plot_forecast(
    chain: MarkovChain, table: pl.DataFrame, start: object, *, options: Options
) -> Chart:
    """A panel for each state, because one is often far larger than another."""
    share = isinstance(start, str)
    states = _busiest(table, "expected", chain.states)
    periods = int(table["period"].max())
    ranged = "low_95" in table.columns
    ahead = lasting(periods, chain.unit)
    if share:
        title = f"Where those who start in {options.name(start)} will be"
        subtitle = "Share in each state"
    else:
        first, last = (table.filter(pl.col("period") == p, pl.col("state") == states[0])
                       .row(0, named=True) for p in (0, periods))  # fmt: skip
        title = (f"{options.name(states[0])}: {number(first['expected'])} now, and "
                 f"{number(last['expected'])} in {ahead}")  # fmt: skip
        if ranged:
            title += f" (95% range {number(last['low_95'])} to {number(last['high_95'])})"
        subtitle = "Number in each state. Scales differ"
    subtitle += ". The shaded range is 95%" if ranged else ". It has no ranges"
    subtitle += ", for the chances alone" if share and ranged else ""
    if len(states) < len(chain.states):
        subtitle += f". {len(states)} of {len(chain.states)} states are shown"
    rows, columns = _grid(len(states), options)
    chart = Chart(
        options, title=title, subtitle=subtitle, source=_source(chain),
        reads=f"{len(states)} panels, one for each state, with a line over {ahead}",
        table=table, rows=rows, columns=columns, height=1.6 + 1.9 * rows,
    )  # fmt: skip
    for panel, name in zip(chart.panels, states, strict=False):
        part = table.filter(pl.col("state") == name)
        x, y = part["period"].to_numpy(), part["expected"].to_numpy()
        if ranged:
            band(chart, panel, x, part["low_95"], part["high_95"], chart.palette.expected,
                 strength=_SHADE)  # fmt: skip
        line(chart, panel, x, y, chart.palette.expected)
        number_axis(panel, "x", ticks=6, whole=True)
        panel.grid(False, axis="x")
        number_axis(panel, percent=share, zero=share, ticks=4)
        panel.set_xlim(0, periods)
        panel_title(panel, options.name(name))
        for row in part.iter_rows(named=True):
            show = _share if share else number
            lines = [f"{options.name(name)}, in {lasting(row['period'], chain.unit)}",
                     f"Expected {show(row['expected'])}"]  # fmt: skip
            if ranged:
                lines.append(f"95% range {show(row['low_95'])} to {show(row['high_95'])}")
            chart.tip(panel, row["period"], row["expected"], lines)
    _hide_unused(chart, len(states))
    for panel in chart.panels[max(len(states) - columns, 0) : len(states)]:
        panel.set_xlabel(f"{plural(chain.unit).capitalize()} from now")
    return chart


def _busiest(table: pl.DataFrame, column: str, states: list[str]) -> list[str]:
    """The states that change most, in the order of the states, if there are too many to draw."""
    if len(states) <= _MOST_PANELS:
        return states
    spread = table.group_by("state").agg((pl.col(column).max() - pl.col(column).min()).alias("_"))
    kept = set(spread.sort("_", descending=True).head(_MOST_PANELS)["state"])
    return [name for name in states if name in kept]


# --- Whether the past fits ------------------------------------------------------------------------


@draws
def plot_past(
    chain: MarkovChain, table: pl.DataFrame, start: str | None, at: float, *, options: Options
) -> Chart:
    states = _busiest(table, "actual", chain.states)
    visits = chain.transitions.observed == "visits"
    ranged = "low_95" in table.columns
    subtitle = "Share in each state by time since the origin, from the same start"
    if visits:
        subtitle = "Share found in each state at a visit, against what the visit before made likely"
    elif start is not None:
        subtitle = f"Of those in {options.name(start)} at {lasting(at, chain.unit)}, the share in "
        subtitle += "each state since"
    if ranged:
        subtitle += ". Bars are 95% ranges. By chance alone, about 1 in 20 would miss the line"
    if len(states) < len(chain.states):
        subtitle += f". {len(states)} of {len(chain.states)} states are shown"
    rows, columns = _grid(len(states), options)
    chart = Chart(
        options, title=_past_title(chain, table, options), subtitle=subtitle,
        source=_source(chain),
        reads=f"{len(states)} panels, one for each state, with dots for what happened and a line "
        "for what the chain expects",
        table=table, rows=rows, columns=columns, height=1.9 + 1.9 * rows,
    )  # fmt: skip
    blue, orange = chart.palette.actual, chart.palette.expected
    for panel, name in zip(chart.panels, states, strict=False):
        part = table.filter(pl.col("state") == name)
        x = part["elapsed"].to_numpy()
        line(chart, panel, x, part["expected"], orange)
        dots(chart, panel, x, part["actual"], blue, size=5,
             low=part["low_95"] if ranged else None,
             high=part["high_95"] if ranged else None)  # fmt: skip
        number_axis(panel, "x", ticks=6)
        panel.grid(False, axis="x")
        number_axis(panel, percent=True, zero=True, ticks=4)
        panel_title(panel, options.name(name))
        for row in part.iter_rows(named=True):
            lines = [f"{options.name(name)}, {lasting(row['elapsed'], chain.unit)}",
                     f"Actual {_share(row['actual'])}",
                     f"Expected {_share(row['expected'])}"]  # fmt: skip
            chart.tip(panel, row["elapsed"], row["actual"], lines)
    looks = [("Actual", dot_look(blue)), ("Expected", line_look(orange))]
    key(chart, chart.panels[0], looks)
    above = ScaledTranslation(0, 1.7 * BODY / 72, chart.figure.dpi_scale_trans)  # of its heading
    legend = chart.panels[0].get_legend()
    legend.set_bbox_to_anchor((0, 1), chart.panels[0].transAxes + above)
    _hide_unused(chart, len(states))
    for panel in chart.panels[max(len(states) - columns, 0) : len(states)]:
        panel.set_xlabel(f"{plural(chain.unit).capitalize()} since the origin")
    return chart


def _past_title(chain: MarkovChain, table: pl.DataFrame, options: Options) -> str:
    plain = "Share in each state, against what the chain expects"
    if "low_95" not in table.columns:
        return plain
    gap = (table["actual"] - table["expected"]).to_numpy()
    low, high = ((table[end] - table["expected"]).to_numpy() for end in ("low_95", "high_95"))
    clear = [i for i in find_misses(gap, low, high, none=0).clear if abs(gap[i]) >= 0.01]
    if not clear:
        return f"{plain}: no clear miss"
    row = table.row(max(clear, key=lambda i: abs(gap[i])), named=True)
    return (
        f"{options.name(row['state'])}: {_share(row['actual'])} at "
        f"{lasting(row['elapsed'], chain.unit)}, and the chain expects {_share(row['expected'])}"
    )


# --- When a state is reached ----------------------------------------------------------------------


@draws
def plot_time_to(chain: MarkovChain, state: str, table: pl.DataFrame, *, options: Options) -> Chart:
    names = table["from"].unique(maintain_order=True).to_list()
    periods = int(table["period"].max())
    ranged = "low_95" in table.columns
    ever = dict(chain.time_to(state).select("from", "average_time").iter_rows())
    soonest = min((n for n in names if ever.get(n) is not None), key=ever.get, default=None)
    title = f"Chance of having reached {options.name(state)}"
    if soonest is not None:
        title = (f"From {options.name(soonest)}, it takes {lasting(ever[soonest], chain.unit)} on "
                 f"average to reach {options.name(state)}")  # fmt: skip
    subtitle = f"Chance of having reached {options.name(state)} by each time"
    subtitle += ". Shaded ranges are 95%, for the chances alone" if ranged else ""
    chart = Chart(
        options, title=title, subtitle=subtitle, source=_source(chain),
        reads=f"A rising line for each of {len(names)} states to start from",
        table=table, height=4.6, groups=names,
    )  # fmt: skip
    panel, ends = chart.panels[0], []
    colours = chart.palette.series if len(names) <= 4 else chart.palette.shades(len(names))
    for name, colour in zip(names, colours, strict=False):
        part = table.filter(pl.col("from") == name)
        colour = chart.colour(name, colour)
        x, y = part["period"].to_numpy(), part["chance"].to_numpy()
        if ranged:
            band(chart, panel, x, part["low_95"], part["high_95"], colour, strength=_SHADE)
        line(chart, panel, x, y, colour)
        ends.append((x[-1], float(y[-1]), shorten(options.name(name), 24), colour))
        for row in part.iter_rows(named=True):
            chart.tip(panel, row["period"], row["chance"], [
                f"From {options.name(name)}, after {lasting(row['period'], chain.unit)}",
                f"{_share(row['chance'])} have reached {options.name(state)}",
            ])  # fmt: skip
    number_axis(panel, "x", whole=True)
    panel.grid(False, axis="x")
    number_axis(panel, percent=True, zero=True)
    panel.set_xlim(0, periods)
    if len(names) > 1:
        label_ends(chart, panel, ends)
    if ranged:
        key(chart, panel, [("95% range", area_look(MUTED, _SHADE))])
    panel.set_xlabel(f"{plural(chain.unit).capitalize()} from the start")
    return chart
