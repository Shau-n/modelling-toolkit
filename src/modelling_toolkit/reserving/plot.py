"""Charts of reserves, how far to trust them, and the triangle that they rest on."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from matplotlib.ticker import FixedLocator, MaxNLocator

from modelling_toolkit.charts.axes import (
    log_axis,
    name_bands,
    name_rows,
    number_axis,
    panel_title,
    ratio_limits,
    row_positions,
)
from modelling_toolkit.charts.cells import cells, colour_key, colour_scale
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    area_look,
    bars,
    beyond,
    dot_look,
    dots,
    key,
    label_ends,
    line,
    line_look,
    mark,
    outcome_dots,
    shade,
    steps,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import BODY, DOT, INK, LINE, RANGE, REST
from modelling_toolkit.charts.words import find_misses, number, percent, signed
from modelling_toolkit.reserving.checks import (
    TREND,
    Averages,
    by_age,
    by_calendar,
    by_origin,
    by_size,
    chain_ladder_reserve,
    find_unusual,
    growth_ratio,
    measure_growth,
    name_diagonals,
    relative_size,
    weigh_factors,
)
from modelling_toolkit.reserving.methods import fit_decay
from modelling_toolkit.reserving.triangles import PLURAL, latest_values

if TYPE_CHECKING:
    from modelling_toolkit.reserving.estimate import Reserves

# Each method keeps its colour and marker, whichever others are shown: a place in the series.
_LOOKS = {
    "chain_ladder": ("Chain ladder", 0, "o"),
    "average_cost": ("Average cost", 1, "D"),
    "bornhuetter_ferguson": ("Bornhuetter-Ferguson", 2, "s"),
    "bayesian": ("Bayesian", 3, "^"),
}
_MOST_ORIGINS = 25
_LEAST_SHOWN = 1e-5  # growth, which a log scale would otherwise stretch to show
_AGES_AHEAD = 4  # to draw past the oldest
_TAIL_HEIGHT = 4.6  # inches
_BESIDE = 10  # inches from which the two panels fit side by side
_CLOSE = 0.02  # methods this near each other hardly differ
_MOST_NAMED = 12  # lines, beyond which only some have room for a name
_LEAST_ROW, _TALLEST = 0.2, 9  # inches, for a triangle
_HALF_95 = 1.96


@draws
def plot_reserves(reserves: Reserves, *, options: Options) -> Chart:
    """Each method's total and its range, with its reserve by origin period."""
    methods = reserves.summary["method"].to_list()
    names = {m: options.labels.get(m, _LOOKS[m][0]) for m in methods}
    by_origin = reserves.by_origin.tail(_MOST_ORIGINS)
    period = reserves.triangles.period
    ranges = {m: np.percentile(reserves.simulated[m].sum(axis=1), [5, 25, 75, 95])
              for m in methods if m in reserves.simulated}  # fmt: skip

    subtitle = f"From {reserves.basis} cost"
    if ranges:
        subtitle += ". Thick bars hold half of the simulations, and thin ones 90%"
        without = [names[m] for m in methods if m not in ranges]
        subtitle += f". No range for {' or '.join(without)}" if without else ""
    beside = options.width >= _BESIDE
    chart = Chart(
        options,
        title="Reserve by method",
        subtitle=subtitle,
        source=f"Data: {reserves.triangles.name}",
        reads=f"One row for each of {len(methods)} methods with its total and range, and dots for "
        f"{by_origin.height} origin periods",
        table=_reserves_table(reserves, methods, ranges),
        height=5 if beside else 4.4 + 0.42 * len(methods),
        rows=1 if beside else 2,
        columns=2 if beside else 1,
        heights=None if beside else [0.42 * len(methods) + 0.3, 2.6],
        widths=[2, 3] if beside else None,
        groups=methods,
    )
    total, origins = chart.panels
    colours = {m: chart.colour(m, chart.palette.series[_LOOKS[m][1]]) for m in methods}

    places = np.arange(len(methods))[::-1]
    for method, y, amount in zip(methods, places, reserves.summary["reserve"], strict=True):
        lines = [names[method], f"Reserve {number(amount)}"]
        if method in ranges:
            ends = ranges[method]
            for low, high, width, strength in (
                (ends[0], ends[3], RANGE, 0.55),
                (ends[1], ends[2], 8, 0.35),
            ):
                total.plot([low, high], [y, y], color=colours[method], linewidth=width,
                           alpha=strength, solid_capstyle="butt")  # fmt: skip
            lines += [f"Half of simulations {number(ends[1])} to {number(ends[2])}",
                      f"90% of simulations {number(ends[0])} to {number(ends[3])}"]  # fmt: skip
        dots(chart, total, [amount], [y], colours[method], marker=_LOOKS[method][2], size=8.5)
        total.annotate(number(amount), (amount, y), xytext=(0, 7), textcoords="offset points",
                       ha="center", va="bottom")  # fmt: skip
        chart.tip(total, amount, y, lines)
    name_rows(chart, total, places, [names[m] for m in methods])
    total.set_ylim(-0.5, len(methods) - 0.35)
    number_axis(total, "x", ticks=5)
    total.margins(x=0.08)
    panel_title(total, "Total")

    x = np.arange(by_origin.height)
    mark(chart, origins, 0, across=True)
    for i, method in enumerate(methods):
        place = x + 0.18 * (i - (len(methods) - 1) / 2)
        dots(chart, origins, place, by_origin[method], colours[method], marker=_LOOKS[method][2],
             size=6.5)  # fmt: skip
        for origin, at, amount in zip(by_origin["origin"], place, by_origin[method], strict=True):
            chart.tip(origins, at, amount, [f"{names[method]}, {origin}", number(amount)])
    heading = f"By origin {period}"
    if by_origin.height < reserves.by_origin.height:
        heading += f", latest {_MOST_ORIGINS}"
    panel_title(origins, heading)
    number_axis(origins)
    name_bands(chart, origins, x, by_origin["origin"].to_list())
    return chart


def _reserves_table(reserves: Reserves, methods: list[str], ranges: dict) -> pl.DataFrame:
    rows = []
    for method, amount in reserves.summary.select("method", "reserve").iter_rows():
        ends = ranges.get(method, [None] * 4)
        limits = dict(zip(("low_90", "low_50", "high_50", "high_90"), ends, strict=True))
        rows.append({"origin": "Total", "method": method, "reserve": amount, **limits})
    limits = dict.fromkeys(("low_90", "low_50", "high_50", "high_90"))
    for row in reserves.by_origin.tail(_MOST_ORIGINS).iter_rows(named=True):
        rows += [{"origin": str(row["origin"]), "method": m, "reserve": row[m], **limits}
                 for m in methods]  # fmt: skip
    numbers = {name: pl.Float64 for name in ("reserve", *limits)}
    return pl.DataFrame(rows, schema_overrides=numbers)


def _method_name(options: Options, method: str) -> str:
    return options.labels.get(method, _LOOKS[method][0])


# --- Where the methods differ ---------------------------------------------------------------------


@draws
def plot_differences(reserves: Reserves, method: str, *, options: Options) -> Chart:
    """Each other method less this one, by origin period, over the range of this one."""
    methods = reserves.summary["method"].to_list()
    others = [m for m in methods if m != method]
    names = {m: _method_name(options, m) for m in methods}
    table = reserves.by_origin.tail(_MOST_ORIGINS)
    origins, period = table["origin"].to_list(), reserves.triangles.period
    base = table[method].to_numpy()
    low = high = None
    if method in reserves.simulated:
        drawn = reserves.simulated[method][:, -table.height :]
        low, high = np.percentile(drawn, [5, 95], axis=0) - base
    subtitle = (
        f"Reserve less that of {names[method]}, by origin {period}, from {reserves.basis} cost"
    )
    if low is not None:
        subtitle += f". Grey bars hold 90% of {names[method]} simulations"
    if table.height < reserves.by_origin.height:
        subtitle += f". Latest {_MOST_ORIGINS} {PLURAL[period]}"
    rows = []
    for other in others:
        each = {"origin": origins, "method": other, "reserve": table[other],
                "difference": table[other].to_numpy() - base}  # fmt: skip
        if low is not None:
            each |= {"low_90": low, "high_90": high}
        rows.append(pl.DataFrame(each))
    chart = Chart(
        options,
        title=_differences_title(reserves, method, others, names),
        subtitle=subtitle,
        source=f"Data: {reserves.triangles.name}",
        reads=f"Dots for {len(others)} methods above or below a line at zero, for each of "
        f"{len(origins)} origin periods",
        table=pl.concat(rows),
        groups=others,
    )
    panel = chart.panels[0]
    x = np.arange(len(origins))
    if low is not None:
        bars(chart, panel, x, high - low, chart.palette.exposure, base=low, width=0.7)
        panel.use_sticky_edges = False  # leaves space beyond the longest bar
    mark(chart, panel, 0, across=True)
    entries = []
    for i, other in enumerate(others):
        place, marker = x + 0.2 * (i - (len(others) - 1) / 2), _LOOKS[other][2]
        colour = chart.colour(other, chart.palette.series[_LOOKS[other][1]])
        gaps = table[other].to_numpy() - base
        dots(chart, panel, place, gaps, colour, marker=marker)
        entries.append((names[other], dot_look(colour, marker)))
        for origin, at, gap, amount in zip(origins, place, gaps, table[other], strict=True):
            chart.tip(panel, at, gap, [
                f"{names[other]}, {origin}", f"Reserve {number(amount)}",
                f"{signed(number(gap))} against {names[method]}",
            ])  # fmt: skip
    if low is not None:
        entries.append((f"90% range, {names[method]}", area_look(chart.palette.exposure)))
    key(chart, panel, entries)
    number_axis(panel)
    name_bands(chart, panel, x, origins)
    panel.set_xlim(-0.6, len(origins) - 0.4)
    return chart


def _differences_title(
    reserves: Reserves, method: str, others: list[str], names: dict[str, str]
) -> str:
    totals = dict(reserves.summary.select("method", "reserve").iter_rows())
    base = totals[method]
    furthest = max(others, key=lambda m: abs(totals[m] - base))
    gap = totals[furthest] - base
    if base <= 0:
        return f"Reserve by method, against {names[method]}"
    if abs(gap) / base < _CLOSE:
        return f"In total, every method is within 2% of {names[method]}"
    each = (reserves.by_origin[furthest] - reserves.by_origin[method]).to_numpy() / gap
    where = int(np.argmax(each))
    part = "most of it" if each[where] > 0.5 else "the largest part"
    return (
        f"{names[furthest]} is {number(abs(gap))} ({percent(abs(gap) / base)}) "
        f"{'above' if gap > 0 else 'below'} {names[method]}, {part} from "
        f"{reserves.by_origin['origin'][where]}"
    )


# --- How likely an amount is to be enough ---------------------------------------------------------


@draws
def plot_outcomes(reserves: Reserves, method: str, amount: float, *, options: Options) -> Chart:
    """Dots that are each an equal chance, split at an amount to hold."""
    totals = reserves.simulated[method].sum(axis=1)
    share = float((totals <= amount).mean())
    rarer = min(share, 1 - share)
    count = 40 if rarer >= 0.025 or rarer == 0 else 100 if rarer >= 0.01 else 200
    subtitle = (
        f"{_method_name(options, method)} simulations of the total, from {reserves.basis} cost. "
        f"Each dot is 1 of {count} equally likely outcomes"
    )
    if method == "chain_ladder" and reserves.basis == "paid":
        subtitle += ". Real outcomes have varied more than this for paid cost"
    outcomes = np.quantile(totals, (np.arange(count) + 0.5) / count)
    enough = outcomes <= amount
    chart = Chart(
        options,
        title=f"{number(amount)} is enough in {_chance(share)} of simulations",
        subtitle=subtitle,
        source=f"Data: {reserves.triangles.name}",
        reads=f"{count} stacked dots, of which {enough.sum()} are at or below {number(amount)}",
        table=pl.DataFrame(
            {
                "share_of_outcomes": (np.arange(count) + 1) / count,
                "reserve": outcomes,
                "enough": enough,
            }
        ),  # fmt: skip
        height=4,
    )
    panel, colours = chart.panels[0], chart.palette
    below, above = outcome_dots(chart, panel, totals, split=amount, count=count,
                                columns=16 if count == 40 else 24)  # fmt: skip
    for (x, y), outcome in zip(panel.collections[-1].get_offsets(), outcomes, strict=True):
        chart.tip(panel, x, y, [
            number(outcome), f"{_chance((totals <= outcome).mean())} of simulations are lower",
        ])  # fmt: skip
    left, right = panel.get_xlim()
    space = 0.03 * (right - left)
    panel.set_xlim(min(left, amount - space), max(right, amount + space))
    mark(chart, panel, amount, number(amount), colour=INK)
    key(chart, panel, [(f"{below} of {count} cost less", dot_look(colours.actual)),
                       (f"{above} of {count} cost more", dot_look(colours.expected))])  # fmt: skip
    number_axis(panel, "x")
    panel.grid(False)
    return chart


def _chance(share: float) -> str:
    if 0 < share < 0.001 or 0.999 < share < 1:
        return "under 0.1%" if share < 0.5 else "over 99.9%"
    text = f"{share:.1%}" if min(share, 1 - share) < 0.0995 else f"{share:.0%}"
    return text.replace(".0%", "%")


# --- Whether development has changed --------------------------------------------------------------


@draws
def plot_development(reserves: Reserves, method: str, *, options: Options) -> Chart:
    """Cost by age for each origin period, solid when known and dashed when projected.

    Lines for recent periods that sit apart from the older ones show a change, in cost or in speed.
    """
    triangles, period = reserves.triangles, reserves.triangles.period
    known, complete = triangles.values[reserves.basis], reserves.projected[method]
    growth = measure_growth(known)
    grew = by_origin(growth, triangles)
    found = [j for _, j in find_unusual(grew)]
    unusual = {j: grew.average[j] > 0 for j in found if j != TREND}
    size = 1 if triangles.exposure is None else triangles.exposure[:, None]
    known, complete = (np.divide(v, size, out=np.full(v.shape, np.nan), where=np.broadcast_to(
        size, v.shape) != 0) for v in (known, complete))  # fmt: skip
    first = max(0, len(known) - _MOST_ORIGINS)
    ages = np.arange(1, known.shape[1] + 1)
    names = [str(origin) for origin in triangles.origins]
    unit = "" if triangles.exposure is None else " per unit of exposure"
    cost = f"{reserves.basis.capitalize()} cost{unit}"
    projected = np.isnan(known)
    title = f"{cost} by age"
    if found:
        way = "more" if grew.against_chance[found[0]] > 0 else "less"
        title = f"Later {PLURAL[period]} have grown {way} than earlier ones did"
        if found[0] != TREND:
            title = f"{options.name(names[found[0]])} grew {way} than other {PLURAL[period]}"
    shown = {i for i in unusual if i >= first}
    subtitle = (
        f"{cost if found else 'One line for each origin ' + period}. Dashed lines are projected "
        f"by {_method_name(options, method)}. Darker is more recent"
    )
    if shown and not options.highlight:
        subtitle += ", and orange grew unusually"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {triangles.name}",
        reads=f"A line for each of {len(known) - first} origin periods, from pale for the oldest "
        "to dark for the latest",
        table=pl.DataFrame(
            {
                "origin": np.repeat(names[first:], len(ages)),
                "age": np.tile(ages, len(known) - first),
                "cost": np.where(projected, complete, known)[first:].ravel(),
                "projected": projected[first:].ravel(),
                "unusual_growth": np.repeat(
                    [i in unusual for i in range(first, len(known))], len(ages)
                ),
            }
        ),  # fmt: skip
        height=5.4,
        groups=names[first:],
    )
    panel = chart.panels[0]
    shades = chart.palette.shades(len(known) - first)
    named = set(range(first, len(known)))
    if options.highlight:
        named = {i for i in named if chart.is_lit(names[i])}
    elif len(named) > _MOST_NAMED:
        named = {first, len(known) - 1} | shown
    ends = []
    for i in range(first, len(known)):
        name, last = names[i], int((~projected[i]).sum()) - 1
        stands_out = i in shown and not options.highlight
        colour = chart.colour(name, chart.palette.expected if stands_out else shades[i - first])
        layer = 3.5 if stands_out else 3 if chart.is_lit(name) else 2
        if last < len(ages) - 1:
            line(chart, panel, ages[last:], complete[i, last:], colour, dashed=True, width=1.4,
                 layer=layer)  # fmt: skip
        line(chart, panel, ages[: last + 1], known[i, : last + 1], colour, marker="o",
             width=LINE - (0 if stands_out else 0.4), layer=layer)  # fmt: skip
        if i in named:
            finish = complete[i, -1] if np.isfinite(complete[i, -1]) else known[i, last]
            ends.append((ages[-1], finish, chart.name(name), colour))
        for age, seen, guess in zip(ages, known[i], complete[i], strict=True):
            value = guess if np.isnan(seen) else seen
            if np.isfinite(value):
                kind = "projected" if np.isnan(seen) else "known"
                chart.tip(panel, age, value, [f"{name}, age {age}", f"{number(value)}, {kind}"])
    label_ends(chart, panel, ends)
    panel.set_xlabel(f"Development {period}")
    panel.set_ylabel(cost)
    number_axis(panel, "x", whole=True, ticks=10)
    panel.grid(False, axis="x")
    number_axis(panel, zero=latest_values(triangles.values[reserves.basis]).min() >= 0)
    return chart


# --- Whether there is a calendar effect -----------------------------------------------------------


@draws
def plot_growth(reserves: Reserves, *, options: Options) -> Chart:
    """Actual growth against the average, with any unusual calendar period outlined."""
    triangles, period = reserves.triangles, reserves.triangles.period
    values = triangles.values[reserves.basis]
    growth = measure_growth(values)
    calendar = by_calendar(growth, triangles)
    found = [j for _, j in find_unusual(calendar)]
    unusual = [j for j in found if j != TREND]
    title = f"Growth against the average, by origin {period} and age"
    subtitle = (
        "Growth ÷ the average at the same age. Orange grew more, and blue less. A "
        f"diagonal is a calendar {period}"
    )
    if found:
        way = "more" if calendar.against_chance[found[0]] > 0 else "less"
        title = f"Claims have grown {way} in later calendar {PLURAL[period]}"
        if found[0] != TREND:
            title = f"Claims grew {way} than usual in calendar {period} {calendar.names[found[0]]}"
    if unusual:
        subtitle += ", outlined if chance does not explain it"
    elif not found:
        subtitle += ". None stands out by more than chance"
    rows, columns = growth.ratio.shape
    held = ~np.isnan(growth.ratio).all(axis=1)  # the latest origin period has not grown yet
    count = int(np.flatnonzero(held).max(initial=-1)) + 1
    if not count:
        raise ValueError("No cost has grown from one age to the next, so there is nothing to show.")
    diagonals = name_diagonals(triangles)
    row, column = np.nonzero(~np.isnan(growth.ratio))
    height = min(options.rows_height(count) + 0.6, max(_TALLEST, 1.9 + 0.1 * count))
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {triangles.name}, {reserves.basis} cost",
        reads=f"A triangle of colours for {count} origin periods and {columns} steps in age",
        table=pl.DataFrame(
            {
                "origin": [triangles.origins[i] for i in row],
                "from_age": column + 1,
                "calendar": [diagonals[i + j + 1] for i, j in zip(row, column, strict=True)],
                "growth_over_average": growth.ratio[row, column],
                "standard_deviations": pl.Series(growth.residual[row, column]).fill_nan(None),
            }
        ),  # fmt: skip
        height=height,
    )
    panel = chart.panels[0]
    room = ((options.fixed_height or height) - 1.9) / count
    every = max(1, int(np.ceil(_LEAST_ROW / max(room, 0.02))))
    names = [name if i % every == 0 else "" for i, name in enumerate(triangles.origins[:count])]
    scale = colour_scale(chart, growth.ratio, ratio=True)
    near = np.abs(np.log(growth.ratio[growth.ratio > 0])).max(initial=0) < 0.05
    cells(chart, panel, growth.ratio[:count], scale, rows=names, gaps=False,
          columns=[f"{j + 1} to {j + 2}" for j in range(columns)],
          show=lambda v: f"{v:.{3 if near else 2}f}")  # fmt: skip
    for j in unusual:
        _outline(panel, [(r, c) for r, c in zip(row, column, strict=True) if r + c == j])
    for r, c in zip(row, column, strict=True):
        lines = [f"{chart.name(triangles.origins[r])}, age {c + 1} to {c + 2}",
                 f"{growth.ratio[r, c]:.3f} times the average growth",
                 f"In calendar {period} {diagonals[r + c + 1]}"]  # fmt: skip
        chart.tip(panel, c, r, lines, width=1, height=1)
    panel.set_xlabel(f"Development {period}")
    colour_key(chart, panel, scale, "Growth ÷ average")
    ends = np.exp([scale.mappable.norm.vmin, scale.mappable.norm.vmax])
    if len(ticks := _narrow_ticks(*ends)):
        panel.figure.axes[-1].xaxis.set_major_locator(FixedLocator(np.log(ticks)))
    return chart


def _ratio_axis(panel, low: float, high: float) -> None:
    """A log scale of ratios, with closer ticks if they are all near 1."""
    log_axis(panel, "x", low, high, ratio=True)
    if len(ticks := _narrow_ticks(low, high)):
        panel.xaxis.set_major_locator(FixedLocator(ticks))


def _narrow_ticks(low: float, high: float) -> np.ndarray:
    if high / low > 1.5:
        return np.zeros(0)
    ticks = MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(low, high)
    return ticks[(ticks >= low) & (ticks <= high)].round(9)


def _outline(panel, places: list[tuple[int, int]]) -> None:
    for row, column in places:
        x, y = column - 0.5, row - 0.5
        panel.plot([x, x + 1, x + 1, x, x], [y, y, y + 1, y + 1, y], color=INK, linewidth=1.6,
                   solid_joinstyle="miter", zorder=3, clip_on=False)  # fmt: skip


# --- Whether residuals show a pattern -------------------------------------------------------------


@draws
def plot_residuals(reserves: Reserves, *, options: Options) -> Chart:
    """Residuals by age, origin period, calendar period and size, with the average of each group."""
    triangles, period = reserves.triangles, reserves.triangles.period
    growth = measure_growth(triangles.values[reserves.basis])
    row, column = growth.place
    if not len(row):
        raise ValueError(
            "Growth is the same in every period, or seen only once at each age, so there are no "
            "residuals to show."
        )
    sizes, middles = by_size(growth)
    groupings = [by_age(growth), by_origin(growth, triangles), by_calendar(growth, triangles),
                 sizes]  # fmt: skip
    # The averages by age are near zero by design, so only the others can show a pattern.
    unusual = [(i + 1, j) for i, j in find_unusual(*groupings[1:])]
    title = "No clear pattern in growth by origin, calendar period or size"
    if unusual:
        title = _residuals_title(groupings, unusual[0], period)
    size, residual = relative_size(growth), growth.residual[row, column]
    diagonals = name_diagonals(triangles)
    stacked = options.is_narrow
    chart = Chart(
        options,
        title=title,
        subtitle="Growth less the average at the same age, in standard deviations. Lines join the "
        "averages. 95% of averages would be in the shaded range by chance",
        source=f"Data: {triangles.name}, {reserves.basis} cost",
        reads=f"Four panels of the same {len(row)} dots, each with a line for the average and a "
        "shaded range around zero",
        table=pl.DataFrame(
            {
                "origin": [triangles.origins[i] for i in row],
                "from_age": column + 1,
                "calendar": [diagonals[i + j + 1] for i, j in zip(row, column, strict=True)],
                "cost_before": growth.before[row, column],
                "relative_size": size,
                "residual": residual,
            }
        ),  # fmt: skip
        height=9 if stacked else 6,
        rows=4 if stacked else 2,
        columns=1 if stacked else 2,
        share_y=True,
    )
    places = [column, row, row + column, size]
    centres = [np.arange(len(g.names), dtype=float) for g in groupings[:3]] + [middles]
    heads = ["Age at the start of each step", f"Origin {period}", f"Calendar {period}",
             "Cost at the start ÷ average at that age"]  # fmt: skip
    dot = DOT if len(row) <= 60 else 5 if len(row) <= 300 else 3
    tips = [[f"{chart.name(triangles.origins[i])}, age {j + 1} to {j + 2}",
             f"Calendar {period} {diagonals[i + j + 1]}",
             f"{signed(number(value, 2))} standard deviations"]
            for i, j, value in zip(row, column, residual, strict=True)]  # fmt: skip
    for panel, group, x, middle, head in zip(
        chart.panels, groupings, places, centres, heads, strict=True
    ):
        some = np.flatnonzero(group.steps)
        _shade_chance(chart, panel, group, middle, some)
        mark(chart, panel, 0, across=True)
        dots(chart, panel, x, residual, chart.palette.actual, size=dot, layer=3)
        line(chart, panel, middle[some], group.average[some], chart.palette.expected, layer=4)
        panel_title(panel, head)
        number_axis(panel, ticks=5)
        for place, value, lines in zip(x, residual, tips, strict=True):
            chart.tip(panel, place, value, lines)
        if panel is not chart.panels[3]:
            name_bands(chart, panel, some, [group.names[i] for i in some])
            panel.set_xlim(some.min() - 0.6, some.max() + 0.6)
    reach = max(np.abs(residual).max(), max(np.nanmax(g.high) for g in groupings))
    chart.panels[0].set_ylim(-1.1 * reach, 1.1 * reach)
    space = max((size.max() / size.min()) ** 0.05, 1.05)
    _ratio_axis(chart.panels[3], size.min() / space, size.max() * space)
    return chart


def _shade_chance(chart: Chart, panel, group: Averages, middle: np.ndarray, some) -> None:
    """The range of each average, as a block that is next to its neighbours."""
    if group.steps.size and not np.array_equal(middle, np.arange(len(middle))):  # amounts
        between = np.sqrt(middle[1:] * middle[:-1])
        ends = [middle[0] ** 2 / between[0], *between, middle[-1] ** 2 / between[-1]] if len(
            between) else [middle[0] / 1.2, middle[0] * 1.2]  # fmt: skip
        left, right = np.array(ends[:-1]), np.array(ends[1:])
    else:
        left, right = middle[some] - 0.5, middle[some] + 0.5
    panel.bar(left, (group.high - group.low)[some], width=right - left, bottom=group.low[some],
              align="edge", color=chart.palette.exposure, linewidth=0, zorder=1)  # fmt: skip


def _residuals_title(groupings: list[Averages], place: tuple[int, int], period: str) -> str:
    kind, j = place
    group = groupings[kind]
    way = "more" if group.against_chance[j] > 0 else "less"
    if j == TREND:
        when = (f"later origin {PLURAL[period]}", f"later calendar {PLURAL[period]}",
                f"origin {PLURAL[period]} with more cost")[kind - 1]  # fmt: skip
        return f"Claims grew {way} in {when}, and the chain ladder ignores this"
    name = group.names[j]
    level = "low" if j < len(group.names) / 2 else "high"
    where = (f"for origin {period} {name}", f"in calendar {period} {name}",
             f"when cost was {level} for its age")[kind - 1]  # fmt: skip
    return f"Claims grew {way} than usual {where}"


# --- Which factors are fragile --------------------------------------------------------------------


@draws
def plot_factors(reserves: Reserves, *, options: Options) -> Chart:
    """Each period's growth over the factor used, beside what an error in that factor costs."""
    triangles, period = reserves.triangles, reserves.triangles.period
    values, development = triangles.values[reserves.basis], reserves.development
    ratio = growth_ratio(values, development.factors)
    every = weigh_factors(values, development)
    ages = [f"{age} to {age + 1}" for age in every["age"]]
    shown = options.rows_to_show(ages)
    table = every[shown]
    reserve = chain_ladder_reserve(triangles, reserves.basis, development)
    moves = table["reserve_moves"].to_numpy()
    title = f"Growth in each origin {period}, against the factor used"
    if np.abs(moves).max() > 0:
        top = int(np.argmax(np.abs(moves)))
        part = abs(moves[top]) / reserve if reserve > 0 else np.nan
        share = "" if np.isnan(part) else f" ({percent(part) if part >= 0.01 else 'under 1%'})"
        title = (
            f"The reserve moves most with the factor from age {ages[shown[top]]}: "
            f"{number(abs(moves[top]))}{share} for one standard error"
        )
    used = development.used
    ignored = bool((~np.isnan(ratio) & ~used).any())
    subtitle = (
        f"Growth ÷ the chain ladder factor. Darker {PLURAL[period]} are more recent. Grey bars are "
        "95% ranges for the factor"
    )
    subtitle += ". Grey dots were not averaged" if ignored else ""
    subtitle += f". The first {len(shown)} ages" if len(shown) < len(ages) else ""
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {triangles.name}, {reserves.basis} cost",
        reads=f"A row of dots for each of {len(shown)} steps in age, beside a bar for how far the "
        "reserve moves",
        table=table,
        height=options.rows_height(len(shown)) + 0.3,
        columns=2,
        widths=[2, 1.1] if options.is_narrow else [3, 1.3],
        share_y=True,
        groups=triangles.origins,
    )
    panel, beside = chart.panels
    names = [f"{ages[j]}, ×{_factor(every['factor'][j])}" for j in shown]
    y = row_positions(names)
    error, factor = table["standard_error"].to_numpy(), table["factor"].to_numpy()
    errors = np.divide(error, factor, out=np.zeros(len(shown)), where=factor != 0)
    low, high = np.maximum(1 - _HALF_95 * errors, 1e-6), 1 + _HALF_95 * errors
    bars(chart, panel, y, high - low, chart.palette.exposure, across=True, base=low, width=0.7)
    mark(chart, panel, 1)
    shades = chart.palette.shades(len(triangles.origins))
    for place, j in zip(y, shown, strict=True):
        rows = np.flatnonzero(~np.isnan(ratio[:, j]))
        colours = [chart.colour(triangles.origins[i], shades[i]) if used[i, j]
                   else REST for i in rows]  # fmt: skip
        dots(chart, panel, ratio[rows, j], np.full(len(rows), place), colours, size=6.5)
        for i in rows:
            chart.tip(panel, ratio[i, j], place, [
                f"{chart.name(triangles.origins[i])}, age {ages[j]}",
                f"Grew ×{_factor(values[i, j + 1] / values[i, j])}, "
                f"and the factor is ×{_factor(every['factor'][j])}",
            ])  # fmt: skip
    _ratio_axis(panel, *ratio_limits(ratio[:, shown], low, high, least=1.02, most=5))
    name_rows(chart, panel, y, names)
    panel_title(panel, "Growth ÷ factor")
    bars(chart, beside, y, np.abs(moves), chart.palette.actual, across=True, width=0.5)
    beyond(chart, beside, np.abs(moves), y, [number(abs(v)) for v in moves])
    for place, value, error in zip(y, moves, table["standard_error"], strict=True):
        chart.tip(beside, abs(value) / 2, place, [
            f"Standard error of the factor {number(error)}",
            f"Moves the reserve by {number(abs(value))}",
        ], width=abs(value), height=0.7)  # fmt: skip
    beside.set_xticks([])
    beside.tick_params(labelleft=False)
    panel_title(beside, "Reserve ±" if options.is_narrow else "Reserve moves by")
    return chart


def _factor(value: float) -> str:
    return f"{value:.3f}" if abs(value) < 10 else number(value)


# --- What the tail assumes ------------------------------------------------------------------------


@draws
def plot_tail(reserves: Reserves, *, options: Options) -> Chart:
    """Growth at each age on a log scale, where a steady fade is a straight line."""
    triangles, period = reserves.triangles, reserves.triangles.period
    factors, tail = reserves.development.factors, reserves.development.tail
    oldest = len(factors) + 1
    ages = np.arange(1, oldest)
    decay = reserves.decay or fit_decay(factors)
    ahead = np.arange(oldest, oldest + max(_AGES_AHEAD, oldest // 2)) if decay else np.array([])
    every = np.append(ages, ahead)
    fitted = 100 * decay.growth(every) if decay else np.full(len(every), np.nan)
    fitted[fitted < 100 * _LEAST_SHOWN] = np.nan
    seen = np.append(100 * (factors - 1), np.full(len(ahead), np.nan))
    table = pl.DataFrame({"age": every, "growth": seen, "fitted": fitted}).fill_nan(None)

    if decay is None:
        title = "Growth does not fade steadily, so there is no pattern to continue"
    else:
        after = decay.tail - 1
        size = percent(after, 1) if after >= 0.001 else "under 0.1%"
        title = f"If growth keeps fading, cost grows {size} more after age {oldest}"
    used = "no growth" if tail == 1 else signed(percent(tail - 1, 1))
    subtitle = (
        f"Growth in {reserves.basis} cost from each age to the next, on a log scale. "
        f"This estimate assumes {used} after age {oldest}"
    )
    fell = factors - 1 < _LEAST_SHOWN
    if fell.any():
        subtitle += ". Ages with almost no growth, or a fall, are left out"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {triangles.name}, {reserves.basis} cost",
        reads=f"A dot for growth at each of {(~fell).sum()} ages"
        + (", and a falling line through them that continues past the oldest" if decay else ""),
        table=table,
        height=_TAIL_HEIGHT,
    )
    panel, colours = chart.panels[0], chart.palette
    looks = [("Average growth", dot_look(colours.actual))]
    if decay:
        inside = every <= oldest
        line(chart, panel, every[inside], fitted[inside], colours.expected)
        line(chart, panel, every[~inside | (every == oldest)],
             fitted[~inside | (every == oldest)], colours.expected, dashed=True)  # fmt: skip
        shade(chart, panel, oldest - 0.5, every[-1] + 0.5, "Not in the triangle")
        looks.append(("Steady fade", line_look(colours.expected)))
    dots(chart, panel, ages[~fell], seen[: len(ages)][~fell], colours.actual)
    shown = np.concatenate([seen[: len(ages)][~fell], fitted[np.isfinite(fitted)]])
    if len(shown):
        log_axis(panel, "y", shown.min() * 0.8, shown.max() * 1.25)
    key(chart, panel, looks)
    panel.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    panel.set_xlim(0.5, every[-1] + 0.5)
    panel.set_xlabel(f"Age, in {PLURAL[period]}")
    panel.set_ylabel("Growth to the next age, %")
    for age, growth, fit in table.iter_rows():
        lines = [f"Age {age:.0f} to {age + 1:.0f}"]
        lines += [f"Grew {number(growth)}%"] if growth is not None else []
        lines += [f"Steady fade {number(fit)}%"] if fit is not None else []
        at = growth if growth is not None else fit
        if at is not None and at >= 100 * _LEAST_SHOWN:
            chart.tip(panel, age, at, lines)
    return chart


# --- Whether past estimates held ------------------------------------------------------------------


@draws
def plot_past(reserves: Reserves, *, options: Options) -> Chart:
    """What was paid in each recent period, and what each method would have expected before it."""
    table = reserves.check
    methods = [m for m in reserves.summary["method"] if m in set(table["method"])]
    names = {m: _method_name(options, m) for m in methods}
    periods = table["period"].unique(maintain_order=True).to_list()[::-1]
    period, basis = reserves.triangles.period, reserves.basis
    what = f"{basis} cost"
    checked = table.filter(pl.col("method") == "chain_ladder")
    subtitle = f"New {what} in each {period}, from estimates made just before it"
    if checked.height:
        subtitle += ". The bar is a 95% range for what the chain ladder would see by chance"
        without = [names[m] for m in methods if m != "chain_ladder"]
        subtitle += f". No range for {' or '.join(without)}" if without else ""
    chart = Chart(
        options,
        title=_past_title(checked, basis, names, len(periods), period),
        subtitle=subtitle,
        source=f"Data: {reserves.triangles.name}",
        reads=f"One row for each of {len(periods)} periods, with an upright line for actual cost "
        f"and a dot for each of {len(methods)} methods",
        table=table,
        height=2.3 + len(periods) * (0.3 + 0.17 * len(methods)),
        groups=methods,
    )
    panel = chart.panels[0]
    y = row_positions(periods)
    actual = [table.filter(pl.col("period") == p)["actual"][0] for p in periods]
    step = 0.7 / max(len(methods), 1)
    entries = [("Actual", line_look(INK))]
    for i, method in enumerate(methods):
        rows = table.filter(pl.col("method") == method)
        at = np.array([y[periods.index(p)] for p in rows["period"]])
        at = at - step * (i - (len(methods) - 1) / 2)
        colour = chart.colour(method, chart.palette.series[_LOOKS[method][1]])
        has_range = method == "chain_ladder"
        dots(chart, panel, rows["expected"], at, colour, marker=_LOOKS[method][2], across=True,
             low=rows["low_95"] if has_range else None,
             high=rows["high_95"] if has_range else None)  # fmt: skip
        entries.append((names[method], dot_look(colour, _LOOKS[method][2])))
        for place, row in zip(at, rows.iter_rows(named=True), strict=True):
            lines = [f"{names[method]}, {row['period']}", f"Expected {number(row['expected'])}",
                     f"Actual {number(row['actual'])}"]  # fmt: skip
            if row["ae"] is not None:
                lines.append(f"A/E {row['ae']:.2f}")
            chart.tip(panel, row["expected"], place, lines)
    for place, value in zip(y, actual, strict=True):
        panel.plot([value, value], [place - 0.42, place + 0.42], color=INK, linewidth=LINE,
                   solid_capstyle="butt", zorder=3)  # fmt: skip
        panel.annotate(number(value), (value, place + 0.42), xytext=(0, 2), ha="center",
                       textcoords="offset points", va="bottom", fontsize=BODY)  # fmt: skip
    key(chart, panel, entries)
    name_rows(chart, panel, y, periods)
    panel.set_ylim(-0.5, len(periods) - 0.25)
    number_axis(panel, "x")
    panel.margins(x=0.06)
    return chart


def _past_title(
    checked: pl.DataFrame, basis: str, names: dict[str, str], count: int, period: str
) -> str:
    """Names a miss by the chain ladder, the only method with a range, if it is clear."""
    span = f"latest {count} {PLURAL[period]}" if count > 1 else f"latest {period}"
    if checked.height:
        actual, expected = checked["actual"].to_numpy(), checked["expected"].to_numpy()
        reach = checked["high_95"].to_numpy() - expected
        gap = actual - expected
        if clear := find_misses(gap, gap - reach, gap + reach, none=0).clear:
            worst = clear[0]
            way = "above" if gap[worst] > 0 else "below"
            return (
                f"{basis.capitalize()} cost in {checked['period'][worst]} was "
                f"{number(abs(gap[worst]))} {way} what {names['chain_ladder']} expected"
            )
    return f"Actual and expected {basis} cost in the {span}"


# --- Why the reserve moved ------------------------------------------------------------------------


@draws
def plot_reconciliation(
    reserves: Reserves, previous: Reserves, row: dict[str, Any], *, options: Options
) -> Chart:
    """A waterfall from the last valuation's reserve to this one's."""
    period = reserves.triangles.period
    then, now = previous.triangles.origins[-1], reserves.triangles.origins[-1]
    new = len(reserves.triangles.origins) - len(previous.triangles.origins)
    causes = {
        "interest": "Interest",
        "expected_payments": "Expected payments",
        "experience": "Claims experience",
        "basis": "New assumptions",
        "experience_and_basis": "Experience and assumptions",
        "discount_rates": "Discount rates",
        "new_periods": f"New origin {period if new == 1 else PLURAL[period]}",
    }
    # Without yields, interest and discount rates are zero but for rounding.
    least = 1e-9 * max(abs(row["previous"]), abs(row["current"]), abs(row["expected_payments"]))
    changes = {causes[name]: row[name] for name in causes if abs(row[name] or 0) > least}
    before, after, short = row["previous"], row["current"], row["shortfall"]
    names = [f"Reserve at {then}", *changes, f"Reserve at {now}"]
    levels = np.cumsum([before, *changes.values()])
    amounts = [before, *changes.values(), after]
    moved = after - before
    title = f"The reserve {'rose' if moved > 0 else 'fell'} by {number(abs(moved))}"
    title += f" ({percent(abs(moved) / before)}), to {number(after)}" if before > 0 else ""
    if abs(moved) <= least:
        title = f"The reserve is still {number(after)}"
    subtitle = f"{_method_name(options, row['method'])}, from {reserves.basis} cost"
    subtitle += ", discounted" if {"Interest", "Discount rates"} & set(changes) else ""
    if abs(short) > least:
        way = "low" if short > 0 else "high"
        subtitle += f". The reserve at {then} now looks {number(abs(short))} too {way}"
    subtitle += ". Orange adds to the reserve, and blue takes from it"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {reserves.triangles.name}",
        reads=f"A waterfall of {len(changes)} changes between two reserves",
        table=pl.DataFrame({"step": names, "amount": amounts, "running_total": [*levels, after]}),
        height=options.rows_height(len(names)),
    )
    panel = chart.panels[0]
    y = row_positions(names)
    steps(chart, panel, y, levels)
    mark(chart, panel, 0)
    starts = [0, *levels[:-1], 0]
    ends = [*levels, after]
    texts = [number(before), *(signed(number(v)) for v in changes.values()), number(after)]
    beyond(chart, panel, np.maximum(starts, ends), y, texts)
    if levels.min() < 0:
        panel.set_xlim(left=1.05 * levels.min())
    for place, start, end, name, text in zip(y, starts, ends, names, texts, strict=True):
        chart.tip(panel, (start + end) / 2, place, [name, text], width=abs(end - start), height=0.6)
    number_axis(panel, "x", ticks=5)
    name_rows(chart, panel, y, names)
    return chart
