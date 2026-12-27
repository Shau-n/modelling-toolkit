"""Charts of survival: curves, what each feature does, and tests on new rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import (
    bare,
    log_axis,
    name_rows,
    number_axis,
    panel_title,
    ratio_limits,
    row_positions,
)
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    area_look,
    band,
    dots,
    key,
    label_ends,
    line,
    line_look,
    mark,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import INK, MUTED, SMALL
from modelling_toolkit.charts.words import find_misses, listed, number, percent, shorten
from modelling_toolkit.evaluation.plots import About
from modelling_toolkit.models import plots as model_plots
from modelling_toolkit.models.effects import FeatureEffect
from modelling_toolkit.survival.design import STRAIGHT, Z

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.survival.curves import SurvivalCurve
    from modelling_toolkit.survival.model import SurvivalModel

_SHADE = 0.15
_FEWEST = 10  # rows still watched, below which a curve is not drawn
_MOST_CURVES = 6
_RARE = 0.7  # if more than this are always still going, the chart shows how many have ended
_AROUND = 1.9  # inches for the words around the panels
_TIPS = 24


def _steps(times: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The corners of a line that only moves at each time."""
    return np.repeat(times, 2)[1:], np.repeat(values, 2)[:-1]


def _colours(chart: Chart, names: Sequence[str], ordered: bool) -> list[str]:
    if ordered or len(names) > len(chart.palette.series):
        shades = chart.palette.shades(len(names))
    else:
        shades = list(chart.palette.series[: len(names)])
    return [chart.colour(name, shade) for name, shade in zip(names, shades, strict=True)]


def _since_start(chart: Chart, panel: Axes, time: str) -> None:
    text = f"{chart.options.name(time)} since the start"
    panel.set_xlabel(chart.wrap(text, 0.5 * chart.options.width))


def _share_axis(panel: Axes, highest: float = 1.0) -> None:
    """From zero, and up to all of them if the lines come near."""
    number_axis(panel, percent=True, zero=True)
    panel.set_ylim(0, 1.0 if highest > 0.6 else None)


# --- Straight from the data -----------------------------------------------------------------------


@draws
def plot_curve(curve: SurvivalCurve, cause: str | None, *, options: Options) -> Chart:
    """The share still going, or ended, with ranges, above how many rows are behind it.

    A survey of 1,274 readers found that a table with those still watched and those ended, and a
    range around each curve, helped most (Morris and others, 2019).
    """
    names = curve.groups if curve.by is None else [
        curve.groups[i] for i in options.rows_to_show(curve.groups, _MOST_CURVES)
    ]  # fmt: skip
    ordered = _are_numbers(names)
    tables = {name: _drawn(curve, name, cause) for name in names}
    rising = cause is not None or min(t["value"].min() for t in tables.values()) > _RARE
    if rising and cause is None:
        for name, table in tables.items():
            tables[name] = table.with_columns(
                value=1 - pl.col("value"), low=1 - pl.col("high"), high=1 - pl.col("low")
            )
    target = options.name(cause or curve.meta["target"])
    by = "" if curve.by is None else f" by {options.name(curve.by)}"
    word = "ended" if target.lower() == "ended" else f"ended as {target}" if cause else "ended"
    title = _curve_title(curve, cause, by, options)
    what = f"Share that has {word}" if rising else "Share still going"
    subtitle = f"{what}, allowing for rows that are still being watched"
    if cause is not None and len(curve.causes) > 1:
        subtitle += " and for the other endings"
    subtitle += ". Shaded ranges are 95%"
    if len(names) < len(curve.groups):
        subtitle += f". {len(names)} of {len(curve.groups)} groups"
    short = any(table["at_risk"][-1] < _FEWEST or t < curve._steps[name].last
                for name, table in tables.items() for t in [table["time"][-1]])  # fmt: skip
    if short:
        subtitle += f". Each line stops when fewer than {_FEWEST} rows are left"
    many = len(names)
    foot = 0.35 + 0.26 * many  # inches for the table, whatever the size of the chart
    height = options.fixed_height or 4.6 + 0.26 * many
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {curve.meta['name']}, {curve.meta['rows']:,} rows",
        reads=f"{'A stepped line' if many == 1 else f'{many} stepped lines'} with shaded ranges, "
        "above a table of the rows still watched and those that have ended",
        table=pl.concat([t.select(pl.lit(n).alias(curve.by or "group"), pl.all())
                         for n, t in tables.items()]),
        rows=2,
        heights=[max(height - _AROUND - foot, foot), foot],
        height=height,
        share_x=True,
        groups=names if curve.by is not None else None,
    )  # fmt: skip
    top, below = chart.panels
    colours = _colours(chart, names, ordered) if many > 1 else [chart.palette.actual]
    ends = []
    for name, colour in zip(names, colours, strict=True):
        table = tables[name]
        columns = [table[c].to_numpy() for c in ("time", "value", "low", "high")]
        x, y = _steps(*columns[:2])
        band(chart, top, x, _steps(columns[0], columns[2])[1], _steps(columns[0], columns[3])[1],
             colour, strength=_SHADE)  # fmt: skip
        line(chart, top, x, y, colour)
        ends.append((x[-1], y[-1], shorten(chart.name(name), 24), colour))
        for row in table[_some(table.height)].iter_rows(named=True):
            chart.tip(top, row["time"], row["value"], [
                *([chart.name(name)] if curve.by else []), f"Time {number(row['time'])}",
                f"{what} {percent(row['value'], 1)}",
                f"95% range {percent(row['low'], 1)} to {percent(row['high'], 1)}",
                f"Still watched {row['at_risk']:,}",
            ])  # fmt: skip
    if curve.by is not None:
        label_ends(chart, top, ends)
    _share_axis(top, max(t["high"].max() if rising else 1 for t in tables.values()))
    top.set_ylabel("Share ended" if rising else what)
    furthest = max(table["time"][-1] for table in tables.values())
    top.set_xlim(0, furthest)
    _count_rows(chart, below, curve, names, cause, furthest)
    number_axis(below, "x")
    below.grid(False)
    _since_start(chart, below, curve.meta["time"])
    return chart


def _drawn(curve: SurvivalCurve, name: str, cause: str | None) -> pl.DataFrame:
    """The points of one curve, from the start to where few rows are left."""
    steps = curve._steps[name]
    number_ = None if cause is None else curve.causes.index(cause) + 1
    value, low, high = steps.ranges(number_)
    start = 1.0 if cause is None else 0.0
    table = pl.DataFrame({
        "time": np.concatenate([[0.0], steps.times]),
        "at_risk": np.concatenate([steps.at_risk[:1], steps.at_risk]).astype(int),
        "value": np.concatenate([[start], value]), "low": np.concatenate([[start], low]),
        "high": np.concatenate([[start], high]),
    })  # fmt: skip
    # Rows first seen late can leave few at the start too, so look from the end.
    enough = np.flatnonzero(table["at_risk"].to_numpy() >= _FEWEST)
    kept = table[: enough[-1] + 1] if len(enough) else table
    if kept.height == table.height and steps.last > kept["time"][-1]:
        kept = pl.concat([kept, kept[-1:].with_columns(time=pl.lit(steps.last))])
    return kept


def _count_rows(
    chart: Chart, panel: Axes, curve: SurvivalCurve, names: list[str], cause: str | None,
    furthest: float,
) -> None:  # fmt: skip
    """How many rows of each group are still watched at each time, and how many have ended."""
    lives = curve._lives
    ended = lives.ended if cause is None else lives.cause == curve.causes.index(cause) + 1
    y = row_positions(names)
    bare(panel)
    panel.spines["bottom"].set_visible(True)
    name_rows(chart, panel, y, names if curve.by is not None else ["All"])
    panel.tick_params(left=False, labelleft=True, bottom=True)
    panel_title(panel, "Rows still watched (and ended)")

    def write() -> None:
        ticks = [t for t in panel.get_xticks() if 0 <= t <= furthest * 1.001]
        cells = {}
        for name in names:
            mine = curve._members[name]
            entry, stop, over = lives.entry[mine], lives.stop[mine], ended[mine]
            cells[name] = [
                f"{int(((stop >= t) & ((entry < t) | (entry == 0))).sum()):,} "
                f"({int((over & (stop <= t)).sum()):,})"
                for t in ticks
            ]
        widest = max(chart.text_width(c, SMALL) for row in cells.values() for c in row) + 0.12
        room = panel.get_window_extent().width / panel.figure.dpi
        gap = room * (ticks[1] - ticks[0]) / furthest if len(ticks) > 1 else room
        # The first cell starts at its tick, and the next is centred on its own.
        every = max(1, int(np.ceil(1.5 * widest / gap)))
        for name, place in zip(names, y, strict=True):
            for i in range(0, len(ticks), every):
                side = "left" if ticks[i] == 0 else "center"
                if (furthest - ticks[i]) / furthest * room < widest / 2:
                    side = "right"
                panel.annotate(cells[name][i], (ticks[i], place), ha=side, va="center",
                               fontsize=SMALL, color=INK, annotation_clip=False)  # fmt: skip

    chart.before_layout(write)


def _some(count: int) -> list[int]:
    return np.unique(np.linspace(0, count - 1, _TIPS).astype(int)).tolist()


def _are_numbers(names: Sequence[str]) -> bool:
    """Whether groups are numbers or bands of them, and so have an order."""
    try:
        [float(name.split(" to ")[0]) for name in names if name != "(missing)"]
    except ValueError:
        return False
    return len(names) > 2


def _curve_title(curve: SurvivalCurve, cause: str | None, by: str, options: Options) -> str:
    if cause is not None:
        return f"How often {cause} happens{by}"
    middles = curve.quantiles(0.5)
    if curve.by is None:
        row = middles.row(0, named=True)
        if row["time"] is None:
            steps = curve._steps[curve.groups[0]]
            left = steps.going[-1] if len(steps.going) else 1.0
            return f"{percent(left)} are still going after {number(steps.last)}"
        return f"Half have ended by {number(row['time'])}"
    if curve.compare()["p_value"][0] is None or curve.compare()["p_value"][0] >= 0.05:
        return f"How long rows last{by}: no clear difference"
    known = middles.drop_nulls("time").sort("time")
    if known.is_empty():
        return f"How long rows last{by}: the groups clearly differ"
    first = known.row(0, named=True)
    who = shorten(options.name(first[curve.by]))
    if _are_numbers([*curve.groups, "0", "0"]):
        who = f"{options.name(curve.by)} {who}"
    return f"{who} ends soonest: half by {number(first['time'])}"


@draws
def plot_causes(curve: SurvivalCurve, group: str, *, options: Options) -> Chart:
    """The chance of each ending, stacked, so that the rest is the share still going."""
    steps = curve._steps[group]
    enough = steps.at_risk >= _FEWEST
    kept = slice(0, int(np.flatnonzero(enough)[-1]) + 1 if enough.any() else None)
    times = np.concatenate([[0.0], steps.times[kept]])
    chances = [np.concatenate([[0.0], steps.chance(k + 1)[kept]]) for k in range(len(curve.causes))]
    last = [chance[-1] for chance in chances]
    order = np.argsort(-np.array(last), kind="stable")
    names = [curve.causes[i] for i in order]
    where = "" if curve.by is None else f" for {options.name(curve.by)} {options.name(group)}"
    top_name = options.name(names[0])
    chart = Chart(
        options,
        title=f"By {number(times[-1])}, {percent(last[order[0]])} have ended as {top_name}{where}",
        subtitle="Share that has ended in each way by each time. What is left is still going",
        source=f"Data: {curve.meta['name']}, {int(curve._members[group].sum()):,} rows",
        reads=f"{len(names)} stacked areas that rise over time, one for each ending",
        table=pl.DataFrame({"time": times, **{curve.causes[i]: chances[i] for i in order}}),
        groups=[*names],
    )
    panel = chart.panels[0]
    colours = _colours(chart, names, ordered=False)
    below, ends = np.zeros(len(times)), []
    for i, colour in zip(order, colours, strict=True):
        above = below + chances[i]
        x, low = _steps(times, below)
        _, high = _steps(times, above)
        panel.fill_between(x, low, high, color=colour, alpha=0.75, linewidth=0, zorder=2)
        panel.plot(x, high, color="white", linewidth=1.2, zorder=3)
        name = shorten(chart.name(curve.causes[i]), 22)
        ends.append((times[-1], (below[-1] + above[-1]) / 2, f"{name} {percent(last[i])}", colour))
        for j in _some(len(times)):
            chart.tip(panel, times[j], (below[j] + above[j]) / 2, [
                chart.name(curve.causes[i]), f"Time {number(times[j])}",
                f"Share {percent(chances[i][j], 1)}",
            ])  # fmt: skip
        below = above
    left = 1 - below[-1]
    ends.append((times[-1], 1 - left / 2, f"Still going {percent(left)}", MUTED))
    label_ends(chart, panel, ends)
    _share_axis(panel)
    panel.set_ylabel("Share of rows")
    panel.set_xlim(0, times[-1])
    number_axis(panel, "x")
    panel.grid(False, axis="x")
    _since_start(chart, panel, curve.meta["time"])
    return chart


# --- What each feature does -----------------------------------------------------------------------


@dataclass(frozen=True)
class RatioWords(model_plots.Words):
    """What the chart of one feature calls a ratio of hazards, or of times."""

    slower: bool = False  # whether a ratio above 1 means lasting longer
    usual: str = ""

    @property
    def axis(self) -> str:
        return f"{'Time' if self.slower else 'Hazard'} ratio, log scale"

    def against(self, value: float) -> str:
        what = "lasts {} times as long as" if self.slower else "ends at {} times the rate of"
        return f"{what.format(model_plots._times(value))} {self.usual}"


def _says(model: SurvivalModel) -> tuple[bool, str]:
    slower = "time_ratio" in model.terms.columns
    above = "above 1 lasts longer" if slower else "above 1 ends sooner"
    return slower, above


def _model_source(model: SurvivalModel, ending: str, options: Options) -> str:
    count = model.meta["counts"][model.causes.index(ending)]
    return (
        f"Model: {options.name(model.engine)}, fitted on {model.meta['n_rows']:,} rows with "
        f"{count:,} endings"
    )


def _for(model: SurvivalModel, ending: str, options: Options) -> str:
    return f" for {options.name(ending)}" if len(model.causes) > 1 else ""


def draw_effect(
    model: SurvivalModel, terms: pl.DataFrame, feature: str, ending: str, options: Any
) -> Chart:
    """The chart of a relativity, as for the other models."""
    read = Options.read(options)
    slower, above = _says(model)
    ratio = "time_ratio" if slower else "hazard_ratio"
    table = terms.select("level", exposure_share="time_share", effect=ratio, low="low",
                         high="high")  # fmt: skip
    if terms["level"].to_list()[0] == STRAIGHT:
        raise ValueError(
            f"{feature} is a straight line, so {terms[ratio][0]:.3g} for each 1 more is all there "
            "is to it. See terms, or plot()."
        )
    base = terms.filter("is_base")["level"][0]
    knots = model.hazards[model.causes.index(ending)].design.knots.get(feature)
    if knots is not None:
        base = f"{float(base):.4g}"
    words = RatioWords(
        read.name(model.engine), f"{'time lasted' if slower else 'rate of ending'}"
        f"{_for(model, ending, read)}",
        f"{'Time' if slower else 'Hazard'} ratio{_for(model, ending, read)}, {above},",
        "Time watched", _model_source(model, ending, read),
        slower=slower, usual=str(read.name(base)),
    )  # fmt: skip
    compared = f"{feature} {base}"
    if knots is None or len(knots) == 2:
        return model_plots.draw_effect(FeatureEffect(feature, table, compared), words,
                                       options=options)  # fmt: skip
    places = np.array(knots, dtype=float)
    edges = np.array([places[0], *(places[1:] + places[:-1]) / 2, places[-1]])
    known = terms[: len(places)]
    middle, error = known["coefficient"].to_numpy(), known["std_error"].to_numpy()

    def curve(values: np.ndarray):
        # Straight between the knots, on this scale.
        height, spread = np.interp(values, places, middle), Z * np.interp(values, places, error)
        return np.exp(height), np.exp(height - spread), np.exp(height + spread)

    effect = FeatureEffect(feature, table, compared, (), False, places, edges, curve)
    return model_plots.draw_effect(effect, words, options=options)


@draws
def plot_effects(
    model: SurvivalModel, effects: pl.DataFrame, ending: str, *, options: Options
) -> Chart:
    """A row for each comparison, with the features that matter most at the top."""
    slower, above = _says(model)
    moving = effects.filter(pl.col("from").is_not_null())["feature"].unique(maintain_order=True)
    effects = effects.filter(pl.col("from").is_null()).drop("from", "to")
    if effects.is_empty():
        raise ValueError("Every effect changes over time, so use plot_over_time(feature).")
    found = find_misses(effects["ratio"], effects["low"], effects["high"])
    # How far the near end of each range is from no effect, so that a wild guess does not lead.
    sure = np.maximum(np.log(effects["low"].to_numpy()), -np.log(effects["high"].to_numpy()))
    effects = effects.with_columns(
        sure=sure, strong=np.isin(np.arange(effects.height), found.outside)
    ).with_columns(best=pl.col("sure").max().over("feature"))
    effects = effects.sort("best", "feature", "sure", descending=[True, False, True],
                           maintain_order=True)  # fmt: skip
    # The level it is compared with is the same for all of a feature, so only numbers say it.
    names = [
        f"{options.name(row['feature'])}: "
        + (row["compares"] if row["is_number"] else row["compares"].rsplit(" against ", 1)[0])
        for row in effects.iter_rows(named=True)
    ]
    every = effects.height
    chosen = model_plots._rows_to_show(options, names)
    effects, names = effects[chosen], [names[i] for i in chosen]
    title = f"What makes {'some last longer' if slower else 'some end sooner'}"
    title += _for(model, ending, options)
    if found.clear and effects["strong"][0]:
        first = effects.row(0, named=True)
        whole = f"{options.name(first['feature'])}: {first['compares']}"
        size = f"{model_plots._times(first['ratio'])} times"
        verb = f"lasts {size} as long" if slower else f"ends at {size} the rate"
        title = f"{whole} {verb}{_for(model, ending, options)}"
    subtitle = (
        f"{'Time' if slower else 'Hazard'} ratio, where {above}, with other features equal. "
        "Categories are against their most common level, and numbers show their 90th percentile "
        "against their 10th. Bars are 95% ranges"
    )
    if len(moving):
        subtitle += f". Not shown, as they change over time: {listed(moving.to_list())}"
    if effects.height < every:
        subtitle += f". The first {effects.height} of {every} comparisons"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=_model_source(model, ending, options),
        reads=f"One dot with a range for each of {effects.height} comparisons, on a log scale "
        "around no difference",
        table=effects.drop("sure", "strong", "best", "is_number"),
        height=model_plots._rows_height(options, names) + 0.2,
        groups=names,
    )
    panel = chart.panels[0]
    y = row_positions(names)
    low, high = ratio_limits(effects["ratio"], effects["low"], effects["high"], most=100)
    mark(chart, panel, 1)
    log_axis(panel, "x", low, high, ratio=True)
    colours = [chart.colour(name, chart.palette.expected) for name in names]
    dots(chart, panel, effects["ratio"], y, colours,
         low=np.maximum(effects["low"], low), high=np.minimum(effects["high"], high),
         strong=effects["strong"], across=True)  # fmt: skip
    name_rows(chart, panel, y, names)
    panel.set_xlabel(f"{'Time' if slower else 'Hazard'} ratio, log scale")
    for place, row in zip(y, effects.iter_rows(named=True), strict=True):
        chart.tip(panel, row["ratio"], place, [
            f"{options.name(row['feature'])}: {row['compares']}", f"Ratio {row['ratio']:.2f}",
            f"95% range {row['low']:.2f} to {row['high']:.2f}",
        ])  # fmt: skip
    return chart


@draws
def plot_over_time(
    model: SurvivalModel, table: pl.DataFrame, feature: str, ending: str, p_value: float | None,
    *, options: Options,
) -> Chart:  # fmt: skip
    """A level line for each period, with its range, beside the one ratio of the model."""
    label = options.name(feature)
    comparisons = table["compares"].unique(maintain_order=True).to_list()[:4]
    table = table.filter(pl.col("compares").is_in(comparisons))
    first = table.filter(pl.col("compares") == comparisons[0])
    title = f"Effect of {label} as time passes{_for(model, ending, options)}"
    ends = first[[0, -1]]
    apart = ends["high"][0] < ends["low"][1] or ends["low"][0] > ends["high"][1]
    if apart or (p_value is not None and p_value < 0.05):
        start, end = (model_plots._times(v) for v in ends["hazard_ratio"])
        if start != end:
            title = f"{label} {comparisons[0]}: the hazard ratio goes from {start} to {end}"
    subtitle = (
        "Hazard ratio in each period, with other effects held. Level lines span each period, "
        "and bars are 95% ranges"
    )
    if p_value is not None:
        chance = "less than 0.1%" if p_value < 0.001 else percent(p_value, 1)
        subtitle += f". A steady effect would look this uneven {chance} of the time"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=_model_source(model, ending, options),
        reads=f"A level line with a range in each of {first.height} periods, for "
        f"{len(comparisons)} comparisons, on a log scale",
        table=table,
        groups=comparisons,
    )
    panel = chart.panels[0]
    colours = _colours(chart, comparisons, ordered=False)
    mark(chart, panel, 1, across=True)
    count = len(comparisons)
    for i, (name, colour) in enumerate(zip(comparisons, colours, strict=True)):
        rows = table.filter(pl.col("compares") == name)
        start, end, ratio = (rows[c].to_numpy() for c in ("from", "to", "hazard_ratio"))
        place = start + (end - start) * (i + 1) / (count + 1)
        for a, b, value in zip(start, end, ratio, strict=True):
            panel.plot([a, b], [value, value], color=colour, linewidth=2, zorder=3,
                       solid_capstyle="butt")  # fmt: skip
        dots(chart, panel, place, ratio, colour, low=rows["low"], high=rows["high"])
        for x, row in zip(place, rows.iter_rows(named=True), strict=True):
            chart.tip(panel, x, row["hazard_ratio"], [
                f"{label} {name}", f"{number(row['from'])} to {number(row['to'])}",
                f"Hazard ratio {row['hazard_ratio']:.2f}",
                f"95% range {row['low']:.2f} to {row['high']:.2f}",
            ])  # fmt: skip
    if count > 1:
        key(chart, panel, [(shorten(name, 30), line_look(c)) for name, c in
                           zip(comparisons, colours, strict=True)])  # fmt: skip
    log_axis(panel, "y", *ratio_limits(table["hazard_ratio"], table["low"], table["high"],
                                       most=100), ratio=True)  # fmt: skip
    panel.set_ylabel("Hazard ratio, log scale")
    panel.set_xlim(0, table["to"].max())
    number_axis(panel, "x")
    panel.grid(False, axis="x")
    _since_start(chart, panel, model.meta["time"])
    return chart


@draws
def plot_rows(
    model: SurvivalModel, table: pl.DataFrame, names: list[str], cause: str | None, *,
    options: Options,
) -> Chart:  # fmt: skip
    """A line for each row. A model's own chances have no range, and the subtitle says so."""
    what = "Chance of still going" if cause is None else f"Chance of having ended: {cause}"
    known = table.drop_nulls()
    last = {name: known[name][-1] for name in names}
    title = f"{what} for {len(names)} rows" if len(names) > 1 else what
    if len(names) > 1:
        high, low = max(last, key=last.get), min(last, key=last.get)
        title = (
            f"{options.name(high)} is {'still going' if cause is None else 'ended'} at "
            f"{number(known['time'][-1])} with a chance of {percent(last[high])}, "
            f"{options.name(low)} with {percent(last[low])}"
        )
    chart = Chart(
        options,
        title=title,
        subtitle=f"{what}, by the {options.name(model.engine)} model. Lines are averages for rows "
        "like these, with no range",
        source=f"Model: {options.name(model.engine)}, fitted on {model.meta['n_rows']:,} rows",
        reads=f"{len(names)} lines over time, one for each row",
        table=table,
        groups=names,
    )
    panel = chart.panels[0]
    ends = []
    for name, colour in zip(names, _colours(chart, names, ordered=False), strict=True):
        x, y = known["time"].to_numpy(), known[name].to_numpy()
        if np.isfinite(model.last):  # it moves only when something ended, unlike a curve
            x, y = _steps(x, y)
        line(chart, panel, x, y, colour)
        ends.append((known["time"][-1], last[name], shorten(chart.name(name), 22), colour))
        for i in _some(known.height):
            chart.tip(panel, known["time"][i], known[name][i], [
                chart.name(name), f"Time {number(known['time'][i])}",
                f"{what} {percent(known[name][i], 1)}",
            ])  # fmt: skip
    label_ends(chart, panel, ends)
    _share_axis(panel, max(known[name].max() for name in names))
    panel.set_ylabel("Share" if options.is_narrow else what)
    panel.set_xlim(0, known["time"][-1])
    number_axis(panel, "x")
    panel.grid(False, axis="x")
    _since_start(chart, panel, model.meta["time"])
    return chart


# --- Tests on new rows ----------------------------------------------------------------------------


@dataclass(frozen=True)
class AboutRisk(About):
    """Words for rates that are relative to a model without factors."""

    @property
    def subtitle(self) -> str:
        return (
            f"{self.rate[0].upper()}{self.rate[1:]}, where 1 is the average without factors, by "
            f"the {self.model} model"
        )


@draws
def plot_tested_curves(
    table: pl.DataFrame, horizon: float, cause: str | None, time: str, about: About, *,
    options: Options,
) -> Chart:  # fmt: skip
    """Actual curves with their ranges, and what was expected as a dashed line on each."""
    groups = table["group"].unique().sort().to_list()
    names = _risk_names(len(groups))
    at = pl.concat([
        table.filter(pl.col("group") == g, pl.col("time") <= horizon).tail(1) for g in groups
    ])  # fmt: skip
    title = _tested_title(at, names, cause)
    what = "Share still going" if cause is None else f"Share that has ended: {options.name(cause)}"
    chart = Chart(
        options,
        title=title,
        subtitle=f"{what}, for {'all rows' if len(groups) == 1 else 'groups of predicted risk'}, "
        f"by the {about.model} model. Shaded ranges are 95%, for the actual share",
        source=about.source,
        reads=f"{len(groups)} stepped lines with shaded ranges for actual, each with a dashed line "
        "for expected",
        table=table,
        groups=names,
    )
    panel = chart.panels[0]
    ends, start = [], 1.0 if cause is None else 0.0
    colours = _colours(chart, names, ordered=len(groups) > 1)
    if len(groups) == 1:
        colours = [chart.palette.actual]
    for group, name, colour in zip(groups, names, colours, strict=True):
        rows = table.filter(pl.col("group") == group)
        times = np.concatenate([[0.0], rows["time"]])
        actual, low, high, expected = (
            np.concatenate([[start], rows[c]]) for c in ("actual", "low", "high", "expected")
        )
        x = _steps(times, actual)[0]
        band(chart, panel, x, _steps(times, low)[1], _steps(times, high)[1], colour, strength=0.13)
        line(chart, panel, x, _steps(times, actual)[1], colour)
        line(chart, panel, times, expected, chart.palette.expected, dashed=True, width=1.6, layer=4)
        ends.append((times[-1], actual[-1], name, colour))
        for i in _some(len(times)):
            chart.tip(panel, times[i], actual[i], [
                name, f"Time {number(times[i])}", f"Actual {percent(actual[i], 1)}",
                f"95% range {percent(low[i], 1)} to {percent(high[i], 1)}",
                f"Expected {percent(expected[i], 1)}",
            ])  # fmt: skip
    if len(groups) > 1:
        label_ends(chart, panel, ends)
    looks = colours[len(colours) // 2]
    key(chart, panel, [("Actual", line_look(looks)),
                       ("Expected", line_look(chart.palette.expected, dashed=True)),
                       ("95% range", area_look(looks, 0.13))])  # fmt: skip
    _share_axis(panel, max(table["high"].max(), start))
    panel.set_ylabel("Share still going" if cause is None else "Share that has ended")
    panel.set_xlim(0, table["time"].max())
    number_axis(panel, "x")
    panel.grid(False, axis="x")
    _since_start(chart, panel, time)
    return chart


def _risk_names(count: int) -> list[str]:
    if count == 1:
        return ["All rows"]
    names = [f"Group {i + 1}" for i in range(count)]
    names[0], names[-1] = "Lowest risk", "Highest risk"
    return names


def _tested_title(at: pl.DataFrame, names: list[str], cause: str | None) -> str:
    """The group furthest from expected at one time, if chance does not easily explain it."""
    time = number(at["time"].max())
    gaps = (at[c] - at["expected"] for c in ("actual", "low", "high"))
    found = find_misses(*gaps, none=0)
    ended = "still going" if cause is None else "ended"
    if not found.clear:
        return f"By {time}, no group of predicted risk clearly strays from expected"
    row = at.row(found.clear[0], named=True)
    who = names[found.clear[0]]
    return (
        f"{who}: {percent(row['actual'])} {ended} at {time}, against {percent(row['expected'])} "
        "expected"
    )
