"""Charts of a forecast, how past ones did, and the pattern in the history."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import (
    bare,
    name_bands,
    name_rows,
    number_axis,
    panel_title,
    row_positions,
    time_axis,
)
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
    mark,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import BODY, DOT, INK, REST, RULE, SMALL
from modelling_toolkit.charts.words import find_misses, number, percent, shorten, signed
from modelling_toolkit.forecasting.forecast import COMBINED, REPEAT
from modelling_toolkit.forecasting.series import PERIODS, Period
from modelling_toolkit.forecasting.summaries import (
    PLACES,
    by_season,
    change_ahead,
    is_share,
    pick,
    score,
    score_tests,
    usual_season,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.forecasting.forecast import Forecast

_SEASONS, _SHOWN = 6, 40  # how much history to draw: whichever is longer
_SHADE = 0.18
_LEAST_LABEL = 0.45  # inches for a percentage
_SIDE_LABEL = 1.9  # inches, before the label beside a chart goes onto a second line
_NAMES = {COMBINED: "Combined", "ets": "ETS", "arima": "ARIMA", "theta": "Theta",
          "chronos": "Chronos-2"}  # fmt: skip
_LINES = 10  # the most years to draw
_LEAST_GAP = 0.01  # a smaller share is not worth naming in a title
_PANEL = 1.35  # inches for each row of small panels


# --- What happens next ----------------------------------------------------------------------------


@draws
def plot_forecast(forecast: Forecast, chosen: tuple[Any, ...], *, options: Options) -> Chart:
    """The history, then the forecast and its range."""
    meta, period = forecast.meta, PERIODS[forecast.meta["every"]]
    history = _one_series(forecast, "plot", chosen)
    ahead, past = (pick(frame, meta["by"], chosen) for frame in (forecast.table, forecast.past))
    history = history.tail(max(_SEASONS * period.season, _SHOWN))
    shown = pl.concat([history, ahead], how="diagonal")
    level, label = f"{meta['level']:.0%} range", options.name(meta["label"])
    title = f"{label} by {period.name}{_named(options, chosen)}, with a forecast of the next "
    title += _count(ahead.height, period.name)
    end = ahead.row(-1, named=True)
    subtitle = f"The shaded part is the {level}, and the numbers beside it are for "
    subtitle += f"{_when(end['period'], period)}. {_record(past, period)}"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {meta['name']}",
        reads=f"A line of {history.height} past {period.name}s, then a forecast with a shaded "
        "range",
        table=shown,
        height=5 + _extra_height(options, title, subtitle),
    )
    panel, colours = chart.panels[0], chart.palette
    last = history.row(-1, named=True)
    _draw_ahead(chart, panel, last, ahead, colours.expected)
    line(chart, panel, history["period"], history["actual"], colours.actual)
    mark(chart, panel, last["period"], f"Last actual, {_when(last['period'], period)}",
         dashed=True)  # fmt: skip
    words = f"Forecast {number(end['forecast'])}\n{_ends(end)}"
    label_ends(chart, panel, [(end["period"], end["forecast"], words, colours.expected)])
    for row in shown.iter_rows(named=True):
        lines, at = [_when(row["period"], period)], row["actual"]
        if at is None:
            at = row["forecast"]
            lines += [f"Forecast {number(at)}", f"{level} {_ends(row)}"]
        else:
            lines.append(f"Actual {number(at)}")
        chart.tip(panel, row["period"], at, lines)
    panel.set_ylabel(chart.wrap(label, _SIDE_LABEL))
    number_axis(panel, zero=min(history["actual"].min(), ahead["low"].min()) >= 0)
    time_axis(panel, shown["period"])
    return chart


def _record(past: pl.DataFrame, period: Period) -> str:
    """How the forecast did in past tests, in one sentence."""
    if past.is_empty():
        return "There is too little history to test it on past periods"
    scores = {row["method"]: row for row in score(past).iter_rows(named=True)}
    mine, naive = scores[COMBINED], scores[REPEAT]
    if mine["error"] is None:
        return "Every value in the past tests was zero, so they say nothing about it"
    if mine["error"] >= naive["error"]:
        return f"In past tests, it did no better than repeating the last {_season(period)}"
    return (
        f"In past tests, it missed by {mine['error']:.1%} on average, and {mine['inside']:.0%} of "
        "values were in the range"
    )


# --- How good past forecasts were -----------------------------------------------------------------


@draws
def plot_past(forecast: Forecast, chosen: tuple[Any, ...], *, options: Options) -> Chart:
    """The forecast of each past test, over what happened."""
    meta, period = forecast.meta, PERIODS[forecast.meta["every"]]
    history = _one_series(forecast, "plot_past", chosen)
    past = _tested(pick(forecast.past, meta["by"], chosen)).filter(pl.col("method") == COMBINED)
    past = past.drop(meta["by"]).sort("period")
    outside = ~past["actual"].is_between(past["low"], past["high"])
    past = past.with_columns(outside=outside)
    starts = past["known_to"].unique().sort().to_list()
    tests = [past.filter(pl.col("known_to") == start) for start in starts]
    before = history.filter(pl.col("period") <= starts[0]).tail(max(period.season, meta["horizon"]))
    shown = history.filter(pl.col("period") >= before["period"][0])

    level, label = f"{meta['level']:.0%} range", options.name(meta["label"])
    title = f"{past.height - outside.sum()} of {past.height} past values fell inside the "
    title += f"forecast’s {level}{_named(options, chosen)}"
    errors = [score(test)["error"][0] for test in tests]
    room = 0.8 * options.width * tests[0].height / shown.height - 0.15  # inches for each test
    known = f"{label} by {period.name}. Each forecast knew only the values up to its dashed line"
    if room >= _LEAST_LABEL:
        known += ", where its average miss is shown"
    chance = _one_in(1 - meta["level"])
    subtitle = f"{known}. If the ranges are right, about {chance} values falls outside"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {meta['name']}",
        reads=f"A line of actual values, with {len(tests)} past forecasts of "
        f"{_count(meta['horizon'], period.name)} and their ranges drawn over it",
        table=past.drop("method"),
        height=5 + _extra_height(options, title, subtitle),
    )
    panel, colours = chart.panels[0], chart.palette
    line(chart, panel, shown["period"], shown["actual"], colours.actual)
    values = dict(shown.select("period", "actual").iter_rows())
    for start, test, error in zip(starts, tests, errors, strict=True):
        _draw_ahead(chart, panel, {"period": start, "actual": values[start]}, test,
                    colours.expected)  # fmt: skip
        text = ""
        if error is not None and room >= _LEAST_LABEL:
            text = percent(error, 0 if error >= 0.0995 else 1)
        if text and chart.text_width(f"Missed by {text}", SMALL) < room:
            text = f"Missed by {text}"
        mark(chart, panel, start, text, dashed=True)
    far = past.filter("outside")
    looks = [("Actual", line_look(colours.actual)), ("Forecast", line_look(colours.expected)),
             (level, area_look(colours.expected, _SHADE))]  # fmt: skip
    if far.height:
        dots(chart, panel, far["period"], far["actual"], colours.actual)
        looks.append(("Outside the range", dot_look(colours.actual)))
    key(chart, panel, looks)
    for row in past.iter_rows(named=True):
        lines = [_when(row["period"], period), f"Actual {number(row['actual'])}",
                 f"Forecast {number(row['forecast'])}", f"{level} {_ends(row)}"]  # fmt: skip
        chart.tip(panel, row["period"], row["actual"], lines + ["Outside it"] * row["outside"])
    panel.set_ylabel(chart.wrap(label, _SIDE_LABEL))
    number_axis(panel, zero=min(shown["actual"].min(), past["low"].min()) >= 0)
    time_axis(panel, shown["period"])
    return chart


# --- Which method did best ------------------------------------------------------------------------


@draws
def plot_methods(forecast: Forecast, chosen: tuple[Any, ...], *, options: Options) -> Chart:
    """One row for each method, best first, with repeating the last season as the one to beat."""
    meta, period = forecast.meta, PERIODS[forecast.meta["every"]]
    again = f"Repeat last {_season(period)}"
    options = replace(options, labels={**_NAMES, REPEAT: again, **options.labels})
    by, past = meta["by"], forecast.past
    if chosen:
        _one_series(forecast, "plot_methods", chosen)
        past = pick(past, by, chosen)
    past = _tested(past)
    if len(methods := set(past["method"]) - {COMBINED, REPEAT}) == 1:
        past = past.filter(pl.col("method") != COMBINED)  # there was nothing to combine
    used = methods.pop() if len(methods) == 1 else COMBINED
    each = score_tests(past, by).drop_nulls("error")
    table = score(past).join(
        each.sort("test", descending=True).group_by("method", maintain_order=True)
        .agg(error_by_test="error"), on="method", how="left", maintain_order="left",
    ).sort("error", maintain_order=True)  # fmt: skip
    errors = dict(table.select("method", "error").iter_rows())
    if errors[used] is None:
        raise ValueError("Every value in the past tests was zero, so methods cannot be ranked.")

    names, count = table["method"].to_list(), each["test"].n_unique()
    title = _methods_title(errors[used], errors[REPEAT], period, _named(options, chosen))
    over = f", over {meta['n_series']:,} series" if by and not chosen else ""
    subtitle = (
        f"Average miss in {_count(count, 'past test')} of {_count(meta['horizon'], period.name)}"
        f"{over}, as a share of actual values"
    )
    if count > 1:
        subtitle += ". Small dots are the tests one by one. They are too few to give a range"
    if used == COMBINED:
        subtitle += f". {options.name(COMBINED)} is the median of the others, and is the forecast"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {meta['name']}",
        reads=f"One dot for each of {len(names)} methods, best first, with a small dot for each "
        "test",
        table=table,
        columns=3,
        widths=[2.6, 0.75, 0.9] if options.is_narrow else [5, 0.8, 1.3],
        share_y=True,
        height=options.rows_height(len(names)) + _extra_height(options, title, subtitle),
        groups=names,
    )
    panel = chart.panels[0]
    y = row_positions(names)
    colours = [chart.colour(name, RULE if name == REPEAT else chart.palette.expected)
               for name in names]  # fmt: skip
    mark(chart, panel, errors[REPEAT], dashed=True)
    for up, name, colour in zip(y, names, colours, strict=True):
        found = each.filter(pl.col("method") == name)["error"]
        if count > 1:
            panel.scatter(found, [up] * len(found), s=(DOT - 3.5) ** 2, color=colour, alpha=0.45,
                          linewidths=0, zorder=3)  # fmt: skip
    dots(chart, panel, table["error"], y, colours)
    number_axis(panel, "x", percent=True, zero=True)
    panel.set_xlabel("Average miss")
    texts = [f"{error:.1%}" for error in table["error"]]
    held = ["" if share is None else f"{share:.0%}" for share in table["inside"]]
    _column(chart, 1, y, texts, "Miss")
    inside = "In range" if options.is_narrow else f"In {meta['level']:.0%} range"
    _column(chart, 2, y, held, inside)
    name_rows(chart, panel, y, names)
    for up, row, text, share in zip(y, table.iter_rows(named=True), texts, held, strict=True):
        lines = [chart.name(row["method"]), f"Missed by {text} on average"]
        if count > 1:
            each_test = ", ".join(f"{error:.1%}" for error in row["error_by_test"])
            lines.append(f"In each test, oldest first: {each_test}")
        if share:
            lines.append(f"{share} of values in its {meta['level']:.0%} range")
        chart.tip(panel, row["error"], up, lines)
    return chart


def _methods_title(mine: float, naive: float, period: Period, named: str) -> str:
    """What happened in the tests, and no claim about which method is best: they are too few."""
    last = f"repeating the last {_season(period)}"
    if mine >= naive:
        return f"In past tests, the forecast did no better than {last}{named}"
    return f"The forecast missed by {mine:.1%} in past tests, and {last} by {naive:.1%}{named}"


def _column(chart: Chart, place: int, y: np.ndarray, texts: list[str], title: str) -> None:
    """A column of numbers beside the rows, in line with them."""
    panel = chart.panels[place]
    for up, text in zip(y, texts, strict=True):
        panel.text(0, up, text, transform=panel.get_yaxis_transform(), va="center", fontsize=BODY,
                   color=INK)  # fmt: skip
    bare(panel)
    panel_title(panel, title)


# --- The pattern in the year ----------------------------------------------------------------------


@draws
def plot_season(forecast: Forecast, chosen: tuple[Any, ...], *, options: Options) -> Chart:
    """One line for each year, or each week of days, with the latest in colour."""
    meta, period = forecast.meta, PERIODS[forecast.meta["every"]]
    if period.season == 1:
        raise ValueError(f"A series by {period.name} has no pattern within a {period.name}.")
    history = _one_series(forecast, "plot_season", chosen).drop(meta["by"])
    history = by_season(history, period)
    every = history["season"].unique().sort().to_list()
    lit = [season for season in every if {str(season), options.name(season)} & {*options.highlight}]
    kept = sorted({*every[-_LINES:], *lit})
    drawn = history.filter(pl.col("season").is_in(kept))

    whole, label = _season(period), options.name(meta["label"])
    title = f"{label} by {period.name}{_named(options, chosen)}"
    subtitle = f"One line for each {whole}"
    if len(kept) < len(every):
        subtitle += f", for {len(kept)} of {len(every)} {whole}s"
    if period.name != "week":  # 52 of them are too many to say which is usual
        high_low, words = _usual(history, every[-_LINES:], period, whole)
        title += high_low
        subtitle += f". {words}"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {meta['name']}",
        reads=f"{len(kept)} lines, one for each {whole}, across the {period.name}s of the {whole}",
        table=drawn.select("season", "period", "actual"),
        height=5 + _extra_height(options, title, subtitle),
        groups=every,
    )
    panel = chart.panels[0]
    lit = lit or kept[-1:]
    colours = [chart.palette.actual] if len(lit) == 1 else chart.palette.shades(len(lit))
    coloured = dict(zip(lit, colours, strict=True))
    for season in [*(s for s in kept if s not in coloured), *lit]:
        rows = drawn.filter(pl.col("season") == season)
        strong = season in coloured
        line(chart, panel, rows["place"], rows["actual"], coloured.get(season, REST),
             width=2.4 if strong else 1.2, layer=4 if strong else 2.5)  # fmt: skip
        for row in rows.iter_rows(named=True):
            lines = [_when(row["period"], period), f"Actual {number(row['actual'])}"]
            chart.tip(panel, row["place"], row["actual"], lines)
    looks = [(_season_name(season, period), line_look(colour))
             for season, colour in reversed(coloured.items())]  # fmt: skip
    if others := [season for season in kept if season not in coloured]:
        words = str(others[0])
        if options.highlight or period.name == "day":
            words = f"Other {whole}s"
        elif len(others) > 1:
            words += f" to {others[-1]}"
        looks.append((words, line_look(REST)))
    key(chart, panel, looks)
    panel.set_ylabel(chart.wrap(label, _SIDE_LABEL))
    number_axis(panel, zero=drawn["actual"].min() >= 0)
    count = max(period.season, drawn["place"].max() + 1)
    names = [name if period.name == "week" else name[:3] for name in PLACES[period.name][:count]]
    name_bands(chart, panel, range(count), names,
               "Week of the year" if period.name == "week" else "")  # fmt: skip
    return chart


def _usual(history: pl.DataFrame, recent: list[Any], period: Period, whole: str) -> tuple[str, str]:
    """Which parts of the season are clearly high or low, for the title and the subtitle."""
    actual, places = history["actual"].to_numpy(), history["place"].to_numpy()
    table = usual_season(actual, places, period.season, history["season"].is_in(recent).to_numpy())
    if table.height < period.season:
        return "", f"There are too few {whole}s to say which {period.name}s are usually high or low"
    gaps = table["gap"].to_numpy()
    shares = is_share(actual, period.season)
    least = _LEAST_GAP if shares else 0
    clear = [i for i in find_misses(gaps, table["low"], table["high"], none=0).clear
             if abs(gaps[i]) >= least]  # fmt: skip
    highest, lowest = max(clear, key=gaps.item, default=-1), min(clear, key=gaps.item, default=-1)
    found = [(word, i) for word, i, right in (("high", highest, 1), ("low", lowest, -1))
             if clear and gaps[i] * right > 0]  # fmt: skip
    if not found:
        return "", f"No {period.name} is clearly higher or lower than the rest"
    said, sizes = [], []
    for word, i in found:
        name = PLACES[period.name][table["place"][i]]
        size = percent(abs(gaps[i])) if shares else number(abs(gaps[i]))
        said.append(f"{word} {'on' if period.name == 'day' else 'in'} {name}")
        sizes.append(f"{name} was {size} {'above' if gaps[i] > 0 else 'below'}")
    around = f"the {period.season} {period.name}s around it"
    return f", usually {' and '.join(said)}", f"On average, {' and '.join(sizes)} {around}"


def _season_name(season: Any, period: Period) -> str:
    return f"Week of {_when(season, period)}" if isinstance(season, dt.date) else str(season)


# --- Many series ----------------------------------------------------------------------------------


@draws
def plot_series(forecast: Forecast, relative: bool, *, options: Options) -> Chart:
    """A small panel for each series, on one scale."""
    meta, by, period = forecast.meta, forecast.meta["by"], PERIODS[forecast.meta["every"]]
    if not by:
        raise ValueError("There is one series. Use plot(), or pass by= to ForecastSeries.")
    series = _measure(forecast, relative, period)
    without = meta["n_series"] - len(series)
    names = [" / ".join(options.name(value) for value in each["values"]) for each in series]
    across = 2 if options.is_narrow else min(4, max(3, math.ceil(options.width / 3)))
    across = min(across, len(series))
    down = 6 if options.is_narrow else 5
    if options.fixed_height is not None:
        down = min(down, max(1, int((options.fixed_height - 1.5) / 1.1)))
    kept = _panels_to_show(options, names, across * down)
    series, every = [series[i] for i in kept], len(series)
    names = [names[i] for i in kept]
    down = math.ceil(len(series) / across)

    label, level = options.name(meta["label"]), f"{meta['level']:.0%} range"
    whole, columns = _season(period), " and ".join(options.name(name) for name in by)
    title = f"{label} by {period.name} for each {columns}, with a forecast of the next "
    title += _count(meta["horizon"], period.name)
    subtitle = f"The shaded part is the forecast and its {level}. Percentages compare the forecast "
    subtitle += f"with repeating the last {whole}"
    if relative:
        subtitle += f". Each series is a share of its own average over the last {whole}"
    order = "Those forecast to grow most" if relative else "The largest"
    if every > len(series):
        subtitle += f". {order} {'' if relative else f'{len(series)} '}of {every:,} are shown"
    elif len(series) > 1:
        subtitle += f". {order} come first"
    if without:
        subtitle += f". Left out, as they average zero or less: {without:,}"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=f"Data: {meta['name']}",
        reads=f"{len(series)} small panels on one scale, each a line of past {period.name}s and a "
        "forecast with a shaded range",
        table=pl.concat([each["shown"] for each in series]),
        rows=down,
        columns=across,
        share_x=True,
        share_y=True,
        height=1.6 + _PANEL * down + _extra_height(options, title, subtitle),
        groups=names,
    )
    chart.panels[0].figure.get_layout_engine().set(wspace=0.06)  # so that dates do not touch
    room = options.width / across - 0.45
    for panel, each, name in zip(chart.panels, series, names, strict=False):
        _draw_small(chart, panel, each, name, period, level, relative, room)
    lowest = min(each["lowest"] for each in series)
    first = chart.panels[0]
    for place, panel in enumerate(chart.panels):
        if place >= len(series):
            panel.set_axis_off()
            continue
        number_axis(panel, percent=relative, ticks=4)
        time_axis(panel, series[0]["shown"]["period"])
        panel.tick_params(labelbottom=place + across >= len(series), labelleft=not place % across)
    if lowest >= 0:
        first.set_ylim(0)

    def level_dates() -> None:
        """Lower all dates by as much as those beside a zero, which had to move out of its way."""
        pads = [panel.xaxis.get_tick_params().get("pad", 5) for panel in chart.panels]
        for panel in chart.panels:
            panel.tick_params(axis="x", pad=max(pads))

    chart.after_layout(level_dates)
    return chart


def _measure(forecast: Forecast, relative: bool, period: Period) -> list[dict[str, Any]]:
    """What to draw for each series, in order."""
    by, found = forecast.meta["by"], []
    ahead = forecast.table.partition_by(by, as_dict=True)
    for values, history in forecast.history.partition_by(by, as_dict=True).items():
        actual, table = history["actual"].to_numpy(), ahead[values]
        change = change_ahead(actual, table["forecast"].to_numpy(), period.season)
        size = float(table["forecast"].mean())
        shown = pl.concat(
            [history.tail(max(3 * period.season, _SHOWN // 2)), table], how="diagonal"
        )
        if relative:
            base = float(actual[-period.season :].mean())
            if base <= 0:
                continue  # a share of nothing
            shown = shown.with_columns(pl.col("actual", "forecast", "low", "high") / base)
        lowest = min(shown["actual"].min(), shown["low"].min())
        found.append({"values": values, "shown": shown, "change": change, "lowest": lowest,
                      "order": change if relative else size})  # fmt: skip
    if not found:
        raise ValueError(
            f"No series has an average above zero over the last {_season(period)}, so none can be "
            "shown as a share of it. Leave out relative=True."
        )
    return sorted(found, key=lambda each: -each["order"])


def _panels_to_show(options: Options, names: list[str], most: int) -> list[int]:
    wanted = [i for i, name in enumerate(names) if name in options.highlight]
    others = [i for i in range(len(names)) if i not in set(wanted)]
    return sorted(wanted + others[: max(0, most - len(wanted))])


def _draw_small(
    chart: Chart, panel: Axes, each: dict[str, Any], name: str, period: Period, level: str,
    relative: bool, room: float,
) -> None:  # fmt: skip
    shown = each["shown"]
    history, ahead = shown.drop_nulls("actual"), shown.drop_nulls("forecast")
    colours = chart.palette
    _draw_ahead(chart, panel, history.row(-1, named=True), ahead,
                chart.colour(name, colours.expected), width=1.6)  # fmt: skip
    line(chart, panel, history["period"], history["actual"], chart.colour(name, colours.actual),
         width=1.6)  # fmt: skip
    change = percent(each["change"] or 0)
    change = "" if each["change"] is None else "0%" if change in ("0%", "−0%") else signed(change)
    most = 60
    while most > 6 and chart.text_width(f"{shorten(name, most)}  {change}", BODY) > room:
        most -= 1
    panel.set_title(shorten(name, most), loc="left", fontsize=BODY, color=INK, pad=4)
    panel.set_title(change, loc="right", fontsize=SMALL, color=INK, pad=4)

    def say(value: float) -> str:
        return percent(value) if relative else number(value)

    for row in shown.iter_rows(named=True):
        lines, at = [f"{name}, {_when(row['period'], period)}"], row["actual"]
        if at is None:
            at = row["forecast"]
            lines += [f"Forecast {say(at)}", f"{level} {say(row['low'])} to {say(row['high'])}"]
        else:
            lines.append(f"Actual {say(at)}")
        chart.tip(panel, row["period"], at, lines)


# --- Shared ---------------------------------------------------------------------------------------


def _one_series(forecast: Forecast, name: str, chosen: Sequence[Any]) -> pl.DataFrame:
    """The history of the series that was asked for."""
    by = forecast.meta["by"]
    if len(chosen) != len(by):
        asked = (
            f"one value for each of {', '.join(by)}" if by else "nothing, as there is one series"
        )
        raise ValueError(f"{name} takes {asked}.")
    history = pick(forecast.history, by, chosen)
    if history.is_empty():
        raise ValueError(f"There is no series for {', '.join(map(str, chosen))}.")
    return history


def _tested(past: pl.DataFrame) -> pl.DataFrame:
    if past.is_empty():
        raise ValueError("There is too little history to test this forecast on past periods.")
    return past


def _draw_ahead(
    chart: Chart, panel: Axes, last: dict[str, Any], ahead: pl.DataFrame, colour: str,
    width: float = 2.2,
) -> None:  # fmt: skip
    """A forecast and its range, starting from the last value that it knew."""
    dates = [last["period"], *ahead["period"]]
    forecast, low, high = (
        np.array([last["actual"], *ahead[name]], dtype=float)
        for name in ("forecast", "low", "high")
    )
    band(chart, panel, dates, low, high, colour, strength=_SHADE)
    line(chart, panel, dates, forecast, colour, width=width)


def _named(options: Options, chosen: Sequence[Any]) -> str:
    return f", {', '.join(options.name(value) for value in chosen)}" if chosen else ""


def _season(period: Period) -> str:
    """What the simplest forecast repeats: the last year, week or value."""
    return "value" if period.season == 1 else period.season_name


def _count(count: int, noun: str) -> str:
    return noun if count == 1 else f"{count} {noun}s"


def _ends(row: dict[str, Any]) -> str:
    return f"{number(row['low'])} to {number(row['high'])}"


def _one_in(share: float) -> str:
    return f"1 in {1 / share:.0f}"


def _when(date: dt.date, period: Period) -> str:
    """The name of a period, such as "Mar 2026" or "Q1 2026"."""
    if period.name == "year":
        return str(date.year)
    if period.name == "quarter":
        return f"Q{(date.month + 2) // 3} {date.year}"
    month = PLACES["month"][date.month - 1][:3]
    return f"{month} {date.year}" if period.name == "month" else f"{date.day} {month} {date.year}"


def _extra_height(options: Options, title: str, subtitle: str) -> float:
    """Inches to add when the words above a chart take more than the usual three lines."""
    room = options.width - 0.24
    lines = [
        math.ceil(len(text if given is None else given) * letter / room)
        for text, given, letter in (
            (title, options.title, 0.105),
            (subtitle, options.subtitle, 0.074),
        )
    ]
    return 0.23 * max(0, lines[0] - 1) + 0.17 * max(0, lines[1] - 2)
