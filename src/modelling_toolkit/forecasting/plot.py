"""Draw a forecast after the history it was made from."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl

from modelling_toolkit.charts.axes import number_axis, time_axis
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import area_look, band, key, line, line_look
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.words import number
from modelling_toolkit.forecasting.series import PERIODS

if TYPE_CHECKING:
    from modelling_toolkit.forecasting.forecast import Forecast

_SEASONS, _SHOWN = 6, 40  # how much history to draw: whichever is longer
_SHADE = 0.18


@draws
def plot_forecast(forecast: Forecast, chosen: tuple[Any, ...], *, options: Options) -> Chart:
    meta, by = forecast.meta, forecast.meta["by"]
    if len(chosen) != len(by):
        asked = (
            f"one value for each of {', '.join(by)}" if by else "nothing, as there is one series"
        )
        raise ValueError(f"plot takes {asked}.")
    here = [pl.col(name) == value for name, value in zip(by, chosen, strict=True)]
    history, ahead = forecast.history.filter(*here), forecast.table.filter(*here)
    if history.is_empty():
        raise ValueError(f"There is no series for {', '.join(map(str, chosen))}.")
    period = PERIODS[meta["every"]]
    history = history.tail(max(_SEASONS * period.season, _SHOWN))
    shown = pl.concat([history, ahead], how="diagonal")

    named = f", {', '.join(options.name(value) for value in chosen)}" if chosen else ""
    level = f"{meta['level']:.0%} range"
    chart = Chart(
        options,
        title=f"{options.name(meta['label'])} by {period.name}{named}",
        subtitle=f"The next {ahead.height} {period.name}s, each with its {level}",
        source=f"Data: {meta['name']}",
        reads=f"A line of {history.height} past {period.name}s, then a forecast with a shaded "
        "range",
        table=shown,
    )
    panel, colours = chart.panels[0], chart.palette
    last = history.tail(1).select("period", forecast="actual", low="actual", high="actual")
    joined = pl.concat([last, ahead.select(last.columns)])
    band(chart, panel, joined["period"], joined["low"], joined["high"], colours.expected,
         strength=_SHADE)  # fmt: skip
    line(chart, panel, joined["period"], joined["forecast"], colours.expected)
    line(chart, panel, history["period"], history["actual"], colours.actual)
    key(chart, panel, [("Actual", line_look(colours.actual)),
                       ("Forecast", line_look(colours.expected)),
                       (level, area_look(colours.expected, _SHADE))])  # fmt: skip
    for row in shown.iter_rows(named=True):
        if row["actual"] is not None:
            chart.tip(panel, row["period"], row["actual"],
                      [row["period"], f"Actual {number(row['actual'])}"])  # fmt: skip
        else:
            ends = f"{number(row['low'])} to {number(row['high'])}"
            chart.tip(panel, row["period"], row["forecast"],
                      [row["period"], f"Forecast {number(row['forecast'])}",
                       f"{level} {ends}"])  # fmt: skip
    panel.set_ylabel(options.name(meta["label"]))
    lowest = min(history["actual"].min(), joined["low"].min())
    number_axis(panel, zero=lowest >= 0)
    time_axis(panel, shown["period"])
    return chart
