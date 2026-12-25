"""Draw a forecast after the history it was made from."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl

from modelling_toolkit.evaluation.plots import _ACTUAL, _EXPECTED, _dress, _tidy
from modelling_toolkit.forecasting.series import PERIODS

if TYPE_CHECKING:
    from modelling_toolkit.forecasting.forecast import Forecast

_SEASONS, _SHOWN = 6, 40  # how much history to draw: whichever is longer


def plot_forecast(forecast: Forecast, chosen: tuple[Any, ...]):
    from matplotlib.figure import Figure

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
    last = history.tail(1).select("period", forecast="actual", low="actual", high="actual")
    ahead = pl.concat([last, ahead.select(last.columns)])  # so that the lines join

    figure = Figure(figsize=(10, 5), layout="constrained")
    figure.set_facecolor("white")
    panel = figure.subplots()
    panel.fill_between(
        ahead["period"], ahead["low"], ahead["high"], color=_EXPECTED, alpha=0.18, linewidth=0,
        label=f"{meta['level']:.0%} range",
    )  # fmt: skip
    panel.plot(ahead["period"], ahead["forecast"], color=_EXPECTED, linewidth=2, label="Forecast")
    panel.plot(history["period"], history["actual"], color=_ACTUAL, linewidth=2, label="Actual")
    named = f", {', '.join(map(str, chosen))}" if chosen else ""
    lowest = min(history["actual"].min(), ahead["low"].min())
    title = f"{meta['label']} by {period.name}{named}"
    _dress(panel, title, meta["name"], meta["label"], lowest >= 0)
    _tidy([panel])
    return figure
