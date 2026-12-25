"""The chart of a search for settings."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from matplotlib.ticker import FixedLocator

from modelling_toolkit.charts.axes import number_axis
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    callout,
    dot_look,
    dots,
    key,
    line_look,
    mark,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import DOT, REST, RULE
from modelling_toolkit.charts.words import number, percent, signed

_FURTHEST = 3  # times the middle half of the trials. Any beyond it are drawn at the edge
_NARROWEST = 0.01  # the least that the scale covers, so that tiny changes look tiny


@draws
def plot_trials(
    table: pl.DataFrame, check: dict[str, Any] | None, *, kept: bool, engine: str, target: str,
    source: str, options: Options,
) -> Chart:  # fmt: skip
    """A dot for each trial against the defaults, beside how the best did on a second check."""
    change = table["change"].cast(pl.Float64).to_numpy()
    known = np.isfinite(change)
    failed = int((~known).sum())
    title = "Tuning kept the defaults, because no trial was clearly better"
    if not kept:
        title = "Tuning changed the settings, but the gain could be chance"
        if check and check["low"] > 0:
            title = f"Tuning cut the deviance of unseen rows by {percent(check['gain'], 1)}"
    subtitle = (
        f"Deviance of {target} on rows that each fit had not seen, against the {engine} defaults. "
        "Lower is better"
    )
    if check:
        subtitle += (
            ". The best trial is partly luck, so it met the defaults again on "
            + ("new folds" if check["new_folds"] else "the same folds, with every fit")
            + ". The bar is a 95% range"
        )
    if failed:
        shown = "is" if failed == 1 else "are"
        subtitle += f". {failed} of {table.height} trials failed and {shown} not shown"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=source,
        reads=f"One dot for each of {int(known.sum())} trials around a line for the defaults"
        + (", beside one dot with a range for the second check" if check else ""),
        table=table,
        columns=2 if check else 1,
        widths=[4, 1] if check else None,
        share_y=True,
        height=4.4,
    )
    panel, colours = chart.panels[0], chart.palette
    trials = table["trial"].to_numpy()
    ends = [0.0]
    if check:
        ends += [-check["low"], -check["high"]]
    low, high = min([*change[known], *ends]), max(ends)
    if known.any():
        quarter, most = np.quantile(change[known], [0.25, 0.75])
        high = max(high, min(change[known].max(), most + _FURTHEST * max(most - quarter, 1e-3)))
    space = 0.07 * max(high - low, _NARROWEST)
    low, high = min(low, high - _NARROWEST) - 2.2 * space, high + space
    past = known & (change > high)
    best = int(np.nanargmin(np.where(known, change, np.nan))) if known.any() else None
    each = [colours.expected if i == best else REST for i in range(len(change))]
    near = known & ~past
    dots(chart, panel, trials[near], change[near],
         [c for c, ok in zip(each, near, strict=True) if ok])  # fmt: skip
    if past.any():
        dots(chart, panel, trials[past], np.full(past.sum(), high - space / 2), REST, marker="^")
    mark(chart, panel, 0, across=True)
    number_axis(panel, "y", percent=True)
    panel.set_ylabel("Change in deviance")
    panel.set_xlabel("Trial, in the order tried")
    ticks = [t for t in range(0, len(trials) + 1, _step(len(trials))) if t] or [1]
    panel.xaxis.set_major_locator(FixedLocator(ticks))
    panel.set_xlim(0.3, len(trials) + 0.7)
    entries = [
        ("Trial", dot_look(REST)),
        ("Best trial", dot_look(colours.expected)),
        ("Defaults", line_look(RULE)),
    ]
    if past.any():
        entries.append(("Worse than shown", dot_look(REST, "^")))
    key(chart, panel, entries)
    for i in np.flatnonzero(known):
        chart.tip(
            panel,
            trials[i],
            min(change[i], high - space / 2),
            [f"Trial {trials[i]}", _change(change[i]), *_settings(table.row(i, named=True))],
        )
    if best is not None:
        callout(chart, panel, trials[best], change[best], _change(change[best]), below=True)
    if check:
        side, gain = chart.panels[1], -check["gain"]
        clear = check["low"] > 0 or check["high"] < 0
        dots(chart, side, [0], [gain], colours.expected, low=[-check["high"]], high=[-check["low"]],
             strong=[clear], marker="D", size=DOT)  # fmt: skip
        mark(chart, side, 0, across=True)
        number_axis(side, "y", percent=True)
        side.tick_params(labelleft=False)
        side.set_xlim(-1, 1)
        side.xaxis.set_major_locator(FixedLocator([]))
        side.set_xlabel("Second\ncheck" if options.is_narrow else "Second check")
        callout(chart, side, 0, min(gain, -check["high"]), _change(gain), below=True)
        chart.tip(side, 0, gain, [
            "Second check of the best trial", _change(gain),
            f"95% range {_change(-check['high'])} to {_change(-check['low'])}",
        ])  # fmt: skip
    panel.set_ylim(low, high)
    return chart


def _change(value: float) -> str:
    return signed(percent(value, 1)) if abs(value) >= 0.0005 else "0.0%"


def _step(count: int) -> int:
    return next(step for step in (1, 5, 10, 20, 50, 100, 500, 10**9) if count / step <= 10)


def _settings(row: dict[str, Any]) -> list[str]:
    left_out = ("trial", "deviance", "change")
    return [f"{name} {number(value)}" for name, value in row.items() if name not in left_out]
