"""Charts of ruin: the chance for each capital, imagined futures, and what reinsurance buys."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import log_axis, number_axis
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    band,
    dots,
    key,
    label_ends,
    line,
    line_look,
    mark,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import INK, RULE, SMALL
from modelling_toolkit.charts.words import number, percent

if TYPE_CHECKING:
    from modelling_toolkit.ruin.estimate import Ruin

_LEAST = 1e-4  # the smallest chance worth drawing: 1 in 10,000
_SHADE = 0.15
_FAINT = 0.35
_WIDEST = 2.5  # times the largest capital, where a range is cut off


def _source(ruin: Ruin) -> str:
    meta = ruin.severity.meta
    return (
        f"Claim sizes: {meta['name']}, {meta['n_claims']:,} claims. "
        f"{number(ruin.claims_per_year)} claims a year, loading {percent(ruin.loading, 1)}"
    )


def _horizon(years: float | None) -> str:
    return "Ever" if years is None else f"{years:g} year{'' if years == 1 else 's'}"


def _within(years: float | None) -> str:
    return "ever" if years is None else f"within {_horizon(years)}"


def _one_in(chance: float) -> str:
    if chance >= 0.1:
        return percent(chance)
    return f"1 in {number(float(f'{1 / chance:.2g}'))}" if chance > 0 else "0"


# --- The chance for each capital ------------------------------------------------------------------


@draws
def plot_ruin(ruin: Ruin, table: pl.DataFrame, *, options: Options) -> Chart:
    """The chance is on a log scale, so that 1 in 10 and 1 in 1,000 can both be read."""
    from modelling_toolkit.ruin.estimate import CHANCE

    names = [_horizon(years) for years in ruin.years]
    row = ruin._main[0]
    title = f"Chance of ruin {_within(ruin.years[0])}, by capital"
    if np.isfinite(row["capital"]):
        title = (
            f"{number(row['capital'])} of capital leaves a 1 in {1 / CHANCE:.0f} chance of ruin "
            f"{_within(row['years'])}"
        )
        if np.isfinite(row["high"]):
            title += f" (95% range {number(row['low'])} to {number(row['high'])})"
    checked = " at the end of a year" if ruin.check == "yearly" else ""
    chart = Chart(
        options,
        title=title,
        subtitle=f"Chance that claims use up the capital and premiums{checked}, on a log scale"
        f". The shaded range is 95% for {names[0].lower()}, and covers the claim size curve only",
        source=_source(ruin),
        reads=f"{len(names)} falling lines, one for each number of years",
        table=table,
        groups=names,
    )
    panel = chart.panels[0]
    shades = chart.palette.shades(len(names)) if len(names) > 1 else [chart.palette.actual]
    ends = []
    for years, name, shade in zip(ruin.years, names, shades, strict=True):
        rows = table.filter(pl.col("years").eq_missing(pl.lit(years, dtype=pl.Float64)))
        colour = chart.colour(name, shade)
        x, y, low, high = (rows[n].to_numpy() for n in ("capital", "chance", "low", "high"))
        if name == names[0]:
            band(chart, panel, x, np.maximum(low, _LEAST / 10), np.maximum(high, _LEAST / 10),
                 colour, strength=_SHADE)  # fmt: skip
        shown = y >= _LEAST
        line(chart, panel, x[shown], y[shown], colour)
        if shown.any():
            ends.append((x[shown][-1], y[shown][-1], name, colour))
        for i in np.flatnonzero(shown)[::3]:
            chart.tip(panel, x[i], y[i], [
                name, f"Capital {number(x[i])}", f"Chance of ruin {_one_in(y[i])}",
                f"95% range {_one_in(low[i])} to {_one_in(high[i])}",
            ])  # fmt: skip
    mark(chart, panel, CHANCE, f"1 in {1 / CHANCE:.0f}", across=True, dashed=True)
    least = max(min(table["chance"].min(), CHANCE / 2), _LEAST)
    log_axis(panel, "y", least, 1, one_in=True)
    panel.set_xlim(0, table["capital"].max())
    number_axis(panel, "x")
    panel.grid(False, axis="x")
    if len(names) > 1:
        label_ends(chart, panel, ends)
    panel.set_xlabel("Capital at the start")
    panel.set_ylabel("Chance of ruin")
    return chart


# --- Imagined futures -----------------------------------------------------------------------------


@draws
def plot_paths(
    ruin: Ruin, times: np.ndarray, surplus: np.ndarray, exact: float, *, options: Options
) -> Chart:
    """A line for each future, which stops where the money runs out."""
    lost = surplus < 0
    ruined = lost.any(axis=1)
    first = np.where(ruined, lost.argmax(axis=1), len(times))
    drawn = np.where(np.arange(len(times)) > first[:, None], np.nan, surplus)
    count, capital = len(surplus), surplus[0, 0]
    years = _within(float(times[-1]))
    lost_words = "None of them ends" if not ruined.any() else f"{ruined.sum()} of them end"
    title = f"With {number(capital)} of capital, the chance of ruin {years} is {_one_in(exact)}"
    checked = ", checked at the end of each year" if ruin.check == "yearly" else ""
    chart = Chart(
        options,
        title=title,
        subtitle=f"Money left in {count} equally likely futures{checked}. {lost_words} in ruin",
        source=_source(ruin),
        reads=f"{count} jagged lines from the same start, {ruined.sum()} of which fall below zero",
        table=pl.DataFrame({
            "future": np.repeat(np.arange(1, count + 1), len(times)),
            "years": np.tile(times, count), "surplus": drawn.ravel(),
        }).with_columns(pl.col("surplus").fill_nan(None)),
    )  # fmt: skip
    panel, colours = chart.panels[0], chart.palette
    for path in drawn[~ruined]:
        panel.plot(times, path, color=colours.actual, linewidth=0.7, alpha=_FAINT, zorder=2)
    for path in drawn[ruined]:
        panel.plot(times, path, color=colours.expected, linewidth=1.4, zorder=3)
    mark(chart, panel, 0, across=True)
    ends = first[ruined]
    # One huge claim would otherwise flatten every other line.
    floor = -0.15 * max(np.nanquantile(drawn, 0.99), capital)
    if ruined.any():
        low = np.maximum(surplus[ruined, ends], floor)
        dots(chart, panel, times[ends], low, colours.expected, size=5)
        for x, y, i in zip(times[ends], low, np.flatnonzero(ruined), strict=True):
            chart.tip(panel, x, y, [
                f"Ruin after {number(x)} years", f"Short by {number(-surplus[i, first[i]])}",
            ])  # fmt: skip
        panel.set_ylim(bottom=floor * 1.1)
    if ruined.any():
        key(chart, panel, [("Money left", line_look(colours.actual)),
                           ("Ends in ruin", line_look(colours.expected))])  # fmt: skip
    panel.set_xlim(0, times[-1])
    number_axis(panel, "y")
    number_axis(panel, "x")
    panel.grid(False, axis="x")
    panel.set_xlabel("Years")
    panel.set_ylabel("Money left")
    return chart


# --- What reinsurance buys ------------------------------------------------------------------------


@draws
def plot_retentions(
    ruin: Ruin, table: pl.DataFrame, chance: float, years: float | None, *, options: Options
) -> Chart:
    """Capital across and profit up, so the best choices are towards the top left."""
    shown = table.filter(pl.col("capital").is_finite()).sort(
        "retention", descending=True, nulls_last=False
    )
    if shown.is_empty():
        raise ValueError("Reinsurance takes the whole premium at each retention. Try higher ones.")
    names = [
        "No reinsurance" if value is None else f"Keep {number(value)}"
        for value in shown["retention"]
    ]
    title = f"Capital and profit for {len(names)} retentions"
    if len(names) > 1:
        least = int(shown["capital"].arg_min())
        title = f"{names[least]} needs the least capital, {number(shown['capital'][least])}"
        if least:
            title += f" against {number(shown['capital'][0])} for {_lower(names[0])}"
    chart = Chart(
        options,
        title=title,
        subtitle=f"Capital for a {_one_in(chance)} chance of ruin {_within(years)}, against the "
        "average profit left after reinsurance. Up and to the left is better. Bars are 95% ranges, "
        "for the claim size curve only",
        source=_source(ruin),
        reads=f"{len(names)} joined dots, one for each retention",
        table=table,
    )
    panel, colour = chart.panels[0], chart.palette.actual
    x, y, low, high = (shown[n].to_numpy() for n in ("capital", "expected_profit", "low", "high"))
    right = min(1.2 * high.max(), _WIDEST * x.max())
    panel.plot(x, y, color=RULE, linewidth=1.2, zorder=2)
    dots(chart, panel, x, y, colour, low=low, high=np.minimum(high, right), across=True)
    for i, name in enumerate(names):
        panel.annotate(
            name, (min(high[i], right), y[i]), xytext=(5, 0) if high[i] < right else (-5, 8),
            textcoords="offset points", ha="left" if high[i] < right else "right", va="center",
            fontsize=SMALL, color=INK, zorder=6,
        )  # fmt: skip
        chart.tip(panel, x[i], y[i], [
            name, f"Capital {number(x[i])}", f"95% range {number(low[i])} to {number(high[i])}",
            f"Profit {number(y[i])} a year",
        ])  # fmt: skip
    number_axis(panel, "y")
    number_axis(panel, "x")
    panel.set_xlim(0, right)
    room = 0.15 * max(np.ptp(y), 0.1 * np.abs(y).max())
    panel.set_ylim(y.min() - room, y.max() + room)
    if y.min() < 0 < y.max():
        mark(chart, panel, 0, across=True)
    panel.set_xlabel("Capital needed")
    panel.set_ylabel("Average profit a year")
    return chart


def _lower(name: str) -> str:
    return name[0].lower() + name[1:]
