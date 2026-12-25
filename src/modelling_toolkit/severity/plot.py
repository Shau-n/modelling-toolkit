"""Charts of claim sizes: the fitted curve, its checks, and what limits cost."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import log_axis, name_bands, number_axis, ratio_limits
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    DASHES,
    area_look,
    band,
    dot_look,
    dots,
    exposure_below,
    key,
    label_ends,
    line,
    line_look,
    shade,
)
from modelling_toolkit.charts.marks import mark as reference
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import BODY, LINE, MUTED
from modelling_toolkit.charts.words import find_misses, number, percent, shorten

if TYPE_CHECKING:
    from modelling_toolkit.severity.fit import Severity

_HEIGHT = 5.2  # inches
_POINTS = 200
_FURTHER = 10  # draw the curve to amounts ten times rarer than the largest claim
_SHADE = 0.18
_ENOUGH = 10  # claims beyond an amount, below which it rests on the shape of the tail
_RARE = (100, 200, 1000, 10_000)
_UNLIMITED = "Unlimited"
_BESIDE, _MOST_BESIDE = 0.012, 0.03  # share of the width that sets deductibles apart


def _source(meta: dict[str, Any]) -> str:
    return f"Data: {meta['name']}, {meta['n_claims']:,} claims"


# --- How often a claim is above each amount -------------------------------------------------------


@draws
def plot_severity(severity: Severity, *, options: Options) -> Chart:
    """Both scales are logs, so that large claims show and a heavy tail is a straight line."""
    meta = severity.meta
    seen = severity.compare_amounts(80)  # spread evenly, so that a large file stays quick to draw
    rarest = 1 / (meta["n_claims"] * _FURTHER)
    # The smallest 1% of claims would stretch the chart and say little about cost.
    low = max(severity.quantile(0.01), float(severity.observed["amount"].min()))
    largest = float(severity.observed["amount"].max())
    furthest = max(severity.quantile(1 - rarest), largest * 1.05)
    amounts = np.unique(np.append(np.geomspace(low, furthest, _POINTS), largest))
    fitted = np.array([severity.share_above(amount) for amount in amounts])
    bottom, top = severity.range_above(amounts)
    seen = seen.filter(pl.col("actual") >= low)

    target = options.name(meta["target"])
    chart = Chart(
        options,
        title=_severity_title(severity, target),
        subtitle="Share of claims above each amount. Both scales are logs. The shaded range is "
        "95%, for the fit only",
        source=_source(meta),
        reads="A falling curve with a shaded range, over dots for the claims in the data. The "
        f"largest is {number(largest)}, and the curve is dashed beyond it",
        table=pl.DataFrame({"amount": amounts, "share_above": fitted, "low": bottom, "high": top}),
        height=_HEIGHT,
    )
    panel, colours = chart.panels[0], chart.palette
    within, beyond = amounts <= largest, amounts >= largest
    band(chart, panel, amounts, np.maximum(bottom, rarest / 10), top, colours.expected,
         strength=_SHADE)  # fmt: skip
    line(chart, panel, amounts[within], fitted[within], colours.expected)
    line(chart, panel, amounts[beyond], fitted[beyond], colours.expected, dashed=True)
    dots(chart, panel, seen["actual"], seen["share_above"], colours.actual, size=5)
    log_axis(panel, "x", low, amounts[-1])
    log_axis(panel, "y", rarest, 1.5, one_in=True)
    shade(chart, panel, largest, amounts[-1])
    if meta["large_from"] is not None:
        reference(chart, panel, meta["large_from"], f"Large, above {number(meta['large_from'])}")
    key(chart, panel, [("Claims", dot_look(colours.actual)),
                       ("Fitted", line_look(colours.expected)),
                       ("Beyond the data", line_look(colours.expected, dashed=True)),
                       ("95% range", area_look(colours.expected, _SHADE))])  # fmt: skip
    for amount, share in seen.select("actual", "share_above").iter_rows():
        curve = max(severity.share_above(amount), 1e-300)
        chart.tip(
            panel, amount, share, [f"Above {number(amount)}",
            f"Claims in the data: 1 in {number(1 / share)}", f"Fitted: 1 in {number(1 / curve)}"],
        )  # fmt: skip
    panel.set_xlabel(shorten(target))
    panel.set_ylabel("Share of claims above")
    return chart


def _severity_title(severity: Severity, target: str) -> str:
    """The rarest amount that enough claims are above, so not one that the tail's shape decides."""
    rows = severity.large_claims(_RARE).filter(pl.col("claims_above") >= _ENOUGH)
    if rows.is_empty():
        return f"How often {target} is above each amount"
    row = rows.row(-1, named=True)
    ends = f"{number(row['low'])} to {number(row['high'])}"
    return f"1 claim in {row['one_in']:,.0f} is above {number(row['amount'])} (95% range {ends})"


# --- Whether the curve fits -----------------------------------------------------------------------


@draws
def plot_fit(table: pl.DataFrame, meta: dict[str, Any], *, options: Options) -> Chart:
    """Actual amounts against fitted ones for the same share of claims, both on log scales."""
    actual, fitted, low, high = (table[n].to_numpy() for n in ("actual", "fitted", "low", "high"))
    outside = (actual < low) | (actual > high)
    title = _fit_title(options.name(meta["target"]), table)
    subtitle = (
        "Each dot is a claim, against the amount that the curve gives for the same share. "
        "The shaded range is where 95% should fall if the curve is right. By chance alone, about 1 "
        "in 20 would not"
    )
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=_source(meta),
        reads=f"{table.height} dots along a line of perfect agreement, {outside.sum()} of them "
        "outside a shaded range",
        table=table,
        height=_HEIGHT,
    )
    panel, colours = chart.panels[0], chart.palette
    ends = min(actual.min(), fitted.min()), max(actual.max(), fitted.max())
    space = (ends[1] / ends[0]) ** 0.03
    limits = ends[0] / space, ends[1] * space
    band(chart, panel, fitted, low, high, colours.expected, strength=_SHADE)
    panel.plot(limits, limits, color=colours.expected, linewidth=LINE * 0.7, zorder=2.5)
    dots(chart, panel, fitted, actual, colours.actual, size=6)
    log_axis(panel, "x", *limits)
    log_axis(panel, "y", *limits)
    if meta["large_from"] is not None and limits[0] < meta["large_from"] < limits[1]:
        reference(chart, panel, meta["large_from"], f"Large, above {number(meta['large_from'])}")
    key(chart, panel, [("Claims", dot_look(colours.actual)),
                       ("Perfect fit", line_look(colours.expected)),
                       ("95% range", area_look(colours.expected, _SHADE))])  # fmt: skip
    panel.set_xlabel("Fitted amount")
    panel.set_ylabel("Actual amount")
    for row in table.iter_rows(named=True):
        chart.tip(panel, row["fitted"], row["actual"], [
            f"Actual {number(row['actual'])}", f"Fitted {number(row['fitted'])}",
            f"Expected range {number(row['low'])} to {number(row['high'])}",
            f"About {_one_in(row['share_above'])} claims are above",
        ])  # fmt: skip
    return chart


def _one_in(share: float) -> str:
    return f"1 in {number(1 / share, 2)}" if share < 0.1 else f"{percent(share)} of"


def _fit_title(target: str, table: pl.DataFrame) -> str:
    """Names the gap that costs the most, of those that chance does not easily explain."""
    actual, fitted, low, high = (table[n].to_numpy() for n in ("actual", "fitted", "low", "high"))
    ratio = actual / fitted
    clear = find_misses(ratio, actual / high, actual / low).clear
    if not clear:
        return f"Actual against fitted {target}: no clear miss"
    # Each point stands for the claims up to half way to its neighbours.
    ends = np.concatenate([[1], table["share_above"].to_numpy(), [0]])
    cost = np.abs(actual - fitted) * (ends[:-2] - ends[2:])
    worst = max(clear, key=lambda i: cost[i])
    gap = fitted[worst] / actual[worst] - 1
    size = percent(abs(gap)) if abs(gap) >= 0.01 else "under 1%"
    side = "high" if gap > 0 else "low"
    return (
        f"The curve is {size} too {side} for claims of about {_round(actual[worst])}, "
        "its costliest miss"
    )


def _round(amount: float) -> str:
    return number(amount, 2) if amount >= 1e4 else number(float(f"{amount:.2g}"))


# --- What a higher limit costs --------------------------------------------------------------------


@draws
def plot_factors(
    table: pl.DataFrame, meta: dict[str, Any], base: tuple[float, float | None], *, options: Options
) -> Chart:
    """A line for each deductible, over limits on a log scale with unlimited cover set apart."""
    table = table.unique(["deductible", "limit"], maintain_order=True)
    limits = table["limit"].drop_nulls().unique().sort().to_list()
    unlimited = table["limit"].null_count() > 0
    deductibles = table["deductible"].unique().sort().to_list()
    logs = np.log10(limits) if limits else np.zeros(0)
    span = logs[-1] - logs[0] if len(logs) > 1 else 0.5
    apart = (logs[-1] if len(logs) else 0) + 0.16 * span
    places = dict(zip(limits, logs, strict=True)) | ({None: apart} if unlimited else {})

    title = _factors_title(table, base)
    has_large = (table["claims_above"] >= _ENOUGH).to_numpy()
    infinite = int(np.isinf(table["factor"].to_numpy()).sum())
    first = "no limit" if base[1] is None else f"a limit of {number(base[1])}"
    under = f" and a deductible of {number(base[0])}" if base[0] or len(deductibles) > 1 else ""
    subtitle = (
        f"Cost for each loss relative to {first}{under}. Bars are 95% ranges for the fit only"
    )
    if not has_large.all():
        subtitle += f", pale where fewer than {_ENOUGH} claims in the data are larger"
    if infinite:
        subtitle += ". Unlimited cover is left out, because the average claim is infinite"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=_source(meta),
        reads=f"A line of cost factors over {len(places)} limits for each of {len(deductibles)} "
        "deductibles",
        table=table,
        height=_HEIGHT,
        groups=[number(d) for d in deductibles],
    )
    panel = chart.panels[0]
    colours = [chart.palette.expected]
    if len(deductibles) > 1:
        colours = chart.palette.shades(len(deductibles))
    ends = []
    middle = (len(deductibles) - 1) / 2
    beside = span * min(_BESIDE, _MOST_BESIDE / max(2 * middle, 1))
    for i, (deductible, colour) in enumerate(zip(deductibles, colours, strict=True)):
        rows = table.filter(pl.col("deductible") == deductible).sort("limit", nulls_last=True)
        rows = rows.filter(pl.col("factor").is_finite())
        if rows.is_empty():
            continue
        name = number(deductible)
        colour = chart.colour(name, colour)
        # Side by side, so that ranges for the same limit do not hide each other.
        x = np.array([places[limit] for limit in rows["limit"]]) + beside * (i - middle)
        factor = rows["factor"].to_numpy()
        joined = np.array([limit is not None for limit in rows["limit"]])
        if joined.any():
            line(chart, panel, x[joined], factor[joined], colour, lone=False)
        if joined.any() and not joined.all():
            panel.plot(x[-2:], factor[-2:], color=colour, linewidth=1.2, linestyle=DASHES, zorder=3)
        dots(chart, panel, x, factor, colour, low=rows["low"],
             high=np.minimum(rows["high"].to_numpy(), 1e300),
             strong=rows["claims_above"] >= _ENOUGH)  # fmt: skip
        ends.append((x[-1], factor[-1], name, colour))
        for place, row in zip(x, rows.iter_rows(named=True), strict=True):
            _factor_tip(chart, panel, place, row)
    usable = table.filter(pl.col("factor").is_finite())
    around = [usable[n].to_numpy() for n in ("factor", "low", "high")]
    furthest = np.exp(np.abs(np.log(np.where(around[0] > 0, around[0], 1))).max(initial=0))
    log_axis(panel, "y", *ratio_limits(*around, most=max(20, 1.5 * furthest)), ratio=True)
    reference(chart, panel, 1, across=True)
    if len(deductibles) > 1:
        label_ends(chart, panel, ends)
        _head_labels(chart, panel, "Deductible")
    names = [*map(number, limits), *([_UNLIMITED] if unlimited else [])]
    at = [*logs, *([apart] if unlimited else [])]
    name_bands(chart, panel, at, names, "Limit, log scale" if len(limits) > 1 else "Limit")
    panel.set_xlim(at[0] - 0.05 * span, at[-1] + 0.05 * span)
    panel.set_ylabel("Cost relative to the base")
    return chart


def _factor_tip(chart: Chart, panel, place: float, row: dict[str, Any]) -> None:
    limit = "Unlimited" if row["limit"] is None else f"Limit {number(row['limit'])}"
    lines = [f"{limit}, deductible {number(row['deductible'])}", f"Factor {row['factor']:.3f}"]
    if row["low"] != row["high"]:
        lines[1] += f" (95% range {row['low']:.3f} to {number(row['high'], 4)})"
    lines += [f"Average payment {number(row['mean_payment'])}",
              f"{row['claims_above']:,} claims in the data are larger"]  # fmt: skip
    chart.tip(panel, place, row["factor"], lines)


def _head_labels(chart: Chart, panel, text: str) -> None:
    """A heading over the names at the ends of the lines."""
    panel.annotate(
        text, (1, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
        ha="right", va="bottom", fontsize=BODY, color=MUTED, annotation_clip=False,
    )  # fmt: skip


def _factors_title(table: pl.DataFrame, base: tuple[float, float | None]) -> str:
    """The highest limit that enough claims are above, against the base."""
    deductible, limit = base
    if limit is not None:
        rows = table.filter(
            pl.col("deductible") == deductible, pl.col("limit") > limit,
            pl.col("claims_above") >= _ENOUGH, pl.col("low") > 1,
        ).sort("limit")  # fmt: skip
        if rows.height:
            row = rows.row(-1, named=True)
            ends = " to ".join(percent(row[end] - 1) for end in ("low", "high"))
            return (
                f"A limit of {number(row['limit'])} costs {percent(row['factor'] - 1)} more than "
                f"one of {number(limit)} (95% range {ends})"
            )
    return "What each limit costs, relative to the base"


# --- Where large claims should start --------------------------------------------------------------


@draws
def plot_large_from(table: pl.DataFrame, meta: dict[str, Any], *, options: Options) -> Chart:
    """The tail's shape by where it starts, above the number of claims that it is fitted to."""
    start = table["large_from"].to_numpy()
    title = _start_title(table)
    subtitle = (
        "Tail shape, which is higher for a heavier tail. A good start is the lowest from which it "
        "stays level. Bars are 95% ranges, which overlap because they share claims"
    )
    if not table["chosen"].any():
        subtitle += ". This fit has one curve throughout"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=_source(meta),
        reads=f"One dot with a range for each of {table.height} places where large claims could "
        "start, above bars of the claims in the tail",
        table=table,
        height=_HEIGHT,
        rows=2,
        heights=[3.4, 1],
        share_x=True,
    )
    top, bottom = chart.panels
    x = np.arange(table.height, dtype=float)
    chosen = table["chosen"].to_numpy()
    colours = [chart.palette.expected if c else chart.palette.actual for c in chosen]
    if (table["low"] < 0).any():
        reference(chart, top, 0, across=True)
    if table["high"].max() >= 1:
        reference(chart, top, 1, "Infinite average from 1", across=True, dashed=True)
    for place in x[chosen]:
        reference(chart, top, place, f"In use, {number(start[chosen][0])}", dashed=True)
    dots(chart, top, x, table["shape"], colours, low=table["low"], high=table["high"])
    number_axis(top)
    top.set_ylabel("Tail shape")
    exposure_below(chart, bottom, x, table["claims_above"], "Large claims")
    name_bands(chart, bottom, x, [number(amount) for amount in start])
    label = f"Large claims start above this {shorten(options.name(meta['target']))}"
    bottom.set_xlabel(chart.wrap(label, 0.72 * options.width))
    for place, row in zip(x, table.iter_rows(named=True), strict=True):
        lines = [f"Large claims above {number(row['large_from'])}",
                 f"Tail shape {row['shape']:.2f} (95% range {row['low']:.2f} to {row['high']:.2f})",
                 f"{row['claims_above']:,} large claims"]  # fmt: skip
        chart.tip(top, place, row["shape"], [*lines, "In use"] if row["chosen"] else lines)
    return chart


def _start_title(table: pl.DataFrame) -> str:
    """Names a higher start only if its tail clearly differs from the one in use."""
    if not table["chosen"].any():
        return "Tail shape, by where large claims start"
    higher = table.drop_nulls("change")
    if higher.is_empty():
        return "Tail shape, by where large claims start: none higher to compare"
    clear = find_misses(*higher.select("change", "change_low", "change_high"), none=0).clear
    if not clear:
        return "No higher start gives a clearly different tail from the one in use"
    row = higher.row(clear[0], named=True)
    heavier = "heavier" if row["change"] > 0 else "lighter"
    return f"The tail is clearly {heavier} if it starts at {number(row['large_from'])}"
