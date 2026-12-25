"""Scales, tick labels and gridlines, shared by every chart."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.ticker import (
    FixedFormatter,
    FixedLocator,
    Formatter,
    FuncFormatter,
    MaxNLocator,
    NullLocator,
)

from modelling_toolkit.charts.style import BODY, GRID, MUTED, SMALL
from modelling_toolkit.charts.words import _UNITS, MISSING, number, shorten, sign

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.charts.chart import Chart

_APART = 0.6  # extra space before "(missing)", in bands
_GAP = 0.08  # least space between two labels, in inches
_PAD = 5  # points between an axis and its labels, as in style.py
_MOST_LINES = 3
_LONGEST_ROW = 2.6  # inches for the names of rows, before they wrap


class Numbers(Formatter):
    """Tick labels in one unit and with the same decimals, such as 0, 5k, 10k and 15k."""

    def __init__(self, suffix: str = "", times: float = 1) -> None:
        self.suffix, self.times = suffix, times
        self.ticks: Sequence[float] = []

    def format_ticks(self, values: Sequence[float]) -> list[str]:
        self.ticks = values
        return [self(value) for value in values]

    def __call__(self, value: float, position: int | None = None) -> str:
        ticks = np.asarray(self.ticks if len(self.ticks) else [value], dtype=float) * self.times
        value *= self.times
        if abs(value) < 1e-12 * max(1e-300, np.abs(ticks).max()) or value == 0:
            return f"0{self.suffix}"
        largest = np.abs(ticks).max()
        unit, letter = next(((u, s) for u, s in _UNITS if largest >= max(u, 1e4)), (1, ""))
        steps = np.diff(np.unique(ticks / unit))
        places = 0
        while places < 10 and len(steps) and not _whole(ticks / unit * 10**places, steps.min()):
            places += 1
        return f"{sign(value)}{abs(value) / unit:,.{places}f}{letter}{self.suffix}"


def _whole(values: np.ndarray, step: float) -> bool:
    return bool(np.allclose(values, np.round(values), rtol=0, atol=1e-6 * max(1, abs(step))))


def number_axis(
    panel: Axes, axis: str = "y", *, percent: bool = False, zero: bool = False, ticks: int = 6,
    whole: bool = False,
) -> None:  # fmt: skip
    """Pale gridlines across an axis of amounts, and tick labels in the one number format.

    ``zero`` starts the axis at zero, which rates and bars need if nothing is negative. Leave it
    out for ratios and gaps.
    """
    scale = panel.xaxis if axis == "x" else panel.yaxis
    scale.set_major_locator(MaxNLocator(ticks, steps=[1, 2, 5, 10], integer=whole))
    scale.set_major_formatter(Numbers("%", 100) if percent else Numbers())
    panel.grid(True, axis=axis, color=GRID)
    if zero:
        (panel.set_xlim if axis == "x" else panel.set_ylim)(0)


def log_axis(
    panel: Axes, axis: str, low: float, high: float, *, ratio: bool = False, one_in: bool = False
) -> None:
    """A log scale from ``low`` to ``high``, labelled at round numbers.

    ``ratio`` is for factors, so that 0.5 and 2 are equally far from 1. ``one_in`` labels shares as
    "1 in 100".
    """
    if not 0 < low < high < np.inf:
        raise ValueError(f"A log scale needs limits above zero, not {low} and {high}.")
    ticks = _ratio_ticks(low, high) if ratio else _log_ticks(low, high)
    if one_in:
        ticks = [1 / tick for tick in _log_ticks(1 / high, 1 / low)]
    scale = panel.xaxis if axis == "x" else panel.yaxis
    (panel.set_xscale if axis == "x" else panel.set_yscale)("log")
    (panel.set_xlim if axis == "x" else panel.set_ylim)(low, high)
    scale.set_major_locator(FixedLocator(ticks))
    scale.set_minor_locator(NullLocator())
    show = (lambda v, _: f"1 in {number(1 / v)}") if one_in else (lambda v, _: number(v))
    scale.set_major_formatter(FuncFormatter(show))
    panel.grid(True, axis=axis, color=GRID)


def time_axis(panel: Axes, times: Any) -> None:
    """Dates, or whole periods such as 2024, along the bottom in as few words as they need."""
    first = next(iter(times), None)
    if isinstance(first, str):
        return
    if not isinstance(first, dt.date):
        panel.xaxis.set_major_locator(MaxNLocator(8, integer=True))
        panel.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        return
    locator = AutoDateLocator(minticks=3, maxticks=9)
    panel.xaxis.set_major_locator(locator)
    panel.xaxis.set_major_formatter(ConciseDateFormatter(
        locator, formats=["%Y", "%b", "%d %b", "%H:%M", "%H:%M", "%S.%f"],
        zero_formats=["", "%Y", "%b", "%d %b", "%H:%M", "%H:%M"], show_offset=False,
    ))  # fmt: skip


def fit_ticks(chart: Chart, panel: Axes) -> None:
    """Show fewer numbers or dates along the bottom until none of them touch."""
    axis = panel.xaxis
    locator = axis.get_major_locator()
    if isinstance(axis.get_major_formatter(), FixedFormatter) or not axis.get_visible():
        return  # names, which name_bands has fitted
    width = panel.get_window_extent().width / panel.figure.dpi

    def crowded() -> bool:
        low, high = sorted(panel.get_xlim())
        ticks = [tick for tick in axis.get_majorticklocs() if low <= tick <= high]
        names = axis.get_major_formatter().format_ticks(ticks)
        ends = panel.transAxes.inverted().transform(
            panel.transData.transform([(tick, panel.get_ylim()[0]) for tick in ticks] or [(0, 1)])
        )[:, 0]  # fmt: skip
        return not _fits(chart, ends[: len(names)] * width, names)

    if isinstance(locator, FixedLocator):
        ticks = np.asarray(locator.locs, dtype=float)
        while len(ticks) > 2 and crowded():
            # Keep "no difference" on a scale of ratios.
            first = int(np.flatnonzero(ticks == 1)[0]) % 2 if (ticks == 1).any() else 0
            ticks = ticks[first::2]
            axis.set_major_locator(FixedLocator(ticks))
    elif isinstance(locator, MaxNLocator):
        for ticks in (5, 4, 3, 2):
            if not crowded():
                return
            locator.set_params(nbins=ticks)
    elif isinstance(locator, AutoDateLocator):
        for ticks in (8, 7, 6, 5, 4, 3):
            if not crowded():
                return
            locator.minticks = 2
            locator.maxticks = dict.fromkeys(locator.maxticks, ticks)


def clear_corner(chart: Chart, panel: Axes) -> None:
    """Lower the labels along the bottom if the first would touch the lowest one at the side."""
    boxes = []
    for axis, limits in ((panel.xaxis, panel.get_xlim()), (panel.yaxis, panel.get_ylim())):
        low, high = sorted(limits)
        boxes.append([
            tick.label1.get_window_extent() for tick in axis.get_major_ticks()
            if low <= tick.get_loc() <= high and tick.label1.get_visible()
            and tick.label1.get_text()
        ])  # fmt: skip
    into = [min(one.y1, two.y1) - max(one.y0, two.y0) for one in boxes[0] for two in boxes[1]
            if one.x0 < two.x1 and two.x0 < one.x1]  # fmt: skip
    if into and max(into) > 0:
        pad = panel.xaxis.get_tick_params()
        extra = max(into) * 72 / panel.figure.dpi + 1
        panel.tick_params(axis="x", pad=pad.get("pad", _PAD) + extra)


def ratio_limits(*values: Any, least: float = 1.25, most: float = 20) -> tuple[float, float]:
    """Limits for a log scale of ratios that hold these values, and 1, with some space.

    A range that runs to zero or beyond ``most`` times is cut at the edge, so that one thin group
    does not flatten the rest.
    """
    every = np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in values])
    every = np.abs(np.log(every[np.isfinite(every) & (every > 0)]))
    furthest = min(max(every.max(initial=0), np.log(least)), np.log(most))
    logs = np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in values])
    logs = np.log(np.clip(logs[np.isfinite(logs)], np.exp(-furthest), np.exp(furthest)))
    low, high = min(logs.min(initial=0), -np.log(least)), max(logs.max(initial=0), np.log(least))
    space = 0.06 * (high - low)
    return float(np.exp(low - space)), float(np.exp(high + space))


def _ratio_ticks(low: float, high: float) -> list[float]:
    wide = np.log(high / low)
    if wide > np.log(60):
        steps = [1, 10]
    elif wide > np.log(6):
        steps = [1, 2, 5, 10]
    elif wide > np.log(2.2):
        steps = [1, 1.25, 1.5, 2, 3, 4, 5, 6, 8, 10]
    else:
        steps = [1, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    ticks = {float(f"{s * 10.0**p:.6g}") for p in range(-6, 7) for s in steps}
    return sorted(tick for tick in ticks if low <= tick <= high)


def _log_ticks(low: float, high: float) -> list[float]:
    decades = np.log10(high / low)
    steps = [1] if decades > 2.5 else [1, 3] if decades > 1.2 else [1, 2, 5]
    every = max(1, int(np.ceil(decades / 9)))
    powers = range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high))) + 1)
    ticks = [s * 10.0**p for p in powers if p % every == 0 for s in steps]
    return [tick for tick in ticks if low <= tick <= high]


def band_positions(names: Sequence[Any]) -> np.ndarray:
    """Where to put each band, with "(missing)" set apart from the rest."""
    places = np.arange(len(names), dtype=float)
    for i, name in enumerate(names):
        if name == MISSING and len(names) > 1:
            places[i:] += _APART
            if i + 1 < len(names):
                places[i + 1 :] += _APART
    return places


def name_bands(
    chart: Chart, panel: Axes, places: Sequence[float], names: Sequence[Any], label: str = "",
    *, ordered: bool = True,
) -> None:  # fmt: skip
    """Name bands along the bottom, without tilting or overlapping.

    Names that do not fit go onto two or three lines. If they still do not fit, only some are
    shown, which reads well because the bands are in order. Use rows for groups instead. If that is
    not possible, as in a heatmap, ``ordered=False`` stands the names upright and shows them all.
    """
    places = np.asarray(places, dtype=float)
    names = [shorten(chart.name(name)) for name in names]
    if label:
        panel.set_xlabel(label)
    _set_names(panel, places, names)

    def fit() -> None:
        width = panel.get_window_extent().width / chart.panels[0].figure.dpi
        left, right = panel.get_xlim()
        at = (places - left) / (right - left) * width
        for lines in range(1, _MOST_LINES + 1):
            folded = [_fold(name, lines) for name in names]
            if _fits(chart, at, folded):
                _set_names(panel, places, folded)
                return
        if not ordered:
            _set_names(panel, places, [shorten(name, 24) for name in names], rotation=90)
            return
        for every in range(2, len(names) + 1):
            for lines in (1, 2):
                kept = _every(names, every)
                folded = [_fold(names[i], lines) for i in kept]
                if _fits(chart, at[kept], folded):
                    _set_names(panel, places[kept], folded)
                    return

    chart.before_layout(fit)


def _set_names(panel: Axes, places: np.ndarray, names: list[str], **look: Any) -> None:
    panel.set_xticks(places, names, **look)
    # set_xticks uses a formatter of another type, which fit_ticks would take for numbers.
    panel.xaxis.set_major_formatter(FixedFormatter(names))


def _every(names: list[str], every: int) -> list[int]:
    """Every so many, always with "(missing)", and without a neighbour that would touch it."""
    kept = list(range(0, len(names), every))
    if names and names[-1] == MISSING and kept[-1] != len(names) - 1:
        kept = [i for i in kept if i < len(names) - every / 2] + [len(names) - 1]
    return kept


def _fits(chart: Chart, places: np.ndarray, names: list[str]) -> bool:
    halves = [max(chart.text_width(part) for part in n.split("\n")) / 2 for n in names]
    ends = zip(places[:-1], places[1:], halves[:-1], halves[1:], strict=True)
    return all(right - left >= one + two + _GAP for left, right, one, two in ends)


def _fold(name: str, lines: int) -> str:
    """Split a name into lines of about the same length, at its spaces."""
    words = name.split()
    if lines == 1 or len(words) < 2:
        return name
    if lines == 2 and words.count("to") == 1 and words[0] != "to":
        return name.replace(" to ", "\nto ")  # so that every range breaks at the same place
    lines = min(lines, len(words))
    best = min(
        _splits(len(words), lines),
        key=lambda cuts: max(len(" ".join(part)) for part in _parts(words, cuts)),
    )
    return "\n".join(" ".join(part) for part in _parts(words, best))


def _splits(words: int, lines: int) -> list[tuple[int, ...]]:
    if lines == 2:
        return [(i,) for i in range(1, words)]
    return [(i, j) for i in range(1, words - 1) for j in range(i + 1, words)]


def _parts(words: list[str], cuts: tuple[int, ...]) -> list[list[str]]:
    ends = [0, *cuts, len(words)]
    return [words[a:b] for a, b in zip(ends[:-1], ends[1:], strict=True)]


def row_positions(names: Sequence[Any]) -> np.ndarray:
    """Where to put each row, from the top down, with "(missing)" set apart."""
    places = band_positions(names)
    return places.max(initial=0) - places


def name_rows(
    chart: Chart, panel: Axes, places: Sequence[float], names: Sequence[Any], label: str = ""
) -> None:
    """Name one row for each group, down the side, with long names on two lines."""
    widest = min(_LONGEST_ROW, 0.3 * chart.options.width)
    shown = []
    for name in names:
        text = shorten(chart.name(name), 60)
        lines = chart.wrap(text, widest).split("\n")
        if len(lines) > 2:
            lines = chart.wrap(shorten(text, max(8, 2 * len(lines[0]) - 6)), widest).split("\n")
        shown.append("\n".join(lines[:2]))
    size = BODY if all("\n" not in name for name in shown) else SMALL
    panel.set_yticks(places, shown, fontsize=size, linespacing=1.0)
    panel.set_ylim(min(places) - 0.6, max(places) + 0.6)
    if label:
        panel_title(panel, label, left_of_axis=True)


def panel_title(panel: Axes, text: str, *, left_of_axis: bool = False) -> None:
    """A small heading above one panel, for small multiples and side by side panels."""
    if left_of_axis:
        panel.annotate(
            text, (0, 1), xytext=(-5, 6), xycoords="axes fraction", textcoords="offset points",
            ha="right", va="bottom", fontsize=BODY, color=MUTED, annotation_clip=False,
        )  # fmt: skip
    else:
        panel.set_title(text, loc="left", fontsize=BODY, color=MUTED, pad=6)


def bare(panel: Axes) -> None:
    """Remove the ticks, gridlines and axis line, for maps, graphs and columns of text."""
    panel.set_xticks([])
    panel.tick_params(left=False, labelleft=False)
    panel.grid(False)
    panel.spines[:].set_visible(False)
