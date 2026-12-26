"""The parts that charts are drawn from. Every function takes the ``Chart``, then the panel.

``across=True`` turns a part on its side, for charts with one row for each group.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
from scipy.optimize import isotonic_regression

from modelling_toolkit.charts.axes import bare, number_axis, panel_title
from modelling_toolkit.charts.style import (
    BODY,
    DOT,
    FAINT,
    INK,
    LINE,
    MUTED,
    RANGE,
    RULE,
    SMALL,
)
from modelling_toolkit.charts.words import MISSING, number

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.charts.chart import Chart

DASHES = (0, (4, 3))
_BAR = 0.72  # share of the space between bars that they fill
_AROUND, _INSIDE = DOT + 3, DOT - 2  # a ring, and a dot that leaves it showing
_LABEL_GAP = 7  # points between the end of a line and its name

# --- Points, ranges and lines ---------------------------------------------------------------------


def dots(
    chart: Chart, panel: Axes, x: Any, y: Any, colour: str | Sequence[str], *, low: Any = None,
    high: Any = None, strong: Any = None, marker: str = "o", size: float = DOT,
    across: bool = False, layer: float = 4, hollow: Any = None,
) -> None:  # fmt: skip
    """Dots, with a range through each if ``low`` and ``high`` are given.

    ``strong`` says which ranges to draw at full strength. Pass those that leave out "no
    difference", so that the rest fade. Ranges run along x if ``across``, and along y if not.
    ``hollow`` says which dots to draw as rings.
    """
    x, y = _numbers(panel, x, y)
    colours = _colours(colour, len(x))
    if low is not None:
        low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        faint = np.zeros(len(x), bool) if strong is None else ~np.asarray(strong, dtype=bool)
        shades = colours.copy()
        shades[faint, 3] *= FAINT
        ends = [((a, v), (b, v)) if across else ((v, a), (v, b))
                for v, a, b in zip(y if across else x, low, high, strict=True)]  # fmt: skip
        lines = LineCollection(ends, colors=shades, linewidths=RANGE, capstyle="round")
        lines.set_zorder(layer - 0.5)
        panel.add_collection(lines)
        known = np.isfinite(low) & np.isfinite(high)
        spots = [spot for pair, ok in zip(ends, known, strict=True) if ok for spot in pair]
        if spots:
            panel.update_datalim(spots)
    inside, edges, thick = colours, np.ones_like(colours), 1.1
    if hollow is not None:
        ring = np.broadcast_to(hollow, len(x)).astype(bool)[:, None]
        inside, edges = np.where(ring, edges, colours), np.where(ring, colours, edges)
        thick = np.where(ring[:, 0], 1.5, thick)
    panel.scatter(
        x, y, s=size**2, c=inside, marker=marker, edgecolors=edges, linewidths=thick, zorder=layer,
    )  # fmt: skip
    panel.autoscale_view()

    def show_whole() -> None:
        """Raise the end of an axis that would cut through the last dot.

        Matplotlib leaves room in proportion to the spread of the data. That is too little on an
        axis from zero, if the values are close together.
        """
        to_data = panel.transAxes + panel.transData.inverted()
        places = (panel.transData - panel.transAxes).transform(np.column_stack([x, y]))
        radii = (size / 2 + 0.55) / 72 * panel.figure.dpi / np.array(panel.bbox.size)
        ends = [1.0, 1.0]
        for i, radius in enumerate(radii):
            inside = places[places[:, i] <= 1.001, i]  # some charts leave far values out
            if inside.size and inside.max() + radius > 1:
                ends[i] = inside.max() / (1 - radius)
        right, top = to_data.transform(ends)
        if ends[0] > 1:
            panel.set_xlim(right=right)
        if ends[1] > 1:
            panel.set_ylim(top=top)

    chart.before_layout(show_whole)


def line(
    chart: Chart, panel: Axes, x: Any, y: Any, colour: str, *, names: Sequence[Any] | None = None,
    marker: str | None = None, dashed: bool = False, width: float = LINE, layer: float = 3,
    lone: bool = True,
) -> None:  # fmt: skip
    """A line through ordered points, which breaks where a value is missing.

    Pass the ``names`` of bands, so that "(missing)" is drawn as a dash on its own and never joined.
    ``lone=False`` leaves out that dash, for lines that have dots on top.
    """
    x, y = _numbers(panel, x, y)
    apart = np.array([name == MISSING for name in names or [""] * len(x)], dtype=bool)
    joined = np.where(apart, np.nan, y)
    alone = ~np.isfinite(np.roll(joined, 1)) & ~np.isfinite(np.roll(joined, -1))
    alone |= len(x) == 1
    panel.plot(
        x, joined, color=colour, linewidth=width, zorder=layer, marker=marker, markersize=DOT - 2,
        markeredgecolor="white", markeredgewidth=0.8, linestyle=DASHES if dashed else "-",
    )  # fmt: skip
    lonely = np.isfinite(y) & (apart | (alone & (marker is None)))
    if lone and lonely.any():
        panel.plot(
            x[lonely], y[lonely], "_", color=colour, markersize=15, markeredgewidth=width,
            zorder=layer,
        )  # fmt: skip


def band(
    chart: Chart, panel: Axes, along: Any, low: Any, high: Any, colour: str, *,
    strength: float = 0.18, across: bool = False,
) -> None:  # fmt: skip
    """A shaded range around a line. Draw the widest first if there are several."""
    fill = panel.fill_betweenx if across else panel.fill_between
    fill(along, low, high, color=colour, alpha=strength, linewidth=0, zorder=2)


def pairs(
    chart: Chart, panel: Axes, places: Any, first: Any, second: Any, colours: tuple[str, str]
) -> None:
    """A ring and a smaller dot joined by a line in each row, for before and after.

    The ring still shows where the two are in the same place. ``pair_looks`` is for the key.
    """
    places, first, second = (np.asarray(v, dtype=float) for v in (places, first, second))
    ends = [((a, v), (b, v)) for v, a, b in zip(places, first, second, strict=True)]
    panel.add_collection(LineCollection(ends, colors=RULE, linewidths=1.4, zorder=2))
    dots(chart, panel, first, places, colours[0], size=_AROUND, hollow=True)
    dots(chart, panel, second, places, colours[1], marker="D", size=_INSIDE, layer=5)


# --- Bars -----------------------------------------------------------------------------------------


def bars(
    chart: Chart, panel: Axes, places: Any, values: Any, colour: str | Sequence[str], *,
    across: bool = False, width: float = _BAR, base: Any = 0,
) -> None:  # fmt: skip
    """Bars from zero, or floating between ``base`` and ``base + values``."""
    values = np.nan_to_num(np.asarray(values, dtype=float))
    look = {"color": _colours(colour, len(values)), "linewidth": 0, "zorder": 2}
    if across:
        panel.barh(places, values, height=width, left=base, **look)
    else:
        panel.bar(places, values, width=width, bottom=base, **look)


def exposure_below(chart: Chart, panel: Axes, places: Any, values: Any, label: str) -> None:
    """Grey bars of exposure in a panel of their own. Never use a second axis instead."""
    bars(chart, panel, places, values, chart.palette.exposure)
    panel.set_ylabel(label)
    number_axis(panel, "y", zero=True, ticks=3)


def exposure_beside(chart: Chart, panel: Axes, places: Any, values: Any, label: str) -> None:
    """The same, beside a chart of rows, with each amount written after its bar."""
    values = np.nan_to_num(np.asarray(values, dtype=float))
    bars(chart, panel, places, values, chart.palette.exposure, across=True, width=0.5)
    texts = [number(value) for value in values]
    beyond(chart, panel, values, places, texts)
    bare(panel)
    panel_title(panel, label)


def beyond(
    chart: Chart, panel: Axes, values: Any, places: Any, texts: Sequence[str], size: float = SMALL
) -> None:
    """Write a text after the end of each bar, and leave room for the longest."""
    values = np.asarray(values, dtype=float)
    for value, place, text in zip(values, places, texts, strict=True):
        panel.annotate(
            text, (max(value, 0), place), xytext=(4, 0), textcoords="offset points", va="center",
            fontsize=size, color=MUTED,
        )  # fmt: skip
    room = max((chart.text_width(text, size) for text in texts), default=0) + 0.1
    top = max(values.max(initial=0), 1e-300)

    def widen() -> None:
        width = panel.get_window_extent().width / panel.figure.dpi
        panel.set_xlim(right=top / max(0.25, 1 - room / width))

    panel.set_xlim(min(0, values.min(initial=0)), top * 1.3)
    chart.before_layout(widen)


def histogram(
    chart: Chart, panel: Axes, edges: Any, counts: Any, colour: str | Sequence[str] | None = None
) -> None:
    """Counts between edges, with a hairline between bars. Edges may be uneven on a log scale."""
    edges = np.asarray(edges, dtype=float)
    colour = colour or chart.palette.actual
    panel.bar(
        edges[:-1], np.asarray(counts, dtype=float), width=np.diff(edges), align="edge",
        color=_colours(colour, len(edges) - 1), edgecolor="white", linewidth=0.6, zorder=2,
    )  # fmt: skip
    panel.set_xlim(edges[0], edges[-1])
    panel.set_ylim(0)


def small_histogram(
    chart: Chart, panel: Axes, corner: tuple[float, float], size: tuple[float, float], counts: Any,
    colour: str | None = None,
) -> None:  # fmt: skip
    """A histogram drawn inside a row, where a panel for each row would be slow."""
    counts = np.asarray(counts, dtype=float)
    heights = counts / max(counts.max(initial=0), 1e-300) * size[1]
    step = size[0] / max(len(counts), 1)
    panel.bar(
        corner[0] + step * np.arange(len(counts)), heights, width=step * 0.9, align="edge",
        bottom=corner[1], color=colour or chart.palette.actual, linewidth=0, zorder=2,
    )  # fmt: skip


def steps(
    chart: Chart, panel: Axes, places: Any, levels: Sequence[float], *, base: float = 0
) -> None:
    """A waterfall in rows: the first level, each change, then the last level.

    ``levels`` holds the running total after each step, starting with the first, so there is one
    more place than levels. ``base`` is where the two full bars start: 0, or 1 on a log scale.
    """
    levels, places = np.asarray(levels, dtype=float), np.asarray(places, dtype=float)
    if len(places) != len(levels) + 1:
        raise ValueError("steps needs a place for each level, and one for the last level again.")
    ends, changes = levels[[0, -1]], np.diff(levels)
    bars(chart, panel, places[[0, -1]], ends - base, RULE, across=True, base=base, width=0.6)
    colours = [chart.palette.expected if c > 0 else chart.palette.actual for c in changes]
    bars(chart, panel, places[1:-1], changes, colours, across=True, base=levels[:-1], width=0.6)
    panel.use_sticky_edges = False  # leaves space after the longest bar
    panel.add_collection(LineCollection(
        [((level, a), (level, b)) for level, a, b in zip(levels, places[:-1], places[1:],
                                                         strict=True)],
        colors=RULE, linewidths=0.8, zorder=1,
    ))  # fmt: skip


def outcome_dots(
    chart: Chart, panel: Axes, values: Any, *, split: float | None = None, count: int = 40,
    columns: int = 16,
) -> tuple[int, int]:  # fmt: skip
    """Stacked dots that are each one of ``count`` equally likely outcomes.

    Those above ``split`` take the second colour. Returns how many are at or below it, and above.
    """
    values = np.asarray(values, dtype=float)
    outcomes = np.quantile(values, (np.arange(count) + 0.5) / count)
    spread = outcomes[-1] - outcomes[0]
    width = spread / columns if spread > 0 else max(abs(outcomes[0]), 1) / columns
    start = outcomes[0] - width / 2 if split is None else split  # no column straddles the split
    column = np.floor((outcomes - start) / width).astype(int)
    if split is not None:
        column = np.where(outcomes <= split, np.minimum(column, -1), np.maximum(column, 0))
    height = np.zeros(count)
    for each in np.unique(column):
        height[column == each] = np.arange((column == each).sum())
    over = np.zeros(count, bool) if split is None else outcomes > split
    x, y = start + (column + 0.5) * width, height + 0.5
    drawn = panel.scatter(
        x, y, c=[chart.palette.expected if o else chart.palette.actual for o in over],
        edgecolors="white", linewidths=0.8, zorder=3,
    )  # fmt: skip
    tallest = height.max() + 1
    panel.set_ylim(0, tallest * 1.25 + 0.5)
    panel.set_xlim(x.min() - width, x.max() + width)
    panel.set_yticks([])

    def fit() -> None:
        box = panel.get_window_extent()
        (left, right), (_, top) = panel.get_xlim(), panel.get_ylim()
        across, up = box.width / (right - left) * width, box.height / top
        drawn.set_sizes([(0.96 * min(across, up) * 72 / panel.figure.dpi) ** 2])

    chart.after_layout(fit)
    return int((~over).sum()), int(over.sum())


# --- Marks that explain ---------------------------------------------------------------------------


def mark(
    chart: Chart, panel: Axes, at: Any, text: str = "", *, across: bool = False,
    dashed: bool = False, colour: str = RULE,
) -> None:  # fmt: skip
    """A reference line, with its name at one end: a threshold, "no difference", or a start.

    It stands up, at a place on the x axis, unless ``across``.
    """
    style = {"color": colour, "linewidth": 1.2, "zorder": 1.5}
    style["linestyle"] = DASHES if dashed else "-"
    (panel.axhline if across else panel.axvline)(at, **style)
    if not text:
        return
    if across:
        beside = blended_transform_factory(panel.transAxes, panel.transData)
        panel.annotate(
            text, (1, at), xycoords=beside, xytext=(-2, 4), textcoords="offset points", ha="right",
            va="bottom", fontsize=SMALL, color=MUTED, zorder=6,
        )  # fmt: skip
    else:
        _name_at_top(chart, panel, at, text)


def shade(chart: Chart, panel: Axes, start: Any, end: Any, text: str = "") -> None:
    """A pale area between two places on the x axis, such as the time since a change."""
    panel.axvspan(start, end, color="#f3f5f8", linewidth=0, zorder=0)
    if text:
        _name_at_top(chart, panel, start, text)


def _name_at_top(chart: Chart, panel: Axes, at: Any, text: str) -> None:
    note = panel.annotate(
        text, (panel.convert_xunits(at), 1), xycoords=panel.get_xaxis_transform(), xytext=(5, -2),
        textcoords="offset points", ha="left", va="top", fontsize=SMALL, color=MUTED, zorder=6,
    )  # fmt: skip

    def turn() -> None:
        """Write to the left of the line if there is no room to its right."""
        if note.get_window_extent().x1 > panel.get_window_extent().x1:
            note.set_ha("right")
            note.xyann = (-5, -2)

    def raise_top() -> None:
        """Leave a clear strip at the top of the panel for the words."""
        height = panel.get_window_extent().height / panel.figure.dpi
        need = SMALL * 1.7 / 72 / height
        to_data = panel.transAxes + panel.transData.inverted()
        clear = panel.dataLim.y1 <= to_data.transform((0, 1 - need))[1]
        if not clear and not panel.yaxis_inverted():
            panel.set_ylim(top=to_data.transform((0, 1 + need))[1])

    chart.before_layout(raise_top)
    chart.after_layout(turn)


def diagonal(chart: Chart, panel: Axes) -> None:
    """The line of perfect agreement, for fitted against actual."""
    panel.axline((0, 0), slope=1, color=RULE, linewidth=1.2, zorder=1.5)


def callout(
    chart: Chart, panel: Axes, x: Any, y: Any, text: str, *, below: bool = False,
    strong: bool = True,
) -> None:  # fmt: skip
    """A few words at one point. Use it for what matters, and not on every point."""
    panel.annotate(
        text, (x, y), xytext=(0, -6 if below else 6), textcoords="offset points", ha="center",
        va="top" if below else "bottom", fontsize=SMALL, color=INK, zorder=6,
        fontweight="semibold" if strong else "normal",
    )  # fmt: skip


def label_ends(
    chart: Chart, panel: Axes, ends: Sequence[tuple[Any, float, str, str]], size: float = BODY
) -> None:
    """Name lines at their right-hand ends, instead of using a legend.

    Each end is its x, y, name and colour. Names that would overlap move apart, and a thin line
    leads back to the end.
    """
    ends = [end for end in ends if np.isfinite(end[1])]
    if not ends:
        return
    notes = [
        panel.annotate(
            text, (x, y), xytext=(_LABEL_GAP, 0), textcoords="offset points", va="center",
            fontsize=size, color=INK, annotation_clip=False, zorder=6,
        )
        for x, y, text, _ in ends
    ]  # fmt: skip

    def spread() -> None:
        points = 72 / panel.figure.dpi
        at = np.array([
            panel.transData.transform((panel.convert_xunits(x), panel.convert_yunits(y)))
            for x, y, *_ in ends
        ]) * points  # fmt: skip
        right = at[:, 0].max()
        heights = [note.get_window_extent().height * points + 1.5 for note in notes]
        box = panel.get_window_extent()
        moved = _apart(at[:, 1], heights, box.y0 * points, box.y1 * points)
        for note, (x, y), new, end in zip(notes, at, moved, ends, strict=True):
            shift, along = new - y, right - x
            if abs(shift) < 1.5 and along < 1.5:
                note.xyann = (_LABEL_GAP, shift)
                continue
            note.xyann = (along + 2.2 * _LABEL_GAP, shift)
            panel.annotate(
                "", (end[0], end[1]), xytext=(along + 2 * _LABEL_GAP, shift),
                textcoords="offset points", annotation_clip=False, zorder=2.5,
                arrowprops={"arrowstyle": "-", "color": end[3], "linewidth": 0.8, "shrinkA": 0,
                            "shrinkB": 4},
            )  # fmt: skip

    chart.after_layout(spread)


def _apart(wanted: np.ndarray, sizes: Sequence[float], low: float, high: float) -> np.ndarray:
    """The nearest places to those wanted, in the same order, that do not overlap."""
    order = np.argsort(wanted, kind="stable")
    sizes = np.asarray(sizes, dtype=float)[order]
    offsets = np.concatenate([[0], np.cumsum((sizes[1:] + sizes[:-1]) / 2)])
    first, last = low + sizes[0] / 2, high - sizes[-1] / 2 - offsets[-1]
    found = isotonic_regression(wanted[order] - offsets).x
    # If there are too many to fit between the ends, they run over the top rather than overlap.
    found = np.maximum(np.minimum(found, max(first, last)), first) + offsets
    placed = np.empty(len(wanted))
    placed[order] = found
    return placed


def key(chart: Chart, panel: Axes, entries: Sequence[tuple[str, dict[str, Any]]]) -> None:
    """Names for marks that cannot be labelled where they are, in one row above the panel.

    Each entry is a name, then how it looks: ``line_look``, ``dot_look`` or ``area_look``.
    """
    handles = []
    for _, look in entries:
        look = dict(look)
        handles.append(Patch(**look) if look.pop("area", False) else Line2D([], [], **look))
    widths = [chart.text_width(name) + 0.45 for name, _ in entries]
    room = chart.options.width * 0.85
    columns = len(entries)
    while columns > 1 and columns * max(widths) > room and sum(widths) > room:
        columns -= 1
    panel.legend(
        handles, [name for name, _ in entries], loc="lower left", bbox_to_anchor=(0, 1),
        ncols=columns, borderaxespad=0.2, borderpad=0, handlelength=1.8, handletextpad=0.5,
        columnspacing=1.4, fontsize=BODY,
    )  # fmt: skip


def line_look(colour: str, *, dashed: bool = False, marker: str | None = None) -> dict[str, Any]:
    look = {"color": colour, "linewidth": LINE, "linestyle": (0, (3, 2)) if dashed else "-"}
    return look | ({} if marker is None else {"marker": marker, **_edge(colour)})


def dot_look(colour: str, marker: str = "o", *, hollow: bool = False) -> dict[str, Any]:
    look = {"color": colour, "marker": marker, "linestyle": "", **_edge(colour)}
    return (
        {**look, "markerfacecolor": "white", "markeredgecolor": colour, "markeredgewidth": 1.5}
        if hollow
        else look
    )


def pair_looks(before: str, after: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """How ``pairs`` draws each of the two."""
    ring = dot_look(before, hollow=True) | {"markersize": _AROUND}
    return ring, dot_look(after, "D") | {"markersize": _INSIDE}


def area_look(colour: str, strength: float = 1) -> dict[str, Any]:
    return {"area": True, "facecolor": to_rgba(colour, strength), "linewidth": 0}


def _edge(colour: str) -> dict[str, Any]:
    return {"markersize": DOT, "markerfacecolor": colour, "markeredgecolor": "white",
            "markeredgewidth": 1}  # fmt: skip


# --- Helpers --------------------------------------------------------------------------------------


def _numbers(panel: Axes, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """Both as floats, with dates turned into matplotlib's numbers."""
    panel.xaxis.update_units(x)
    return np.asarray(panel.convert_xunits(x), dtype=float), np.asarray(y, dtype=float)


def _colours(colour: str | Sequence[str], count: int) -> np.ndarray:
    each = [colour] * count if isinstance(colour, str) else list(colour)
    return np.array([to_rgba(c) for c in each]).reshape(count, 4)
