"""Colour for amounts: heatmaps, triangles and maps."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

from modelling_toolkit.charts.axes import Numbers, _ratio_ticks, name_bands, name_rows
from modelling_toolkit.charts.style import DOT, MUTED, SMALL, text_on
from modelling_toolkit.charts.words import number

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.charts.chart import Chart

_PALE = 0.65  # how far thin cells fade towards white
EMPTY = {"facecolor": "#fafafa", "edgecolor": "#d0d0d0", "hatch": "////"}  # where nothing is known


@dataclass(frozen=True)
class ColourScale:
    """Turns amounts into colours, the same way in the cells, the map and the key."""

    mappable: ScalarMappable
    ratio: bool
    beyond: str  # "neither", "min", "max" or "both": where amounts run past the ends

    def __call__(self, values: Any, faded: Any = None) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.log(values) if self.ratio else values
        colours = self.mappable.to_rgba(np.nan_to_num(values, neginf=-1e9, posinf=1e9))
        if faded is not None:
            thin = np.asarray(faded, dtype=bool)
            colours[thin, :3] = colours[thin, :3] * (1 - _PALE) + _PALE
        colours[np.isnan(values)] = (1, 1, 1, 0)
        return colours


def colour_scale(
    chart: Chart, values: Any, *, centre: float | None = None, ratio: bool = False,
    limits: tuple[float, float] | None = None,
) -> ColourScale:  # fmt: skip
    """Pale to dark for amounts. With a ``centre``, two colours that meet at grey there.

    ``ratio`` spaces the colours by log, with 1 as the centre, so that 0.5 and 2 are equally strong.
    Without ``limits``, the 2% of values furthest out share the end colours, so that one extreme
    does not make the others look pale.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if ratio:
        centre = 0.0
        values = np.log(values[values > 0])
        limits = None if limits is None else tuple(np.log(limits))
    if limits is not None:
        low, high = limits
    elif not len(values):
        low, high = (-1.0, 1.0) if centre is not None else (0.0, 1.0)
    elif centre is not None:
        reach = max(float(np.quantile(np.abs(values - centre), 0.98)), 0.05 if ratio else 1e-12)
        low, high = centre - reach, centre + reach
    else:
        low, high = (float(v) for v in np.quantile(values, [0.02, 0.98]))
        low = 0.0 if 0 <= low < 0.3 * high else low  # an amount near zero is best shown from it
        high = high if high > low else low + 1
    least, most = values.min(initial=low), values.max(initial=high)
    beyond = {(True, True): "both", (True, False): "min", (False, True): "max"}
    ramp = chart.palette.amounts if centre is None else chart.palette.differences
    return ColourScale(
        ScalarMappable(Normalize(low, high, clip=True), ramp), ratio,
        beyond.get((bool(least < low), bool(most > high)), "neither"),
    )  # fmt: skip


def cells(
    chart: Chart, panel: Axes, values: Any, scale: ColourScale, *, rows: Sequence[Any],
    columns: Sequence[Any], faded: Any = None, gaps: bool = True,
    show: Callable[[float], str] | None = number, ordered: bool = True,
) -> None:  # fmt: skip
    """A heatmap, with its first row at the top and amounts written in if they fit.

    ``faded`` marks cells with too little data to trust. ``gaps`` hatches cells with no value. Turn
    it off if they cannot have one, such as the future part of a triangle. ``ordered`` is whether
    the columns are in order, so that some names can be left out.
    """
    values = np.asarray(values, dtype=float)
    height, width = values.shape
    colours = scale(values, faded)
    panel.pcolormesh(
        np.arange(width + 1) - 0.5, np.arange(height + 1) - 0.5, colours, edgecolors="white",
        linewidth=1.5 if max(height, width) <= 30 else 0.4, zorder=1,
    )  # fmt: skip
    empty = np.argwhere(np.isnan(values))
    if gaps and len(empty):
        boxes = [Rectangle((x - 0.5, y - 0.5), 1, 1) for y, x in empty]
        panel.add_collection(PatchCollection(boxes, zorder=1, linewidth=0, **EMPTY))
    name_rows(chart, panel, np.arange(height), rows)
    name_bands(chart, panel, np.arange(width), columns, ordered=ordered)
    panel.set_xlim(-0.5, width - 0.5)
    panel.set_ylim(height - 0.5, -0.5)
    panel.spines[:].set_visible(False)
    if show is None:
        return
    known = [(y, x, show(values[y, x])) for y, x in np.argwhere(np.isfinite(values))]

    def write() -> None:
        box = panel.get_window_extent()
        room = box.width / width / panel.figure.dpi, box.height / height / panel.figure.dpi
        widest = max((chart.text_width(text, SMALL) for *_, text in known), default=0)
        if widest + 0.06 > room[0] or room[1] < SMALL * 1.3 / 72:
            return
        for y, x, text in known:
            thin = faded is not None and np.asarray(faded)[y, x]
            colour = MUTED if thin else text_on(to_rgb(colours[y, x]))
            panel.text(x, y, text, ha="center", va="center", fontsize=SMALL, color=colour)

    chart.after_layout(write)


def colour_key(
    chart: Chart, panels: Axes | Sequence[Axes], scale: ColourScale, label: str,
    *, percent: bool = False,
) -> None:  # fmt: skip
    """What the colours mean, in a slim bar below the panels."""
    figure = chart.panels[0].figure
    bar = figure.colorbar(
        scale.mappable, ax=panels, location="bottom", shrink=0.45, aspect=32, pad=0.03,
        anchor=(0, 0), extend=scale.beyond, extendfrac=0.04,
    )  # fmt: skip
    bar.outline.set_visible(False)
    bar.ax.set_xlabel(label, loc="left")
    if scale.ratio:
        ends = np.exp([scale.mappable.norm.vmin, scale.mappable.norm.vmax])
        ticks = np.log(_ratio_ticks(*ends))
        if len(ticks) > 5:
            middle = int(np.argmin(np.abs(ticks)))
            ticks = ticks[middle % 2 :: 2]
        bar.ax.xaxis.set_major_locator(FixedLocator(ticks))
        bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: number(np.exp(v))))
    else:
        bar.ax.xaxis.set_major_locator(MaxNLocator(4))
        bar.ax.xaxis.set_major_formatter(Numbers("%", 100) if percent else Numbers())
    bar.ax.xaxis.set_minor_locator(FixedLocator([]))


def coloured_dots(
    chart: Chart, panel: Axes, x: Any, y: Any, values: Any, scale: ColourScale, *,
    faded: Any = None, sizes: Any = None, size: float = DOT, edge: str = "white",
) -> None:  # fmt: skip
    """One dot for each place on a map, in the colour of its amount. The strongest are on top.

    ``sizes`` holds an amount for the area of each dot, such as exposure. Without it, all of them
    are ``size`` points wide. ``edge`` is the colour of the hairline around each one.
    """
    x, y, values = (np.asarray(v, dtype=float) for v in (x, y, values))
    area = np.full(len(x), float(size) ** 2)
    if sizes is not None and len(x):
        sizes = np.asarray(sizes, dtype=float)
        area = np.clip(sizes / max(sizes.max(), 1e-300), 0.03, 1) * (2.6 * DOT) ** 2
    colours = scale(values, faded)
    order = np.argsort(np.linalg.norm(colours[:, :3] - 1, axis=1), kind="stable")
    panel.scatter(
        x[order], y[order], s=area[order], c=colours[order], edgecolors=edge, linewidths=0.5,
        zorder=3,
    )  # fmt: skip
