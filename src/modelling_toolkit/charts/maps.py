"""Maps: a dot for each place, or shaded areas. North is up, and there is no map underneath."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.patheffects import withStroke
from matplotlib.transforms import ScaledTranslation

from modelling_toolkit.charts.areas import Area
from modelling_toolkit.charts.axes import bare
from modelling_toolkit.charts.cells import EMPTY, ColourScale, coloured_dots
from modelling_toolkit.charts.style import INK, MUTED, RULE, SMALL

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import Options

_KM = 111.2  # in a degree of latitude
_LEAST_HEIGHT, _MOST_HEIGHT, _AROUND = 2.6, 6.6, 1.75  # inches for the map, and for all else
_SMALLEST, _LARGEST, _COVER = 3.4, 9.0, 0.3  # sizes of a dot in points, and share of the map
_FINEST = 1500  # steps across the map that boundaries are drawn to
_SPACE = 0.04  # around the map, as a share of it
_EDGE = "#8c939c"  # around dots and areas, so that a pale one still shows on white
_BAR = 0.22  # the most of the map's width that the bar for distance takes


class Ground:
    """Turns longitude and latitude into kilometres on a flat map around some places."""

    def __init__(self, longitude: Any, latitude: Any, areas: Sequence[Area] | None = None) -> None:
        """The map holds every place, and all of the ``areas`` if there are any."""
        x, y = np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float)
        if areas:
            corners = np.vstack([ring for area in areas for ring in area.rings])
            x, y = np.append(x, corners[:, 0]), np.append(y, corners[:, 1])
        turn = np.exp(1j * np.radians(x)).mean()  # an average that can cross 180 degrees
        self.longitude, self.latitude = float(np.degrees(np.angle(turn))), float(y.mean())
        x, y = self(x, y)
        self.left, self.right, self.bottom, self.top = x.min(), x.max(), y.min(), y.max()
        # One place, or a line of them, still needs a map with a width and a height.
        least = max(self.right - self.left, self.top - self.bottom, 1) * 0.2
        self.wide = max(self.right - self.left, least)
        self.high = max(self.top - self.bottom, least)

    def __call__(self, longitude: Any, latitude: Any) -> tuple[np.ndarray, np.ndarray]:
        """Kilometres east and north of the middle."""
        x, y = np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float)
        east = (x - self.longitude + 180) % 360 - 180
        return east * _KM * np.cos(np.radians(self.latitude)), (y - self.latitude) * _KM

    def height(self, options: Options) -> float:
        """The height for a chart that holds only this map, in inches."""
        shaped = options.width * self.high / self.wide
        return float(np.clip(shaped, _LEAST_HEIGHT, _MOST_HEIGHT)) + _AROUND

    def set_up(self, chart: Chart, panel: Axes) -> None:
        """Keep distances the same both ways, and add a bar that shows them. Call this first."""

        def fit() -> None:
            box = panel.get_window_extent()
            each = (1 + 2 * _SPACE) * max(self.wide / box.width, self.high / box.height)
            across, up = (self.left + self.right) / 2, (self.bottom + self.top) / 2
            panel.set_xlim(across - each * box.width / 2, across + each * box.width / 2)
            panel.set_ylim(up - each * box.height / 2, up + each * box.height / 2)
            _distance_bar(panel)

        bare(panel)
        chart.after_layout(fit)  # when the shape of the panel is known


def _distance_bar(panel: Axes) -> None:
    """Below the map on the right, opposite the key to the colours."""
    left, right = panel.get_xlim()
    most = _BAR * (right - left)
    power = 10 ** np.floor(np.log10(most))
    length = next(step * power for step in (5, 2, 1) if step * power <= most * (1 + 1e-9))
    share = length / (right - left)
    below = panel.transAxes + ScaledTranslation(0, -12 / 72, panel.figure.dpi_scale_trans)
    panel.plot(
        [1 - share, 1], [0, 0], color=RULE, linewidth=1.4, marker="|", markersize=5,
        transform=below, clip_on=False,
    )  # fmt: skip
    # Out of the layout, so that the map keeps the size that the bar was measured on.
    panel.annotate(
        f"{length:,g} km", (1 - share / 2, 0), xytext=(0, -17), xycoords="axes fraction",
        textcoords="offset points", ha="center", va="top", fontsize=SMALL, color=MUTED,
        annotation_clip=False,
    ).set_in_layout(False)  # fmt: skip


def map_dots(
    chart: Chart, panel: Axes, x: np.ndarray, y: np.ndarray, values: Any, scale: ColourScale, *,
    faded: Any = None,
) -> None:  # fmt: skip
    """A dot for each place. The more places there are, the smaller the dots."""
    width, height = panel.figure.get_size_inches() * 72
    each = _COVER * width * (height - _AROUND * 72) / max(len(x), 1)
    size = float(np.clip(2 * np.sqrt(each / np.pi), _SMALLEST, _LARGEST))
    coloured_dots(chart, panel, x, y, values, scale, faded=faded, size=size, edge=_EDGE)


def map_areas(
    chart: Chart, panel: Axes, ground: Ground, areas: Sequence[Area], values: Any,
    scale: ColourScale, *, faded: Any = None,
) -> None:  # fmt: skip
    """Shaded areas. Those with no value are hatched, so that a gap never looks like an average."""
    values = np.asarray(values, dtype=float)
    colours = scale(values, faded)
    step = max(ground.wide, ground.high) / _FINEST
    shapes = [PathPatch(_outline(ground, area, step)) for area in areas]
    for chosen, look in (
        (np.isfinite(values), {"edgecolor": _EDGE, "linewidth": 0.5}),
        (~np.isfinite(values), EMPTY | {"edgecolor": "#d0d0d0", "linewidth": 0.5}),
    ):
        picked = np.flatnonzero(chosen)
        if len(picked):
            look = {"facecolor": colours[picked]} | look
            panel.add_collection(PatchCollection([shapes[i] for i in picked], zorder=2, **look))


def name_places(
    chart: Chart, panel: Axes, x: Any, y: Any, texts: Sequence[str], most: int = 6
) -> None:
    """A few words above some places, most important first. Any without room are left out."""

    def write() -> None:
        inside, taken = panel.get_window_extent(), []
        for a, b, text in zip(x, y, texts, strict=True):
            if len(taken) == most:
                return
            for up in (True, False):
                note = panel.annotate(
                    text, (a, b), xytext=(0, 7 if up else -7), textcoords="offset points",
                    ha="center", va="bottom" if up else "top", fontsize=SMALL, color=INK,
                    fontweight="semibold", zorder=7,
                    path_effects=[withStroke(linewidth=3, foreground="white")],
                )  # fmt: skip
                note.set_in_layout(False)
                box = note.get_window_extent()
                fits = (box.x0 >= inside.x0 and box.x1 <= inside.x1
                        and box.y0 >= inside.y0 and box.y1 <= inside.y1)  # fmt: skip
                if fits and not any(box.overlaps(other) for other in taken):
                    taken.append(box)
                    break
                note.remove()

    chart.after_layout(write)


def _outline(ground: Ground, area: Area, step: float) -> Path:
    """The boundary, without points too close together to see."""
    points, codes = [], []
    for ring in area.rings:
        placed = np.column_stack(ground(ring[:, 0], ring[:, 1]))
        near = np.round(placed / step)
        kept = np.append(True, (near[1:] != near[:-1]).any(1))
        # Rounded, so that neighbours that share a boundary still do.
        points.append(near[kept] * step)
        points[-1] = np.vstack([points[-1], points[-1][:1]])
        codes += [Path.MOVETO, *[Path.LINETO] * (len(points[-1]) - 2), Path.CLOSEPOLY]
    return Path(np.vstack(points), codes)
