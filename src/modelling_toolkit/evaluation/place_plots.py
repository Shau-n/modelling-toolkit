"""Maps of actual vs expected."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.charts.cells import colour_key, colour_scale
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.maps import Ground, map_areas, map_dots, name_places
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.words import number, percent
from modelling_toolkit.evaluation.places import PART, Spots
from modelling_toolkit.evaluation.plots import About

_MOST = 2.0  # A/E beyond which colours get no stronger, so that thin places do not set the scale


@draws
def plot_places(
    table: pl.DataFrame, spots: Spots, gap: dict[str, Any] | None, *, about: About, options: Options
) -> Chart:
    """Dots or areas in the colour of A/E, pale where chance alone could explain it.

    ``gap`` compares the typical gap with what chance gives, as for features.
    """
    names, found = table[spots.kind].to_list(), about.misses(table)
    areas, in_parts = spots.places.areas, spots.kind == PART
    kind = "part of the map" if in_parts else options.name(spots.kind)
    several = "parts of the map" if in_parts else "areas" if areas else "places"
    values, _, _ = about.values(table)
    title = f"Actual vs expected {about.target} across the map"
    if found.clear:
        first = found.clear[0]
        where = f"one {kind}" if in_parts else options.name(names[first])
        miss = about.in_words(values[first])
        title = f"{about.target} is {miss} in {where}"
        if len(found.clear) > 1:
            title = f"{len(found.clear)} of {found.count} {several} clearly miss"
            title += f": the furthest is {miss}" if in_parts else f", {where} most: {miss}"
    split = f", in {table.height} parts with equal {about.weight}" if in_parts else ""
    subtitle = f"{about.subtitle}{split}. Pale where the 95% range includes no difference. "
    subtitle += found.by_chance if found.count else "No ranges"
    if gap is not None:
        size, low, high = (percent(gap[n]) if about.ratio else number(gap[n], 2)
                           for n in ("typical_gap", "chance_low", "chance_high"))  # fmt: skip
        subtitle += f". The typical gap is {size}, where chance gives {low} to {high}"
    if areas and len(areas) > table.height:
        subtitle += ". Hatched areas have no data"
    drawn = spots.table
    x, y = drawn["longitude"].to_numpy(), drawn["latitude"].to_numpy()
    ground = Ground(x, y, areas)
    shapes = f"{len(areas)} shaded areas" if areas else f"{drawn.height} dots"
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=about.source + spots.places.left_out(),
        reads=f"A map of {shapes}, from blue for below expected to orange for above",
        table=table,
        height=ground.height(options),
        groups=None if in_parts else names,
        zoom=True,
    )
    panel = chart.panels[0]
    ground.set_up(chart, panel)
    limits = None
    if about.ratio:
        logs = np.abs(np.log(values[np.isfinite(values) & (values > 0)]))
        most = np.exp(np.clip(np.quantile(logs, 0.98) if len(logs) else 0, 0.05, np.log(_MOST)))
        limits = (1 / most, most)
    scale = colour_scale(chart, values, ratio=about.ratio, limits=limits,
                         centre=None if about.ratio else 0)  # fmt: skip
    lit = np.array([in_parts or chart.is_lit(name) for name in names])
    pale = ~np.isin(np.arange(len(names)), found.outside) | ~lit
    row = {name: i for i, name in enumerate(names)}
    x, y = ground(x, y)
    if areas:
        at = [row.get(area.name) for area in areas]
        map_areas(chart, panel, ground, areas,
                  [np.nan if i is None else values[i] for i in at], scale,
                  faded=[i is not None and pale[i] for i in at])  # fmt: skip
    else:
        at = [row[name] for name in drawn["name"]]
        map_dots(chart, panel, x, y, values[at], scale, faded=pale[at])
    named = options.highlight and not in_parts
    chosen = list(np.flatnonzero(lit)) if named else found.clear
    across, up = ground(table["longitude"], table["latitude"])
    words = [about.short(values[i]) for i in chosen]
    if not in_parts:
        words = [f"{chart.name(names[i])} {about.short(values[i]).removeprefix('A/E ')}"
                 for i in chosen]  # fmt: skip
    name_places(chart, panel, across[chosen], up[chosen], words)
    colour_key(chart, panel, scale, about.axis)
    rows = table.to_dicts()
    if areas or not in_parts:
        places = zip(across, up, range(len(names)), strict=True)
    else:
        places = zip(x, y, at, strict=True)
    for a, b, i in places:
        heading = f"{options.name(spots.kind)} {chart.name(names[i])}"
        if in_parts:
            count = rows[i]["places"]
            heading = f"Part of the map with {count} {'place' if count == 1 else 'places'}"
        chart.tip(panel, a, b, [heading, *about.lines(rows[i])])
    return chart
