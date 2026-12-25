"""A map of what ``+ spatial`` adds at each place."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.charts.cells import colour_key, colour_scale
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.maps import Ground, map_areas, map_dots, name_places
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import INK
from modelling_toolkit.charts.words import number, percent, signed
from modelling_toolkit.models.model import Model
from modelling_toolkit.models.places import Places


@draws
def plot_places(
    model: Model, table: pl.DataFrame, places: Places | None, source: str, *, options: Options
) -> Chart:
    """A dot for each place, or shaded areas, in the colour of its effect."""
    adds, odds = model.objective.link == "identity", model.objective.link == "logit"
    column = "difference" if adds else "relativity"
    values = table[column].to_numpy()
    kind = places.kind if places else "place"
    names = table[kind].to_list() if kind in table.columns else None
    areas = places.areas if places else None
    shown = _signed if adds else _times
    target = options.name(model.target)
    if (positive := model.meta["positive_class"]) is not None:
        target += f" = {positive if isinstance(positive, str) else f'{positive:g}'}"
    measure = "amount to add" if adds else "multiplier for the odds" if odds else "multiplier"
    where = "Average" if areas else "The"
    where += f" {measure} " + ("in each area" if areas else f"at each {options.name(kind)}")
    subtitle = f"{where}, against the average place"
    if gain := model.meta["spatial"].get("gain"):
        share, low, high = (percent(value, 1) for value in gain)
        subtitle += (
            f". Location explains {share} of the deviance of places left out of the fit (95% range "
            f"{low} to {high}). Single places have no range"
        )
    else:
        subtitle += ". There are no ranges"
    outside = ~table["trained"].to_numpy()
    if outside.any():
        subtitle += ". A cross marks places outside the area that the model was fitted on"
    if areas and len(areas) > table.height:
        subtitle += ". Hatched areas have no data"
    x, y = table["longitude"].to_numpy(), table["latitude"].to_numpy()
    ground = Ground(x, y, areas)
    chart = Chart(
        options,
        title=f"Effect of location on {target}: {shown(values.min())} to {shown(values.max())}",
        subtitle=subtitle,
        source=f"Model: {options.name(model.engine)} with a {model.meta['spatial']['method']} "
        f"surface, fitted on {model.meta['n_rows']:,} rows{source}"
        + (places.left_out() if places else ""),
        reads=f"A map of {len(areas) if areas else table.height} "
        f"{'shaded areas' if areas else 'dots'}, from blue for low to orange for high",
        table=table,
        height=ground.height(options),
        groups=names,
        zoom=True,
    )
    panel = chart.panels[0]
    ground.set_up(chart, panel)
    scale = colour_scale(chart, values, ratio=not adds, centre=0 if adds else None)
    lit = np.array([chart.is_lit(name) for name in names or [""] * len(values)])
    faded = ~lit
    x, y = ground(x, y)
    if areas:
        found = dict(zip(names, range(len(names)), strict=True))
        at = [found.get(area.name) for area in areas]
        map_areas(chart, panel, ground, areas,
                  [np.nan if i is None else values[i] for i in at], scale,
                  faded=[i is not None and faded[i] for i in at])  # fmt: skip
    else:
        map_dots(chart, panel, x, y, values, scale, faded=faded)
    panel.plot(
        x[outside], y[outside], "x", color=INK, markersize=3.5, markeredgewidth=0.9, zorder=5
    )
    named = options.highlight and names is not None
    chosen = np.flatnonzero(lit) if named else np.unique([0, len(values) - 1])
    words = [f"{chart.name(names[i])} {shown(values[i])}" if names else shown(values[i])
             for i in chosen]  # fmt: skip
    name_places(chart, panel, x[chosen], y[chosen], words)
    label = "Amount to add" if adds else "Multiplier, log scale"
    colour_key(chart, panel, scale, label)
    weight = options.name(model.exposure) if model.exposure else "Exposure"
    for i, row in enumerate(table.iter_rows(named=True)):
        spot = f"{row['latitude']:.2f}, {row['longitude']:.2f}"
        lines = [f"{options.name(kind)} {chart.name(names[i])}" if names else spot]
        lines.append(shown(values[i]))
        if "exposure_share" in row:
            lines.append(f"{percent(row['exposure_share'], 1)} of {weight} is nearest")
        else:
            lines.append(f"{weight} {number(row['exposure'])}" if "exposure" in row
                         else f"Rows {number(row['rows'])}")  # fmt: skip
        if outside[i]:
            lines.append("Outside the area fitted on")
        chart.tip(panel, x[i], y[i], lines)
    return chart


def _times(value: Any) -> str:
    return f"{value:.2f}×" if 0.095 <= value < 10 else f"{number(value)}×"


def _signed(value: Any) -> str:
    return signed(number(value))
