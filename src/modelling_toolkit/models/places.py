"""Rows put together by where they are, for maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from modelling_toolkit.charts.areas import Area, find_areas, read_areas
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.models.spatial import Plane, gather, within_training_area

if TYPE_CHECKING:
    from modelling_toolkit.models.model import Model

MOST_PLACES = 1500  # on a map. Closer ones are put together until there are no more.
MISSING = "(missing)"


@dataclass(frozen=True)
class Places:
    """The rows with a location, and which place each one is at.

    position: where each of these rows is in the data that was given.
    kind: what a place is called, such as "place", "area" or the column that names them.
    names: the name of each row's place, or None if places have no names.
    number: which place each row is at, if they have none.
    areas: the shapes, in case the map shades them.
    without: how many rows were left out, because they have no location or are in no area.
    """

    frame: pl.DataFrame
    position: np.ndarray
    kind: str
    latitude: np.ndarray
    longitude: np.ndarray
    names: pl.Series | None
    number: np.ndarray | None
    areas: list[Area] | None
    without: int

    @classmethod
    def of(cls, frame: pl.DataFrame, columns: list[str], by: str | None, areas: Any) -> Places:
        """``by`` is a column that names each place, or with ``areas``, their property that does."""
        shapes = None if areas is None else read_areas(areas, by)
        if shapes is None and by is not None and by not in frame.columns:
            raise ValueError(f"{by!r} is not in the data, so it cannot name the places.")
        numbers = [pl.col(name).cast(pl.Float64, strict=False).fill_nan(None) for name in columns]
        rows = frame.with_columns(__latitude=numbers[0], __longitude=numbers[1])
        rows = rows.with_columns(__position=pl.int_range(pl.len()))
        rows = rows.drop_nulls(["__latitude", "__longitude"])
        if rows.is_empty():
            raise ValueError(f"No row has both a {columns[0]} and a {columns[1]}.")
        latitude, longitude = (rows[n].to_numpy() for n in ("__latitude", "__longitude"))
        if np.abs(latitude).max() > 90 or np.abs(longitude).max() > 180:
            raise ValueError(f"{columns[0]} and {columns[1]} are not in degrees.")
        position = rows["__position"].to_numpy()
        rows = rows.select(frame.columns)
        # Averages of longitudes need places on both sides of 180 degrees to be close in numbers.
        middle = Plane.around(latitude, longitude).longitude
        longitude = middle + (longitude - middle + 180) % 360 - 180
        kind, names, number = "place", None, None
        if shapes is not None:
            kind = by or "area"
            spots, spot = np.unique(
                np.column_stack([(longitude + 180) % 360 - 180, latitude]), axis=0,
                return_inverse=True,
            )  # fmt: skip
            found = find_areas(shapes, *spots.T)[spot.ravel()]
            inside = found >= 0
            rows, position = rows.filter(inside), position[inside]
            latitude, longitude = latitude[inside], longitude[inside]
            names = pl.Series([shapes[i].name for i in found[inside]], dtype=pl.String)
        elif by is not None:
            kind, names = by, rows[by].cast(pl.String).fill_null(MISSING)
        else:
            plane = Plane.around(latitude, longitude)
            number = gather(plane.place(latitude, longitude), MOST_PLACES)[1]
        without = frame.height - rows.height
        return cls(rows, position, kind, latitude, longitude, names, number, shapes, without)

    @property
    def keys(self) -> pl.Series:
        """What tells the places apart."""
        return pl.Series(self.number) if self.names is None else self.names

    def left_out(self) -> str:
        """A sentence for the foot of a map, or nothing."""
        why = "outside every area or have no location" if self.areas else "have no location"
        return f". {self.without:,} rows {why}" if self.without else ""


def place_effects(
    model: Model, data: Dataset | pl.DataFrame | Any, by: str | None, areas: Any
) -> tuple[pl.DataFrame, Places | None]:
    """The effect at each place. Without data, at the places that hold up the surface.

    ``trained`` is whether the place is inside the area that the surface was learned in.
    """
    saved = model.meta.get("spatial")
    if not saved:
        raise ValueError("This model has no surface. Fit it with ' + spatial'.")
    columns = saved["columns"]
    if data is None:
        if by is not None or areas is not None:
            raise ValueError(
                "Pass the data as well, such as the training set, to say what is where."
            )
        knots = model.terms.filter(pl.col("feature") == " and ".join(columns))
        spots = knots["level"].str.split(", ").list.to_struct(fields=columns).struct.unnest()
        table = spots.select(
            latitude=pl.col(columns[0]).cast(pl.Float64),
            longitude=pl.col(columns[1]).cast(pl.Float64),
            exposure_share=knots["exposure_share"],
        )
        found = None
    else:
        frame = data.frame if isinstance(data, Dataset) else data
        frame = frame if isinstance(frame, pl.DataFrame) else pl.from_pandas(frame)
        if absent := [name for name in columns if name not in frame.columns]:
            raise ValueError(f"The data has no {' or '.join(absent)} column.")
        found = Places.of(frame, columns, by, areas)
        weight = pl.Series(np.ones(found.frame.height))
        if model.exposure in found.frame.columns:
            weight = found.frame[model.exposure].cast(pl.Float64, strict=False).fill_null(0)
        rows = pl.DataFrame({
            found.kind: found.keys, "latitude": found.latitude, "longitude": found.longitude,
            "effect": model.place_effect(found.frame), "weight": weight,
        })  # fmt: skip
        # Places with no exposure, such as a list of postcodes, still have a middle.
        share = pl.col("weight") + 1e-9
        middles = [
            ((pl.col(name) * share).sum() / share.sum()).alias(name)
            for name in ("latitude", "longitude", "effect")
        ]
        table = rows.group_by(found.kind, maintain_order=True).agg(
            *middles, pl.len().alias("rows"), pl.col("weight").sum().alias("exposure")
        )
        if found.names is None:
            table = table.drop(found.kind)
        if model.exposure not in found.frame.columns:
            table = table.drop("exposure")
    spots = table["latitude"].to_numpy(), table["longitude"].to_numpy()
    if data is None:
        effect = pl.DataFrame({name: spot for name, spot in zip(columns, spots, strict=True)})
        table = table.with_columns(effect=model.place_effect(effect))
    table = table.with_columns(
        trained=pl.Series(within_training_area(saved, *spots)),
        longitude=(pl.col("longitude") + 180) % 360 - 180,
    )
    name = "difference" if model.objective.link == "identity" else "relativity"
    return table.rename({"effect": name}).sort(name, descending=True, maintain_order=True), found
