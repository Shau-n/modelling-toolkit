"""Parts of a map that are large enough to compare actual with expected."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from modelling_toolkit.models.places import Places
from modelling_toolkit.models.spatial import coordinate_columns

MOST_PARTS, FEWEST_PARTS = 40, 4
ENOUGH = 30  # independent claims to expect in each part, which gives A/E to within about 40%
_ENOUGH_ROWS = 200  # the same, for a target that can be negative
PART = "part"


@dataclass(frozen=True)
class Spots:
    """What to draw: a dot for each place, with the name of the row of the table it belongs to."""

    kind: str
    table: pl.DataFrame
    places: Places

    def middles(self) -> pl.DataFrame:
        """The middle of each part or named place, and how many places are in each part."""
        share = pl.col("weight") / pl.col("weight").sum()
        # Longitudes on both sides of 180 degrees have to be averaged around the circle.
        turn = pl.col("longitude").radians()
        east, north = (turn.sin() * share).sum(), (turn.cos() * share).sum()
        count = {"places": pl.len()} if self.kind == PART else {}
        return self.table.group_by("name", maintain_order=True).agg(
            (pl.col("latitude") * share).sum(),
            longitude=pl.arctan2(east, north).degrees(),
            **count,
        ).rename({"name": self.kind})  # fmt: skip


def find_coordinates(columns: Sequence[str] | None, used: list[str] | None, names: list[str]):
    """The latitude and longitude: those given, then those of the model's surface, then by name."""
    if columns is None:
        columns = used or coordinate_columns(names)
        if columns is None:
            raise ValueError(
                "Cannot tell which columns are the latitude and longitude. Name them with columns="
                "['latitude', 'longitude']."
            )
    if isinstance(columns, str) or len(columns) != 2 or not set(columns) <= set(names):
        raise ValueError(f"columns must be a latitude and a longitude in the data, not {columns!r}")
    return list(columns)


def parts_for(expected: float, variance: float, rows: int, signed: bool) -> int:
    """How many parts have enough data in each. ``variance`` is that of the actual total."""
    if signed:
        enough = rows / _ENOUGH_ROWS
    else:
        enough = expected**2 / variance / ENOUGH if variance > 0 else 0
    return int(np.clip(enough, FEWEST_PARTS, MOST_PARTS))


def spots_and_names(places: Places, weight: np.ndarray, parts: int) -> tuple[Spots, pl.Series]:
    """The dots to draw, and the part or name of every row that has a location."""
    rows = pl.DataFrame({
        "key": places.keys, "latitude": places.latitude, "longitude": places.longitude,
        "weight": weight,
    })  # fmt: skip
    middle = [((pl.col(n) * pl.col("weight")).sum() / pl.col("weight").sum()).alias(n)
              for n in ("latitude", "longitude")]  # fmt: skip
    spots = rows.group_by("key", maintain_order=True).agg(*middle, pl.col("weight").sum())
    if places.names is not None:
        kind, names = places.kind, places.names
        spots = spots.with_columns(name="key")
    else:
        kind = PART
        shrink = np.cos(np.radians(spots["latitude"].mean()))
        xy = np.column_stack([spots["longitude"].to_numpy() * shrink, spots["latitude"].to_numpy()])
        part = cut(xy, spots["weight"].to_numpy(), parts)
        spots = spots.with_columns(name=pl.Series(part + 1).cast(pl.String))
        names = rows.join(spots.select("key", "name"), on="key", maintain_order="left")["name"]
    spots = spots.with_columns(longitude=(pl.col("longitude") + 180) % 360 - 180)
    return Spots(kind, spots.drop("key"), places), names


def cut(xy: np.ndarray, weight: np.ndarray, parts: int) -> np.ndarray:
    """Number the part that each place is in. Parts are boxes with about the same weight.

    The map is cut in two across its longer side, then each half again, until there are enough.
    """
    found = np.zeros(len(xy), dtype=int)
    waiting = [(np.arange(len(xy)), parts)]
    done = 0
    while waiting:
        rows, count = waiting.pop()
        side = int(np.argmax(np.ptp(xy[rows], axis=0)))
        if count <= 1 or np.ptp(xy[rows, side]) == 0:
            found[rows] = done
            done += 1
            continue
        rows = rows[np.argsort(xy[rows, side], kind="stable")]
        first = count // 2
        running = np.cumsum(weight[rows]) - weight[rows] / 2
        at = int(np.searchsorted(running, running[-1] * first / count))
        at = min(max(at, 1), len(rows) - 1)
        waiting += [(rows[at:], count - first), (rows[:at], first)]
    return found
