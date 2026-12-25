"""Shapes for maps, such as the boundary of each postcode. This file does not load matplotlib."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_CHUNK = 4_000_000  # comparisons of a point with an edge to make at once


@dataclass(frozen=True)
class Area:
    """A named area. Each ring is a boundary as longitude and latitude, and holes are rings too."""

    name: str
    rings: list[np.ndarray]

    def holds(self, longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
        """Whether each point is inside: a line from it crosses the boundary an odd number of times.
        """  # fmt: skip
        starts = np.concatenate([ring[:-1] for ring in self.rings])
        ends = np.concatenate([ring[1:] for ring in self.rings])
        low, high = starts.min(0), starts.max(0)
        inside = np.zeros(len(longitude), dtype=bool)
        near = np.flatnonzero(
            (longitude >= low[0]) & (longitude <= high[0])
            & (latitude >= low[1]) & (latitude <= high[1])
        )  # fmt: skip
        step = max(1, _CHUNK // len(starts))
        for part in (near[i : i + step] for i in range(0, len(near), step)):
            x, y = longitude[part, None], latitude[part, None]
            across = (starts[:, 1] > y) != (ends[:, 1] > y)
            rise = np.where(ends[:, 1] == starts[:, 1], 1, ends[:, 1] - starts[:, 1])
            meets = starts[:, 0] + (y - starts[:, 1]) / rise * (ends[:, 0] - starts[:, 0])
            inside[part] = (across & (x < meets)).sum(1) % 2 == 1
        return inside


def read_areas(given: Any, name: str | None = None) -> list[Area]:
    """Read areas from a GeoJSON file, its contents, or a geopandas table.

    ``name`` is the property that names each area. By default, it is one that is different for every
    area, and has "name" in its own name if possible. Areas with the same name become one.
    """
    if isinstance(given, str | Path):
        given = json.loads(Path(given).read_text(encoding="utf-8"))
    given = getattr(given, "__geo_interface__", given)
    features = given.get("features") if isinstance(given, Mapping) else None
    if not features:
        raise ValueError(
            "areas must be GeoJSON with a list of features: the path of a .geojson file, its "
            "contents, or a geopandas table."
        )
    features = [f for f in features if (f.get("geometry") or {}).get("type") in _SHAPES]
    if not features:
        raise ValueError("areas has no polygons, so there is nothing to shade.")
    found: dict[str, list[np.ndarray]] = {}
    for label, feature in zip(_names(features, name), features, strict=True):
        found.setdefault(label, []).extend(_rings(feature["geometry"]))
    furthest = np.max([np.abs(ring).max(0) for rings in found.values() for ring in rings], axis=0)
    if furthest[0] > 180 or furthest[1] > 90:
        raise ValueError(
            "The areas are not in degrees of longitude and latitude. In geopandas, use "
            "areas.to_crs(4326)."
        )
    return [Area(label, rings) for label, rings in found.items()]


def find_areas(areas: list[Area], longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """The position of the area that each point is in, or -1. The first wins if they overlap."""
    found = np.full(len(longitude), -1)
    for i, area in enumerate(areas):
        left = np.flatnonzero(found < 0)
        found[left[area.holds(longitude[left], latitude[left])]] = i
    if len(found) and (found < 0).all():
        raise ValueError("None of the places is inside any of the areas. Are they the right ones?")
    return found


_SHAPES = ("Polygon", "MultiPolygon")


def _rings(geometry: Mapping[str, Any]) -> Iterator[np.ndarray]:
    shapes = geometry["coordinates"]
    for shape in [shapes] if geometry["type"] == "Polygon" else shapes:
        for ring in shape:
            points = np.array([point[:2] for point in ring], dtype=float)
            if len(points) > 2:
                yield points if (points[0] == points[-1]).all() else np.vstack([points, points[:1]])


def _names(features: list[Mapping[str, Any]], name: str | None) -> list[str]:
    held = [feature.get("properties") or {} for feature in features]
    known = list(dict.fromkeys(key for properties in held for key in properties))
    if name is not None:
        if name not in known:
            raise ValueError(f"The areas have no property {name!r}. They have {', '.join(known)}.")
        return [str(properties.get(name)) for properties in held]
    different = [
        key for key in known
        if all(isinstance(properties.get(key), str | int) for properties in held)
        and len({properties[key] for properties in held}) == len(held)
    ]  # fmt: skip
    if not different:
        return [f"Area {i + 1}" for i in range(len(held))]
    chosen = next((key for key in different if "name" in key.lower()), different[0])
    return [str(properties[chosen]) for properties in held]
