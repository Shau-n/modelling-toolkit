"""Directions for any engine that cannot keep them itself, as a correction when it predicts.

For each row, the engine predicts with the held feature moved to a few points of its range. The
closest values that keep the direction are found by isotonic regression, and the row's prediction is
read between the two points around its own value. With two or three held features, the points form a
grid, and every line of it is corrected in turn.

The direction then holds exactly, for every row and between the points as well, whatever the engine
is. The price is time: each row is predicted once for every point.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import replace

import numpy as np

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Fitted, Task
from modelling_toolkit.models.monotone import held, pool, repeat
from modelling_toolkit.models.objectives import Objective

POINTS = {1: 15, 2: 7, 3: 4}  # for each feature, by how many are held
_HELD = b"monotone "
_MOST_ROWS = 200_000  # to predict at once


class KeepsDirections:
    """Placed in front of an engine's class, unless it sets ``keeps_directions``.

    It does nothing when the task has no directions.
    """

    def fit(self, task: Task) -> Fitted:
        fitted = super().fit(task)
        if not (ways := held(task)):
            return fitted
        if len(ways) > max(POINTS):
            raise ValueError(
                f"This engine can only hold {max(POINTS)} features to directions, not {len(ways)}, "
                "because it is corrected as it predicts. Hold fewer, or use another engine."
            )
        grid = []
        for name, way in ways.items():
            values = task.inputs.numeric[name]
            known = values[~np.isnan(values)]
            if len(known):
                grid.append([name, way, _points(known, POINTS[len(ways)])])
        return replace(fitted, state=_HELD + json.dumps(grid).encode() + b"\n" + fitted.state)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        if not state.startswith(_HELD) or not inputs.n_rows:
            state = state.split(b"\n", 1)[1] if state.startswith(_HELD) else state
            return super().predict(state, inputs, encoding, objective)
        header, state = state.removeprefix(_HELD).split(b"\n", 1)
        grid = json.loads(header)
        # A gap has no place in the order, so it is one more point that is left as it is.
        axes = [
            [*points, *[np.nan] * bool(np.isnan(inputs.numeric[name]).any())]
            for name, _, points in grid
        ]
        cells = np.array(list(itertools.product(*axes)))
        size = max(_MOST_ROWS // len(cells), 1)
        found = []
        for start in range(0, inputs.n_rows, size):
            rows = np.zeros(inputs.n_rows, dtype=bool)
            rows[start : start + size] = True
            part = inputs.take(rows)
            moved = repeat(part, len(cells))
            for i, (name, *_) in enumerate(grid):
                moved.numeric[name] = np.tile(cells[:, i], part.n_rows)
            eta = objective.link_of(super().predict(state, moved, encoding, objective))
            found.append(_read(eta.reshape(part.n_rows, *map(len, axes)), grid, part))
        return objective.inverse_link(np.concatenate(found))


def _points(values: np.ndarray, count: int) -> list[float]:
    """Half at quantiles, and half at even distances, so that a long tail is followed too."""
    even = np.linspace(values.min(), values.max(), count - count // 2)
    inner = np.arange(1, count // 2 + 1) / (count // 2 + 1)
    return np.unique([*even, *np.quantile(values, inner, method="nearest")]).tolist()


def _read(values: np.ndarray, grid: list, inputs: Inputs) -> np.ndarray:
    """Correct each row's grid, and read it at the row's own values."""
    places = []
    for axis, (name, way, points) in enumerate(grid, 1):
        lines = np.moveaxis(values, axis, -1)
        ordered = lines[..., : len(points)]
        # Every point counts the same. How common it is overall says little about rows like this one
        ordered[:] = way * pool(way * ordered, np.ones(len(points)))
        own, last = inputs.numeric[name], len(points) - 1
        gap = np.isnan(own)
        position = np.interp(np.where(gap, points[0], own), points, np.arange(last + 1))
        lower = np.minimum(position.astype(int), max(last - 1, 0))
        share = np.where(gap, 0.0, position - lower)
        lower = np.where(gap, last + 1, lower)
        places.append(((lower, 1 - share), (np.where(share > 0, lower + 1, lower), share)))
    row = np.arange(len(values))
    total = np.zeros(len(values))
    for corner in itertools.product(*places):
        part = np.prod([share for _, share in corner], axis=0)
        total += part * values[(row, *(place for place, _ in corner))]
    return total
