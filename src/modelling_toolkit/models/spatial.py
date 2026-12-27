"""What ``+ spatial`` does: a smooth surface over a map, as a correction to any engine.

The engine is fitted without the coordinates and predicts rows it has not seen. The surface explains
what is left at each place, on the scale of the link. For counts and amounts, it is therefore a
multiplier for each location. If no surface helps, the engine gets the coordinates back.

There are two kinds. A thin plate spline is the smoothest surface that follows the data. Kriging,
here with an exponential covariance, expects places to be alike up to a certain distance. Both are
a penalised regression on the distances to a few hundred places, called knots. The kind, and how
smooth it is, are chosen by predicting whole places that were left out.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Task
from modelling_toolkit.models.feature_search import predict_unseen
from modelling_toolkit.models.interactions import is_worthwhile, working
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.models.ridge import dispersion, one_blas_thread

THIN_PLATE, KRIGING = "thin plate", "kriging"
METHODS = (THIN_PLATE, KRIGING)
MOST_KNOTS = 200
MOST_PLACES = 3000  # to learn from. Nearby locations are put together until there are no more.
LEAST_PLACES = 20
# What is tried: the typical size of the effects on the link scale and, for kriging, the range of
# the covariance. Distances are relative to the typical distance from the centre of the data.
SPREADS = (0.06, 0.12, 0.25, 0.5, 1.0, 2.0, 4.0)
RANGES = (0.2, 0.6, 2.0)
_FITS = 4
_FOLDS = 5
_MOST_STEPS = 25
_LONGEST_STEP = 2.0  # on the link scale, so that a bad start cannot overflow
_CLOSE = 1e-4
_FINEST = 1e-3
_CHUNK = 20_000
_LATITUDE = re.compile(r"(^|[\W_])lat$|latitude$", re.IGNORECASE)
_LONGITUDE = re.compile(r"(^|[\W_])(lon|lng|long)$|longitude$", re.IGNORECASE)


def add_surface(
    wanted: str | dict[str, Any],
    engine: Engine,
    task: Task,
    make_folds: Callable[[int], np.ndarray],
) -> tuple[dict[str, Any] | None, pl.DataFrame, str]:
    """What to save with the model, the effect at each knot, and a note. None if it adds nothing.

    ``make_folds`` numbers every row's fold.
    """
    columns, methods = read_options(wanted, list(task.inputs.numeric))
    if both := [name for name in columns if name in task.monotone]:
        raise ValueError(
            f"A surface goes up and down, so {both[0]} cannot also be held to one direction. "
            "Take it out of monotone, or leave out spatial."
        )
    folds = make_folds(_FITS)
    most = engine.checked_rows
    if most is not None and len(folds) > most:
        rows = np.zeros(len(folds), dtype=bool)
        rows[np.random.default_rng(task.seed).choice(len(folds), most, replace=False)] = True
        task, folds = task.take(rows), folds[rows]
    latitude, longitude = (task.inputs.numeric[name] for name in columns)
    known = ~np.isnan(latitude + longitude)
    for name, values, limit in zip(columns, (latitude, longitude), (90, 180), strict=True):
        if known.any() and np.abs(values[known]).max() > limit:
            raise ValueError(f"{name} goes past {limit}, so it is not in degrees.")
    plane = Plane.around(latitude[known], longitude[known]) if known.any() else None
    if plane is None or len(np.unique(plane.place(latitude, longitude)[known], axis=0)) < (
        LEAST_PLACES
    ):
        return None, pl.DataFrame(), f"No surface added: under {LEAST_PLACES} different places."

    inputs, encoding = leave_out(columns, task.inputs, task.encoding)
    others = replace(task, inputs=inputs, encoding=encoding)
    eta = task.objective.link_of(predict_unseen(engine, others, folds, interactions=True))[known]
    data = _Places(task.take(known), eta, plane.place(latitude, longitude)[known])
    basis, spread, explained, error = _choose(data, methods)
    low, high = (100 * (explained + side * 1.96 * error) for side in (-1, 1))
    gain = f"{100 * explained:.2f}% of deviance in places left out ({low:.2f} to {high:.2f})"
    if len(methods) > 1 and not is_worthwhile(explained, error):
        return None, pl.DataFrame(), f"No surface added: the best would explain {gain}."
    coefficients = data.solve(basis, basis.values(data.xy), spread)
    effect = basis.values(data.xy) @ coefficients
    saved = {
        "columns": columns,
        "plane": plane.to_dict(),
        **basis.to_dict(coefficients),
        # The engine has the right total already, so the surface only says how places differ.
        "average": float(np.average(effect, weights=data.information)),
        "low": data.xy.min(0).tolist(),
        "high": data.xy.max(0).tolist(),
        "limits": [float(effect.min()), float(effect.max())],
        "spread": spread,
        "level": 0.0,
        # The share of deviance explained in places left out, and the ends of its 95% range.
        "gain": [explained, *(explained + side * 1.96 * error for side in (-1, 1))],
    }
    note = f"Surface over {' and '.join(columns)} added by {basis.method}. It explains {gain}."
    return saved, _terms(saved, basis.knots, plane, data), note


def leave_out(columns: list[str], inputs: Inputs, encoding: Encoding) -> tuple[Inputs, Encoding]:
    """What the engine sees: everything but the coordinates, unless there is nothing else."""
    numeric = {name: item for name, item in encoding.numeric.items() if name not in columns}
    if not numeric and not encoding.categorical:
        return inputs, encoding
    values = {name: inputs.numeric[name] for name in numeric}
    return replace(inputs, numeric=values), Encoding(numeric, encoding.categorical)


def predict_with_surface(
    saved: dict[str, Any] | None,
    engine: Engine,
    state: bytes,
    inputs: Inputs,
    encoding: Encoding,
    objective: Objective,
) -> np.ndarray:
    """``engine.predict``, corrected for where each row is if the model has a surface."""
    if not saved:
        return engine.predict(state, inputs, encoding, objective)
    others = leave_out(saved["columns"], inputs, encoding)
    eta = objective.link_of(engine.predict(state, *others, objective))
    return objective.inverse_link(eta + surface_effect(saved, inputs.numeric) + saved["level"])


def match_total(saved: dict[str, Any], task: Task, expected: np.ndarray) -> dict[str, Any]:
    """Shift every prediction by the same amount on the scale of the link, to match the total.

    ``FitModel`` scales the total of counts and amounts, but probabilities cannot be scaled.
    """
    eta, level = task.objective.link_of(expected), 0.0
    for _ in range(_MOST_STEPS):
        slope, information = working(task, eta + level)
        step = slope.sum() / information.sum()
        level += step
        if abs(step) < _CLOSE**2:
            break
    return {**saved, "level": saved["level"] + float(level)}


def surface_effect(saved: dict[str, Any], numeric: dict[str, np.ndarray]) -> np.ndarray:
    """What to add to the linear predictor of each row. A row with no location gets 0.

    A place outside the training area is treated like the nearest point on its edge.
    """
    latitude, longitude = (numeric[name] for name in saved["columns"])
    effect = np.zeros(len(latitude))
    known = ~np.isnan(latitude + longitude)
    xy = Plane(**saved["plane"]).place(latitude[known], longitude[known])
    xy = np.clip(xy, saved["low"], saved["high"])
    places, position = np.unique(xy, axis=0, return_inverse=True)
    if len(places):
        effect[known] = _height(saved, places)[position.ravel()]
    return effect


def read_options(
    wanted: str | dict[str, Any], numeric: list[str]
) -> tuple[list[str], tuple[str, ...]]:
    """The latitude and longitude columns, and the kinds of surface to try."""
    options = dict(wanted) if isinstance(wanted, dict) else {"method": wanted}
    method, columns = options.pop("method", "auto"), options.pop("columns", None)
    if options or method not in ("auto", *METHODS):
        raise ValueError(
            f"spatial must be 'auto', {' or '.join(map(repr, METHODS))}, or a dictionary with "
            f"'method' and 'columns', not {wanted!r}."
        )
    if columns is None:
        columns = coordinate_columns(numeric)
        if columns is None:
            raise ValueError(
                "Cannot tell which columns are the latitude and longitude. Name them with params="
                "{'spatial': {'columns': ['latitude', 'longitude']}}. Both must be numbers that "
                "the model may use."
            )
    if isinstance(columns, str) or len(columns) != 2 or not set(columns) <= set(numeric):
        raise ValueError(
            f"spatial needs a latitude and a longitude column, not {columns!r}. Both must be "
            "numbers that the model may use."
        )
    return list(columns), METHODS if method == "auto" else (method,)


def coordinate_columns(names: list[str]) -> list[str] | None:
    """The latitude and longitude, by name, or None unless there is exactly one of each."""
    found = [[name for name in names if kind.search(name)] for kind in (_LATITUDE, _LONGITUDE)]
    return [each[0] for each in found] if [len(each) for each in found] == [1, 1] else None


def within_training_area(
    saved: dict[str, Any], latitude: np.ndarray, longitude: np.ndarray
) -> np.ndarray:
    """Whether each place is inside the box that the surface was learned in."""
    xy = Plane(**saved["plane"]).place(latitude, longitude)
    low, high = np.array(saved["low"]) - _CLOSE, np.array(saved["high"]) + _CLOSE
    return ((xy >= low) & (xy <= high)).all(1)


@dataclass(frozen=True)
class Plane:
    """A flat map around the data. ``size`` is the typical distance from its centre, in degrees."""

    latitude: float
    longitude: float
    size: float = 1.0

    @classmethod
    def around(cls, latitude: np.ndarray, longitude: np.ndarray) -> Plane:
        turn = np.exp(1j * np.radians(longitude)).mean()  # an average that can cross 180 degrees
        middle = cls(float(latitude.mean()), float(np.degrees(np.angle(turn))))
        size = np.sqrt((middle.place(latitude, longitude) ** 2).sum(1).mean())
        return cls(middle.latitude, middle.longitude, float(size) or 1.0)

    def place(self, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
        east = (longitude - self.longitude + 180) % 360 - 180
        east = east * np.cos(np.radians(self.latitude))
        return np.column_stack([east, latitude - self.latitude]) / self.size

    def degrees(self, xy: np.ndarray) -> np.ndarray:
        """Latitude and longitude, from places on the map."""
        east = xy[:, 0] * self.size / np.cos(np.radians(self.latitude))
        longitude = (east + self.longitude + 180) % 360 - 180
        return np.column_stack([xy[:, 1] * self.size + self.latitude, longitude])

    def to_dict(self) -> dict[str, float]:
        return dict(vars(self))


class _Basis:
    """Columns whose weighted sum is a surface: a plane or a level, then the penalised ones."""

    def __init__(self, method: str, knots: np.ndarray, reach: float | None = None) -> None:
        self.method, self.knots, self.reach = method, knots, reach
        between = _kernel(method, _distances(knots, knots), reach)
        trend = _trend(method, knots)
        if method == THIN_PLATE:
            # The bending energy only counts what a plane cannot explain.
            rest = np.linalg.qr(trend, mode="complete")[0][:, trend.shape[1] :]
        else:
            rest = np.eye(len(knots))
        energy, directions = np.linalg.eigh(rest.T @ between @ rest)
        kept = energy > energy.max() * 1e-9
        self._turn = rest @ directions[:, kept] / np.sqrt(energy[kept])
        # The same spread should mean the same size of effect for every kind of surface.
        self._turn /= np.sqrt(((between @ self._turn) ** 2).sum(1).mean())
        self.free = trend.shape[1]

    def values(self, xy: np.ndarray) -> np.ndarray:
        near = _kernel(self.method, _distances(xy, self.knots), self.reach)
        return np.hstack([_trend(self.method, xy), near @ self._turn])

    def to_dict(self, coefficients: np.ndarray) -> dict[str, Any]:
        return {
            "method": self.method,
            "reach": self.reach,
            "knots": self.knots.tolist(),
            "trend": coefficients[: self.free].tolist(),
            "weights": (self._turn @ coefficients[self.free :]).tolist(),
        }


class _Places:
    """The rows of a task, put together by place."""

    def __init__(self, task: Task, eta: np.ndarray, xy: np.ndarray) -> None:
        self.task, self.eta = task, eta
        self.xy, self.row = gather(xy)
        self.weight = np.bincount(self.row, task.weight)
        self.information = np.bincount(self.row, working(task, eta)[1])
        self._dispersion = dispersion(task)

    def solve(
        self,
        basis: _Basis,
        values: np.ndarray,
        spread: float,
        without: np.ndarray | None = None,
        start: np.ndarray | None = None,
    ) -> np.ndarray:
        """The coefficients of a surface, by Newton's method. ``without`` marks places to skip."""
        used = np.ones(len(values)) if without is None else np.where(without, 0.0, 1.0)
        penalty = np.full(values.shape[1], self._dispersion / spread**2)
        penalty[: basis.free] = 1e-6 * self.weight.sum()  # only for places that are all in a line
        found = np.zeros(values.shape[1]) if start is None else start
        for _ in range(_MOST_STEPS):
            slope, information = working(self.task, self.eta + (values @ found)[self.row])
            slope, information = (
                used * np.bincount(self.row, part) for part in (slope, information)
            )
            curve = (values.T * information) @ values + np.diag(penalty)
            step = np.linalg.solve(curve, values.T @ slope - penalty * found)
            largest = np.abs(values @ step).max()
            found = found + step * min(1.0, _LONGEST_STEP / max(largest, _CLOSE))
            if largest < _CLOSE:
                break
        return found

    def losses(self, effect: np.ndarray | float) -> np.ndarray:
        """The deviance of each place, with an effect for each added to the engine's prediction."""
        eta = self.eta + np.broadcast_to(effect, len(self.weight))[self.row]
        task = self.task
        mean = task.objective.inverse_link(eta)
        return np.bincount(self.row, task.weight * task.objective.unit_deviance(task.target, mean))


@one_blas_thread()
def _choose(data: _Places, methods: tuple[str, ...]) -> tuple[_Basis, float, float, float]:
    """The surface that best predicts places it has not seen, and how smooth it is.

    Also the share of deviance that it explains there, and the standard error of that share.
    """
    rng = np.random.default_rng(data.task.seed)
    count = len(data.xy)
    knots = data.xy[np.sort(rng.permutation(count)[:MOST_KNOTS])]
    folds = rng.permutation(count) % _FOLDS
    before = data.losses(0.0)
    best, lowest = None, np.inf
    for method in methods:
        for reach in RANGES if method == KRIGING else (None,):
            basis = _Basis(method, knots, reach)
            values = basis.values(data.xy)
            effects = np.empty((len(SPREADS), count))
            for fold in range(_FOLDS):
                held, found = folds == fold, None
                for i, spread in enumerate(SPREADS):
                    found = data.solve(basis, values, spread, held, found)
                    effects[i, held] = values[held] @ found
            for spread, effect in zip(SPREADS, effects, strict=True):
                after = data.losses(effect)
                if after.sum() < lowest:
                    best, lowest = (basis, spread, before - after), after.sum()
    basis, spread, gains = best
    task = data.task
    average = np.average(task.target, weights=task.weight)
    baseline = task.weight @ task.objective.unit_deviance(
        task.target, np.full(len(task.target), average)
    )
    return basis, spread, float(gains.sum() / baseline), float(np.sqrt(gains @ gains) / baseline)


def gather(xy: np.ndarray, most: int = MOST_PLACES) -> tuple[np.ndarray, np.ndarray]:
    """The different places, and which one each row is at. Close ones are put together if many."""
    places, row = np.unique(xy, axis=0, return_inverse=True)
    row, side = row.ravel(), _FINEST
    count = np.bincount(row)
    first = places
    while len(places) > most:
        cells, cell = np.unique(np.round(first / side), axis=0, return_inverse=True)
        if len(cells) <= most:
            cell = cell.ravel()
            size = np.bincount(cell, count)
            places = np.column_stack([np.bincount(cell, count * v) / size for v in first.T])
            row = cell[row]
        side *= 1.4
    return places, row


def _distances(one: np.ndarray, two: np.ndarray) -> np.ndarray:
    return np.sqrt(((one[:, None] - two[None]) ** 2).sum(-1))


def _kernel(method: str, distance: np.ndarray, reach: float | None) -> np.ndarray:
    if method == KRIGING:
        return np.exp(-distance / reach)
    return distance**2 * np.log(np.maximum(distance, 1e-300))


def _trend(method: str, xy: np.ndarray) -> np.ndarray:
    level = np.ones((len(xy), 1))
    return np.hstack([level, xy]) if method == THIN_PLATE else level


def _height(saved: dict[str, Any], places: np.ndarray) -> np.ndarray:
    """The saved surface at places on the map."""
    knots, weights = np.array(saved["knots"]), np.array(saved["weights"])
    height = _trend(saved["method"], places) @ np.array(saved["trend"])
    for start in range(0, len(places), _CHUNK):
        part = slice(start, start + _CHUNK)
        distance = _distances(places[part], knots)
        height[part] += _kernel(saved["method"], distance, saved["reach"]) @ weights
    return np.clip(height, *saved["limits"]) - saved["average"]


def _terms(saved: dict[str, Any], knots: np.ndarray, plane: Plane, data: _Places) -> pl.DataFrame:
    """The effect at each knot, with the share of exposure that is nearest to it."""
    nearest = _distances(data.xy, knots).argmin(1)
    share = np.bincount(nearest, data.weight, len(knots)) / data.weight.sum()
    terms = pl.DataFrame({
        "feature": " and ".join(saved["columns"]),
        "level": [f"{a:.4f}, {b:.4f}" for a, b in plane.degrees(knots)],
        "exposure_share": share,
        "coefficient": _height(saved, knots),
    })  # fmt: skip
    if data.task.objective.link != "identity":
        terms = terms.with_columns(relativity=pl.col("coefficient").exp())
    return terms
