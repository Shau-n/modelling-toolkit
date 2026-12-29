"""Hold features to one direction, so that raising one never lowers, or never raises, a prediction.

``{"BonusMalus": "increasing"}`` says that a higher bonus-malus may not lower the prediction of any
row, whatever its other features. Each engine keeps this in the best way it has:

- The GLM and GAM solve for the best curves that keep the direction.
- Boosting refuses any split that would break it. EBM's curves are corrected once they are fitted.
- Networks add up steps that cannot be negative.
- Any other engine is corrected when it predicts. See ``projection.py``.

What is added to an engine with ``+`` keeps it too. ``check`` then tests the finished model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from modelling_toolkit.core.checks import did_you_mean, expect_columns
from modelling_toolkit.models.encoding import Encoding, Inputs

if TYPE_CHECKING:
    from modelling_toolkit.models.engines import Task

INCREASING, DECREASING = "increasing", "decreasing"
SIGNS = {INCREASING: 1, DECREASING: -1}
OWN_NAME = "monotone_constraints"  # what the libraries call it
# How far a prediction may go the wrong way, on the link scale, and still be rounding
TOLERANCE = 1e-4
SMALL = 0.01  # an effect that moves predictions by less than this, on the link scale, is hardly one
_ROWS, _POINTS = 200, 25
_FEW_ROWS, _FEW_POINTS = 10, 8  # for engines that are slow to score


def read_directions(wanted: Any) -> dict[str, int]:
    """1 for a feature that may only raise predictions, and -1 for one that may only lower them."""
    if wanted is None or wanted is False:
        return {}
    if not isinstance(wanted, Mapping):
        raise ValueError(
            "monotone must be a dictionary of features and directions, such as "
            f"{{'BonusMalus': 'increasing'}}, not {wanted!r}."
        )
    if wrong := [
        name for name, way in wanted.items() if not isinstance(way, str) or way not in SIGNS
    ]:
        way = wanted[wrong[0]]
        hint = did_you_mean(way, SIGNS) if isinstance(way, str) else ""
        raise ValueError(
            f"{wrong[0]} must be 'increasing' or 'decreasing' in monotone, not {way!r}.{hint}"
        )
    return {name: SIGNS[way] for name, way in wanted.items()}


def words(directions: dict[str, int]) -> dict[str, str]:
    """The opposite of ``read_directions``."""
    return {name: INCREASING if way > 0 else DECREASING for name, way in directions.items()}


def share_directions(
    shared: Any, params: dict[str, Any], features: list[str], used: list[str]
) -> dict[str, Any]:
    """Give a model the directions that several models share, unless it has its own.

    A model that leaves a feature out has no direction to keep for it.
    """
    if "monotone" in params or not read_directions(shared):
        return params
    kept = {name: way for name, way in shared.items() if name in used or name not in features}
    return {**params, "monotone": kept} if kept else params


def check_directions(params: dict[str, Any], columns: list[str], used: list[str]) -> None:
    """Stop if a direction could not be kept, before anything is fitted."""
    directions = read_directions(params.get("monotone"))
    if not directions:
        return
    # In a combination, the library's own option is one part's, as "xgboost.monotone_constraints"
    if own := [name for name in params if name.rpartition(".")[2] == OWN_NAME]:
        raise ValueError(f"Pass monotone or the library's own {own[0]}, not both.")
    made = params.get("features") or []
    made = [] if isinstance(made, str) else list(made)
    expect_columns([name for name in directions if name not in made], columns)
    if absent := [name for name in directions if name not in used and name not in made]:
        raise ValueError(
            f"monotone names {absent[0]}, which this model does not use. Leave it out of monotone, "
            "or allow the column."
        )


def check_types(directions: dict[str, int], frame: pl.DataFrame) -> None:
    for name in directions:
        if name in frame.columns and frame[name].dtype in (pl.String, pl.Categorical, pl.Enum):
            raise ValueError(
                f"{name} is a category, so it has no direction to keep. If its levels have an "
                "order, add a column with their position as a number, and name that in monotone."
            )


def check_parts(directions: dict[str, int], made: Mapping[str, Iterable[str]]) -> None:
    """Stop if a feature made from others is built on one that has a direction."""
    for name, columns in made.items():
        if both := [column for column in columns if column in directions]:
            raise ValueError(
                f"{name!r} also changes with {both[0]}, so {both[0]} could not be held to one "
                f"direction. Leave out one of them, or name {name!r} in monotone instead."
            )


def held(task: Task) -> dict[str, int]:
    """The features that this engine must hold, and their directions."""
    return {name: way for name, way in task.monotone.items() if name in task.encoding.numeric}


def signs(task: Task) -> list[int]:
    """One number for each feature in order, as the libraries want it. 0 is free."""
    ways = held(task)
    return [ways.get(name, 0) for name in task.encoding.features]


def pool(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The closest values, by weighted squares, that never fall along the last axis.

    This is isotonic regression for many rows at once, by its min-max formula. It keeps the order of
    rows: if one is nowhere below another, neither is its result. So features can be done in turn.
    """
    size = values.shape[-1]
    totals = np.cumsum(values * weight, axis=-1)
    weights = np.cumsum(weight)
    found = np.full(values.shape, -np.inf)
    for first in range(size):
        before = (totals[..., first - 1 : first], weights[first - 1]) if first else (0.0, 0.0)
        averages = (totals[..., first:] - before[0]) / (weights[first:] - before[1])
        lowest = np.minimum.accumulate(averages[..., ::-1], axis=-1)[..., ::-1]
        np.maximum(found[..., first:], lowest, out=found[..., first:])
    return found


def check(
    predict: Callable[[Inputs], np.ndarray],
    inputs: Inputs,
    encoding: Encoding,
    directions: dict[str, int],
    *,
    seed: int,
    slow: bool,
) -> list[str]:
    """Test the finished model: move each feature through its range on some rows, with the others
    fixed.

    ``predict`` returns the linear predictor. Stops if a direction is broken, and returns a note for
    each feature that has been left with hardly any effect.
    """
    most, points = (_FEW_ROWS, _FEW_POINTS) if slow else (_ROWS, _POINTS)
    notes = []
    chosen = np.zeros(inputs.n_rows, dtype=bool)
    rng = np.random.default_rng(seed)
    chosen[rng.choice(inputs.n_rows, min(most, inputs.n_rows), replace=False)] = True
    some = inputs.take(chosen)
    for name, way in directions.items():
        if name not in encoding.numeric:
            continue  # left out, because it does not vary
        values = inputs.numeric[name]
        known = values[~np.isnan(values)]
        if not len(known):
            continue
        steps = np.unique(np.quantile(known, np.linspace(0, 1, points)))
        moved = repeat(some, len(steps))
        moved.numeric[name] = np.tile(steps, some.n_rows)
        path = way * predict(moved).reshape(some.n_rows, len(steps))
        worst = float(np.max(-np.diff(path, axis=1), initial=0.0))
        word = INCREASING if way > 0 else DECREASING
        if worst > TOLERANCE:
            raise RuntimeError(
                f"The model was told to keep {name} {word}, but on some rows it goes the other way "
                f"by {worst:.2g} on the link scale. Do not use it, and report this as a fault."
            )
        if float(np.mean(path[:, -1] - path[:, 0])) < SMALL:
            notes.append(
                f"{name} has almost no effect when it is held {word}, so the data may point the "
                "other way. Compare this model with one that is free."
            )
    return notes


def repeat(inputs: Inputs, times: int) -> Inputs:
    """Each row several times over, one after the other."""
    return Inputs(
        {name: np.repeat(values, times) for name, values in inputs.numeric.items()},
        {name: np.repeat(values, times) for name, values in inputs.codes.items()},
        inputs.n_rows * times,
    )
