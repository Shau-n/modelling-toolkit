"""Interactions for any engine, as corrections to its predictions.

The engine predicts rows it was not fitted on. ``interactions.py`` finds the pairs of features that
explain its errors, and their effects are added to its predictions on the scale of the link. For
counts and amounts, each effect is therefore a multiplier.

Every registered engine gets this. One that has a better way of its own, as the GLM does, sets
``own_interactions = True`` and reads ``params["interactions"]`` itself.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Fitted, Task
from modelling_toolkit.models.interactions import (
    KNOT_QUANTILES,
    Axis,
    cells,
    describe,
    describe_search,
    divide,
    find_pairs,
    fit_surfaces,
    interaction_effect,
    is_worthwhile,
    make_axes,
    named_pairs,
    place_knots,
    separate,
    shares,
)
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.models.ridge import Fitting

PRIOR_SD = 1.0
_FOLDS = 5
_CORRECTED = b"corrected "


class WithInteractions:
    """Placed in front of an engine's class. It does nothing unless interactions are asked for.

    An engine may name cheaper settings in ``quick``, for the extra fits that the search needs.
    """

    def fit(self, task: Task) -> Fitted:
        params = dict(task.params)
        wanted = params.pop("interactions", None)
        task = replace(task, params=params)
        if not wanted:
            return super().fit(task)
        numbers = task.inputs.numeric.items()
        curves = {name: place_knots(values, KNOT_QUANTILES) for name, values in numbers}
        axes = make_axes(task.encoding, curves)
        pairs = named_pairs(wanted, axes)  # before the slow part, in case one is misspelt

        fitted = super().fit(task)
        folds, scored = divide(task)
        eta = self._unseen(task, folds, by_time=len(scored) == 1)
        found, tables, total = [], [], 0.0
        if eta is not None:
            limits = eta.min(), eta.max()
            found = find_pairs(axes, task, eta, limits, folds, scored, pairs, strict=True)
        if found:
            sides = [(axes[pair.first], axes[pair.second]) for pair in found]
            total, error = _check(task, eta, sides, folds, scored)
            if pairs is None and not is_worthwhile(total, error):
                found = []
            else:
                tables = _learn(task, eta, sides)
        terms = [fitted.terms, *(cells(*table, task).drop("is_base") for table in tables)]
        terms = pl.concat(terms, how="diagonal")
        if tables and task.objective.link != "identity":
            terms = terms.with_columns(relativity=pl.col("coefficient").exp())
        return replace(
            fitted,
            state=_join([describe(*table) for table in tables], fitted.state),
            terms=terms,
            info={**fitted.info, "interactions": [pair.as_row() for pair in found]},
            notes=[*fitted.notes, describe_search(found, pairs is not None, total)],
        )

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        tables, state = separate_pairs(state)
        expected = super().predict(state, inputs, encoding, objective)
        if not tables:
            return expected
        effect = sum(interaction_effect(table, inputs) for table in tables)
        return objective.inverse_link(objective.link_of(expected) + effect)

    def _predict(self, fitted: Fitted, task: Task) -> np.ndarray:
        return super().predict(fitted.state, task.inputs, task.encoding, task.objective)

    def _unseen(self, task: Task, folds: np.ndarray, by_time: bool) -> np.ndarray | None:
        """The linear predictor for each row, from fits without its fold. None if one cannot fit.

        With dates, rows are left out at random, and the latest of the rest still stop the fit.
        """
        task = replace(task, params={**task.params, **self.quick})
        if by_time:
            folds = np.random.default_rng(task.seed).integers(_FOLDS, size=len(folds))
        eta = np.empty(len(folds))
        for fold in range(_FOLDS):
            held = folds == fold
            if held.all() or np.ptp(task.target[~held]) == 0:
                return None
            if not held.any():
                continue

            def others(number: int = 0, fold: int = fold) -> np.ndarray:
                """Rows for early stopping, which cannot be the ones left out."""
                return task.validation(
                    number if by_time else (fold + 1 + number % (_FOLDS - 1)) % _FOLDS
                )

            fitted = super().fit(replace(task, validation=others).take(~held))
            eta[held] = task.objective.link_of(self._predict(fitted, task.take(held)))
        return eta


def _learn(
    task: Task, eta: np.ndarray, sides: list[tuple[Axis, Axis]], without: np.ndarray | None = None
) -> list[tuple[Axis, Axis, np.ndarray]]:
    """The effects of all pairs together, given what the engine predicts."""
    _, surfaces = fit_surfaces(Fitting(task, PRIOR_SD, {}), [], sides, without, offset=eta)
    tables = []
    for (first, second), effects in zip(sides, surfaces, strict=True):
        ours, theirs, joint = separate(effects, shares(first, second, task))
        # The effect of one feature alone is left out, because the engine could have used it and did
        # not. The exception is a feature held to one direction. Without its own effect, the pair
        # could break the direction.
        if first.feature in task.monotone:
            joint = joint + ours[:, None]
        if second.feature in task.monotone:
            joint = joint + theirs
        tables.append((first, second, joint))
    return tables


def _check(
    task: Task,
    eta: np.ndarray,
    sides: list[tuple[Axis, Axis]],
    folds: np.ndarray,
    scored: list[int],
) -> tuple[float, float]:
    """The share of deviance that the pairs explain together on other rows, and its error."""

    def losses(eta: np.ndarray) -> np.ndarray:
        mean = task.objective.inverse_link(eta)
        return task.weight * task.objective.unit_deviance(task.target, mean)

    after = eta.copy()
    for fold in scored:
        held = folds == fold
        tables = [describe(*table) for table in _learn(task, eta, sides, without=held)]
        rows = task.inputs.take(held)
        after[held] += sum(interaction_effect(table, rows) for table in tables)
    judged = np.isin(folds, scored)
    average = np.average(task.target, weights=task.weight)
    baseline = losses(task.objective.link_of(np.full(len(eta), average)))[judged].sum()
    gains = (losses(eta) - losses(after))[judged]
    return float(gains.sum() / baseline), float(np.sqrt(np.sum(gains**2)) / baseline)


def _join(tables: list[dict[str, Any]], state: bytes) -> bytes:
    if not tables:
        return state
    return _CORRECTED + json.dumps(tables).encode() + b"\n" + state


def separate_pairs(state: bytes) -> tuple[list[dict[str, Any]], bytes]:
    if not state.startswith(_CORRECTED):
        return [], state
    header, state = state.removeprefix(_CORRECTED).split(b"\n", 1)
    return json.loads(header), state
