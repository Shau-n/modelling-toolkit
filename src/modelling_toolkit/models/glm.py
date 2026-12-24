"""Generalised linear models, fitted with glum.

Numeric features enter as piecewise-linear curves through a few quantile knots, flat beyond the
outer ones. This follows a bent age curve without hand-made bands, and does not extrapolate.

A light ridge penalty plays the part of credibility: it is a normal prior on every effect, with
standard deviation ``prior_sd`` on the link scale. Thin levels move towards the average and well
supported ones hardly change.

Two-way interactions are added if they predict rows they were not learned from. See
``interactions.py`` for how they are found.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Fitted, Task, engine
from modelling_toolkit.models.interactions import (
    CELL_SD,
    Axis,
    Found,
    describe,
    find_pairs,
    interaction_effect,
    label,
    make_axes,
    named_pairs,
    separate,
    surface,
)
from modelling_toolkit.models.objectives import Objective

KNOT_QUANTILES = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
PRIOR_SD = 1.0
INTERACTION_SD = 0.5  # weaker evidence than a main effect, so shrunk harder
MISSING = "(missing)"


@engine("glm")
class Glm:
    library = "glum"

    def fit(self, task: Task) -> Fitted:
        params = dict(task.params)
        quantiles = params.pop("knot_quantiles", KNOT_QUANTILES)
        prior_sd = params.pop("prior_sd", PRIOR_SD)
        wanted = params.pop("interactions", "auto")

        blocks, owners, curves = _main_effects(task, quantiles)
        fitting = _Fitting(task, prior_sd, params)
        model = fitting.fit(blocks)
        found: list[Found] = []
        notes, tables = [], []
        if wanted == "auto" or wanted:
            axes = make_axes(task.encoding, curves)
            pairs = None if wanted == "auto" else named_pairs(wanted, axes)
            found = _find(task, fitting, blocks, owners, model, axes, pairs)
            notes.append(_note(found, chosen=pairs is not None))
        if found:
            model, tables = _with_surfaces(task, fitting, blocks, axes, found)
        main = model.coef_[: len(owners)].copy()
        for i, (first, second, effects) in enumerate(tables):
            # Each feature's own coefficients carry its average effect, so that a combination only
            # shows how it differs. Predictions are unchanged.
            ours, theirs, joint = separate(effects, _shares(first, second, task))
            main[owners == first.feature] += first.spread(ours, _learned(first, task))
            main[owners == second.feature] += second.spread(theirs, _learned(second, task))
            tables[i] = first, second, joint
        effects = {name: main[owners == name] for name in dict.fromkeys(owners.tolist())}
        state, terms = _rebase(float(model.intercept_), effects, curves, task)
        if tables:
            state["interactions"] = [describe(*table) for table in tables]
            terms = pl.concat([terms, *(_cells(*table, task) for table in tables)])
        if task.objective.link != "identity":
            terms = terms.with_columns(relativity=pl.col("coefficient").exp())
        info = {
            "alpha": fitting.alpha(task.weight),
            "prior_sd": prior_sd, "iterations": int(model.n_iter_),
            "interactions": [pair.as_row() for pair in found],
        }  # fmt: skip
        return Fitted(json.dumps(state).encode(), terms, info, notes)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        saved = json.loads(state)
        eta = np.full(inputs.n_rows, saved["intercept"])
        for name, curve in saved["numeric"].items():
            values = inputs.numeric[name]
            effect = np.interp(values, curve["knots"], curve["effects"])
            eta += np.where(np.isnan(values), curve["unknown"], effect)
        for name, effects in saved["categorical"].items():
            eta += np.array(effects)[inputs.codes[name]]  # -1 picks the last, "unknown"
        for pair in saved.get("interactions", []):
            eta += interaction_effect(pair, inputs)
        return objective.inverse_link(eta)


class _Fitting:
    """Fits glum to blocks of columns, with the settings that every fit shares."""

    def __init__(self, task: Task, prior_sd: float, params: dict[str, Any]) -> None:
        self.task, self.prior_sd, self.params = task, prior_sd, params
        self.dispersion = _dispersion(task)

    def alpha(self, weight: np.ndarray) -> float:
        return float(self.dispersion / (self.prior_sd**2 * weight.sum()))

    def fit(
        self,
        blocks: list,
        without: np.ndarray | None = None,
        *,
        start: np.ndarray | None = None,
        penalty: np.ndarray | None = None,
    ):
        """Fit to all rows, or leave some out by giving them no weight, which avoids a copy.

        Without those rows, a feature may have a single value. glum would divide by its spread,
        which is only rounding error, so such a feature is left out with coefficients of 0.
        """
        import glum
        import tabmat

        task = self.task
        weight = task.weight if without is None else np.where(without, 0.0, task.weight)
        counted = np.flatnonzero(weight)
        varies = [_varies(block, weight, counted) for block in blocks]
        used = np.repeat(varies, [block.shape[1] for block in blocks])
        family = {
            "gaussian": "normal", "poisson": "poisson", "gamma": "gamma", "binary": "binomial",
            "tweedie": glum.TweedieDistribution(task.objective.power or 1.5),
        }[task.objective.name]  # fmt: skip
        settings = {
            "family": family,
            "link": task.objective.link,
            "alpha": self.alpha(weight),
            "l1_ratio": 0,
        }
        if start is not None:
            settings["start_params"] = start[np.append(True, used)]
        if penalty is not None:
            settings["P2"] = penalty[used]
        model = glum.GeneralizedLinearRegressor(**{**settings, **self.params})
        x = tabmat.SplitMatrix([block for block, keep in zip(blocks, varies, strict=True) if keep])
        with np.errstate(divide="ignore"):  # rows without weight have infinite variance
            model.fit(x, task.target, sample_weight=weight)
        coefficients = np.zeros(len(used))
        coefficients[used] = model.coef_
        model.coef_ = coefficients
        return model


def _varies(block, weight: np.ndarray, counted: np.ndarray) -> bool:
    """Whether no column is 1 on every row that has weight. Columns hold values from 0 to 1."""
    for rows in (counted[:1000].astype(np.int32), None):  # a few rows usually settle it
        total = weight.sum() if rows is None else weight[rows].sum()
        if block.transpose_matvec(weight, rows=rows).max() < total * (1 - 1e-10):
            return True
    return False


def _main_effects(
    task: Task, quantiles: tuple[float, ...]
) -> tuple[list, np.ndarray, dict[str, list[float]]]:
    """Columns for each feature alone, the feature that owns each column, and the knots."""
    import tabmat

    blocks, owners, curves = [], [], {}
    for name, values in task.inputs.numeric.items():
        learned = task.encoding.numeric[name]
        curves[name] = knots = _knots(values, quantiles)
        hats = _hats(np.where(np.isnan(values), learned["median"], values), knots)
        blocks.append(tabmat.DenseMatrix(np.asfortranarray(hats)))
        owners += [name] * len(knots)
        if learned["missing"]:
            flag = np.isnan(values).astype(float).reshape(-1, 1)
            blocks.append(tabmat.DenseMatrix(np.asfortranarray(flag)))
            owners.append(name)
    for name, codes in task.inputs.codes.items():
        learned = task.encoding.categorical[name]
        levels = [*learned["levels"], *([MISSING] if learned["missing"] else [])]
        index = np.where(codes < 0, len(levels) - 1, codes)
        blocks.append(tabmat.CategoricalMatrix(index, categories=np.arange(len(levels))))
        owners += [name] * len(levels)
    return blocks, np.array(owners), curves


def _find(
    task: Task,
    fitting: _Fitting,
    blocks: list,
    owners: np.ndarray,
    main,
    axes: dict[str, Axis],
    pairs: list[tuple[str, str]] | None,
) -> list[Found]:
    """Search for pairs, starting from main effects fitted without the rows being predicted.

    The rows are divided as for early stopping. With dates, only the latest rows are scored.
    """
    import tabmat

    first, second = task.validation(0), task.validation(1)
    by_time = bool((first == second).all())
    folds = first.astype(int)
    if not by_time:
        folds = np.select([first, *(task.validation(i) for i in range(1, 4))], range(4), 4)
    scored = [1] if by_time else list(range(5))

    x = tabmat.SplitMatrix(blocks)
    start = np.append(main.intercept_, main.coef_)
    fitted = main.intercept_ + x.matvec(main.coef_)
    eta = fitted.copy()
    for fold in scored:
        held = folds == fold
        if held.all() or np.ptp(task.target[~held]) == 0:
            return []
        model = fitting.fit(blocks, held, start=start)
        rows = np.ones_like(held) if by_time else held
        eta[rows] = (model.intercept_ + x.matvec(model.coef_))[rows]
    strength = {name: float(np.ptp(main.coef_[owners == name])) for name in axes}
    return find_pairs(
        axes, task, eta, (fitted.min(), fitted.max()), folds, scored,
        fitting.dispersion / CELL_SD**2, strength, pairs,
    )  # fmt: skip


def _with_surfaces(
    task: Task, fitting: _Fitting, blocks: list, axes: dict[str, Axis], found: list[Found]
) -> tuple[Any, list[tuple[Axis, Axis, np.ndarray]]]:
    """Fit main effects and interactions together. Returns the model and each pair's effects."""
    import tabmat

    sides = [(axes[pair.first], axes[pair.second]) for pair in found]
    surfaces = [surface(first, second, task.inputs) for first, second in sides]
    start = sum(block.shape[1] for block in blocks)
    ends = start + np.cumsum([columns.shape[1] for columns in surfaces])
    penalty = np.ones(ends[-1])
    penalty[start:] = (fitting.prior_sd / INTERACTION_SD) ** 2
    model = fitting.fit([*blocks, *map(tabmat.SparseMatrix, surfaces)], penalty=penalty)
    tables = []
    for (first, second), end in zip(sides, ends, strict=True):
        effects = model.coef_[start:end].reshape(first.size + 1, second.size + 1)
        tables.append((first, second, effects[:-1, :-1]))
        start = end
    return model, tables


def _learned(axis: Axis, task: Task) -> dict[str, Any]:
    return (task.encoding.categorical if axis.knots is None else task.encoding.numeric)[
        axis.feature
    ]


def _shares(first: Axis, second: Axis, task: Task) -> np.ndarray:
    """The share of the exposure nearest to each combination."""
    cell = first.nearest(task.inputs) * second.size + second.nearest(task.inputs)
    total = np.bincount(cell, task.weight, minlength=first.size * second.size)
    return total.reshape(first.size, second.size) / task.weight.sum()


def _cells(first: Axis, second: Axis, effects: np.ndarray, task: Task) -> pl.DataFrame:
    """Rows for ``terms``: the effect of each combination that has data."""
    share = _shares(first, second, task).ravel()
    used = np.flatnonzero(share)
    levels = [label(a, b) for a in first.labels for b in second.labels]
    return pl.DataFrame(
        {
            "feature": [label(first.feature, second.feature)] * len(used),
            "level": [levels[i] for i in used],
            "exposure_share": share[used],
            "coefficient": effects.ravel()[used],
            "is_base": [False] * len(used),
        }
    )


def _note(found: list[Found], chosen: bool) -> str:
    if not found:
        return "No two-way interactions were worth adding."
    names = ", ".join(label(pair.first, pair.second) for pair in found)
    verb = "Uses" if chosen else "Found"
    return (
        f"{verb} two-way interactions {names}. Together they explain "
        f"{sum(pair.explained for pair in found):+.1%} of deviance on rows they were not learned "
        "from."
    )


def _knots(values: np.ndarray, quantiles: tuple[float, ...]) -> list[float]:
    known = values[~np.isnan(values)]
    if not len(known):
        return [0.0, 1.0]
    knots = np.unique(np.quantile(known, quantiles, method="nearest"))
    if len(knots) < 2:
        knots = np.unique([known.min(), knots[0], known.max()])
    return knots.tolist()


def _hats(values: np.ndarray, knots: list[float]) -> np.ndarray:
    """Linear B-splines: each column is 1 at its own knot and falls to 0 at the neighbours."""
    if len(knots) == 1:
        return np.ones((len(values), 1))
    position = np.interp(values, knots, np.arange(len(knots)))
    lower = np.minimum(position.astype(int), len(knots) - 2)
    share, rows = position - lower, np.arange(len(values))
    hats = np.zeros((len(values), len(knots)), order="F")
    hats[rows, lower] = 1 - share
    hats[rows, lower + 1] = share
    return hats


def _dispersion(task: Task) -> float:
    """Pearson estimate of the dispersion around the mean, for scaling the prior."""
    mean = np.average(task.target, weights=task.weight)
    squares = task.weight * (task.target - mean) ** 2 / task.objective.variance(mean)
    return float(squares.sum() / max(len(squares) - 1, 1))


def _rebase(
    intercept: float,
    effects: dict[str, np.ndarray],
    curves: dict[str, list[float]],
    task: Task,
) -> tuple[dict, pl.DataFrame]:
    """Express effects relative to each feature's most common level. Predictions are unchanged."""
    weight = task.weight
    numeric, categorical, rows = {}, {}, []

    def record(name: str, levels: list[str], values: list[float], share: np.ndarray, base: int):
        for i, level in enumerate(levels):
            rows.append((name, level, float(share[i]), values[i], i == base))

    for name, knots in curves.items():
        values = task.inputs.numeric[name]
        learned = task.encoding.numeric[name]
        curve = effects[name][: len(knots)]
        known = ~np.isnan(values)
        nearest = np.abs(values[known, None] - np.array(knots)).argmin(axis=1)
        share = np.bincount(nearest, weights=weight[known], minlength=len(knots)) / weight.sum()
        base = int(share.argmax())
        shift = curve[base]
        intercept += float(shift)
        curve = curve - shift
        unknown = float(np.interp(learned["median"], knots, curve))
        unknown += float(effects[name][len(knots) :].sum())  # the missing flag, if there is one
        numeric[name] = {"knots": knots, "effects": curve.tolist(), "unknown": unknown}
        levels = [f"{knot:g}" for knot in knots]
        listed = curve.tolist()
        if learned["missing"]:
            levels, listed = [*levels, MISSING], [*listed, unknown]
            share = np.append(share, 1 - share.sum())
        record(name, levels, listed, share, base)

    for name, codes in task.inputs.codes.items():
        learned = task.encoding.categorical[name]
        levels = [*learned["levels"], *([MISSING] if learned["missing"] else [])]
        listed = effects[name]
        index = np.where(codes < 0, len(levels) - 1, codes)
        share = np.bincount(index, weights=weight, minlength=len(levels)) / weight.sum()
        shift = listed[0]
        intercept += float(shift)
        listed = listed - shift
        unknown = float(listed[-1] if learned["missing"] else listed @ share)
        categorical[name] = [*listed.tolist(), unknown]
        record(name, levels, listed.tolist(), share, 0)

    schema = ["feature", "level", "exposure_share", "coefficient", "is_base"]
    terms = pl.DataFrame(rows, schema=schema, orient="row")
    return {"intercept": intercept, "numeric": numeric, "categorical": categorical}, terms
