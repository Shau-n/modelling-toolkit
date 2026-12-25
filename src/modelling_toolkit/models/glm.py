"""Generalised linear models, fitted with glum.

Numeric features enter as piecewise-linear curves through a few quantile knots, flat beyond the
outer ones. This follows a bent age curve without hand-made bands, and does not extrapolate.

A light ridge penalty plays the part of credibility: it is a normal prior on every effect, with
standard deviation ``prior_sd`` on the link scale. Thin levels move towards the average and well
supported ones hardly change.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task, engine
from modelling_toolkit.models.objectives import Objective

KNOT_QUANTILES = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
PRIOR_SD = 1.0
MISSING = "(missing)"


@engine("glm")
class Glm(Engine):
    libraries = ("glum",)

    def fit(self, task: Task) -> Fitted:
        import glum
        import tabmat

        params = dict(task.params)
        quantiles = params.pop("knot_quantiles", KNOT_QUANTILES)
        prior_sd = params.pop("prior_sd", PRIOR_SD)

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

        family = {
            "gaussian": "normal", "poisson": "poisson", "gamma": "gamma", "binary": "binomial",
            "tweedie": glum.TweedieDistribution(task.objective.power or 1.5),
        }[task.objective.name]  # fmt: skip
        settings = {
            "family": family,
            "link": task.objective.link,
            "alpha": _dispersion(task) / (prior_sd**2 * task.weight.sum()),
            "l1_ratio": 0,
            **params,
        }
        model = glum.GeneralizedLinearRegressor(**settings)
        model.fit(tabmat.SplitMatrix(blocks), task.target, sample_weight=task.weight)
        owners = np.array(owners)
        effects = {name: model.coef_[owners == name] for name in dict.fromkeys(owners.tolist())}
        state, terms = _rebase(float(model.intercept_), effects, curves, task)
        info = {
            "alpha": float(settings["alpha"]),
            "prior_sd": prior_sd, "iterations": int(model.n_iter_)
        }  # fmt: skip
        return Fitted(json.dumps(state).encode(), terms, info)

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
        return objective.inverse_link(eta)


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
    return np.column_stack([np.interp(values, knots, row) for row in np.eye(len(knots))])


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
    if task.objective.link != "identity":
        terms = terms.with_columns(relativity=pl.col("coefficient").exp())
    return {"intercept": intercept, "numeric": numeric, "categorical": categorical}, terms
