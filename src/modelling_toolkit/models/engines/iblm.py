"""A GLM corrected by XGBoost, and the relativities that result.

This is the interpretable boosted linear model (IBLM) of Gawlowski and Wang (2025). Trees start from
the GLM's linear predictor and learn what it misses. SHAP values then divide the trees' correction
to each prediction among the features, so each relativity can be read before and after it.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.boosting import Boosting, separate_states
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task, engine
from modelling_toolkit.models.engines.glm import Glm, linear_predictor
from modelling_toolkit.models.engines.xgb import XGBoost, boost, importance, read
from modelling_toolkit.models.interactions import Axis
from modelling_toolkit.models.objectives import Objective

GLM_SETTINGS = ("prior_sd", "knot_quantiles")
EXPLAINED_ROWS = 50_000  # SHAP values take longer than the fit on more
RANGE = (0.1, 0.9)  # quantiles of the rows at a level, for the spread of its relativity


@engine("iblm")
class Iblm(Engine):
    suits = "Seeing what a GLM misses"
    libraries = ("xgboost", "glum")
    quick = Boosting.quick
    trees = True
    keeps_directions = True  # the GLM does, and so does what the trees add
    tunable = XGBoost.tunable  # its GLM keeps its own settings

    def settings(self) -> set[str]:
        return {*GLM_SETTINGS, *(XGBoost().settings() or ())}

    def unknown_settings(self, params: dict[str, Any]) -> list[str]:
        others = {name: value for name, value in params.items() if name not in GLM_SETTINGS}
        return XGBoost().unknown_settings(others)

    def fit(self, task: Task) -> Fitted:
        chosen = {name: task.params[name] for name in GLM_SETTINGS if name in task.params}
        others = {name: value for name, value in task.params.items() if name not in chosen}
        glm = Glm().fit(replace(task, params=chosen))
        eta = linear_predictor(glm.state, task.inputs)
        trees = _Correction(eta).fit(replace(task, params=others))
        info = {**trees.info, "prior_sd": glm.info["prior_sd"]}
        state = glm.state + b"\n" + trees.state
        return Fitted(state, _adjusted(glm, trees.state, task), info)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        glm, trees = state.split(b"\n", 1)
        eta = linear_predictor(glm, inputs)
        return objective.inverse_link(eta + _corrections(trees, inputs, encoding))


class _Correction(Boosting):
    """The trees, each fit starting from the same GLM."""

    def __init__(self, eta: np.ndarray) -> None:
        self.eta = eta  # the GLM's linear predictor

    def fit_once(self, task: Task) -> Fitted:
        if task.objective.name == "binary":
            unchanged = {"base_score": 0.5, **task.params}
            booster, info = boost(replace(task, params=unchanged), start=self.eta)
        else:
            booster, info = boost(_missed(task, self.eta))
        table = importance(booster, task.encoding)
        return Fitted(bytes(booster.save_raw("ubj")), table, info)


def _missed(task: Task, eta: np.ndarray) -> Task:
    """What is left for the trees: actual / expected, or actual - expected for a gaussian target.

    With these weights, the gradients equal those of trees that start from ``eta``. Giving XGBoost
    ``eta`` itself makes it score every earlier tree again in each round, which is far slower. For a
    yes or no there is no such equivalent.
    """
    if task.objective.link == "identity":
        return replace(task, target=task.target - eta)
    expected = np.exp(eta)
    weight = task.weight * expected ** (2 - task.objective.power)
    return replace(task, target=task.target / expected, weight=weight)


def _corrections(
    trees: bytes, inputs: Inputs, encoding: Encoding, by_feature: bool = False
) -> np.ndarray:
    """What the trees add to each row's linear predictor, on average over the fits.

    ``by_feature`` divides it into SHAP values, one column for each feature and a constant last.
    """
    parts = []
    for state in separate_states(trees):
        booster, matrix = read(state, inputs, encoding)
        parts.append(
            booster.predict(matrix, output_margin=not by_feature, pred_contribs=by_feature)
        )
    return np.mean(parts, axis=0, dtype=float)


def _adjusted(glm: Fitted, trees: bytes, task: Task) -> pl.DataFrame:
    """The GLM's relativities with the average correction for each level, and how much it varies.

    A correction also depends on a row's other features, so each level has a range. The averages do
    not replace the trees: multiplied together, they predict about as well as the GLM.
    """
    if task.inputs.n_rows > EXPLAINED_ROWS:
        order = np.random.default_rng(task.seed).permutation(task.inputs.n_rows)
        task = task.take(order < EXPLAINED_ROWS)
    shap = _corrections(trees, task.inputs, task.encoding, by_feature=True)
    curves = json.loads(glm.state)["numeric"]
    parts = []
    for i, name in enumerate(task.encoding.features):
        table = glm.terms.filter(pl.col("feature") == name).with_row_index("row")
        if name in curves:
            level = Axis.numeric(name, curves[name]["knots"], missing=True).nearest(task.inputs)
        else:
            codes = task.inputs.codes[name]
            level = np.where(codes < 0, table.height - 1, codes)  # gaps are the last level
        rows = pl.DataFrame({"row": level, "shap": shap[:, i], "weight": task.weight})
        corrections = rows.group_by(pl.col("row").cast(pl.UInt32)).agg(
            average=pl.col("shap").dot("weight") / pl.col("weight").sum(),
            low=pl.col("shap").quantile(RANGE[0]),
            high=pl.col("shap").quantile(RANGE[1]),
            size=pl.col("shap").abs().dot("weight"),
        )
        parts.append(table.join(corrections, on="row", how="left", maintain_order="left"))
    base = pl.col("average").filter("is_base").first().over("feature")
    adjusted = {
        name: pl.col("coefficient") + pl.col(correction) - base
        for name, correction in (
            ("coefficient", "average"),
            ("varies_from", "low"),
            ("varies_to", "high"),
        )
    }
    terms = pl.concat(parts).select(
        "feature", "level", "exposure_share", "is_base",
        glm_coefficient="coefficient", **adjusted,
        importance=pl.col("size") / pl.col("size").sum().replace(0, 1),
    )  # fmt: skip
    if task.objective.link != "identity":
        terms = terms.with_columns(
            pl.col("varies_from", "varies_to").exp(),
            glm_relativity=pl.col("glm_coefficient").exp(),
            relativity=pl.col("coefficient").exp(),
        )
    return terms
