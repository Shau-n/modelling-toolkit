"""Gradient boosted trees, fitted with CatBoost.

Its strength is categories with many levels. It replaces each level with averages of the target,
computed so that a row never sees its own result.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from modelling_toolkit.models.boosting import (
    MAX_TREES,
    PATIENCE,
    Boosting,
    importance_table,
    is_enough,
)
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Fitted, Task, arguments_of, engine, require
from modelling_toolkit.models.monotone import OWN_NAME, held
from modelling_toolkit.models.objectives import Objective

# Tuned on many datasets in "Better by default" (arXiv 2407.04491), except that its tiny penalty on
# leaf values is left out: with a rare count, it made predictions explode.
DEFAULTS = {
    "learning_rate": 0.08,
    "depth": 7,
    "boosting_type": "Plain",
    "bootstrap_type": "Bernoulli",
    "subsample": 0.9,
    "one_hot_max_size": 15,
    "leaf_estimation_iterations": 1,
}
_OTHER_NAMES = {"max_depth": "depth", "eta": "learning_rate", "reg_lambda": "l2_leaf_reg"}
# CatBoost has no gamma loss. A gamma is the limit of a tweedie as its power reaches 2.
_ALMOST_GAMMA = 1.99


@engine("catboost")
class CatBoost(Boosting):
    suits = "Categories with many levels"
    libraries = ("catboost",)
    extra = "boosting"
    trees = True
    keeps_directions = True
    tunable = {
        "learning_rate": (0.03, 0.3),
        "max_depth": (3, 9),
        "reg_lambda": (0.5, 50.0),
        "subsample": (0.5, 1.0),
    }

    def library_settings(self) -> set[str]:
        return {*arguments_of(require("catboost").CatBoostRegressor.__init__), *_OTHER_NAMES}

    def fit_once(self, task: Task) -> Fitted:
        cb = require("catboost")
        given = {_OTHER_NAMES.get(name, name): value for name, value in task.params.items()}
        params = {
            **DEFAULTS,
            "loss_function": _loss(task.objective),
            "random_seed": task.seed,
            **given,
        }
        if ways := held(task):
            params |= {OWN_NAME: ways, "model_shrink_rate": 0}  # or it warns that it did so itself
        trees = params.pop("n_estimators", None)
        quiet = {"allow_writing_files": False, "verbose": False}
        start = _start(task)
        info = {}
        if trees is None:
            held_out = task.validation()
            model = cb.CatBoost({**params, **quiet, "iterations": MAX_TREES})
            model.fit(
                _pool(cb, task, start, ~held_out),
                eval_set=_pool(cb, task, start, held_out),
                early_stopping_rounds=PATIENCE,
            )
            trees = model.tree_count_
            (loss,) = model.get_best_score()["validation"].values()
            info["validation_loss"] = float(loss)
        everything = _pool(cb, task, start)
        if not (info and trees and is_enough(task)):
            model = cb.CatBoost({**params, **quiet, "iterations": max(trees, 1)})
            model.fit(everything)

        gains = model.get_feature_importance(everything)
        info = {"trees": trees, **info, "params": params}
        return Fitted(_pack(model, start), importance_table(task.encoding, gains), info)

    def predict_once(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        cb = require("catboost")
        header, body = state.split(b"\n", 1)
        model = cb.CatBoost()
        model.load_model(blob=body)
        pool = cb.Pool(_table(inputs), cat_features=list(inputs.codes))
        raw = model.predict(pool, prediction_type="RawFormulaVal")
        return objective.inverse_link(json.loads(header) + raw)


def _loss(objective: Objective) -> str:
    if objective.name in ("tweedie", "gamma"):
        power = _ALMOST_GAMMA if objective.name == "gamma" else objective.power
        return f"Tweedie:variance_power={power}"
    return {"poisson": "Poisson", "gaussian": "RMSE", "binary": "Logloss"}[objective.name]


def _start(task: Task) -> float:
    """The average on the link scale. CatBoost would otherwise start from 0 for most losses."""
    mean = float(np.average(task.target, weights=task.weight))
    link = {"log": np.log, "logit": lambda p: np.log(p / (1 - p))}.get(task.objective.link, float)
    return float(link(mean))


def _table(inputs: Inputs):
    import pandas as pd  # CatBoost needs it, and reads mixed columns from it fastest

    return pd.DataFrame({**inputs.numeric, **inputs.codes})


def _pool(cb, task: Task, start: float, rows: np.ndarray | None = None):
    everything = rows is None
    inputs = task.inputs if everything else task.inputs.take(rows)
    return cb.Pool(
        _table(inputs),
        label=task.target if everything else task.target[rows],
        weight=task.weight if everything else task.weight[rows],
        cat_features=list(inputs.codes),
        baseline=np.full(inputs.n_rows, start),
    )


def _pack(model, start: float) -> bytes:
    """The starting value, then the model in CatBoost's own format."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.cbm"
        model.save_model(str(path))
        return json.dumps(start).encode() + b"\n" + path.read_bytes()
