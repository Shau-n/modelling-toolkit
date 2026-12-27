"""Gradient boosted trees, fitted with LightGBM.

It works like the XGBoost engine, but grows each tree at its most useful leaf rather than level by
level, and groups categories by their effect.
"""

from __future__ import annotations

import numpy as np

from modelling_toolkit.models.boosting import (
    MAX_TREES,
    PATIENCE,
    Boosting,
    importance_table,
    is_enough,
    smallest_leaf,
)
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Fitted, Task, engine, require
from modelling_toolkit.models.monotone import OWN_NAME, held, signs
from modelling_toolkit.models.objectives import Objective

DEFAULTS = {
    "learning_rate": 0.1,
    "num_leaves": 31,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
# How a constraint is kept. "basic" is less accurate, and "advanced" broke it in 171 of 259 trials.
METHOD = "intermediate"


@engine("lightgbm")
class LightGBM(Boosting):
    suits = "Accuracy on larger data"
    libraries = ("lightgbm",)
    extra = "boosting"
    trees = True
    keeps_directions = True
    tunable = {
        "learning_rate": (0.03, 0.3),
        "num_leaves": (4, 128),
        "min_child_samples": (5, 200),
        "subsample": (0.5, 1.0),
        "colsample_bytree": (0.4, 1.0),
        "reg_lambda": (0.1, 50.0),
    }

    def library_settings(self) -> set[str] | None:
        # LightGBM ignores a name that it does not know, and lists its own only here
        aliases = getattr(require("lightgbm").basic, "_ConfigAliases", None)
        find = getattr(aliases, "_get_all_param_aliases", None)
        return (
            {name for names in find().items() for name in (names[0], *names[1])} if find else None
        )

    def fit_once(self, task: Task) -> Fitted:
        lgb = require("lightgbm")
        params = {
            **DEFAULTS,
            **_objective_params(task.objective),
            "min_child_weight": smallest_leaf(task),
            "seed": task.seed,
            **task.params,
        }
        if held(task):
            params = {"monotone_constraints_method": METHOD, **params, OWN_NAME: signs(task)}
        trees = params.pop("n_estimators", None)
        info = {}
        if trees is None:
            held_out = task.validation()
            train = _dataset(lgb, task, ~held_out)
            booster = lgb.train(
                params, train, MAX_TREES,
                valid_sets=[_dataset(lgb, task, held_out, reference=train)],
                callbacks=[lgb.early_stopping(PATIENCE, first_metric_only=True, verbose=False)],
            )  # fmt: skip
            trees = booster.best_iteration
            ((loss, *_),) = [list(scores.values()) for scores in booster.best_score.values()]
            info["validation_loss"] = float(loss)
        if not (info and is_enough(task)):
            booster = lgb.train(params, _dataset(lgb, task), trees)

        gains = booster.feature_importance("gain", iteration=trees)
        info = {"trees": trees, **info, "params": params}
        state = booster.model_to_string(num_iteration=trees).encode()
        return Fitted(state, importance_table(task.encoding, gains), info)

    def predict_once(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        booster = require("lightgbm").Booster(model_str=state.decode())
        return booster.predict(_array(inputs))


def _objective_params(objective: Objective) -> dict:
    if objective.name == "tweedie":
        return {"objective": "tweedie", "tweedie_variance_power": objective.power}
    return {"objective": {"gaussian": "regression"}.get(objective.name, objective.name)}


def _array(inputs: Inputs) -> np.ndarray:
    codes = [np.where(values < 0, np.nan, values) for values in inputs.codes.values()]
    return np.column_stack([*inputs.numeric.values(), *codes])


def _dataset(lgb, task: Task, rows: np.ndarray | None = None, reference=None):
    everything = rows is None
    numeric = len(task.encoding.numeric)
    return lgb.Dataset(
        _array(task.inputs if everything else task.inputs.take(rows)),
        label=task.target if everything else task.target[rows],
        weight=task.weight if everything else task.weight[rows],
        categorical_feature=list(range(numeric, len(task.encoding.features))),
        reference=reference,
    )
