"""Gradient boosted trees, fitted with XGBoost.

The number of trees comes from early stopping on part of the training data. The model is then
refitted on all of it. Missing values and categories are handled natively, without imputation.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Fitted, Task, engine
from modelling_toolkit.models.objectives import Objective

MAX_TREES = 3000
PATIENCE = 50
DEFAULTS = {
    "learning_rate": 0.05,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
}


@engine("xgboost")
class XGBoost:
    library = "xgboost"

    def fit(self, task: Task) -> Fitted:
        import xgboost as xgb

        params = {
            **DEFAULTS,
            **_objective_params(task.objective),
            "min_child_weight": _min_child_weight(task),
            "base_score": float(np.average(task.target, weights=task.weight)),
            "seed": task.seed,
            **task.params,
        }
        trees = params.pop("n_estimators", None)
        info = {}
        if trees is None:
            held_out = task.validation()
            train = _matrix(task, ~held_out)
            booster = xgb.train(
                params, train, MAX_TREES,
                evals=[(_matrix(task, held_out, reference=train), "validation")],
                early_stopping_rounds=PATIENCE, verbose_eval=False,
            )  # fmt: skip
            trees = booster.best_iteration + 1
            info["validation_loss"] = float(booster.best_score)
        booster = xgb.train(params, _matrix(task), trees, verbose_eval=False)

        info = {"trees": trees, **info, "params": params}
        return Fitted(bytes(booster.save_raw("ubj")), _importance(booster, task.encoding), info)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(bytearray(state))
        matrix = xgb.DMatrix(
            _array(inputs), feature_types=_feature_types(encoding), enable_categorical=True
        )
        return booster.predict(matrix).astype(float)


def _objective_params(objective: Objective) -> dict:
    return {
        "poisson": {"objective": "count:poisson"},
        "gamma": {"objective": "reg:gamma", "eval_metric": "gamma-deviance"},
        "tweedie": {
            "objective": "reg:tweedie",
            "tweedie_variance_power": objective.power,
            "eval_metric": f"tweedie-nloglik@{objective.power}",
        },
        "gaussian": {"objective": "reg:squarederror"},
        "binary": {"objective": "binary:logistic"},
    }[objective.name]


def _min_child_weight(task: Task) -> float:
    """Ask each leaf for about 10 claims' (or rows') worth of information, or less if data is thin.

    XGBoost measures this in units of the second derivative of the loss.
    """
    mean = np.average(task.target, weights=task.weight)
    per_row = {"poisson": mean, "binary": mean * (1 - mean)}.get(task.objective.name, 1.0)
    return float(np.clip(per_row * task.weight.sum() / 100, 1, 10))


def _array(inputs: Inputs) -> np.ndarray:
    codes = [np.where(values < 0, np.nan, values) for values in inputs.codes.values()]
    return np.column_stack([*inputs.numeric.values(), *codes]).astype(np.float32)


def _feature_types(encoding: Encoding) -> list[str]:
    return ["q"] * len(encoding.numeric) + ["c"] * len(encoding.categorical)


def _matrix(task: Task, rows: np.ndarray | None = None, reference=None):
    import xgboost as xgb

    everything = rows is None
    inputs = task.inputs if everything else task.inputs.take(rows)
    return xgb.QuantileDMatrix(
        _array(inputs),
        label=task.target if everything else task.target[rows],
        weight=task.weight if everything else task.weight[rows],
        feature_types=_feature_types(task.encoding),
        enable_categorical=True,
        ref=reference,
    )


def _importance(booster, encoding: Encoding) -> pl.DataFrame:
    """Share of the total loss reduction from splits on each feature."""
    gain = booster.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    rows = [(name, gain.get(f"f{i}", 0.0) / total) for i, name in enumerate(encoding.features)]
    table = pl.DataFrame(rows, schema=["feature", "importance"], orient="row")
    return table.sort("importance", descending=True)
