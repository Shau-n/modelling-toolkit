"""Gradient boosted trees, fitted with XGBoost.

The number of trees comes from early stopping on part of the training data, and several such fits
are averaged (see ``boosting.py``). Missing values and categories are handled natively, without
imputation.
"""

from __future__ import annotations

import contextlib
import warnings
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.boosting import (
    MAX_TREES,
    PATIENCE,
    Boosting,
    importance_table,
    is_enough,
    smallest_leaf,
)
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Fitted, Task, arguments_of, engine
from modelling_toolkit.models.monotone import OWN_NAME, held, signs
from modelling_toolkit.models.objectives import Objective

DEFAULTS = {
    "learning_rate": 0.1,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
}


@engine("xgboost")
class XGBoost(Boosting):
    suits = "Accuracy on most data"
    libraries = ("xgboost",)
    trees = True
    keeps_directions = True
    tunable = {
        "learning_rate": (0.03, 0.3),
        "max_depth": (2, 9),
        "min_child_weight": (1.0, 100.0),
        "subsample": (0.5, 1.0),
        "colsample_bytree": (0.4, 1.0),
        "reg_lambda": (0.1, 50.0),
    }

    def library_settings(self) -> set[str]:
        import xgboost as xgb

        return arguments_of(xgb.XGBModel.__init__)

    def unknown_settings(self, params: dict[str, Any]) -> list[str]:
        return unused_by_xgboost(
            {k: v for k, v in params.items() if k not in ("fits", self.rounds)}
        )

    def fit_once(self, task: Task) -> Fitted:
        booster, info = boost(task)
        return Fitted(bytes(booster.save_raw("ubj")), importance(booster, task.encoding), info)

    def predict_once(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        booster, matrix = read(state, inputs, encoding)
        return booster.predict(matrix).astype(float)


def unused_by_xgboost(params: dict[str, Any]) -> list[str]:
    """Those of ``params`` that XGBoost would ignore, by fitting one tree to four rows.

    It has settings that its Python functions do not list, but it warns about any it did not use.
    """
    import xgboost as xgb

    by_feature = (OWN_NAME, "interaction_constraints")  # they need the real features
    tried = {name: value for name, value in params.items() if name not in by_feature}
    if not tried:
        return []
    data = xgb.DMatrix(np.arange(4.0).reshape(-1, 1), label=[0, 1, 0, 1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # A value that it refuses is left for the fit to report
        with contextlib.suppress(xgb.core.XGBoostError):
            xgb.train({**tried, "verbosity": 1}, data, 1)
    ignored = " ".join(text for item in caught if "are not used" in (text := str(item.message)))
    return [name for name in tried if f'"{name}"' in ignored]


def boost(task: Task, start: np.ndarray | None = None) -> tuple[Any, dict[str, Any]]:
    """Find the number of trees and fit them. Returns the booster and its settings.

    ``start`` is a linear predictor for the trees to add to, in place of the average. It makes
    a long fit on many rows much slower, because XGBoost scores every earlier tree again.
    """
    import xgboost as xgb

    params = {
        **DEFAULTS,
        **_objective_params(task.objective),
        "min_child_weight": smallest_leaf(task),
        "base_score": float(np.average(task.target, weights=task.weight)),
        "seed": task.seed,
        **task.params,
    }
    if held(task):
        params[OWN_NAME] = tuple(signs(task))
    trees = params.pop("n_estimators", None)
    info = {}
    if trees is None:
        held_out = task.validation()
        train = _matrix(task, ~held_out, start=start)
        booster = xgb.train(
            params, train, MAX_TREES,
            evals=[(_matrix(task, held_out, train, start), "validation")],
            early_stopping_rounds=PATIENCE, verbose_eval=False,
        )  # fmt: skip
        trees = booster.best_iteration + 1
        info["validation_loss"] = float(booster.best_score)
    if info and is_enough(task):
        booster = booster[:trees]
    else:
        booster = xgb.train(params, _matrix(task, start=start), trees, verbose_eval=False)

    info = {"trees": trees, **info, "params": params}
    return booster, info


def read(state: bytes, inputs: Inputs, encoding: Encoding) -> tuple[Any, Any]:
    """A saved booster, and the rows to score as it needs them."""
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(bytearray(state))
    matrix = xgb.DMatrix(
        _array(inputs), feature_types=_feature_types(encoding), enable_categorical=True
    )
    return booster, matrix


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


def _array(inputs: Inputs) -> np.ndarray:
    codes = [np.where(values < 0, np.nan, values) for values in inputs.codes.values()]
    return np.column_stack([*inputs.numeric.values(), *codes]).astype(np.float32)


def _feature_types(encoding: Encoding) -> list[str]:
    return ["q"] * len(encoding.numeric) + ["c"] * len(encoding.categorical)


def _matrix(
    task: Task,
    rows: np.ndarray | None = None,
    reference: Any = None,
    start: np.ndarray | None = None,
):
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
        base_margin=start if everything or start is None else start[rows],
    )


def importance(booster, encoding: Encoding) -> pl.DataFrame:
    gain = booster.get_score(importance_type="total_gain")
    return importance_table(
        encoding, [gain.get(f"f{i}", 0.0) for i in range(len(encoding.features))]
    )
