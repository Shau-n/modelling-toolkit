"""What the toolkit adds to a fit, measured against loading the same data on the same machine.

A share of the library's own time would mislead, because a GLM on this data takes a fraction of a
second. Slower code in a library, or more fits by an engine, does not count.

The limits are loose, so that a busy machine does not fail them. They catch slow row-by-row Python,
not a slowdown of a few per cent.
"""

import time
from collections.abc import Callable
from typing import Any

import catboost
import glum
import lightgbm
import numpy as np
import polars as pl
import xgboost
from interpret.glassbox import ExplainableBoostingRegressor

from modelling_toolkit import CleanData, FitModel, LoadData, SplitData
from modelling_toolkit.models.engines import ENGINES

ROWS = 200_000
REPEATS = 3
# Where each engine hands over to its library
LIBRARY_CALLS = {
    "glm": [(glum.GeneralizedLinearRegressor, "fit")],
    "xgboost": [(xgboost, "train"), (xgboost.QuantileDMatrix, "__init__")],
    "lightgbm": [(lightgbm, "train")],
    "catboost": [(catboost.CatBoost, "fit"), (catboost.Pool, "__init__")],
    "ebm": [(ExplainableBoostingRegressor, "fit")],
    "bayesian_network": [],
    "mean": [],
}
# Their fits are nearly all PyTorch, and too slow to repeat here.
NOT_TIMED = {"neural_network", "tabm", "kumo"}
PARAMS = {"glm": {}, "mean": {}, "bayesian_network": {}, "ebm": {"fits": 1, "max_rounds": 10}}


def seconds(action: Callable[[], Any]) -> float:
    start = time.perf_counter()
    action()
    return time.perf_counter() - start


def test_toolkit_adds_little_time(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    path = tmp_path / "policies.csv"
    pl.DataFrame(
        {
            "claims": rng.poisson(0.1, ROWS),
            "exposure": rng.uniform(0.1, 1, ROWS),
            "age": rng.integers(18, 90, ROWS),
            "value": rng.normal(size=ROWS),
            "region": rng.choice(list("abcdefgh"), ROWS),
            "make": rng.choice([f"make {i}" for i in range(50)], ROWS),
        }
    ).write_csv(path)

    def prepare(force: bool = False):
        data = LoadData(path, "claims", exposure="exposure", force=force)
        parts = SplitData(CleanData(data, force=force), force=force)
        return [part.frame for part in parts]

    loading = min(seconds(lambda: prepare(force=True)) for _ in range(REPEATS))
    reloading = min(seconds(prepare) for _ in range(REPEATS))
    train = SplitData(CleanData(LoadData(path, "claims", exposure="exposure")))[0]

    in_library = 0.0

    def timed(call):
        def wrapper(*args, **kwargs):
            nonlocal in_library
            start = time.perf_counter()
            try:
                return call(*args, **kwargs)
            finally:
                in_library += time.perf_counter() - start

        return wrapper

    added = {}
    for engine in ENGINES.keys() - NOT_TIMED:
        assert engine in LIBRARY_CALLS, f"Add {engine} to LIBRARY_CALLS"
        for owner, name in LIBRARY_CALLS[engine]:
            monkeypatch.setattr(owner, name, timed(getattr(owner, name)))
        params = PARAMS.get(engine, {"n_estimators": 10})
        runs = []
        for _ in range(REPEATS):
            in_library = 0.0
            total = seconds(lambda e=engine, p=params: FitModel(train, e, params=p, force=True))
            assert in_library > 0 or not LIBRARY_CALLS[engine], f"{engine} calls were not timed"
            runs.append(total - in_library)
        added[engine] = min(runs) / loading

    report = {engine: f"{share:.0%}" for engine, share in added.items()}
    print(f"Loading took {loading:.2f} s. Reloading: {reloading / loading:.1%}. Added: {report}")
    assert reloading < loading / 10
    assert max(added.values()) < 1, f"Time added to a fit, as a share of loading: {report}"
