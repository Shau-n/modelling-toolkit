"""Options that change the same prediction, used together: directions, tails and joined engines."""

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CompareModels, EvaluateModel, FitModel, LoadData, LoadModel, SplitData
from test_monotone import wrong_way

SHARE = 0.1  # of exposure at each end, so that few rows are enough
FEW = {"xgboost.n_estimators": 30}
CHAIN, AVERAGE = "glm then xgboost", "glm and xgboost"


def simulate(bend: float, n: int = 8000, seed: int = 0) -> pl.DataFrame:
    """Counts that rise with ``x`` until its top end, where segment ``a`` bends by ``bend``."""
    rng = np.random.default_rng(seed)
    x, z, segment = rng.uniform(0, 100, n), rng.uniform(0, 100, n), rng.choice(list("abc"), n)
    top = np.clip((x - 90) / 5, 0, 1)
    mean = 0.6 * np.exp(0.005 * x + 0.3 * (segment == "b") + bend * top * (segment == "a"))
    # Another tail, whose size depends on x
    mean = mean * np.exp(1.2 * np.clip((z - 90) / 5, 0, 1) * (x < 30))
    return pl.DataFrame({"y": rng.poisson(mean), "x": x, "z": z, "segment": segment})


def load(frame: pl.DataFrame):
    return LoadData(frame, "y", keep=["x", "z", "segment"])


def ends(model) -> list[tuple[str, str | None]]:
    """The feature of each correction, and what divides it into groups."""
    found = (model.meta["tails"] or {"ends": []})["ends"]
    return [(item["feature"], item["axis"] and item["axis"][0]) for item in found]


@pytest.mark.parametrize("engine", ["glm", CHAIN, AVERAGE])
def test_tails_keep_directions_that_the_data_goes_against(engine):
    """Segment a falls at the top, and what is left there would be corrected downwards."""
    frame, params = simulate(-2.0), {"tails": {"share": SHARE}}
    params |= FEW if "xgboost" in engine else {}
    free = FitModel(load(frame), engine, params=params)
    held = FitModel(load(frame), engine, params=params, monotone={"x": "increasing"})
    assert wrong_way(free, frame, "x", "increasing") > 0.05, "or this shows nothing"
    assert wrong_way(held, frame, "x", "increasing") < 1e-6
    assert ("x", "segment") in ends(free)
    assert not {feature for feature, _ in ends(held)} & {"x"}
    assert "x" not in {by for _, by in ends(held)}  # nor may it say where other tails differ


def test_a_free_tail_can_differ_by_a_feature_that_is_not_held():
    assert ("z", "x") in ends(FitModel(load(simulate(0.0)), "glm + tails"))


@pytest.mark.parametrize(("way", "flip"), [("increasing", 1), ("decreasing", -1)])
@pytest.mark.parametrize("method", ["spline", "factor"])
def test_a_tail_can_still_be_corrected_the_way_it_is_held(way, flip, method):
    """At the high end and, with ``x`` turned round, at the low end."""
    frame = simulate(1.5).with_columns(x=pl.col("x") * flip)
    params = {"tails": {"share": SHARE, "method": method}}
    held = FitModel(load(frame), "glm", params=params, monotone={"x": way})
    assert ("x", "segment") in ends(held)
    assert wrong_way(held, frame, "x", way) < 1e-6
    top = frame.filter((pl.col("x") * flip > 95) & (pl.col("segment") == "a"))
    plain = FitModel(load(frame), "glm", monotone={"x": way})
    actual = top["y"].sum()
    miss = [abs(np.log(model.predict(top).sum() / actual)) for model in (plain, held)]
    assert miss[1] < 0.6 * miss[0]


def test_the_loading_for_large_losses_does_not_differ_by_a_held_feature():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 6000)
    loss = 1000 * np.exp(0.2 * x) * rng.gamma(2, 0.5, 6000)
    huge = (x < 0.3) & (rng.uniform(size=6000) < 0.05)
    loss = np.where(huge, 50_000 * (1 + rng.pareto(3, 6000)), loss)
    frame = pl.DataFrame({"y": loss, "x": x, "z": rng.normal(size=6000)})
    data = LoadData(frame, "y", keep=["x", "z"])
    params = {"tails": {"features": False, "large_from": 20_000}}

    def groups(**options):
        model = FitModel(data, "glm", objective="gamma", params=params, **options)
        return model, [group["axis"][0] for group in model.meta["tails"]["large"]["groups"]]

    assert groups()[1] == ["x"]
    held, divided = groups(monotone={"x": "increasing"})
    assert divided == []
    assert wrong_way(held, frame, "x", "increasing") < 1e-6


@pytest.mark.parametrize("engine", [CHAIN, AVERAGE])
def test_tails_correct_a_whole_combination(engine, tmp_path):
    """After any limit, so a correction can go further from the first model than the limit does."""
    train, test, _ = SplitData(load(simulate(1.5, 12_000)))
    params = {**FEW, "xgboost.max_depth": 1, "tails": {"share": SHARE}}
    params |= {"limit": 0.05} if engine == CHAIN else {"weights": "equal"}
    model = FitModel(train, engine, params=params)
    assert ("x", "segment") in ends(model)
    assert model.metrics["actual_vs_expected"] == pytest.approx(1)
    loaded = LoadModel(model.save(tmp_path / "joined.model"))
    assert loaded.predict(test).to_list() == pytest.approx(model.predict(test).to_list())

    # The parts are what they were without tails, and only the final prediction has them
    stages = model.predict_parts(test)
    joined = stages.to_series(-2) if engine == CHAIN else stages.to_numpy()[:, :2].mean(axis=1)
    added = stages["expected"].to_numpy() / np.asarray(joined)
    if engine == CHAIN:
        assert np.asarray(joined) / stages["glm"].to_numpy() == pytest.approx(1, abs=0.0501)
    top = test.frame.select((pl.col("x") > 95) & (pl.col("segment") == "a")).to_series().to_numpy()
    inside = test.frame.select(pl.col("x", "z").is_between(15, 85)).to_numpy().all(axis=1)
    assert np.median(added[top]) > 1.2 * np.median(added[inside])
    assert np.ptp(added[inside]) < 1e-9
    assert all(part.meta["tails"] is None for part in model.parts)
    assert EvaluateModel(model, test).plot_tails() is not None


def test_a_comparison_can_have_all_of_them():
    params = {**FEW, "tails": "auto", "limit": 0.1}
    models = {"glm": "glm", "all": (CHAIN, params)}
    comparison = CompareModels(
        load(simulate(-1.0, 4000)), models, folds=2, monotone={"x": "increasing"}
    )
    assert comparison.fit("all").monotone == {"x": "increasing"}
