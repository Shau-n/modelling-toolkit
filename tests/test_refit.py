import numpy as np
import polars as pl
import pytest

from modelling_toolkit import (
    BuildModel,
    CleanData,
    EvaluateModel,
    FitModel,
    FitQuantiles,
    LoadData,
    LoadModel,
    SplitData,
    settings,
)
from modelling_toolkit.models import fit


@pytest.fixture(scope="module")
def policies() -> pl.DataFrame:
    rng = np.random.default_rng(11)
    n = 3000
    a, exposure = rng.normal(size=n), rng.uniform(0.3, 1, n)
    b, c = rng.lognormal(0, 0.8, (2, n))
    rate = np.exp(0.4 * a) * (1 + b) / c
    return pl.DataFrame({"claims": rng.poisson(rate * exposure), "exposure": exposure,
                         "a": a, "b": b, "c": c})  # fmt: skip


def prepare(frame: pl.DataFrame, **options):
    data = LoadData(frame, "claims", exposure="exposure", **options)
    return data, *SplitData(CleanData(data))


@pytest.mark.parametrize("engine", ["glm", "xgboost", "glm then xgboost", "glm and xgboost"])
def test_refit_is_the_same_model_on_all_the_data(policies, engine, tmp_path):
    data, train, _, _ = prepare(policies)
    monotone = {"a": "increasing"}
    model = FitModel(train, engine, objective="poisson", seed=5, monotone=monotone)
    refitted = model.refit(data)
    direct = FitModel(CleanData(data), engine, objective="poisson", seed=5, monotone=monotone)
    assert refitted.meta["n_rows"] == 3000
    assert refitted.predict(policies).to_list() == direct.predict(policies).to_list()
    assert LoadModel(refitted.save(tmp_path / "m")).meta["record"]["refit_of"] == model.fingerprint


def test_what_was_searched_for_is_kept_and_not_searched_again(policies, monkeypatch):
    rng = np.random.default_rng(2)
    cost = 2 * np.minimum(policies["b"] / policies["c"], 8) + policies["a"] * (policies["b"] > 1)
    frame = policies.drop("exposure").with_columns(claims=cost + rng.normal(0, 0.5, 3000))
    data = LoadData(frame, "claims")
    train, _, _ = SplitData(CleanData(data))
    model = FitModel(train, "glm + features + interactions + tuning", params={"tuning": 3})
    assert model.added_features
    monkeypatch.setattr(fit, "find_features", lambda *_: pytest.fail("searched again"))
    refitted = model.refit(data)
    assert refitted.added_features == model.added_features
    pairs = ("first", "second")
    assert refitted.interactions.select(pairs).equals(model.interactions.select(pairs))
    asked = refitted.meta["record"]["params"]
    assert "tuning" not in asked
    assert model.tuned.items() <= asked.items()


def test_nothing_found_stays_nothing(policies):
    data, train, _, _ = prepare(policies.with_columns(claims=pl.col("claims").shuffle(seed=1)))
    model = FitModel(train, "glm + features + interactions")
    refitted = model.refit(data)
    assert refitted.added_features == model.added_features
    assert refitted.interactions.height == model.interactions.height


def test_it_says_what_changed_and_warns_about_tests(policies, monkeypatch, capsys):
    data, train, test, _ = prepare(policies)
    model = FitModel(train, "glm")
    monkeypatch.setattr(settings, "verbose", True)
    refitted = model.refit(data)
    told = capsys.readouterr().out
    assert "Refitted on 3,000 rows" in told
    assert "Half of the predictions moved by less than" in told
    EvaluateModel(refitted, test)
    assert "refitted on all the data" in capsys.readouterr().out
    EvaluateModel(model, test)
    assert "refitted" not in capsys.readouterr().out


def test_columns_must_match(policies):
    _, train, _, _ = prepare(policies)
    model = FitModel(train, "glm", params={"without": "c"})
    extra = policies.with_columns(new=pl.col("a") ** 2 + pl.col("b"))
    refitted = model.refit(LoadData(extra, "claims", exposure="exposure"))
    assert refitted.features == model.features
    with pytest.raises(ValueError, match="uses b, which this data does not have"):
        model.refit(LoadData(policies.drop("b"), "claims", exposure="exposure"))


def test_wrong_inputs_are_explained(policies):
    data, train, test, _ = prepare(policies)
    model = FitModel(train, "glm")
    for part in (train, test):
        with pytest.raises(ValueError, match="Pass all the data"):
            model.refit(part)
    with pytest.raises(ValueError, match="does not say how it was fitted"):
        FitQuantiles(train, 0.9, params={"fits": 1}).refit(data)


def test_a_built_model_can_be_refitted(policies):
    build = BuildModel(policies, "claims", exposure="exposure", models=["glm"], folds=2)
    assert "build.model.refit(build.data)" in build.explain()
    assert build.model.refit(build.data).meta["n_rows"] == 3000
