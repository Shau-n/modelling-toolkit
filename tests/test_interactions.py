import json

import numpy as np
import polars as pl
import pytest

from engine_examples import EXAMPLES
from modelling_toolkit import CleanData, CompareModels, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.models import glm
from modelling_toolkit.models.encoding import Inputs
from modelling_toolkit.models.engines import ENGINES
from modelling_toolkit.models.interactions import Axis, describe, interaction_effect, surface

GLM = "glm + interactions"
FAST = {"n_estimators": 40, "learning_rate": 0.1}


def simulate(objective: str = "poisson", *, pair: bool = True, seed: int = 0, n: int = 12_000):
    """Every feature matters alone. ``age`` also matters more in one region, if ``pair``."""
    rng = np.random.default_rng(seed)
    age, value = rng.uniform(18, 80, n), rng.normal(size=n)
    related = age + rng.normal(0, 10, n)  # a stand-in for age, which should not get the credit
    region, fuel = rng.choice(["A", "B", "C"], n), rng.choice(["petrol", "diesel"], n)
    slope = (age - 49) / 31
    effect = 0.5 * slope**2 + 0.2 * value + 0.4 * (region == "B") + 0.2 * (fuel == "diesel")
    if pair:
        effect = effect + 0.8 * slope * (region == "C")
    mean = np.exp(effect)
    target = {
        "poisson": lambda: rng.poisson(0.3 * mean),
        "gamma": lambda: rng.gamma(2, 500 * mean),
        "gaussian": lambda: rng.normal(100 * effect, 60),
        "binary": lambda: np.where(rng.random(n) < 1 / (1 + np.exp(1 - 2 * effect)), "yes", "no"),
    }[objective]()
    return pl.DataFrame(
        {"y": target, "age": age, "related": related, "value": value, "region": region,
         "fuel": fuel}
    )  # fmt: skip


def pairs(model) -> list[tuple[str, str]]:
    return model.interactions.select("first", "second").rows()


@pytest.mark.parametrize("objective", ["poisson", "gamma", "gaussian", "binary"])
def test_finds_the_true_pair_and_predicts_better(objective):
    train, test, _ = SplitData(LoadData(simulate(objective), "y"))
    model, plain = FitModel(train, GLM), FitModel(train, "glm")
    assert pairs(model) == [("age", "region")]
    assert model.interactions["low"][0] > 0
    assert "age × region" in repr(model)
    actual = model.actual(test.frame).to_numpy()
    losses = [
        model.objective.unit_deviance(actual, m.predict(test).to_numpy()).mean()
        for m in (model, plain)
    ]
    assert losses[0] < losses[1]
    assert pairs(plain) == []


def test_finds_nothing_when_effects_are_separate():
    for seed in range(8):
        data = LoadData(simulate(pair=False, seed=seed, n=4000), "y")
        assert pairs(FitModel(data, GLM)) == [], f"seed {seed}"


def test_only_the_latest_rows_judge_a_pair_when_there_are_dates():
    """A pair that has stopped working is not worth adding."""
    old, new = simulate(seed=1), simulate(pair=False, seed=2, n=4000)
    dates = pl.date(2024, 1, 1) + pl.duration(days=pl.int_range(pl.len()) // 20)
    frame = pl.concat([old, new])
    assert pairs(FitModel(LoadData(frame, "y"), GLM)) == [("age", "region")]
    assert pairs(FitModel(LoadData(frame.with_columns(date=dates), "y"), GLM)) == []


def test_named_pairs_are_kept_and_scored():
    data = LoadData(simulate(), "y")
    params = {"interactions": [("value", "fuel"), ("region", "age")]}
    model = FitModel(data, "glm", params=params)
    assert pairs(model) == params["interactions"]
    useless, useful = model.interactions["low"]
    assert useless < 0 < useful


@pytest.mark.parametrize(
    ("wanted", "message"),
    [
        ([("age", "speed")], "'speed' is not a feature"),
        ([("age", "age")], "two different"),
        ([("age", "fuel"), ("fuel", "age")], "twice"),
        ("age", "must be 'auto'"),
        (True, "must be 'auto'"),
    ],
)
def test_explains_pairs_it_cannot_use(wanted, message):
    with pytest.raises(ValueError, match=message):
        FitModel(LoadData(simulate(n=500), "y"), "glm", params={"interactions": wanted})


def test_terms_list_the_relativities_of_a_pair():
    model = FitModel(LoadData(simulate(), "y"), GLM)
    cells = model.terms.filter(pl.col("feature") == "age × region")
    assert cells["exposure_share"].sum() == pytest.approx(1)
    old = cells.filter(pl.col("level").str.starts_with("79"))
    ranked = dict(old.select("level", "relativity").rows())
    assert max(ranked, key=ranked.get).endswith("× C")


def test_main_effects_carry_the_average_so_that_a_pair_shows_only_the_difference(monkeypatch):
    frame = simulate().with_columns(
        age=pl.when(pl.int_range(pl.len()) % 10 > 0).then("age"),
        region=pl.when(pl.int_range(pl.len()) % 11 > 0).then("region"),
    )
    params = {"interactions": [("age", "region"), ("region", "fuel")]}
    data = LoadData(frame, "y")
    model = FitModel(data, "glm", params=params)
    cells = model.terms.filter(pl.col("feature") == "age × region").with_columns(
        pl.col("level").str.split(" × ").list.to_struct(fields=["age", "region"])
    )
    average = (pl.col("coefficient") * pl.col("exposure_share")).sum()
    for side in ("age", "region"):
        by_side = cells.unnest("level").group_by(side).agg(average)
        assert by_side["coefficient"].to_numpy() == pytest.approx(0, abs=1e-6)

    def unseparated(effects, share):
        return np.zeros(len(effects)), np.zeros(effects.shape[1]), effects

    monkeypatch.setattr(glm, "separate", unseparated)
    raw = FitModel(data, "glm", params=params, force=True)
    assert not raw.terms.equals(model.terms)
    assert raw.predict(frame).to_numpy() == pytest.approx(model.predict(frame).to_numpy())


def test_scores_raw_data_with_gaps_and_new_levels(tmp_path):
    frame = (
        simulate()
        .drop("related")
        .with_columns(
            age=pl.when(pl.int_range(pl.len()) % 10 > 0).then("age"),
            region=pl.when(pl.int_range(pl.len()) % 11 > 0).then("region"),
        )
    )
    train, test, _ = SplitData(CleanData(LoadData(frame, "y")))
    model = FitModel(train, GLM)
    assert ("age", "region") in pairs(model)
    expected = model.predict(test).to_numpy()
    raw = test.frame.select(frame.columns)
    assert model.predict(raw).to_numpy() == pytest.approx(expected)
    copy = LoadModel(model.save(tmp_path / "glm.model"))
    assert copy.predict(raw).to_numpy() == pytest.approx(expected)
    assert copy.interactions.equals(model.interactions)
    odd = raw.head(3).with_columns(region=pl.lit("Mars"), age=pl.Series([None, 1.0, 500.0]))
    assert np.isfinite(model.predict(odd).to_numpy()).all()
    assert np.isfinite(model.predict(raw.drop("age")).to_numpy()).all()


def test_pairs_are_chosen_again_in_each_fold(monkeypatch):
    """Otherwise the rows that score a model would also have chosen its interactions."""
    sizes = []
    search = glm.find_pairs

    def spy(axes, task, *args, **kwargs):
        sizes.append(len(task.target))
        return search(axes, task, *args, **kwargs)

    monkeypatch.setattr(glm, "find_pairs", spy)
    data = LoadData(simulate(n=5000), "y")
    comparison = CompareModels(data, ["glm", GLM], folds=4)
    assert len(sizes) == 4
    assert max(sizes) < 0.8 * 5000
    assert comparison.best == GLM
    assert comparison.specifications[GLM] == ("glm", {"interactions": "auto"})


def test_a_level_can_be_missing_from_the_rows_a_fold_learns_from():
    """Allstate claims have many flags that are the same on all but a few rows."""
    frame = simulate("gamma", n=4500)
    row = pl.int_range(pl.len())
    flags = {f"flag {i}": pl.when(row == 7 * i).then(pl.lit("yes")).otherwise(pl.lit("no"))
             for i in range(40)}  # fmt: skip
    spikes = {f"spike {i}": pl.when(row == 11 * i).then(1.0).otherwise(0.0) for i in range(5)}
    data = LoadData(frame.with_columns(**flags, **spikes), "y")
    assert len(data.features) == 50
    model = FitModel(data, GLM)
    assert model.metrics["actual_vs_expected"] == pytest.approx(1, abs=0.01)
    assert model.metrics["deviance_explained"] > 0.2


def test_a_surface_passes_through_its_table():
    first = Axis.numeric("x", [0.0, 1.0, 3.0], missing=True)
    second = Axis.categorical("c", ["a", "b"], missing=False)
    table = np.arange(8.0).reshape(4, 2)
    x = np.array([0, 1, 3, 2, 9, np.nan, 1])
    codes = np.array([0, 1, 1, 0, 0, 1, -1])
    inputs = Inputs({"x": x}, {"c": codes}, len(x))
    saved = json.loads(json.dumps(describe(first, second, table)))
    # At each knot, half way between two, beyond the last, missing, and a level never seen
    expected = [0, 3, 5, 3, 4, 7, 0]
    assert interaction_effect(saved, inputs).tolist() == expected
    padded = np.pad(table, (0, 1)).ravel()
    assert (surface(first, second, inputs) @ padded).tolist() == expected


def test_rare_levels_and_gaps_share_a_place():
    axis = Axis.categorical("c", [f"level {i}" for i in range(50)], missing=True)
    codes = np.array([0, 18, 19, 49, -1])
    assert axis.size == 20
    assert axis.nearest(Inputs({}, {"c": codes}, 5)).tolist() == [0, 18, 19, 19, 19]


CORRECTED = [name for name in EXAMPLES if name != "mean" and not ENGINES[name].own_interactions]


@pytest.mark.parametrize("engine", CORRECTED)
def test_every_engine_can_use_named_pairs(engine, tmp_path):
    train, test, _ = SplitData(LoadData(simulate(), "y"))
    quick = EXAMPLES[engine].quick
    params = {**quick, "interactions": [("region", "age")]}
    model, plain = FitModel(train, engine, params=params), FitModel(train, engine, params=quick)
    assert pairs(model) == [("region", "age")]
    cells = model.terms.filter(pl.col("feature") == "region × age")
    assert cells["exposure_share"].sum() == pytest.approx(1)
    assert model.terms["importance"].sum() == pytest.approx(1)
    change = model.predict(test).to_numpy() / plain.predict(test).to_numpy()
    assert change.std() > 0
    copy = LoadModel(model.save(tmp_path / "saved.model"))
    assert copy.predict(test.frame).to_numpy() == pytest.approx(model.predict(test).to_numpy())


@pytest.mark.parametrize("objective", ["poisson", "gamma", "gaussian", "binary"])
def test_corrects_an_engine_that_cannot_combine_features(objective):
    """Trees with one split are additive, so they miss the pair."""
    train, test, _ = SplitData(LoadData(simulate(objective), "y"))
    stumps = {"max_depth": 1, "n_estimators": 150, "learning_rate": 0.1}
    model = FitModel(train, "xgboost + interactions", params=stumps)
    plain = FitModel(train, "xgboost", params=stumps)
    assert ("age", "region") in pairs(model)
    actual = model.actual(test.frame).to_numpy()
    losses = [
        model.objective.unit_deviance(actual, m.predict(test).to_numpy()).mean()
        for m in (model, plain)
    ]
    assert losses[0] < losses[1]


def test_adds_nothing_to_an_engine_that_misses_nothing():
    train, test, _ = SplitData(LoadData(simulate(n=6000), "y"))
    model = FitModel(train, "xgboost + interactions", params=FAST)
    assert pairs(model) == []
    assert "No two-way interactions" in repr(model)
    assert model.predict(test).equals(FitModel(train, "xgboost", params=FAST).predict(test))


def test_other_engines_stop_early_on_rows_they_can_see_when_there_are_dates():
    frame = simulate(n=3000).with_columns(
        date=pl.date(2024, 1, 1) + pl.duration(days=pl.int_range(pl.len()) // 10)
    )
    params = {"interactions": [("age", "region")], "fits": 2}
    for data in (LoadData(frame, "y"), LoadData(frame.drop("date"), "y")):
        assert pairs(FitModel(data, "xgboost", params=params)) == [("age", "region")]


def test_an_extreme_value_cannot_make_a_correction_explode():
    frame = simulate("gamma", n=3000)
    frame = frame.with_columns(y=pl.when(pl.int_range(pl.len()) < 3).then(1e7).otherwise("y"))
    params = {**FAST, "interactions": [("age", "region"), ("value", "fuel")]}
    data = LoadData(frame, "y")
    model, plain = FitModel(data, "xgboost", params=params), FitModel(data, "xgboost", params=FAST)
    change = np.log(model.predict(frame).to_numpy() / plain.predict(frame).to_numpy())
    assert np.abs(change).max() < 5


def test_ebm_finds_and_takes_pairs_in_its_own_way():
    data = LoadData(simulate(n=3000), "y")
    quick = {"fits": 1}
    assert len(pairs(FitModel(data, "ebm + interactions", params=quick))) == 5
    chosen = FitModel(data, "ebm", params={**quick, "interactions": [("age", "region")]})
    assert pairs(chosen) == [("age", "region")]
    assert pairs(FitModel(data, "ebm", params={**quick, "interactions": False})) == []
    with pytest.raises(ValueError, match="not a feature"):
        FitModel(data, "ebm", params={"interactions": [("age", "agee")]})


def test_names_what_can_follow_an_engine():
    data = LoadData(simulate(n=500), "y")
    with pytest.raises(ValueError, match="Cannot add 'magic' to glm. Available: interactions"):
        FitModel(data, "glm + magic")
