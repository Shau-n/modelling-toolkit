from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from engine_examples import LICENCE
from modelling_toolkit import CleanData, CompareModels, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.models import feature_search
from modelling_toolkit.models.engines import ENGINES
from modelling_toolkit.models.features import AVERAGE, RELATIVE, Feature, parse
from modelling_toolkit.models.objectives import Objective

ONES = np.ones
GAUSSIAN = Objective.named("gaussian")


@pytest.fixture
def loans() -> pl.DataFrame:
    """The target depends on income / debt, and on pay against the average of the occupation."""
    rng = np.random.default_rng(5)
    n = 4000
    job = rng.integers(0, 8, n)
    income, debt = rng.lognormal(4, 0.6, n), rng.lognormal(3, 0.6, n)
    pay = (1 + job) * rng.lognormal(3, 0.2, n)
    signal = 2 * np.minimum(income / debt, 8) + 8 * pay / (1 + job) / 20
    return pl.DataFrame({
        "y": signal + rng.normal(0, 1, n), "income": income, "debt": debt, "pay": pay,
        "job": [f"job {j}" for j in job], "noise": rng.normal(size=n),
    })  # fmt: skip


def split(frame: pl.DataFrame):
    return SplitData(CleanData(LoadData(frame, target="y")))


def test_finds_the_features_that_matter_and_improves_the_glm(loans):
    train, test, _ = split(loans)
    plain, better = (FitModel(train, name) for name in ("glm", "glm + features"))
    assert set(better.added_features[:2]) == {"income / debt", "pay relative to job"}
    actual = test.frame["y"]
    error = [((m.predict(test) - actual) ** 2).mean() for m in (plain, better)]
    assert error[1] < 0.6 * error[0]


@pytest.mark.parametrize("engine", sorted(set(ENGINES) - {"mean"}))
def test_every_engine_can_have_features(loans, engine, tmp_path):
    train, test, _ = split(loans[:1000])
    accepted = LICENCE if engine == "tabfm" else None
    model = FitModel(train, f"{engine} + features", params=accepted)
    # An engine that finds the pattern itself may have no use for any.
    assert any(note.startswith("Features added") for note in model.meta["notes"])
    loaded = LoadModel(model.save(tmp_path / "loans.model"))
    raw = test.frame.select(train.features)
    assert loaded.predict(raw).to_list() == pytest.approx(model.predict(test).to_list())


@pytest.mark.parametrize("engine", ["glm", "xgboost"])
def test_features_and_interactions_combine_in_either_order(loans, engine):
    train, test, _ = split(loans[:1500])
    names = "features + interactions", "interactions + features"
    first, second = (FitModel(train, f"{engine} + {name}") for name in names)
    assert "income / debt" in first.added_features
    assert any("nteraction" in note for note in first.meta["notes"])
    assert first.predict(test).to_list() == second.predict(test).to_list()


def test_features_are_only_added_when_asked_for(loans):
    assert not FitModel(split(loans)[0], "glm").added_features


@pytest.mark.parametrize("engine", ["glm", "xgboost"])
def test_adds_nothing_when_the_columns_say_it_all(engine):
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(2, 3000))
    group = rng.choice(["x", "y", "z"], 3000)
    frame = pl.DataFrame({"y": a + rng.normal(0, 1, 3000), "a": a, "b": b, "group": group})
    model = FitModel(split(frame)[0], f"{engine} + features")
    assert len(model.added_features) <= 1
    assert any(note.startswith("Features added") for note in model.meta["notes"])


def test_chosen_features_can_be_passed_back(loans):
    train, test, _ = split(loans)
    found = FitModel(train, "glm + features")
    again = FitModel(train, "glm", params={"features": found.added_features})
    assert again.added_features == found.added_features
    assert again.predict(test).to_list() == pytest.approx(found.predict(test).to_list())


def test_a_saved_model_rebuilds_features_from_raw_data(loans, tmp_path):
    train, test, _ = split(loans)
    names = ["income / debt", "pay relative to job", "average target by job"]
    model = FitModel(train, "xgboost", params={"features": names, "n_estimators": 20})
    loaded = LoadModel(model.save(tmp_path / "loans.model"))
    raw = pl.DataFrame({
        "job": ["job 1", "never seen", None], "income": [50, 60, 0], "debt": ["20", "0", "5"]
    })  # fmt: skip
    assert loaded.added_features == names
    assert loaded.predict(raw).is_finite().all()
    assert loaded.predict(test).to_list() == pytest.approx(model.predict(test).to_list())
    # One row at a time gives the same answer, so nothing is learned from the rows being scored.
    assert loaded.predict(raw[:1])[0] == loaded.predict(raw)[0]


def test_training_rows_do_not_see_their_own_target():
    rng = np.random.default_rng(1)
    n = 2000
    frame = pl.DataFrame({"id": rng.integers(0, 700, n)})
    target = rng.normal(size=n)
    folds = np.arange(n) % 5
    feature = Feature(AVERAGE, ("id",))
    before = feature.build_unseen(frame, target, ONES(n), folds, GAUSSIAN)
    assert abs(np.corrcoef(before, target)[0, 1]) < 0.1
    changed = np.where(folds == 0, 99.0, target)
    after = feature.build_unseen(frame, changed, ONES(n), folds, GAUSSIAN)
    assert (before[folds == 0] == after[folds == 0]).all()


def test_every_fold_learns_its_own_features(loans, monkeypatch):
    seen = []
    learn = Feature.learn

    def spy(self, frame, *others):
        seen.append(frame.height)
        return learn(self, frame, *others)

    monkeypatch.setattr(Feature, "learn", spy)
    train, _, _ = split(loans)
    models = {"x": ("glm", {"features": ["pay relative to job"]})}
    CompareModels(train, models, folds=3)
    assert max(seen) < 0.7 * train.n_rows


def test_comparison_accepts_the_short_form(loans):
    comparison = CompareModels(split(loans)[0], ["glm", "glm + features"], folds=2)
    assert comparison.best == "glm + features"
    assert comparison.specifications["glm + features"] == ("glm", {"features": "auto"})


def test_thin_groups_move_to_the_average():
    keys = pl.DataFrame({"g": ["a"] * 500 + ["b"] * 500 + ["c"]})
    rng = np.random.default_rng(0)
    target = np.r_[rng.normal(0, 1, 500), rng.normal(1, 1, 500), 9.0]
    learned = Feature(AVERAGE, ("g",)).learn(keys, target, ONES(1001), GAUSSIAN)
    groups = learned.learned["groups"]
    assert groups["b"] == pytest.approx(target[500:1000].mean(), abs=0.02)
    assert groups["c"] < 5


def test_relative_is_a_ratio_for_amounts_and_a_difference_otherwise():
    frame = pl.DataFrame({"g": ["a", "b"] * 500, "pay": [10.0, 20.0] * 500, "z": [-1.0, 1.0] * 500})
    pay, z = (
        Feature(RELATIVE, (name, "g")).learn(frame, ONES(1000), ONES(1000), GAUSSIAN).build(frame)
        for name in ("pay", "z")
    )
    assert pay == pytest.approx(1, abs=0.02)
    assert z == pytest.approx(0, abs=0.02)


def test_names_are_read_back_even_when_columns_contain_operators():
    columns = ["a / b", "c", "x and y", "z", "d"]
    for name in ("a / b / c", "c - d", "average target by x and y and z", "c relative to a / b"):
        assert parse(name, columns).name == name
    assert parse("average target by x and y and z", columns).columns == ("x and y", "z")


@pytest.mark.parametrize("name", ["income / y", "income", "income ? debt", "average target by"])
def test_unreadable_features_and_the_target_are_refused(loans, name):
    with pytest.raises(ValueError, match="Cannot read the feature"):
        FitModel(split(loans)[0], "glm", params={"features": [name]})


def test_bad_options_are_explained(loans):
    train, _, _ = split(loans)
    with pytest.raises(ValueError, match="must be 'auto' or a list"):
        FitModel(train, "glm", params={"features": "income / debt"})
    with pytest.raises(ValueError, match="Cannot add 'magic'"):
        FitModel(train, "glm + magic")


def test_exposure_and_large_data_are_handled(monkeypatch):
    monkeypatch.setattr(feature_search, "MOST_ROWS", 6000)
    rng = np.random.default_rng(4)
    n = 12_000
    power, weight = rng.uniform(40, 200, n), rng.uniform(600, 2000, n)
    exposure = rng.uniform(0.2, 1, n)
    rate = 0.1 * np.exp(14 * power / weight)
    frame = pl.DataFrame({
        "y": rng.poisson(rate * exposure), "exposure": exposure, "power": power, "weight": weight
    })  # fmt: skip
    model = FitModel(split(frame)[0], "glm + features")
    assert model.added_features == ["weight / power"]
    assert model.metrics["actual_vs_expected"] == pytest.approx(1)


def test_an_average_of_the_target_cannot_pass_by_having_seen_the_tested_rows():
    """The engine is already right here, so nothing is left to find.

    With averages from all the other folds, 7 of these 40 samples passed.
    """
    passed = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        a, b = rng.integers(0, 12, (2, 3000))
        right = rng.normal(0, 0.7, 12)[a] + rng.normal(0, 0.7, 12)[b]
        task = SimpleNamespace(
            objective=Objective.named("gaussian"), weight=ONES(3000),
            target=right + rng.normal(size=3000),
        )  # fmt: skip
        folds = rng.permutation(3000) % 10
        values = Feature(AVERAGE, ("a", "b")).build_unseen(
            pl.DataFrame({"a": a, "b": b}), task.target, task.weight, folds % 2, GAUSSIAN
        )
        passed += feature_search._Errors(task, right, folds).gain(values, halves=True)[1] > 2
    assert passed <= 2
