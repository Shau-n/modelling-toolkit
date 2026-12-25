import numpy as np
import polars as pl
import pytest

from engine_examples import EXAMPLES
from modelling_toolkit import CompareModels, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.models import tuning
from modelling_toolkit.models.engines import find_engine
from modelling_toolkit.models.tuning import read_options

FEW = {"trials": 2}


def simulate(n: int = 1500, *, signal: float = 1.0, seed: int = 0) -> pl.DataFrame:
    """Counts that rise in a straight line on the log scale, which deep trees follow badly."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    exposure = rng.uniform(0.2, 1, n)
    mean = 0.5 * np.exp(signal * x @ [0.4, 0.3, 0.2, 0.1])
    columns = {f"x{i}": x[:, i] for i in range(4)}
    region = rng.choice(["North", "South"], n)
    counts = rng.poisson(mean * exposure)
    return pl.DataFrame({"y": counts, "exposure": exposure, "region": region, **columns})


def load(frame: pl.DataFrame, **options):
    return LoadData(frame, "y", exposure="exposure", **options)


def test_better_settings_are_found_and_can_be_passed_back():
    train, test, _ = SplitData(load(simulate(4000)))
    wide = {"n_estimators": 100, "learning_rate": 0.3}  # overfits unless something holds it back
    plain = FitModel(train, "xgboost", params=wide)
    tuned = FitModel(train, "xgboost + tuning", params=wide)
    assert tuned.tuned
    assert not set(tuned.tuned) & set(wide)
    actual = test.frame["y"] / test.frame["exposure"]
    weight = test.frame["exposure"].to_numpy()
    before, after = (
        model.objective.deviance(actual.to_numpy(), rate.to_numpy(), weight)
        for model in (plain, tuned)
        for rate in [model.predict(test, per_unit=True)]
    )
    assert after < before
    again = FitModel(train, "xgboost", params={**wide, **tuned.tuned})
    assert again.predict(test).to_list() == tuned.predict(test).to_list()


@pytest.mark.parametrize("engine", EXAMPLES)
def test_every_engine_accepts_tuning(engine, tmp_path):
    train, test, _ = SplitData(load(simulate(600)))
    model = FitModel(train, engine, params={**EXAMPLES[engine].tiny, "tuning": FEW})
    trials = model.meta["tuning"]["trials"]
    if find_engine(engine).tunable:
        assert len(trials) == FEW["trials"]
        assert all(trial["deviance"] is not None for trial in trials)
    else:
        assert any(note.startswith("Nothing to tune") for note in model.meta["notes"])
    loaded = LoadModel(model.save(tmp_path / "tuned.model"))
    assert loaded.tuned == model.tuned
    raw = test.frame.select("exposure", *train.features)
    assert loaded.predict(raw).to_list() == pytest.approx(model.predict(test).to_list())


def test_keeps_the_defaults_when_no_trial_is_clearly_better(monkeypatch):
    monkeypatch.setattr(tuning, "LEAST_T", np.inf)
    train = load(simulate())
    model = FitModel(train, "glm + tuning")
    assert model.tuned == {}
    assert any(note.startswith("Tuning kept the defaults") for note in model.meta["notes"])
    plain = FitModel(train, "glm").predict(train).to_list()
    assert model.predict(train).to_list() == pytest.approx(plain)


def test_trials_that_fail_are_passed_over(monkeypatch):
    fit = tuning.predict_unseen

    def fails_when_changed(frame, data, folds, engine, objective, params, seed):
        if params.get("prior_sd", 0) > limit:
            raise ValueError("Training diverged.")
        return fit(frame, data, folds, engine, objective, params, seed)

    monkeypatch.setattr(tuning, "predict_unseen", fails_when_changed)
    for limit in (0, 0.5):
        model = FitModel(load(simulate()), "glm + tuning", force=True)
        failed = [trial["deviance"] is None for trial in model.meta["tuning"]["trials"]]
        assert all(failed) if limit == 0 else 0 < sum(failed) < len(failed)
        assert model.tuned.get("prior_sd", 0) <= limit


def test_other_extras_are_added_after_tuning(monkeypatch):
    seen = []
    fit = tuning.predict_unseen

    def spy(frame, data, folds, engine, objective, params, seed):
        seen.append(params)
        return fit(frame, data, folds, engine, objective, params, seed)

    monkeypatch.setattr(tuning, "predict_unseen", spy)
    train = load(simulate())
    model = FitModel(train, "glm + features + interactions + tuning", params={"tuning": 2})
    assert not {"features", "interactions", "tuning"} & set().union(*seen)
    for start in ("Tun", "Features added"):
        assert any(note.startswith(start) for note in model.meta["notes"])
    seen.clear()
    FitModel(train, "glm", params={"features": ["x0 * x1"], "tuning": 2})
    assert all(params["features"] == ["x0 * x1"] for params in seen)


def test_a_customer_or_a_later_date_is_never_used_to_choose(monkeypatch):
    found = []
    make = tuning.make_folds

    def spy(*args):
        found.append(make(*args))
        return found[-1]

    monkeypatch.setattr(tuning, "make_folds", spy)
    rng = np.random.default_rng(0)
    frame = simulate().with_columns(
        customer=pl.Series(rng.integers(0, 500, 1500)),
        date=pl.date(2024, 1, 1) + pl.duration(days=pl.Series(rng.integers(0, 700, 1500))),
    )
    FitModel(load(frame.drop("date"), group="customer"), "glm", params={"tuning": 1})
    FitModel(load(frame.drop("customer"), time="date"), "glm", params={"tuning": 1})
    assert len(found) == 4  # two for each model, for the search and then the check
    by_customer, _, by_time, _ = found
    assert (found[0].scored != found[1].scored).any()
    assert (by_customer.method, by_time.method) == ("group", "time")
    for fold in range(by_customer.count):
        inside = set(frame["customer"].filter(pl.Series(by_customer.training_rows(fold))))
        assert not inside & set(frame["customer"].filter(pl.Series(by_customer.scored == fold)))


def test_comparison_tunes_in_every_fold(monkeypatch):
    sizes = []
    make = tuning.make_folds

    def spy(frame, *args):
        sizes.append(frame.height)
        return make(frame, *args)

    monkeypatch.setattr(tuning, "make_folds", spy)
    train = load(simulate())
    comparison = CompareModels(train, {"tuned": ("glm", {"tuning": 2})}, folds=3)
    assert len(set(sizes)) > 1
    assert len(sizes) == 2 * 3  # folds for the search, and others for the check
    assert max(sizes) < 0.7 * train.n_rows
    assert comparison.specifications["tuned"] == ("glm", {"tuning": 2})


def test_options():
    ranges = find_engine("xgboost").tunable
    assert read_options("auto", "xgboost", {}) == (ranges, tuning.TRIALS)
    assert read_options(40, "xgboost", {"max_depth": 3})[1] == 40
    assert "max_depth" not in read_options("auto", "xgboost", {"max_depth": 3})[0]
    own = {"ranges": {"gamma": (0.0, 5.0)}}
    assert read_options(own, "xgboost", {}) == (own["ranges"], tuning.TRIALS_EACH)
    for wrong in ("yes", 0, True, 2.5, {"trial": 3}):
        with pytest.raises(ValueError, match="tuning must be"):
            read_options(wrong, "xgboost", {})
    for ends in ((5, 2), (1,), ("a", "b"), 3):
        with pytest.raises(ValueError, match="range for max_depth must be"):
            read_options({"ranges": {"max_depth": ends}}, "xgboost", {})
    with pytest.raises(ValueError, match="both a value and a range"):
        read_options({"ranges": {"max_depth": (2, 5)}}, "xgboost", {"max_depth": 3})


def test_values_stay_inside_their_range():
    ranges = {"max_depth": (2, 4), "reg_lambda": (0.01, 100.0), "subsample": (0.8, 1.0)}
    options = {"ranges": ranges, "trials": 12}
    model = FitModel(load(simulate(500)), "xgboost", params={"n_estimators": 5, "tuning": options})
    trials = [trial["params"] for trial in model.meta["tuning"]["trials"]]
    for name, (low, high) in ranges.items():
        assert all(low <= trial[name] <= high for trial in trials)
    assert all(isinstance(trial["max_depth"], int) for trial in trials)
