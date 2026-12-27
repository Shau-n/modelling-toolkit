import datetime as dt

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import (
    CleanData,
    CompareModels,
    EvaluateModel,
    FitModel,
    LoadData,
    SplitData,
)
from modelling_toolkit.evaluation import compare
from modelling_toolkit.models.crossfit import make_folds
from modelling_toolkit.models.metrics import gini_index

FAST = {"small": ("xgboost", {"n_estimators": 30}), "glm": "glm"}


def split(frame, target="claims", **options):
    return SplitData(CleanData(LoadData(frame, target, **options)))


def panel(customers=300, periods=12, seed=0) -> pl.DataFrame:
    """The same customers every month, each with their own claim rate, whatever their age."""
    rng = np.random.default_rng(seed)
    months = [dt.date(2023 + k // 12, k % 12 + 1, 1) for k in range(periods)]
    rate = np.repeat(rng.gamma(0.5, 0.6, customers), periods)
    return pl.DataFrame(
        {
            "policy_id": np.repeat(np.arange(customers) + 100_000, periods),
            "driver_age": np.repeat(rng.uniform(18, 85, customers).round(2), periods),
            "month": months * customers,
            "claims": rng.poisson(rate),
        }
    )


@pytest.fixture
def comparison(policies):
    return CompareModels(split(policies, "ClaimNb")[0], FAST)


def test_every_training_row_is_scored_once(comparison, policies):
    train = split(policies, "ClaimNb")[0]
    assert comparison.frame["row"].to_list() == list(range(len(train)))
    assert comparison.frame["actual"].to_list() == train.frame["ClaimNb"].to_list()
    assert comparison.frame.null_count().select(pl.selectors.starts_with("expected")).row(0) == (
        0, 0, 0,
    )  # fmt: skip


def test_no_row_is_scored_by_a_model_that_saw_it():
    """Refitting a fold by hand, without the rows it scores, gives the same predictions."""
    frame = panel(periods=1).drop("policy_id", "month")
    train = split(frame)[0]
    result = CompareModels(train, ["glm"], folds=3, objective="poisson")
    folds = result.frame["fold"]
    for fold in (1, 2, 3):
        rest = train.with_frame(train.frame.filter(folds != fold))
        scored = train.frame.filter(folds == fold)
        by_hand = FitModel(rest, "glm", objective="poisson").predict(scored)
        ours = result.frame.filter(pl.col("fold") == fold)["expected: glm"]
        assert ours.to_list() == pytest.approx(by_hand.to_list())


def test_baseline_is_always_there_and_defines_zero(comparison):
    row = comparison.table.row(by_predicate=pl.col("model") == "mean", named=True)
    assert row["explained"] == 0
    assert row["gini_normalised"] == pytest.approx(0, abs=0.1)


def test_rounding_noise_does_not_rank_a_constant():
    rng = np.random.default_rng(0)
    weight = rng.uniform(0.1, 1, 1000)
    constant = 0.1 * weight / weight
    assert len(np.unique(constant)) > 1
    assert gini_index(rng.poisson(1, 1000) * 1.0, constant, weight) == pytest.approx(0)


def test_real_effect_is_clear_and_noise_is_not():
    rng = np.random.default_rng(3)
    x = rng.normal(size=3000)
    frame = pl.DataFrame({"x": x, "signal": 2 * x + rng.normal(size=3000)})
    clear = CompareModels(split(frame, "signal")[0], ["glm"])
    assert clear.table["model"].to_list() == ["glm", "mean"]
    assert clear.table["verdict"].to_list() == ["best", "clearly worse"]
    assert "glm is clearly the best" in repr(clear)

    noise = frame.select("x", noise=pl.Series(rng.normal(size=3000)))
    unclear = CompareModels(split(noise, "noise")[0], ["glm"])
    assert "No model is clearly better than using no factors" in repr(unclear)


def test_folds_by_time_train_on_the_past_and_leave_customers_out():
    train = split(panel())[0]
    frame = train.frame
    folds = make_folds(frame, train, 3, "auto", seed=0)
    assert (folds.method, folds.column) == ("time", "month")
    for fold in range(folds.count):
        known = frame.filter(pl.Series(folds.training_rows(fold)))
        scored = frame.filter(pl.Series(folds.scored == fold))
        assert known["month"].max() < scored["month"].min()
        seen = scored["policy_id"].is_in(known["policy_id"].unique().implode())
        assert seen.to_list() == folds.seen[folds.scored == fold].tolist()
        assert 0 < seen.sum() < len(seen)


def test_folds_by_time_say_what_they_cover():
    train = split(panel())[0]
    periods = CompareModels(train, ["glm"], folds=3).meta["periods"]
    months = train.frame["month"]
    assert len(periods) == 3 and periods[-1].endswith(str(months.max()))
    starts = [period.split(" to ")[0] for period in periods]
    assert starts == sorted(starts) and starts[0] > str(months.min())
    no_dates = split(panel().drop("month"))[0]
    assert CompareModels(no_dates, ["glm"], folds=3).meta["periods"] is None


def test_folds_by_customer_keep_customers_together_and_are_balanced():
    train = split(panel().drop("month"))[0]
    folds = make_folds(train.frame, train, 5, "auto", seed=0)
    assert (folds.method, folds.column, folds.count) == ("group", "policy_id", 5)
    table = pl.DataFrame({"id": train.frame["policy_id"], "fold": folds.scored})
    assert table.group_by("id").agg(pl.col("fold").n_unique())["fold"].max() == 1
    assert table["fold"].value_counts()["count"].min() > 0.1 * len(table)


def test_fewer_periods_than_folds_is_reported():
    comparison = CompareModels(split(panel(periods=6))[0], ["glm"], folds=5)
    assert comparison.frame["fold"].n_unique() < 5
    assert "folds could be filled" in repr(comparison)


def test_recognising_customers_is_exposed():
    """Trees learn each customer's own rate from their exact age, which is no use for others."""
    deep = {"deep": ("xgboost", {"n_estimators": 300, "max_depth": 8}), "glm": "glm"}
    comparison = CompareModels(split(panel(customers=600, periods=24))[0], deep)
    shares = {
        (row["seen"], row["model"]): row["explained"]
        for row in comparison.by_seen().iter_rows(named=True)
    }
    assert shares[True, "deep"] > 0.05
    assert shares[False, "deep"] < 0
    assert comparison.best == "deep"
    assert "deep is best overall, but not for a policy_id that is not in training" in repr(
        comparison
    )


def test_repeating_customers_does_not_add_evidence():
    rng = np.random.default_rng(0)
    excess, weight = rng.normal(size=200), np.ones(200)
    once = compare._spread(excess, weight, pl.Series(range(200)))
    five = compare._spread(np.tile(excess, 5), np.ones(1000), pl.Series(list(range(200)) * 5))
    assert five / 1000 == pytest.approx(once / 200)


def test_interval_without_customers_matches_the_usual_formula():
    rng = np.random.default_rng(0)
    excess = rng.normal(size=200)
    ours = compare._spread(excess, np.ones(200), pl.Series([None] * 200, dtype=pl.String))
    assert ours == pytest.approx(excess.std(ddof=1) * np.sqrt(200))


def test_adding_a_model_only_fits_that_one(policies, monkeypatch):
    train = split(policies, "ClaimNb")[0]
    first = CompareModels(train, ["glm"])
    fitted = []
    original = compare.predict_unseen

    def record(*args):
        fitted.append(args[3])
        return original(*args)

    monkeypatch.setattr(compare, "predict_unseen", record)
    second = CompareModels(train, FAST)
    assert fitted == ["xgboost"]
    assert second.frame["expected: glm"].equals(first.frame["expected: glm"])
    CompareModels(train, FAST)
    assert fitted == ["xgboost"]


def test_text_classes_and_severity_work():
    rng = np.random.default_rng(1)
    x = rng.normal(size=1500)
    frame = pl.DataFrame(
        {
            "x": x,
            "left": np.where(rng.random(1500) < 1 / (1 + np.exp(-2 * x)), "yes", "no"),
            "cost": rng.gamma(2, 500, 1500) * np.exp(0.5 * x),
        }
    )
    for target, objective in (("left", "binary"), ("cost", "gamma")):
        other = "cost" if target == "left" else "left"
        result = CompareModels(split(frame.drop(other), target)[0], ["glm"], objective=objective)
        assert result.objective.name == objective
        assert result.best == "glm"


def test_double_lift_adds_up_and_plots(comparison):
    table = comparison.double_lift("small", "glm", bins=5)
    assert table["exposure"].sum() == pytest.approx(comparison.frame["weight"].sum())
    actual = (table["actual_rate"] * table["exposure"]).sum()
    assert actual == pytest.approx(comparison.frame["actual"].sum())
    ratio = table["small_rate"] / table["glm_rate"]
    assert ratio.to_list() == sorted(ratio)
    chart = comparison.plot_double_lift("small", "glm")
    assert len(chart.figure.axes[0].lines) == 3
    with pytest.raises(ValueError, match="No model called"):
        comparison.double_lift("small", "catboost")


def test_misuse_is_refused(policies):
    train, test, holdout = split(policies, "ClaimNb")
    for part in (test, holdout):
        with pytest.raises(ValueError, match="Compare models on the training set"):
            CompareModels(part)
    with pytest.raises(ValueError, match="No engine called"):
        CompareModels(train, ["nonsense"])
    with pytest.raises(ValueError, match="kept for the model with no factors"):
        CompareModels(train, {"mean": "glm"})
    with pytest.raises(ValueError, match="does not allow commercial"):
        CompareModels(train, ["glm", "tabfm"])
    with pytest.raises(ValueError, match="folds must be"):
        CompareModels(train, folds=1)


def test_mean_model_can_be_fitted_and_evaluated(policies):
    train, test, _ = split(policies, "ClaimNb")
    model = FitModel(train, "mean")
    assert EvaluateModel(model, test).metrics["deviance_explained"] == pytest.approx(0)
    assert model.metrics["actual_vs_expected"] == pytest.approx(1)


def test_fits_a_compared_model_with_the_same_choices():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1500)
    frame = pl.DataFrame({"x": x, "y": rng.gamma(2, np.exp(x))})
    train, _, _ = SplitData(LoadData(frame, "y"))
    params = {"prior_sd": 0.5}
    comparison = CompareModels(
        train, {"tight": ("glm", params)}, objective="tweedie", tweedie_power=1.6
    )
    model = comparison.fit()
    # On its own, FitModel would choose gamma for this target
    assert (model.objective.name, model.objective.power) == ("tweedie", 1.6)
    chosen = {"objective": "tweedie", "tweedie_power": 1.6}
    assert model.fingerprint == FitModel(train, "glm", params=params, **chosen).fingerprint
    assert comparison.fit("mean").engine == "mean"
    with pytest.raises(ValueError, match="No model called 'tigt'. Did you mean 'tight'"):
        comparison.fit("tigt")


def test_compares_with_and_without_a_column():
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=(2, 1500))
    frame = pl.DataFrame({"x": x, "z": z, "y": x + rng.normal(size=1500)})
    train, _, _ = SplitData(LoadData(frame, "y"))
    versions = {"all": "glm", "no x": ("glm", {"without": "x"}), "x": ("glm", {"only": ["x"]})}
    comparison = CompareModels(train, versions)
    explained = dict(comparison.table.select("model", "explained").iter_rows())
    assert explained["no x"] < 0.05 < explained["x"]
    assert comparison.fit("no x").features == ["z"]
    with pytest.raises(ValueError, match=r"Not in the data: \['zz'\]"):
        CompareModels(train, {"a": ("glm", {"without": "zz"})})
