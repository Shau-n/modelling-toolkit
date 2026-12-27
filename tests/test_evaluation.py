import json

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn import metrics as sk

from engine_examples import EXAMPLES
from modelling_toolkit import CleanData, EvaluateModel, FitModel, LoadData, SplitData, settings
from modelling_toolkit.models.engines import ENGINES
from modelling_toolkit.models.metrics import gini_index
from modelling_toolkit.models.objectives import Objective


@pytest.fixture
def splits(policies):
    return SplitData(CleanData(LoadData(policies, "ClaimNb")))


@pytest.fixture
def evaluation(splits):
    train, test, _ = splits
    return EvaluateModel(FitModel(train, "glm"), test)


@pytest.mark.parametrize(
    ("name", "reference"),
    [
        ("poisson", sk.mean_poisson_deviance),
        ("gamma", sk.mean_gamma_deviance),
        ("tweedie", lambda y, m, sample_weight: sk.mean_tweedie_deviance(
            y, m, sample_weight=sample_weight, power=1.5)),
        ("gaussian", sk.mean_squared_error),
        ("binary", lambda y, m, sample_weight: 2 * sk.log_loss(y, m, sample_weight=sample_weight)),
    ],
)  # fmt: skip
def test_deviance_matches_scikit_learn(name, reference):
    rng = np.random.default_rng(0)
    weight, mean = rng.uniform(0.1, 1, 500), rng.uniform(0.1, 0.9, 500)
    y = {"gamma": rng.gamma(2, 1, 500), "gaussian": rng.normal(size=500),
         "binary": rng.integers(0, 2, 500).astype(float)}.get(
             name, rng.poisson(1, 500) * 1.0)  # fmt: skip
    ours = Objective.named(name).deviance(y, mean, weight)
    assert ours == pytest.approx(reference(y, mean, sample_weight=weight))


def test_normalised_gini_is_twice_auc_minus_one():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000).astype(float)
    score = np.round(y * 0.3 + rng.random(1000), 1)  # rounded, so there are ties
    weight = rng.uniform(0.1, 1, 1000)
    normalised = gini_index(y, score, weight) / gini_index(y, y, weight)
    assert normalised == pytest.approx(2 * sk.roc_auc_score(y, score, sample_weight=weight) - 1)


@pytest.mark.parametrize("column", ["DrivAge", "Region", "Density", "Country", "ClaimStatus"])
def test_ae_tables_add_up(evaluation, column):
    table = evaluation.ae_by(column)
    frame = evaluation.frame
    assert table["rows"].sum() == frame.height
    for name in ("actual", "expected"):
        assert table[name].sum() == pytest.approx(frame[name].sum())
    assert table["ae"].to_list() == pytest.approx((table["actual"] / table["expected"]).to_list())
    assert (table["ae_low"] >= 0).all() and (table["ae_low"] <= table["ae"]).all()
    assert (table["ae"] < table["ae_high"]).all()
    if column == "Density":
        assert table[column][-1] == "(missing)"
    if column == "DrivAge":
        assert table.height == 10
        assert table["exposure"].min() > 0.6 * table["exposure"].max()


@pytest.mark.parametrize("engine", [e for e in ENGINES if not ENGINES[e].matches_total])
def test_ae_is_exactly_one_on_training_data(engine):
    """A property of the models, so no stored answer is needed.

    A log link is balanced in total. An unpenalised Poisson GLM is also balanced for each level of
    each factor, which checks the exposure, weights and grouping.
    """
    rng = np.random.default_rng(5)
    n = 5000
    region, vehicle = rng.choice(["A", "B", "C"], n), rng.choice(["hatch", "ute"], n)
    exposure = rng.uniform(0.1, 1, n)
    rate = 0.3 * np.where(region == "A", 2, 1) * np.where(vehicle == "ute", 1.5, 1)
    claims = rng.poisson(rate * exposure)
    frame = pl.DataFrame(
        {"claims": claims, "exposure": exposure, "region": region, "vehicle": vehicle}
    )
    data = LoadData(frame, "claims", exposure="exposure")
    params = EXAMPLES[engine].tiny
    if engine == "glm":
        params = {"prior_sd": 1e5, "gradient_tol": 1e-10}
    model = FitModel(data, engine, params=params)
    evaluation = EvaluateModel(model, data)
    assert evaluation.metrics["actual_vs_expected"] == pytest.approx(1, abs=1e-9)
    if engine == "glm":
        for factor in ("region", "vehicle"):
            assert evaluation.ae_by(factor)["ae"].to_list() == pytest.approx(
                [1] * frame[factor].n_unique(), abs=1e-6
            )


def test_interval_covers_the_truth_about_95_percent_of_the_time():
    """With a correct model, A/E of 1 should fall outside the interval about 1 time in 20."""
    rng = np.random.default_rng(0)
    group = rng.integers(0, 15, 12_000)
    misses = 0
    for _ in range(20):
        frame = pl.DataFrame({"y": rng.poisson(0.1, 12_000), "g": group, "x": rng.random(12_000)})
        data = LoadData(frame, "y", keep=["g"])
        table = EvaluateModel(FitModel(data, "glm", params={"prior_sd": 0.001}), data).ae_by("g")
        misses += ((table["ae_low"] > 1) | (table["ae_high"] < 1)).sum()
    assert 3 <= misses <= 30  # 15 expected out of 300


def test_lift_rises_and_is_calibrated(evaluation):
    lift = evaluation.lift(5)
    assert lift["bin"].to_list() == ["1", "2", "3", "4", "5"]
    assert lift["expected_rate"].is_sorted()
    assert (lift["lift"] * lift["exposure"]).sum() / lift["exposure"].sum() == pytest.approx(1)


def test_holdout_needs_confirmation_and_is_logged(splits, capsys, monkeypatch):
    train, _, holdout = splits
    model = FitModel(train, "glm")
    with pytest.raises(ValueError, match="final=True"):
        EvaluateModel(model, holdout)
    monkeypatch.setattr(settings, "verbose", True)
    EvaluateModel(model, holdout, final=True)
    EvaluateModel(model, holdout, final=True)
    EvaluateModel(FitModel(train, "glm", params={"prior_sd": 2}), holdout, final=True)
    out = capsys.readouterr().out
    assert out.count("used for 1 model(s)") == 2 and "used for 2 model(s)" in out
    log = (settings.cache_dir / "holdout_log.jsonl").read_text().splitlines()
    assert len(log) == 3 and json.loads(log[0])["model"] == model.fingerprint


def test_rows_without_a_target_are_left_out(policies):
    data = LoadData(policies, "ClaimNb")
    model = FitModel(data, "glm")
    gaps = policies.with_columns(ClaimNb=pl.when(pl.int_range(pl.len()) > 9).then("ClaimNb"))
    assert EvaluateModel(model, LoadData(gaps, "ClaimNb")).frame.height == 3990


def test_says_when_the_test_is_on_the_training_data(splits, capsys, monkeypatch):
    monkeypatch.setattr(settings, "verbose", True)
    train, test, _ = splits
    model = FitModel(train, "glm")
    EvaluateModel(model, train)
    assert "fitted on this data" in capsys.readouterr().out
    EvaluateModel(model, test)
    assert "fitted on this data" not in capsys.readouterr().out


def test_fitting_says_how_many_rows_it_left_out(policies):
    few = policies.with_columns(Exposure=pl.when(pl.int_range(pl.len()) > 4).then("Exposure"))
    notes = FitModel(LoadData(few, "ClaimNb"), "glm").meta["notes"]
    assert any(note.startswith("5 of 4,000 rows were left out") for note in notes)


def test_plots_draw(evaluation, tmp_path):
    for name, figure in {
        "bins": evaluation.plot_ae("DrivAge"),
        "levels": evaluation.plot_ae("Region"),
        "lift": evaluation.plot_lift(),
    }.items():
        figure.savefig(tmp_path / f"{name}.png")
        assert (tmp_path / f"{name}.png").stat().st_size > 5000


def test_finds_the_groups_a_model_gets_wrong():
    rng = np.random.default_rng(0)
    n = 20_000
    x, region = rng.normal(size=n), rng.choice(["a", "b", "c", "d"], n)
    right = 0.2 * np.exp(0.3 * x)
    frame = pl.DataFrame({"x": x, "region": region, "y": rng.poisson(right)})
    train, test, _ = SplitData(LoadData(frame, "y"))
    model = FitModel(train, "glm")
    assert not EvaluateModel(model, test).ae_by_feature()["stands_out"].any()

    doubled = test.frame.with_columns(
        y=pl.when(pl.col("region") == "c").then(pl.col("y") * 2).otherwise("y")
    )
    results = EvaluateModel(model, test.with_frame(doubled))
    table = results.ae_by_feature()
    wrong = table.filter(pl.col("feature") == "region", "stands_out")
    assert wrong["level"].to_list() == ["c"]
    one = table.filter(pl.col("feature") == "region").drop("feature", "stands_out")
    assert_frame_equal(one.rename({"level": "region"}), results.ae_by("region"))


def test_large_claims_alone_do_not_make_a_group_stand_out():
    rng = np.random.default_rng(2)
    n = 6000
    frame = pl.DataFrame(rng.normal(size=(n, 4)), schema=list("abcd")).with_columns(
        y=pl.Series((rng.random(n) < 0.1) * rng.gamma(0.7, 1000, n))
    )
    train, test, _ = SplitData(LoadData(frame, "y"))
    model = FitModel(train, "glm", objective="tweedie")
    assert not EvaluateModel(model, test).ae_by_feature()["stands_out"].any()


def test_groups_dates_by_the_calendar():
    rng = np.random.default_rng(0)
    start = np.datetime64("2020-01-01")
    for days, groups in ((300, 10), (1500, 17), (4000, 11)):
        dates = pl.Series(start + rng.integers(0, days, 3000)).cast(pl.Date)
        frame = pl.DataFrame({"date": dates, "x": rng.normal(size=3000), "y": rng.poisson(1, 3000)})
        data = LoadData(frame, "y")
        table = EvaluateModel(FitModel(data, "mean", objective="poisson"), data).ae_by("date")
        assert table.height == groups
        assert table["date"][0] == "2020-01-01"
        assert table["rows"].sum() == 3000
