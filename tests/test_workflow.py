import numpy as np
import polars as pl
import pytest

from engine_examples import EXAMPLES
from modelling_toolkit import BuildModel, CleanData, FitModel, LoadData, SplitData
from modelling_toolkit.explain import _strongest_features
from modelling_toolkit.models.engines import ENGINES


def test_matches_the_separate_steps_and_keeps_the_winner_settings():
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=(2, 2000))
    frame = pl.DataFrame({"x": x, "z": z, "y": x + rng.normal(size=2000)})
    params = {"prior_sd": 0.5}
    build = BuildModel(frame, "y", models={"mine": ("glm", params)}, exclude="z")
    train, test, holdout = SplitData(CleanData(LoadData(frame, "y", exclude="z")))
    assert build.comparison.best == "mine"
    assert build.model.fingerprint == FitModel(train, "glm", params=params).fingerprint
    assert build.model.features == ["x"]
    assert build.results.frame.height == len(test)
    assert build.holdout.fingerprint == holdout.fingerprint


def test_needs_a_target(policies):
    with pytest.raises(ValueError, match="Name the column to predict"):
        BuildModel(policies)


def test_reads_the_target_from_a_decisions_file(policies, tmp_path):
    path = LoadData(policies, "ClaimNb").save_decisions(tmp_path / "motor.toml")
    assert BuildModel(policies, decisions=path, models="glm").model.target == "ClaimNb"


@pytest.fixture
def costs() -> pl.DataFrame:
    """Total cost for each policy: mostly zero, and higher in the city and for larger ``x``."""
    rng = np.random.default_rng(3)
    x, city = rng.normal(size=3000), rng.random(3000) < 0.4
    size = rng.gamma(2, 400 * np.exp(0.5 * x + 0.5 * city))
    region = np.where(city, "city", "country")
    return pl.DataFrame({"x": x, "region": region, "y": size * (rng.random(3000) < 0.4)})


def test_passes_on_every_choice(costs):
    data = LoadData(costs, "y")
    build = BuildModel(
        data, models=["glm"], objective="tweedie", tweedie_power=1.7, folds=3, test=0.3,
        holdout=0.1, method="random", seed=5,
    )  # fmt: skip
    assert build.data is data
    assert len(build.test) == pytest.approx(900, abs=5)
    assert len(build.holdout) == pytest.approx(300, abs=5)
    assert build.comparison.meta["folds"] == 3
    objective = build.model.objective
    assert (objective.name, objective.power) == ("tweedie", 1.7)
    chosen = {"objective": "tweedie", "tweedie_power": 1.7, "seed": 5}
    assert build.model.fingerprint == FitModel(build.train, "glm", **chosen).fingerprint


def test_says_which_option_was_meant(costs):
    with pytest.raises(TypeError, match="no option 'fold'. Did you mean 'folds'"):
        BuildModel(costs, "y", fold=3)
    with pytest.raises(ValueError, match="already loaded"):
        BuildModel(LoadData(costs, "y"), exclude="x")
    train, _, _ = SplitData(CleanData(LoadData(costs, "y")))
    with pytest.raises(ValueError, match="before it was split"):
        BuildModel(train)


def test_explains_a_good_model_and_what_to_do_next(costs):
    build = BuildModel(costs, "y", models=["glm", "gam"], objective="tweedie")
    text = build.explain()
    assert text.startswith("In short: g")
    assert "clearly better than giving everyone the average" in text
    assert f"On {len(build.test)} rows" in text
    assert "which is within chance" in text
    assert "What matters most to it: x, region." in text
    assert 'ae_by("x")' in text
    assert "e+0" not in text


def test_points_to_a_readable_model_that_is_as_good():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1500)
    frame = pl.DataFrame({"x": x, "y": x + rng.normal(size=1500)})
    build = BuildModel(frame, "y", models=["glm", "iblm"])
    if build.comparison.best == "iblm":
        assert 'build.comparison.fit("glm")' in build.explain()
    else:
        assert "iblm did about as well" in build.explain() or "than iblm" in build.explain()


def test_says_when_the_average_is_as_good():
    rng = np.random.default_rng(1)
    frame = pl.DataFrame(rng.normal(size=(800, 3)), schema=["a", "b", "y"])
    text = BuildModel(frame, "y", models="glm").explain()
    assert "nothing here predicts y clearly better than giving everyone the average" in text


def test_lists_open_decisions_first():
    rng = np.random.default_rng(0)
    last = rng.lognormal(6, 0.8, 5000)
    frame = pl.DataFrame({"last_year": last, "y": last * rng.normal(1.04, 0.05, 5000)})
    frame = frame.with_columns(age=pl.Series(rng.integers(18, 90, 5000)))
    build = BuildModel(frame, "y", models="glm")
    assert build.train.open_decisions
    assert f"1. {build.train.open_decisions[0]}" in build.explain()


def test_saves_every_table_to_a_workbook(costs, tmp_path):
    build = BuildModel(costs, "y", models="glm", objective="tweedie")
    path = build.save_tables(tmp_path / "new folder" / "results.xlsx")
    sheets = pl.read_excel(path, sheet_id=0)
    assert list(sheets) == [
        "Summary", "Comparison", "Test results", "Lift", "Model terms", "Columns",
        "Actual vs expected",
    ]  # fmt: skip
    assert sheets["Summary"]["Summary"][0].startswith("In short: glm")
    assert sheets["Lift"]["actual"].sum() == pytest.approx(build.results.frame["actual"].sum())


@pytest.mark.parametrize(
    "engine", [name for name in ENGINES if name != "mean" and not ENGINES[name].matches_total]
)
def test_ranks_features_the_same_way_for_every_engine(engine, costs):
    train = LoadData(costs.with_columns(noise=pl.Series(np.arange(3000) % 2)), "y")
    model = FitModel(train, engine, objective="tweedie", params=EXAMPLES[engine].quick)
    assert _strongest_features(model.terms)[:2] == ["x", "region"]


def test_says_when_costs_have_moved_since_the_training_period():
    rng = np.random.default_rng(0)
    days = np.sort(rng.integers(0, 2000, 6000))
    x = rng.normal(size=6000)
    date = pl.Series(np.datetime64("2018-01-01") + days).cast(pl.Date)
    cost = rng.gamma(5, 200 * np.exp(0.3 * x + days / 2000))
    build = BuildModel(pl.DataFrame({"date": date, "x": x, "cost": cost}), "cost", models="glm")
    text = build.explain()
    assert "so its level is off" in text
    assert '1. Find out when its level went off: show(build.results.ae_by("date"))' in text
