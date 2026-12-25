"""Mistakes that people make, and what they are told."""

import numpy as np
import polars as pl
import pytest
import xlsxwriter

import modelling_toolkit as mt
from modelling_toolkit import (
    CompareModels,
    EvaluateModel,
    FitModel,
    FitQuantiles,
    LoadData,
    SplitData,
    settings,
)
from modelling_toolkit.core.settings import Settings
from modelling_toolkit.models import engines


@pytest.fixture
def data(policies):
    return LoadData(policies, "ClaimNb")


@pytest.mark.parametrize(
    "step",
    ["CleanData", "SplitData", "FitModel", "CompareModels", "FitQuantiles", "FitSeverity",
     "ForecastSeries", "SuggestCauses"],
)  # fmt: skip
def test_steps_say_what_they_need(step, policies, data):
    with pytest.raises(TypeError, match=f"{step} takes a dataset from LoadData, not a DataFrame"):
        getattr(mt, step)(policies)
    with pytest.raises(TypeError, match="Name each part of a split"):
        getattr(mt, step)(SplitData(data))


def test_other_wrong_inputs(policies, data):
    model = FitModel(data, "mean")
    for call, message in [
        (lambda: EvaluateModel(data, model), "The model comes first"),
        (lambda: EvaluateModel("glm", data), "takes a model"),
        (lambda: EvaluateModel(model, policies), "EvaluateModel takes a dataset"),
        (lambda: mt.MeasureChange(policies, "2024-01-01"), "MeasureChange takes a dataset"),
        (lambda: mt.EstimateReserves("claims.csv"), "takes the result of MakeTriangles"),
        (lambda: model.predict("new.csv"), "Read the file first"),
        (lambda: model.predict({"DrivAge": 30}), "For one row"),
        (lambda: LoadData([1, 2]), "not a list"),
    ]:
        with pytest.raises(TypeError, match=message):
            call()


def test_lazy_frames_are_read(policies, data):
    assert LoadData(policies.lazy(), "ClaimNb").fingerprint == data.fingerprint


def test_the_name_that_was_meant_is_suggested(data):
    ranges = {"tuning": {"ranges": {"max_dept": (2, 4)}}}
    for call, meant in [
        (lambda: LoadData(data.frame, "claimnb"), "ClaimNb"),
        (lambda: LoadData(data.frame, "ClaimNb", exclude="claim cost"), "ClaimCost"),
        (lambda: FitModel(data, "XGBoost"), "xgboost"),
        (lambda: FitModel(data, "glm + interaction"), "interactions"),
        (lambda: FitModel(data, "glm", params={"prior": 1}), "prior_sd"),
        (lambda: FitModel(data, "lightgbm", params={"min_child_sample": 9}), "min_child_samples"),
        (lambda: FitModel(data, "xgboost", params=ranges), "max_depth"),
        (lambda: CompareModels(data, {"a": ("catboost", {"max_dept": 3})}), "max_depth"),
        (lambda: FitQuantiles(data, params={"max_dept": 3}), "max_depth"),
        (lambda: EvaluateModel(FitModel(data, "mean"), data).ae_by("driv_age"), "DrivAge"),
    ]:
        with pytest.raises(ValueError, match=f"Did you mean '{meant}'"):
            call()


def test_long_lists_of_columns_are_cut():
    wide = pl.DataFrame({f"x{i}": [1.0, 2.0] for i in range(100)})
    with pytest.raises(ValueError, match="and 70 more"):
        LoadData(wide, "target")


def test_a_missing_file_suggests_its_neighbour(tmp_path):
    pl.DataFrame({"x": [1, 2]}).write_csv(tmp_path / "motor.csv")
    with pytest.raises(FileNotFoundError, match="Did you mean 'motor.csv'"):
        LoadData(tmp_path / "moter.csv")
    with pytest.raises(FileNotFoundError, match="is a folder"):
        LoadData(tmp_path)


@pytest.mark.parametrize(
    ("engine", "params"),
    [
        # Names that the libraries take, but not in every list of their settings
        ("xgboost", {"eta": 0.2, "lambda": 2, "max_cat_to_onehot": 4, "nthread": 1}),
        ("lightgbm", {"eta": 0.2, "lambda_l2": 2, "bagging_fraction": 0.7}),
        ("catboost", {"eta": 0.2, "l2_leaf_reg": 2, "max_depth": 3}),
        ("iblm", {"prior_sd": 0.5, "eta": 0.2}),
        ("gam", {"knot_quantiles": [0, 0.5, 1]}),
    ],
)
def test_other_names_for_settings_still_work(engine, params, data):
    trees = {} if engine == "gam" else {"n_estimators": 3}
    assert FitModel(data, engine, params={**params, **trees}).engine == engine


def test_constraints_reach_xgboost(data):
    constraints = {"monotone_constraints": "(1)", "n_estimators": 5}
    predicted = FitModel(data, "xgboost", params=constraints).predict(
        pl.DataFrame({"DrivAge": np.arange(18, 90), "Region": "North", "Density": 100.0})
    )
    assert (predicted.diff().drop_nulls() >= 0).all()


def test_a_missing_package_stops_a_comparison_before_it_starts(data, monkeypatch):
    found = engines.installed_version
    monkeypatch.setattr(
        engines, "installed_version", lambda name: None if name == "catboost" else found(name)
    )
    with pytest.raises(ImportError, match="uv sync --inexact --extra boosting"):
        CompareModels(data, ["glm", "catboost"])
    assert not (settings.cache_dir / "crossfit").exists()


def test_one_quantile_can_be_a_number(data):
    params = {"fits": 1, "n_estimators": 2}
    assert FitQuantiles(data, 0.9, params=params).levels == {"q90": 0.9}


def test_settings_take_text_and_refuse_misspelt_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    chosen = Settings(cache_dir="cache")
    assert chosen.cache_dir == tmp_path / "cache"
    with pytest.raises(AttributeError, match="no setting 'verbos'"):
        chosen.verbos = False


def test_percentiles_and_quantiles_cannot_be_mixed_up():
    """0.75 would otherwise be read as under 1%, and give a reserve far below the average."""
    grown = np.outer([100.0, 110, 120, 130], [0.5, 0.8, 0.95, 1])
    grown *= np.random.default_rng(0).uniform(0.9, 1.1, (4, 4))
    grown[np.add.outer(range(4), range(4)) > 3] = np.nan
    wide = pl.DataFrame(grown, schema=["1", "2", "3", "4"]).fill_nan(None)
    wide = wide.insert_column(0, pl.Series("Year", [2021, 2022, 2023, 2024]))
    reserves = mt.EstimateReserves(mt.MakeTriangles({"paid": wide}, origin="Year"), tail=1.0)
    assert reserves.percentile(75) > reserves.percentile(50)
    with pytest.raises(ValueError, match="pass 75"):
        reserves.percentile(0.75)
    claims = LoadData(pl.DataFrame({"Cost": np.random.default_rng(0).lognormal(8, 1, 500)}), "Cost")
    with pytest.raises(ValueError, match="pass 0.99"):
        mt.FitSeverity(claims).quantile(99)
    with pytest.raises(ValueError, match="The 90th percentile is 0.9"):
        FitQuantiles(claims, 90)


def test_dates_values_and_periods_say_what_was_meant():
    rng = np.random.default_rng(0)
    days = pl.date_range(pl.date(2021, 1, 1), pl.date(2023, 12, 31), eager=True)
    frame = pl.DataFrame(
        {
            "Day": days,
            "State": rng.choice(["QLD", "NSW"], len(days)),
            "Claims": rng.poisson(3, len(days)),
        }
    )
    data = LoadData(frame, "Claims", time="Day")
    with pytest.raises(ValueError, match="year-month-day"):
        mt.MeasureChange(data, "01/02/2023", objective="poisson")
    with pytest.raises(ValueError, match="Did you mean 'QLD'"):
        mt.MeasureChange(data, "2023-01-01", {"State": "Qld"}, objective="poisson")
    with pytest.raises(ValueError, match="Did you mean 'month'"):
        mt.MeasureChange(data, "2023-01-01", period="monthly")
    named, coded = (
        mt.ForecastSeries(data, every=every, methods="theta") for every in ("quarter", "1q")
    )
    assert named.table.equals(coded.table)


def test_a_workbook_says_which_sheet_was_read(tmp_path):
    path = tmp_path / "claims.xlsx"
    with xlsxwriter.Workbook(path) as book:
        for name, value in (("Read me", 1), ("Motor 2024", 2)):
            pl.DataFrame({"x": [value]}).write_excel(book, name)
    assert "Others: Motor 2024" in LoadData(path).notes[0]
    assert LoadData(path, sheet="Motor 2024").frame["x"].to_list() == [2]
    with pytest.raises(ValueError, match="Did you mean 'Motor 2024'"):
        LoadData(path, sheet="motor2024")
