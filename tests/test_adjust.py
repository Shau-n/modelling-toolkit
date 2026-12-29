from datetime import date

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import AdjustAmounts, CleanData, EvaluateModel, FitModel, LoadData, SplitData


def claims(**columns):
    base = {"when": [date(2022, 7, 1), date(2023, 7, 1), date(2024, 7, 1)], "cost": [100.0] * 3}
    return LoadData(pl.DataFrame({**base, **columns}), "cost", time="when", name="claims")


def test_a_yearly_rate():
    data = AdjustAmounts(claims(), inflation=0.1, to="2024-07-01")
    assert data.frame["cost"].to_list() == pytest.approx([121, 110, 100], rel=1e-3)
    assert "money of 2024-07-01 at 0.1 a year" in data.notes[-1]
    assert data.fingerprint != claims().fingerprint
    # The latest date is the default, and says so
    same = AdjustAmounts(claims(), inflation=0.1)
    assert same.frame.equals(data.frame) and "Pass to=" in same.notes[-1]


@pytest.mark.parametrize(
    "index",
    [
        {2022: 100, 2023: 104, 2024: 110},
        {"2022-07-01": 100, "2023-07-01": 104, "2024-07-01": 110},
        pl.DataFrame({"year": [2024, 2022, 2023], "level": [110, 100, 104]}),
    ],
)
def test_an_index(index):
    data = AdjustAmounts(claims(), inflation=index, to="2024-07-01")
    assert data.frame["cost"].to_list() == pytest.approx([110, 110 / 1.04, 100])


def test_other_columns_and_rows_with_no_date():
    data = claims(insured=[1.0, 2.0, 3.0])
    data = data.with_frame(data.frame.with_columns(
        when=pl.when(pl.col("insured") != 2).then("when")
    ))  # fmt: skip
    found = AdjustAmounts(data, inflation=0.1, to="2024-07-01", columns=["insured"]).frame
    assert found["cost"].to_list() == [100] * 3
    assert found["insured"].to_list() == pytest.approx([1.21, 2, 3], rel=1e-3)


@pytest.mark.parametrize(
    ("developed", "expected"),
    [
        ({2023: 0.8, 2024: 0.5}, [100, 125, 200]),
        ({"2024Q2": 0.8, "2024Q3": 0.5}, [100, 100, 200]),
        ({"2023-06": 0.8, "2024-06": 0.5}, [125, 200, 100]),  # years to June
        (pl.DataFrame({"origin": ["2023", "2024"], "developed": [0.8, 0.5]}), [100, 125, 200]),
    ],
)
def test_claims_that_still_grow(developed, expected):
    data = AdjustAmounts(claims(), developed=developed)
    assert data.frame["cost"].to_list() == pytest.approx(expected)


def test_a_small_share_is_pointed_out():
    data = AdjustAmounts(claims(), developed={2024: 0.1})
    assert "1 rows are less than 30% developed" in data.notes[-1]


def test_inflation_and_growth_can_hide_each_other():
    rng = np.random.default_rng(1)
    rows, developed = 12_000, {2021: 0.98, 2022: 0.93, 2023: 0.8, 2024: 0.5}
    day = np.sort(rng.integers(0, 2920, rows))
    when = np.datetime64("2017-01-01") + day * np.timedelta64(1, "D")
    years = when.astype("datetime64[Y]").astype(int) + 1970
    share = np.array([developed.get(int(year), 1) for year in years])
    cost = rng.gamma(1.5, 1000, rows) * 1.05 ** ((day - 2920) / 365.25) * share
    data = LoadData(pl.DataFrame({"when": when, "cost": cost, "x": rng.normal(size=rows)}),
                    "cost", time="when")  # fmt: skip

    def level(**options):
        adjusted = AdjustAmounts(data, **options) if options else data
        train, test, _ = SplitData(CleanData(adjusted))
        return EvaluateModel(FitModel(train, "glm"), test).overall()["ae"]

    assert level(inflation=0.05, developed=developed) == pytest.approx(1, abs=0.04)
    assert level(inflation=0.05) < 0.95 and level(developed=developed) > 1.08
    assert 0.98 < level() < 1.1  # looks better than either, for the wrong reason


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "inflation= or developed="),
        ({"inflation": 4}, "such as 0.04"),
        ({"inflation": {2023: 1, 2024: 2}}, "does not cover"),
        ({"inflation": {2024: 1}}, "at least two"),
        ({"inflation": {2020: 1, 2025: 0}}, "above 0"),
        ({"inflation": 0.1, "columns": "when"}, "not an amount"),
        ({"inflation": 0.1, "date": "cost"}, "should hold dates"),
        ({"developed": {2024: 0.5}, "to": "2024-01-01"}, "only for inflation"),
        ({"developed": {"Q1 2024": 0.5}}, "Use names such as"),
        ({"developed": {2020: 0.9, 2021: 0.8, 2024: 0.5}}, "none missing"),
        ({"developed": {2024: 0}}, "above 0"),
    ],
)
def test_mistakes(options, message):
    with pytest.raises(ValueError, match=message):
        AdjustAmounts(claims(), **options)


def test_only_before_the_split():
    with pytest.raises(ValueError, match="before CleanData"):
        AdjustAmounts(CleanData(claims()), inflation=0.1)
