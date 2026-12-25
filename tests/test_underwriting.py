"""RecommendTerms on policies whose problems are known."""

import numpy as np
import polars as pl
import pytest
from scipy import stats

from modelling_toolkit import FitModel, FitQuantiles, FitSeverity, LoadData, RecommendTerms

LIMITS = [1000, 5000, 20_000, 10_000_000]


def simulate(n: int, seed: int) -> pl.DataFrame:
    """Young drivers in the North claim far more, which a model without interactions misses."""
    rng = np.random.default_rng(seed)
    age, region = rng.integers(18, 80, n), rng.choice(["North", "South", "East"], n)
    years = rng.uniform(0.2, 1, n)
    frame = pl.DataFrame(
        {"Age": age, "Region": region, "Value": rng.lognormal(3, 0.5, n), "Years": years}
    )
    return frame.with_columns(Claims=pl.Series(rng.poisson(true_rate(frame) * years)))


def true_rate(frame: pl.DataFrame) -> pl.Series:
    return pl.Series(np.where((frame["Age"] < 30) & (frame["Region"] == "North"), 1.2, 0.2))


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    from modelling_toolkit import settings

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "cache_dir", tmp_path_factory.mktemp("cache"))
        train = LoadData(simulate(8000, 0), "Claims", exposure="Years", name="motor")
        glm = FitModel(train, "glm", params={"prior_sd": 1.0})
        return train, glm, FitModel(train, "xgboost", params={"fits": 1})


@pytest.fixture(scope="module")
def severity():
    amounts = stats.lognorm(1.2, scale=1500).rvs(3000, random_state=0)
    return FitSeverity(LoadData(pl.DataFrame({"Cost": amounts}), "Cost"))


def one(**changes) -> pl.DataFrame:
    usual = {"Age": 50, "Region": "South", "Value": 20.0, "Years": 1.0, "Premium": 1000.0}
    schema = {"Age": pl.Int64, "Region": pl.String, "Premium": pl.Float64}
    return pl.DataFrame(
        {name: [value] for name, value in (usual | changes).items()}, schema_overrides=schema
    )


def test_refers_where_the_models_disagree(fitted):
    train, glm, trees = fitted
    cases = simulate(3000, 1)
    terms = RecommendTerms(glm, train, cases, second=trees, max_gap=1.5)
    table = terms.table
    np.testing.assert_allclose(table["second_opinion"], trees.predict(cases))
    np.testing.assert_allclose(table["gap"], table["second_opinion"] / table["expected"])
    error = np.log(table["expected"] / (true_rate(cases) * cases["Years"]))
    wrong, refer = np.abs(error.to_numpy()) > np.log(1.5), table["refer"].to_numpy()
    assert wrong[refer].mean() > 1.5 * wrong[~refer].mean()
    assert table.filter("refer")["reasons"].str.contains("xgboost says|training").all()
    assert (table.filter(~pl.col("refer"))["reasons"] == "").all()

    where = terms.stability()
    assert where["share_apart"].is_sorted(descending=True)
    assert set(where["feature"]) == {"Age", "Region", "Value"}
    regions = where.filter(pl.col("feature") == "Region")
    assert regions["value"][0] == "North"
    assert regions["cases"].sum() == 3000 and regions["training_rows"].sum() == 8000


def test_few_cases_count_as_disagreeing_by_default(fitted):
    train, glm, trees = fitted
    every = RecommendTerms(glm, train, train, second=trees, max_gap=1.5).table["gap"]
    apart = pl.select(pl.max_horizontal(every, 1 / every)).to_series()
    assert (apart >= 1.5).mean() > 0.06
    terms = RecommendTerms(glm, train, train, second=trees)
    assert (apart >= terms.max_gap).mean() == pytest.approx(0.05, abs=0.002)
    # Rows that are equally far apart are all referred, or none are
    flat = LoadData(simulate(4000, 5).drop("Age", "Value"), "Claims", exposure="Years")
    glm = FitModel(flat, "glm")
    terms = RecommendTerms(glm, flat, flat, second="mean")
    assert terms.table["refer"].mean() > 0.2


def test_a_case_is_judged_the_same_in_any_batch(fitted):
    train, glm, trees = fitted
    cases = simulate(300, 2)
    together = RecommendTerms(glm, train, cases, second=trees).table
    alone = pl.concat(
        RecommendTerms(glm, train, cases[i : i + 1], second=trees).table for i in range(20)
    )
    assert (
        together[:20]
        .drop("expected", "second_opinion", "gap")
        .equals(alone.drop("expected", "second_opinion", "gap"))
    )


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"Age": 99}, "Age 99 is above the training data (79)"),
        ({"Age": 3}, "Age 3 is below the training data (18)"),
        ({"Region": "West"}, "Region 'West' is not in the training data"),
        ({"Age": None}, "Age is missing, and never was in training"),
        ({"Region": None}, "Region is missing, and never was in training"),
        ({"Region": " South "}, ""),
        ({}, ""),
    ],
)
def test_refers_what_is_unlike_the_training_data(fitted, changes, reason):
    train, glm, trees = fitted
    row = RecommendTerms(glm, train, one(**changes), second=trees, max_gap=100).table.row(
        0, named=True
    )
    assert (row["refer"], row["reasons"]) == (bool(reason), reason)


def test_counts_the_training_rows_that_are_alike():
    frame = simulate(8000, 0).with_columns(
        Age=pl.when(pl.int_range(pl.len()) < 5).then(200).otherwise("Age"),
        Region=pl.when(pl.int_range(pl.len()) < 1).then(pl.lit("Island")).otherwise("Region"),
    )
    train = LoadData(frame, "Claims", exposure="Years")
    glm = FitModel(train, "glm")
    cases = one(Age=200, Region="Island")
    found = RecommendTerms(glm, train, cases, second="mean", max_gap=1e9)
    assert found.table["reasons"][0] == (
        "only 5 training rows have Age near 200; only 1 training row has Region 'Island'"
    )
    assert found.summary.rows() == [("unlike the training data", 1, 1.0, 1)]
    assert not RecommendTerms(glm, train, cases, second="mean", max_gap=1e9, min_alike=1).table[
        "refer"
    ][0]


def test_limits_follow_the_premium(fitted, severity):
    train, glm, trees = fitted
    options = {"second": trees, "max_gap": 100, "severity": severity, "limits": LIMITS}
    cases = pl.concat(one(Premium=premium) for premium in (1.0, 400.0, 600.0, 1e6, None))
    terms = RecommendTerms(glm, train, cases, **options, premium="Premium", max_loss_ratio=0.8)
    table, claims = terms.table, glm.predict(cases)[0]
    cost = {limit: claims * severity.limited_mean(limit) for limit in LIMITS[:3]}
    for row in table[:4].iter_rows(named=True):
        allowed = 0.8 * cases["Premium"][table["loss_ratio"].to_list().index(row["loss_ratio"])]
        affordable = [limit for limit in LIMITS[:3] if cost[limit] <= allowed]
        assert row["limit"] == (max(affordable) if affordable else None)
        assert row["expected_cost"] == pytest.approx(cost[row["limit"] or 1000])
        assert row["refer"] == (not affordable)
    assert table["limit"][0] is None and table["limit"][3] == 20_000
    assert "even at the lowest limit" in table["reasons"][0]
    assert (
        table["limit"][4] is None and table["reasons"][4] == "Premium is missing or not above zero"
    )
    assert any("10,000,000" in note for note in terms.notes)

    # Without a budget, everyone gets the highest limit that the claims support
    assert RecommendTerms(glm, train, cases, **options).table["limit"].to_list() == [20_000] * 5
    capped = RecommendTerms(glm, train, one(), **options, max_expected=cost[5000] * 1.001).table
    assert capped["limit"].to_list() == [5000]


def test_checks_the_cost_against_the_premium():
    rng = np.random.default_rng(0)
    frame = pl.DataFrame({"x": rng.normal(size=2000)}).with_columns(
        Cost=pl.Series(rng.gamma(2, 500, 2000))
    )
    train = LoadData(frame, "Cost")
    model = FitModel(train, "glm")
    cases = pl.DataFrame({"x": [0.0, 0.0, 0.0], "Premium": [5000, 1000, 0]})
    terms = RecommendTerms(
        model, train, cases.to_pandas(), second="mean", premium="Premium", max_loss_ratio=0.7
    )  # fmt: skip
    assert terms.table["refer"].to_list() == [False, True, True]
    assert "of premium" in terms.table["reasons"][1]
    assert terms.table["loss_ratio"][0] == pytest.approx(terms.table["expected"][0] / 5000)
    over = RecommendTerms(model, train, cases, second="mean", max_expected=500)
    assert over.table["reasons"].str.contains("is above 500").all()
    assert "refer 3 (100.0%)" in repr(over)


def test_compares_odds_for_a_yes_or_no_target():
    rng = np.random.default_rng(0)
    x = rng.normal(size=3000)
    frame = pl.DataFrame({"x": x, "Lapsed": rng.random(3000) < 1 / (1 + np.exp(-2 * x))})
    train = LoadData(frame, "Lapsed")
    table = RecommendTerms(FitModel(train, "glm"), train, frame[:200], second="mean").table
    first, other = table["expected"], table["second_opinion"]
    np.testing.assert_allclose(table["gap"], other / (1 - other) / (first / (1 - first)), rtol=1e-6)
    assert table["reasons"].str.contains("times the odds").any()


def test_rejects_what_it_cannot_judge(fitted, severity):
    train, glm, trees = fitted
    cases = one()

    def refuse(match, model=glm, data=train, rows=cases, **options):
        with pytest.raises(ValueError, match=match):
            RecommendTerms(model, data, rows, **{"second": trees, **options})

    refuse("more|above 1", max_gap=1)
    refuse("both severity and limits", limits=LIMITS)
    refuse("needs premium", max_loss_ratio=0.7)
    refuse("not a cost", premium="Premium")
    refuse("no 'Price' column", severity=severity, limits=LIMITS, premium="Price")
    refuse("Fewer than 10 claims", severity=severity, limits=[1e8])
    refuse("must be amounts", severity=severity, limits=[None])
    refuse("no cases", rows=cases.clear())
    other = LoadData(simulate(500, 3).drop("Claims"), "Value", exposure="Years")
    refuse("other data", data=other)
    gaussian = FitModel(train, "glm", objective="gaussian")
    refuse("ratio", model=gaussian)
    refuse("average", model=FitQuantiles(other, [0.5], params={"fits": 1}), data=other)
