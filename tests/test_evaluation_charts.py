"""The charts of one model's test results, and the ranges behind them."""

import datetime as dt
from functools import cache

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from chart_results import ABOUT, rates
from modelling_toolkit import EvaluateModel, FitModel, LoadData
from modelling_toolkit.evaluation.curve_plots import (
    plot_calibration,
    plot_gini,
    plot_residuals,
)
from modelling_toolkit.evaluation.curves import (
    calibration,
    lorenz,
    place_residuals,
    quantile_residuals,
)
from modelling_toolkit.evaluation.evaluate import _clear_misses
from modelling_toolkit.evaluation.plots import (
    About,
    plot_actual_expected,
    plot_actual_expected_groups,
    plot_actual_expected_over_time,
    plot_actual_expected_pair,
    plot_worst_features,
)
from modelling_toolkit.evaluation.ranges import likely_totals, simulate_totals, typical_gap
from modelling_toolkit.models.distribution import learn_distribution
from modelling_toolkit.models.metrics import gini_index
from modelling_toolkit.models.objectives import Objective

PROFIT = About(target="Profit", rate="Mean Profit", weight="Rows", model="glm",
               source="Data: made up for tests", ratio=False)  # fmt: skip
MONTHS = [f"{month} 2024" for month in ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug")]


def band_table(column, names, ae, expected=400.0, exposure=5000.0) -> pl.DataFrame:
    """Bands with claim counts, and the ranges that the toolkit gives them."""
    expected = np.broadcast_to(np.asarray(expected, dtype=float), len(names))
    actual = np.round(np.asarray(ae) * expected)
    low, high = likely_totals(actual, expected, expected)
    return pl.DataFrame({
        column: names, "rows": [9000] * len(names), "exposure": [exposure] * len(names),
        "actual": actual, "expected": expected,
    }).with_columns(
        actual_rate=pl.col("actual") / exposure, expected_rate=pl.col("expected") / exposure,
        ae=pl.col("actual") / pl.col("expected"), ae_low=pl.Series(low / expected),
        ae_high=pl.Series(high / expected), actual_rate_low=pl.Series(low / exposure),
        actual_rate_high=pl.Series(high / exposure),
    )  # fmt: skip


def differences(column, names, values) -> pl.DataFrame:
    values = np.asarray(values, dtype=float)
    return pl.DataFrame({
        column: names, "rows": [900] * len(names), "exposure": [900.0] * len(names),
        "actual": values * 900, "expected": [0.0] * len(names), "actual_rate": values,
        "expected_rate": [0.0] * len(names), "ae": pl.Series([None] * len(names), dtype=pl.Float64),
        "ae_low": pl.Series([None] * len(names), dtype=pl.Float64),
        "ae_high": pl.Series([None] * len(names), dtype=pl.Float64),
        "actual_rate_low": values - 1.5, "actual_rate_high": values + 1.5,
        "difference": values, "difference_low": values - 1.5, "difference_high": values + 1.5,
    })  # fmt: skip


def groups(**options):
    ae = [0.98, 1.03, 1.35, 0.9, 0.0, 2.2]
    names = ["Hatch", "Sedan", "Ute", "Van", "Motorhome", "(missing)"]
    table = band_table("Body", names, ae, expected=[900, 700, 300, 90, 5, 1])
    return plot_actual_expected_groups(table, "Body", about=ABOUT, options=options)


def over_time(**options):
    ae = [1.01, 0.97, 1.02, 0.96, 1.05, 1.13, 1.2, 1.28]
    table = band_table("Month", MONTHS, ae)
    return plot_actual_expected_over_time(table, "Month", about=ABOUT, options=options)


def pair(**options):
    ages, cars = ["18 to 29", "30 to 49", "50 to 99"], ["Hatch", "Ute", "Van", "Motorhome"]
    ae = [1.02, 1.6, 0.9, 1.4, 0.97, 1.05, 0.8, 0.0, 1.01, 0.96, 1.1]
    cells = [(age, car) for age in ages for car in cars][: len(ae)]  # the last pair has no data
    expected = [900, 300, 200, 5, 1200, 500, 250, 4, 1100, 450, 220]
    table = band_table("DrivAge", [age for age, _ in cells], ae, expected=expected)
    table = table.insert_column(1, pl.Series("Body", [car for _, car in cells]))
    return plot_actual_expected_pair(
        table, "DrivAge", "Body", orders=[ages, cars], about=ABOUT, options=options
    )


def worst_features(clear=True, **options):
    table = pl.DataFrame({
        "feature": ["DrivAge", "BonusMalus", "VehBrand", "Region", "VehGas"],
        "bands": [10, 8, 11, 22, 2], "typical_gap": [0.09, 0.056, 0.057, 0.064, 0.004],
        "chance_low": [0.024, 0.01, 0.027, 0.047, 0.001],
        "chance_high": [0.063, 0.049, 0.067, 0.088, 0.032],
        "beyond": [0.07, 0.04, 0.03, 0.0, 0.0],
        "chance": [0.0001 if clear else 0.02, 0.015, 0.2, 0.6, 0.8],
        "furthest": ["47 to 50", None, None, None, None], "ae": [1.17, None, None, None, None],
    })  # fmt: skip
    return plot_worst_features(table, about=ABOUT, overall=1.002, options=options)


def fine_bins(slope=1.0, count=100) -> pl.DataFrame:
    """Totals in bins of equal exposure for a model whose predictions are too flat by ``slope``."""
    rate = 0.03 * np.exp(np.linspace(0, 2.5, count))
    expected = 1000 * rate
    actual = 1000 * rate**slope * (rate.sum() / (rate**slope).sum())
    actual = simulate_totals(actual, actual, 1)[0]
    return pl.DataFrame({"rows": [2000] * count, "weight": [1000.0] * count, "actual": actual,
                         "expected": expected, "variance": expected})  # fmt: skip


def calibrated(slope=1.0, **options):
    return plot_calibration(calibration(fine_bins(slope)), about=ABOUT, options=options)


def gini(**options):
    bins = fine_bins()
    rng = np.random.default_rng(0)
    rate = rng.poisson(np.repeat(bins["expected"].to_numpy() / 1000, 200)) * 1.0
    found = lorenz(bins, rate, np.ones(len(rate)), 0.36)
    return plot_gini(found, about=ABOUT, options=options)


def clustered_claims(clustered=True):
    rng = np.random.default_rng(0)
    mean = 0.1 * np.exp(rng.normal(0, 0.5, 30_000))
    actual = rng.poisson(mean * (rng.gamma(0.5, 2, len(mean)) if clustered else 1)) * 1.0
    return actual, mean, np.ones(len(mean))


def residuals(clustered=True, **options):
    found = quantile_residuals(Objective.named("poisson"), *clustered_claims(clustered))
    return plot_residuals(found, distribution="poisson", about=ABOUT, options=options)


@cache
def corrected():
    """Each fifth of the results by a distribution learned from the others."""
    actual, mean, weight = clustered_claims()
    poisson, folds = Objective.named("poisson"), np.arange(len(mean)) % 5
    found = np.zeros((3, len(mean)))
    for fold in range(5):
        held = folds == fold
        parts = (each[~held] for each in (actual, mean, weight, folds))
        learned = learn_distribution(poisson, *parts)[0]
        found[:, held] = learned.chances(actual[held], mean[held], weight[held])
    return place_residuals(found)


def residuals_corrected(**options):
    found = quantile_residuals(Objective.named("poisson"), *clustered_claims())
    return plot_residuals(
        found, distribution="poisson", about=ABOUT, corrected=corrected(), options=options
    )


CHARTS = {function.__name__: function for function in
          (groups, over_time, pair, worst_features, calibrated, gini, residuals,
           residuals_corrected)}  # fmt: skip


@pytest.mark.parametrize("name", CHARTS)
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](), f"evaluation_{name}", request.config)


@pytest.mark.parametrize("size", ["page", "slide", "wide", "phone"])
@pytest.mark.parametrize("name", CHARTS)
def test_no_words_overlap_or_are_cut_off(name, size):
    check_layout(CHARTS[name](size=size))


# --- What titles may claim ------------------------------------------------------------------------


def bands(ae, **options):
    names = [f"{i}0 to {i}9" for i in range(len(ae))]
    return plot_actual_expected(band_table("Age", names, ae), "Age", about=ABOUT, options=options)


def test_a_title_names_a_clear_miss_but_not_noise():
    assert bands([1, 1.02, 1.3, 0.99]).title == "Age 20 to 29: ClaimNb 30% above expected"
    assert bands([1, 0.6, 1.3, 1]).title == (
        "2 of 4 bands clearly miss, Age 10 to 19 most: ClaimNb 40% below expected"
    )
    # Outside its own range, but likely to be chance among 20 bands.
    noise = bands([1.12] + [1] * 19)
    assert noise.table["ae_low"][0] > 1
    assert noise.title == "Actual vs expected ClaimNb by Age"
    assert "about 1 in 20 would fall outside" in noise.subtitle


@pytest.mark.parametrize("size", ["page", "slide", "wide", "phone"])
def test_a_feature_closer_than_chance_gives_is_not_called_within_chance(size):
    def looks(gap: float) -> list[str]:
        table = worst_features().table.with_columns(
            typical_gap=pl.when(feature="VehGas").then(gap).otherwise("typical_gap"))  # fmt: skip
        chart = plot_worst_features(table, about=ABOUT, overall=1.0, options={"size": size})
        check_layout(chart)
        return [text.get_text() for text in chart.panels[0].get_legend().get_texts()]

    assert looks(0.004) == ["More than chance", "Within chance"]
    assert looks(0.0005) == ["More than chance", "Less than chance", "Within chance"]


def test_other_titles_follow_the_rule_too():
    assert worst_features().title.startswith("DrivAge fits worst: a typical gap of 9%")
    assert worst_features(clear=False).title == "How far actual is from expected, by feature"
    assert calibrated().title == "Actual vs predicted ClaimNb per Exposure, at every level"
    assert calibrated(1.5).title.startswith("Where glm predicts ClaimNb per Exposure of")
    assert "times as common as the Poisson" in residuals().title
    assert residuals(clustered=False).title == "Does the Poisson distribution suit ClaimNb?"


def test_a_clear_miss_is_shown_even_if_it_is_a_small_group():
    names = [f"G{i}" for i in range(60)]
    table = band_table("Job", names, [1.0] * 59 + [3.0], expected=[400.0] * 59 + [20.0])
    chart = plot_actual_expected_groups(table, "Job", about=ABOUT, options={})
    assert chart.title.startswith("Job G59") and chart.table["Job"][-1] == "G59"
    assert "25 of 60" in chart.subtitle


def test_a_target_that_can_be_negative_shows_differences():
    table = differences("Area", ["North", "South", "East"], [6.0, -0.5, 0.2])
    for draw in (plot_actual_expected, plot_actual_expected_groups,
                 plot_actual_expected_over_time):  # fmt: skip
        for size in ("page", "phone"):
            chart = draw(table, "Area", about=PROFIT, options={"size": size})
            check_layout(chart)
            assert chart.title.endswith("North: Profit 6 above expected")
            assert "Difference +6 (95% range 4.5 to 7.5)" in chart.tips[0].lines


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("count", [1, 2, 12, 60])
def test_time_and_pairs_cope_with_any_number(count, size):
    names = [f"A name of forty letters, as some have {i}" for i in range(count)]
    table = rates(names, "When")
    check_layout(plot_actual_expected_over_time(table, "When", about=ABOUT,
                                                options={"size": size}))  # fmt: skip
    table = table.insert_column(1, pl.Series("Who", names[::-1]))
    check_layout(plot_actual_expected_pair(table, "When", "Who", orders=[names, names],
                                           about=ABOUT, options={"size": size}))  # fmt: skip


# --- Ranges ---------------------------------------------------------------------------------------


def test_ranges_for_counts_are_the_exact_poisson_ones():
    """Compared with the usual published table (Garwood, 1936)."""
    actual, expected = np.array([0, 1, 5, 10, 100]), np.full(5, 7.0)
    low, high = likely_totals(actual, expected, expected)
    assert low == pytest.approx([0, 0.0253, 1.623, 4.795, 81.36], abs=0.01)
    assert high == pytest.approx([3.689, 5.572, 11.668, 18.390, 121.63], abs=0.01)


def test_ranges_of_large_totals_match_the_normal_ones():
    low, high = likely_totals(np.array([1e8]), np.array([1e8]), np.array([4e8]))
    assert [low[0], high[0]] == pytest.approx([1e8 - 1.96 * 2e4, 1e8 + 1.96 * 2e4], rel=1e-6)
    low, high = likely_totals(np.array([-5.0]), np.array([0.0]), np.array([4.0]), signed=True)
    assert [low[0], high[0]] == pytest.approx([-8.92, -1.08], abs=0.01)


@pytest.mark.parametrize("claims", [2, 10, 50])
def test_thin_groups_of_claim_costs_rarely_miss_by_chance(claims):
    """With a plain margin, groups with 10 expected claims missed about 20% of the time."""
    rng = np.random.default_rng(claims)
    rows = 60_000
    count = rng.poisson(0.1, rows)
    cost = np.bincount(np.repeat(np.arange(rows), count), rng.lognormal(7, 1.2, count.sum()), rows)
    group = np.arange(rows) // (claims * 10)
    frame = pl.DataFrame({"Cost": cost, "Group": group.astype(str), "x": rng.random(rows)})
    data = LoadData(frame, "Cost", keep=["Group"], group=None)
    model = FitModel(data, "mean", objective="tweedie")
    table = EvaluateModel(model, data).ae_by("Group")
    assert table["ae_low"].min() >= 0
    outside = ((table["ae_low"] > 1) | (table["ae_high"] < 1)).mean()
    assert outside <= 0.05


def test_a_customer_counts_once():
    """Rows that repeat the same results say nothing new, so ranges must not shrink."""
    rng = np.random.default_rng(0)
    once = pl.DataFrame({"Claims": rng.poisson(0.3, 2000), "Area": rng.choice(["A", "B"], 2000),
                         "Customer": np.arange(2000)})  # fmt: skip
    four = pl.concat([once] * 4)

    def width(frame, group):
        frame = frame if group else frame.drop("Customer")
        data = LoadData(frame, "Claims", group=group)
        table = EvaluateModel(FitModel(data, "mean"), data).ae_by("Area")
        return (table["ae_high"] - table["ae_low"])[0]

    assert width(four, "Customer") == pytest.approx(width(once, None), rel=0.1)
    assert width(four, None) < 0.6 * width(once, None)


def test_a_typical_gap_is_beyond_chance_one_time_in_twenty():
    rng = np.random.default_rng(0)
    weight, variance = np.array([1, 2, 3, 10, 0.5]), np.array([0.1, 0.05, 0.03, 0.01, 0.2])
    chances = [typical_gap(rng.normal(0, np.sqrt(variance)), variance, weight).chance
               for _ in range(4000)]  # fmt: skip
    assert np.mean(np.array(chances) < 0.05) == pytest.approx(0.05, abs=0.012)


def test_calibration_is_beyond_chance_one_time_in_twenty():
    bins = fine_bins(count=50)
    draws = simulate_totals(bins["expected"].to_numpy(), bins["variance"].to_numpy(), 1200)
    chances = [calibration(bins.with_columns(actual=pl.Series(draw))).chance
               for draw in draws[1000:]]  # fmt: skip
    assert np.mean(np.array(chances) < 0.05) == pytest.approx(0.05, abs=0.035)


def test_the_lorenz_curve_matches_the_gini():
    rng = np.random.default_rng(0)
    mean = np.sort(rng.gamma(2, 0.1, 20_000))
    actual, weight = rng.poisson(mean) * 1.0, np.ones(len(mean))
    expected = gini_index(actual, mean, weight)
    order = np.arange(len(mean)) // 100
    rows = pl.DataFrame({"order": order, "weight": weight, "actual": actual, "expected": mean})
    bins = rows.group_by("order").agg(
        pl.len().alias("rows"), pl.exclude("order").sum()
    ).sort("order").with_columns(variance="expected")  # fmt: skip
    found = lorenz(bins, actual, weight, expected)
    x, y = found.table["exposure_share"].to_numpy(), found.table["target_share"].to_numpy()
    assert 1 - 2 * np.trapezoid(y, x) == pytest.approx(expected, abs=0.002)
    assert found.low < expected < found.high and found.high - found.low < 0.06
    assert (found.table["best_share"] <= found.table["target_share"] + 1e-9).all()


@pytest.mark.parametrize("name", ["poisson", "gamma", "tweedie", "gaussian"])
def test_residuals_are_normal_if_the_distribution_is_right(name):
    rng = np.random.default_rng(0)
    count = 30_000
    mean, weight = rng.uniform(0.5, 3, count), rng.uniform(0.5, 1, count)
    if name == "poisson":
        actual = rng.poisson(mean * weight) * 1.0
    elif name == "gamma":
        actual = weight * rng.gamma(2 * weight, mean / (2 * weight))
    elif name == "gaussian":
        actual = weight * rng.normal(mean, 1 / np.sqrt(weight))
    else:  # power 1.5 and dispersion 1: a Poisson number of gamma amounts with a shape of 1
        number = rng.poisson(2 * weight * np.sqrt(mean))
        actual = weight * rng.gamma(np.maximum(number, 1e-9), np.sqrt(mean) / (2 * weight))
        actual = np.where(number > 0, actual, 0)
    found = quantile_residuals(Objective.named(name), actual, mean * weight, weight)
    middle = found.table.filter(pl.col("expected").abs() < 2)
    assert (middle["residual"] - middle["expected"]).abs().max() < 0.08
    assert found.tails["times"].to_list() == pytest.approx([1, 1], abs=0.5)


def test_the_band_for_residuals_holds_as_often_as_it_says(monkeypatch):
    """Even where most results are 0, whose evenly spaced places leave less to chance."""
    held = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        monkeypatch.setattr("modelling_toolkit.evaluation.curves.SEED", seed + 100)
        mean = 0.2 * np.exp(rng.normal(0, 0.5, 10_000))
        actual = rng.poisson(mean) * 1.0
        table = quantile_residuals(
            Objective.named("poisson"), actual, mean, np.ones(len(mean))
        ).table
        inside = pl.col("residual").is_between("low_by_chance", "high_by_chance")
        held.append(table.select(inside).to_series().to_numpy())
    place = table["expected"].to_numpy()
    for part in (place < -2, abs(place) <= 2, place > 2):
        assert 0.91 < np.mean(held, axis=0)[part].mean() < 0.985
    width = (table["high_by_chance"] - table["low_by_chance"]).to_numpy()
    assert width[10] < 0.6 * width[-11]


# --- From a model ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """A model that does not know that Utes claim more, or that claims rise from late 2023."""
    from modelling_toolkit import settings

    rng = np.random.default_rng(1)
    rows = 20_000
    day = np.sort(rng.integers(0, 730, rows))
    age, exposure = rng.integers(18, 80, rows), rng.uniform(0.2, 1, rows)
    body = rng.choice(["Hatch", "Sedan", "Ute"], rows)
    rate = 0.2 * np.where(age < 25, 2, 1) * np.where(body == "Ute", 1.5, 1)
    frame = pl.DataFrame({
        "Claims": rng.poisson(rate * exposure * np.where(day > 640, 1.6, 1)),
        "Exposure": exposure, "Age": age, "Body": body,
        "Start": [dt.date(2022, 1, 1) + dt.timedelta(int(d)) for d in day],
    })  # fmt: skip
    kept, talks = settings.cache_dir, settings.verbose
    settings.cache_dir, settings.verbose = tmp_path_factory.mktemp("cache"), False
    try:
        data = LoadData(frame, "Claims", time="Start", name="made up")
        early = LoadData(frame.filter(pl.col("Start") < dt.date(2023, 7, 1)).drop("Body"),
                         "Claims", time="Start")  # fmt: skip
        yield EvaluateModel(FitModel(early, "glm"), data)
    finally:
        settings.cache_dir, settings.verbose = kept, talks


def test_every_chart_draws_from_a_model(results, tmp_path):
    charts = {
        "plot": results.plot(), "age": results.plot_ae("Age"), "body": results.plot_ae("Body"),
        "pair": results.plot_ae_pair("Age", "Body"), "time": results.plot_over_time(),
        "lift": results.plot_lift(), "calibration": results.plot_calibration(),
        "gini": results.plot_gini(), "residuals": results.plot_residuals(),
    }  # fmt: skip
    for name, chart in charts.items():
        check_layout(chart)
        page = chart.save(tmp_path / f"{name}.html").read_text(encoding="utf-8")
        assert chart.tips and "95%" in chart.alt and "Point at the chart" in page
    assert charts["age"].table.columns[:10] == results.ae_by("Age").columns
    assert "highest have" in charts["lift"].title


def test_factors_the_model_does_not_use_can_be_ranked(results):
    chart = results.plot_ae_by_feature(["Age", "Body"])
    assert chart.table["feature"].to_list() == ["Body", "Age"]
    assert chart.title.startswith("Body fits worst") and chart.table["furthest"][0] == "Ute"
    assert results.plot().table["feature"].to_list() == ["Age"]


def test_a_clear_miss_allows_for_every_feature_in_the_ranking():
    small = band_table("Age", list("abcdefgh"), [1.15] + [1.0] * 7)
    large = band_table("Fuel", list("abcdefgh"), [1.0, 1.4] + [1.0] * 6)
    quiet = {f"Quiet {i}": band_table("x", list("abcdefgh"), [1.0] * 8) for i in range(10)}
    assert _clear_misses({"Age": small}, ratio=True) == [("Age", 0)]
    assert _clear_misses({"Age": small, "Fuel": large, **quiet}, ratio=True) == [("Fuel", 1)]


def test_periods(results):
    monthly = results.plot_over_time()
    assert monthly.table.height == 24 and monthly.table["Start"][0] == "Jan 2022"
    assert "2023" in monthly.title and "above expected" in monthly.title
    quarters = results.plot_over_time("1q").table["Start"].to_list()
    assert quarters == [f"Q{q} {year}" for year in (2022, 2023) for q in (1, 2, 3, 4)]
    assert results.plot_over_time("1y").table["Start"].to_list() == ["2022", "2023"]
    with pytest.raises(ValueError, match="every must be one of 1d"):
        results.plot_over_time("month")


def test_mistakes_are_explained(results):
    with pytest.raises(ValueError, match="two different columns"):
        results.plot_ae_pair("Age", "Age")
    with pytest.raises(ValueError, match="Not in the data"):
        results.plot_ae_pair("Age", "Colour")
    with pytest.raises(ValueError, match="nothing to check"):
        quantile_residuals(Objective.named("binary"), *np.ones((3, 5)))


def test_no_dates_and_a_target_that_can_be_negative():
    rng = np.random.default_rng(0)
    area = rng.choice(["A", "B"], 500)
    frame = pl.DataFrame({"Profit": rng.normal(0, 1, 500) + (area == "A"), "Area": area})
    data = LoadData(frame, "Profit")
    evaluation = EvaluateModel(FitModel(data, "glm", objective="gaussian"), data)
    with pytest.raises(ValueError, match="no time column"):
        evaluation.plot_over_time()
    with pytest.raises(ValueError, match="never negative"):
        evaluation.plot_gini()
    for chart in (evaluation.plot(), evaluation.plot_lift(), evaluation.plot_calibration(),
                  evaluation.plot_residuals()):  # fmt: skip
        check_layout(chart)
