"""Charts of how well predicted quantiles hold, on predictions that are written out here."""

import datetime as dt
import warnings
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from chart_checks import check_image, check_layout
from modelling_toolkit.evaluation.coverage import QuantileEvaluation, share_range

SIZES = ["page", "slide", "wide", "phone", (6, 6)]
LONG = "A name of forty letters, as some have now"
LEVELS = (0.5, 0.9, 0.99)


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


class Quantiles:
    """Predicts the true quantiles of a normal amount, or some that are off by ``wrong``."""

    target, exposure = "Cost", None

    def __init__(self, levels, wrong, zeros):
        self.levels = {f"q{100 * level:g}": level for level in levels}
        self.wrong, self.zeros = wrong, zeros
        self.meta = {"overall": [0.0] * len(levels), "open_decisions": []}

    def actual(self, frame):
        return frame["Cost"]

    def predict(self, data):
        found = {}
        for name, level in self.levels.items():
            shift = self.wrong(name, data) if self.wrong else 0
            kept = max(level - self.zeros, 1e-9) / (1 - self.zeros)
            quantile = 0 if level <= self.zeros else norm.ppf(kept) + 10
            found[name] = np.full(data.height, quantile, dtype=float) + shift
        return pl.DataFrame(found)


def evaluate(*, rows=4000, groups=4, levels=LEVELS, wrong=None, zeros=0.0, seed=0, **columns):
    rng = np.random.default_rng(seed)
    cost = np.where(rng.random(rows) < zeros, 0, rng.normal(10, 1, rows))
    group = [f"Group {i + 1}" for i in np.sort(rng.integers(0, groups, rows))]
    frame = pl.DataFrame({"Region": group, "Age": rng.uniform(18, 80, rows), "Cost": cost,
                          **columns})  # fmt: skip
    data = SimpleNamespace(name="made up", stage="test", frame=frame)
    return QuantileEvaluation(Quantiles(levels, wrong, zeros), data)


def low_in_one(name, data):
    return np.where((data["Region"] == "Group 2").to_numpy() & (name == "q90"), -0.6, 0)


CHARTS = {
    "coverage": lambda result, **options: result.plot(**options),
    "groups": lambda result, **options: result.plot_coverage_by("Region", **options),
    "bands": lambda result, **options: result.plot_coverage_by("Age", **options),
}


# --- How they look --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["coverage", "groups"])
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](evaluate(wrong=low_in_one)), f"quantiles_{name}", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_has_room(name, size):
    chart = CHARTS[name](evaluate(), size=size)
    check_layout(chart)
    assert name != "bands" or chart.table.height == 30  # no band is left out


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("name", ["coverage", "groups"])
def test_copes_with_long_names(name, size):
    labels = {"Cost": LONG, "Region": f"{LONG} too", "Group 2": LONG, "q90": "90th percentile"}
    check_layout(CHARTS[name](evaluate(groups=3), size=size, labels=labels))


@pytest.mark.parametrize("size", ["page", "phone"])
@pytest.mark.parametrize("groups", [1, 2, 12, 60])
def test_copes_with_any_number_of_groups(groups, size):
    result = evaluate(groups=groups, rows=20_000)
    chart = result.plot_coverage_by("Region", size=size)
    check_layout(chart)
    if groups == 60:
        assert "Largest 25 of 60 groups" in chart.subtitle
        lit = result.plot_coverage_by("Region", highlight="Group 60")
        assert "Group 60" in lit.table["Region"].to_list()


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize(
    "levels",
    [(0.9,), (0.05, 0.5), (0.5, 0.75, 0.9, 0.95), (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.995)],
)
def test_copes_with_any_number_of_levels(levels, size):
    result = evaluate(levels=levels, rows=2000)
    check_layout(result.plot(size=size))
    if size != "slide" or len(levels) <= 3:
        check_layout(result.plot_coverage_by("Region", size=size))


@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize(
    "case",
    [{"rows": 1}, {"rows": 12}, {"rows": 100, "levels": (0.9995,)}, {"zeros": 0.95}],
    ids=str,
)
def test_copes_with_awkward_data(name, case):
    check_layout(CHARTS[name](evaluate(**case)))


def test_copes_with_missing_values_and_dates():
    days = [dt.date(2024, 1 + i % 5, 1) if i % 9 else None for i in range(4000)]
    chart = evaluate(Month=days).plot_coverage_by("Month")
    check_layout(chart)
    assert chart.table["Month"][5] == "(missing)"


def test_every_format_and_tips_match_the_table(tmp_path):
    for name, draw in CHARTS.items():
        chart = draw(evaluate())
        assert len(chart.tips) == chart.table.height
        assert "nan" not in " ".join(line for tip in chart.tips for line in tip.lines)
        for ending in ("png", "svg", "pdf", "html"):
            assert chart.save(tmp_path / f"{name}.{ending}").stat().st_size > 1000


# --- What titles claim ----------------------------------------------------------------------------


def test_title_names_a_quantile_only_if_it_is_clearly_off():
    assert evaluate().plot().title == "No predicted quantile is clearly off its target"
    title = evaluate(wrong=lambda name, data: -0.5 * (name == "q99")).plot().title
    assert title.startswith("q99 is too low: 3.") and title.endswith(
        "% of Cost is above it, not 1%"
    )
    title = evaluate(wrong=lambda name, data: 0.5, levels=(0.1,)).plot().title
    assert title.startswith("q10 is too high: ") and title.endswith("is below it, not 10%")
    both = evaluate(wrong=lambda name, data: -0.5 * (name != "q50")).plot().title
    assert both == "q90 and q99 are too low"
    mixed = {"q50": 0.3, "q90": -0.3, "q99": 0}
    title = evaluate(wrong=lambda name, data: mixed[name]).plot().title
    assert title == "q50 and q90 are clearly off target, some too low and some too high"


def test_group_title_names_a_group_only_if_it_is_clearly_off():
    title = evaluate().plot_coverage_by("Region").title
    assert title == "No predicted quantile is clearly off its target for any Region"
    title = evaluate(wrong=low_in_one).plot_coverage_by("Region").title
    assert title == "q90 is too low for Region Group 2"
    title = evaluate(wrong=lambda name, data: -0.6).plot_coverage_by("Region").title
    assert "of 12 shares are clearly off target, most clearly" in title


def test_titles_rarely_name_a_miss_that_is_only_chance():
    rng = np.random.default_rng(0)
    from modelling_toolkit.charts.words import find_misses

    level = np.repeat(LEVELS, 8)
    named = 0
    for _ in range(400):
        count = rng.binomial(300, level)
        low, high = share_range(count, 300)
        named += bool(find_misses(count / 300 - level, low - level, high - level, none=0).clear)
    assert named / 400 < 0.07


# --- The numbers ----------------------------------------------------------------------------------


def test_many_zeros_are_not_a_miss():
    """With 60% zeros, a median of zero is right, though 60% of rows are at or below it."""
    result = evaluate(zeros=0.6)
    row = result.table.row(0, named=True)
    assert row["share_below"] == row["share_equal"] == pytest.approx(0.6, abs=0.03)
    chart = result.plot()
    assert chart.title == "No predicted quantile is clearly off its target"
    assert "such as zeros" in chart.subtitle and "such as zeros" not in evaluate().plot().subtitle


def test_ranges_for_shares_are_exact():
    low, high = share_range(np.array([0, 5, 10]), np.array([10, 10, 10]))
    assert low == pytest.approx([0, 0.1871, 0.6915], abs=1e-4)
    assert high == pytest.approx([0.3085, 0.8129, 1], abs=1e-4)


def test_ranges_agree_with_the_other_tables():
    result = evaluate()
    table = result.coverage_ranges("Region")
    wide = result.coverage_by("Region")
    assert wide.columns == ["Region", "rows", "q50", "q90", "q99"]
    assert (
        table.filter(pl.col("quantile") == "q90")["share_below"].to_list() == wide["q90"].to_list()
    )
    assert (table["share_low"] <= table["share_below"]).all()
    assert (table["share_below"] <= table["share_high"]).all()
    with pytest.raises(ValueError, match="not in the data"):
        result.coverage_ranges("Cost")
