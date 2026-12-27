"""Charts of survival: what they claim, how they look, and awkward data."""

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from modelling_toolkit import EstimateSurvival, EvaluateSurvival, FitSurvival, MakeLifetimes

SIZES = ["page", "slide", "wide", "phone", (6, 6)]
LONG = "A name of forty letters, as some have now"


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


@cache
def lives(rows=1500, seed=0):
    """Smokers end sooner. Size matters less and less, until its effect turns around."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(["Basic", "Family", "Premium"], rows, p=[0.5, 0.3, 0.2])
    size = rng.normal(50, 10, rows)
    risk = 0.05 * np.select([plan == "Basic", plan == "Family"], [2.0, 1.0], 0.5)
    early = np.exp((size - 50) / 10)
    first = rng.exponential(1 / (risk * early))
    then = 5 + rng.exponential(1 / (risk / early))
    time = np.where(first < 5, first, then)
    left = rng.uniform(1, 25, rows)
    how = np.where(rng.random(rows) < 0.3, "claim", "lapse")
    frame = pl.DataFrame({
        "time": np.minimum(time, left), "how": np.where(time <= left, how, "ongoing"),
        "plan": plan, "size": size, "other": rng.integers(0, 2, rows),
    })  # fmt: skip
    return MakeLifetimes(frame, time="time", ended="how", name="made up")


@cache
def one_ending(seed=0):
    frame = lives(seed=seed).frame.with_columns(ended=pl.col("ended") != "ongoing")
    return MakeLifetimes(frame, time="time", ended="ended", name="made up")


@cache
def model(**params):
    return FitSurvival(one_ending(), params=params)


@cache
def results():
    return EvaluateSurvival(model(), one_ending(seed=1))


ROWS = pl.DataFrame({"plan": ["Basic", "Premium"], "size": [60.0, 40.0], "other": [0, 1]})
CHARTS = {
    "curve": lambda **o: EstimateSurvival(one_ending(), by="plan").plot(**o),
    "curve_of_all": lambda **o: EstimateSurvival(one_ending()).plot(**o),
    "chance": lambda **o: EstimateSurvival(lives(), by="size").plot("claim", **o),
    "causes": lambda **o: EstimateSurvival(lives()).plot_causes(**o),
    "effects": lambda **o: model().plot(**o),
    "effect": lambda **o: model().plot_effect("size", **o),
    "over_time": lambda **o: model().plot_over_time("size", **o),
    "rows": lambda **o: model().plot_rows(ROWS, ["Ann", "Bo"], **o),
    "test": lambda **o: results().plot(**o),
    "test_by_time": lambda **o: results().plot_ae_by_time(**o),
}


@pytest.mark.parametrize("name", [n for n in CHARTS if n != "curve_of_all"])
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](), f"survival_{name}", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_has_room(name, size):
    check_layout(CHARTS[name](size=size))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_long_names(name, size):
    labels = dict.fromkeys(("size", "plan", "Basic", "time", "claim"), LONG)
    labels["Premium"] = LONG[::-1]
    check_layout(CHARTS[name](size=size, labels=labels))


def test_titles_only_name_what_is_clear():
    data = one_ending()
    assert "no clear difference" in EstimateSurvival(data, by="other").plot().title
    assert "Basic ends soonest: half by" in EstimateSurvival(data, by="plan").plot().title
    assert "goes from" in model().plot_over_time("size").title
    assert "goes from" not in model().plot_over_time("other").title
    assert "no group" in EvaluateSurvival(model(), one_ending()).plot().title


def test_rare_endings_are_drawn_as_they_build_up():
    rng = np.random.default_rng(0)
    frame = pl.DataFrame({"time": rng.uniform(1, 9, 500), "how": rng.random(500) < 0.03})
    data = MakeLifetimes(frame, time="time", ended="how")
    chart = EstimateSurvival(data).plot()
    assert "Share that has ended" in chart.subtitle
    assert chart.panels[0].get_ylim()[1] < 0.5


def test_curves_stop_where_few_are_left():
    table = CHARTS["curve"]().table
    assert table["at_risk"].min() >= 10


def test_counts_under_the_curve_match_the_data():
    chart = CHARTS["curve_of_all"]()
    chart.figure.draw_without_rendering()
    shown = [text.get_text() for text in chart.panels[1].texts]
    assert "1,500 (0)" in shown


def test_effects_that_vary_have_their_own_chart():
    varying = model(varies="size")
    chart = varying.plot()
    assert "they change over time: size" in chart.subtitle
    assert "size" not in chart.table["feature"]
    check_layout(varying.plot_over_time("size"))
    with pytest.raises(ValueError, match="plot_over_time"):
        varying.plot_effect("size")


def test_curves_say_how_long_and_not_how_fast():
    chart = FitSurvival(one_ending(), "weibull").plot()
    assert "Time ratio, where above 1 lasts longer" in chart.subtitle
    check_layout(chart)


def test_refuses_too_many_rows():
    with pytest.raises(ValueError, match="1 to 6 rows"):
        model().plot_rows(one_ending().frame)
