"""Charts of Markov chains: what they claim, how they look, and awkward data."""

import warnings
from functools import cache

import polars as pl
import pytest

from chart_checks import check_image, check_layout
from modelling_toolkit import FitMarkov, MakeChain
from test_markov import CLAIM, ILLNESS, SCHEME, exact, histories, panel, seen

SIZES = ["page", "slide", "wide", "phone", (6, 6)]
LONG = "A name of forty letters, as some have now"
CHARTS = {
    "matrix": lambda chain, **options: chain.plot(2, **options),
    "moves": lambda chain, **options: chain.plot_moves(**options),
    "rates": lambda chain, **options: chain.plot_rates(**options),
    "forecast": lambda chain, **options: chain.plot_forecast(10, {"well": 100}, **options),
    "past": lambda chain, **options: chain.plot_past(**options),
    "time_to": lambda chain, **options: chain.plot_time_to("dead", 15, **options),
}


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


@cache
def usual():
    return FitMarkov(exact(histories(subjects=400)), seed=1)


@cache
def by_time():
    return FitMarkov(seen(panel(subjects=300)), changes_at=[1, 2, 4], seed=1)


def words(chart) -> str:
    return " ".join(text.get_text() for panel in chart.figure.axes for text in panel.texts)


# --- How they look --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", CHARTS)
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](usual()), f"markov_{name}", request.config)


def test_rates_by_time_look_as_approved(request):
    check_image(by_time().plot_rates(), "markov_rates_by_time", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_nothing_overlaps(name, size):
    check_layout(CHARTS[name](usual(), size=size))
    if name == "rates":
        check_layout(by_time().plot_rates(size=size))


@pytest.mark.parametrize("size", ["page", "phone"])
@pytest.mark.parametrize("name", CHARTS)
def test_long_names(name, size):
    check_layout(CHARTS[name](usual(), size=size, labels={"well": LONG, "ill": LONG + " also"}))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
def test_many_states(size):
    levels = [f"Level {i}" for i in range(10)]
    chances = {
        name: {levels[max(i - 2, 0)]: 0.1, levels[min(i + 1, 9)]: 0.9}
        for i, name in enumerate(levels)
    }  # fmt: skip
    chain = MakeChain(chances)
    for chart in (
        chain.plot(5, size=size), chain.plot_moves(size=size), chain.plot_rates(size=size),
        chain.plot_forecast(20, levels[0], size=size), chain.plot_time_to(levels[9], 30, size=size),
    ):  # fmt: skip
        check_layout(chart)
    with pytest.raises(ValueError, match="too many for arrows"):
        MakeChain({str(i): {str((i + 1) % 13): 1} for i in range(13)}).plot_moves()


# --- What they claim ------------------------------------------------------------------------------


def test_titles_say_what_the_numbers_do():
    scheme = MakeChain(SCHEME, period="year")
    assert scheme.plot().title == "In 1 year, 80% go from none to some"
    assert "full lasts longest, 5 years on average" in scheme.plot_moves().title
    lives = MakeChain(ILLNESS, rates=True, period="year")
    assert lives.plot_rates().title.startswith("ill to well is the likeliest move")
    assert lives.plot_time_to("ill").title.startswith("From well, it takes 4 years on average")


def test_a_title_names_a_miss_only_if_there_is_one():
    assert "no clear miss" in by_time().plot_past().title
    quick = panel({"open": {"open": 0.2, "settled": 0.8}, "settled": {"settled": 1}}, 500)
    slow = panel({"open": {"open": 0.95, "settled": 0.05}, "settled": {"settled": 1}}, 500)
    frame = pl.concat([quick, slow.with_columns(pl.col("subject") + 500)])
    chart = FitMarkov(seen(frame)).plot_past("open", 2)
    assert "and the chain expects" in chart.title
    assert "Of those in open at 2 periods" in chart.subtitle


def test_rows_with_little_data_are_pale_and_said_to_be():
    few = FitMarkov(seen(panel(subjects=8, periods=5)))
    assert "are pale" in few.plot().subtitle
    assert "are pale" not in usual().plot().subtitle


def test_ranges_are_left_out_when_there_are_none():
    chain = MakeChain(CLAIM)
    for chart in (chain.plot_rates(), chain.plot_forecast(5, {"open": 10})):
        assert "no ranges" in chart.subtitle
    assert "Shaded" not in chain.plot_time_to("open").subtitle


def test_a_state_that_is_never_left_has_no_row():
    chart = usual().plot()
    assert "dead" not in chart.table["from"].to_list()
    assert "dead" in chart.table.columns
    assert "never left" in words(usual().plot_moves())
