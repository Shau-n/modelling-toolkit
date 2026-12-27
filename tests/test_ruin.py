"""EstimateRuin against exact formulas, published values and simulation."""

import numpy as np
import polars as pl
import pytest
from scipy.integrate import quad

from modelling_toolkit import EstimateRuin, FitSeverity, LoadData
from modelling_toolkit.ruin.methods import (
    Book,
    adjustment,
    capital_for,
    ruin_chance,
    surplus_paths,
)

CAPITAL = np.array([0.0, 1, 5, 10, 20])


def exponential(rate: float, premium: float, **options) -> Book:
    """Claims that are 1 on average."""
    return Book(lambda x: np.exp(-x)[None, :], np.ones(1), np.inf, rate, premium, **options)


def pareto(shape: float, scale: float, rate: float, premium: float, most=np.inf, **options) -> Book:
    mean = scale / (shape - 1) * (1 - (scale / (scale + most)) ** (shape - 1))
    return Book(
        lambda x: ((scale / (scale + x)) ** shape)[None, :], np.array([mean]), most, rate, premium,
        **options,
    )  # fmt: skip


def within(capital: float, time: float, used: float) -> float:
    """Ruin by a time, for exponential claims and a premium of 1 (Asmussen and Albrecher, 2010)."""
    root = np.sqrt(used)

    def part(angle: float) -> float:
        turn = capital * root * np.sin(angle)
        size = np.exp(
            2 * root * time * np.cos(angle) - (1 + used) * time
            + capital * (root * np.cos(angle) - 1)
        )  # fmt: skip
        change = np.cos(turn) - np.cos(turn + 2 * angle)
        return used * size * change / (1 + used - 2 * root * np.cos(angle))

    ever = used * np.exp(-(1 - used) * capital) if used < 1 else 1.0
    return ever - quad(part, 0, np.pi, limit=1000)[0] / np.pi


def simulate(book: Book, shape: float, scale: float, years: int, yearly: bool) -> np.ndarray:
    """The lowest that each of 60,000 books gets to, from a start of 0."""
    rng = np.random.default_rng(1)
    rows = 60_000
    shocks = np.ones((rows, years))
    if book.variation:
        shocks = rng.gamma(book.variation**-2, book.variation**2, (rows, years))
    lowest, start = np.zeros(rows), np.zeros(rows)
    for year in range(years):
        count = rng.poisson(book.rate * shocks[:, year])
        real = np.arange(count.max()) < count[:, None]
        amounts = scale * ((1 - rng.random(real.shape)) ** (-1 / shape) - 1)
        amounts = np.minimum(amounts, book.most) * real
        if not yearly:
            times = np.sort(np.where(real, rng.random(real.shape), 2), axis=1)
            path = start[:, None] + book.premium * times - np.cumsum(amounts, axis=1)
            lowest = np.minimum(lowest, np.where(real, path, 0).min(axis=1))
        start += book.premium - amounts.sum(axis=1)
        if yearly:
            lowest = np.minimum(lowest, start)
    return lowest


@pytest.mark.parametrize(("rate", "premium"), [(2, 2.4), (3, 5), (200, 240)])
def test_ruin_ever_matches_the_exact_formula(rate, premium):
    used = rate / premium
    exact = used * np.exp(-(1 - used) * CAPITAL)
    found = ruin_chance(exponential(rate, premium), CAPITAL, None, False)[0]
    np.testing.assert_allclose(found, exact, rtol=0.005)


@pytest.mark.parametrize(
    ("rate", "premium", "years"), [(2, 2.4, 1), (2, 2.4, 10), (200, 240, 1), (2, 1.6, 5)]
)
def test_ruin_by_a_date_matches_the_exact_formula(rate, premium, years):
    exact = [within(u, premium * years, rate / premium) for u in CAPITAL]
    found = ruin_chance(exponential(rate, premium), CAPITAL, years, False)[0]
    np.testing.assert_allclose(found, exact, rtol=0.005)


def test_heavy_claims_lie_within_published_bounds():
    """From the vignette of actuar: Pareto claims with shape 5, and a loading of 20%."""
    found = ruin_chance(pareto(5, 4, 1, 1.2), np.array([0, 5, 10, 50.0]), None, False)[0]
    assert (found > [0.6719, 0.2893, 0.1362, 0.0008]).all()
    assert (found < [0.8334, 0.5157, 0.3294, 0.0104]).all()


@pytest.mark.parametrize(
    ("shape", "most", "rate", "premium", "years", "variation", "yearly"),
    [
        (1.5, np.inf, 20, 30, 3, 0, False),  # one claim does the damage
        (1.5, 10, 20, 29, 3, 0, False),  # many claims of exactly the retention
        (3, np.inf, 30, 36, 2, 0.3, False),
        (3, np.inf, 30, 36, 3, 0.3, True),
    ],
)
def test_matches_simulation(shape, most, rate, premium, years, variation, yearly):
    book = pareto(shape, shape - 1, rate, premium, most, variation=variation)
    needed = capital_for(book, 0.03, years, yearly)[1]
    capital = np.array([0, 0.2, 0.5, 1]) * needed
    found = ruin_chance(book, capital, years, yearly)[0]
    seen = (simulate(book, shape, shape - 1, years, yearly)[:, None] < -capital).mean(axis=0)
    error = np.sqrt(found * (1 - found) / 60_000)
    assert (np.abs(found - seen) < 4 * error + 0.003 * found).all()


def test_capital_turns_the_chance_around():
    book = exponential(2, 2.4)
    versions, average = capital_for(book, 0.005, None, False)
    assert versions[0] == pytest.approx(-6 * np.log(0.006), rel=0.005)
    assert average == pytest.approx(versions[0])
    assert capital_for(book, 0.9, None, False)[1] == 0
    assert capital_for(exponential(2, 1.9), 0.5, None, False)[1] == np.inf


def test_adjustment_coefficient_matches_the_formula():
    book = exponential(2, 2.4)
    limited = Book(book.share_above, book.mean, 40.0, 2, 2.4)
    assert adjustment(limited) == pytest.approx(1 / 6, rel=1e-4)


def test_paths_are_futures_of_the_same_book():
    book = exponential(50, 60, variation=0.2)
    times, surplus = surplus_paths(book, 30, 4, 4000, 40, np.random.default_rng(0))
    assert times[-1] == 1 and (surplus[:, 0] == 30).all()
    ends = surplus[:, -1]
    spread = np.sqrt(4 * (50 * 2 + (0.2 * 50) ** 2))
    assert ends.mean() == pytest.approx(30 + 4 * 10, abs=4 * spread / np.sqrt(4000))
    assert ends.std() == pytest.approx(spread, rel=0.05)


# --- From claims data -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def severity():
    loss = 1000 * np.random.default_rng(0).pareto(2.5, 2000) * 1.5
    return FitSeverity(LoadData(pl.DataFrame({"loss": loss}), "loss", name="claims"))


@pytest.fixture(scope="module")
def ruin(severity):
    return EstimateRuin(severity, 50, loading=0.2, years=[1, 3])


def test_answers_agree_with_each_other(ruin):
    needed = ruin.capital(0.01)
    back = ruin.chance(needed["capital"].to_list(), years=[1, 3])
    same = back.filter(
        pl.col("capital") == pl.when(pl.col("years") == 1).then(needed["capital"][0])
        .otherwise(needed["capital"][1])
    )  # fmt: skip
    assert same["chance"].to_list() == pytest.approx([0.01, 0.01], rel=0.02)
    assert (needed["low"] < needed["capital"]).all() and (needed["capital"] < needed["high"]).all()
    assert (needed["allowing_for_fit"] > needed["capital"]).all()
    assert needed["capital"].is_sorted()


def test_says_what_it_assumed(ruin):
    text = repr(ruin)
    assert "loading of 20.0%" in text and "within 3 years" in text
    assert "taken as independent" in text and "One claim could use up all" in text


def test_does_not_depend_on_the_currency(severity, ruin):
    loss = 1_000_000 * np.random.default_rng(0).pareto(2.5, 2000) * 1.5
    other = FitSeverity(LoadData(pl.DataFrame({"loss": loss}), "loss", name="claims"))
    larger = EstimateRuin(other, 50, loading=0.2, years=1).capital()["capital"][0]
    assert larger == pytest.approx(1000 * ruin.capital()["capital"][0], rel=0.01)


def test_variation_needs_more_capital_and_yearly_checks_less(severity, ruin):
    steady = ruin.capital(years=1)["capital"][0]
    varied = EstimateRuin(severity, 50, loading=0.2, years=1, variation=0.4)
    yearly = EstimateRuin(severity, 50, loading=0.2, years=1, check="yearly")
    assert varied.capital()["capital"][0] > 1.02 * steady
    assert yearly.capital()["capital"][0] < steady
    assert "taken as independent" not in repr(varied)


def test_reinsurance_trades_profit_for_capital(ruin):
    table = ruin.compare_retentions([None, 20_000, 5000, 0.1], reinsurance_loading=0.4)
    assert table["capital"][:3].is_sorted(descending=True)
    assert table["expected_profit"][:3].is_sorted(descending=True)
    assert table["capital"][3] is None  # reinsurance would take the whole premium
    alone = EstimateRuin(ruin.severity, 50, loading=0.2, years=1, retention=5000,
                         reinsurance_loading=0.4)  # fmt: skip
    assert alone.capital()["capital"][0] == pytest.approx(table["capital"][2], rel=1e-6)
    assert alone.expected_profit == pytest.approx(table["expected_profit"][2])
    bound = np.exp(-alone.adjustment_coefficient() * 20_000)
    assert alone.chance(20_000, years=None)["chance"][0] < bound


def test_reloads_the_same_result(severity, ruin):
    again = EstimateRuin(severity, 50, loading=0.2, years=[1, 3])
    assert again.capital().equals(ruin.capital())


def test_an_infinite_average_needs_a_limit():
    loss = 1000 * np.random.default_rng(0).pareto(0.7, 3000)
    heavy = FitSeverity(LoadData(pl.DataFrame({"loss": loss}), "loss", name="heavy"))
    with pytest.raises(ValueError, match="Pass limit="):
        EstimateRuin(heavy, 50, loading=0.2)
    limited = EstimateRuin(heavy, 50, loading=0.2, years=1, limit=100_000)
    assert np.isfinite(limited.capital()["high"][0])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "Pass loading= or premium="),
        ({"loading": 0.1, "premium": 5.0}, "not both"),
        ({"loading": 20}, "pass 0.2"),
        ({"loading": 0.1, "check": "annual"}, "check must be"),
        ({"loading": 0.1, "retention": 100}, "needs reinsurance_loading"),
        ({"loading": 0.1, "retention": 0.1, "reinsurance_loading": 0.5}, "Raise the retention"),
        ({"loading": 0.1, "variation": 15}, "variation must be"),
        ({"loading": 0.1, "variation": 0.1, "years": None}, "Pass a number of years"),
        ({"loading": 0.1, "variation": 0.1, "years": 1.5}, "whole numbers"),
        ({"loading": 0.1, "limit": -5}, "limit must be above 0"),
    ],
)
def test_mistakes_say_what_to_do(severity, options, message):
    with pytest.raises(ValueError, match=message):
        EstimateRuin(severity, 50, **options)


def test_other_mistakes(ruin):
    with pytest.raises(TypeError, match="FitSeverity"):
        EstimateRuin([1, 2, 3], 50, loading=0.1)
    with pytest.raises(ValueError, match="pass 0.05"):
        ruin.capital(5)
    with pytest.raises(ValueError, match="0 or more"):
        ruin.chance(-1)
    with pytest.raises(ValueError, match="Pass retention= or limit="):
        ruin.adjustment_coefficient()
    with pytest.raises(ValueError, match="reinsurance_loading"):
        ruin.compare_retentions([5000])


def test_a_premium_that_is_too_low_is_certain_ruin(severity):
    short = EstimateRuin(severity, 50, loading=-0.1, years=[1, None])
    assert "only a matter of time" in repr(short)
    assert "no amount is enough" in repr(short)
    assert short.chance(1e6, years=None)["chance"][0] == 1
