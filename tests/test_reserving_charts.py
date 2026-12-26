"""Charts of reserves: what they claim, how they look, and awkward data."""

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from modelling_toolkit import EstimateReserves, MakeTriangles
from modelling_toolkit.reserving import bayes
from modelling_toolkit.reserving.checks import (
    TREND,
    average_by,
    by_calendar,
    by_origin,
    by_size,
    find_unusual,
    measure_growth,
    name_diagonals,
    weigh_factors,
)
from modelling_toolkit.reserving.methods import chain_ladder, develop, mack_errors
from modelling_toolkit.reserving.triangles import Triangles
from test_reserving import TAYLOR_ASHE, table

SIZES = ["page", "slide", "wide", "phone", (6, 6)]
LONG = "A name of forty letters, as some have now"
CHARTS = {
    "differences": lambda reserves, **options: reserves.plot_differences(**options),
    "outcomes": lambda reserves, **options: reserves.plot_outcomes(**options),
    "development": lambda reserves, **options: reserves.plot_development(**options),
    "growth": lambda reserves, **options: reserves.plot_growth(**options),
    "residuals": lambda reserves, **options: reserves.plot_residuals(**options),
    "factors": lambda reserves, **options: reserves.plot_factors(**options),
    "tail": lambda reserves, **options: reserves.plot_tail(**options),
    "past": lambda reserves, **options: reserves.plot_past(**options),
}


@pytest.fixture(autouse=True)
def quick_and_quiet(monkeypatch):
    monkeypatch.setattr(bayes, "_STEPS", 60)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


def made_up(origins=10, ages=None, *, seed=1, noise=0.03, calendar=None, by=1.0):
    """Running totals that grow by the same factors, give or take, in every origin period.

    Steps that end in the ``calendar`` periods grow ``by`` this many times as much.
    """
    rng = np.random.default_rng(seed)
    ages = ages or origins
    values = np.full((origins, ages), np.nan)
    values[:, 0] = 1e6 * rng.uniform(0.8, 1.2, origins)
    for age in range(1, ages):
        growth = 1.5 * 0.55 ** (age - 1)
        ends = np.arange(origins) + age
        usual = np.where(np.isin(ends, calendar or []), by, 1) * growth
        spread = noise * growth
        values[:, age] = values[:, age - 1] * (1 + usual + spread * rng.standard_normal(origins))
    row, column = np.indices(values.shape)
    values[row + column >= origins] = np.nan
    return values


def triangles(values, first=2001, exposure=None, incurred=None):
    names = [str(first + i) for i in range(len(values))]
    found = {"paid": values} if incurred is None else {"paid": values, "incurred": incurred}
    exposure = None if exposure is None else np.full(len(values), float(exposure))
    return Triangles("made up", names, found, exposure=exposure)


def estimate(values, *, exposure=1000, **options):
    options = {"simulations": 500, "seed": 1, **options}
    return EstimateReserves(triangles(values, exposure=exposure), **options)


@cache
def usual():
    """Without the Bayesian model, whose results may change."""
    source = table(TAYLOR_ASHE)
    made = MakeTriangles(source, origin="year", age="age", paid="paid", exposure=[1e4] * 10,
                         name="Taylor and Ashe (1983)")  # fmt: skip
    return EstimateReserves(made, methods=["chain_ladder", "bornhuetter_ferguson"], seed=1)


# --- How they look --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [n for n in CHARTS if n != "development"])  # in test_charts.py
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](usual()), f"reserving_{name}", request.config)


def test_a_calendar_effect_looks_as_approved(request):
    odd = estimate(made_up(calendar=[7], by=1.4), methods="chain_ladder")
    check_image(odd.plot_growth(), "reserving_calendar_effect", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_has_room(name, size):
    check_layout(CHARTS[name](usual(), size=size))


@pytest.mark.parametrize("size", ["page", "phone"])
@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_long_names(name, size):
    labels = {"chain_ladder": LONG, "bornhuetter_ferguson": LONG[::-1], "2003": LONG}
    check_layout(CHARTS[name](usual(), size=size, labels=labels))


@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize(
    "values",
    [made_up(3), made_up(5), made_up(12), made_up(24), made_up(60, 60), made_up(20, 6),
     made_up(10) * 1e-6, made_up(10) * 1e6],
    ids=["3", "5", "12", "24", "60", "20 by 6", "tiny", "huge"],
)  # fmt: skip
def test_copes_with_each_shape(name, values):
    result = estimate(values, methods=["chain_ladder", "bornhuetter_ferguson"],
                      simulations=0 if len(values) == 3 else 500)  # fmt: skip
    if len(values) == 3 and name in ("outcomes", "past"):
        with pytest.raises(ValueError, match="Nothing was simulated|too few periods"):
            CHARTS[name](result)
        return
    check_layout(CHARTS[name](result))
    check_layout(CHARTS[name](result, size="phone"))


@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_every_method(name):
    count = np.round(made_up(10, seed=2) / 1000)
    data = triangles(made_up(10), exposure=1000)
    data.values["count"] = count
    result = EstimateReserves(data, simulations=300, seed=1)
    assert result.summary.height == 4
    for size in ("page", "slide", "phone"):
        check_layout(CHARTS[name](result, size=size))


@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_falls_zeros_and_negatives(name):
    """Incurred cost can fall, start at nothing, and drop below zero after recoveries."""
    values = made_up(8, noise=0.2)
    values[2, 0] = 0
    values[4, :4] = [0, 0, 0, 0]
    values[5, :3] = [2e5, -1e5, -5e4]
    values[:, 5:] = values[:, 4:5] * np.where(np.isnan(values[:, 5:]), np.nan, 0.97)
    data = triangles(made_up(8), exposure=1000, incurred=values)
    result = EstimateReserves(data, basis="incurred", simulations=300, seed=1)
    check_layout(CHARTS[name](result))


def test_copes_with_growth_that_never_varies():
    values = made_up(6, noise=0)
    result = estimate(values)
    for name in ("development", "growth", "factors", "past"):
        check_layout(CHARTS[name](result))
    assert "Growth against the average" in result.plot_growth().title
    with pytest.raises(ValueError, match="Growth is the same"):
        result.plot_residuals()


@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_claims_followed_after_the_last_origin(name):
    values = made_up(12)[:7]  # seven origin years, now up to 12 years old
    check_layout(CHARTS[name](estimate(values, methods=["chain_ladder", "bornhuetter_ferguson"])))
    names = name_diagonals(triangles(values))
    assert names[0] == "2001" and names[-1] == "2012"


# --- What they claim ------------------------------------------------------------------------------


def share_found(values, *groupings):
    found = [bool(find_unusual(*(g(v) for g in groupings))) for v in values]
    return np.mean(found)


def test_unusual_growth_is_seldom_found_by_chance():
    def random(seed):
        """Mack's model, in which errors grow with the square root of the running total."""
        rng, usual_growth = np.random.default_rng(seed), develop(made_up())
        values = made_up(seed=seed)
        for j, factor in enumerate(usual_growth.factors):
            size = values[:, j]
            values[:, j + 1] = np.where(np.isnan(values[:, j + 1]), np.nan, factor * size + 60
                                        * np.sqrt(size) * rng.standard_normal(10))  # fmt: skip
        return values

    every = [random(seed) for seed in range(200)]
    steps = [measure_growth(values) for values in every]
    made = triangles(every[0])
    for groupings in (
        [lambda g: by_origin(g, made)],
        [lambda g: by_calendar(g, made)],
        [lambda g: by_origin(g, made), lambda g: by_calendar(g, made), lambda g: by_size(g)[0]],
    ):
        assert share_found(steps, *groupings) < 0.1


def test_an_unusual_calendar_year_is_named():
    chart = estimate(made_up(calendar=[7], by=1.4), methods="chain_ladder").plot_growth()
    assert chart.title == "Claims grew more than usual in calendar year 2008"
    assert "outlined" in chart.subtitle
    row = chart.table.filter(calendar="2008")
    assert row.height == 7 and (row["standard_deviations"].drop_nulls() > 0).mean() > 0.8
    plain = estimate(made_up(), methods="chain_ladder").plot_growth()
    assert plain.title.startswith("Growth against the average") and "None stands" in plain.subtitle


def test_a_steady_change_is_named():
    values = made_up(noise=0.02)
    steps = np.diff(values, axis=1)
    row, column = np.indices(steps.shape)
    values[:, 1:] = values[:, :1] + (steps * 0.95 ** (row + column)).cumsum(axis=1)
    result = estimate(values, methods="chain_ladder")
    assert result.plot_growth().title == "Claims have grown less in later calendar years"
    assert "less in later" in result.plot_residuals().title
    assert result.plot_development().title == "Later years have grown less than earlier ones did"
    grew = by_calendar(measure_growth(values), result.triangles)
    assert find_unusual(grew)[0] == (0, TREND)


def test_an_unusual_origin_year_is_picked_out():
    values = made_up(noise=0.02)
    values[3, 1:] = values[3, :1] + (values[3, 1:] - values[3, 0]) * 1.2 ** np.arange(1, 10)
    result = estimate(values, methods="chain_ladder")
    chart = result.plot_development()
    assert chart.title == "2004 grew more than other years" and "orange" in chart.subtitle
    assert chart.table.filter("unusual_growth")["origin"].unique().to_list() == ["2004"]
    assert "orange" not in result.plot_development(highlight="2002").subtitle


def test_residuals_match_macks():
    """Standard deviations by hand, for one age."""
    values = made_up(5)
    growth = measure_growth(values)
    before, after = values[:4, 0], values[:4, 1]
    factor = after.sum() / before.sum()
    gap = (after - factor * before) / np.sqrt(before)
    spread = np.sqrt((gap**2).sum() / 3)
    assert spread**2 == pytest.approx(develop(values).variances[0])
    expected = gap / spread / np.sqrt(1 - before / before.sum())
    np.testing.assert_allclose(growth.residual[:4, 0], expected)
    assert np.isnan(growth.residual[:, 3]).all()  # one step has no spread


def test_two_steps_at_one_age_are_not_taken_for_a_pattern():
    growth = measure_growth(made_up(4))
    ages = average_by(growth, growth.place[1], ["1", "2", "3"])
    assert find_unusual(ages) == []


def test_factor_errors_agree_with_mack():
    """One standard error for every factor, added up, is Mack's error for the averages."""
    values = np.array(usual().triangles.values["paid"])
    development = develop(values)
    moves = weigh_factors(values, development)["reserve_moves"].to_numpy()
    projection = chain_ladder(values, development)
    none = np.zeros_like(development.variances)
    _, total = mack_errors(values, development, projection)
    ahead = np.isnan(values[:, 1:])
    each = development.variances / development.factors**2
    process = (projection.ultimate[:, None] ** 2 * ahead * each / projection.values[:, :-1]).sum()
    assert np.sqrt((moves**2).sum() + process) == pytest.approx(total)
    assert (moves > none).all()


def test_factors_mark_periods_that_were_not_averaged():
    result = estimate(made_up(), methods="chain_ladder", recent=3)
    chart = result.plot_factors()
    assert "Grey dots were not averaged" in chart.subtitle and chart.table["steps"].max() == 3
    assert "Grey dots" not in usual().plot_factors().subtitle


def test_differences_say_where_they_are():
    chart = usual().plot_differences("chain_ladder")
    totals = dict(usual().summary.select("method", "reserve").iter_rows())
    gap = totals["bornhuetter_ferguson"] - totals["chain_ladder"]
    assert chart.table["difference"].sum() == pytest.approx(gap)
    share = f"({abs(gap) / totals['chain_ladder']:.0%})"
    assert chart.title.startswith("Bornhuetter-Ferguson is") and share in chart.title
    with pytest.raises(ValueError, match="Only one method"):
        estimate(made_up(), methods="chain_ladder").plot_differences()
    with pytest.raises(ValueError, match="was not fitted"):
        usual().plot_differences("bayesian")


@pytest.mark.parametrize(("level", "dots"), [(75, 40), (50, 40), (99, 100), (99.5, 200)])
def test_outcomes_show_the_level(level, dots):
    chart = usual().plot_outcomes(level)
    assert chart.title.endswith(f"is enough in {level}% of simulations")
    assert chart.table.height == dots
    assert chart.table["enough"].mean() == pytest.approx(level / 100, abs=1 / dots)
    check_layout(chart)


def test_outcomes_take_an_amount():
    totals = usual().simulated["chain_ladder"].sum(axis=1)
    for amount in (0, 1.8e7, 9e7):
        chart = usual().plot_outcomes(amount=amount)
        check_layout(chart)
        assert chart.table["enough"].mean() == pytest.approx((totals <= amount).mean(), abs=0.03)
    assert "enough in 100%" in chart.title
    with pytest.raises(ValueError, match="between 0 and 100"):
        usual().plot_outcomes(100)


def test_tail_draws_the_pattern_that_it_continues():
    chart = estimate(made_up(), methods="chain_ladder", tail="exponential decay").plot_tail()
    assert "This estimate assumes +" in chart.subtitle and "more after age 10" in chart.title
    ahead = chart.table.filter(pl.col("growth").is_null())
    assert ahead["age"].min() == 10 and ahead["fitted"].is_sorted(descending=True)
    growing = np.full((8, 8), np.nan)
    for i in range(8):
        growing[i, : 8 - i] = 1000 * 1.1 ** np.arange(8 - i)
    steady = estimate(growing, methods="chain_ladder").plot_tail()
    assert "no pattern to continue" in steady.title and "no growth" in steady.subtitle


def test_past_names_a_clear_miss():
    odd = estimate(made_up(calendar=[8], by=1.5), methods="chain_ladder").plot_past()
    assert "Paid cost in 2009 was" in odd.title and "above what Chain ladder" in odd.title
    plain = estimate(made_up(), methods="chain_ladder").plot_past()
    assert plain.title == "Actual and expected paid cost in the latest 3 years"


def test_ranges_for_the_next_period_hold():
    inside = []
    for seed in range(60):
        check = estimate(made_up(seed=seed), methods="chain_ladder", simulations=0).check
        inside += check["actual"].is_between(check["low_95"], check["high_95"]).to_list()
    assert 0.88 < np.mean(inside) <= 1


def test_highlight_names_methods_or_periods():
    assert usual().plot_differences("chain_ladder", highlight="bornhuetter_ferguson")
    assert usual().plot_factors(highlight=["2003", "2010"])
    with pytest.raises(ValueError, match="found no 1999"):
        usual().plot_factors(highlight="1999")


@pytest.mark.parametrize("name", CHARTS)
def test_web_pages_have_numbers(name, tmp_path):
    chart = CHARTS[name](usual())
    page = chart.save(tmp_path / "chart.html").read_text(encoding="utf-8")
    assert chart.tips and "Show the numbers" in page
    assert isinstance(chart.table, pl.DataFrame) and chart.alt


# --- Why the reserve moved ------------------------------------------------------------------------


@cache
def last_year():
    methods = ["chain_ladder", "bornhuetter_ferguson"]
    return EstimateReserves(usual().triangles.before(1), methods=methods, seed=1)


def test_reconciliation_looks_as_approved(request):
    chart = usual().plot_reconciliation(last_year(), yields=0.045, previous_yields=0.04)
    check_image(chart, "reserving_reconciliation", request.config)


@pytest.mark.parametrize("size", SIZES)
def test_reconciliation_has_room(size):
    labels = {"chain_ladder": LONG}
    check_layout(usual().plot_reconciliation(last_year(), size=size))
    rates = {"yields": 0.045, "previous_yields": 0.04}
    check_layout(usual().plot_reconciliation(last_year(), size=size, labels=labels, **rates))


def test_reconciliation_adds_up():
    for method in ("chain_ladder", "bornhuetter_ferguson"):
        chart = usual().plot_reconciliation(last_year(), method)
        amounts = chart.table["amount"].to_list()
        assert sum(amounts[:-1]) == pytest.approx(amounts[-1])
        assert "Interest" not in chart.table["step"].to_list()
        row = (
            usual().reconcile(last_year()).row(by_predicate=pl.col("method") == method, named=True)
        )
        assert ("too low" if row["shortfall"] > 0 else "too high") in chart.subtitle
        assert ("rose" if row["current"] > row["previous"] else "fell") in chart.title
    with pytest.raises(ValueError, match="not in both"):
        usual().plot_reconciliation(last_year(), "bayesian")


def test_reconciliation_copes_with_other_reserves():
    nothing_new = made_up(6, noise=0)
    falling = made_up(8)
    falling[:, 1:] = falling[:, :1] * 0.9 ** np.arange(1, 8) + 0 * falling[:, 1:]
    for values in (nothing_new, falling, made_up(24), made_up(10) * 1e-6, made_up(12, 5)):
        now = estimate(values, methods="chain_ladder")
        for back in (1, 2):
            before = EstimateReserves(now.triangles.before(back), methods="chain_ladder", seed=1,
                                      simulations=0)  # fmt: skip
            for size in ("page", "phone"):
                check_layout(now.plot_reconciliation(before, size=size))


def test_reconciliation_takes_the_bayesian_model():
    now = estimate(made_up(10), methods="bayesian")
    before = now.triangles.before(1)
    chart = now.plot_reconciliation(EstimateReserves(before, methods="bayesian", seed=1))
    check_layout(chart)
    assert "Experience and assumptions" in chart.table["step"].to_list()
