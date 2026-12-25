"""Charts of claim sizes: what they claim, how they look, and awkward data."""

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest
from scipy import stats

from chart_checks import check_image, check_layout
from modelling_toolkit import FitSeverity, LoadData
from modelling_toolkit.severity.checks import compare_starts
from modelling_toolkit.severity.estimate import Claims, tail_start

SIZES = ["page", "slide", "wide", "phone", (6, 6)]
LONG = "A name of forty letters, as some have now"
LIMITS = [10_000, 25_000, 50_000, 100_000, None]


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


def fit(amounts, **options):
    columns = {name: options.pop(name) for name in ("Limit", "Deductible") if name in options}
    data = LoadData(pl.DataFrame({"Amount": amounts, **columns}), "Amount", name="made up")
    return FitSeverity(data, **options)


@cache
def usual():
    return fit(np.random.default_rng(1).lognormal(8, 1.2, 3000))


@cache
def limited():
    """What an insurer sees: nothing below a deductible, and nothing above a limit."""
    rng = np.random.default_rng(2)
    loss = rng.lognormal(8, 1.2, 4000)
    deductible, limit = rng.choice([500.0, 2000.0], 4000), rng.choice([10_000.0, np.nan], 4000)
    kept = loss > deductible
    return fit(np.fmin(loss, limit)[kept], Limit=limit[kept], Deductible=deductible[kept],
               limit="Limit", deductible="Deductible")  # fmt: skip


CHARTS = {
    "share_above": lambda result, **options: result.plot(**options),
    "fit": lambda result, **options: result.plot_fit(**options),
    "factors": lambda result, **options: result.plot_factors(LIMITS, [0, 1000, 5000], **options),
    "large_from": lambda result, **options: result.plot_large_from(**options),
}


# --- How they look --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["fit", "factors", "large_from"])  # test_charts.py has the other
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](usual()), f"severity_{name}", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_has_room(name, size):
    check_layout(CHARTS[name](usual(), size=size))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_long_names(name, size):
    check_layout(CHARTS[name](usual(), size=size, labels={"Amount": LONG}))


@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_limits_and_deductibles(name):
    check_layout(CHARTS[name](limited()))


@pytest.mark.parametrize("scale", [1e-3, 1e6])
@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_tiny_and_huge_amounts(name, scale):
    result = fit(np.random.default_rng(3).lognormal(8, 1.2, 500) * scale)
    limits = [limit * scale for limit in LIMITS[:-1]]
    draw = CHARTS[name] if name != "factors" else lambda r: r.plot_factors([*limits, None], [0])
    check_layout(draw(result))


def test_copes_with_few_claims():
    few = fit(np.random.default_rng(4).lognormal(8, 1.2, 40))
    for name in ("share_above", "fit", "factors"):
        check_layout(CHARTS[name](few))
    with pytest.raises(ValueError, match="too few claims"):
        few.plot_large_from()


def test_copes_with_one_curve_throughout():
    whole = fit(np.random.default_rng(5).lognormal(8, 1.2, 1000), large_from=None)
    chart = whole.plot_large_from()
    check_layout(chart)
    assert chart.title == "Tail shape, by where large claims start"
    assert not chart.table["chosen"].any() and chart.table["change"].null_count() == 15


def test_copes_with_repeated_amounts():
    """Fixed payments, which are a third of French motor claims."""
    amounts = np.random.default_rng(6).lognormal(7, 1.2, 3000)
    amounts[:1000] = 1128.0
    for draw in CHARTS.values():
        check_layout(draw(fit(amounts)))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize(
    ("limits", "deductibles"),
    [([50_000], [0]), ([None], [0, 100]), ([10_000, None], [0]),
     (list(range(10_000, 130_000, 10_000)), range(0, 12_000, 1000)),
     (list(np.geomspace(1000, 1e6, 60).round()), [0])],
    ids=["one", "unlimited only", "two", "twelve by twelve", "sixty"],
)  # fmt: skip
def test_factors_cope_with_any_number(limits, deductibles, size):
    chart = usual().plot_factors(limits, deductibles, size=size)
    check_layout(chart)
    assert chart.table.height == len(limits) * len(deductibles)


def test_factors_when_the_average_is_infinite():
    heavy = fit(stats.lomax(0.7).rvs(5000, random_state=0) * 1000)
    chart = heavy.plot_factors([10_000, 100_000, None])
    check_layout(chart)
    assert "average claim is infinite" in chart.subtitle
    assert len(chart.tips) == 2


def test_every_format_and_tips_match_the_table(tmp_path):
    for name, draw in CHARTS.items():
        chart = draw(usual())
        if name != "share_above":  # whose table is the curve, not the dots
            assert len(chart.tips) == chart.table.height
        assert "nan" not in " ".join(line for tip in chart.tips for line in tip.lines)
        for ending in ("png", "svg", "pdf", "html"):
            assert chart.save(tmp_path / f"{name}.{ending}").stat().st_size > 1000


# --- What titles claim ----------------------------------------------------------------------------


def test_share_above_names_the_rarest_amount_with_claims_behind_it():
    chart = usual().plot()
    row = usual().large_claims([200]).row(0, named=True)
    assert row["claims_above"] >= 10
    assert usual().large_claims([1000])["claims_above"][0] < 10
    assert chart.title.startswith("1 claim in 200 is above ") and "95% range" in chart.title
    few = fit(np.random.default_rng(4).lognormal(8, 1.2, 40)).plot()
    assert few.title == "How often Amount is above each amount"


def test_fit_names_a_real_miss_and_not_noise():
    assert usual().plot_fit().title == "Actual against fitted Amount: no clear miss"
    rng = np.random.default_rng(0)
    bumps = np.append(rng.lognormal(6, 0.3, 1500), rng.lognormal(9, 0.3, 1500))
    title = fit(bumps, curve="lognormal").plot_fit().title
    assert title.startswith("The curve is ") and title.endswith("its costliest miss")


def test_factors_title_uses_a_limit_with_claims_behind_it():
    chart = usual().plot_factors([10_000, 25_000, 10_000_000])
    row = chart.table.row(1, named=True)
    assert chart.title.startswith(f"A limit of 25k costs {row['factor'] - 1:.0%} more than one of")
    neutral = "What each limit costs, relative to the base"
    assert usual().plot_factors([10_000]).title == neutral
    assert usual().plot_factors([10_000, 25_000], base_limit=None).title == neutral


def test_large_from_names_a_tail_that_changes_and_not_noise():
    assert usual().plot_large_from().title.startswith("No higher start gives a clearly different")
    rng = np.random.default_rng(0)
    # Light up to the top 1%, then very heavy.
    share = rng.random(30_000)
    amounts = np.where(share < 0.99, stats.genpareto(-0.1).ppf(share), 0)
    corner = stats.genpareto(-0.1).ppf(0.99)
    top = share >= 0.99
    amounts[top] = corner + stats.genpareto(1).ppf((share[top] - 0.99) / 0.01)
    assert "clearly heavier if it starts at" in fit(amounts).plot_large_from().title


# --- The numbers ----------------------------------------------------------------------------------


def test_compare_amounts_matches_the_claims_when_nothing_is_hidden():
    amounts = np.random.default_rng(1).lognormal(8, 1.2, 3000)
    assert usual().observed["claims_behind"].to_numpy() == pytest.approx(3000)
    last = usual().compare_amounts().row(-1, named=True)
    assert last["actual"] == amounts.max()
    assert last["share_above"] == pytest.approx(0.5 / 3000)
    assert last["fitted"] == pytest.approx(usual().quantile(1 - 0.5 / 3000))
    # The share above the largest of n claims follows a beta distribution with 1 and n.
    ends = stats.beta(1, 3000).ppf([0.975, 0.025])
    assert [last["low"], last["high"]] == pytest.approx([usual().quantile(1 - e) for e in ends])
    with pytest.raises(ValueError, match="2 or more"):
        usual().compare_amounts(1)


def test_limits_and_deductibles_leave_fewer_claims_behind_each_share():
    result = limited()
    behind = result.observed.drop_nulls()
    assert behind["claims_behind"].min() > 0
    # Most claims above 10,000 are only known to be at least that.
    assert behind["claims_behind"][-2] < 0.7 * result.meta["n_claims"]
    table = result.compare_amounts()
    inside = table.filter(pl.col("actual").is_between("low", "high")).height
    assert inside / table.height > 0.9


def test_large_from_marks_the_start_in_use():
    result = usual()
    table = result.compare_large_from()
    chosen = table.filter("chosen").row(0, named=True)
    assert chosen["large_from"] == pytest.approx(result.meta["large_from"])
    assert chosen["shape"] == pytest.approx(result.meta["best"][-2])
    assert f"({chosen['low']:.2f} to {chosen['high']:.2f})" in repr(result)
    assert table["claims_above"].is_sorted(descending=True) and table["claims_above"][-1] >= 30
    assert table["change"].is_null().to_list() == (table["large_from"] <= 21_600).to_list()


def test_a_tail_that_never_changes_is_rarely_said_to():
    """Above any amount, a Pareto tail keeps its shape. So 5% of ranges should leave out zero."""
    outside = []
    for seed in range(25):
        amounts = stats.lomax(1 / 0.9).rvs(2000, random_state=seed)
        claims = Claims.of(amounts, np.zeros(2000), np.zeros(2000))
        table = compare_starts(claims, tail_start(claims), 1, seed=0).drop_nulls("change")
        outside.append(((table["change_low"] > 0) | (table["change_high"] < 0)).mean())
    assert np.mean(outside) < 0.1
