"""From a reserve to a provision, worked by hand, and what moves it."""

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import EstimateReserves, MakeTriangles
from modelling_toolkit.reserving.provision import payments_ahead
from test_reserving import TAYLOR_ASHE, table, total, triangle

# Factors are 2 and 1.5, so 2002 has 100 to come in one year. 2003 has 100, then 100.
SMALL = [[100, 200, 300], [100, 200], [100]]


def small(**options):
    return EstimateReserves(triangle(SMALL), simulations=0, **options)


def row(table, method="chain_ladder"):
    return table.row(by_predicate=pl.col("method") == method, named=True)


def test_discounts_each_payment_from_the_middle_of_its_year():
    ahead = payments_ahead(small(), "chain_ladder").sum(axis=0)
    np.testing.assert_allclose(ahead[:3], [200, 100, 0], atol=1e-9)
    found = row(small().provision(yields=[0.04, 0.05], expenses=0.1, variation=0.2))
    present = 200 / 1.04**0.5 + 100 / 1.05**1.5
    assert found["reserve"] == pytest.approx(300)
    assert found["discount"] == pytest.approx(present - 300)
    assert found["expenses"] == pytest.approx(0.1 * present)
    assert found["central_estimate"] == pytest.approx(1.1 * present)
    assert found["provision"] == pytest.approx(found["central_estimate"] + found["margin"])


def test_a_tail_is_paid_in_the_period_after_the_oldest_age():
    ahead = payments_ahead(small(tail=1.1), "chain_ladder")
    np.testing.assert_allclose(ahead[:, :3], [[30, 0, 0], [100, 30, 0], [100, 100, 30]], atol=1e-9)


def test_payments_add_up_to_the_reserve_for_every_method():
    triangles = triangle(TAYLOR_ASHE, exposure=[1e5] * 10)
    reserves = EstimateReserves(triangles, tail=1.02, simulations=500)
    for method in reserves.summary["method"]:
        ahead = payments_ahead(reserves, method).sum(axis=1)
        np.testing.assert_allclose(ahead, reserves.by_origin[method].to_numpy(), atol=1e-3)


def test_quarters_are_discounted_by_a_quarter_of_a_year():
    cells = table(SMALL).with_columns(pl.col("year") - 2000)
    quarters = MakeTriangles(cells, origin="year", age="age", paid="paid", period="quarter")
    found = row(EstimateReserves(quarters, simulations=0).provision(yields=0.08, variation=0.1))
    assert found["central_estimate"] == pytest.approx(200 / 1.08**0.125 + 100 / 1.08**0.375)


@pytest.mark.parametrize(
    ("variation", "share"),
    # The first is the lognormal 75% point. The second is so skewed that half a deviation is more.
    [(0.2, 0.121), (1.5, 0.75)],
)
def test_the_margin_is_the_larger_of_the_level_and_half_a_deviation(variation, share):
    assert row(small().provision(variation=variation))["margin_share"] == pytest.approx(
        share, abs=0.001
    )


def test_a_margin_from_simulations_matches_their_percentile():
    reserves = EstimateReserves(triangle(TAYLOR_ASHE), methods="chain_ladder", simulations=2_000)
    draws = reserves.simulated["chain_ladder"].sum(axis=1)
    found = row(reserves.provision(level=95))
    assert found["margin_share"] == pytest.approx(np.percentile(draws, 95) / draws.mean() - 1)
    low = row(reserves.provision(level=50))
    assert low["margin_share"] == pytest.approx(0.5 * draws.std() / draws.mean())


def test_says_what_is_left_out(capsys, monkeypatch):
    from modelling_toolkit import settings

    reserves = small()
    monkeypatch.setattr(settings, "verbose", True)
    reserves.provision(variation=0.1)
    printed = capsys.readouterr().out
    assert "Not discounted" in printed and "expenses are left out" in printed


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "Nothing was simulated"),
        ({"variation": 0.1, "yields": []}, "yields must be"),
        ({"variation": 0.1, "level": 100}, "level is a percentage"),
        ({"variation": 0.1, "level": 0.75}, "level is a percentage"),
        ({"variation": 0.1, "yields": 4}, "yields must be"),
        ({"variation": 0.1, "yields": [0.04, 4.1]}, "yields must be"),
        ({"variation": 0.1, "expenses": 5}, "expenses is a share"),
        ({"variation": 12}, "variation is a share"),
        ({"variation": 0.1, "expenses": -1}, "expenses is a share"),
    ],
)
def test_explains_what_is_wrong(options, message):
    with pytest.raises(ValueError, match=message):
        small().provision(**options)


def test_incurred_cost_cannot_be_discounted():
    incurred = MakeTriangles(
        table(SMALL, "incurred"), origin="year", age="age", incurred="incurred"
    )
    reserves = EstimateReserves(incurred, simulations=0)
    assert row(reserves.provision(variation=0.1))["discount"] == 0
    with pytest.raises(ValueError, match="paid triangle"):
        reserves.provision(yields=0.04, variation=0.1)
    assert not reserves.sensitivity()["change"].str.contains("future payments").any()


def test_sensitivity_matches_fitting_again():
    triangles = triangle(TAYLOR_ASHE, exposure=[1e5] * 10)
    options = {"simulations": 500, "seed": 1}
    reserves = EstimateReserves(triangles, **options)
    changes = reserves.sensitivity()
    more = EstimateReserves(triangles, tail=1.01, **options)
    for method in reserves.summary["method"]:
        found = row(changes.filter(change="tail of 1.01, not 1"), method)
        assert found["reserve"] == pytest.approx(total(more, method))
        assert found["difference"] == pytest.approx(total(more, method) - total(reserves, method))
    recent = EstimateReserves(triangles, recent=3, simulations=0)
    found = row(changes.filter(change="only the latest 3 periods"))
    assert found["reserve"] == pytest.approx(total(recent))
    dearer = row(changes.filter(change="expected cost +5%"), "bornhuetter_ferguson")
    assert dearer["share"] == pytest.approx(0.05)


def test_sensitivity_to_inflation_grows_with_time():
    changes = small().sensitivity().filter(change="future payments grow 1% a year faster")
    assert row(changes)["reserve"] == pytest.approx(200 * 1.01**0.5 + 100 * 1.01**1.5)


def test_discounted_sensitivities_match_provisions():
    triangles = triangle(TAYLOR_ASHE, exposure=[1e5] * 10)
    options = {"simulations": 500, "seed": 1}
    reserves = EstimateReserves(triangles, **options)
    changes = reserves.sensitivity(yields=0.04)

    def central(of, yields):
        found = of.provision(yields=yields, variation=0.1)
        return dict(found.select("method", "central_estimate").iter_rows())

    base = central(reserves, 0.04)
    more = EstimateReserves(triangles, tail=1.01, **options)
    for change, expected in (
        ("yields 1% higher", central(reserves, 0.05)),
        ("yields 1% lower", central(reserves, 0.03)),
        ("tail of 1.01, not 1", central(more, 0.04)),
    ):
        for method, value in expected.items():
            found = row(changes.filter(change=change), method)
            assert found["reserve"] == pytest.approx(value)
            assert found["difference"] == pytest.approx(value - base[method])


def test_average_cost_says_when_it_has_no_inflation():
    counts = table([[10, 10, 10], [10, 10], [10]], "count")
    both = table(SMALL).join(counts, on=["year", "age"])
    triangles = MakeTriangles(both, origin="year", age="age", paid="paid", count="count")
    for inflation, said in ((0.0, True), (0.04, False)):
        notes = EstimateReserves(triangles, inflation=inflation, simulations=0).notes
        assert any("no claims inflation" in note for note in notes) == said
