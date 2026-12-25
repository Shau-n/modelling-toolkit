"""Moving from one valuation to the next, worked by hand and by construction."""

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import EstimateReserves, MakeTriangles, settings
from test_reserving import TAYLOR_ASHE, table, triangle

PARTS = ["interest", "expected_payments", "experience", "basis", "experience_and_basis",
         "discount_rates", "new_periods"]  # fmt: skip


def row(found, method="chain_ladder"):
    return found.row(by_predicate=pl.col("method") == method, named=True)


def value(rows, **options):
    return EstimateReserves(triangle(rows), simulations=0, **options)


def counted(rows, counts):
    both = table(rows).join(table(counts, "count"), on=["year", "age"])
    return MakeTriangles(both, origin="year", age="age", paid="paid", count="count")


def test_a_small_case_by_hand():
    previous = value([[100, 200, 200], [100, 200], [100]])
    now = value([[100, 200, 200], [100, 250, 250], [100, 200], [100]])
    found = row(now.reconcile(previous))
    # Only 2003 had anything to come. It paid it, and 2002 paid 50 that nobody expected.
    assert found["previous"] == pytest.approx(100)
    assert found["expected_payments"] == pytest.approx(-100)
    assert found["actual_payments"] == pytest.approx(150)
    assert found["experience"] == pytest.approx(0)  # the old factor from age 2 on is 1
    assert found["shortfall"] == pytest.approx(50 + found["basis"])
    # The only origin that is new has 100 paid, grown by the new factors.
    factor = (200 + 250 + 200) / 300
    assert found["new_periods"] == pytest.approx(100 * factor - 100)


def test_nothing_moves_when_everything_goes_to_plan():
    growing = [[100, 200, 300, 300], [100, 200, 300], [100, 200], [100]]
    now = value(growing)
    previous = EstimateReserves(triangle(growing).before(1), simulations=0)
    found = row(now.reconcile(previous, yields=0.05, previous_yields=0.05))
    for part in ("experience", "basis", "discount_rates", "shortfall"):
        assert found[part] == pytest.approx(0, abs=1e-9)
    # 2002 and 2003 had 100 due in the first year, and 2003 another 100 in the second.
    was = 200 / 1.05**0.5 + 100 / 1.05**1.5
    assert found["previous"] == pytest.approx(was)
    assert found["interest"] == pytest.approx(100 / 1.05**0.5 + 200 - was)


@pytest.mark.parametrize("back", [1, 2])
def test_the_parts_add_up_for_every_method(back):
    triangles = triangle(TAYLOR_ASHE, exposure=[1e5] * 10)
    now = EstimateReserves(triangles, tail=1.03, simulations=500)
    # Going back leaves too few periods for the Bayesian model, unless it is only one.
    previous = EstimateReserves(triangles.before(back), tail=1.02, simulations=500)
    curve = [0.04, 0.045]
    found = now.reconcile(previous, yields=curve, previous_yields=0.03)
    provisions = now.provision(yields=curve, variation=0.1)
    old = previous.provision(yields=0.03, variation=0.1)
    assert ("bayesian" in found["method"]) == (back == 1)
    for line in found.iter_rows(named=True):
        moved = sum(line[part] or 0 for part in PARTS)
        assert line["previous"] + moved == pytest.approx(line["current"])
        assert line["current"] == pytest.approx(row(provisions, line["method"])["central_estimate"])
        assert line["previous"] == pytest.approx(row(old, line["method"])["central_estimate"])
        causes = sum(line[p] or 0 for p in PARTS[2:6])
        over = line["actual_payments"] + line["expected_payments"]
        assert line["shortfall"] == pytest.approx(over + causes)


def test_changed_assumptions_are_basis_and_not_experience():
    triangles = triangle(TAYLOR_ASHE, exposure=[1e5] * 10)
    previous = EstimateReserves(triangles.before(1), expected=50, simulations=0)
    same, dearer = (
        row(
            EstimateReserves(triangles, expected=cost, simulations=0).reconcile(previous),
            "bornhuetter_ferguson",
        )
        for cost in (50, 60)
    )
    assert dearer["experience"] == pytest.approx(same["experience"])
    assert dearer["basis"] > same["basis"]


def test_average_cost_with_inflation_goes_to_plan():
    # Ten claims a year, each costing 10 and then 20 in 2001 money, with 5% inflation.
    money = 1.05 ** np.add.outer(np.arange(4), np.arange(2))
    rows = (np.array([100.0, 200.0]) * money).cumsum(axis=1).tolist()
    rows[-1] = rows[-1][:1]
    triangles = counted(rows, [[10, 10], [10, 10], [10, 10], [10]])
    options = {"methods": "average_cost", "inflation": 0.05, "simulations": 0}
    now = EstimateReserves(triangles, **options)
    found = row(now.reconcile(EstimateReserves(triangles.before(1), **options)), "average_cost")
    assert found["shortfall"] == pytest.approx(0, abs=1e-6)
    assert found["experience"] == pytest.approx(0, abs=1e-6)


def test_an_average_cost_tail_is_not_lost_when_a_triangle_gains_an_age():
    growing = [[100, 200, 200, 220], [100, 200, 200], [100, 200], [100]]
    triangles = counted(growing, [[10] * 4, [10] * 3, [10] * 2, [10]])
    options = {"methods": "average_cost", "simulations": 0}
    previous = EstimateReserves(triangles.before(1), tail=1.1, **options)
    found = row(EstimateReserves(triangles, **options).reconcile(previous), "average_cost")
    # A tail of 10% on 200 was expected for 2001, and came. Others still have theirs to come.
    assert found["expected_payments"] == pytest.approx(-120)
    assert found["actual_payments"] == pytest.approx(120)
    assert found["experience"] == pytest.approx(0, abs=1e-9)


def test_points_out_payments_that_changed(capsys, monkeypatch):
    previous = value([[100, 200, 200], [100, 200], [100]])
    now = value([[110, 200, 200], [100, 200, 200], [100, 200], [100]])
    monkeypatch.setattr(settings, "verbose", True)
    now.reconcile(previous)
    assert "past payments have changed" in capsys.readouterr().out


def test_explains_what_is_wrong():
    now = value([[100, 200, 200], [100, 200], [100]])
    with pytest.raises(ValueError, match="not earlier"):
        now.reconcile(now)
    later = EstimateReserves(triangle([[1, 2, 2], [1, 2], [1]], name="x"), simulations=0)
    with pytest.raises(ValueError, match="both yields"):
        value([[1, 2, 2, 2], [1, 2, 2], [1, 2], [1]]).reconcile(later, yields=0.04)
    incurred = MakeTriangles(
        table([[1, 2, 2], [1, 2], [1]], "incurred"), origin="year", age="age", incurred="incurred"
    )
    with pytest.raises(ValueError, match="basis="):
        now.reconcile(EstimateReserves(incurred, simulations=0))
    moved = MakeTriangles(
        table([[1, 2, 2], [1, 2], [1]], first=1990), origin="year", age="age", paid="paid"
    )
    with pytest.raises(ValueError, match="same origin periods"):
        now.reconcile(EstimateReserves(moved, simulations=0))
