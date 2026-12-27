"""CombineRisks against totals that have a formula."""

import numpy as np
import polars as pl
import pytest
from scipy import stats

from modelling_toolkit import CombineRisks
from modelling_toolkit.dependence.combine import _nearest

MEANS, SPREADS = np.array([100, 200, 50]), np.array([10, 20, 30])
PARTS = {name: stats.norm(m, s) for name, m, s in zip("ABC", MEANS, SPREADS, strict=True)}
TABLE = np.array([[1, 0.5, 0.25], [0.5, 1, 0.25], [0.25, 0.25, 1]])
SPREAD = np.sqrt(SPREADS @ TABLE @ SPREADS)


@pytest.fixture(scope="module")
def total():
    return CombineRisks(PARTS, TABLE)


def test_normal_risks_have_a_normal_total(total):
    for row in total.table.iter_rows(named=True):
        z = stats.norm.ppf(row["level"])
        assert row["total"] == pytest.approx(350 + SPREAD * z, abs=1.2)
        assert row["low"] < row["total"] < row["high"]
        unrelated = np.sqrt((SPREADS**2).sum())
        assert row["independent"] == pytest.approx(350 + unrelated * z, abs=1.2)
        assert row["together"] == pytest.approx(350 + 60 * z, abs=0.01)
    assert total.table["saved"][-1] == pytest.approx(1 - SPREAD / 60, abs=0.01)
    assert total.mean == pytest.approx(350, abs=1e-6)


def test_shares_of_the_tail_follow_euler(total):
    beyond = stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01
    assert total.tail_mean(0.99) == pytest.approx(350 + SPREAD * beyond, abs=1)
    shares = total.allocate(0.99)
    wanted = MEANS + (TABLE @ SPREADS) * SPREADS / SPREAD * beyond
    np.testing.assert_allclose(shares["within"], wanted, atol=1.2)
    assert shares["within"].sum() == pytest.approx(total.tail_mean(0.99))
    assert shares["share"].sum() == pytest.approx(1)
    assert (shares["within"] <= shares["alone"]).all()


def test_prices_have_formulas(total):
    assert total.price(0) == pytest.approx(total.mean)
    assert total.price(0.3) == pytest.approx(350 + 0.3 * SPREAD, abs=0.3)
    # Raising an exponential's survival function to a power gives another exponential.
    nearly_one = CombineRisks({"A": stats.expon(scale=10), "B": {"mean": 1e-6, "cv": 0.1}})
    assert nearly_one.price(0.25, "proportional hazard") == pytest.approx(12.5, abs=0.02)


def test_fewer_degrees_make_a_heavier_tail():
    parts = {"A": {"mean": 100, "cv": 0.3}, "B": {"mean": 100, "cv": 0.3}}
    totals = [CombineRisks(parts, 0.3, degrees=d).percentile(0.995) for d in (None, 10, 2)]
    assert totals == sorted(totals) and totals[2] > 1.05 * totals[0]


def test_dependence_moves_the_order_and_nothing_else(total):
    apart = CombineRisks(PARTS)
    for name in PARTS:
        np.testing.assert_array_equal(
            total.simulated[name].sort(), apart.simulated[name].sort()
        )  # fmt: skip
    assert total.simulated.columns == ["A", "B", "C", "total"]
    assert CombineRisks(PARTS, TABLE).table.equals(total.table)


def test_takes_draws_and_reserves():
    draws = np.random.default_rng(0).gamma(4, 25, 5000)
    found = CombineRisks({"A": draws, "B": pl.Series(draws)}, 0.99)
    assert found.mean == pytest.approx(2 * draws.mean(), rel=0.001)
    assert found.percentile(0.99) == pytest.approx(2 * np.quantile(draws, 0.99), rel=0.02)


def test_says_when_an_average_is_infinite():
    endless = {**PARTS, "D": stats.lomax(0.9, scale=100)}
    assert "average of D is infinite" in repr(CombineRisks(endless))
    assert "infinite" not in repr(CombineRisks({**PARTS, "D": stats.lomax(1.5, scale=100)}))


def test_offers_the_nearest_table_that_works():
    bad = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    with pytest.raises(ValueError, match="No risks can have these correlations"):
        CombineRisks(PARTS, bad)
    np.testing.assert_allclose(_nearest(bad)[0], [1, 0.5, -0.5], atol=0.01)
    assert np.linalg.eigvalsh(_nearest(bad)).min() > 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"parts": {"A": PARTS["A"]}}, "two or more risks"),
        ({"parts": {**PARTS, "D": 5}}, "D: give at least 100"),
        ({"parts": {**PARTS, "D": {"mean": 5}}}, "D: give an average"),
        ({"together": 1.0}, "between -1 and 1"),
        ({"together": [[1, 0], [0, 1]]}, "3 rows by 3"),
        ({"together": "gaussian"}, "together"),
        ({"together": 0.2, "degrees": 0}, "above 0"),
        ({"degrees": 4}, "needs correlations"),
        ({"draws": 10}, "at least 1,000"),
    ],
)
def test_says_what_is_wrong(change, message):
    with pytest.raises((ValueError, TypeError), match=message):
        CombineRisks(**{"parts": PARTS, **change})


def test_levels_must_be_shares(total):
    with pytest.raises(ValueError, match=r"such as 0\.995"):
        total.percentile(99.5)
