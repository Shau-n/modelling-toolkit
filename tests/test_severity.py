"""FitSeverity on claims whose true sizes are known."""

import numpy as np
import polars as pl
import pytest
from scipy import stats
from scipy.integrate import quad

from modelling_toolkit import FitSeverity, LoadData, SplitData
from modelling_toolkit.severity.curves import CURVES, SeverityCurve

TRUE = stats.lognorm(1.2, scale=3000)
MIDDLING = {"burr": [0.2, 0.5, 0.8]}


def load(amounts, **columns):
    return LoadData(pl.DataFrame({"Amount": amounts, **columns}), "Amount", name="claims")


def true_payment(deductible: float, limit: float) -> float:
    return quad(TRUE.sf, deductible, deductible + limit, limit=200)[0]


@pytest.fixture(scope="module")
def ground_up() -> np.ndarray:
    return TRUE.rvs(4000, random_state=0)


@pytest.fixture(scope="module")
def policies() -> pl.DataFrame:
    """What an insurer sees of the same kind of loss: nothing small, and nothing above a limit."""
    rng = np.random.default_rng(1)
    loss = TRUE.rvs(4000, random_state=rng)
    deductible = rng.choice([500.0, 1000.0, 2000.0], 4000)
    limit = rng.choice([10_000.0, 25_000.0, np.nan], 4000)
    recorded = np.fmin(loss, limit)
    return pl.DataFrame({"Amount": recorded, "Deductible": deductible, "Limit": limit}).filter(
        loss > deductible
    )


@pytest.mark.parametrize("curve", CURVES)
@pytest.mark.parametrize("start", [3.0, np.inf])
def test_every_curve_agrees_with_itself(curve, start):
    values = [*MIDDLING.get(curve, [0.2, 0.5]), *([-2.0, 0.3, 0.1] if np.isfinite(start) else [])]
    version = SeverityCurve(curve, start, np.array([values, values]))
    levels = np.array([0.01, 0.4, 0.88, 0.95, 0.999])
    amounts = version.quantile(levels)[0]
    np.testing.assert_allclose(version.share_above(amounts)[1], 1 - levels, rtol=1e-6)
    for amount in amounts:
        area = quad(lambda x: version.share_above([x])[0, 0], 0, amount, points=[min(3, amount)])[0]
        assert version.limited_mean([amount])[0, 0] == pytest.approx(area, rel=1e-5)
    unlimited = version.limited_mean([1e9, np.inf])[0]
    assert unlimited[0] == pytest.approx(unlimited[1], rel=0.02)


def test_allows_for_limits_and_deductibles(policies):
    data = LoadData(policies, "Amount", name="claims")
    severity = FitSeverity(data, limit="Limit", deductible="Deductible")
    ignored = FitSeverity(data)
    for level in (0.5, 0.9, 0.99):
        assert severity.quantile(level) == pytest.approx(TRUE.ppf(level), rel=0.15)
    assert ignored.quantile(0.5) > 1.2 * TRUE.ppf(0.5)
    assert ignored.quantile(0.99) < 0.8 * TRUE.ppf(0.99)

    row = severity.factors([10_000, 50_000]).row(1, named=True)
    truth = true_payment(0, 50_000) / true_payment(0, 10_000)
    assert row["factor"] == pytest.approx(truth, rel=0.05)
    assert row["low"] < truth < row["high"]
    assert "reached their limit" in repr(severity) and "No loss below 500" in repr(severity)


def test_factors_have_a_base_of_one_and_move_the_right_way(ground_up):
    severity = FitSeverity(load(ground_up))
    table = severity.factors([10_000, 25_000, None], [0, 1000])
    assert table["factor"][0] == table["low"][0] == table["high"][0] == 1
    assert table["factor"][:3].is_sorted() and table["factor"][3:].is_sorted()
    assert (table["factor"][3:] < table["factor"][:3]).all()
    payment = table["mean_payment"][3]
    assert payment == pytest.approx(true_payment(1000, 10_000), rel=0.05)
    other = severity.factors([25_000], base_limit=None)
    assert other["factor"][0] == pytest.approx(table["factor"][1] / table["factor"][2])
    assert severity.limited_mean() == pytest.approx(table["mean_payment"][2])


def test_large_claims_come_with_a_range_and_the_claims_behind_them(ground_up):
    table = FitSeverity(load(ground_up)).large_claims([20, 200, 2000])
    truth = pl.Series(TRUE.ppf([0.95, 0.995, 0.9995]))
    assert ((table["low"] < truth) & (truth < table["high"])).all()
    above = [int((ground_up > amount).sum()) for amount in table["amount"]]
    assert table["claims_above"].to_list() == above
    width = table["high"] / table["low"]
    assert width.is_sorted()


def test_observed_shares_are_plain_shares_without_limits_or_deductibles(ground_up):
    seen = FitSeverity(load(ground_up)).observed.drop_nulls()
    plain = [(ground_up > amount).mean() for amount in seen["amount"][::500]]
    np.testing.assert_allclose(seen["share_above"][::500], plain, atol=1e-9)


def test_does_not_depend_on_the_currency(ground_up):
    one, other = (FitSeverity(load(ground_up * k)) for k in (1, 1000))
    assert other.quantile(0.999) == pytest.approx(1000 * one.quantile(0.999), rel=1e-3)
    assert one.meta["curve"] == other.meta["curve"]


def test_says_when_the_average_is_infinite():
    severity = FitSeverity(load(stats.lomax(0.7).rvs(5000, random_state=0) * 1000))
    assert "average claim is infinite" in repr(severity)
    table = severity.factors([10_000, None])
    assert table["factor"][1] == np.inf and np.isfinite(table["mean_payment"][0])
    with pytest.raises(ValueError, match="base needs a limit"):
        severity.factors([None])


def test_choices_can_be_overridden(ground_up):
    data = load(ground_up)
    chosen = FitSeverity(data, curve="gamma", large_from=10_000)
    assert chosen.curves["curve"].to_list() == ["gamma"]
    assert chosen.meta["large_from"] == pytest.approx(10_000)
    assert chosen.meta["n_large"] == (ground_up > 10_000).sum()
    whole = FitSeverity(data, curve="lognormal", large_from=None)
    assert "one curve throughout" in repr(whole)
    assert whole.quantile(0.99) == pytest.approx(TRUE.ppf(0.99), rel=0.1)


def test_uses_one_curve_when_there_are_few_claims(ground_up):
    severity = FitSeverity(load(ground_up[:60]))
    assert severity.meta["large_from"] is None
    assert "Do not rely on it for large claims" in repr(severity)


def test_reloads_the_same_result(ground_up):
    first, second = (FitSeverity(load(ground_up)) for _ in range(2))
    assert first.large_claims().equals(second.large_claims())
    assert repr(first) == repr(second)


def test_leaves_out_empty_and_zero_amounts(ground_up):
    amounts = [None, 0.0, -5.0, *ground_up[:500]]
    severity = FitSeverity(load(amounts))
    assert severity.meta["n_claims"] == 500
    assert "3 rows" in repr(severity)


def test_stops_when_the_terms_do_not_match_the_amounts(ground_up):
    data = load(ground_up)
    with pytest.raises(ValueError, match="above their limit"):
        FitSeverity(data, limit=5000)
    with pytest.raises(ValueError, match="add it back"):
        FitSeverity(data, deductible=1000)
    with pytest.raises(ValueError, match="no 'Limt' column"):
        FitSeverity(data, limit="Limt")
    with pytest.raises(ValueError, match="no 'normal' curve"):
        FitSeverity(data, curve="normal")
    with pytest.raises(ValueError, match="needs 30"):
        FitSeverity(data, large_from=float(np.sort(ground_up)[-10]))
    with pytest.raises(ValueError, match="known size"):
        FitSeverity(load(ground_up[:20]))
    with pytest.raises(ValueError, match="test set"):
        FitSeverity(SplitData(data)[1])


def test_draws_the_curve(policies, tmp_path):
    data = LoadData(policies, "Amount", name="claims")
    chart = FitSeverity(data, limit="Limit", deductible="Deductible").plot()
    chart.savefig(tmp_path / "severity.png")
    panel = chart.figure.axes[0]
    assert panel.get_xscale() == panel.get_yscale() == "log"
    assert [text.get_text() for text in panel.get_legend().get_texts()]


def test_asks_when_the_largest_amount_repeats(ground_up):
    capped = np.minimum(ground_up, 10_000)
    asked = "are exactly 10,000, the largest known amount"
    assert asked in repr(FitSeverity(load(capped)))
    assert asked not in repr(FitSeverity(load(capped), limit=10_000))
    assert "largest known amount" not in repr(FitSeverity(load(ground_up)))
