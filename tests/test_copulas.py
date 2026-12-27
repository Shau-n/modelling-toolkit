"""FitCopula on columns whose true dependence is known."""

import numpy as np
import polars as pl
import pytest
from scipy import integrate, stats

from modelling_toolkit import CombineRisks, FitCopula, FitSeverity, LoadData
from modelling_toolkit.dependence.margins import rank
from modelling_toolkit.dependence.pairs import SUITS, Pair, Seen, fit_pair
from modelling_toolkit.dependence.vine import Vine, falls, fit_vine, line_up

PARAMETERS = {
    "gaussian": (0.6,), "student t": (0.5, 4.0), "frank": (5.0,), "clayton": (1.5,),
    "turned clayton": (1.5,), "gumbel": (1.8,), "turned gumbel": (1.8,),
}  # fmt: skip
PAIRS = [
    Pair(family, parameters, falling)
    for family, parameters in PARAMETERS.items()
    for falling in ((False,) if family in ("gaussian", "student t", "frank") else (False, True))
]


def draw(pair: Pair, rows: int, seed: int = 0) -> np.ndarray:
    return Vine((0, 1), {(1, 0): pair}).draw(np.random.default_rng(seed).random((rows, 2)))


def load(values: np.ndarray, **more):
    columns = {"ABCDEFGH"[i]: values[:, i] for i in range(values.shape[1])}
    return LoadData(pl.DataFrame({**columns, **more}), "A", name="made up")


def points(shares: np.ndarray) -> list[Seen]:
    return [Seen(column, column) for column in shares.T]


# --- Each pair copula agrees with itself ----------------------------------------------------------


@pytest.mark.parametrize("pair", PAIRS, ids=str)
def test_density_and_shares_agree(pair):
    """The density is the slope of the share below, whichever column is given."""
    u, v, step = np.array([0.1, 0.4, 0.9]), np.array([0.3, 0.8, 0.95]), 1e-6
    density = np.exp(pair.log_density(u, v))
    by_second = pair.second_given_first(u, v + step) - pair.second_given_first(u, v - step)
    by_first = pair.first_given_second(u + step, v) - pair.first_given_second(u - step, v)
    np.testing.assert_allclose(by_second / (2 * step), density, rtol=1e-4)
    np.testing.assert_allclose(by_first / (2 * step), density, rtol=1e-4)


@pytest.mark.parametrize("pair", PAIRS, ids=str)
def test_invert_goes_back(pair):
    u, v = np.random.default_rng(0).uniform(0.001, 0.999, (2, 500))
    back = pair.invert(u, pair.second_given_first(u, v))
    np.testing.assert_allclose(back, v, atol=1e-7)


@pytest.mark.parametrize("pair", PAIRS, ids=str)
def test_draws_have_the_tau_and_tails_it_says(pair):
    shares = draw(pair, 40_000)
    assert stats.kendalltau(*shares.T).statistic == pytest.approx(pair.tau, abs=0.015)
    for column in shares.T:
        assert stats.kstest(column, "uniform").pvalue > 0.001
    if not pair.falling:
        small, large = (
            (shares < 0.002).all(axis=1).sum() / 80,
            (shares > 0.998).all(axis=1).sum() / 80,
        )
        for tail, found in zip(pair.tails, (small, large), strict=True):
            assert found == pytest.approx(tail, abs=0.2)


@pytest.mark.parametrize("pair", PAIRS, ids=str)
def test_ranges_hold_the_chance_of_the_box(pair):
    """A row known only to be in a box has the average density over it."""
    box = Seen(np.array([0.0]), np.array([0.3])), Seen(np.array([0.5]), np.array([1.0]))
    strip = Seen(np.array([0.2]), np.array([0.2]))

    def density(v, u):
        return float(np.exp(pair.log_density(np.array([u]), np.array([v])))[0])

    whole = integrate.dblquad(density, 0, 0.3, 0.5, 1, epsabs=1e-6)[0] / 0.15
    assert np.exp(pair.log_likelihood(*box))[0] == pytest.approx(whole, rel=1e-3)
    part = integrate.quad(density, 0.5, 1, args=(0.2,))[0] / 0.5
    assert np.exp(pair.log_likelihood(strip, box[1]))[0] == pytest.approx(part, rel=1e-4)
    # Given the box, the new place is again between 0 and 1, in the same order.
    after = pair.given_first(*box)
    assert 0 <= after.low[0] < after.high[0] <= 1
    other = pair.given_second(*box)
    assert 0 <= other.low[0] < other.high[0] <= 1


@pytest.mark.parametrize("family", SUITS)
def test_finds_the_parameters(family):
    true = Pair(family, PARAMETERS[family])
    shares = draw(true, 4000, seed=1)
    found, _ = fit_pair(*points(shares), family, falling=False)
    assert found.tau == pytest.approx(true.tau, abs=0.03)


# --- Zeros, limits and ties -----------------------------------------------------------------------


def test_zeros_do_not_change_the_answer():
    """The same dependence, but the smallest 60% of one column and 40% of the other are zero."""
    shares = draw(Pair("gumbel", (1.8,)), 4000, seed=2)
    values = np.exp(3 * shares)
    values[shares[:, 0] < 0.6, 0] = 0
    values[shares[:, 1] < 0.4, 1] = 0
    copula = FitCopula(load(values), ["A", "B"], family="gumbel")
    row = copula.pairs.row(0, named=True)
    assert row["low"] < 1 - 1 / 1.8 < row["high"]
    assert any("% of A is 0. " in note for note in copula.meta["notes"])
    assert copula.simulate(20_000)["A"].eq(0).mean() == pytest.approx(0.6, abs=0.02)


def test_limits_are_allowed_for():
    """Claims cut off at a limit would otherwise hide how closely the largest ones are linked."""
    shares = draw(Pair("turned clayton", (1.5,)), 4000, seed=3)
    values = np.exp(4 * shares)
    limit = np.random.default_rng(0).choice([np.exp(1.5), np.exp(3.0), np.inf], 4000)
    seen = np.column_stack([np.minimum(values[:, 0], limit), values[:, 1]])
    data = load(seen, Limit=np.where(np.isfinite(limit), limit, np.nan))
    allowed = FitCopula(data, ["A", "B"], family="turned clayton", limits={"A": "Limit"})
    ignored = FitCopula(data, ["A", "B"], family="turned clayton")
    true = 1.5 / 3.5
    row = allowed.pairs.row(0, named=True)
    assert row["low"] - 0.01 < true < row["high"] + 0.01
    assert abs(allowed.pairs["tau"][0] - true) < abs(ignored.pairs["tau"][0] - true)


def test_rank_without_limits_is_the_share_of_rows():
    values = np.array([3.0, 1.0, 2.0, 2.0] * 100 + [0.0] * 100)
    ranks, seen = rank(values, np.zeros(500, bool))
    np.testing.assert_allclose(ranks.share, [0.2, 0.4, 0.8, 1.0])
    assert seen.low[-1] == 0 and seen.high[-1] == pytest.approx(0.2)
    np.testing.assert_allclose(ranks.quantile(np.array([0.1, 0.3, 0.5, 0.95])), [0, 1, 2, 3])


# --- The whole fit --------------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["gumbel", "clayton", "student t"])
def test_chooses_the_true_family(family):
    copula = FitCopula(load(draw(Pair(family, PARAMETERS[family]), 3000, seed=4)), ["A", "B"])
    assert copula.family == family
    assert copula.families["aic_gap"][0] == 0
    assert copula.compare_tails()["chance"][0] > 0.02


def test_finds_nothing_in_unrelated_columns():
    copula = FitCopula(load(np.random.default_rng(5).random((2000, 2))), ["A", "B"])
    assert copula.families.filter(pl.col("family") == "independent")["aic_gap"][0] < 4
    assert abs(copula.pairs["tau"][0]) < 0.05


def test_independence_is_not_certain():
    """Its range is as wide as the usual one for tau, which is 2 / (3 sqrt(rows)) either side."""
    copula = FitCopula(load(np.random.default_rng(1).random((300, 2))), ["A", "B"])
    assert copula.family == "independent"
    pair = copula.pairs.row(0, named=True)
    assert pair["low"] < 0 < pair["high"]
    assert (pair["high"] - pair["low"]) / 2 == pytest.approx(1.96 * 2 / 3 / 300**0.5, rel=0.4)
    together = copula.large_together([20]).row(0, named=True)
    assert together["low"] < together["unrelated"] < together["high"]


def test_says_when_the_copula_does_not_fit():
    shares = draw(Pair("clayton", (3.0,)), 3000, seed=6)
    wrong = FitCopula(load(shares), ["A", "B"], family="gumbel")
    assert wrong.compare_tails()["chance"][0] < 0.01
    assert "Does not fit A and B" in repr(wrong)
    assert "Does not fit" not in repr(FitCopula(load(shares), ["A", "B"], family="clayton"))


def test_falling_columns_and_their_order_give_the_same_answer():
    shares = draw(Pair("gumbel", (1.8,), falling=True), 3000, seed=7)
    data = load(shares)
    one, other = FitCopula(data, ["A", "B"]), FitCopula(data, ["B", "A"])
    assert one.pairs["tau"][0] == pytest.approx(-(1 - 1 / 1.8), abs=0.04)
    assert other.pairs["tau"][0] == pytest.approx(one.pairs["tau"][0], abs=0.02)


@pytest.mark.parametrize("family", ["gaussian", "student t"])
def test_many_columns_match_the_formula(family):
    """The product of pairs is the usual density with one correlation matrix."""
    wanted = np.array([[1, 0.6, 0.3, 0.2], [0.6, 1, 0.5, 0.1], [0.3, 0.5, 1, 0.4],
                       [0.2, 0.1, 0.4, 1]])  # fmt: skip
    rng = np.random.default_rng(8)
    if family == "gaussian":
        joint, alone = stats.multivariate_normal(cov=wanted), stats.norm()
    else:
        joint, alone = stats.multivariate_t(shape=wanted, df=5), stats.t(5)
    x = joint.rvs(3000, random_state=rng)
    vine, total = fit_vine(points(alone.cdf(x)), (0, 1, 2, 3), family)
    best = (joint.logpdf(x) - alone.logpdf(x).sum(axis=1)).sum()
    assert best - 1 < total < best + 12  # the fit is a little better than the truth
    drawn = vine.draw(rng.random((40_000, 4)))
    tau = np.array([[stats.kendalltau(a, b).statistic for b in drawn.T] for a in drawn.T])
    np.testing.assert_allclose(np.sin(np.pi / 2 * tau), wanted, atol=0.05)


def test_a_vine_mixes_families():
    pairs = {(1, 0): Pair("gumbel", (2.0,)), (1, 1): Pair("clayton", (2.0,), True),
             (2, 0): Pair("frank", (2.0,))}  # fmt: skip
    true = Vine((2, 0, 1), pairs)
    shares = true.draw(np.random.default_rng(9).random((3000, 3)))
    copula = FitCopula(load(shares), ["A", "B", "C"])
    assert copula.family == "vine"
    # From the other end, a falling clayton is a falling turned one. So compare what they say.
    truth, fitted = (v.log_likelihood(points(shares)).sum() for v in (true, copula.vine))
    assert truth - 5 < fitted < truth + 12
    assert Vine.from_dict(copula.vine.to_dict()) == copula.vine
    assert copula.compare_tails()["chance"][0] > 0.01


def test_line_up_puts_the_strongest_side_by_side():
    strength = np.array([[0, 0.1, 0.9, 0.2], [0.1, 0, 0.3, 0.8], [0.9, 0.3, 0, 0.1],
                         [0.2, 0.8, 0.1, 0]])  # fmt: skip
    assert line_up(strength) == (0, 2, 1, 3)


def test_falls_needs_clear_evidence():
    rng = np.random.default_rng(1)
    noise, up = rng.random((2, 300))
    assert not falls(Seen(noise, noise), Seen(up, up))
    assert falls(Seen(up, up), Seen(1 - up, 1 - up))


# --- What it is used for --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def claims():
    shares = draw(Pair("gumbel", (1.6,)), 2000, seed=10)
    return LoadData(
        pl.DataFrame({"Loss": stats.lognorm(1.2, scale=5000).ppf(shares[:, 0]),
                      "Cost": stats.lognorm(0.9, scale=1500).ppf(shares[:, 1])}),
        "Loss", name="claims",
    )  # fmt: skip


def test_simulate_takes_a_severity_curve(claims):
    copula, severity = FitCopula(claims, ["Loss", "Cost"]), FitSeverity(claims)
    rows = copula.simulate(20_000, {"Loss": severity, "Cost": {"mean": 2000, "cv": 1.0}})
    assert rows["Loss"].median() == pytest.approx(severity.quantile(0.5), rel=0.05)
    assert rows["Cost"].mean() == pytest.approx(2000, rel=0.05)
    tau = stats.kendalltau(rows["Loss"], rows["Cost"]).statistic
    assert tau == pytest.approx(copula.pairs["tau"][0], abs=0.02)
    assert copula.simulate(100)["Loss"].is_in(claims.frame["Loss"].to_list()).all()
    total = CombineRisks({"Loss": severity, "Cost": {"mean": 2000, "cv": 1.0}}, copula)
    assert total.percentile(0.99) > CombineRisks(
        {"Loss": severity, "Cost": {"mean": 2000, "cv": 1.0}}).percentile(0.99)  # fmt: skip


def test_large_together_is_far_above_chance(claims):
    table = FitCopula(claims, ["Loss", "Cost"]).large_together((20, 100))
    assert (table["low"] <= table["chance"]).all() and (table["chance"] <= table["high"]).all()
    assert table["times"][1] > table["times"][0] > 3
    assert table["rows"][0] > table["rows"][1]


def test_repeats_exactly_and_reloads(claims):
    first = FitCopula(claims, ["Loss", "Cost"], force=True)
    again = FitCopula(claims, ["Loss", "Cost"])
    assert first.pairs.equals(again.pairs) and repr(first) == repr(again)
    assert first.simulate(50, seed=3).equals(again.simulate(50, seed=3))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"columns": ["A"]}, "two or more columns"),
        ({"columns": ["A", "Nothing"]}, "Nothing"),
        ({"columns": ["A", "Word"]}, "Word is not a number"),
        ({"columns": ["A", "Same"]}, "the same on every row"),
        ({"columns": ["A", "B"], "family": "vine"}, "family"),
        ({"columns": ["A", "B"], "family": "gausian"}, "gaussian"),
        ({"columns": ["A", "B"], "limits": {"C": 1}}, "C, which is not one"),
        ({"columns": ["A", "B"], "limits": {"A": 0.5}}, "above their limit"),
    ],
)
def test_says_what_is_wrong(options, message):
    values = np.random.default_rng(0).random((200, 2))
    data = load(values, Word=["x", "y"] * 100, Same=[1] * 200)
    with pytest.raises((ValueError, TypeError, KeyError), match=message):
        FitCopula(data, **options)


def test_leaves_out_rows_with_gaps():
    values = np.random.default_rng(0).random((300, 2))
    values[:30, 0] = np.nan
    copula = FitCopula(load(values), ["A", "B"])
    assert copula.meta["n_rows"] == 270
    assert "30 rows" in repr(copula)
    with pytest.raises(ValueError, match="Only 40 rows"):
        values[:260, 0] = np.nan
        FitCopula(load(values), ["A", "B"])
