"""Reserving against published results, and claims data in each layout."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import EstimateReserves, MakeTriangles
from modelling_toolkit.reserving import bayes

# Taylor and Ashe (1983), paid cost, as used by Mack (1993) and England and Verrall (2002).
TAYLOR_ASHE = [
    [357848, 1124788, 1735330, 2218270, 2745596, 3319994, 3466336, 3606286, 3833515, 3901463],
    [352118, 1236139, 2170033, 3353322, 3799067, 4120063, 4647867, 4914039, 5339085],
    [290507, 1292306, 2218525, 3235179, 3985995, 4132918, 4628910, 4909315],
    [310608, 1418858, 2195047, 3757447, 4029929, 4381982, 4588268],
    [443160, 1136350, 2128333, 2897821, 3402672, 3873311],
    [396132, 1333217, 2180715, 2985752, 3691712],
    [440832, 1288463, 2419861, 3483130],
    [359480, 1421128, 2864498],
    [376686, 1363294],
    [344014],
]
# Reinsurance Association of America, incurred cost.
RAA = [
    [5012, 8269, 10907, 11805, 13539, 16181, 18009, 18608, 18662, 18834],
    [106, 4285, 5396, 10666, 13782, 15599, 15496, 16169, 16704],
    [3410, 8992, 13873, 16141, 18735, 22214, 22863, 23466],
    [5655, 11555, 15766, 21266, 23425, 26083, 27067],
    [1092, 9565, 15836, 22169, 25955, 26180],
    [1513, 6445, 11702, 12935, 15852],
    [557, 4020, 10946, 12314],
    [1351, 6947, 13112],
    [3133, 5395],
    [2063],
]


@pytest.fixture(autouse=True)
def short_sampling(monkeypatch):
    """Enough to run the Bayesian model, but not for a good answer."""
    monkeypatch.setattr(bayes, "_STEPS", 60)


def table(rows, name="paid", first=2001) -> pl.DataFrame:
    cells = [(first + i, j + 1, float(v)) for i, row in enumerate(rows) for j, v in enumerate(row)]
    return pl.DataFrame(cells, schema=["year", "age", name], orient="row")


def triangle(rows, **options):
    return MakeTriangles(table(rows), origin="year", age="age", paid="paid", **options)


def total(reserves, method="chain_ladder", column="reserve"):
    return reserves.summary.filter(pl.col("method") == method)[column][0]


# --- Methods ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "reserve", "error"),
    [(TAYLOR_ASHE, 18_680_856, 2_447_095), (RAA, 52_135, 26_909)],
)
def test_chain_ladder_and_mack_match_published_results(rows, reserve, error):
    reserves = EstimateReserves(triangle(rows), simulations=0)
    assert total(reserves) == pytest.approx(reserve, abs=1)
    assert total(reserves, column="standard_error") == pytest.approx(error, abs=1)


def test_other_options_match_the_chainladder_package():
    triangles = triangle(TAYLOR_ASHE, exposure=[1e5] * 10)
    recent = EstimateReserves(triangles, recent=4, simulations=0)
    assert total(recent) == pytest.approx(18_895_573, abs=1)
    assert total(recent, column="standard_error") == pytest.approx(2_550_024, abs=1)
    cape_cod = EstimateReserves(triangles, simulations=0)
    assert total(cape_cod, "bornhuetter_ferguson") == pytest.approx(17_469_929, abs=1)
    given = EstimateReserves(triangles, expected=1.2, simulations=0)
    assert total(given, "bornhuetter_ferguson") == pytest.approx(404_490, abs=1)


def test_simulation_matches_the_published_prediction_error():
    """England and Verrall found a prediction error of about 16% for Taylor and Ashe's data."""
    reserves = EstimateReserves(triangle(TAYLOR_ASHE), seed=1)
    totals = reserves.simulated["chain_ladder"].sum(axis=1)
    assert totals.mean() == pytest.approx(18_680_856, rel=0.02)
    assert totals.std() / totals.mean() == pytest.approx(0.16, abs=0.01)
    levels = [reserves.percentile(level, "chain_ladder") for level in (50, 75, 95)]
    assert levels == sorted(levels)
    assert reserves.summary["enough_95"][0] == levels[-1]
    again = EstimateReserves(triangle(TAYLOR_ASHE), seed=1)
    for method in ("chain_ladder", "bayesian"):
        assert np.array_equal(again.simulated[method], reserves.simulated[method])


def test_the_bayesian_model_finds_a_change_in_speed_and_leaves_one_out_that_is_not_there(
    monkeypatch,
):
    """Each year, 4% less of the log of what is still to come is left at the same age."""
    monkeypatch.setattr(bayes, "_STEPS", 1500)
    rng = np.random.default_rng(5)
    pattern = np.array([-2.0, -1.2, -0.8, -0.5, -0.3, -0.2, -0.12, -0.06, -0.02, 0])
    found = {}
    for speed in (0, 0.04):
        noise = rng.normal(0, 0.02, (10, 10)) * np.linspace(1, 0.1, 10)
        full = 1e6 * np.exp(pattern * (1 - speed) ** np.arange(10)[:, None] + noise)
        rows = [full[i, : 10 - i].tolist() for i in range(10)]
        reserves = EstimateReserves(triangle(rows), methods=["chain_ladder", "bayesian"])
        truth = full[:, -1].sum() - sum(row[-1] for row in rows)
        found[speed] = [total(reserves, m) / truth for m in ("chain_ladder", "bayesian")]
        assert ("developing faster" in repr(reserves)) == (speed > 0)
    assert found[0] == pytest.approx([1, 1], abs=0.06)
    assert found[0.04][0] > 1.12
    assert found[0.04][1] == pytest.approx(1, abs=0.05)


def test_the_bayesian_model_is_left_out_when_it_cannot_work():
    with pytest.raises(ValueError, match="9 to 15 periods"):
        EstimateReserves(triangle(TAYLOR_ASHE).before(2), methods=["bayesian"])
    with pytest.raises(ValueError, match="simulations, not 0"):
        EstimateReserves(triangle(TAYLOR_ASHE), methods=["bayesian"], simulations=0)
    with pytest.raises(ValueError, match="above 0"):
        EstimateReserves(triangle([*TAYLOR_ASHE[:-1], [0]]), methods=["bayesian"])
    smaller = EstimateReserves(triangle(TAYLOR_ASHE).before(2))
    assert smaller.summary["method"].to_list() == ["chain_ladder"]
    assert "Range (chain_ladder)" in repr(smaller)


def test_explains_the_result_in_words():
    reserves = EstimateReserves(triangle(TAYLOR_ASHE, exposure=[1e5] * 10), simulations=500)
    text = reserves.explain()
    for method in ("chain_ladder", "bornhuetter_ferguson", "bayesian"):
        assert f"- {method}, " in text
    assert "Why they differ: " in text
    assert "is enough 75% of the time" in text
    alone = EstimateReserves(triangle(TAYLOR_ASHE), methods="chain_ladder", simulations=0)
    assert "Why they differ" not in alone.explain() and "The range" not in alone.explain()


def test_average_cost_is_exact_when_costs_per_claim_repeat_with_inflation():
    claims = np.array([100, 150, 80, 200, 120])
    costs, growth = np.array([10, 30, 20, 5, 1.0]), 1.05
    full = claims[:, None] * costs * growth ** np.add.outer(np.arange(5), np.arange(5))
    cells = [
        (2020 + i, j, full[i, j], claims[i] if j == 0 else 0)
        for i in range(5) for j in range(5 - i)
    ]  # fmt: skip
    data = pl.DataFrame(cells, schema=["year", "age", "paid", "claims"], orient="row")
    triangles = MakeTriangles(
        data, origin="year", age="age", paid="paid", count="claims", cumulative=False,
        exposure=[1000] * 5,
    )  # fmt: skip
    reserves = EstimateReserves(triangles, methods=["average_cost"], inflation=0.05)
    owed = full.sum() - sum(cell[2] for cell in cells)
    assert total(reserves, "average_cost") == pytest.approx(owed)
    assert reserves.by_origin["claims"].to_list() == pytest.approx(claims.tolist())
    assert reserves.by_origin["frequency"].to_list() == pytest.approx((claims / 1000).tolist())
    assert reserves.check["ae"].to_list() == pytest.approx([1] * reserves.check.height)
    assert not reserves.simulated


def test_the_check_only_uses_what_was_known_then():
    changed = [row.copy() for row in TAYLOR_ASHE]
    for row in changed[:-1]:
        row[-1] += 500_000
    usual, higher = (
        EstimateReserves(triangle(r), simulations=0).check for r in (TAYLOR_ASHE, changed)
    )
    assert usual["expected"].to_list() == pytest.approx(higher["expected"].to_list())
    # The oldest origin reached an age that had not been seen before, so nothing was expected of it.
    assert higher["actual"][-1] == pytest.approx(usual["actual"][-1] + 8 * 500_000)


def test_reserves_from_incurred_cost_count_from_what_is_paid():
    data = table(TAYLOR_ASHE, "incurred").with_columns(paid=pl.col("incurred") * 0.5)
    options = {"origin": "year", "age": "age", "incurred": "incurred"}
    both = EstimateReserves(MakeTriangles(data, paid="paid", **options), basis="incurred")
    alone = EstimateReserves(MakeTriangles(data, **options))
    known = sum(row[-1] for row in TAYLOR_ASHE)
    assert total(both) == pytest.approx(total(alone) + known / 2)
    assert both.percentile(75) == pytest.approx(alone.percentile(75) + known / 2, rel=1e-6)
    assert "on top of case estimates" in repr(alone)


def test_a_tail_adds_to_every_method():
    triangles = triangle(TAYLOR_ASHE, exposure=[1e5] * 10)
    plain, longer = (EstimateReserves(triangles, tail=t, simulations=2000) for t in (1.0, 1.1))
    known = sum(row[-1] for row in TAYLOR_ASHE)
    assert total(longer) + known == pytest.approx(1.1 * (total(plain) + known))
    assert total(longer, "bornhuetter_ferguson") > total(plain, "bornhuetter_ferguson")
    assert longer.simulated["chain_ladder"].sum(axis=1).mean() == pytest.approx(
        total(longer), rel=0.03
    )
    assert "Decision needed: paid cost still moves by +1.8%" in repr(plain)


def test_a_fitted_tail_continues_the_pattern_of_growth():
    """Growth of 60%, halving with each age, leaves an exact answer after the oldest."""
    growth = 0.6 * 0.5 ** np.arange(60)
    level = np.cumprod(np.append(1000, 1 + growth))
    rows = [(level[: 8 - i] * (i + 1)).tolist() for i in range(8)]
    fitted = EstimateReserves(
        triangle(rows, exposure=[1e5] * 8), tail="exponential decay", simulations=500
    )
    assert fitted.development.tail == pytest.approx(level[-1] / level[7])
    truth = sum((level[-1] - level[7 - i]) * (i + 1) for i in range(8))
    assert total(fitted) == pytest.approx(truth)
    assert "fades by 50% with each age" in repr(fitted)
    same = EstimateReserves(
        triangle(rows, exposure=[1e5] * 8), tail=fitted.development.tail, simulations=500
    )
    assert same.summary.equals(fitted.summary)


def test_a_tail_that_cannot_be_fitted_says_what_to_do():
    steady = [(1000 * 1.1 ** np.arange(6 - i)).tolist() for i in range(6)]
    with pytest.raises(ValueError, match="does not fade.*Pass tail= as a number"):
        EstimateReserves(triangle(steady), tail="exponential decay", simulations=0)
    with pytest.raises(ValueError, match="exponential decay"):
        EstimateReserves(triangle(steady), tail="exponential", simulations=0)
    level = np.cumprod(np.append(1000, 1 + 0.3 * 0.9 ** np.arange(5)))
    slow = [level[: 6 - i].tolist() for i in range(6)]
    assert "Decision needed: The tail adds" in repr(
        EstimateReserves(triangle(slow), tail="exponential decay", simulations=0)
    )


def test_an_origin_with_nothing_paid_is_pointed_out():
    rows = [*TAYLOR_ASHE[:-1], [0]]
    reserves = EstimateReserves(triangle(rows, exposure=[1e5] * 10))
    assert "Nothing is paid yet for 2010" in repr(reserves)
    last = reserves.by_origin.row(-1, named=True)
    assert last["chain_ladder"] == 0 and last["bornhuetter_ferguson"] > 0


def test_asks_for_what_a_method_needs():
    triangles = triangle(TAYLOR_ASHE)
    with pytest.raises(ValueError, match="needs exposure"):
        EstimateReserves(triangles, methods=["bornhuetter_ferguson"])
    with pytest.raises(ValueError, match="needs claim numbers"):
        EstimateReserves(triangles, methods="average_cost")
    with pytest.raises(ValueError, match="no incurred triangle"):
        EstimateReserves(triangles, basis="incurred")


def test_draws_every_combination(tmp_path):
    triangles = triangle(TAYLOR_ASHE, exposure=[1e5] * 10)
    for options in ({}, {"simulations": 0}, {"methods": ["chain_ladder"]}):
        reserves = EstimateReserves(triangles, **options)
        assert len(reserves.plot().figure.axes) == 2
        reserves.plot().savefig(tmp_path / "reserves.png")
        for method in reserves.summary["method"]:
            reserves.plot_development(method).savefig(tmp_path / "development.png")
    with pytest.raises(ValueError, match="bayesian was not fitted"):
        reserves.plot_development("bayesian")


# --- Layouts ------------------------------------------------------------------------------------


@pytest.fixture
def payments() -> pl.DataFrame:
    """Claims over six years to June 2024, with one to three payments each."""
    rng = np.random.default_rng(4)
    start = date(2018, 7, 1).toordinal()
    end = date(2024, 6, 30).toordinal()
    rows = []
    for claim in range(3000):
        happened = int(rng.integers(start, end))
        reported = happened + int(rng.integers(0, 200))
        for wait in rng.integers(0, 900, rng.integers(1, 4)):
            paid = reported + int(wait)
            if paid <= end:
                rows.append(
                    (claim, *map(date.fromordinal, (happened, reported, paid)), 100.0 + wait)
                )
    schema = ["claim", "accident", "reported", "paid_on", "amount"]
    return pl.DataFrame(rows, schema=schema, orient="row").sort("paid_on")


NAMES = {"origin": "accident", "valued": "paid_on", "paid": "amount", "claim": "claim"}


def test_transactions_are_cut_into_complete_years(payments):
    triangles = MakeTriangles(payments, reported="reported", **NAMES)
    assert triangles.origins == [f"{year}-06" for year in range(2019, 2025)]
    assert "Years end with June 2024" in repr(triangles)
    first = payments.filter(
        pl.col("accident").is_between(date(2020, 7, 1), date(2021, 6, 30)),
        pl.col("paid_on") <= date(2022, 6, 30),
    )
    assert triangles.paid["2"][2] == pytest.approx(first["amount"].sum())
    reported = first.filter(pl.col("reported") <= date(2021, 6, 30))["claim"].n_unique()
    assert triangles.count["1"][2] >= reported  # some were reported by then and paid later
    latest = [row[-1] for row in _known(triangles.paid)]
    assert sum(latest) == pytest.approx(payments["amount"].sum())


def _known(frame):
    return [[v for v in row[1:] if v is not None] for row in frame.iter_rows()]


def test_an_earlier_valuation_is_the_same_as_going_back(payments):
    whole = MakeTriangles(payments, **NAMES)
    earlier = MakeTriangles(payments, as_at="2023-06-30", **NAMES)
    assert earlier.origins == whole.before(1).origins
    for measure in ("paid", "count"):
        assert np.allclose(earlier.values[measure], whole.before(1).values[measure], equal_nan=True)


def test_quarters_add_up_to_years(payments):
    years, quarters = (MakeTriangles(payments, period=p, **NAMES) for p in ("year", "quarter"))
    assert quarters.origins[0] == "2018Q3" and quarters.origins[-1] == "2024Q2"
    assert sum(r[-1] for r in _known(quarters.paid)) == pytest.approx(
        sum(r[-1] for r in _known(years.paid))
    )


def test_running_totals_give_the_same_triangle_as_payments(payments):
    running = payments.with_columns(pl.col("amount").cum_sum().over("claim")).sample(
        fraction=1, shuffle=True, seed=0
    )
    a = MakeTriangles(payments, **NAMES)
    b = MakeTriangles(running.sort("claim", "paid_on", "amount"), cumulative=True, **NAMES)
    assert np.allclose(a.values["paid"], b.values["paid"], equal_nan=True)


@pytest.mark.parametrize("running", [True, False])
def test_a_table_and_a_finished_triangle_agree(running, tmp_path):
    data = table(TAYLOR_ASHE).with_columns(calendar=pl.col("year") + pl.col("age") - 1)
    if not running:
        data = data.with_columns(pl.col("paid").diff().over("year").fill_null(pl.col("paid")))
    expected = triangle(TAYLOR_ASHE, cumulative=True).values["paid"]
    by_calendar = MakeTriangles(data, origin="year", valued="calendar", paid="paid")
    wide = data.with_columns(age=pl.col("age") * 12).pivot("age", index="year", values="paid")
    wide.write_csv(tmp_path / "paid.csv")
    finished = MakeTriangles({"paid": tmp_path / "paid.csv"}, origin="year")
    for triangles in (by_calendar, finished):
        assert np.allclose(triangles.values["paid"], expected, equal_nan=True)
        assert ("running totals" if running else "separate amounts") in triangles.notes[0]


def test_an_unclear_table_asks(capsys):
    rows = [[100, 200, 150, 160, 170], [100, 210, 215, 220], [100, 190, 200], [100, 50], [100]]
    assert "Decision needed on paid" in repr(triangle(rows))
    assert "Decision needed" not in repr(triangle(rows, cumulative=True))


def test_missing_cells_carry_a_running_total_forward():
    data = table(TAYLOR_ASHE).filter(~((pl.col("year") == 2003) & (pl.col("age") == 4)))
    values = MakeTriangles(data, origin="year", age="age", paid="paid").values["paid"]
    assert values[2, 3] == values[2, 2] == 2218525


def test_period_names_and_an_exposure_column():
    names = [f"{year}Q{quarter}" for year in (2022, 2023) for quarter in (1, 2, 3, 4)]
    cells = [
        (names[i], names[i + j], 10.0 * (j + 1), 1000 + i) for i in range(8) for j in range(8 - i)
    ]
    data = pl.DataFrame(cells, schema=["origin", "at", "paid", "premium"], orient="row")
    options = {"origin": "origin", "valued": "at", "paid": "paid", "period": "quarter"}
    triangles = MakeTriangles(data, exposure="premium", **options)
    assert triangles.origins == names
    assert triangles.exposure.tolist() == [1000 + i for i in range(8)]
    earlier = MakeTriangles(data, exposure="premium", as_at="2023Q2", **options)
    assert earlier.origins == names[:6]


def test_a_part_complete_year_is_refused():
    data = pl.DataFrame({
        "year": [2022, 2023, 2024], "on": [date(2022, 5, 1), date(2023, 5, 1), date(2024, 5, 1)],
        "paid": [1.0, 2.0, 3.0],
    })  # fmt: skip
    options = {"origin": "year", "valued": "on", "paid": "paid"}
    with pytest.raises(ValueError, match="part-complete.*as_at=2023"):
        MakeTriangles(data, **options)
    assert MakeTriangles(data, as_at=2023, **options).origins == ["2022", "2023"]


def test_asks_about_history_that_may_be_missing(payments):
    cut = payments.filter(pl.col("paid_on") > date(2021, 6, 30))
    assert "Decision needed: the first transaction is in 2022-06" in repr(
        MakeTriangles(cut, **NAMES)
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"origin": "year", "paid": "paid"}, "valued="),
        ({"origin": "year", "age": "age"}, "at least one of"),
        ({"origin": "year", "age": "age", "paid": "cost"}, "Not in the data"),
        ({"origin": "year", "age": "age", "paid": "paid", "claim": "age"}, "needs dates"),
        ({"origin": "year", "age": "age", "paid": "paid", "exposure": [1, 2]}, "needs 10 values"),
        ({"origin": "year", "age": "age", "paid": "paid", "exposure": {2001: 1}}, "no value"),
    ],
)  # fmt: skip
def test_explains_what_is_wrong(options, message):
    with pytest.raises(ValueError, match=message):
        MakeTriangles(table(TAYLOR_ASHE), **options)


QUARTERS = [f"{2001 + i // 4}Q{i % 4 + 1}" for i in range(10)]
MONTH_ENDS = [str(date(2001 + i // 4, 3 * (i % 4) + 3, (31, 30, 30, 31)[i % 4])) for i in range(10)]
YEAR_ENDS = [f"{year}-12-31" for year in range(2001, 2011)]


@pytest.mark.parametrize(
    ("names", "period"), [(QUARTERS, "quarter"), (MONTH_ENDS, "quarter"), (YEAR_ENDS, "year")]
)
def test_a_period_without_rows_does_not_move_the_others(names, period):
    """Without its place, every later origin is a period older than it looks."""
    data = table(TAYLOR_ASHE).with_columns(
        year=pl.col("year").replace_strict(range(2001, 2011), names)
    )
    options = {"origin": "year", "age": "age", "paid": "paid"}
    whole = MakeTriangles(data, **options)
    assert whole.period == period  # the names say so, which sets the inflation in each period
    gap = MakeTriangles(data.filter(pl.col("year") != names[3]), **options)
    assert gap.origins == whole.origins == names
    assert f"No rows for {names[3]}" in repr(gap)
    others = np.arange(10) != 3
    assert np.array_equal(gap.values["paid"][others], whole.values["paid"][others], equal_nan=True)


def test_asks_when_the_latest_amounts_are_missing():
    data = table(TAYLOR_ASHE).with_columns(incurred=pl.col("paid") * 1.0)
    options = {"origin": "year", "age": "age", "paid": "paid", "incurred": "incurred"}
    assert "Decision needed" not in repr(MakeTriangles(data, **options))
    latest = pl.col("year") + pl.col("age") == 2011
    late = data.with_columns(paid=pl.when(~latest).then("paid"))
    triangles = MakeTriangles(late, **options)
    asked = "there is no paid at the latest valuation, "
    assert asked in repr(triangles)
    assert asked in repr(EstimateReserves(triangles, simulations=0))
    one = data.with_columns(paid=pl.when(~latest | (pl.col("year") != 2004)).then("paid"))
    assert "no paid at the latest valuation of 2004" in repr(MakeTriangles(one, **options))


def test_an_empty_running_total_is_not_a_fall_to_zero(payments):
    running = payments.with_columns(pl.col("amount").cum_sum().over("claim"))
    last = pl.int_range(pl.len()).over("claim") == pl.len().over("claim") - 1
    again = running.filter(last).with_columns(
        paid_on=pl.lit(date(2024, 6, 30)), amount=pl.lit(None, pl.Float64)
    )
    a = MakeTriangles(running, cumulative=True, **NAMES)
    b = MakeTriangles(pl.concat([running, again]), cumulative=True, **NAMES)
    assert np.allclose(a.values["paid"], b.values["paid"], equal_nan=True)
    assert "kept the running total before" in repr(b)


def test_says_that_the_bayesian_model_uses_every_period():
    assert "does not change the Bayesian" in repr(EstimateReserves(triangle(RAA), recent=5))
    assert "does not change the Bayesian" not in repr(EstimateReserves(triangle(RAA)))


@pytest.mark.parametrize("running", [True, False])
def test_zeros_in_the_future_are_blanks(running):
    blank = table(TAYLOR_ASHE).pivot("age", index="year", values="paid")
    ages = [name for name in blank.columns if name != "year"]
    if not running:
        steps = np.diff(blank.select(ages).to_numpy(), prepend=0)
        blank = blank.select("year", *(pl.Series(a, v) for a, v in zip(ages, steps.T, strict=True)))
        blank = blank.with_columns(pl.col(ages).fill_nan(None))
    filled = blank.with_columns(pl.col(ages).fill_null(0))
    expected, found = (MakeTriangles({"paid": t}, origin="year") for t in (blank, filled))
    assert np.array_equal(found.values["paid"], expected.values["paid"], equal_nan=True)
    assert "were read as blanks" in repr(found)
    assert "were read as blanks" not in repr(expected)


def test_real_amounts_after_the_last_origin_are_kept():
    """A later valuation, where one origin is still being paid."""
    cells = [(2001 + i, j + 1, 100.0 if j < 2 else 0.0) for i in range(4) for j in range(4)]
    data = pl.DataFrame(cells, schema=["year", "age", "paid"], orient="row")
    options = {"origin": "year", "age": "age", "paid": "paid", "cumulative": False}
    triangles = MakeTriangles(data, **options)
    assert not np.isnan(triangles.values["paid"]).any()
    assert "were read as blanks" not in repr(triangles)
    settled = data.with_columns(
        paid=pl.when(pl.col("age") == 1, pl.col("year") < 2004).then("paid")
    )
    settled = settled.with_columns(pl.col("paid").fill_null(0))
    assert not np.isnan(MakeTriangles(settled, **options).values["paid"]).any()
