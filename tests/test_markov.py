"""Markov chains: moves from each kind of data, against answers known from theory or simulation."""

import datetime as dt
from datetime import date

import numpy as np
import polars as pl
import pytest
from scipy.linalg import expm, logm

from modelling_toolkit import FitMarkov, LoadData, MakeChain, MakeTransitions

# A no-claims discount scheme: up one level after a year without a claim, and else back to none.
SCHEME = {"none": {"none": 0.2, "some": 0.8}, "some": {"none": 0.2, "full": 0.8},
          "full": {"none": 0.2, "full": 0.8}}  # fmt: skip
CLAIM = {"open": {"open": 0.6, "settled": 0.4}, "settled": {"open": 0.1, "settled": 0.9}}
ILLNESS = {"well": {"ill": 0.2, "dead": 0.05}, "ill": {"well": 0.5, "dead": 0.25}, "dead": {}}


def panel(chances=CLAIM, subjects=2000, periods=8, seed=1) -> pl.DataFrame:
    chain = MakeChain(chances)
    return chain.simulate(subjects, periods, seed=seed)


def histories(rates=ILLNESS, subjects=2000, until=10.0, seed=1) -> pl.DataFrame:
    """Stretches at exact times, with an empty ``next`` where watching stopped."""
    rng = np.random.default_rng(seed)
    rows = []
    for subject in range(subjects):
        state, time = "well", 0.0
        while rates[state]:
            into, speed = list(rates[state]), np.array(list(rates[state].values()))
            stop = time + rng.exponential(1 / speed.sum())
            if stop >= until:
                rows.append((subject, time, until, state, None))
                break
            following = into[rng.choice(len(into), p=speed / speed.sum())]
            rows.append((subject, time, stop, state, following))
            state, time = following, stop
    return pl.DataFrame(rows, schema=["id", "start", "stop", "state", "next"], orient="row")


def seen(frame: pl.DataFrame, **options):
    options = {"subject": "subject", "time": "period", "state": "state", **options}
    return MakeTransitions(frame, **options)


def exact(frame: pl.DataFrame, **options):
    return MakeTransitions(frame, subject="id", time="start", stop="stop", state="state",
                           next="next", period="year", name="lives", **options)  # fmt: skip


def cell(chain, a, b, column="chance", **where) -> float:
    return chain.moves.filter(pl.col("from") == a, pl.col("to") == b).row(0, named=True)[column]


# --- What follows from a chain, against known answers ---------------------------------------------


def test_the_long_run_of_a_bonus_scheme():
    summary = MakeChain(SCHEME, period="year").summary
    # Worked out by hand: a claim in the last year, a claim the year before, and neither
    assert summary["long_run"].to_list() == pytest.approx([0.2, 0.16, 0.64])
    assert summary["average_stay"].to_list() == pytest.approx([1.25, 1, 5])


def test_a_random_walk_reaches_its_ends_as_the_gambler_does():
    walk = {str(i): {str(i - 1): 0.5, str(i + 1): 0.5} for i in range(1, 5)}
    chain = MakeChain({"0": {}, **walk, "5": {}})
    table = chain.endings_from().sort("from")
    assert chain.endings == ["0", "5"]
    assert table["5"].to_list() == pytest.approx([0.2, 0.4, 0.6, 0.8])
    assert table["average_time"].to_list() == pytest.approx([4, 6, 6, 4])  # i (5 - i)


def test_time_to_a_state_allows_for_never_getting_there():
    chain = MakeChain(ILLNESS, rates=True, period="year")
    row = chain.time_to("ill").filter(pl.col("from") == "well").row(0, named=True)
    # From well, 0.2 of 0.25 fall ill before they die, after 1 / 0.25 years on average
    assert (row["chance"], row["average_time"]) == pytest.approx((0.8, 4))


def test_rates_become_chances_through_the_matrix_exponential():
    chain = MakeChain(ILLNESS, rates=True, period="year")
    rates = np.array([[-0.25, 0.2, 0.05], [0.5, -0.75, 0.25], [0, 0, 0]])
    found = chain.matrix(2.5).drop("from").to_numpy()
    np.testing.assert_allclose(found, expm(2.5 * rates), atol=1e-10)


def test_value_of_payments_matches_simulated_lives():
    chain = MakeChain(CLAIM, period="year")
    table = chain.value({"open": 100}, {("open", "settled"): 50}, yields=0.05, periods=6,
                        start="open")  # fmt: skip
    lives = chain.simulate(200_000, 6, "open", seed=3)["state"].to_numpy().reshape(-1, 7)
    now, then = lives[:, :-1] == "open", lives[:, 1:] == "settled"
    paid = (100 * now + 50 * (now & then)) @ (1.05 ** -(np.arange(6) + 0.5))
    row = table.filter(pl.col("state") == "open").row(0, named=True)
    assert row["each"] == pytest.approx(paid.mean(), rel=0.01)
    assert row["standard_deviation"] == pytest.approx(paid.std(), rel=0.01)


def test_a_table_of_chances_is_checked():
    with pytest.raises(ValueError, match="add up to 0.9"):
        MakeChain({"a": {"a": 0.5, "b": 0.4}})
    with pytest.raises(ValueError, match="0 or more"):
        MakeChain({"a": {"a": 1.5, "b": -0.5}})
    wide = pl.DataFrame({"from": ["a", "b"], "a": [0.5, 0.0], "b": [0.5, 1.0]})
    assert MakeChain(wide).endings == ["b"]


# --- Fitting each kind of data --------------------------------------------------------------------


def test_periods_give_the_share_of_each_move():
    frame = panel()
    chain = FitMarkov(seen(frame))
    pairs = frame.with_columns(then=pl.col("state").shift(-1).over("subject")).drop_nulls()
    left = pairs.filter(pl.col("state") == "open")
    assert cell(chain, "open", "settled") == (left["then"] == "settled").mean()
    assert cell(chain, "open", "settled", "at_risk") == left.height
    row = chain.moves.filter(pl.col("from") == "open", pl.col("to") == "settled").row(0, named=True)
    # Two chances, so the usual formula gives the range too
    error = 1.96 * np.sqrt(row["chance"] * (1 - row["chance"]) / left.height)
    assert row["high_95"] - row["low_95"] == pytest.approx(2 * error, rel=0.15)


def test_exact_times_give_moves_over_time_at_risk():
    frame = histories()
    chain = FitMarkov(exact(frame))
    well = frame.filter(pl.col("state") == "well")
    years = (well["stop"] - well["start"]).sum()
    assert cell(chain, "well", "ill", "rate") == pytest.approx(
        (well["next"] == "ill").sum() / years)  # fmt: skip
    for a, into in ILLNESS.items():
        for b, rate in into.items():
            assert cell(chain, a, b, "rate") == pytest.approx(rate, rel=0.12)


def test_visits_at_equal_gaps_match_the_matrix_logarithm():
    rng = np.random.default_rng(4)
    frame = panel(subjects=300)
    chain = FitMarkov(seen(frame, observed="visits", period="year"))
    shares = FitMarkov(seen(frame)).matrix().sort("from").select("open", "settled").to_numpy()
    found = chain.matrix().sort("from").select("open", "settled").to_numpy()
    np.testing.assert_allclose(found, shares, atol=1e-5)
    assert cell(chain, "open", "settled", "rate") == pytest.approx(logm(shares)[0, 1], abs=1e-4)
    # And at uneven gaps, they find the rates that made the data
    lives = histories(subjects=600, seed=8)
    rows = []
    for (subject,), part in lives.group_by("id", maintain_order=True):
        start, stop = part["start"].to_numpy(), part["stop"].to_numpy()
        states, end = part["state"].to_list(), part["next"][-1]
        for time in [0.0, *np.sort(rng.uniform(0, 10, 6))]:
            if time < stop[-1]:
                rows.append((subject, time, states[np.searchsorted(start, time, "right") - 1]))
        if end == "dead":
            rows.append((subject, stop[-1], "dead"))
    visits = pl.DataFrame(rows, schema=["subject", "period", "state"], orient="row")
    chain = FitMarkov(seen(visits, observed="visits", exact=["dead"], period="year"))
    for a, into in ILLNESS.items():
        for b, rate in into.items():
            row = chain.moves.filter(pl.col("from") == a, pl.col("to") == b).row(0, named=True)
            spread = (row["high_95"] - row["low_95"]) / 4
            assert abs(row["rate"] - rate) < 3 * spread


def test_finished_counts():
    counts = pl.DataFrame({"from": ["A", "B"], "A": [90, 10], "B": [8, 80], "D": [2, 10]})
    chain = FitMarkov(MakeTransitions(counts, state="from"))
    assert cell(chain, "A", "B") == 0.08
    assert chain.endings == ["D"]
    long = pl.DataFrame({"a": ["x", "x"], "b": ["x", "y"], "n": [3, 1]})
    assert cell(FitMarkov(MakeTransitions(long, state="a", next="b", count="n")), "x", "y") == 0.25


def test_chances_that_change_with_time():
    early = panel(CLAIM, 1500, 3, seed=1)
    late = {"open": {"open": 0.9, "settled": 0.1}, "settled": {"settled": 1}}
    last = early.filter(pl.col("period") == 3)
    chain, rng = MakeChain(late), np.random.default_rng(2)
    chance = chain.matrix().filter(pl.col("from") == "open")["settled"][0]
    now, rows = last["state"].to_numpy(), [early]
    for period in range(4, 8):
        now = np.where((now == "open") & (rng.random(len(now)) < chance), "settled", now)
        rows.append(last.with_columns(period=pl.lit(period, pl.Int64), state=pl.Series(now)))
    data = seen(pl.concat(rows))
    whole, parts = FitMarkov(data), FitMarkov(data, changes_at=[3])
    noticed = dict(whole.checks.select("depends_on", "p_value").iter_rows())
    assert noticed["time since the origin"] < 1e-6
    assert any("changes_at=" in note for note in whole.notes)
    assert not any("changes_at=" in note for note in parts.notes)
    table = parts.moves.filter(pl.col("from") == "open", pl.col("to") == "settled")
    assert table["chance"].to_list() == pytest.approx([0.4, 0.1], abs=0.03)
    # From 2 to 5 is one period of the first set and two of the second
    first, second = (parts.matrix(1, start=s).drop("from").to_numpy() for s in (2, 3))
    np.testing.assert_allclose(parts.matrix(3, start=2).drop("from").to_numpy(),
                               first @ second @ second)  # fmt: skip


def test_changes_become_the_state_at_each_month_end():
    log = pl.DataFrame({
        "claim": [1, 1, 1, 2, 2],
        "date": [dt.date(2024, 1, 5), dt.date(2024, 3, 4), dt.date(2024, 5, 20),
                 dt.date(2024, 2, 1), dt.date(2024, 2, 20)],
        "state": ["open", "closed", "open", "open", "closed"],
    })  # fmt: skip
    data = MakeTransitions(log, subject="claim", time="date", state="state", observed="periods",
                           period="month", until=dt.date(2024, 5, 31))  # fmt: skip
    first = data.rows.filter(pl.col("_subject") == data.rows["_subject"][0])
    assert first["_state"].to_list() == ["open", "open", "closed", "closed"]
    assert first["_next"].to_list() == ["open", "closed", "closed", "open"]


def test_a_state_can_be_split_by_how_long_it_lasts():
    data = seen(panel(), split={"open": 2})
    parts = data.split["open"]
    assert len(parts) == 2
    chain = FitMarkov(data)
    # Made without memory, so the two are alike, and the name still means both
    assert abs(cell(chain, parts[0], "settled") - cell(chain, parts[1], "settled")) < 0.05
    assert chain.time_to("open").height == 1
    assert "time in the state" not in chain.checks["depends_on"]


def test_those_who_disappear():
    frame = panel(subjects=50, periods=4).filter(
        (pl.col("subject") > 10) | (pl.col("period") < 3))  # fmt: skip
    frame = frame.with_columns(year=pl.col("period") + 2015)
    assert "lapsed" not in seen(frame, time="year").states
    data = seen(frame, time="year", leaves="lapsed")
    assert data.rows.filter(pl.col("_next") == "lapsed")["_weight"].sum() == 10
    assert "lapsed" in data.endings


# --- Checks, forecasts and ranges -----------------------------------------------------------------


@pytest.mark.parametrize("kind", ["periods", "changes"])
def test_checks_find_no_dependence_where_there_is_none(kind):
    """Each p-value should be below 5% about 5% of the time."""
    low = []
    for seed in range(40):
        data = (seen(panel(subjects=150, seed=seed)) if kind == "periods"
                else exact(histories(subjects=150, seed=seed)))  # fmt: skip
        low += (FitMarkov(data, simulations=0).checks["p_value"] < 0.05).to_list()
    assert len(low) == 80
    assert np.mean(low) < 0.12


def test_ranges_hold_the_truth_about_95_times_in_100():
    truth, held = MakeChain(CLAIM).forecast(5, {"open": 100})["expected"].to_numpy(), []
    for seed in range(60):
        chain = FitMarkov(seen(panel(subjects=40, periods=5, seed=seed)), simulations=300)
        row = chain.moves.filter(pl.col("from") == "open", pl.col("to") == "settled")
        held.append(row["low_95"][0] <= 0.4 <= row["high_95"][0])
        table = chain.forecast(5, {"open": 100})
        assert (table["low_95"] <= table["high_95"]).all()
        assert table["expected"].to_numpy() == pytest.approx(truth, abs=25)
    assert np.mean(held) > 0.86


def test_the_past_is_right_even_when_the_chain_is_not():
    """Half settle quickly and half slowly, so those still open are mostly the slow ones."""
    quick = {"open": {"open": 0.3, "settled": 0.7}, "settled": {"settled": 1}}
    slow = {"open": {"open": 0.95, "settled": 0.05}, "settled": {"settled": 1}}
    frame = pl.concat([panel(quick, 1000, 10),
                       panel(slow, 1000, 10).with_columns(pl.col("subject") + 1000)])  # fmt: skip
    chain = FitMarkov(seen(frame))
    truth = frame.group_by("period").agg((pl.col("state") == "open").mean()).sort("period")
    past = chain.past.filter(pl.col("state") == "open")
    np.testing.assert_allclose(past["actual"], truth["state"][: past.height], atol=1e-9)
    # Of those still open after 4, the share open after 8
    still = frame.filter(pl.col("period") == 4, pl.col("state") == "open")["subject"].to_list()
    later = frame.filter(pl.col("period") == 8, pl.col("subject").is_in(still))["state"]
    row = chain.past_from("open", 4).filter(pl.col("state") == "open", pl.col("elapsed") == 8)
    assert row["actual"][0] == pytest.approx((later == "open").mean())
    assert row["low_95"][0] > row["expected"][0]
    assert chain.checks["p_value"].min() < 1e-6


def test_checks_notice_what_a_chain_leaves_out():
    """How long the illness has lasted, and where someone came from."""
    rng = np.random.default_rng(1)
    rows = []
    for subject in range(1500):
        first = "young" if rng.random() < 0.5 else "old"
        begins, lasts = rng.exponential(1), rng.weibull(2.5)
        after = begins + lasts * (0.5 if first == "young" else 1.5)
        rows += [(subject, 0.0, begins, first, "ill"), (subject, begins, after, "ill", "well")]
    frame = pl.DataFrame(rows, schema=["id", "start", "stop", "state", "next"], orient="row")
    found = dict(FitMarkov(exact(frame)).checks.select("depends_on", "p_value").iter_rows())
    assert found["time in the state"] < 1e-6
    assert found["the state before"] < 1e-6


def test_the_past_starts_where_everyone_did():
    past = FitMarkov(exact(histories(subjects=100))).past
    at_first = past.filter(pl.col("elapsed") == 0)
    assert at_first["actual"].to_list() == at_first["expected"].to_list() == [1, 0, 0]


def test_too_few_to_follow():
    with pytest.raises(ValueError, match="too few"):
        FitMarkov(seen(panel(subjects=5))).past_from("open", 2)


def test_look_back_notices_a_change():
    frame = panel(subjects=1500, periods=6).with_columns(year=pl.col("period") + 2015)
    settled = pl.col("state") == "settled"
    stuck = (pl.col("period") == 6) & settled & (pl.col("subject") % 3 == 0)
    was = pl.col("state").shift(1).over("subject")
    frame = frame.with_columns(state=pl.when(stuck).then(was).otherwise("state"))
    chain = FitMarkov(seen(frame, time="year"))
    row = chain.look_back(1).filter(pl.col("from") == "open").row(0, named=True)
    assert row["actual"] < row["low_95"]
    assert row["ae"] == pytest.approx(2 / 3, abs=0.08)
    assert "In the latest year" in chain.explain()


# --- With other columns, and with the rest of the toolkit -----------------------------------------


@pytest.fixture(scope="module")
def two_kinds():
    slow = {"open": {"open": 0.85, "settled": 0.15}, "settled": {"open": 0.1, "settled": 0.9}}
    return pl.concat([
        panel(CLAIM, 700, 6).with_columns(kind=pl.lit("quick")),
        panel(slow, 700, 6).with_columns(pl.col("subject") + 700, kind=pl.lit("slow")),
    ])  # fmt: skip


def test_a_model_for_each_kind(two_kinds):
    chain = FitMarkov(seen(two_kinds), engine="glm", features=["kind"])
    for kind, chance in (("quick", 0.4), ("slow", 0.15)):
        assert cell(chain.given(kind=kind), "open", "settled") == pytest.approx(chance, abs=0.04)
    ahead = chain.predict(two_kinds.head(3), 2)
    np.testing.assert_allclose(ahead.to_numpy().sum(axis=1), 1)
    one = chain.given(kind="quick").matrix(2).filter(pl.col("from") == two_kinds["state"][0])
    assert ahead["open"][0] == pytest.approx(one["open"][0], abs=1e-6)
    table = chain.check_by("kind")
    assert table["p_value"][0] < 1e-6
    with pytest.raises(ValueError, match="same for everyone"):
        FitMarkov(seen(two_kinds)).given(kind="quick")


def test_moves_and_lifetimes_are_datasets_for_other_tools(two_kinds):
    data = seen(two_kinds, name="claims")
    moves = data.dataset("open", "settled")
    assert moves.roles.group == "subject"
    assert set(moves.frame[moves.roles.target].unique()) == {0, 1}
    lives = exact(histories(subjects=100)).lifetimes("ill")
    assert lives.frame[lives.roles.target].null_count() == 0
    assert (lives.frame["entry"] >= 0).all()


def test_a_dataset_is_a_source(tmp_path):
    path = tmp_path / "claims.csv"
    panel(subjects=20).write_csv(path)
    assert seen(str(path)).name == "claims"
    assert seen(LoadData(path)).states == seen(path).states


# --- Mistakes -------------------------------------------------------------------------------------


@pytest.mark.parametrize(("options", "words"), [
    ({"state": "sate"}, "sate"),
    ({"time": None}, "both subject= and time="),
    ({"count": "period"}, "finished counts"),
    ({"observed": "daily"}, "daily"),
])  # fmt: skip
def test_mistakes_in_the_data_are_explained(options, words):
    with pytest.raises(ValueError, match=words):
        seen(panel(subjects=20), **options)


def test_mistakes_in_the_chain_are_explained():
    data = seen(panel(subjects=40))
    chain = FitMarkov(data)
    with pytest.raises(TypeError, match="MakeTransitions"):
        FitMarkov(data.rows)
    with pytest.raises(ValueError, match="not both"):
        FitMarkov(data, engine="glm", changes_at=[2])
    with pytest.raises(ValueError, match="no state 'opne'.*open"):
        chain.time_to("opne")
    with pytest.raises(ValueError, match="whole numbers"):
        chain.matrix(1.5)
    with pytest.raises(ValueError, match="No state is an ending"):
        chain.endings_from()
    with pytest.raises(ValueError, match="not fitted"):
        _ = MakeChain(CLAIM).checks


def test_in_words():
    lives = FitMarkov(exact(histories(subjects=300)))
    words = lives.explain()
    assert "rate for each year" in words
    assert "From well: dead 100%" in words
    assert "How far to trust it" in words
    assert "In the long run" in MakeChain(SCHEME).explain()
    assert "years on average" in repr(lives)


def test_a_state_that_nobody_left_at_the_end_is_still_shown():
    """It is an ending only if nobody ever left it. One person stays ill to the end here."""
    kinds = [("well", "ill", 1.0), ("ill", "well", 2.0), ("ill", "dead", 2.0), ("ill", None, 9.0)]
    rows = [(i, 0.0, stop, state, then) for i, (state, then, stop) in enumerate(kinds * 30)]
    frame = pl.DataFrame(rows, schema=["id", "start", "stop", "state", "next"], orient="row")
    chain = FitMarkov(exact(frame, endings=["dead"]), changes_at=[1.5, 5])
    assert "ill" not in chain.endings and "dead" in chain.endings
    assert chain.moves.filter(pl.col("from") == "ill")["elapsed"].unique().to_list() == ["1.5 to 5"]
    assert "ill: some never leave" in repr(chain)
    assert any("Nobody was seen to leave ill from 5" in note for note in chain.notes)
    # Those who are still ill at 5 never die, so the chance of an ending is below 1
    ends = chain.endings_from().filter(pl.col("from") == "ill")
    assert 0 < ends["dead"][0] < 1
    assert "Some never leave ill" in chain.explain()
    chain.plot()
    chain.plot_moves()
    chain.plot_rates()


LOANS = pl.DataFrame({
    "loan": [1, 2, 3, 4, 5],
    "size": [10, 20, 30, 40, 50],
    "approved": [date(2020, 1, 1)] * 5,
    "lent": [date(2020, 7, 1), date(2020, 1, 1), None, date(2020, 7, 1), date(2019, 7, 1)],
    "repaid": [date(2022, 7, 1), None, None, date(2021, 1, 1), None],
    "claimed": [None, date(2021, 1, 1), None, date(2021, 6, 1), None],
})  # fmt: skip
STATES = {"approved": "approved", "lent": "lent", "repaid": "repaid", "claimed": "claimed"}


def test_a_column_of_dates_for_each_state():
    made = MakeTransitions(LOANS, subject="loan", state=STATES, until="2023-01-01",
                           endings=["repaid", "claimed"])  # fmt: skip
    assert made.states == list(STATES) and made.observed == "changes"
    assert made.features == ["size"]
    # The fourth has two endings, and the fifth was lent before it was approved
    assert any(note.startswith("2 rows have dates out of order") for note in made.notes)
    table = made.table().rows_by_key("from", named=True)
    assert table["approved"][0]["lent"] == 2 and table["lent"][0]["repaid"] == 1
    assert table["lent"][0]["claimed"] == 1

    log = pl.concat(
        LOANS.head(3).select("loan", "size", when=pl.col(name), state=pl.lit(name))
        for name in STATES
    ).drop_nulls()
    same = MakeTransitions(log, subject="loan", time="when", state="state", observed="changes",
                           until="2023-01-01", endings=["repaid", "claimed"],
                           states=list(STATES))  # fmt: skip
    assert same.table().equals(made.table())
    spent = [(m.rows["_stop"] - m.rows["_start"]).sum() for m in (made, same)]
    assert spent[0] == pytest.approx(spent[1])


def test_dates_with_no_number_for_each_row():
    made = MakeTransitions(LOANS.drop("loan", "size"), state=STATES, until="2023-01-01")
    assert made.features == [] and made.rows["_subject"].n_unique() == 4


def test_mistakes_with_a_column_for_each_state():
    for options, message in (
        ({"state": STATES, "time": "lent"}, "Leave out time"),
        ({"state": {"lent": "lent"}}, "two or more states"),
        ({"state": {"lent": "lent", "size": "size"}}, "should hold dates"),
        ({"state": {"lent": "lent", "paid": "repayed"}}, "Did you mean 'repaid'"),
    ):
        with pytest.raises(ValueError, match=message):
            MakeTransitions(LOANS, subject="loan", **options)
    with pytest.raises(ValueError, match="repeat an earlier loan"):
        MakeTransitions(pl.concat([LOANS, LOANS]), subject="loan", state=STATES)
