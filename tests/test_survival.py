"""Survival analysis against published results, and data whose true answers are known."""

import datetime as dt
from datetime import date

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import (
    CleanData,
    CompareSurvival,
    EstimateSurvival,
    EvaluateSurvival,
    FitSurvival,
    LoadData,
    MakeLifetimes,
    MakeTransitions,
    SplitData,
    settings,
)
from modelling_toolkit.survival.lives import cut_lives, read_lives

# Weeks in remission, by treatment (Freireich and others, 1963). It is in most textbooks.
TREATED = [6, 6, 6, 7, 10, 13, 16, 22, 23, 6, 9, 10, 11, 17, 19, 20, 25, 32, 32, 34, 35]
CONTROL = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]
PLAIN = {"straight": True, "prior_sd": None}


@pytest.fixture
def leukaemia():
    frame = pl.DataFrame({
        "weeks": TREATED + CONTROL, "relapse": [1] * 9 + [0] * 12 + [1] * 21,
        "treated": [1] * 21 + [0] * 21,
    })  # fmt: skip
    return MakeLifetimes(frame, time="weeks", ended="relapse", name="leukaemia")


def simulate(rows=3000, seed=0, shape=1.0, late=False) -> pl.DataFrame:
    """The hazard is 0.1 x exp(0.7 x smoker + 0.5 x size), and people leave at random."""
    rng = np.random.default_rng(seed)
    smoker, size = rng.integers(0, 2, rows), rng.normal(size=rows)
    risk = np.exp(0.7 * smoker + 0.5 * size)
    lasted = (rng.exponential(size=rows) / (0.1 * risk)) ** (1 / shape)
    left = rng.uniform(2, 20, rows)
    frame = pl.DataFrame({
        "time": np.minimum(lasted, left), "how": np.where(lasted <= left, "yes", "no"),
        "smoker": np.where(smoker == 1, "smoker", "non-smoker"), "size": size,
        "noise": rng.normal(size=rows), "since": rng.uniform(0, 5, rows) * late,
    })  # fmt: skip
    # Those who ended before they could be seen are not in the data.
    seen = frame.filter(pl.col("time") > pl.col("since"))
    return seen.with_columns(time=pl.col("time") - pl.col("since"))


def load(frame, **options):
    options = {"time": "time", "ended": "how", "name": "lives", **options}
    return MakeLifetimes(frame, **options)


# --- The data -------------------------------------------------------------------------------------


def test_makes_lifetimes_from_dates():
    frame = pl.DataFrame({
        "start": ["2019-01-01", "2021-01-01", "2022-01-01", "2023-06-01", "2018-01-01"],
        "end": ["2023-01-01", None, "2022-01-01", None, "2019-06-01"],
        "why": ["lapse", None, "claim", None, "lapse"], "state": list("abcde"),
    }).with_columns(pl.col("start", "end").str.to_date())  # fmt: skip
    data = MakeLifetimes(
        frame, start="start", end="end", ended="why", observed_from="2020-01-01",
        as_at="2023-01-01",
    )  # fmt: skip
    # The fourth starts after the data was taken, and the fifth was gone before records began.
    assert data.frame["state"].to_list() == ["a", "b", "c"]
    assert data.frame["ended"].to_list() == ["lapse", "ongoing", "claim"]
    days = (data.frame["time"] * 365.25).round(6).to_list()
    assert days == [1096, 730, 0.5]
    assert data.frame["entry"].to_list() == pytest.approx([365 / 365.25, 0, 0])
    assert "entry" not in data.features
    assert any("half a day" in note for note in data.notes)


def test_a_subject_keeps_one_clock():
    rows = [
            ("x", dt.date(2020, 1, 1), dt.date(2020, 1, 1), dt.date(2020, 7, 1), "no"),
            ("x", dt.date(2020, 1, 1), dt.date(2020, 7, 1), dt.date(2021, 1, 1), "yes"),
    ]  # fmt: skip
    frame = pl.DataFrame(rows, ["id", "first", "start", "end", "ended"], orient="row")
    named = {"start": "start", "end": "end", "ended": "ended", "subject": "id", "unit": "day"}
    data = MakeLifetimes(frame, origin="first", **named)
    assert data.frame.select("entry", "time").rows() == [(0, 182), (182, 184)]
    assert not any("Decision needed" in note for note in data.notes)
    data = MakeLifetimes(frame, **named)
    assert any("Decision needed" in note and "origin=" in note for note in data.notes)


@pytest.mark.parametrize(("options", "words"), [
    ({}, "Name start="),
    ({"time": "time"}, "Name ended="),
    ({"time": "time", "ended": "how", "as_at": "2020-01-01"}, "only work with dates"),
    ({"time": "tme", "ended": "how"}, "Did you mean 'time'"),
    ({"time": "how", "ended": "how"}, "should hold numbers"),
])  # fmt: skip
def test_says_what_to_do(options, words):
    with pytest.raises(ValueError, match=words):
        MakeLifetimes(simulate(20), **options)


def test_any_dataset_will_do_and_other_targets_are_refused(leukaemia):
    frame = leukaemia.frame
    same = LoadData(frame, "ended", exposure="time", name="same")
    assert EstimateSurvival(same).table.equals(EstimateSurvival(leukaemia).table)
    with pytest.raises(ValueError, match="1 for a row that ended"):
        EstimateSurvival(LoadData(frame.with_columns(ended=pl.col("ended") * 2), "ended",
                                  exposure="time"))  # fmt: skip
    with pytest.raises(ValueError, match="Use MakeLifetimes"):
        EstimateSurvival(LoadData(frame, "ended"))


def test_pieces_add_up_to_the_whole():
    lives, _ = read_lives(load(simulate(200, late=True), entry="since"), "test")
    pieces = cut_lives(lives, np.array([1.0, 4.0, 9.0]))
    total = np.bincount(pieces.row, pieces.stop - pieces.start)
    np.testing.assert_allclose(total, lives.stop - lives.entry)
    assert (np.bincount(pieces.row, pieces.cause) == lives.cause).all()
    assert (pieces.start < pieces.stop).all()


# --- Straight from the data -----------------------------------------------------------------------


def test_curve_matches_published_values(leukaemia):
    curve = EstimateSurvival(leukaemia, by="treated")
    treated = curve.at([6, 10, 23], ).filter(pl.col("treated") == "1")  # fmt: skip
    np.testing.assert_allclose(treated["going"], [0.857143, 0.752941, 0.448179], atol=1e-6)
    np.testing.assert_allclose(treated["low"], [0.619718, 0.503200, 0.188052], atol=1e-6)
    np.testing.assert_allclose(treated["high"], [0.951552, 0.889362, 0.680143], atol=1e-6)
    middle = curve.quantiles(0.5)
    assert middle["time"].to_list() == [8, 23]
    # The log-rank test gives a chi-squared of 16.79.
    assert curve.compare()["p_value"][0] == pytest.approx(4.1688e-05, rel=1e-3)
    np.testing.assert_allclose(curve.compare()["actual"], [21, 9])
    assert curve.at(30).filter(pl.col("treated") == "0")["going"][0] is None


def test_mean_time_is_the_area_under_the_curve():
    # Everyone is watched until the end, so it is a plain average with its usual range.
    times = np.random.default_rng(0).exponential(size=500)
    frame = pl.DataFrame({"time": np.minimum(times, 1.0), "how": times <= 1})
    row = EstimateSurvival(load(frame)).mean_time(1.0).row(0, named=True)
    values = np.minimum(times, 1)
    assert row["mean"] == pytest.approx(values.mean())
    assert row["high"] - row["mean"] == pytest.approx(1.96 * values.std() / 500**0.5, rel=1e-3)


def test_chances_of_each_ending_add_up_to_the_rest():
    frame = simulate(500).with_columns(
        how=pl.when(pl.col("how") == "no").then(pl.lit("ongoing"))
        .when(pl.col("noise") > 0.5).then(pl.lit("claim")).otherwise(pl.lit("lapse"))
    )  # fmt: skip
    data = load(frame)
    curve = EstimateSurvival(data)
    assert curve.causes == ["lapse", "claim"]
    gone = sum(curve.at([2, 8], cause)["chance"] for cause in curve.causes)
    np.testing.assert_allclose(gone + curve.at([2, 8])["going"], 1)
    for engine in ("cox", "weibull", "glm"):
        model = FitSurvival(data, engine)
        gone = sum(model.predict(frame[:9], 8, cause=c)["8"] for c in curve.causes)
        # A curve moves smoothly, so sharing it out over a grid of times is not quite exact.
        np.testing.assert_allclose(gone + model.predict(frame[:9], 8)["8"], 1, atol=1e-9)
        average = model.predict(frame, 8, cause="lapse")["8"].mean()
        assert average == pytest.approx(curve.at(8, "lapse")["chance"][0], abs=0.02)


def test_rows_seen_late_do_not_make_lives_look_long():
    everyone, late = simulate(4000), simulate(8000, seed=1, late=True)
    whole = EstimateSurvival(load(everyone)).at([5, 10])["going"]
    found = EstimateSurvival(load(late, entry="since")).at([5, 10])["going"]
    np.testing.assert_allclose(found, whole, atol=0.03)


# --- Models ---------------------------------------------------------------------------------------


def test_cox_matches_published_values(leukaemia):
    model = FitSurvival(leukaemia, params=PLAIN)
    row = model.terms.row(0, named=True)
    assert row["coefficient"] == pytest.approx(-1.572125, abs=1e-5)
    assert row["std_error"] == pytest.approx(0.412397, abs=1e-5)
    assert model.meta["details"]["relapse" if "relapse" in model.causes else "ended"][
        "log_likelihood"
    ] == pytest.approx(-85.008425, abs=1e-5)
    assert model.effects()["compares"].to_list() == ["1 against 0"]
    assert model.effects()["ratio"][0] == pytest.approx(row["hazard_ratio"])


def test_weibull_matches_published_values(leukaemia):
    model = FitSurvival(leukaemia, "weibull", params=PLAIN)
    row, details = model.terms.row(0, named=True), model.meta["details"]["ended"]
    assert row["coefficient"] == pytest.approx(1.267332, abs=1e-4)
    assert row["std_error"] == pytest.approx(0.310638, abs=1e-4)
    assert details["log_likelihood"] == pytest.approx(-106.579491, abs=1e-5)
    assert details["sigma"] == pytest.approx(np.exp(-0.311709), abs=1e-4)


@pytest.mark.parametrize("late", [False, True])
def test_finds_the_true_effects(late):
    data = load(simulate(6000, seed=2, late=late), entry="since" if late else None,
                exclude=[] if late else ["since"])  # fmt: skip
    for engine, sign in (
        ("cox", 1),
        ("weibull", -1),
    ):  # with a level hazard, one is minus the other
        terms = FitSurvival(data, engine, params=PLAIN).terms
        found = dict(zip(terms["feature"], terms["coefficient"], strict=True))
        smoker = terms.filter(pl.col("level") == "smoker", ~pl.col("is_base"))
        smoker = smoker["coefficient"][0] if smoker.height else -terms.filter(
            pl.col("level") == "non-smoker")["coefficient"][0]  # fmt: skip
        assert sign * smoker == pytest.approx(0.7, abs=0.1)
        assert sign * found["size"] == pytest.approx(0.5, abs=0.06)
        assert found["noise"] == pytest.approx(0, abs=0.06)


def test_strata_and_effects_that_vary():
    """The effect of size turns around at time 3, which one ratio cannot show."""
    rng = np.random.default_rng(3)
    size = rng.integers(0, 2, 4000)
    first = rng.exponential(1 / (0.1 * np.exp(size)))
    then = 3 + rng.exponential(1 / (0.1 * np.exp(-size)))
    time = np.where(first < 3, first, then)
    frame = pl.DataFrame({"time": np.minimum(time, 12), "how": time <= 12, "size": size,
                          "other": rng.normal(size=4000)})  # fmt: skip
    data = load(frame)
    steady = FitSurvival(data)
    assert steady.changes().filter(pl.col("feature") == "size")["p_value"][0] < 1e-6
    assert steady.changes().filter(pl.col("feature") == "other")["p_value"][0] > 0.01
    assert any("\"varies\": ['size']" in note for note in steady.meta["notes"])
    varying = FitSurvival(data, params={"varies": "size"})
    for table in (steady.effect_over_time("size"), varying.effect_over_time("size")):
        assert table["hazard_ratio"][0] == pytest.approx(np.e, rel=0.25)
        assert table["hazard_ratio"][-1] == pytest.approx(1 / np.e, rel=0.25)
    layered = FitSurvival(data, params={"strata": "size"})
    for model in (varying, layered):
        actual = EstimateSurvival(data, by="size").at(10).sort("size")["going"]
        rows = pl.DataFrame({"size": [0, 1], "other": [0.0, 0.0]})
        np.testing.assert_allclose(model.predict(rows, 10)["10"], actual, atol=0.03)
    with pytest.raises(ValueError, match="held steady"):
        varying.effect_over_time("other")


def test_frailty_finds_risk_that_groups_share():
    rng = np.random.default_rng(4)
    group = np.repeat(np.arange(400), 10)
    shared = rng.gamma(2, 1 / 2, 400)[group]  # a variance of 0.5
    x = rng.normal(size=4000)
    time = rng.exponential(1 / (0.2 * shared * np.exp(0.5 * x)))
    frame = pl.DataFrame({"time": np.minimum(time, 8), "how": time <= 8, "x": x,
                          "clinic": [f"c{g}" for g in group]})  # fmt: skip
    data = load(frame, subject="clinic")
    model = FitSurvival(data, params={**PLAIN, "frailty": "clinic"})
    details = model.meta["details"]["ended"]
    assert details["frailty"]["variance"] == pytest.approx(0.5, abs=0.12)
    assert model.terms["coefficient"][0] == pytest.approx(0.5, abs=0.07)
    # A group with many early endings is expected to go on that way.
    rows = pl.DataFrame({"x": np.zeros(400), "clinic": [f"c{g}" for g in range(400)]})
    chance = model.predict(rows, 4)["4"].to_numpy()
    truth = np.exp(-0.2 * 4 * rng.gamma(2, 1 / 2, 400))
    assert np.corrcoef(chance, np.exp(-0.8 * shared[::10]))[0, 1] > 0.8 > np.std(truth)
    assert model.predict(pl.DataFrame({"x": [0.0], "clinic": ["new"]}), 4)["4"][0] > 0


def test_any_engine_agrees_with_cox():
    data = load(simulate(), exclude=["since", "noise"])
    cox, glm = FitSurvival(data), FitSurvival(data, "glm")
    chances = [model.predict(data, 6)["6"].to_numpy() for model in (cox, glm)]
    assert np.abs(chances[0] - chances[1]).mean() < 0.02
    assert "time_passed" in glm.rate_model().features
    with pytest.raises(ValueError, match="rate_model"):
        glm.plot()
    with pytest.raises(ValueError, match="explains itself"):
        cox.rate_model()


def test_predictions_know_what_has_passed():
    data = load(simulate(1500))
    rows = data.frame[:20]
    for engine in ("cox", "loglogistic"):
        model = FitSurvival(data, engine)
        both = model.predict(rows, [9, 4])  # in any order
        ahead = model.predict(rows, 5, passed=4)["5"]
        np.testing.assert_allclose(ahead, both["9"] / both["4"], rtol=1e-9)
    beyond = FitSurvival(data).predict(rows, [10, 100])
    assert beyond["100"].null_count() == 20 and beyond["10"].null_count() == 0
    assert FitSurvival(data, "weibull").predict(rows, 100)["100"].null_count() == 0


def test_expected_time_is_that_of_a_level_hazard():
    data = load(simulate(20_000, seed=5), exclude=["since", "noise"])
    rows = pl.DataFrame({"smoker": ["non-smoker", "smoker"], "size": [0.0, 0.0]})
    rate = 0.1 * np.exp([0, 0.7])
    found = FitSurvival(data, "weibull").expected_time(rows, 100)
    np.testing.assert_allclose(found["mean"], 1 / rate, rtol=0.08)
    np.testing.assert_allclose(found["half_by"], np.log(2) / rate, rtol=0.08)


def test_reloads_and_warns_when_there_is_too_little(monkeypatch, capsys):
    data = load(simulate(60))
    first = FitSurvival(data)
    assert any("may be noise" in note for note in first.meta["notes"])
    monkeypatch.setattr(settings, "verbose", True)
    again = FitSurvival(data)
    assert "Reloaded from cache" in capsys.readouterr().out
    assert again.fingerprint == first.fingerprint and again.terms.equals(first.terms)


@pytest.mark.parametrize(("engine", "params", "words"), [
    ("coxx", {}, "cox"),
    ("cox", {"straigt": True}, "straight"),
    ("cox", {"strata": "smokr"}, "Did you mean 'smoker'"),
    ("cox", {"prior_sd": 0}, "above zero"),
    ("cox", {"frailty": "smoker", "varies": ["size"]}, "cannot be combined"),
    ("weibull", {"strata": "smoker"}, "strata"),
])  # fmt: skip
def test_checks_settings_first(engine, params, words):
    with pytest.raises(ValueError, match=words):
        FitSurvival(load(simulate(50)), engine, params=params)


# --- Tests on new rows ----------------------------------------------------------------------------


@pytest.fixture
def parts():
    return SplitData(CleanData(load(simulate(4000, seed=6), exclude=["since"])))


def test_endings_match_on_the_data_it_was_fitted_to():
    whole = simulate(1500).with_columns(time=pl.col("time").ceil())  # so that many end together
    data = load(whole)
    for engine in ("cox", "mean", "glm"):
        found = EvaluateSurvival(FitSurvival(data, engine, params={}), data)
        assert found.metrics["actual_vs_expected"] == pytest.approx(1, abs=0.005)


def test_a_right_model_passes_every_test(parts):
    train, test, holdout = parts
    model = FitSurvival(train)
    found = EvaluateSurvival(model, test)
    assert found.metrics["actual_vs_expected"] == pytest.approx(1, abs=0.1)
    assert found.metrics["slope"] == pytest.approx(1, abs=0.2)
    assert 0.6 < found.metrics["concordance"] < 0.75
    assert found.metrics["deviance_explained"] > 0.03
    table = found.ae_by_time()
    assert ((table["ae_low"] < 1) & (table["ae_high"] > 1)).mean() >= 0.8
    np.testing.assert_allclose(table["actual"].sum(), found.overall()["actual"])
    np.testing.assert_allclose(table["expected"].sum(), found.overall()["expected"])
    curves = found.curves(3)
    gap = (curves["actual"] - curves["expected"]).abs()
    assert gap.mean() < 0.04
    assert found.ae_by("smoker").height == 2
    with pytest.raises(ValueError, match="final=True"):
        EvaluateSurvival(model, holdout)
    with pytest.raises(ValueError, match="does not apply"):
        found.plot_residuals()


def test_shows_a_wrong_shape_over_time():
    data = load(simulate(4000, shape=2.0), exclude=["since"])
    train, test, _ = SplitData(data)
    # A lognormal cannot follow a hazard that only rises.
    wrong = EvaluateSurvival(FitSurvival(train, "lognormal"), test)
    right = EvaluateSurvival(FitSurvival(train, "weibull"), test)
    assert right.metrics["deviance"] < wrong.metrics["deviance"]


def test_concordance_is_the_share_of_pairs_in_order():
    data = load(simulate(300), exclude=["since"])
    model = FitSurvival(data, params=PLAIN)
    found = EvaluateSurvival(model, data)
    lives, frame = read_lives(data, "test")
    risk = -model.predict(frame, 1)["1"].to_numpy()
    left = [1.0]  # the share not yet lost to view, just before each ending
    times = np.sort(np.unique(lives.stop))
    for t in times:
        left.append(left[-1] * (1 - ((lives.stop == t) & ~lives.ended).sum()
                                / (lives.stop >= t).sum()))  # fmt: skip
    right = pairs = 0
    for i in np.flatnonzero(lives.ended & (lives.stop <= found._edges[-2])):
        weight = left[np.searchsorted(times, lives.stop[i])] ** -2
        others = lives.stop > lives.stop[i]
        right += weight * (risk[i] > risk[others]).sum()
        pairs += weight * others.sum()
    assert found.metrics["concordance"] == pytest.approx(right / pairs, abs=1e-6)


def test_compares_models_on_rows_they_have_not_seen(parts, monkeypatch, capsys):
    train = parts[0]
    models = {"cox": "cox", "no size": ("cox", {"without": "size"})}
    found = CompareSurvival(train, models, folds=3)
    assert found.table["model"].to_list() == ["cox", "no size", "mean"]
    assert found.table["verdict"][1] == "clearly worse"
    assert found.table["actual_vs_expected"].to_list() == pytest.approx([1, 1, 1], abs=0.05)
    assert "pieces of time" in repr(found)
    assert found.fit().engine == "cox"
    monkeypatch.setattr(settings, "verbose", True)
    CompareSurvival(train, models, folds=3)
    assert "Cross-validated" not in capsys.readouterr().out
    with pytest.raises(ValueError, match="training set"):
        CompareSurvival(parts[1])


def test_writes_a_record(parts, tmp_path):
    train, test, _ = parts
    path = EvaluateSurvival(FitSurvival(train), test).save_record(tmp_path / "record.md")
    text = path.read_text(encoding="utf-8")
    assert "concordance" in text and "lives (train)" in text


def test_reads_stays_in_a_state_from_a_markov_chain():
    """Well people fall ill at a rate of 0.2 and die at 0.05, however often they have been ill."""
    rng = np.random.default_rng(0)
    rows = []
    for person in range(1500):
        time = 0.0
        while time < 10:
            stop = time + rng.exponential(1 / 0.25)
            following = "ill" if rng.random() < 0.8 else "dead"
            rows.append((person, time, min(stop, 10), "well", following if stop < 10 else None))
            if stop >= 10 or following == "dead":
                break
            time = stop + rng.exponential(1)
            rows.append((person, stop, min(time, 10), "ill", "well" if time < 10 else None))
    frame = pl.DataFrame(rows, ["id", "start", "stop", "state", "next"], orient="row")
    moves = MakeTransitions(frame, subject="id", time="start", stop="stop", state="state",
                            next="next", name="lives")  # fmt: skip
    curve = EstimateSurvival(moves.lifetimes("well"))
    row = curve.at(4, cause="ill").row(0, named=True)
    truth = 0.8 * (1 - np.exp(-0.25 * 4))
    assert row["low"] < truth < row["high"]
    assert row["chance"] == pytest.approx(truth, rel=0.05)


WATCHED = pl.DataFrame({
    "id": range(7),
    "start": [date(2015, 1, 1), date(2015, 1, 1), date(2015, 1, 1), date(2019, 6, 30),
              date(2019, 7, 1), date(2022, 1, 1), None],
    "end": [date(2020, 1, 1), date(2020, 1, 2), date(2016, 1, 1), None,
            date(2020, 1, 1), date(2022, 6, 1), None],
    "how": ["claim", "claim", "lapse", None, "claim", "claim", None],
})  # fmt: skip


def test_ending_within_a_fixed_time():
    data = MakeLifetimes(
        WATCHED, start="start", end="end", ended="how", ending="claim", within=5, as_at="2024-06-30"
    )
    # The fifth had five years to run on 1 July. The sixth claimed early, but its like have not
    # all been watched for five years.
    assert data.frame["id"].to_list() == [0, 1, 2, 3]
    assert data.frame["ended"].to_list() == [1, 0, 0, 0]
    assert data.roles.target == "ended" and data.roles.time == "start"
    assert data.roles.exposure is None and "end" not in data.columns and "how" not in data.columns
    assert any("2 rows that start less than 5 years before 2024-06-30" in n for n in data.notes)


def test_any_ending_in_other_units_and_from_when_records_began():
    given = {"start": "start", "end": "end", "as_at": "2024-06-30"}
    data = MakeLifetimes(WATCHED, within=12, unit="month", **given)
    assert data.frame["ended"].to_list() == [0, 0, 1, 0, 1, 1]
    data = MakeLifetimes(WATCHED, within=1, observed_from="2019-01-01", **given)
    assert data.frame["id"].to_list() == [3, 4, 5]


def test_mistakes_with_a_fixed_time():
    given = {"start": "start", "end": "end", "as_at": "2024-06-30"}
    for options, message in (
        ({"within": 5, "ended": "how"}, "several ways: 'claim', 'lapse'"),
        ({"within": 5, "ended": "how", "ending": "clam"}, "Did you mean 'claim'"),
        ({"within": 5, "ending": "claim"}, "Name ended="),
        ({"ending": "claim"}, "only works with within="),
        ({"within": 2.5}, "whole number"),
        ({"within": 5, "origin": "start"}, "does not take origin="),
        ({"within": 50}, "No rows were watched for 50 years"),
    ):
        with pytest.raises(ValueError, match=message):
            MakeLifetimes(WATCHED, **given, **options)
    with pytest.raises(ValueError, match="needs dates"):
        MakeLifetimes(pl.DataFrame({"t": [1.0], "e": [1]}), time="t", ended="e", within=1)
