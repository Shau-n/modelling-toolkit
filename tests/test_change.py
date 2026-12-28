"""MeasureChange on data where the effect of the change is known."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import LoadData, MeasureChange
from modelling_toolkit.causal.effect import METHODS, Panel

STATES = ["QLD", "NSW", "VIC", "SA", "WA", "TAS", "ACT", "NT"]
CHANGE = date(2024, 7, 1)


def claims(effect: float, *, drift: float = 0.0, rows: int = 60_000, seed: int = 3) -> pl.DataFrame:
    """Three years of policies. Claims are seasonal, rise over time and differ by state."""
    rng = np.random.default_rng(seed)
    state, day = rng.integers(0, 8, rows), rng.integers(0, 3 * 365, rows)
    start = np.datetime64("2022-07-01") + day
    exposure = rng.uniform(0.2, 1, rows)
    changed = (state == 0) & (start >= np.datetime64(CHANGE))
    rate = 0.5 * np.exp(
        0.1 * state + 0.0003 * day + 0.2 * np.sin(day / 365 * 2 * np.pi)
        + np.log1p(effect) * changed + drift * (state == 0) * day / 365
    )  # fmt: skip
    return pl.DataFrame({
        "start_date": start, "State": np.array(STATES)[state], "Exposure": exposure,
        "Claims": rng.poisson(rate * exposure), "customer_id": rng.integers(0, rows // 4, rows),
    })  # fmt: skip


def measure(frame: pl.DataFrame, affected={"State": "QLD"}, target="Claims", **options):  # noqa: B006
    exposure = "Exposure" if "Exposure" in frame.columns else None
    return MeasureChange(LoadData(frame, target, exposure=exposure), CHANGE, affected, **options)


@pytest.mark.parametrize("method", ["auto", "synthetic_control"])
def test_finds_a_known_effect_against_other_states(method):
    found = measure(claims(-0.2), method=method)
    assert found.is_ratio and found.low < -0.2 < found.high < 0
    assert found.total < 0
    assert not any("check failed" in note for note in found.meta["notes"])
    found.plot()


def test_finds_a_known_effect_without_a_comparison():
    frame = claims(-0.2, rows=400_000).filter(pl.col("State") == "QLD")
    found = measure(frame, None)
    assert found.meta["method"] == "interrupted_time_series"
    assert found.low < -0.2 < found.high < 0
    assert not any("No season" in note for note in found.meta["notes"])


def test_says_when_an_effect_could_be_chance():
    found = measure(claims(0.0))
    assert found.low < 0 < found.high
    assert "could be chance" in repr(found)


def test_the_interval_allows_for_chance_in_the_claims_themselves():
    """With the same rate in every other state, only the number of claims limits precision."""
    rows = [
        {"year": year, "state": state, "policies": 1000, "claims": 100}
        for year in (2022, 2023, 2024, 2025) for state in STATES
    ]  # fmt: skip
    data = LoadData(pl.DataFrame(rows), "claims", exposure="policies", time="year")
    found = MeasureChange(data, 2024, {"state": "QLD"}, objective="poisson")
    assert np.log1p(found.high) == pytest.approx(1.96 * (1 / 200 + 1 / 200) ** 0.5, rel=1e-3)


def test_the_check_catches_groups_that_were_already_moving_apart():
    found = measure(claims(0.0, drift=0.5))
    assert found.meta["check"]["low"] > 0
    assert any("check failed" in note for note in found.meta["notes"])


def test_two_groups_and_two_periods_match_the_textbook():
    frame = pl.DataFrame({
        "year": [1, 1, 1, 1, 2, 2, 2, 2] * 2, "shop": list("abcdabcd") * 2,
        "new": [True, True, False, False] * 4,
        "sales": [10.0, 12, 20, 22, 15, 17, 21, 23] + [11.0, 13, 21, 23, 16, 18, 22, 24],
    })  # fmt: skip
    data = LoadData(frame, "sales", time="year")
    found = MeasureChange(data, 2, {"new": True}, unit="shop", objective="gaussian")
    assert found.effect == pytest.approx((16.5 - 11.5) - (22.5 - 21.5))
    ratio = MeasureChange(data, 2, {"new": True}, unit="shop", objective="gamma")
    # Each shop's own level, moved as the comparison shops moved
    assert 1 + ratio.effect == pytest.approx((16.5 / 11.5) / (22.5 / 21.5))


def test_a_growing_unit_does_not_look_like_an_effect():
    """The affected brokers sell more in the dearer place later on, but no rate changes."""
    rows = [
        {"year": year, "broker": broker, "new": new, "policies": size, "claims": size * rate}
        for year in (2020, 2021, 2022, 2023)
        for broker, new, rate, size in [
            ("a", True, 0.1, 1000), ("b", True, 0.4, 1000 if year < 2022 else 9000),
            ("c", False, 0.2, 1000), ("d", False, 0.3, 1000), ("e", False, 0.1, 1000),
        ]
    ]  # fmt: skip
    data = LoadData(pl.DataFrame(rows), "claims", exposure="policies", time="year")
    found = MeasureChange(data, 2022, {"new": True}, unit="broker", objective="poisson")
    assert found.effect == pytest.approx(0, abs=1e-6)


def test_synthetic_control_finds_the_units_that_move_alike():
    rng = np.random.default_rng(1)
    t = np.arange(40)
    waves = {"like": np.sin(t / 3), "unlike": np.cos(t / 2)}
    rows = []
    for i in range(13):
        kind = "like" if i < 7 else "unlike"
        value = 50 + 5 * i + 10 * waves[kind] + rng.normal(0, 0.5, 40)
        value += 8 * ((i == 0) & (t >= 30))
        rows.append(pl.DataFrame({"t": t, "place": f"{kind} {i}", "value": value}))
    data = LoadData(pl.concat(rows), "value", time="t")
    found = MeasureChange(
        data, 30, {"place": "like 0"}, method="synthetic_control", objective="gaussian"
    )
    assert found.effect == pytest.approx(8, abs=1)
    assert found.comparison.filter(pl.col("group").str.starts_with("like"))["share"].sum() > 0.95
    plain = MeasureChange(data, 30, {"place": "like 0"}, objective="gaussian")
    assert plain.high - plain.low > found.high - found.low


def test_a_yes_or_no_target_gives_points():
    rng = np.random.default_rng(3)
    n = 40_000
    offered, day = rng.random(n) < 0.5, rng.integers(0, 730, n)
    start = np.datetime64("2023-07-01") + day
    chance = 0.1 + 0.05 * (offered & (start >= np.datetime64(CHANGE)))
    frame = pl.DataFrame({
        "quote_date": start, "offered": offered, "sold": np.where(rng.random(n) < chance, "y", "n")
    })  # fmt: skip
    found = measure(frame, {"offered": True}, "sold")
    assert not found.is_ratio and found.low < 0.05 < found.high
    assert "points" in repr(found)
    assert any("too few comparison groups" in note for note in found.meta["notes"])


def test_few_groups_fall_back_to_customers():
    frame = claims(-0.2).filter(pl.col("State").is_in(["QLD", "NSW"]))
    found = measure(frame)
    assert "by customer_id" in repr(found)
    assert found.low < -0.2 < found.high


@pytest.mark.parametrize("units", ["rows", "customers", "some customers"])
def test_the_order_of_the_rows_does_not_matter(units):
    frame = claims(-0.2, rows=20_000).filter(pl.col("State").is_in(["QLD", "NSW"]))
    if units == "rows":
        frame = frame.drop("customer_id")
    elif units == "some customers":
        known = pl.col("customer_id") % 2 == 0
        frame = frame.with_columns(pl.when(known).then("customer_id"))
    numbers = []
    for each in (frame, frame.sort("Claims"), frame.sample(fraction=1, shuffle=True, seed=1)):
        found = measure(each)
        numbers.append([found.effect, found.low, found.high])
    np.testing.assert_allclose(numbers[1:], [numbers[0]] * 2, rtol=1e-9)


def test_a_period_begins_on_the_day_of_the_change():
    frame = claims(0.0)
    data = LoadData(frame, "Claims", exposure=None)
    found = MeasureChange(data, "2024-07-18", {"State": "QLD"})
    after = found.periods.filter("after")
    assert after["period"][0] == date(2024, 7, 18)
    late = (pl.col("start_date") >= date(2024, 7, 18)) & (pl.col("State") == "QLD")
    assert after["weight"].sum() == frame.filter(late).height


def test_is_cached(monkeypatch):
    first = measure(claims(-0.2))
    monkeypatch.setattr("modelling_toolkit.causal.change._measure", None)
    again = measure(claims(-0.2))
    assert repr(first) == repr(again)
    assert first.periods.equals(again.periods)


@pytest.mark.parametrize(
    ("affected", "options", "message"),
    [
        ({"State": "Mars"}, {}, "no value 'Mars'"),
        ({"Planet": "Mars"}, {}, "Not in the data"),
        ({"State": "QLD", "Exposure": 1}, {}, "one column"),
        ({"State": STATES}, {}, "Every row is affected"),
        ({"late": True}, {}, "no affected rows before"),
        (None, {"method": "synthetic_control"}, "needs a comparison group"),
        ({"State": "QLD"}, {"method": "magic"}, "method must be"),
        ({"State": "QLD"}, {"period": "decade"}, "period must be"),
    ],
)
def test_explains_what_is_wrong(affected, options, message):
    frame = claims(0.0, rows=2000).with_columns(late=pl.col("start_date") >= CHANGE)
    with pytest.raises(ValueError, match=message):
        measure(frame, affected, **options)


def test_a_change_outside_the_data_is_an_error():
    data = LoadData(claims(0.0, rows=2000), "Claims")
    for since in ("2030-01-01", "2010-01-01"):
        with pytest.raises(ValueError, match="no affected rows"):
            MeasureChange(data, since, {"State": "QLD"})


def _panel(rng: np.random.Generator, method: str) -> Panel:
    """Units that drift on their own, with no change. One is affected."""
    units = 1 if method == "interrupted_time_series" else 8
    noise = np.zeros((units, 36))
    noise[:, 0] = rng.normal(size=units)
    for t in range(1, 36):
        noise[:, t] = 0.5 * noise[:, t - 1] + 0.75**0.5 * rng.normal(size=units)
    weight = np.full((units, 36), 5000.0)
    total = rng.poisson(weight * 0.1 * np.exp(0.1 * noise + 0.01 * np.arange(36))).astype(float)
    return Panel(total, weight, np.arange(units) == 0, 24, True, np.arange(36.0), total)


@pytest.mark.parametrize("method", METHODS)
def test_intervals_hold_the_truth_about_as_often_as_they_say(method):
    found = [METHODS[method](_panel(np.random.default_rng(i), method)) for i in range(200)]
    assert 0.90 <= np.mean([one.low <= 0 <= one.high for one in found]) <= 0.99


def monthly_totals(rng: np.random.Generator, effect: float = 0.0) -> pl.DataFrame:
    """One row for each side and month, as in a summary table. The two drift apart in runs."""
    apart = np.zeros(48)
    for t in range(1, 48):
        apart[t] = 0.5 * apart[t - 1] + 0.05 * rng.normal()
    season = 1 + 0.2 * np.sin(np.arange(48) * np.pi / 6)
    after = np.arange(48) >= 36
    months = pl.date_range(pl.date(2020, 1, 1), pl.date(2023, 12, 1), "1mo", eager=True)
    affected = rng.poisson(900 * season * np.exp(apart) * (1 + effect * after))
    sides = [pl.DataFrame({"month": months, "side": side, "claims": claims}) for side, claims in (
        ("new", affected), ("old", rng.poisson(500 * season)))]  # fmt: skip
    return pl.concat(sides)


@pytest.mark.parametrize("objective", ["tweedie", "gaussian"])
def test_monthly_totals_match_the_textbook_whatever_the_seed(objective):
    frame = monthly_totals(np.random.default_rng(0), effect=-0.3)
    data = LoadData(frame, "claims", time="month")
    options = {"affected": {"side": "new"}, "objective": objective}
    first, second = (MeasureChange(data, "2023-01-01", seed=i, **options) for i in (0, 1))
    late = pl.col("month") >= pl.date(2023, 1, 1)
    means = [
        frame.filter(late == after, side=side)["claims"].mean()
        for side in ("new", "old")
        for after in (False, True)
    ]
    ratio = means[1] / means[0] / (means[3] / means[2]) - 1
    gap = (means[1] - means[0]) - (means[3] - means[2])
    assert first.effect == second.effect
    assert first.effect == pytest.approx(ratio if objective == "tweedie" else gap)
    assert first.high < 0
    assert "from period to period" in repr(first)


def test_intervals_for_monthly_totals_hold_the_truth():
    held = []
    for i in range(150):
        data = LoadData(monthly_totals(np.random.default_rng(i)), "claims", time="month")
        found = MeasureChange(data, "2023-01-01", {"side": "new"}, objective="tweedie")
        held.append(found.low <= 0 <= found.high)
    assert 0.90 <= np.mean(held) <= 0.99


def test_says_how_to_measure_a_number_of_rows():
    sales = claims(0.0, rows=2000).select("State", "start_date", Sales=pl.lit(1))
    data = LoadData(sales, "Sales", time="start_date")
    with pytest.raises(ValueError, match="count them first: one row for each month"):
        MeasureChange(data, CHANGE, affected={"State": "QLD"})
