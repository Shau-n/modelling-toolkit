from datetime import date

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CleanData, MakeExposure, SplitData
from modelling_toolkit.data.exposure import reported_by

POLICIES = pl.DataFrame({
    "id": [1, 2, 3], "region": ["n", "s", "n"],
    "start": [date(2023, 2, 15), date(2024, 1, 1), date(2024, 5, 1)],
    "end": [date(2024, 2, 15), None, date(2025, 5, 1)],
})  # fmt: skip
CLAIMS = pl.DataFrame({
    "id": [1, 1, 2, 9, 3, 1],
    "hurt": [date(2023, 2, 15), date(2024, 2, 15), date(2024, 4, 1), date(2024, 4, 1),
             date(2024, 8, 1), date(2025, 1, 1)],
})  # fmt: skip
OPTIONS = {"start": "start", "end": "end", "as_at": "2024-06-30"}


def made(**options):
    return MakeExposure(POLICIES, claims=CLAIMS, event="hurt", subject="id", **OPTIONS, **options)


def test_time_is_cut_at_each_period_and_adds_up():
    data = made(every="quarter")
    rows = data.frame.filter(pl.col("id") == 1).sort("period")
    assert rows["period"].to_list() == [
        date(2023, 1, 1), date(2023, 4, 1), date(2023, 7, 1), date(2023, 10, 1), date(2024, 1, 1)
    ]  # fmt: skip
    assert rows["exposure"].sum() == pytest.approx(365 / 365.25)
    # Cover on the day that the data was taken counts
    third = data.frame.filter(pl.col("id") == 3)
    assert third["exposure"].sum() == pytest.approx(61 / 365.25)
    assert data.roles.target == "events" and data.roles.time == "period"
    assert data.roles.exposure == "exposure" and data.roles.group == "id"


def test_each_event_counts_once_in_the_period_with_its_date():
    data = made(every="quarter")
    found = data.frame.filter(pl.col("events") > 0).select("id", "period", "events").sort("period")
    assert found.rows() == [
        (1, date(2023, 1, 1), 1),  # on the first day
        (1, date(2024, 1, 1), 1),  # on the day that cover stopped
        (2, date(2024, 4, 1), 1),  # on the first day of a period
    ]
    notes = " ".join(data.notes)
    assert "1 claims have a id" in notes  # policy 9 is unknown
    assert "2 events after 2024-06-30" in notes


def test_groups_and_time_since_the_start():
    alone = made(elapsed="year")
    grouped = made(elapsed="year", by=["region"], most_elapsed=1)
    assert grouped.columns == ["period", "region", "elapsed", "exposure", "events"]
    assert grouped.frame["exposure"].sum() == pytest.approx(alone.frame["exposure"].sum())
    assert grouped.frame["events"].sum() == alone.frame["events"].sum() == 3
    assert grouped.roles.group is None

    months = made(every=None, elapsed="month")
    assert months.frame.filter(pl.col("id") == 1)["elapsed"].to_list() == list(range(12))
    assert months.roles.time is None


def test_a_renewal_takes_the_event_on_the_day_that_two_rows_share():
    policies = pl.DataFrame({
        "id": [1, 1], "start": [date(2023, 1, 1), date(2024, 1, 1)],
        "end": [date(2024, 1, 1), date(2025, 1, 1)], "year": [1, 2],
    })  # fmt: skip
    claims = pl.DataFrame({"id": [1], "hurt": [date(2024, 1, 1)]})
    data = MakeExposure(policies, claims=claims, event="hurt", subject="id", **OPTIONS)
    assert data.frame.filter(pl.col("events") > 0)["year"].to_list() == [2]
    assert data.frame["events"].sum() == 1


def test_the_event_can_be_a_column_of_the_same_table():
    loans = pl.DataFrame({
        "start": [date(2023, 1, 1)] * 2, "end": [date(2024, 1, 1), None],
        "failed": [date(2024, 1, 1), None],
    })  # fmt: skip
    data = MakeExposure(loans, event="failed", every="year", **OPTIONS)
    assert data.frame["events"].to_list() == [1, 0, 0]
    late = MakeExposure(loans, event="failed", every="year", observed_from="2024-01-01", **OPTIONS)
    assert late.frame["events"].to_list() == [0]


def test_leap_days_and_month_ends_lose_no_time():
    start = [date(2020, 2, 29), date(2021, 1, 31), date(2020, 12, 31)]
    loans = pl.DataFrame({"start": start, "end": [date(2024, 3, 1)] * 3, "failed": [None] * 3},
                         schema_overrides={"failed": pl.Date})  # fmt: skip
    for elapsed in ("month", "year"):
        data = MakeExposure(loans, event="failed", every="month", elapsed=elapsed, **OPTIONS)
        days = sum((date(2024, 3, 1) - each).days for each in start)
        assert data.frame["exposure"].sum() * 365.25 == pytest.approx(days)


def simulated(seed, policies=20_000):
    rng = np.random.default_rng(seed)
    day = np.timedelta64(1, "D")
    start = np.datetime64("2020-01-01") + rng.integers(0, 1900, policies) * day
    owner = np.repeat(np.arange(policies), rng.poisson(0.2, policies))
    hurt = start[owner] + rng.integers(0, 365, len(owner)) * day
    told = hurt + np.floor(rng.gamma(0.8, 150, len(owner))).astype(int) * day
    cover = pl.DataFrame({"id": np.arange(policies), "start": start, "end": start + 365 * day})
    return cover, pl.DataFrame({"id": owner, "hurt": hurt, "told": told})


def test_recent_exposure_is_reduced_for_claims_not_yet_reported():
    as_at = date(2024, 12, 31)
    last = []
    for seed in range(6):
        policies, claims = simulated(seed)
        claims = claims.filter(pl.col("told") <= as_at)
        options = {"start": "start", "end": "end", "claims": claims, "event": "hurt",
                   "subject": "id", "as_at": as_at, "every": "quarter", "by": []}  # fmt: skip
        for extra in ({}, {"reported": "told"}):
            rows = MakeExposure(policies, **options, **extra).frame.sort("period")
            last.append((rows["events"] / rows["exposure"])[-1] / (0.2 * 365.25 / 365))
    plain, allowed = np.mean(last[::2]), np.mean(last[1::2])
    assert plain < 0.45
    assert allowed == pytest.approx(1, abs=0.1)
    note = next(
        n for n in MakeExposure(policies, **options, reported="told").notes if "Recent" in n
    )
    assert "from 2024-10-01" in note


def test_the_share_reported_matches_the_chain_ladder():
    # Three days of events: 10 reported at once and 5 a day later, where there was room to see it
    delay = np.array([0] * 30 + [1] * 10)
    room = np.array([0] * 10 + [1] * 10 + [2] * 10 + [1] * 5 + [2] * 5)
    share = reported_by(delay, room)
    assert share.tolist() == pytest.approx([1 - 10 / 30, 1])


def test_it_can_be_split_and_modelled():
    train, test, _ = SplitData(CleanData(made(every="month")))
    assert train.frame["period"].max() < test.frame["period"].min()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"every": "day"}, "every must be one of"),
        ({"every": None}, "every= or elapsed="),
        ({"most_elapsed": 3}, "elapsed="),
        ({"by": ["Region"]}, "Did you mean 'region'"),
        ({"reported": "region"}, "Not in the data"),
        ({"observed_from": "2025-01-01"}, "No rows have cover"),
    ],
)
def test_mistakes(options, message):
    with pytest.raises(ValueError, match=message):
        made(**options)


def test_mistakes_with_events():
    with pytest.raises(ValueError, match="event="):
        MakeExposure(POLICIES, **OPTIONS)
    with pytest.raises(ValueError, match="subject="):
        MakeExposure(POLICIES, claims=CLAIMS, event="hurt", **OPTIONS)
    with pytest.raises(ValueError, match="should hold dates"):
        MakeExposure(POLICIES, event="region", **OPTIONS)
    with pytest.raises(ValueError, match="too few to tell"):
        told = CLAIMS.with_columns(told="hurt")
        MakeExposure(POLICIES, claims=told, event="hurt", reported="told", subject="id", **OPTIONS)
    with pytest.raises(ValueError, match="Rename them"):
        MakeExposure(POLICIES.with_columns(events=1), event="end", **OPTIONS)
