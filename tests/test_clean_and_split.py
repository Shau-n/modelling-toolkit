import datetime as dt

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CleanData, LoadData, SplitData


def test_clean(policies):
    clean = CleanData(LoadData(policies, "ClaimNb"))
    frame = clean.frame
    assert clean.roles.excluded["Country"].kind == "constant"
    assert frame["Region"].dtype == pl.Categorical
    assert frame["DrivAge"].dtype == pl.Int32
    assert frame["Density__missing"].to_list() == policies["Density"].is_null().to_list()
    assert "Density__missing" in clean.features
    assert frame["Density"].null_count() == policies["Density"].null_count(), "nothing is imputed"
    assert not [name for name in frame.columns if name.startswith("SettledDays__")]


def test_clean_drops_unusable_rows_and_says_so():
    frame = pl.DataFrame(
        {"y": [1.0, None, 3.0, 4.0], "exposure": [1.0, 1.0, 0.0, 0.5], "x": [1.0, 2.0, 3.0, np.inf]}
    )
    clean = CleanData(LoadData(frame, "y"))
    assert clean.frame["y"].to_list() == [1.0, 4.0]
    assert clean.frame["x"].to_list() == [1.0, None]
    assert sum(note.startswith("Dropped 1 rows") for note in clean.notes) == 2


def parts_of(data, **options):
    return [part.frame for part in SplitData(CleanData(data), **options)]


def test_random_split_is_complete_balanced_and_reproducible(policies):
    data = LoadData(policies, "ClaimNb")
    parts = parts_of(data)
    ids = [set(part["IDpol"]) for part in parts]
    assert set.union(*ids) == set(policies["IDpol"])
    assert sum(map(len, ids)) == len(policies)
    assert [len(part) for part in parts] == pytest.approx([2400, 800, 800], abs=5)
    rates = [(part["ClaimNb"] > 0).mean() for part in parts]
    assert max(rates) - min(rates) < 0.003
    assert all(a.equals(b) for a, b in zip(parts, parts_of(data, force=True), strict=True))
    assert not parts[0].equals(parts_of(data, seed=7)[0])


def test_random_split_does_not_follow_row_order(policies):
    ordered = policies.with_columns(position=pl.int_range(pl.len()).cast(pl.Float64))
    parts = parts_of(LoadData(ordered, "ClaimNb"))
    means = [part["position"].mean() for part in parts]
    assert means == pytest.approx([2000] * 3, abs=150)


def test_time_split_is_ordered_and_never_splits_a_period():
    rng = np.random.default_rng(0)
    frame = pl.DataFrame(
        {"accident_year": rng.integers(2015, 2025, 5000), "y": rng.normal(size=5000)}
    )
    train, test, holdout = parts_of(LoadData(frame, "y"))
    assert train["accident_year"].max() < test["accident_year"].min()
    assert test["accident_year"].max() < holdout["accident_year"].min()
    assert len(train) / 5000 == pytest.approx(0.6, abs=0.06)


def test_time_split_with_three_uneven_periods_fills_every_part():
    frame = pl.DataFrame({"year": [2020] * 90 + [2021] * 5 + [2022] * 5, "x": [1.5, 2.5] * 50})
    assert [len(part) for part in parts_of(LoadData(frame))] == [90, 5, 5]


def test_rows_without_a_time_go_to_training():
    days = [None if i % 10 == 0 else dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(200)]
    train, test, holdout = parts_of(LoadData(pl.DataFrame({"loss_date": days})))
    assert train["loss_date"].null_count() == 20
    assert test["loss_date"].null_count() == holdout["loss_date"].null_count() == 0


@pytest.fixture
def renewals():
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {"policy_id": rng.integers(0, 2000, 5000), "x": rng.normal(size=5000),
         "y": rng.normal(size=5000)}
    )  # fmt: skip


def test_repeated_identifier_stays_together(renewals):
    data = LoadData(renewals, "y")
    assert data.roles.group == "policy_id"
    parts = parts_of(data)
    ids = [set(part["policy_id"]) for part in parts]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(parts[0]) / 5000 == pytest.approx(0.6, abs=0.05)


def test_group_membership_survives_new_rows(renewals):
    before = parts_of(LoadData(renewals.head(4000), "y"))
    after = parts_of(LoadData(renewals, "y"))
    for old, new in zip(before, after, strict=True):
        assert set(old["policy_id"]) <= set(new["policy_id"])


def test_missing_identifiers_are_not_one_group(renewals):
    gaps = renewals.with_columns(
        policy_id=pl.when(pl.int_range(pl.len()) % 2 == 0).then("policy_id")
    )
    parts = parts_of(LoadData(gaps, "y", group="policy_id"))
    assert all(part["policy_id"].null_count() > 100 for part in parts)


def test_invalid_requests(policies):
    clean = CleanData(LoadData(policies, "ClaimNb"))
    with pytest.raises(ValueError, match="no time column"):
        SplitData(clean, method="time")
    with pytest.raises(ValueError, match="less than 1"):
        SplitData(clean, test=0.6, holdout=0.4)


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ([1, 0, 2, 1], "Dropped 1 rows with no positive exposure, which held 50.00% of all y (2)."),
        ([0, 0, 1, 1], "Dropped 1 rows with no positive exposure, which held 50.00% of all y (1)."),
        ([1, 1, 0, 3], "Dropped 1 rows with no positive exposure."),  # nothing lost
        ([1, 1, 2, 2], "Dropped 1 rows with no positive exposure."),  # class codes
        ([-1, 0, 2, 5], "Dropped 1 rows with no positive exposure."),  # a total could mislead
        (["a", "b", "a", "b"], "Dropped 1 rows with no positive exposure."),
    ],
)
def test_dropped_rows_report_what_they_held(target, expected):
    frame = pl.DataFrame({"y": target, "exposure": [1.0, 0.5, 0.0, 1.0], "x": [1, 2, 3, 4]})
    assert expected in CleanData(LoadData(frame, "y")).notes
