import datetime as dt

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CleanData, CompareModels, LoadData, SplitData, settings
from modelling_toolkit.data.split import find_repeats
from modelling_toolkit.models.fit import validation_rows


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
    assert [len(part) for part in parts] == pytest.approx([2400, 800, 800], abs=10)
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


@pytest.fixture
def repeats():
    """2,000 risks with different features, of which 600 are recorded two to four times."""
    rng = np.random.default_rng(5)
    risks = pl.DataFrame(
        {"risk": np.arange(2000.0), "x": rng.normal(size=2000), "z": rng.choice(["a", "b"], 2000)}
    )
    times = np.ones(2000, dtype=int)
    times[:600] = rng.integers(2, 5, 600)
    frame = risks[np.repeat(np.arange(2000), times)].sample(fraction=1, shuffle=True, seed=1)
    return frame.with_columns(y=pl.Series(rng.poisson(0.05, len(frame))))


def test_rows_with_the_same_features_stay_together(repeats):
    data = LoadData(repeats, "y", exclude="risk")
    parts = SplitData(CleanData(data))
    risks = [set(part.frame["risk"]) for part in parts]
    assert not (risks[0] & risks[1] or risks[0] & risks[2] or risks[1] & risks[2])
    assert sum(map(len, risks)) == 2000
    sizes = [len(part) / len(repeats) for part in parts]
    assert sizes == pytest.approx([0.6, 0.2, 0.2], abs=0.02)
    claims = [(part.frame["y"] > 0).mean() for part in parts]
    assert max(claims) - min(claims) < 0.02

    train = parts[0]
    folds = CompareModels(train, ["glm"], folds=3).frame
    assert folds.with_columns(risk=train.frame["risk"]).group_by("risk").agg(
        pl.col("fold").n_unique())["fold"].max() == 1  # fmt: skip
    early = validation_rows(train, train.frame, 42)
    assert not set(train.frame["risk"].filter(early)) & set(train.frame["risk"].filter(~early))


def test_repeated_rows_are_split_up_on_request_or_with_broad_features(repeats, capsys, monkeypatch):
    monkeypatch.setattr(settings, "verbose", True)
    clean = CleanData(LoadData(repeats, "y", exclude="risk"))
    SplitData(clean)
    assert "same features as another row" in capsys.readouterr().out
    train, test, _ = SplitData(clean, method="random")
    assert set(train.frame["risk"]) & set(test.frame["risk"])
    assert "same features" not in capsys.readouterr().out
    assert find_repeats(repeats, ["z"]) is None, "many risks share a value of one broad feature"
    assert find_repeats(repeats.unique("risk"), ["x"]) is None, "nothing is repeated"
    few = pl.concat([repeats.unique("risk"), repeats.unique("risk")[:5]])
    assert find_repeats(few, ["x"]) is None, "10 rows in 2,005 are too few to matter"


def test_one_combination_on_many_rows_does_not_unbalance_the_split():
    x = [0.0] * 100 + [float(i) for i in range(1, 901)]
    assert find_repeats(pl.DataFrame({"x": x}), ["x"]) is None
    assert find_repeats(pl.DataFrame({"x": x[80:]}), ["x"]).tolist()[18:22] == [0, 0, 1, 2]


def policies_and_claims(rows=3000, dated=False):
    rng = np.random.default_rng(3)
    policies = pl.DataFrame({
        "policy_id": np.arange(rows), "x": rng.normal(size=rows), "claims": rng.poisson(0.3, rows),
    })  # fmt: skip
    if dated:
        start = np.datetime64("2020-01-01") + rng.integers(0, 1500, rows) * np.timedelta64(1, "D")
        policies = policies.with_columns(start=pl.Series(start))
    owners = policies.filter(pl.col("claims") > 0)
    owners = owners.select(pl.all().repeat_by("claims").explode())
    costs = owners.drop("claims").with_columns(
        cost=pl.Series(rng.gamma(2, 500, owners.height)), claim_id=pl.int_range(pl.len()) + 10**6
    )
    return policies, costs


@pytest.mark.parametrize("dated", [False, True])
def test_a_second_table_is_split_like_the_first(dated):
    policies, costs = policies_and_claims(dated=dated)
    first = SplitData(CleanData(LoadData(policies, "claims")), test=0.3)
    data = CleanData(LoadData(costs, "cost", group="policy_id"))
    second = SplitData(data, like=first[1])
    for one, other in zip(first, second, strict=True):
        assert other.n_rows and set(other.frame["policy_id"]) <= set(one.frame["policy_id"])
        assert other.stage == one.stage
    assert second[0].strongest is not None
    # A part that you changed still says how it was split, and so does a copy of a copy
    changed = first[0].with_frame(first[0].frame.with_columns(z=pl.lit(1)))
    for like in (changed, second[0]):
        again = SplitData(data, like=like)
        assert [part.n_rows for part in again] == [part.n_rows for part in second]


def test_rows_that_the_first_table_does_not_have():
    policies, costs = policies_and_claims()
    known = policies.filter(pl.col("policy_id") < 2000)
    train, _, _ = SplitData(CleanData(LoadData(known, "claims")))
    data = CleanData(LoadData(costs, "cost", group="policy_id"))
    parts = SplitData(data, like=train)
    ids = [set(part.frame["policy_id"]) for part in parts]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    new = [sum(i >= 2000 for i in part) for part in ids]
    assert new[0] > 2 * new[1] > 0


def test_tables_with_no_shared_number_are_cut_at_the_same_dates():
    policies, costs = policies_and_claims(dated=True)
    train, test, _ = SplitData(CleanData(LoadData(policies, "claims")))
    monthly = costs.group_by(month=pl.col("start").dt.truncate("1mo")).agg(pl.col("cost").sum())
    parts = SplitData(CleanData(LoadData(monthly, "cost", time="month")), like=train)
    assert parts[0].frame["month"].max() <= train.frame["start"].max()
    assert train.frame["start"].max() < parts[1].frame["month"].min()
    assert parts[1].frame["month"].max() <= test.frame["start"].max()


def test_mistakes_in_a_shared_split(policies):
    data = CleanData(LoadData(policies.drop("IDpol"), "ClaimNb"))
    train, _, _ = SplitData(data)
    with pytest.raises(ValueError, match="leave out test, seed"):
        SplitData(data, like=train, test=0.3, seed=2)
    with pytest.raises(ValueError, match="earlier split"):
        SplitData(data, like=data)
    with pytest.raises(ValueError, match="a column in both tables"):
        SplitData(data, like=train)


def shifting(change, rows=6000, seed=0):
    rng = np.random.default_rng(seed)
    late = np.arange(rows) >= rows * 0.6
    return pl.DataFrame({
        "when": np.datetime64("2020-01-01") + np.arange(rows) // 4 * np.timedelta64(1, "D"),
        "y": rng.poisson(1, rows), "rate": rng.normal(size=rows) + change * late,
        "region": np.where(late & (rng.random(rows) < change / 2), "new",
                           rng.choice([f"r{i}" for i in range(40)], rows)),
    })  # fmt: skip


def test_a_feature_that_shifts_between_periods_is_pointed_out():
    data = CleanData(LoadData(shifting(1.2), "y", time="when"))
    train, test, _ = SplitData(data)
    note = next(note for note in train.notes if note.startswith("Different in the test period"))
    assert "region (5" in note and "rate (4" in note
    assert not [note for note in test.notes if note.startswith("Different")]
    # Small sets with many groups never match exactly
    for seed in range(5):
        steady = CleanData(LoadData(shifting(0, rows=400, seed=seed), "y", time="when"))
        assert not [note for note in SplitData(steady)[0].notes if note.startswith("Different")]
    random = SplitData(data, method="random")[0]
    assert not [note for note in random.notes if note.startswith("Different")]
