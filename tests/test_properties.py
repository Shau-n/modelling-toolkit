"""Rules that must hold for any table, checked on generated ones."""

from datetime import date

import polars as pl
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from modelling_toolkit import CleanData, LoadData, SplitData

# The cache folder is shared between examples on purpose: entries must never be mixed up.
check = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


@st.composite
def tables(draw):
    """A small table with gaps, odd text and repeated policies, and a row number to follow."""
    rows = draw(st.integers(30, 80))

    def column(values):
        return draw(st.lists(values, min_size=rows, max_size=rows))

    return pl.DataFrame(
        {
            "row": pl.Series(range(rows), dtype=pl.Int64),
            "claims": pl.Series(column(st.none() | st.integers(0, 3)), dtype=pl.Int64),
            "policy": pl.Series(column(st.none() | st.integers(1, 25)), dtype=pl.Int64),
            "start": pl.Series(
                column(st.none() | st.dates(date(2020, 1, 1), date(2020, 3, 1))), dtype=pl.Date
            ),
            "amount": pl.Series(
                column(st.none() | st.floats(width=32)), dtype=pl.Float64, strict=False
            ),
            "text": pl.Series(column(st.none() | st.text(max_size=4)), dtype=pl.String),
        }
    )


def pipeline(table, method, seed, *, force=False):
    """Run every stage, or return None if there is too little usable data to split."""
    try:
        loaded = LoadData(table, "claims", exposure=None, time="start", group="policy", force=force)
        clean = CleanData(loaded, force=force)
        parts = SplitData(clean, method=method, seed=seed, force=force)
        for result in (clean, *parts):
            _ = result.frame  # frames load lazily, so read them before a later run can rewrite them
        return clean, parts
    except ValueError as error:
        if "No usable rows" in str(error) or "too little data" in str(error):
            return None
        if "distinct values" in str(error):
            return None
        raise


methods = st.sampled_from(["time", "group", "random"])
seeds = st.integers(0, 5)


@check
@given(tables(), methods, seeds, seeds)
def test_cached_result_equals_a_forced_rebuild(table, method, seed, earlier_seed):
    pipeline(table, method, earlier_seed)  # must not be mistaken for the run below
    if (first := pipeline(table, method, seed)) is None:
        return
    cached, rebuilt = pipeline(table, method, seed), pipeline(table, method, seed, force=True)
    for result in (cached, rebuilt):
        for old, new in zip((first[0], *first[1]), (result[0], *result[1]), strict=True):
            assert new.frame.equals(old.frame)
            assert new.frame.schema == old.frame.schema
            assert new.roles == old.roles


@check
@given(tables(), methods, seeds)
def test_every_usable_row_lands_in_exactly_one_part(table, method, seed):
    if (result := pipeline(table, method, seed)) is None:
        return
    parts = [part.frame["row"].to_list() for part in result[1]]
    usable = table.filter(pl.col("claims").is_not_null())["row"].to_list()
    assert sorted(row for part in parts for row in part) == usable


@check
@given(tables(), seeds)
def test_time_split_never_trains_on_the_future(table, seed):
    if (result := pipeline(table, "time", seed)) is None:
        return
    train, test, holdout = (part.frame["start"].drop_nulls() for part in result[1])
    assert train.max() < test.min()
    assert test.max() < holdout.min()


@check
@given(tables(), seeds)
def test_group_split_keeps_each_policy_together(table, seed):
    if (result := pipeline(table, "group", seed)) is None:
        return
    train, test, holdout = (set(part.frame["policy"].drop_nulls()) for part in result[1])
    assert not (train & test or train & holdout or test & holdout)
