"""Tests of whether the chances depend on more than the present state, and whether past moves agree
with the chain.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy.stats import poisson

from modelling_toolkit.data.clean import as_text
from modelling_toolkit.markov.estimate import (
    Rows,
    chance_of,
    compare_groups,
    count,
    cut_at,
    fit_counts,
)
from modelling_toolkit.markov.matrices import Steps
from modelling_toolkit.markov.transitions import Transitions, lasting

if TYPE_CHECKING:
    from modelling_toolkit.markov.fit import MarkovChain

_PARTS = 4  # to split a time into
_SURE = 0.001  # p-value, below which a check is mentioned
_LARGE = 1.25  # times as likely, or as unlikely, to be worth mentioning
_ENOUGH = 20  # moves expected in a part, before it is named as the one that differs
_STEPS, _MOST_PERIODS = 12, 24  # of time, to compare the past at
_FEWEST = 30  # subjects still watched, to compare the past
_VISIT_GROUPS = 8
_MOST_GROUPS = 12  # of a column's values, before numbers are cut into quarters

ELAPSED, CALENDAR, STAYED, PREVIOUS = (
    "time since the origin", "calendar time", "time in the state", "the state before",
)  # fmt: skip
_SCHEMA = {
    "depends_on": pl.String, "p_value": pl.Float64, "from": pl.String, "to": pl.String,
    "where": pl.String, "there": pl.Float64, "overall": pl.Float64,
}  # fmt: skip


def check_assumptions(chain: MarkovChain) -> pl.DataFrame:
    """One row for each thing that the chances should not depend on."""
    data = chain.transitions
    if data.observed == "visits":
        return _check_visits(chain)
    clocks = {ELAPSED: "_start", STAYED: "_stayed", CALENDAR: "_calendar"}
    found = []
    for name, column in clocks.items():
        clock = data.rows[column]
        # With exact times, a clock runs on within each row.
        if clock.null_count() or (data.observed == "periods" and clock.n_unique() < 2):
            continue
        # A split state already holds how long it has lasted.
        if name == STAYED and data.split:
            continue
        found.append(_check_clock(chain, name, clock.to_numpy()))
    before = data.rows["_previous"]
    known = before.is_not_null().to_numpy()
    if known.sum() > _ENOUGH:
        groups, names = _codes(before.filter(before.is_not_null()))
        rows = _by_band(chain, data.arrays().pick(known))
        found.append(_check_groups(chain, PREVIOUS, rows, groups, [f"from {n}" for n in names]))
    return pl.DataFrame([row for row in found if row is not None], schema=_SCHEMA)


def check_column(chain: MarkovChain, column: str) -> pl.DataFrame:
    """Each move's chance or rate for each group of a column, with one p-value for all of it."""
    data = chain.transitions
    if data.observed == "visits":
        raise ValueError("check_by() is not for visits. Fit each group on its own and compare.")
    values = data.rows[column]
    if values.dtype.is_numeric() and values.n_unique() > _MOST_GROUPS:
        edges = values.drop_nulls().unique_counts()  # only to fail early on an empty column
        if not len(edges):
            raise ValueError(f"{column} has no values.")
        cuts = np.unique(np.quantile(values.drop_nulls().to_numpy(), [0.25, 0.5, 0.75]))
        numbers = values.cast(pl.Float64).to_numpy()
        ends = [values.min(), *cuts, values.max()]
        place = np.searchsorted(cuts, numbers, side="left")
        names = [f"{a:g} to {b:g}" for a, b in zip(ends[:-1], ends[1:], strict=True)]
        place = np.where(np.isnan(numbers), len(names), place)
        names = [*names, "(missing)"]
    else:
        place, names = _codes(as_text(values).fill_null("(missing)"))
    rows = _by_band(chain, data.arrays())
    timed = data.observed == "changes"
    moves, at_risk = _count_groups(rows, place, len(names), timed)
    gain, free = compare_groups(moves, at_risk, timed)
    size = len(chain.states)
    bands = len(chain.steps.cuts) + 1
    moves = moves.reshape(len(names), bands, size, -1).sum(axis=1)[..., :size]
    at_risk = at_risk.reshape(len(names), bands, size).sum(axis=1)
    p_value, found = chance_of(gain, free), []
    for i, j in np.argwhere(moves.sum(axis=0) > 0):
        for group, name in enumerate(names):
            if at_risk[group, i] > 0:
                found.append({
                    column: name, "from": chain.states[i], "to": chain.states[j],
                    "moves": moves[group, i, j], "at_risk": at_risk[group, i],
                    chain.measure: moves[group, i, j] / at_risk[group, i], "p_value": p_value,
                })  # fmt: skip
    return pl.DataFrame(found, schema_overrides={"p_value": pl.Float64})


def describe_checks(
    checks: pl.DataFrame, data: Transitions, settled: Sequence[str] = ()
) -> list[str]:
    """What to say about differences that are both sure and large enough to matter.

    ``settled`` names those that the chain already allows for.
    """
    fixes = {
        ELAPSED: "Pass changes_at= with the times at which they change.",
        CALENDAR: "Think about which years the future will be like. look_back(1) shows how "
        "the latest ones compare.",
        STAYED: "Pass split= to MakeTransitions, such as split={{\"{state}\": 3}}."
        if data.observed == "periods" else "A survival model of lifetimes() can use it.",
        PREVIOUS: "Name states that say where someone came from, such as \"{state} again\".",
    }  # fmt: skip
    notes = []
    for row in checks.iter_rows(named=True):
        if row["depends_on"] in settled or not row["overall"]:
            continue
        if row["p_value"] is None or row["p_value"] >= _SURE:
            continue
        ratio = row["there"] / row["overall"]
        if 1 / _LARGE < ratio < _LARGE:
            continue
        notes.append(
            f"Chances depend on {row['depends_on']}: {row['from']} to {row['to']} is "
            f"{row['there']:.3g} {row['where']}, and {row['overall']:.3g} overall. "
            + fixes[row["depends_on"]].format(state=row["from"])
        )
    return notes


# --- Counting by group ----------------------------------------------------------------------------


def _by_band(chain: MarkovChain, rows: Rows) -> Rows:
    """The same rows, with a state for each band of time, so that each is compared within bands.

    ``subject`` becomes the row that each piece came from.
    """
    whole = np.arange(len(rows.first))
    rows = Rows(rows.first, rows.then, rows.start, rows.stop, rows.weight, whole, rows.size)
    cuts = chain.steps.cuts
    if not cuts:
        return rows
    if chain.steps.rates:
        rows = cut_at(rows, cuts)
    band = np.searchsorted(cuts, rows.start + 1e-9, side="right")
    first = band * rows.size + rows.first
    size = rows.size * (len(cuts) + 1)
    return Rows(first, rows.then, rows.start, rows.stop, rows.weight, rows.subject, size)


def _count_groups(
    rows: Rows, groups: np.ndarray, number: int, timed: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Moves and time at risk by group, for a group given for each original row."""
    placed = Rows(rows.first, rows.then, groups[rows.subject].astype(float),
                  groups[rows.subject] + rows.stop - rows.start, rows.weight, None,
                  rows.size)  # fmt: skip
    if not timed:
        return count(placed, tuple(range(1, number)), timed=False)
    size = rows.size
    state = groups[rows.subject] * size + rows.first
    known = rows.then >= 0
    moves = np.bincount(state[known] * size + rows.then[known], rows.weight[known],
                        minlength=number * size * size).reshape(number, size, size)  # fmt: skip
    risk = np.bincount(state, rows.weight * (rows.stop - rows.start), minlength=number * size)
    return moves, risk.reshape(number, size)


def _check_clock(chain: MarkovChain, name: str, clock: np.ndarray) -> dict | None:
    """Split time into about four parts with as many moves in each."""
    data = chain.transitions
    timed = data.observed == "changes"
    original = data.arrays()
    rows = _by_band(chain, original)
    moved = rows.then != rows.first % original.size
    start = clock[rows.subject] + rows.start - original.start[rows.subject]
    spent = rows.stop - rows.start
    at = (start + spent if timed else start)[moved & (rows.then >= 0)]
    if not len(at):
        return None
    cuts = np.unique(np.quantile(at, np.arange(1, _PARTS) / _PARTS, method="higher"))
    if cuts[-1] <= start.min() and (later := start[start > start.min()]).size:
        cuts = np.array([later.min()])  # most moves come at once
    if timed:
        cuts = cuts[(cuts > start.min()) & (cuts < (start + spent).max())]
    else:
        cuts = cuts[cuts > start.min()]
    if not len(cuts):
        return None
    shifted = Rows(rows.first, rows.then, start, start + spent, rows.weight, None, rows.size)
    if timed:
        shifted = cut_at(shifted, tuple(cuts))
    moves, at_risk = count(shifted, tuple(cuts), timed)
    from_zero = name != CALENDAR
    return _name_worst(chain, name, moves, at_risk, _name_parts(cuts, chain, from_zero))


def _name_parts(cuts: np.ndarray, chain: MarkovChain, from_zero: bool) -> list[str]:
    if not from_zero:
        shown = [_name_moment(cut, chain.transitions) for cut in cuts]
        between = [f"from {a} to {b}" for a, b in zip(shown[:-1], shown[1:], strict=True)]
        return [f"before {shown[0]}", *between, f"from {shown[-1]}"]
    shown = [f"{cut:.3g}" for cut in cuts]
    long = [lasting(cut, chain.unit) for cut in cuts]
    between = [f"from {a} to {b}" for a, b in zip(shown[:-1], long[1:], strict=True)]
    return [f"before {long[0]}", *between, f"from {long[-1]}"]


def _name_moment(time: float, data: Transitions) -> str:
    """A calendar time as a year and month. Dates are counted from 1970, and periods from year 0."""
    unit = data.unit
    if data.observed == "periods" and unit in ("month", "quarter", "half", "year"):
        year = time / {"month": 12, "quarter": 4, "half": 2, "year": 1}[unit]
    elif data.rows["_calendar"].min() >= 1900 and unit in ("year", "period"):
        year = time  # years that came as numbers
    else:
        year = 1970 + time * {"day": 1, "week": 7, "month": 30.4375, "quarter": 91.3125,
                              "half": 182.625}.get(unit, 365.25) / 365.25  # fmt: skip
    month = int(np.floor((year % 1) * 12 + 1e-6))
    return f"{int(year)}" if month == 0 else f"{int(year)}-{month + 1:02}"


def _check_groups(
    chain: MarkovChain, name: str, rows: Rows, groups: np.ndarray, names: list[str]
) -> dict | None:
    timed = chain.transitions.observed == "changes"
    moves, at_risk = _count_groups(rows, groups, len(names), timed)
    return _name_worst(chain, name, moves, at_risk, names)


def _name_worst(
    chain: MarkovChain, name: str, moves: np.ndarray, at_risk: np.ndarray, names: list[str]
) -> dict | None:
    """The p-value, and the move and part that differ most from the rest."""
    gain, free = compare_groups(moves, at_risk, chain.transitions.observed == "changes")
    if free <= 0:
        return None
    size = len(chain.states)
    whole, risk = moves.sum(axis=0), at_risk.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        overall = np.where(risk[:, None] > 0, whole / risk[:, None], 0)
        expected = overall * at_risk[..., None]
        there = np.where(at_risk[..., None] > 0, moves / at_risk[..., None], 0)
        gap = np.where(expected >= _ENOUGH, np.abs(moves - expected) / np.sqrt(expected), 0)
    stays = np.arange(moves.shape[1])
    gap[:, stays, stays % size] = 0
    group, first, then = np.unravel_index(int(gap.argmax()), gap.shape)
    named = bool(gap.max() > 0)
    return {
        "depends_on": name, "p_value": chance_of(gain, free),
        "from": chain.states[first % size] if named else None,
        "to": chain.states[then] if named else None, "where": names[group] if named else None,
        "there": float(there[group, first, then]) if named else None,
        "overall": float(overall[first, then]) if named else None,
    }  # fmt: skip


def _codes(column: pl.Series) -> tuple[np.ndarray, list[str]]:
    names = sorted(column.unique())
    codes = column.replace_strict({n: i for i, n in enumerate(names)}, return_dtype=pl.Int64)
    return codes.to_numpy(), names


def _check_visits(chain: MarkovChain) -> pl.DataFrame:
    """For visits, only the time since the origin, by fitting an early and a late set of rates."""
    data = chain.transitions
    if chain.steps.cuts:
        return pl.DataFrame(schema=_SCHEMA)
    middle = float(np.median(data.rows["_stop"].to_numpy()))
    if not data.rows["_start"].min() < middle < data.rows["_stop"].max():
        return pl.DataFrame(schema=_SCHEMA)
    split = chain.refit(data, cuts=(middle,))
    gain, free = 2 * (split.likelihood - chain.fit.likelihood), split.free - chain.fit.free
    values = np.where(np.eye(chain.steps.size, dtype=bool), 0, split.steps.values)
    overall = np.where(np.eye(chain.steps.size, dtype=bool), 0, chain.steps.last)
    gap = np.abs(values - overall) * np.sqrt(split.at_risk[..., None]) / np.sqrt(
        np.maximum(overall, 1e-9))  # fmt: skip
    band, first, then = np.unravel_index(int(np.where(overall > 0, gap, 0).argmax()), gap.shape)
    where = f"{'before' if band == 0 else 'from'} {lasting(middle, data.unit)}"
    return pl.DataFrame([{
        "depends_on": ELAPSED, "p_value": chance_of(max(gain, 0), free),
        "from": chain.states[first], "to": chain.states[then], "where": where,
        "there": float(values[band, first, then]), "overall": float(overall[first, then]),
    }], schema=_SCHEMA)  # fmt: skip


# --- The past against the chain -------------------------------------------------------------------


def compare_past(chain: MarkovChain, state: str | None = None, at: float = 0) -> pl.DataFrame:
    if chain.transitions.observed != "visits":
        return _compare_shares(chain, state, at)
    if state is not None:
        raise ValueError("Visits are compared with the visit before, so they take no state.")
    return _compare_visits(chain)


def _compare_shares(chain: MarkovChain, state: str | None, at: float) -> pl.DataFrame:
    """The share in each state, worked out from moves at each time (the Aalen-Johansen estimate).

    It holds whether or not the data is a Markov chain, if those who stop being watched are like the
    rest. Both sides start from the same mix of states. With ``state``, only those who were in it at
    a time are followed, from then on (landmarking), which the chain gets wrong if how long they had
    been there matters.
    """
    data = chain.transitions
    rows = data.arrays()
    if rows.subject is None:
        raise ValueError("Finished counts do not say what happened over time.")
    timed = data.observed == "changes"
    if state is not None:
        rows = _follow(chain, rows, state, at)
    # As far as enough subjects can still be seen
    ends = np.sort(rows.stop)[::-1]
    furthest = float(ends[min(_FEWEST, len(ends)) - 1])
    if timed:
        times = np.linspace(at, max(furthest, at), _STEPS + 1)
    else:
        step = max(1, int(np.ceil((furthest - at) / _MOST_PERIODS)))
        times = np.arange(at, furthest + 1e-9, step)
    if len(times) < 2 or furthest <= at:
        raise ValueError("No row was observed for long enough to compare.")
    kept = rows.pick(rows.start < times[-1])
    cuts = tuple(times[1:-1]) if timed else tuple(np.arange(at + 1, times[-1]))
    rng = np.random.default_rng(chain.options.seed)
    actual = fit_counts(kept, cuts, timed, draws=min(chain.options.simulations, 400), rng=rng)
    early = rows.start <= max(at, float(rows.start.min())) + 1e-9
    mix = np.bincount(rows.first[early], rows.weight[early], minlength=rows.size)
    if not mix.sum():
        raise ValueError("Nobody was seen at the start.")
    mix = mix / mix.sum()

    def shares(steps: Steps) -> np.ndarray:
        now = np.broadcast_to(mix, (*steps.last.shape[:-2], 1, steps.size))
        found = [now]
        for a, b in zip(times[:-1], times[1:], strict=True):
            now = now @ steps.between(a, b)
            found.append(now)
        return np.stack(found)[..., 0, :]

    seen, expected = shares(actual.steps), shares(chain.steps)
    columns = {
        "elapsed": np.repeat(times, rows.size), "state": chain.states * len(times),
        "actual": seen.ravel(), "expected": expected.ravel(),
    }  # fmt: skip
    if actual.draws is not None:
        low, high = np.percentile(shares(actual.draws), [2.5, 97.5], axis=1)
        columns |= {"low_95": low.ravel(), "high_95": high.ravel()}
    return pl.DataFrame(columns)


def _follow(chain: MarkovChain, rows: Rows, state: str, at: float) -> Rows:
    """What happened next to those who were in a state at one time."""
    there = np.isin(rows.first, chain._match(state)) & (rows.start <= at) & (rows.stop > at)
    if there.sum() < _FEWEST:
        raise ValueError(
            f"Only {there.sum():,} were in {state} at {lasting(at, chain.unit)}, which is too few "
            f"to compare. It takes {_FEWEST}."
        )
    kept = rows.pick(np.isin(rows.subject, rows.subject[there]) & (rows.stop > at))
    return Rows(kept.first, kept.then, np.maximum(kept.start, at), kept.stop, kept.weight,
                kept.subject, kept.size)  # fmt: skip


def _compare_visits(chain: MarkovChain) -> pl.DataFrame:
    """The state found at each visit, against what the one before made likely.

    Visits are grouped by the time of the one before, because that does not depend on what was
    found. Someone who reached an exact ending did so before the next visit was due, so the usual
    gap between visits is used instead of theirs.
    """
    data = chain.transitions
    rows = data.arrays()
    exact = np.isin(rows.then, [data.states.index(name) for name in data.exact])
    edges = np.unique(np.quantile(rows.start, np.linspace(0, 1, _VISIT_GROUPS + 1)))
    group = np.searchsorted(edges, rows.start, side="right") - 1
    group = np.clip(group, 0, max(len(edges) - 2, 0))
    gap = rows.stop - rows.start
    for g in np.unique(group):
        usual = gap[(group == g) & ~exact]
        late = (group == g) & exact
        if len(usual):
            gap[late] = np.maximum(gap[late], np.median(usual))
    first = rows.start if chain.steps.cuts else np.zeros(len(gap))
    spans, place = np.unique(np.stack([first, gap], axis=1).round(3), axis=0, return_inverse=True)
    chance = np.zeros((len(gap), rows.size))
    for i, (start, length) in enumerate(spans):
        which = place.ravel() == i
        chance[which] = chain.steps.between(start, start + length)[rows.first[which]]
    found = []
    for g in np.unique(group):
        which = group == g
        number = which.sum()
        actual = np.bincount(rows.then[which], minlength=rows.size) / number
        expected = chance[which].mean(axis=0)
        # Where the actual share would be if the chain is right, put around the actual one
        half = 1.96 * np.sqrt((chance[which] * (1 - chance[which])).sum(axis=0)) / number
        for i, name in enumerate(chain.states):
            found.append({
                "elapsed": float(np.median(rows.start[which] + gap[which])), "state": name,
                "actual": actual[i], "expected": expected[i],
                "low_95": max(actual[i] - half[i], 0), "high_95": min(actual[i] + half[i], 1),
            })  # fmt: skip
    return pl.DataFrame(found)


def compare_latest(chain: MarkovChain, periods: float) -> pl.DataFrame:
    """Each move since some periods ago, against what the data before then would have expected."""
    data = chain.transitions
    if data.observed == "visits":
        raise ValueError("look_back() is not for visits. plot_past() compares each visit.")
    if periods <= 0:
        raise ValueError("periods must be more than 0.")
    earlier = data.before(periods)
    cuts = tuple(c for c in chain.steps.cuts if c < earlier.rows["_stop"].max())
    fit = chain.refit(earlier, cuts=cuts)
    finish = pl.col("_calendar") + pl.col("_stop") - pl.col("_start")
    end = data.rows.select(finish.max()).item() - periods
    latest = data.rows.filter(finish > end + 1e-9)
    if data.observed == "changes":  # only the time since then
        gone = pl.max_horizontal(pl.lit(end) - pl.col("_calendar"), pl.lit(0.0))
        latest = latest.with_columns(_start=pl.col("_start") + gone)
    timed = data.observed == "changes"
    rows = data.arrays(latest)
    if timed and cuts:
        rows = cut_at(rows, cuts)
    moves, at_risk = count(rows, cuts, timed)
    values, found = fit.steps.values, []
    here = np.eye(len(data.states), dtype=bool)
    values = np.where(here, 0, values)
    expected = values * at_risk[..., None]
    # Chance since then, and in the data before then
    unsure = 1 + at_risk / np.maximum(fit.at_risk, 1e-9)
    variance = expected if timed else expected * (1 - values)
    variance = (variance * unsure[..., None]).sum(axis=0)
    expected, actual = expected.sum(axis=0), np.where(here, 0, moves.sum(axis=0))
    for i, j in np.argwhere((expected > 0) | (actual > 0)):
        mean, spread = expected[i, j], np.sqrt(variance[i, j])
        low, high = max(mean - 1.96 * spread, 0), mean + 1.96 * spread
        if 0 < mean < _ENOUGH and 0.85 < spread**2 / mean < 1.5:  # too few for a normal range
            low, high = poisson.ppf([0.025, 0.975], mean)
        found.append({
            "from": data.states[i], "to": data.states[j], "actual": actual[i, j],
            "expected": mean, "ae": actual[i, j] / mean if mean > 0 else None,
            "low_95": low, "high_95": high,
        })  # fmt: skip
    return pl.DataFrame(found, schema_overrides={"ae": pl.Float64})
