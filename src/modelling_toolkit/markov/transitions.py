"""MakeTransitions: put records of states into moves between them, whatever their layout."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import fingerprint
from modelling_toolkit.core.checks import (
    did_you_mean,
    expect_columns,
    expect_dates,
    expect_one_of,
    read_date,
)
from modelling_toolkit.core.dataset import Dataset, Exclusion
from modelling_toolkit.core.settings import announce
from modelling_toolkit.data.clean import as_text, tidy_values
from modelling_toolkit.data.load import LoadData
from modelling_toolkit.data.source import Source, read_source
from modelling_toolkit.markov.estimate import Rows

KINDS = ("periods", "changes", "visits")
DAYS = {"day": 1, "week": 7, "month": 30.4375, "quarter": 91.3125, "half": 182.625, "year": 365.25}
_MONTHS = {"month": 1, "quarter": 3, "half": 6, "year": 12}
_USUAL_GAPS = {"day": (1, 1), "week": (7, 7), "month": (28, 31), "quarter": (89, 92),
               "half": (181, 184), "year": (365, 366)}  # days  # fmt: skip
_REGULAR = 0.9  # of gaps that are one period long, to take the data as one row for each period
_USUAL_YEARS = (1900, 2100)
_FEW = 30  # chances to leave, below which never leaving may be chance
_OWN = ("_subject", "_start", "_stop", "_state", "_next", "_weight", "_calendar", "_previous",
        "_stayed")  # fmt: skip
ONGOING = "ongoing"  # what ended a stay that had not ended
ELAPSED = "elapsed"  # the time since the start, as a feature

_SEEN = {
    "periods": "seen once every {unit}",
    "changes": "with the time of every change",
    "visits": "seen now and then, with changes in between",
}


def MakeTransitions(
    source: Source,
    *,
    state: str | Mapping[str, str],
    subject: str | None = None,
    time: str | None = None,
    stop: str | None = None,
    next: str | None = None,
    count: str | None = None,
    origin: str | None = None,
    observed: str = "auto",
    period: str | None = None,
    until: str | date | float | None = None,
    endings: Collection[str] | None = None,
    exact: Collection[str] | None = None,
    leaves: str | None = None,
    split: Mapping[str, int] | None = None,
    states: Sequence[str] | None = None,
    day_first: bool = True,
    name: str | None = None,
) -> Transitions:
    """Turn records of states, such as the status of a claim, into moves between them.

    It takes four layouts:

    * one row for each subject, with a column for the date it entered each state. Name them in
      ``state``, such as ``{"open": "Reported", "settled": "Settled"}``.
    * a log, with a row for each time that somebody's state was seen. Name ``subject``, ``time`` and
      ``state``.
    * stretches of time, with a start and an end on each row. Name ``stop`` too, and ``next`` if
      there is a column for the state that followed.
    * finished counts of moves. Name ``state``, ``next`` and ``count``, or only ``state`` if there
      is a column for each state moved to.

    Args:
        source: a file, a frame or a ``Dataset``.
        state: the column with the state. For a column of dates for each state, a dictionary from
            each state to its column, in the order that they happen. Empty means never entered.
        subject: the column that says who or what it is, such as a claim or policy number.
        time: when the state was seen, or began: dates, whole periods, or the time already elapsed,
            in units of ``period``.
        stop: when a stretch ended. Leave it empty if it had not.
        next: the state that followed. Leave it empty if none was seen.
        count: how many moves a row stands for, in finished counts.
        origin: the column with the date to measure time from, such as the accident date. The
            default is when each subject was first seen.
        observed: what the rows of a log are. By default it is judged from the gaps between them:

            * "periods": the state once in every period, such as each year end
            * "changes": a row for each change, at its exact time
            * "visits": the state at irregular times, which can change unseen in between
        period: "day", "week", "month", "quarter", "half" or "year". The length of a period, or the
            unit of time for rates. For a log of changes, ``observed="periods"`` with this turns it
            into the state at the end of each period.
        until: when watching stopped, as a date, a time or a column. It is for logs of changes, and
            stretches with no end. The default is the latest time in the data.
        endings: states that are never left. By default, those that nobody was seen to leave.
        exact: for visits, endings whose time is known exactly, such as death.
        leaves: for periods, a name for what happened to those who stop appearing before the last
            period, such as "lapsed". Without it, they are taken as no longer watched.
        split: for periods, states whose chances depend on how long they have lasted, and into how
            many to split each, such as ``{"open": 3}`` for the first, second and later periods.
        states: all of the states, in the order to show them.
        day_first: read 01/02/2024 as 1 February when a column's values allow both readings.
        name: a label for messages. The default is the file name.
    """
    expect_one_of("observed", observed, ("auto", *KINDS))
    if period is not None:
        expect_one_of("period", period, DAYS)
    notes: list[str] = []
    frame, label = read_source(source, day_first, notes, "moves")
    if isinstance(state, Mapping):
        layout = {"time": time, "stop": stop, "next": next, "count": count}
        if given := [option for option, value in layout.items() if value is not None]:
            raise ValueError(f"Leave out {', '.join(given)}, because state= names every date.")
        states = list(state) if states is None else states
        frame, subject = _from_dates(frame, state, subject, endings, notes)
        state, time = "state", "date"
        observed = "changes" if observed == "auto" else observed
    named = [state, subject, time, stop, next, count, origin]
    named += [until] if isinstance(until, str) and until in frame.columns else []
    expect_columns([column for column in named if column is not None], frame.columns)
    if clash := [column for column in frame.columns if column in _OWN]:
        raise ValueError(f"Rename {clash}: names that start with _ are used inside the toolkit.")
    options = _Options(
        state, subject, time, stop, next, count, origin, observed, period, until,
        endings, exact, leaves, dict(split or {}), states,
    )  # fmt: skip
    if subject is None and time is None:
        made = _from_counts(frame, options, notes)
    elif subject is None or time is None:
        raise ValueError("A record of states over time needs both subject= and time=.")
    elif count is not None:
        raise ValueError("count= is for finished counts, which have no subject= or time=.")
    else:
        made = _from_log(frame, options, notes)
    transitions = replace(made, name=name or label, column=state)
    announce(repr(transitions))
    return transitions


def _from_dates(
    frame: pl.DataFrame, dates: Mapping[str, str], subject: str | None,
    endings: Collection[str] | None, notes: list[str],
) -> tuple[pl.DataFrame, str]:  # fmt: skip
    """A log with a row for each state, from a column of dates for each state."""
    columns = list(dates.values())
    if len(dates) < 2 or len(set(columns)) < len(columns):
        raise ValueError("Name two or more states in state=, each with its own column of dates.")
    expect_columns([*columns, *([subject] if subject else [])], frame.columns)
    expect_dates(frame, columns)
    others = [name for name in frame.columns if name not in columns]
    if clash := [name for name in ("state", "date") if name in others]:
        raise ValueError(f"Rename {clash}, because the moves use those names.")
    if subject is None:
        subject = "_row_number"
        frame, others = frame.with_row_index(subject), [subject, *others]
    elif repeated := frame.height - frame[subject].n_unique():
        raise ValueError(
            f"{repeated:,} rows repeat an earlier {subject}. With a date for each state, there "
            "should be one row for each."
        )
    # Dates that go backwards cannot all be right, and there is no telling which one is wrong.
    last = [name for name in dates if name in (endings or ())]
    order = [pl.col(dates[name]).cast(pl.Date) for name in dates if name not in last]
    wrong = pl.lit(False)
    so_far = order[0]
    for date_ in order[1:]:
        wrong = wrong | (date_ < so_far).fill_null(False)
        so_far = pl.max_horizontal(so_far, date_)
    for name in last:
        wrong = wrong | (pl.col(dates[name]).cast(pl.Date) < so_far).fill_null(False)
    if len(last) > 1:
        ended = [pl.col(dates[name]).is_not_null() for name in last]
        wrong = wrong | (pl.sum_horizontal(ended) > 1)
    if count := frame.filter(wrong).height:
        notes.append(f"{count:,} rows have dates out of order, or two endings, and were left out.")
        frame = frame.filter(~wrong)
    log = pl.concat(
        frame.select(*others, pl.col(column).cast(pl.Date).alias("date"), state=pl.lit(name))
        for name, column in dates.items()
    )
    place = pl.col("state").replace_strict({name: i for i, name in enumerate(dates)})
    log = log.drop_nulls("date").sort(subject, "date", place, maintain_order=True)
    return log, subject


@dataclass(frozen=True)
class _Options:
    state: str
    subject: str | None
    time: str | None
    stop: str | None
    next: str | None
    count: str | None
    origin: str | None
    observed: str
    period: str | None
    until: str | date | float | None
    endings: Collection[str] | None
    exact: Collection[str] | None
    leaves: str | None
    split: dict[str, int]
    states: Sequence[str] | None

    @property
    def used(self) -> set[str]:
        return {self.state, self.subject, self.time, self.stop, self.next, self.count,
                self.origin, self.until if isinstance(self.until, str) else None}  # fmt: skip


@dataclass(frozen=True, repr=False)
class Transitions:
    """Moves between states, with the time spent at risk of each.

    * ``rows``: one for each stretch of time that somebody was watched: ``_start`` and ``_stop``
      from their origin, the state and the ``_next`` one if it was seen, and your other columns
    * ``latest``: how many were in each state when last seen, and how long since their origin
    * ``table()``: the number of moves from each state to each other
    """

    name: str
    states: list[str]
    endings: list[str]
    observed: str  # "periods", "changes" or "visits"
    unit: str  # "year", "month" and so on, or "period" if the data does not say
    rows: pl.DataFrame
    latest: pl.DataFrame
    exact: list[str] = field(default_factory=list)
    split: dict[str, list[str]] = field(default_factory=dict)
    column: str = "state"  # the name of your column of states
    notes: list[str] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        """Your other columns, as they were at the start of each row."""
        return [name for name in self.rows.columns if name not in _OWN]

    @property
    def dated(self) -> bool:
        """Whether it is known when each row happened, and not only how long since the origin."""
        return self.rows["_calendar"].null_count() == 0

    def table(self, show: str = "moves") -> pl.DataFrame:
        """The number of moves from each state (rows) to each other state.

        ``show="shares"`` gives each as a share of all moves from the same state.

        For periods and visits it includes those who were in the same state the next time.
        """
        expect_one_of("show", show, ("moves", "shares"))
        rows = self.arrays()
        size, known = len(self.states), rows.then >= 0
        place = rows.first[known] * size + rows.then[known]
        found = np.bincount(place, rows.weight[known], minlength=size**2).reshape(size, size)
        if show == "shares":
            total = found.sum(axis=1, keepdims=True)
            found = np.divide(found, total, out=np.zeros_like(found), where=total > 0)
        return self.as_table(found[[self.states.index(name) for name in self.live]], self.live)

    @property
    def live(self) -> list[str]:
        """The states that can be left."""
        return [name for name in self.states if name not in self.endings]

    def as_table(self, values: np.ndarray, rows: Sequence[str]) -> pl.DataFrame:
        """Numbers as a table, with a column for each state and a row for each name in ``rows``."""
        columns = dict(zip(self.states, np.asarray(values).T, strict=True))
        return pl.DataFrame({"from": list(rows), **columns})

    def arrays(self, rows: pl.DataFrame | None = None) -> Rows:
        """The rows as numbers, for estimates."""
        rows = self.rows if rows is None else rows
        codes = {name: i for i, name in enumerate(self.states)}
        subject = rows["_subject"]
        return Rows(
            _codes(rows["_state"], codes), _codes(rows["_next"], codes),
            rows["_start"].to_numpy(), rows["_stop"].to_numpy(), rows["_weight"].to_numpy(),
            None if subject.null_count() else (subject.rank("dense") - 1).cast(pl.Int64).to_numpy(),
            len(self.states),
        )  # fmt: skip

    def match(self, name: str) -> list[int]:
        """The places of a state, or of every part of one that was split."""
        names = self.split.get(name, [name])
        if names[0] not in self.states:
            hint = did_you_mean(name, [*self.states, *self.split])
            raise ValueError(
                f"There is no state {name!r}.{hint} They are {', '.join(self.states)}."
            )
        return [self.states.index(each) for each in names]

    def before(self, periods: float) -> Transitions:
        """The moves that were known this many periods before the last one. It needs dates."""
        if not self.dated:
            raise ValueError("This needs the date of each row, and not only the time elapsed.")
        spent = pl.col("_stop") - pl.col("_start")
        finish = pl.col("_calendar") + spent
        end = self.rows.select(finish.max()).item() - periods
        rows = self.rows.filter(pl.col("_calendar") < end - 1e-9)
        late = finish > end + 1e-9
        if self.observed == "changes":  # still watched, but not to the end
            rows = rows.with_columns(
                _stop=pl.when(late).then(pl.col("_start") + end - pl.col("_calendar"))
                .otherwise("_stop"),
                _next=pl.when(~late).then("_next"),
            )  # fmt: skip
        else:
            rows = rows.filter(~late)
        if rows.is_empty():
            raise ValueError(f"The data does not go back {periods:g} {plural(self.unit)}.")
        return replace(self, rows=rows, notes=[])

    def dataset(self, state: str, to: str) -> Dataset:
        """Rows in one state, with whether each moved to another as the target, for any model.

        Pass it to ``SplitData``, ``CompareModels`` and so on. With exact times, the target is a
        number of moves and the exposure is the time at risk.
        """
        if self.observed == "visits":
            raise ValueError(
                "Moves between visits are not seen, so they cannot be a target. "
                "FitMarkov works out their rates."
            )
        frm, into = ([self.states[i] for i in self.match(name)] for name in (state, to))
        rows = self.rows.filter(pl.col("_state").is_in(frm))
        target = f"to {to}"
        timed = self.observed == "changes"
        frame = rows.select(
            pl.col("_subject").alias("subject"), pl.col("_start").alias(ELAPSED),
            *([(pl.col("_stop") - pl.col("_start")).alias("time")] if timed else []),
            *([] if self.rows["_weight"].eq(1).all() else [pl.col("_weight").alias("moves")]),
            pl.col("_next").is_in(into).fill_null(False).cast(pl.Int64).alias(target),
            *(pl.col(name) for name in self.features if name != ELAPSED),
        )  # fmt: skip
        if timed:
            frame = frame.filter(pl.col("time") > 0)
        grouped = frame["subject"].null_count() == 0
        return LoadData(
            frame if grouped else frame.drop("subject"), target,
            exposure="time" if timed else None, time=None, group="subject" if grouped else None,
            keep=[name for name in self.features if name in frame.columns],
            name=f"{self.name}, {state}",
        )  # fmt: skip

    def lifetimes(self, state: str) -> Dataset:
        """How long each stay in a state lasted, and what ended it, for survival models.

        The target ``ended`` is the next state, or "ongoing". ``time`` is the exposure, and
        ``entry`` the time already spent in the state when the row starts.
        """
        if self.observed == "visits":
            raise ValueError("The time of each change between visits is not known.")
        places = [self.states[i] for i in self.match(state)]
        rows = self.rows.filter(pl.col("_state").is_in(places))
        if rows.is_empty() or rows["_subject"].null_count():
            raise ValueError(f"There is no record of when each subject was in {state}.")
        moved = pl.col("_next").is_in(places).not_()
        ended = pl.when(moved & pl.col("_next").is_not_null()).then("_next").otherwise(
            pl.lit(ONGOING))  # fmt: skip
        rows = rows.with_columns(ended=ended).sort("_subject", "_start")
        if self.observed == "periods":  # one row for each stay, and not one for each period
            stay = (pl.col("_start") - pl.col("_stayed")).alias("_entered")
            others = [pl.col(name).first() for name in self.features]
            rows = rows.group_by("_subject", stay, maintain_order=True).agg(
                pl.col("_start", "_stayed").first(), pl.col("_stop", "ended").last(), *others
            )
        frame = rows.select(
            pl.col("_subject").alias("subject"), pl.col("_stayed").alias("entry"),
            (pl.col("_stop") - pl.col("_start")).alias("time"), "ended",
            *(name for name in self.features if name not in ("entry", "time", "ended")),
        ).filter(pl.col("time") > 0)  # fmt: skip
        data = LoadData(
            frame, "ended", exposure="time", time=None, group="subject", exclude="entry",
            keep=[name for name in self.features if name in frame.columns],
            name=f"{self.name}, {state}",
        )  # fmt: skip
        entry = Exclusion("entry", "the time already spent in the state when the row starts")
        roles = replace(data.roles, excluded={**data.roles.excluded, "entry": entry})
        return Dataset(
            name=data.name, stage=data.stage, fingerprint=fingerprint(data.fingerprint, "entry"),
            roles=roles, n_rows=data.n_rows, columns=data.columns, notes=data.notes, frame=frame,
        )  # fmt: skip

    def __repr__(self) -> str:
        who = self.rows["_subject"].n_unique() if self.rows["_subject"].null_count() == 0 else 0
        moved = self.rows.filter(pl.col("_next") != pl.col("_state"))["_weight"].sum()
        seen = _SEEN[self.observed].format(unit=self.unit) if who else "already counted"
        lines = [
            f"{self.name!r}: {f'{who:,} subjects and ' if who else ''}{moved:,.0f} moves between "
            f"{len(self.states)} states, {seen}",
            f"  states: {', '.join(self.states)}",
        ]
        if self.endings:
            lines.append(f"  never left: {', '.join(self.endings)}")
        return "\n".join([*lines, *(f"  note: {note}" for note in self.notes)])


def plural(unit: str) -> str:
    return {"half": "half-years"}.get(unit, f"{unit}s")


def lasting(time: float, unit: str) -> str:
    """1 year, or 2.5 years."""
    shown = f"{time:,.0f}" if time >= 100 else f"{time:.3g}"
    return f"{shown} {unit if shown == '1' else plural(unit)}"


def _codes(column: pl.Series, codes: dict[str, int]) -> np.ndarray:
    found = column.replace_strict(codes, default=None, return_dtype=pl.Int64)
    return found.fill_null(-1).to_numpy()


# --- Finished counts ------------------------------------------------------------------------------


def _from_counts(frame: pl.DataFrame, options: _Options, notes: list[str]) -> Transitions:
    given = {
        "stop": options.stop, "origin": options.origin, "until": options.until,
        "leaves": options.leaves, "split": options.split or None, "exact": options.exact,
        "observed": None if options.observed == "auto" else options.observed,
    }  # fmt: skip
    if ignored := [name for name, value in given.items() if value is not None]:
        raise ValueError(
            f"Finished counts do not use {', '.join(ignored)}. For a record of states over time, "
            "pass subject= and time=."
        )
    frame = tidy_values(frame).drop_nulls(options.state)
    if options.next is None:
        into = [n for n in frame.columns if n != options.state and frame[n].dtype.is_numeric()]
        if len(into) < 2:
            raise ValueError(
                "For finished counts, name next= and count=, or have a column of numbers for each "
                "state moved to. For a record of states over time, pass subject= and time=."
            )
        frame = frame.unpivot(into, index=options.state, variable_name="_to", value_name="_n")
        moved, weight = "_to", "_n"
    else:
        moved, weight = options.next, options.count
    if weight is not None and not frame[weight].dtype.is_numeric():
        raise ValueError(f"{weight} should hold numbers of moves, not {frame[weight].dtype}.")
    number = pl.lit(1.0) if weight is None else pl.col(weight).cast(pl.Float64).fill_null(0)
    others = [name for name in frame.columns if name not in {*options.used, moved, weight}]
    rows = frame.with_columns(as_text(frame[options.state]).alias("_state"),
                              as_text(frame[moved]).alias("_next")).select(
        _subject=pl.lit(None, pl.UInt32), _start=pl.lit(0.0), _stop=pl.lit(1.0), _state="_state",
        _next="_next", _weight=number, _calendar=pl.lit(None, pl.Float64),
        _previous=pl.lit(None, pl.String), _stayed=pl.lit(None, pl.Float64),
        **{name: pl.col(name) for name in others},
    ).drop_nulls("_next")  # fmt: skip
    if (rows["_weight"] < 0).any():
        raise ValueError("Numbers of moves cannot be negative.")
    rows = rows.filter(pl.col("_weight") > 0)
    endings = _find_endings(rows, options, notes)
    rows = rows.filter(~pl.col("_state").is_in(endings))
    order = _order_states(rows, None, endings, options)
    empty = pl.DataFrame(schema={"state": pl.String, "elapsed": pl.Float64, "count": pl.Float64})
    return Transitions("", order, endings, "periods", options.period or "period", rows, empty,
                       notes=notes)  # fmt: skip


# --- Records over time ----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Clock:
    """Turns the time columns into numbers, in days or in the units that they came in."""

    dated: bool
    calendar: bool  # whether equal times are the same moment for everybody
    scale: float  # of these to one unit
    unit: str

    def read(self, column: pl.Series) -> pl.Series:
        if not self.dated:
            if not column.dtype.is_numeric():
                raise ValueError(f"{column.name} should hold numbers, as the times do.")
            return column.cast(pl.Float64)
        if not _is_date(column):
            raise ValueError(f"{column.name} should hold dates, as the times do.")
        return column.cast(pl.Datetime("us")).dt.epoch("us") / 86_400_000_000

    def place(self, days: pl.Expr) -> pl.Expr:
        """The number of the period that a time is in, so that neighbours differ by 1."""
        if not self.dated or self.unit in ("day", "week"):
            shift = 3 if self.dated and self.unit == "week" else 0  # weeks start on Mondays
            return ((days + shift) / self.scale + 1e-6).floor()
        moment = pl.from_epoch(days.floor().cast(pl.Int64), "d")
        months = moment.dt.year().cast(pl.Int64) * 12 + moment.dt.month().cast(pl.Int64) - 1
        return (months // _MONTHS[self.unit]).cast(pl.Float64)


def _from_log(frame: pl.DataFrame, options: _Options, notes: list[str]) -> Transitions:
    log = _read_log(frame, options, notes)
    times = frame[options.time]
    observed, clock, repeats = _judge(log, times, options, notes)
    log = _add_times(log, frame, options, clock, observed, notes)
    split: dict[str, list[str]] = {}
    if observed == "periods":
        log = _each_period(log, clock, filled=not repeats or options.stop is not None, notes=notes)
        rows, latest = _pair_periods(log, options, clock, split, notes)
    elif observed == "visits":
        rows, latest = _pair_visits(log, clock)
    else:
        rows, latest = _pair_changes(log, clock, notes)
    endings = _find_endings(rows, options, notes)
    if options.leaves is not None:
        endings = [*endings, *({options.leaves} - set(endings))]
    order = _order_states(rows, latest, endings, options)
    for name, parts in split.items():
        split[name] = [part for part in order if part in parts]
    rows = rows.filter(~pl.col("_state").is_in(endings))
    if rows.is_empty():
        raise ValueError("No subject was observed for long enough to see a move.")
    exact = _check_exact(options, observed, order, endings, notes)
    latest = latest.group_by("state", "elapsed").agg(count=pl.len().cast(pl.Float64))
    latest = latest.sort("state", "elapsed")
    others = [name for name in rows.columns if name not in _OWN]
    return Transitions("", order, endings, observed, clock.unit, rows.select(*_OWN, *others),
                       latest, exact, split, notes=notes)  # fmt: skip


def _read_log(frame: pl.DataFrame, options: _Options, notes: list[str]) -> pl.DataFrame:
    """Tidy text, and leave out rows with no subject, time or state."""
    log = tidy_values(frame).with_row_index("_row")
    log = log.with_columns(as_text(log[options.state]).alias("_state"))
    if options.next is not None:
        if options.stop is None:
            raise ValueError("next= is for stretches of time, so name the end of each with stop=.")
        log = log.with_columns(as_text(log[options.next]).alias("_next"))
    needed = [options.subject, options.time, "_state"]
    if missing := log.height - (log := log.drop_nulls(needed)).height:
        notes.append(f"{missing:,} rows without a subject, a time or a state were left out.")
    if log.is_empty():
        raise ValueError("No row has a subject, a time and a state.")
    return log


def _is_date(column: pl.Series) -> bool:
    return column.dtype == pl.Date or isinstance(column.dtype, pl.Datetime)


def _judge(
    log: pl.DataFrame, times: pl.Series, options: _Options, notes: list[str]
) -> tuple[str, _Clock, bool]:
    """What the rows of a log are, from the gaps between them, and the unit of time."""
    dated = _is_date(times)
    if not dated and not times.dtype.is_numeric():
        raise ValueError(
            f"{options.time} should hold dates or numbers, not {times.dtype}. Convert it first."
        )
    whole = times.dtype.is_integer()
    years = not dated and whole and times.drop_nulls().is_between(*_USUAL_YEARS).all()
    raw = _Clock(dated, dated or years, 1.0, "day")
    seen = log.select(options.subject, "_state", _t=raw.read(log[options.time]))
    seen = seen.sort(options.subject, "_t", maintain_order=True)
    follows = pl.col(options.subject) == pl.col(options.subject).shift()
    pairs = seen.select(
        gap=pl.when(follows).then(pl.col("_t").diff()),
        same=pl.when(follows).then(pl.col("_state") == pl.col("_state").shift()),
    ).filter(pl.col("gap") > 0)
    repeats = bool(pairs["same"].any())
    observed, unit = options.observed, options.period
    gaps = pairs["gap"]
    if options.stop is not None:
        if observed == "visits":
            raise ValueError("Stretches of time have a known end, so they are not visits.")
        observed = "changes" if observed == "auto" else observed
    regular, step = _find_step(gaps, dated, whole)
    said = observed != "auto"
    if not said:
        observed = "periods" if regular else ("visits" if repeats else "changes")
    if unit is None:
        unit = regular if dated and regular and observed == "periods" else None
        unit = unit or ("year" if dated or years else "period")
        if observed == "periods" and dated and not regular:
            raise ValueError('Say how long a period is, such as period="month".')
    scale = DAYS[unit] if dated else step if observed == "periods" and not years else 1.0
    if not said:
        why = {
            "periods": f"the state was taken as seen once every {unit}, because most rows are "
            "that far apart",
            "visits": "rows were taken as visits, because their times are irregular and some "
            "repeat the state before. Changes in between are allowed for",
            "changes": "each row was taken as a change of state at its exact time, because no "
            "state is repeated",
        }[observed]  # fmt: skip
        others = " or ".join(f'"{kind}"' for kind in KINDS if kind != observed)
        notes.append(f"{why[0].upper()}{why[1:]}. Pass observed={others} if that is wrong.")
    if not dated and not years and observed != "periods" and options.period is not None:
        notes.append(f"{options.time} holds numbers, which were taken as {plural(unit)}.")
    return observed, _Clock(dated, dated or years, scale, unit), repeats


def _find_step(gaps: pl.Series, dated: bool, whole: bool) -> tuple[str | None, float]:
    """The period that rows are apart, if nearly all are, and how long it is."""
    if gaps.is_empty():
        return None, 1.0
    if dated:
        for unit, (low, high) in _USUAL_GAPS.items():
            if gaps.is_between(low, high).mean() >= _REGULAR:
                return unit, DAYS[unit]
        return None, 1.0
    step = float(gaps.min())
    share = ((gaps / step - 1).abs() < 1e-6).mean()
    # Times such as 0.98 and 1.02 years are never exactly even, so they are not periods.
    return ("period" if share >= _REGULAR else None), step if share >= _REGULAR or whole else 1.0


def _add_times(
    log: pl.DataFrame, frame: pl.DataFrame, options: _Options, clock: _Clock, observed: str,
    notes: list[str],
) -> pl.DataFrame:  # fmt: skip
    """One name for each time column: ``_t``, ``_end``, ``_origin`` and ``_until``, as numbers."""
    subject = options.subject
    log = log.with_columns(_t=clock.read(log[options.time]))
    log = log.with_columns(
        _end=pl.lit(None, pl.Float64) if options.stop is None else clock.read(log[options.stop])
    )
    latest = log.select(pl.max_horizontal(pl.col("_t").max(), pl.col("_end").max())).item()
    until, from_column = options.until, False
    if isinstance(until, str) and until in frame.columns:
        log = log.with_columns(_until=clock.read(log[until]).fill_null(latest))
        log = log.with_columns(pl.col("_until").max().over(subject))
        from_column = True
    elif until is not None:
        if isinstance(until, str):
            until = read_date("until", until)
        if clock.dated != isinstance(until, date):
            raise ValueError("until must be a date if the times are, or else a number.")
        if isinstance(until, date):
            whole = datetime(until.year, until.month, until.day)
            until = (whole - datetime(1970, 1, 1)).days
        log = log.with_columns(_until=pl.lit(float(until)))
    else:
        log = log.with_columns(_until=pl.lit(float(latest)))
    if until is not None:
        late = log.filter(pl.col("_t") > pl.col("_until")).height
        if late:
            notes.append(f"{late:,} rows after until={options.until} were left out.")
        log = log.filter(pl.col("_t") <= pl.col("_until"))
        if log.is_empty():
            raise ValueError(f"Every row is after until={options.until}.")
    elif observed == "changes" and not from_column and (
        options.stop is None or log["_end"].null_count()):  # fmt: skip
        shown = date.fromordinal(date(1970, 1, 1).toordinal() + int(latest)) if clock.dated else (
            f"{latest:g}")  # fmt: skip
        notes.append(
            f"Watching was taken to stop at {shown}, the latest time in the data. "
            "Pass until= if that is wrong, because it sets the time spent in the last state."
        )
    first = pl.col("_t").min().over(subject)
    if options.origin is not None:
        start = clock.read(log[options.origin]).alias("_origin")
        log = log.with_columns(start).with_columns(pl.col("_origin").min().over(subject))
        if missing := log["_origin"].null_count():
            notes.append(f"{missing:,} rows with no {options.origin} count from the first one.")
        if early := log.filter(pl.col("_t") < pl.col("_origin")).height:
            notes.append(f"{early:,} rows are before their {options.origin}, and count as at it.")
        log = log.with_columns(pl.col("_origin").fill_null(first))
        log = log.with_columns(pl.max_horizontal("_t", "_origin").alias("_t"))
    else:
        log = log.with_columns(_origin=first if clock.calendar else pl.lit(0.0))
    others = [name for name in log.columns if name not in options.used
              and not name.startswith("_")]  # fmt: skip
    following = ["_next"] if options.next is not None else []
    return log.select(
        pl.col(subject).rank("dense").cast(pl.UInt32).alias("_subject"), "_row", "_t", "_end",
        "_state", *following, "_origin", "_until", *others,
    ).sort("_subject", "_t", "_row")  # fmt: skip


def _each_period(log: pl.DataFrame, clock: _Clock, filled: bool, notes: list[str]) -> pl.DataFrame:
    """One row for each subject and period, with the state at its end."""
    log = log.with_columns(_p=clock.place(pl.col("_t")), _from=clock.place(pl.col("_origin")))
    last = log.group_by("_subject", "_p", maintain_order=True).last()
    if (several := log.height - last.height) and not filled:
        notes.append(
            f"{several:,} rows were followed by another in the same {clock.unit}, and the last "
            "one was kept."
        )
    if not filled:
        return last
    # Only changes were recorded, so a state goes on until the next row. The state at the end of a
    # period is not known if watching stopped inside it, except that data usually runs to a month's
    # end even if nothing happened on its last days.
    until = clock.place(pl.col("_until"))
    if clock.dated and clock.unit not in ("day", "week"):
        moment = pl.from_epoch(pl.col("_until").floor().cast(pl.Int64), "d")
        until = clock.place(moment.dt.month_end().dt.offset_by("1d").dt.epoch("d")) - 1
        stops = last.select(a=until.max(), b=clock.place(pl.col("_until")).max()).row(0)
        if stops[0] < stops[1]:
            notes.append(f"The last {clock.unit} is incomplete, so it was left out.")
        last = last.filter(pl.col("_p") <= until)
    ended = pl.when(pl.col("_end").is_not_null()).then(clock.place(pl.col("_end")))
    following = pl.col("_p").shift(-1).over("_subject")
    stop = pl.min_horizontal(following - 1, pl.coalesce(ended, until), until)
    last = last.with_columns(_p=pl.int_ranges("_p", pl.max_horizontal(stop, "_p") + 1))
    notes.append(f"Each state was taken to go on until the next row, for the end of each "
                 f"{clock.unit}.")  # fmt: skip
    return last.explode("_p").with_columns(pl.col("_p").cast(pl.Float64)).sort("_subject", "_p")


def _pair_periods(
    log: pl.DataFrame, options: _Options, clock: _Clock, split: dict[str, list[str]],
    notes: list[str],
) -> tuple[pl.DataFrame, pl.DataFrame]:  # fmt: skip
    """Each period with the one after it."""
    same = pl.col("_subject") == pl.col("_subject").shift()
    joined = same & (pl.col("_p") == pl.col("_p").shift() + 1)
    stays = (joined & (pl.col("_state") == pl.col("_state").shift())).fill_null(False)
    log = log.with_columns(_run=(~stays).cum_sum(), _joined=joined.fill_null(False))
    log = log.with_columns(
        _stayed=pl.col("_p") - pl.col("_p").first().over("_run"),
        _start=pl.col("_p") - pl.col("_from"),
        _previous=pl.when("_joined").then(pl.col("_state").shift()),
    )
    log = log.with_columns(pl.col("_previous").first().over("_run"))
    if options.split:
        log = _split_states(log, options.split, clock.unit, split)
    end = log["_p"].max()
    after = pl.col("_joined").shift(-1).fill_null(False)
    rows = log.with_columns(_next=pl.when(after).then(pl.col("_state").shift(-1)))
    is_last = (pl.col("_subject") != pl.col("_subject").shift(-1)).fill_null(True)
    if gaps := rows.filter(~is_last & pl.col("_next").is_null()).height:
        notes.append(
            f"{gaps:,} gaps of more than one {clock.unit} were left out. That is safe only if a "
            "gap says nothing about the state."
        )
    never = set(log["_state"]) - set(rows.filter(pl.col("_next") != pl.col("_state"))["_state"])
    if clock.calendar:
        gone = is_last & (pl.col("_p") < end) & ~pl.col("_state").is_in(list(never))
        if options.leaves is not None:
            rows = rows.with_columns(
                _next=pl.when(gone).then(pl.lit(options.leaves)).otherwise("_next")
            )
        elif lost := rows.filter(gone).height:
            notes.append(
                f"{lost:,} subjects stop before the last {clock.unit}, and were taken as no "
                "longer watched. If they left for a reason, name it, such as "
                'leaves="lapsed".'
            )
    elif options.leaves is not None:
        raise ValueError(
            "leaves= needs dates or years, to tell those who left from those still to be seen."
        )
    # Where everyone is now: those seen in the last period, or who had reached an ending.
    now = rows.filter(is_last)
    state = pl.col("_state")
    if options.leaves is not None:
        state = pl.coalesce("_next", "_state")
    elif clock.calendar:
        now = now.filter((pl.col("_p") == end) | pl.col("_state").is_in(list(never)))
    latest = now.select(state=state, elapsed="_start")
    rows = rows.drop_nulls("_next").with_columns(
        _stop=pl.col("_start") + 1, _weight=pl.lit(1.0),
        _calendar=pl.col("_p") if clock.calendar else pl.lit(None, pl.Float64),
    )  # fmt: skip
    return _tidy(rows), latest


def _split_states(
    log: pl.DataFrame, wanted: dict[str, int], unit: str, split: dict[str, list[str]]
) -> pl.DataFrame:
    known = log["_state"].unique().to_list()
    for name, parts in wanted.items():
        if name not in known:
            raise ValueError(f"split= names {name!r}, not a state.{did_you_mean(name, known)}")
        if not isinstance(parts, int) or parts < 2:
            raise ValueError(f"split= needs a whole number of 2 or more for {name}.")
        split[name] = [f"{name}, {unit} {i}{'+' if i == parts else ''}"
                       for i in range(1, parts + 1)]  # fmt: skip
        place = (pl.col("_stayed") + 1).clip(upper_bound=parts).cast(pl.Int64)
        names = place.replace_strict(dict(enumerate(split[name], start=1)), default=None,
                                     return_dtype=pl.String)  # fmt: skip
        log = log.with_columns(
            _state=pl.when(pl.col("_state") == name).then(names).otherwise("_state")
        )
    return log


def _pair_visits(log: pl.DataFrame, clock: _Clock) -> tuple[pl.DataFrame, pl.DataFrame]:
    log = log.group_by("_subject", "_t", maintain_order=True).last()
    log = log.with_columns(
        _start=(pl.col("_t") - pl.col("_origin")) / clock.scale,
        _calendar=pl.col("_t") / clock.scale if clock.calendar else pl.lit(None, pl.Float64),
        _weight=pl.lit(1.0), _stayed=pl.lit(None, pl.Float64),
        _previous=pl.col("_state").shift().over("_subject"),
    )  # fmt: skip
    rows = log.with_columns(
        _stop=pl.col("_start").shift(-1).over("_subject"),
        _next=pl.col("_state").shift(-1).over("_subject"),
    )
    latest = log.group_by("_subject").agg(pl.col("_state", "_start").last())
    return (_tidy(rows.drop_nulls("_next")),
            latest.select(state="_state", elapsed="_start"))  # fmt: skip


def _pair_changes(
    log: pl.DataFrame, clock: _Clock, notes: list[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Each stretch of time in one state, and what followed it."""
    given = "_next" in log.columns
    following = pl.col("_t").shift(-1).over("_subject")
    log = log.with_columns(
        _following=following, _then=pl.col("_state").shift(-1).over("_subject"),
        _open=pl.col("_end").is_null(),
    )  # fmt: skip
    log = log.with_columns(
        _finish=pl.min_horizontal(pl.coalesce("_end", "_following", "_until"), "_until")
    )
    if (backwards := log.filter(pl.col("_finish") < pl.col("_t"))).height:
        raise ValueError(f"{backwards.height:,} stretches end before they start.")
    if (over := log.filter(pl.col("_finish") > pl.col("_following") + 1e-9)).height:
        raise ValueError(
            f"{over.height:,} stretches overlap the next one for the same subject. Each subject "
            "can only be in one state at a time."
        )
    meets = pl.col("_finish") >= pl.col("_following") - 1e-9
    if apart := log.filter(pl.col("_following").is_not_null() & ~meets).height:
        notes.append(
            f"{apart:,} gaps between stretches were left out, along with the move into the next."
        )
    then = pl.when(meets).then("_then")
    if given:
        then = pl.coalesce(pl.when(pl.col("_finish") <= pl.col("_until")).then("_next"), then)
        conflict = log.filter(meets & (pl.col("_next") != pl.col("_then"))).height
        if conflict:
            raise ValueError(f"In {conflict:,} rows, next= is not the state of the row after it.")
    log = log.with_columns(_next=then).with_columns(
        _next=pl.when(pl.col("_next") != pl.col("_state")).then("_next"),
        _goes_on=(pl.col("_next") == pl.col("_state")).fill_null(False),
    )  # a row with the same state again only updates the other columns
    log = log.with_columns(
        _run=(~pl.col("_goes_on").shift(1).over("_subject").fill_null(False)).cum_sum(),
        _start=(pl.col("_t") - pl.col("_origin")) / clock.scale,
        _stop=(pl.col("_finish") - pl.col("_origin")) / clock.scale,
    )
    rows = log.with_columns(
        _stayed=pl.col("_start") - pl.col("_start").first().over("_run"),
        _previous=pl.when(pl.col("_next").shift().over("_subject") == pl.col("_state")).then(
            pl.col("_state").shift()
        ),
        _calendar=pl.col("_t") / clock.scale if clock.calendar else pl.lit(None, pl.Float64),
        _weight=pl.lit(1.0),
    ).with_columns(pl.col("_previous").first().over("_run"))
    if instant := rows.filter((pl.col("_stop") <= pl.col("_start"))
                              & pl.col("_next").is_not_null()).height:  # fmt: skip
        notes.append(f"{instant:,} moves came at the same time as the one before.")
    last = rows.group_by("_subject", maintain_order=True).last()
    latest = last.select(state=pl.coalesce("_next", "_state"), elapsed="_stop")
    kept = rows.filter((pl.col("_stop") > pl.col("_start")) | pl.col("_next").is_not_null())
    return _tidy(kept), latest


def _tidy(rows: pl.DataFrame) -> pl.DataFrame:
    others = [name for name in rows.columns if not name.startswith("_")]
    return rows.select(*_OWN, *others)


# --- What the states are --------------------------------------------------------------------------


def _find_endings(rows: pl.DataFrame, options: _Options, notes: list[str]) -> list[str]:
    left = rows.filter(pl.col("_next") != pl.col("_state"))
    leavers = set(left["_state"])
    every = set(rows["_state"]) | set(rows["_next"].drop_nulls())
    if options.endings is not None:
        given = [options.endings] if isinstance(options.endings, str) else list(options.endings)
        given = [str(name) for name in given]
        if unknown := [name for name in given if name not in every]:
            raise ValueError(f"endings= names {unknown}, not states.{did_you_mean(unknown, every)}")
        if gone := [name for name in given if name in leavers]:
            times = int(left.filter(pl.col("_state") == gone[0])["_weight"].sum())
            raise ValueError(
                f"{gone[0]} was left {times:,} times, so it is not an ending. Correct those rows, "
                "or leave it out of endings=."
            )
        return given
    found = sorted(every - leavers)
    for name in found:
        stayed = rows.filter(pl.col("_state") == name)
        if 0 < stayed.height < _FEW:
            notes.append(
                f"Decision needed: nobody left {name}, but it was only seen {stayed.height} times, "
                "so that may be luck. It is taken as an ending. If it is not, get more data."
            )
    return found


def _order_states(
    rows: pl.DataFrame, latest: pl.DataFrame | None, endings: list[str], options: _Options
) -> list[str]:
    every = set(rows["_state"]) | set(rows["_next"].drop_nulls()) | set(endings)
    if latest is not None:
        every |= set(latest["state"])
    if options.states is not None:
        given = [str(name) for name in options.states]
        if absent := sorted(every - set(given)):
            raise ValueError(f"states= leaves out {absent}, which are in the data.")
        return given
    try:
        return sorted(every, key=float)
    except ValueError:
        pass
    # In the order that people usually get to them, with endings last.
    reached = pl.concat([
        rows.select(state="_state", at="_start"), rows.select(state="_next", at="_stop")
    ]).drop_nulls().group_by("state").agg(pl.col("at").mean())  # fmt: skip
    at = dict(reached.iter_rows())
    parts = [name.rsplit(" ", 1) for name in every]
    tail = {f"{a} {b}": (a, int(b.rstrip("+"))) for a, b in
            (p for p in parts if len(p) == 2 and p[1].rstrip("+").isdigit())}  # fmt: skip
    first: dict[str, float] = {}
    for name, (stem, _) in tail.items():
        first[stem] = min(first.get(stem, np.inf), at.get(name, np.inf))

    def place(name: str) -> tuple:
        stem, number = tail.get(name, (name, 0))
        return name in endings, first.get(stem, at.get(name, np.inf)), stem, number

    return sorted(every, key=place)


def _check_exact(
    options: _Options, observed: str, states: list[str], endings: list[str], notes: list[str]
) -> list[str]:
    if observed != "visits":
        if options.exact:
            raise ValueError("exact= is only for visits. Every time is already taken as exact.")
        return []
    if options.exact is None:
        if endings:
            notes.append(
                f"Decision needed: if the time of {' and '.join(endings)} is known exactly, and "
                f"is not just the visit that found it, pass exact={endings}."
            )
        return []
    given = [options.exact] if isinstance(options.exact, str) else list(options.exact)
    given = [str(name) for name in given]
    if wrong := [name for name in given if name not in endings]:
        raise ValueError(f"exact= is for endings, and {wrong} are not among {endings or states}.")
    return given
