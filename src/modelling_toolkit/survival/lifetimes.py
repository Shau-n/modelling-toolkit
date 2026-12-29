"""MakeLifetimes: turn dates, or times and endings, into data that every survival method reads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from modelling_toolkit.core.cache import fingerprint
from modelling_toolkit.core.checks import (
    as_date,
    expect_columns,
    expect_dates,
    expect_one_of,
)
from modelling_toolkit.core.dataset import Dataset, Exclusion
from modelling_toolkit.data.load import LoadData
from modelling_toolkit.data.source import read_source
from modelling_toolkit.survival.lives import ENTRY, ONGOING

DAYS = {"year": 365.25, "month": 365.25 / 12, "week": 7.0, "day": 1.0}
_OFFSETS = {"year": "y", "month": "mo", "week": "w", "day": "d"}  # as polars writes them
TIME, ENDED, ENTRY_NAME = "time", "ended", "entry"
_CLOCK = "_clock"  # separates several starts of one subject
_SAME_DAY = 0.5  # the length in days of a lifetime that starts and ends on one date


def MakeLifetimes(
    source: str | Path | pl.DataFrame | Dataset | Any,
    *,
    start: str | None = None,
    end: str | None = None,
    time: str | None = None,
    ended: str | None = None,
    entry: str | None = None,
    origin: str | None = None,
    observed_from: date | str | None = None,
    as_at: date | str | None = None,
    subject: str | None = None,
    unit: str = "year",
    within: int | None = None,
    ending: str | None = None,
    exclude: Sequence[str] = (),
    keep: Sequence[str] = (),
    day_first: bool = True,
    name: str | None = None,
) -> Dataset:
    """Work out how long each row lasted, whether it had ended, and when it was first seen.

    It takes two layouts:

    * dates: ``MakeLifetimes("policies.csv", start="Inception", end="Cancelled")``. A row with no
      end was still going at ``as_at``.
    * times: ``MakeLifetimes("policies.csv", time="Tenure", ended="Lapsed")``.

    The result is a ``Dataset`` whose target is how each row ended and whose exposure is its time.
    ``CleanData``, ``SplitData`` and ``FitModel`` work on it like any other.

    Args:
        source: a file, a frame or a ``Dataset``.
        start, end: the columns with the date that each row starts and ends.
        time: the column with how long each row lasted, instead of dates.
        ended: the column with how it ended: 0 or 1, or a name for each kind of ending, such as
            "lapse" and "claim". Empty and "ongoing" mean that it had not. With dates, the default
            is that every row with an end has ended.
        entry: the column with the time already passed when the row was first seen. Only with
            ``time``.
        origin: the column with the date that the clock starts, if that is before ``start``. Use it
            for a subject with several rows, one for each change in its details.
        observed_from: the date that the records begin. Rows that ended before it are left out, and
            earlier ones only count from it. Without it, rows that started long ago seem to last too
            long, because those that ended early are missing.
        as_at: the date that the data was taken. Anything later is not counted. The default is the
            latest date in ``start`` and ``end``.
        subject: the column that names each person or policy, if it can have several rows.
        unit: "year", "month", "week" or "day", for times worked out from dates.
        within: ask only whether each row ended within this many units, such as 5 years. The target
            is then 1 or 0, for any model of ``FitModel``. Rows that started too recently to know
            are left out, including those that have already ended: keeping only these would make
            ending look too common.
        ending: with ``within``, the kind of ending to count, such as "claim", if ``ended`` names
            several. The other kinds then count as 0.
        exclude, keep: as in ``LoadData``.
        day_first: read 01/02/2024 as 1 February when a column's values allow both readings.
        name: a label for messages. The default is the file name.
    """
    expect_one_of("unit", unit, DAYS)
    if (start is None) == (time is None):
        raise ValueError(
            "Name start= (and end=) for dates, or time= (and ended=) for how long each row lasted."
        )
    only_dates = {"end": end, "origin": origin, "observed_from": observed_from, "as_at": as_at}
    if time is not None and (given := [n for n, value in only_dates.items() if value is not None]):
        raise ValueError(f"{', '.join(given)} only work with dates. Use start= and not time=.")
    if start is not None and entry is not None:
        raise ValueError("With dates, use origin= or observed_from= and not entry=.")
    if time is not None and ended is None:
        raise ValueError("Name ended=, the column that says whether each row had ended.")

    if within is None and ending is not None:
        raise ValueError("ending= only works with within=, such as within=5.")
    if within is not None:
        if start is None or end is None:
            raise ValueError("within= needs dates, so name start= and end=.")
        if origin is not None:
            raise ValueError("within= counts from start=, so it does not take origin=.")
        if isinstance(within, bool) or not isinstance(within, int) or within < 1:
            raise ValueError(f"within must be a whole number above 0, not {within!r}.")

    notes: list[str] = []
    frame, label = read_source(source, day_first, notes, "lifetimes")
    roles = source.roles if isinstance(source, Dataset) else None
    used = [n for n in (start, end, time, ended, entry, origin) if n is not None]
    expect_columns([*used, *([subject] if subject else [])], frame.columns)
    if within is not None:
        return _ended_within(
            frame, start, end, ended, ending, within, unit, observed_from, as_at, subject,
            exclude=[*_as_list(exclude), *(roles.excluded if roles else ())], keep=_as_list(keep),
            name=name or label, notes=notes,
        )  # fmt: skip
    if start is not None:
        measured = _from_dates(
            frame, start, end, ended, origin, observed_from, as_at, unit, day_first, notes
        )
    else:
        measured = _from_times(frame, time, ended, entry, notes)
    if measured.is_empty():
        raise ValueError("No rows with a time above zero are left.")

    # The columns that it was worked out from would give the answer away.
    clash = [n for n in (TIME, ENDED, ENTRY_NAME) if n in frame.columns and n not in used]
    if clash:
        raise ValueError(
            f"The data has other columns called {', '.join(clash)}. Rename them, because the "
            "result uses those names."
        )
    rest = frame.drop(set(used)).with_row_index("_row")
    table = measured.join(rest, on="_row", maintain_order="left").drop("_row")
    if subject is not None:
        _check_subjects(table, subject, origin is not None or entry is not None, notes)
    table = table.drop(_CLOCK)
    if (table[ENTRY_NAME] == 0).all():
        table = table.drop(ENTRY_NAME)
    left_out = [n for n in (roles.excluded if roles else ()) if n in table.columns]
    exclude, keep = _as_list(exclude), _as_list(keep)
    late = [ENTRY_NAME] if ENTRY_NAME in table.columns else []
    data = LoadData(
        table, ENDED, exposure=TIME, time=None, group=subject if subject else "auto",
        exclude=[n for n in dict.fromkeys([*exclude, *left_out, *late]) if n not in keep],
        keep=keep, name=name or label,
    )  # fmt: skip
    excluded = dict(data.roles.excluded)
    if late:
        excluded[ENTRY_NAME] = Exclusion(ENTRY, "the time already passed when each row begins")
    return Dataset(
        name=data.name, stage=data.stage,
        fingerprint=fingerprint("lifetimes", data.fingerprint, bool(late)),
        roles=replace(data.roles, excluded=excluded), n_rows=data.n_rows, columns=data.columns,
        notes=_told([*notes, *data.notes], len(notes)), frame=data.frame,
    )  # fmt: skip


def _as_list(value: str | Sequence[str]) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def _ended_within(
    frame: pl.DataFrame, start: str, end: str, ended: str | None, ending: str | None, within: int,
    unit: str, observed_from: date | str | None, as_at: date | str | None, subject: str | None, *,
    exclude: list[str], keep: list[str], name: str, notes: list[str],
) -> Dataset:  # fmt: skip
    """Whether each row ended within a fixed time, for rows that were watched for all of it."""
    expect_dates(frame, (start, end))
    if ENDED in frame.columns and ended != ENDED:
        raise ValueError(f"Rename the column {ENDED}, because the result uses that name.")
    begins, ends = (pl.col(column).cast(pl.Date) for column in (start, end))
    counted = pl.lit(True)
    if ended is not None:
        how = frame.select(_ending(frame[ended])).to_series()
        kinds = how.filter(~how.cast(pl.String).is_in([ONGOING, "0"])).unique().sort().to_list()
        if ending is None and len(kinds) > 1:
            listed = ", ".join(map(repr, kinds))
            raise ValueError(f"Rows end in several ways: {listed}. Name one with ending=.")
        if ending is not None:
            expect_one_of("ending", ending, kinds)
        counted = how.is_in(kinds if ending is None else [ending])
        if unexplained := frame.filter(ends.is_null() & how.is_in(kinds)).height:
            raise ValueError(f"{unexplained:,} rows have ended, but have no {end}.")
    elif ending is not None:
        raise ValueError("Name ended=, the column that says how each row ended.")
    if as_at is None:
        last = frame.select(pl.max_horizontal(begins.max(), ends.max())).item()
        notes.append(
            f"Taken as at {last}, the latest date in the data. Pass as_at= to choose another."
        )
    else:
        last = as_date("as_at", as_at)
    limit = begins.dt.offset_by(f"{within}{_OFFSETS[unit]}")
    table = frame.with_columns(
        ((ends <= limit) & counted).fill_null(False).cast(pl.Int8).alias("_ended")
    )
    checks = [
        (begins.is_not_null(), f"rows with no {start}"),
        ((ends >= begins).fill_null(True), "rows that end before they start"),
    ]
    if observed_from is not None:
        first = as_date("observed_from", observed_from)
        checks.append((begins >= first, f"rows that start before {first}"))
    many = "" if within == 1 else "s"
    checks.append((limit <= last, f"rows that start less than {within} {unit}{many} before {last}"))
    for usable, why in checks:
        kept = table.filter(usable)
        if lost := table.height - kept.height:
            notes.append(f"{lost:,} {why} were left out.")
        table = kept
    if table.is_empty():
        raise ValueError(f"No rows were watched for {within} {unit}{many}.")
    table = table.drop({end, *([ended] if ended else [])}).rename({"_ended": ENDED})
    data = LoadData(
        table, ENDED, exposure=None, time=start, group=subject if subject else "auto",
        exclude=[n for n in dict.fromkeys(exclude) if n in table.columns and n not in keep],
        keep=keep, name=name,
    )  # fmt: skip
    return Dataset(
        name=data.name, stage=data.stage, fingerprint=fingerprint("within", data.fingerprint),
        roles=data.roles, n_rows=data.n_rows, columns=data.columns,
        notes=_told([*notes, *data.notes], len(notes)), frame=data.frame,
    )  # fmt: skip


def _told(notes: list[str], new: int) -> list[str]:
    """Print the notes that LoadData did not."""
    from modelling_toolkit.core.settings import announce

    for note in notes[:new]:
        announce(f"  note: {note}")
    return notes


def _from_times(
    frame: pl.DataFrame, time: str, ended: str, entry: str | None, notes: list[str]
) -> pl.DataFrame:
    for name in (time, entry):
        if name is not None and not frame[name].dtype.is_numeric():
            raise ValueError(f"{name} should hold numbers, not {frame[name].dtype}.")
    table = frame.select(
        pl.int_range(pl.len(), dtype=pl.UInt32).alias("_row"),
        pl.col(time).cast(pl.Float64).fill_nan(None).alias(TIME),
        _ending(frame[ended]).alias(ENDED),
        (pl.lit(0.0) if entry is None else pl.col(entry).cast(pl.Float64).fill_null(0)).alias(
            ENTRY_NAME
        ),
        pl.lit(0).alias(_CLOCK),
    )
    if entry is not None:
        notes.append(f"{time} is read as the time from {entry} on, and not from the start.")
    usable = table.filter(pl.col(TIME) > 0)
    if lost := table.height - usable.height:
        notes.append(f"{lost:,} rows with no {time}, or none above zero, were left out.")
    return usable


def _from_dates(
    frame: pl.DataFrame, start: str, end: str | None, ended: str | None, origin: str | None,
    observed_from: date | str | None, as_at: date | str | None, unit: str, day_first: bool,
    notes: list[str],
) -> pl.DataFrame:  # fmt: skip
    if end is None:
        raise ValueError("Name end=, the column with the date that each row ended.")
    expect_dates(frame, (start, end, origin))
    begins = pl.col(start).cast(pl.Date)
    table = frame.select(
        pl.int_range(pl.len(), dtype=pl.UInt32).alias("_row"),
        begins.alias("start"),
        pl.col(end).cast(pl.Date).alias("end"),
        (begins if origin is None else pl.col(origin).cast(pl.Date)).alias("origin"),
        (pl.lit(None, pl.String) if ended is None else _ending(frame[ended])).alias(ENDED),
    )
    if undated := int(
        table.select(pl.any_horizontal(pl.col("start", "origin").is_null()).sum())[0, 0]
    ):
        notes.append(f"{undated:,} rows with no start were left out.")
        table = table.drop_nulls(["start", "origin"])
    if ended is None:
        table = table.with_columns(pl.col("end").is_not_null().cast(pl.Int8).alias(ENDED))
        going = pl.lit(0, pl.Int8)
    else:
        text = table[ENDED].dtype == pl.String
        going = pl.lit(ONGOING) if text else pl.lit(0, table[ENDED].dtype)
        if unexplained := table.filter(pl.col("end").is_null(), pl.col(ENDED) != going).height:
            raise ValueError(f"{unexplained:,} rows have ended, but have no {end}.")
    if bad := table.filter(
        (pl.col("end") < pl.col("start")) | (pl.col("start") < pl.col("origin"))
    ).height:
        notes.append(f"{bad:,} rows that end before they start were left out.")
        table = table.filter(
            (pl.col("end") >= pl.col("start")).fill_null(True), pl.col("start") >= pl.col("origin")
        )
    if table.is_empty():
        raise ValueError("No rows have usable dates.")

    if as_at is None:
        last = max(d for d in (table["start"].max(), table["end"].max()) if d is not None)
        notes.append(
            f"Taken as at {last}, the latest date in the data. Pass as_at= to choose another."
        )
    else:
        last = as_date("as_at", as_at)
    if later := table.filter(pl.col("start") > last).height:
        notes.append(f"{later:,} rows that start after {last} were left out.")
    after = pl.col("end").is_null() | (pl.col("end") > last)
    table = table.filter(pl.col("start") <= last).with_columns(
        pl.when(after).then(going).otherwise(ENDED).alias(ENDED),
        pl.when(after).then(pl.lit(last)).otherwise("end").alias("end"),
    )
    if observed_from is not None:
        first = as_date("observed_from", observed_from)
        # One that ended on the first day is kept only if it also started then.
        gone = (pl.col("end") <= first) & (pl.col("start") < first)
        if lost := table.filter(gone).height:
            notes.append(f"{lost:,} rows that ended before {first} were left out.")
        table = table.filter(~gone).with_columns(
            pl.max_horizontal("start", pl.lit(first)).alias("start")
        )
    days = DAYS[unit]
    lasted = (pl.col("end") - pl.col("start")).dt.total_days()
    # Seen for no time at all, so it says nothing, unless it ended.
    unseen = (lasted == 0) & (pl.col(ENDED) == going)
    if lost := table.filter(unseen).height:
        notes.append(f"{lost:,} rows that start on the last day were left out.")
    table = table.filter(~unseen)
    if same := table.filter(lasted == 0).height:
        notes.append(f"{same:,} rows end on the day they start, and count as half a day.")
    return table.select(
        "_row",
        (pl.when(lasted == 0).then(_SAME_DAY).otherwise(lasted) / days).alias(TIME),
        ENDED,
        ((pl.col("start") - pl.col("origin")).dt.total_days() / days).alias(ENTRY_NAME),
        pl.col("origin").alias(_CLOCK),
    )


def _ending(column: pl.Series) -> pl.Expr:
    """How each row ended, with a blank read as still going."""
    kept = pl.col(column.name)
    if column.dtype == pl.Boolean or column.dtype == pl.Null:
        return kept.cast(pl.Int8).fill_null(0)
    if column.dtype.is_numeric():
        return kept.fill_null(0)
    text = kept.cast(pl.String).str.strip_chars()
    going = (text == "") | text.str.to_lowercase().is_in([ONGOING, "no", "n", "false", "0"])
    return pl.when(going.fill_null(True)).then(pl.lit(ONGOING)).otherwise(text)


def _check_subjects(table: pl.DataFrame, subject: str, clocked: bool, notes: list[str]) -> None:
    """Look for rows of one subject that overlap, or that should have shared a clock."""
    repeated = table.filter(pl.col(subject).is_duplicated() & pl.col(subject).is_not_null())
    if repeated.is_empty():
        return
    if not clocked:
        notes.append(
            f"Decision needed: some of {subject} have several rows, and each row is taken as a new "
            "start. If a row carries on from the one before, pass origin= (or entry= with times), "
            "so that its clock does not start again."
        )
        return
    entry = pl.col(ENTRY_NAME)
    ordered = repeated.with_columns(_from=entry, _to=entry + pl.col(TIME)).sort(subject, "_from")
    before = pl.col("_to").shift(1).over(subject, _CLOCK)
    if overlaps := ordered.filter(before > pl.col("_from") + 1e-9).height:
        notes.append(
            f"Decision needed: {overlaps:,} rows overlap an earlier one of the same {subject}, so "
            "that time counts twice. Each row should start where the one before stops."
        )
