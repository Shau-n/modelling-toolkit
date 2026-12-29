"""MakeExposure: cut policies or loans into periods, with the time at risk and events in each."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import fingerprint
from modelling_toolkit.core.checks import (
    as_date,
    expect_columns,
    expect_dates,
    expect_one_of,
)
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.data.load import LoadData
from modelling_toolkit.data.source import Source, read_source

PERIODS = {"month": "1mo", "quarter": "1q", "half": "6mo", "year": "1y"}
PERIOD, ELAPSED, EXPOSURE, EVENTS = "period", "elapsed", "exposure", "events"
_YEAR = 365.25  # days
# With fewer claims than this to judge a delay, one late report would change the whole pattern
_FEWEST_CLAIMS = 30
_COMPLETE = 0.995  # periods at least this complete are not worth a mention


def MakeExposure(
    source: Source,
    *,
    start: str,
    as_at: date | str,
    end: str | None = None,
    event: str | None = None,
    claims: Source | None = None,
    subject: str | None = None,
    reported: str | None = None,
    every: str | None = "quarter",
    elapsed: str | None = None,
    most_elapsed: int | None = None,
    by: Sequence[str] | None = None,
    observed_from: date | str | None = None,
    keep: Sequence[str] = (),
    day_first: bool = True,
    name: str | None = None,
) -> Dataset:
    """Cut each policy, loan or person into periods, to model how often something happens.

    For example, ``MakeExposure("policies.csv", start="Start", end="End", claims="claims.csv",
    event="AccidentDate", subject="PolicyNo", as_at="2026-06-30")``.

    The result is a ``Dataset`` with ``period`` (the first day of each), ``exposure`` in years, and
    ``events``, which is the target. ``CleanData``, ``SplitData`` and ``FitModel`` work on it like
    any other.

    An event belongs to the period with its date. One on the last day of cover still counts.

    Args:
        source: one row for each policy: a file, a frame or a ``Dataset``.
        start: the column with the first day of cover.
        as_at: the date that the data was taken. Cover and events after it are not counted.
        end: the column with the date that cover stopped. Leave it empty if it had not.
        event: the column with the date of the event. It is in ``claims`` if you pass that, or else
            in ``source``.
        claims: a table with one row for each event, if a policy can have several.
        subject: the column that names each policy. ``claims`` needs it too.
        reported: the column with the date that each claim was reported. Recent claims are often
            not reported yet, so recent exposure is reduced to match.
        every: "month", "quarter", "half" or "year". None does not cut by date.
        elapsed: "month" or "year" also cuts each time that a whole one has passed since ``start``,
            and adds the column ``elapsed``: how many have passed.
        most_elapsed: put this many and above together.
        by: add up exposure and events for each combination of these columns. The default keeps a
            row for each policy and period, with every column.
        observed_from: the date that the records of events begin. Cover before it is not counted.
        keep: as in ``LoadData``. Columns in ``by`` are always kept.
        day_first: read 01/02/2024 as 1 February when a column's values allow both readings.
        name: a label for messages. The default is the file name.
    """
    if every is not None:
        expect_one_of("every", every, PERIODS)
    if elapsed is not None:
        expect_one_of("elapsed", elapsed, ("month", "year"))
    if every is None and elapsed is None:
        raise ValueError("Name every= or elapsed=, to say how to cut the time.")
    if most_elapsed is not None and elapsed is None:
        raise ValueError("most_elapsed= limits the groups that elapsed= makes, so name that too.")
    if event is None:
        raise ValueError("Name event=, the column with the date of each event.")
    if claims is not None and subject is None:
        raise ValueError("Name subject=, the column that is in both the policies and the claims.")

    notes: list[str] = []
    frame, label = read_source(source, day_first, notes, "exposure")
    by = [by] if isinstance(by, str) else None if by is None else list(by)
    keep = [keep] if isinstance(keep, str) else list(keep)
    own = [start, end, subject, *(by or ())]
    own += [event, reported] if claims is None else []
    expect_columns([n for n in own if n is not None], frame.columns)
    dates = [n for n in (start, end, *((event, reported) if claims is None else ())) if n]
    made = [EXPOSURE, EVENTS, *([PERIOD] if every else []), *([ELAPSED] if elapsed else [])]
    others = [n for n in frame.columns if n not in dates] if by is None else by
    if clash := [n for n in made if n in others]:
        raise ValueError(
            f"The data has other columns called {', '.join(clash)}. Rename them, because the "
            "result uses those names."
        )
    last = as_date("as_at", as_at)
    first = None if observed_from is None else as_date("observed_from", observed_from)
    cover = _read_cover(frame, start, end, first, last, notes)
    if claims is None:
        events = _dates_of(frame, event, reported).with_row_index("_row").drop_nulls("_event")
    else:
        events = _read_claims(claims, frame, subject, event, reported, day_first, notes)
    events = events.with_columns(pl.col("_row").cast(pl.UInt32))
    pieces = _cut(cover, every, elapsed).with_row_index("_piece")
    placed = _place(events, cover, pieces, first, last, notes)
    pieces = pieces.join(
        placed.group_by("_piece").len(EVENTS), on="_piece", how="left", maintain_order="left"
    )
    exposure = (pl.col("_until") - pl.col("_since")).dt.total_days() / _YEAR
    pieces = pieces.with_columns(pl.col(EVENTS).fill_null(0).cast(pl.Int64), exposure=exposure)
    if reported is not None:
        pieces = _allow_for_late(pieces, placed, last, every, notes)

    columns = [*([PERIOD] if every else []), *([ELAPSED] if elapsed else [])]
    if most_elapsed is not None:
        pieces = pieces.with_columns(pl.col(ELAPSED).clip(upper_bound=most_elapsed))
    rest = frame.with_row_index("_row").select("_row", *others)
    table = pieces.select("_row", *columns, EXPOSURE, EVENTS).join(
        rest, on="_row", maintain_order="left"
    )
    if by is None:
        table = table.drop("_row")
    else:
        groups = [*columns[:1], *by, *columns[1:]]
        table = table.group_by(groups).agg(pl.col(EXPOSURE, EVENTS).sum()).sort(groups)

    for note in notes:
        announce(f"  note: {note}")
    left_out = source.roles.excluded if isinstance(source, Dataset) else ()
    data = LoadData(
        table, EVENTS, exposure=EXPOSURE, time=PERIOD if every else None,
        group=subject if by is None and subject else None,
        exclude=[n for n in left_out if n in table.columns and n not in (*keep, *(by or ()))],
        keep=list(dict.fromkeys([*keep, *(n for n in by or () if n != subject)])),
        name=name or label,
    )  # fmt: skip
    return Dataset(
        name=data.name, stage=data.stage, fingerprint=fingerprint("exposure", data.fingerprint),
        roles=replace(data.roles), n_rows=data.n_rows, columns=data.columns,
        notes=[*notes, *data.notes], frame=data.frame,
    )  # fmt: skip


def _dates_of(frame: pl.DataFrame, event: str, reported: str | None) -> pl.DataFrame:
    expect_dates(frame, (event, reported))
    known = pl.lit(None, pl.Date) if reported is None else pl.col(reported).cast(pl.Date)
    return frame.select(pl.col(event).cast(pl.Date).alias("_event"), known.alias("_reported"))


def _read_cover(
    frame: pl.DataFrame, start: str, end: str | None, first: date | None, last: date,
    notes: list[str],
) -> pl.DataFrame:  # fmt: skip
    """The dates each row was covered and watched, with rows that have none left out."""
    expect_dates(frame, (start, end))
    ends = pl.lit(None, pl.Date) if end is None else pl.col(end).cast(pl.Date)
    cover = frame.select(
        pl.int_range(pl.len(), dtype=pl.UInt32).alias("_row"),
        pl.col(start).cast(pl.Date).alias("_start"),
        ends.alias("_end"),
    )
    begins, ends = pl.col("_start"), pl.col("_end")
    for wrong, why in (
        (begins.is_null(), f"rows with no {start}"),
        ((ends <= begins).fill_null(False), f"rows that end on or before the day of {start}"),
    ):
        if count := cover.filter(wrong).height:
            notes.append(f"{count:,} {why} were left out.")
            cover = cover.filter(~wrong)
    cover = cover.with_columns(
        _since=begins if first is None else pl.max_horizontal(begins, pl.lit(first)),
        # Cover on the day that the data was taken has been seen
        _until=pl.min_horizontal(ends, pl.lit(last + timedelta(days=1))),
    )
    unseen = pl.col("_since") >= pl.col("_until")
    if count := cover.filter(unseen).height:
        when = f"after {last}" if first is None else f"before {first} or after {last}"
        notes.append(f"{count:,} rows with cover only {when} were left out.")
        cover = cover.filter(~unseen)
    if cover.is_empty():
        raise ValueError("No rows have cover on or before as_at.")
    return cover


def _read_claims(
    claims: Source, frame: pl.DataFrame, subject: str, event: str, reported: str | None,
    day_first: bool, notes: list[str],
) -> pl.DataFrame:  # fmt: skip
    """Each event with the rows of its policy. A policy can have a row for each renewal."""
    table, _ = read_source(claims, day_first, notes, "claims")
    expect_columns([n for n in (subject, event, reported) if n], table.columns)
    owners = frame.select(pl.col(subject).cast(pl.String).alias("_subject")).with_row_index("_row")
    dated = _dates_of(table, event, reported).with_columns(
        table[subject].cast(pl.String).alias("_subject")
    )
    if undated := dated["_event"].null_count():
        notes.append(f"{undated:,} claims with no {event} were left out.")
        dated = dated.drop_nulls("_event")
    dated = dated.with_row_index("_claim")
    found = dated.join(owners, on="_subject", how="inner")
    if lost := dated.height - found["_claim"].n_unique():
        notes.append(f"{lost:,} claims have a {subject} that is not among the policies.")
    if lost and found.is_empty():
        raise ValueError(f"No claim has a {subject} that is among the policies.")
    return found.drop("_subject")


def _cut(cover: pl.DataFrame, every: str | None, elapsed: str | None) -> pl.DataFrame:
    """One row for each stretch of cover, in one period and after one time elapsed."""
    pieces = cover
    if elapsed is not None:
        step = {"month": "mo", "year": "y"}[elapsed]
        begins, until = pl.col("_start"), pl.col("_until")
        months = (until.dt.year() - begins.dt.year()) * 12 + until.dt.month() - begins.dt.month()
        most = months if elapsed == "month" else months // 12 + 1
        birthday, next_one = (
            begins.dt.offset_by(pl.format("{}" + step, pl.col(ELAPSED) + more)) for more in (0, 1)
        )
        pieces = pieces.with_columns(pl.int_ranges(0, most.cast(pl.Int64) + 1).alias(ELAPSED))
        pieces = pieces.explode(ELAPSED).with_columns(
            _since=pl.max_horizontal("_since", birthday), _until=pl.min_horizontal(until, next_one)
        )
        pieces = pieces.filter(pl.col("_since") < pl.col("_until"))
    if every is not None:
        length = PERIODS[every]
        first = pl.col("_since").dt.truncate(length)
        last = pl.col("_until").dt.offset_by("-1d").dt.truncate(length)
        pieces = pieces.with_columns(pl.date_ranges(first, last, length).alias(PERIOD))
        pieces = pieces.explode(PERIOD).with_columns(
            _since=pl.max_horizontal("_since", PERIOD),
            _until=pl.min_horizontal("_until", pl.col(PERIOD).dt.offset_by(length)),
        )
    return pieces.sort("_row", "_since")


def _place(
    events: pl.DataFrame, cover: pl.DataFrame, pieces: pl.DataFrame, first: date | None,
    last: date, notes: list[str],
) -> pl.DataFrame:  # fmt: skip
    """The stretch of cover that each event falls in."""
    event = pl.col("_event")
    if "_claim" not in events.columns:
        events = events.with_row_index("_claim")
    total = events["_claim"].n_unique()
    if later := events.filter(event > last)["_claim"].n_unique():
        notes.append(f"{later:,} events after {last} were left out.")
    events = events.filter(event <= last)
    if unknown := events.filter(pl.col("_reported") > last)["_claim"].n_unique():
        notes.append(f"{unknown:,} events reported after {last} were left out.")
    events = events.filter((pl.col("_reported") <= last).fill_null(True))
    before = events.filter(event < first)["_claim"].n_unique() if first is not None else 0
    if before:
        notes.append(f"{before:,} events before {first} were left out.")
        events = events.filter(event >= first)
    remaining = events["_claim"].n_unique()

    placed = events.sort("_event").join_asof(
        pieces.select("_row", "_since", "_until", "_piece").sort("_since"),
        left_on="_event", right_on="_since", by="_row", check_sortedness=False,
    ).filter(event <= pl.col("_until"))  # fmt: skip
    # With a row for each renewal, the last day of one is the first day of the next. The later wins.
    placed = placed.sort("_claim", "_since", maintain_order=True).unique(
        "_claim", keep="last", maintain_order=True
    )
    if outside := remaining - placed.height:
        notes.append(f"{outside:,} of {total:,} events are outside the time covered, and were left "
                     "out.")  # fmt: skip
    return placed


# --- Claims not reported yet ----------------------------------------------------------------------


def _allow_for_late(
    pieces: pl.DataFrame, placed: pl.DataFrame, last: date, every: str | None, notes: list[str]
) -> pl.DataFrame:
    """Reduce exposure by the share of claims that would have been reported by ``last``.

    Then the claims reported so far, over this exposure, give the rate of all claims.
    """
    waits = placed.select(
        delay=(pl.col("_reported") - pl.col("_event")).dt.total_days(),
        room=(pl.lit(last) - pl.col("_event")).dt.total_days(),
    )
    if missing := waits["delay"].null_count():
        notes.append(f"{missing:,} events have no date reported, so they do not show how long "
                     "reports take.")  # fmt: skip
    waits = waits.drop_nulls()
    if wrong := waits.filter(pl.col("delay") < 0).height:
        notes.append(f"{wrong:,} events were reported before they happened, and were taken as "
                     "reported on the day.")  # fmt: skip
    waits = waits.with_columns(pl.col("delay").clip(lower_bound=0))
    if waits.height < _FEWEST_CLAIMS:
        raise ValueError(
            f"Only {waits.height} events have a date reported, which is too few to tell how long "
            f"reports take. It needs {_FEWEST_CLAIMS}. Leave out reported=, and set as_at= early "
            "enough for claims to be complete."
        )
    share = reported_by(waits["delay"].to_numpy(), waits["room"].to_numpy())
    total = np.concatenate([[0.0], np.cumsum(share)])  # of the share, over each day since

    def up_to(days: pl.Series) -> np.ndarray:
        """The sum of the share reported, for events from today back to this many days ago."""
        days = days.to_numpy()
        inside = np.minimum(days, len(share))
        return total[inside] + np.maximum(days - len(share), 0)

    day_after = pl.lit(last + timedelta(days=1))
    rooms = pieces.select(
        oldest=(day_after - pl.col("_since")).dt.total_days(),
        newest=(day_after - pl.col("_until")).dt.total_days(),
    )
    seen = pl.Series(up_to(rooms["oldest"]) - up_to(rooms["newest"])) / _YEAR
    before = pieces[EXPOSURE]
    pieces = pieces.with_columns(seen.alias(EXPOSURE))
    key = pl.col(PERIOD) if every else pl.col("_until").dt.truncate("1y").alias(PERIOD)
    shares = pieces.with_columns(_whole=before).group_by(key).agg(
        pl.col(EXPOSURE).sum() / pl.col("_whole").sum()
    ).filter(pl.col(EXPOSURE) < _COMPLETE).sort(PERIOD, descending=True)  # fmt: skip
    if shares.height:
        listed = ", ".join(f"{share:.0%} from {when}" for when, share in shares.head(4).iter_rows())
        notes.append(
            f"Recent claims are incomplete, so exposure was reduced to match. Estimated share "
            f"reported: {listed}. {len(share) - 1:,} days is taken as the longest that a report "
            "can take."
        )
    return pieces


def reported_by(delay: np.ndarray, room: np.ndarray) -> np.ndarray:
    """The share of events reported within 0, 1, 2 and so on days.

    Only events with ``room`` for a delay can show it: one from last week cannot have been reported
    after a month. So each day compares events that had room for it (Lynden-Bell, 1971). This is the
    chain ladder, by day. It learns how long reports take, and not how many events there were.
    """
    longest = int(delay.max())
    counts = np.bincount(delay, minlength=longest + 1)
    by_room = np.sort(room)
    # Events with room for each delay, that were reported within it
    days = np.arange(longest + 1)
    within = np.cumsum(counts)
    small_room = np.searchsorted(by_room, days, side="left")  # these were all reported within it
    at_risk = within - small_room
    usable = np.flatnonzero(at_risk >= min(_FEWEST_CLAIMS, len(delay)))
    longest = int(usable.max()) if len(usable) else 0
    late = counts[1 : longest + 1] / np.maximum(at_risk[1 : longest + 1], 1)
    return np.append(np.cumprod((1 - late)[::-1])[::-1], 1.0)
