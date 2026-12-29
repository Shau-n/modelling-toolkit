"""AdjustAmounts: put amounts in the money of one date, and allow for claims that still grow."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import fingerprint, fingerprint_frame
from modelling_toolkit.core.checks import (
    as_date,
    as_frame,
    expect_columns,
    expect_dataset,
    expect_dates,
    read_date,
)
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.data.profile import profile_frame

_YEAR = 365.25
_LITTLE = 0.3  # below this share, the amount so far says little about the final one
_LABEL = re.compile(r"(\d{4})(?:Q([1-4])|-(\d{2}))?")


def AdjustAmounts(
    data: Dataset,
    *,
    inflation: float | Mapping[Any, float] | pl.DataFrame | None = None,
    to: date | str | None = None,
    developed: Mapping[Any, float] | pl.DataFrame | None = None,
    columns: Sequence[str] | None = None,
    date: str | None = None,
) -> Dataset:
    """Make amounts from different years comparable, before a model is fitted to them.

    Without this, a model learns the prices of the training years, and is too low for later ones.
    Use it on the result of ``LoadData``, before ``CleanData`` and ``SplitData``::

        data = LoadData("claims.csv", target="Cost", time="AccidentDate")
        data = AdjustAmounts(data, inflation=0.04, to="2026-06-30")

    Nothing is estimated from your data: rising prices and a changing mix of claims look alike, so
    you say how much is inflation. Predictions are then in the money of ``to``. Give new data the
    same options, with the same ``to``, before you test the model on it.

    Args:
        data: the result of ``LoadData``.
        inflation: a rate for each year, such as 0.04, or an index: a dictionary from years or
            dates to its level, such as ``{2023: 132.6, 2024: 138.0}``, or a table with those two
            columns. The level for a year is taken as that of the middle of the year.
        to: the date whose money to use. The default is the latest date in the data.
        developed: the share of its final cost that each period has reached so far, as a
            dictionary such as ``{2024: 0.8, 2025: 0.5}``, or ``reserves.by_origin``. The target is
            divided by it. Periods that are not in it are taken as final.
        columns: the amounts to put in the money of ``to``. The default is the target. Name others
            too if they are money, such as ``["Cost", "SumInsured"]``.
        date: the column with the date of each amount. The default is the time column.
    """
    expect_dataset(data, "AdjustAmounts")
    if data.stage != "loaded":
        raise ValueError(
            f"This is the {data.stage} set. Adjust the result of LoadData, before CleanData and "
            "SplitData, so that every part is adjusted in the same way."
        )
    if inflation is None and developed is None:
        raise ValueError("Name inflation= or developed=, to say what to adjust for.")
    if inflation is None and (to is not None or columns is not None):
        raise ValueError("to= and columns= are only for inflation=.")
    target, when = data.roles.target, date or data.roles.time
    if when is None:
        raise ValueError("Name date=, the column with the date of each amount.")
    if target is None and (columns is None or developed is not None):
        raise ValueError("The data has no target. Pass target= to LoadData.")
    columns = [columns] if isinstance(columns, str) else list(columns or [target])
    expect_columns([when, *columns], data.columns)
    frame = data.frame
    expect_dates(frame, [when])
    for name in dict.fromkeys([*columns, *([target] if developed is not None else [])]):
        if not frame[name].dtype.is_numeric():
            raise ValueError(f"{name} is not an amount, so it cannot be adjusted.")
    dates = frame[when].cast(pl.Date)
    notes = []
    if undated := dates.null_count():
        notes.append(f"{undated:,} rows with no {when} were left as they are.")
    if inflation is not None:
        last = as_date("to", to) if to is not None else dates.max()
        factor = _growth(dates, inflation, last)
        frame = frame.with_columns(pl.col(name) * factor for name in columns)
        rate = f" at {inflation:.4g} a year" if isinstance(inflation, (int, float)) else ""
        chosen = "" if to is not None else ", the latest date. Pass to= to choose another"
        notes.append(f"{', '.join(columns)} put in the money of {last}{rate}{chosen}.")
    if developed is not None:
        share = _share_of(dates, developed)
        frame = frame.with_columns(pl.col(target) / share)
        notes.append(
            f"{target} divided by the share developed so far, for {int((share < 1).sum()):,} rows."
        )
        if low := int((share < _LITTLE).sum()):
            notes.append(
                f"{low:,} rows are less than {_LITTLE:.0%} developed. Their final cost is mostly a "
                "guess, so consider leaving them out."
            )
    for note in notes:
        announce(f"  note: {note}")
    changed = sorted({*columns, *([target] if developed is not None else [])})
    return Dataset(
        name=data.name, stage=data.stage,
        fingerprint=fingerprint(
            "adjusted", data.fingerprint, fingerprint_frame(frame.select(changed))
        ),
        roles=replace(data.roles), n_rows=data.n_rows, columns=data.columns,
        notes=[*data.notes, *notes], profile=profile_frame(frame), frame=frame,
    )  # fmt: skip


def _growth(dates: pl.Series, inflation: Any, last: date) -> pl.Series:
    """What to multiply an amount of each date by."""
    days = dates.cast(pl.Int32).to_numpy().astype(float)  # NaN if there is no date
    end = float((last - date(1970, 1, 1)).days)
    if isinstance(inflation, (int, float)) and not isinstance(inflation, bool):
        if not -0.5 < inflation < 1:
            raise ValueError(f"inflation is a share for each year, such as 0.04, not {inflation}.")
        growth = (1 + inflation) ** ((end - days) / _YEAR)
    else:
        places, levels = _read_index(inflation)
        first, final = np.nanmin([np.nanmin(days), end]), np.nanmax([np.nanmax(days), end])
        # A yearly average covers its whole year, so half a year each side of the middle is allowed
        room = _YEAR / 2 + 1
        if first < places[0] - room or final > places[-1] + room:
            low, high = (date(1970, 1, 1) + timedelta(days=d) for d in (int(first), int(final)))
            raise ValueError(f"The index does not cover {low} to {high}, which the data needs.")
        growth = np.exp(
            np.interp(end, places, np.log(levels)) - np.interp(days, places, np.log(levels))
        )
    return pl.Series(np.where(np.isnan(days), 1.0, growth))


def _read_index(index: Any) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(index, Mapping):
        table = as_frame(index)
        if table.width != 2:
            raise ValueError("An index should have two columns: the date or year, and its level.")
        index = dict(table.iter_rows())
    if len(index) < 2:
        raise ValueError("An index needs at least two dates.")
    points = sorted((_day_of(when), float(level)) for when, level in index.items())
    places, levels = (np.array(each) for each in zip(*points, strict=True))
    if not np.isfinite(levels).all() or levels.min() <= 0:
        raise ValueError("The levels of an index must be above 0.")
    return places, levels


def _day_of(when: Any) -> float:
    if isinstance(when, int) or (isinstance(when, str) and when.isdigit()):
        when = date(int(when), 7, 1)
    elif isinstance(when, str):
        when = read_date("The index", when)
    elif isinstance(when, datetime):
        when = when.date()
    return float((when - date(1970, 1, 1)).days)


def _share_of(dates: pl.Series, developed: Any) -> pl.Series:
    """The share of the final cost that each row has reached, from the period of its date."""
    if not isinstance(developed, Mapping):
        table = as_frame(developed)
        expect_columns(["origin", "developed"], table.columns)
        developed = dict(table.select("origin", "developed").iter_rows())
    shares = {_last_month(when): float(share) for when, share in developed.items()}
    if not shares or not all(share > 0 for share in shares.values()):
        raise ValueError("developed must hold shares above 0, such as {2024: 0.8, 2025: 0.5}.")
    ends = sorted(shares)
    # Periods are named by when they end, so the gap between two names is how long one is
    gaps = {after - before for before, after in zip(ends, ends[1:], strict=False)}
    if len(gaps) > 1:
        raise ValueError("The periods in developed must follow each other, with none missing.")
    text = str(next(iter(developed)))
    span = gaps.pop() if gaps else 12 if text.isdigit() else 3 if "Q" in text else 1
    months = {end - back: shares[end] for end in ends for back in range(span)}
    month = dates.dt.year().cast(pl.Int64) * 12 + dates.dt.month().cast(pl.Int64) - 1
    return month.replace_strict(months, default=1.0, return_dtype=pl.Float64).fill_null(1.0)


def _last_month(when: Any) -> int:
    """The last month of a period such as 2024, "2024Q1" or "2024-06", counted from year 0."""
    found = _LABEL.fullmatch(str(when))
    if not found:
        raise ValueError(
            f"developed has a period {when!r}. Use names such as 2024, '2024Q1' or '2024-06'."
        )
    year, quarter, month = found.groups()
    last = int(quarter) * 3 if quarter else int(month) if month else 12
    return int(year) * 12 + last - 1
