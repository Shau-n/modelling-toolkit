"""Catch a wrong input or a misspelt name at the start, and say what to do instead."""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date, datetime
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import polars as pl

from modelling_toolkit.core.dataset import Dataset

_MOST_LISTED = 30


def expect_dataset(value: Any, step: str) -> None:
    """Stop with directions if a step was given something other than a Dataset."""
    if isinstance(value, Dataset):
        return
    if isinstance(value, (tuple, list)) and any(isinstance(item, Dataset) for item in value):
        raise TypeError(
            f"{step} takes one dataset, but was given {len(value)}. Name each part of a split: "
            "train, test, holdout = SplitData(data)."
        )
    raise TypeError(
        f"{step} takes a dataset from LoadData, not {_kind(value)}. "
        'Start with: data = LoadData(source, target="...").'
    )


def as_frame(source: Any) -> pl.DataFrame:
    """A polars frame from one, a lazy one or a pandas one."""
    if isinstance(source, pl.DataFrame):
        return source
    if isinstance(source, pl.LazyFrame):
        return source.collect()
    if type(source).__module__.partition(".")[0] == "pandas" and hasattr(source, "columns"):
        return pl.from_pandas(source)
    hint = ""
    if isinstance(source, (str, Path)):
        hint = " Read the file first, such as LoadData(path).frame."
    elif isinstance(source, dict):
        hint = " For one row, use pl.DataFrame([row]). For columns, use pl.DataFrame(columns)."
    raise TypeError(f"This takes a polars or pandas frame, not {_kind(source)}.{hint}")


def existing_file(source: str | Path) -> Path:
    path = Path(source).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        raise FileNotFoundError(f"{path.absolute()} is a folder. Name one file in it.")
    beside = [file.name for file in path.parent.iterdir()] if path.parent.is_dir() else []
    hint = did_you_mean(path.name, beside)
    raise FileNotFoundError(f"No file at {path.absolute()}.{hint}")


def expect_columns(names: Iterable[str], columns: list[str]) -> None:
    """Stop if a name is not a column, suggesting the one that was probably meant."""
    unknown = [name for name in names if name not in columns]
    if not unknown:
        return
    listed = ", ".join(map(str, columns[:_MOST_LISTED]))
    if (more := len(columns) - _MOST_LISTED) > 0:
        listed += f" and {more} more"
    raise ValueError(
        f"Not in the data: {unknown}.{did_you_mean(unknown, columns)} Columns: {listed}."
    )


def expect_one_of(name: str, value: Any, options: Iterable[str]) -> None:
    """Stop if an option has a value that it cannot take."""
    options = list(options)
    if value not in options:
        hint = did_you_mean(value, options) if isinstance(value, str) else ""
        raise ValueError(f"{name} must be one of {', '.join(options)}, not {value!r}.{hint}")


def read_date(name: str, text: str) -> date:
    """A date typed as text. Only one order is read, because 01/02/2024 could be either."""
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        raise ValueError(
            f"{name} must be a date written as year-month-day, such as '2024-07-01', not {text!r}."
        ) from None


def as_date(name: str, value: date | str) -> date:
    """An option that takes a date, or a date typed as text."""
    if isinstance(value, str):
        return read_date(name, value)
    return value.date() if isinstance(value, datetime) else value


def expect_dates(frame: pl.DataFrame, names: Iterable[str | None]) -> None:
    """Stop if a column that was named for its dates does not hold any."""
    for name in names:
        if name is not None and frame[name].dtype not in (pl.Date, pl.Datetime, pl.Null):
            raise ValueError(
                f"{name} should hold dates, not {frame[name].dtype}. Dates in a file are read by "
                f'themselves. In a table, use pl.col("{name}").str.to_date().'
            )


def did_you_mean(names: str | Iterable[str], options: Iterable[str]) -> str:
    """A sentence with the closest option to each name, or nothing if none is close."""
    plain: dict[str, str] = {}
    for option in options:
        plain.setdefault(_plain(option), option)
    found = []
    for name in [names] if isinstance(names, str) else names:
        # Ignoring case, spaces and punctuation finds "claimcost" for "Claim Cost" at once
        found += [
            plain[match]
            for match in get_close_matches(_plain(name), sorted(plain), n=1, cutoff=0.7)
        ]
    return f" Did you mean {', '.join(map(repr, dict.fromkeys(found)))}?" if found else ""


def _plain(name: Any) -> str:
    return re.sub(r"[\W_]+", "", str(name)).lower()


def _kind(value: Any) -> str:
    name = type(value).__name__
    return f"{'an' if name[0].lower() in 'aeiou' else 'a'} {name}"
