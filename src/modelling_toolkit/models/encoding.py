"""Turn a table into aligned model inputs.

Everything here is learned from training data and stored as plain JSON. New data is matched to it,
so it may have columns missing, in another order or of another type, and categories never seen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.data.clean import MISSING_SUFFIX, as_text, tidy_values

MAX_LEVELS = 1000
# New rows from the same source go past the training range now and then. Give a note only when so
# many would rarely do so by chance.
_SURPRISING = 0.001
# Numbers closer to zero than this are read as zero. Real measurements never are, but corrupt ones
# can be near 1e-312, where dividing by the gap between two of them overflows.
_ZERO = 1e-100


@dataclass(frozen=True)
class Encoding:
    """What was learned about each feature.

    numeric: median, whether values were missing, range, and number of values.
    categorical: levels, most common first, and whether values were missing.
    """

    numeric: dict[str, dict[str, Any]]
    categorical: dict[str, dict[str, Any]]

    @property
    def features(self) -> list[str]:
        return [*self.numeric, *self.categorical]


@dataclass(frozen=True)
class Inputs:
    """Aligned inputs: floats with NaN for missing, and level numbers with -1 for unknown."""

    numeric: dict[str, np.ndarray]
    codes: dict[str, np.ndarray]
    n_rows: int

    def take(self, rows: np.ndarray) -> Inputs:
        return Inputs(
            {name: values[rows] for name, values in self.numeric.items()},
            {name: values[rows] for name, values in self.codes.items()},
            int(rows.sum()),
        )


def learn_encoding(frame: pl.DataFrame, features: list[str]) -> tuple[Encoding, list[str]]:
    numeric: dict[str, dict[str, Any]] = {}
    categorical: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    for name in features:
        column = frame[name]
        if name.removesuffix(MISSING_SUFFIX) != name:
            continue  # engines derive these from the column itself, so new data need not have them
        if column.dtype.is_nested():
            notes.append(f"{name}: left out, because {column.dtype.base_type()} is not supported.")
        elif column.drop_nulls().n_unique() + (column.null_count() > 0) < 2:
            notes.append(f"{name}: left out, because it does not vary in the training data.")
        elif _is_categorical(column.dtype):
            counts = column.drop_nulls().cast(pl.String).alias("level").value_counts().sort(
                ["count", "level"], descending=[True, False]
            )  # fmt: skip
            if counts.height > MAX_LEVELS:
                notes.append(f"{name}: only the {MAX_LEVELS:,} most common levels are used.")
            categorical[name] = {
                "levels": counts["level"].head(MAX_LEVELS).to_list(),
                "missing": column.null_count() > 0 or counts.height > MAX_LEVELS,
            }
        else:
            values = as_float(column)
            if values.drop_nulls().n_unique() + (values.null_count() > 0) < 2:
                notes.append(f"{name}: left out, because every value is zero or too close to it.")
                continue
            median = values.median()
            numeric[name] = {
                "median": 0.0 if median is None else median,
                "missing": values.null_count() > 0,
                "low": values.min(),
                "high": values.max(),
                "count": len(values) - values.null_count(),
            }
    if not numeric and not categorical:
        raise ValueError("There are no usable features.")
    return Encoding(numeric, categorical), notes


def encode(frame: pl.DataFrame, encoding: Encoding) -> tuple[Inputs, list[str]]:
    """Match a table to what was learned, and describe anything that did not fit."""
    absent = [name for name in encoding.features if name not in frame.columns]
    notes = [f"Columns absent, so treated as missing: {', '.join(absent)}."] if absent else []
    frame = tidy_values(frame.select([n for n in encoding.features if n not in absent]))
    n_rows = frame.height

    numeric = {}
    for name, learned in encoding.numeric.items():
        if name in absent:
            numeric[name] = np.full(n_rows, np.nan)
            continue
        values = as_float(frame[name])
        if lost := values.null_count() - frame[name].null_count():
            notes.append(f"{name}: {lost:,} values are not numbers, so treated as missing.")
        notes += _outside_range(values, learned)
        numeric[name] = values.to_numpy().astype(float)

    codes = {}
    for name, learned in encoding.categorical.items():
        if name in absent:
            codes[name] = np.full(n_rows, -1, dtype=np.int32)
            continue
        text = as_text(frame[name])
        levels = learned["levels"]
        found = text.replace_strict(
            levels, list(range(len(levels))), default=-1, return_dtype=pl.Int32
        ).fill_null(-1)
        if unseen := int(((found == -1) & text.is_not_null()).sum()):
            notes.append(f"{name}: {unseen:,} rows have levels not seen in training.")
        codes[name] = found.to_numpy()
    return Inputs(numeric, codes, n_rows), notes


def _outside_range(values: pl.Series, learned: dict[str, Any]) -> list[str]:
    """Say if more values are beyond either end of the training data than chance would explain.

    If new and training rows came from the same source, the ``k`` largest of them all would be new
    with a probability of about ``share ** k``, where ``share`` is the share of rows that are new.
    """
    if learned.get("low") is None:  # nothing but gaps, or a model saved before this was recorded
        return []
    known = len(values) - values.null_count()
    share = known / (known + learned["count"])
    notes = []
    for beyond, side, end in (
        (values < learned["low"], "below", learned["low"]),
        (values > learned["high"], "above", learned["high"]),
    ):
        rows = int(beyond.sum())
        if rows and share**rows < _SURPRISING:
            notes.append(
                f"{values.name}: {rows:,} rows are {side} {end:g}, the "
                f"{'lowest' if side == 'below' else 'highest'} value in training, and are treated "
                "like it."
            )
    return notes


def _is_categorical(dtype: pl.DataType) -> bool:
    return dtype in (pl.String, pl.Categorical, pl.Enum)


def as_float(column: pl.Series) -> pl.Series:
    """Any column as decimals, with gaps where a value is not a number."""
    if column.dtype in (pl.Date, pl.Datetime):
        return column.cast(pl.Datetime("us")).dt.epoch("us").cast(pl.Float64) / 86_400e6
    if column.dtype.is_temporal():
        column = column.to_physical()
    if _is_categorical(column.dtype):
        column = column.cast(pl.String)
    values = column.cast(pl.Float64, strict=False)
    return values.set(values.abs() < _ZERO, 0.0)
