"""Early metadata: one row of facts per column."""

from __future__ import annotations

from typing import Any

import polars as pl


def profile_frame(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """Describe each column. Values are JSON-friendly so the result can be cached."""
    return [_profile_column(column) for column in frame.get_columns()]


def _profile_column(column: pl.Series) -> dict[str, Any]:
    dtype = column.dtype
    is_number = dtype.is_numeric()
    has_range = is_number or dtype.is_temporal()
    values = column.drop_nulls()
    top = None
    if len(values) and not dtype.is_nested():
        top = values.alias("value").value_counts(sort=True)["value"][0]
    return {
        "column": column.name,
        "dtype": str(dtype.base_type()),
        "missing": column.null_count() / len(column) if len(column) else 0.0,
        "distinct": None if dtype.is_nested() else values.n_unique(),
        "min": _text(values.min()) if has_range else None,
        "mean": _number(values.mean()) if is_number else None,
        "max": _text(values.max()) if has_range else None,
        "zeros": _number((values == 0).mean()) if is_number else None,
        "most_common": _text(top),
    }


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _number(value: Any) -> float | None:
    return None if value is None else float(value)
