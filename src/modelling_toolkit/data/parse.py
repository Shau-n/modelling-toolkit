"""Work out the types of columns that arrived as text."""

from __future__ import annotations

import polars as pl

# "None" and "nil" are left out on purpose: they are often real categories.
NULL_TOKENS = ("", "na", "n/a", "#n/a", "null", "nan", "nat", ".")

_LEADING_ZERO = r"^[+-]?0\d+$"
_FORMATTED_NUMBER = r"^[+-]?[$£€]?\s?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$"
# A year needs four digits, so that version 1.2.131 is not a date in the year 131. Two digits are
# accepted only in 31/01/24 and 31-Jan-24, because 24-01-31 has no single common reading.
_FULL_YEAR = r"^(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/. ]([A-Za-z]{3}|\d{1,2})[-/. ]\d{4})([T ]|$)"
_SHORT_YEAR = r"^\d{1,2}(/\d{1,2}/|[- ][A-Za-z]{3}[- ])\d{2}([T ]|$)"
_UNAMBIGUOUS_DATES = ("%Y-%m-%d", "%Y/%m/%d", "%d-%b-%Y", "%d %b %Y")
_DAY_FIRST_DATES = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y")
_MONTH_FIRST_DATES = ("%m/%d/%Y", "%m-%d-%Y", "%m.%d.%Y")
_TIMES = ("T%H:%M:%S%.f", " %H:%M:%S%.f", " %H:%M", "T%H:%M:%S%.fZ")
_MOSTLY = 0.95


def parse_text_columns(
    frame: pl.DataFrame, *, null_tokens: tuple[str, ...], day_first: bool
) -> tuple[pl.DataFrame, list[str]]:
    """Convert text columns to numbers, dates or booleans where every value agrees."""
    tokens = [token.lower() for token in null_tokens]
    text = [name for name, dtype in frame.schema.items() if dtype == pl.String]
    trimmed = pl.col(text).str.strip_chars()
    if text:
        frame = frame.with_columns(
            pl.when(trimmed.str.to_lowercase().is_in(tokens)).then(None).otherwise(trimmed)
            .name.keep()
        )  # fmt: skip
    notes: list[str] = []
    parsed = [_parse(frame[name], day_first, notes) for name in text]
    return frame.with_columns(parsed), notes


def _parse(column: pl.Series, day_first: bool, notes: list[str]) -> pl.Series:
    values = column.drop_nulls()
    if values.is_empty():
        return column
    if values.str.to_lowercase().is_in(["true", "false"]).all():
        return (column.str.to_lowercase() == "true").alias(column.name)
    if values.str.contains(_LEADING_ZERO).any():
        return column  # an identifier or postcode, where the zeros matter
    for attempt in (_parse_number, _parse_formatted_number):
        if (result := attempt(column)) is not None:
            return result
    if (result := _parse_date(column, values, day_first, notes)) is not None:
        return result
    _note_mostly_numeric(column.name, values, notes)
    return column


def _complete(result: pl.Series, original: pl.Series) -> bool:
    return result.null_count() == original.null_count()


def _parse_number(column: pl.Series) -> pl.Series | None:
    whole = column.cast(pl.Int64, strict=False)
    if _complete(whole, column):
        return whole
    if column.drop_nulls().str.contains(r"^[+-]?\d{16,}$").any():
        return None  # too long for an exact float, so it is an identifier
    decimal = column.cast(pl.Float64, strict=False)
    return decimal if _complete(decimal, column) else None


def _parse_formatted_number(column: pl.Series) -> pl.Series | None:
    """Handle $1,234.50 style values."""
    if not column.drop_nulls().str.contains(_FORMATTED_NUMBER).all():
        return None
    return _parse_number(column.str.replace_all(r"[$£€,\s]", ""))


def _parse_date(
    column: pl.Series, values: pl.Series, day_first: bool, notes: list[str]
) -> pl.Series | None:
    for pattern in (_FULL_YEAR, _SHORT_YEAR):
        if values.head(100).str.contains(pattern).all() and values.str.contains(pattern).all():
            break
    else:
        return None
    short = pattern == _SHORT_YEAR
    preferred, other = _DAY_FIRST_DATES, _MONTH_FIRST_DATES
    if not day_first:
        preferred, other = other, preferred
    for formats in (_UNAMBIGUOUS_DATES, preferred, other):
        for date_format in formats:
            if short:
                if date_format.startswith("%Y"):
                    continue
                date_format = date_format.replace("%Y", "%y")
            if (result := _try_format(column, date_format)) is None:
                continue
            if formats is preferred and _try_format(column, _swap(date_format)) is not None:
                order = "day-first" if day_first else "month-first"
                notes.append(
                    f"{column.name}: dates read as {order}, but they also parse the other way. "
                    f"Pass day_first={not day_first} if that is wrong."
                )
            if short:
                notes.append(f"{column.name}: two-digit years read as 1969 to 2068.")
            return result
    return None


def _swap(date_format: str) -> str:
    """Exchange day and month in a numeric format."""
    return date_format.replace("%d", "?").replace("%m", "%d").replace("?", "%m")


def _try_format(column: pl.Series, date_format: str) -> pl.Series | None:
    sample = column.drop_nulls().head(100)
    for suffix in ("", *_TIMES):
        dtype = pl.Datetime("us") if suffix else pl.Date
        full = date_format + suffix
        if sample.str.strptime(dtype, full, strict=False).null_count():
            continue
        result = column.str.strptime(dtype, full, strict=False)
        if _complete(result, column):
            return result
    return None


def _note_mostly_numeric(name: str, values: pl.Series, notes: list[str]) -> None:
    failed = values.cast(pl.Float64, strict=False).is_null()
    if failed.mean() <= 1 - _MOSTLY:
        examples = values.filter(failed).unique(maintain_order=True).head(3).to_list()
        notes.append(
            f"{name}: kept as text, though all but {failed.sum():,} values are numbers "
            f"(for example {examples}). Add them to null_values if they mean missing."
        )
