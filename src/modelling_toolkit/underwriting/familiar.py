"""How much of the training data is like a new case, one feature at a time."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import polars as pl

from modelling_toolkit.data.clean import as_text, tidy_values
from modelling_toolkit.models.encoding import Encoding, as_float

# Numbers this close count as alike, in standard deviations of the training data
_NEAR = 0.1
# A small training set has few rows like anything, so there the limit is this share of its rows
_SHARE_ALIKE = 0.002


def unfamiliar(
    encoding: Encoding, train: pl.DataFrame, cases: pl.DataFrame, min_alike: int
) -> Iterator[tuple[np.ndarray, list[str]]]:
    """For each feature, the cases with too few training rows like them, and why.

    Features that ``train`` does not have, such as those a model adds itself, are passed over.
    """
    fewest = min(min_alike, _SHARE_ALIKE * train.height)
    for name in encoding.features:
        if name not in train.columns or name not in cases.columns:
            continue
        known, new = (tidy_values(frame.select(name))[name] for frame in (train, cases))
        if name in encoding.numeric:
            yield _numbers(name, as_float(known), as_float(new), fewest)
        else:
            yield _levels(name, as_text(known), as_text(new), fewest)


def _numbers(
    name: str, known: pl.Series, new: pl.Series, fewest: float
) -> tuple[np.ndarray, list[str]]:
    seen = np.sort(known.drop_nulls().to_numpy())
    gaps, values = known.null_count(), new.to_numpy().astype(float)
    if not len(seen):
        return np.array([], dtype=int), []
    near = _NEAR * seen.std()
    alike = np.searchsorted(seen, values + near, "right") - np.searchsorted(seen, values - near)
    missing = np.isnan(values)
    alike[missing] = gaps
    below, above = values < seen[0], values > seen[-1]
    rows = np.flatnonzero((alike < fewest) | (alike == 0) | below | above)
    # Dates are held as days, which mean nothing to a reader
    show = _number if new.dtype.is_numeric() else str
    reasons = []
    for row in rows:
        if missing[row]:
            reasons.append(_gap(name, gaps))
        elif below[row] or above[row]:
            side, end = ("below", seen[0]) if below[row] else ("above", seen[-1])
            reasons.append(f"{name} {show(values[row])} is {side} the training data ({show(end)})")
        else:
            reasons.append(f"{_rows(alike[row])} {name} near {show(values[row])}")
    return rows, reasons


def _levels(
    name: str, known: pl.Series, new: pl.Series, fewest: float
) -> tuple[np.ndarray, list[str]]:
    counts = known.alias("level").value_counts()
    alike = new.replace_strict(
        counts["level"], counts["count"], default=0, return_dtype=pl.Int64
    ).to_numpy()  # fmt: skip
    rows = np.flatnonzero((alike < fewest) | (alike == 0))
    reasons = []
    for row in rows:
        if (level := new[int(row)]) is None:
            reasons.append(_gap(name, alike[row]))
        elif alike[row] == 0:
            reasons.append(f"{name} {level!r} is not in the training data")
        else:
            reasons.append(f"{_rows(alike[row])} {name} {level!r}")
    return rows, reasons


def _gap(name: str, seen: int) -> str:
    return f"{_rows(seen)} no {name}" if seen else f"{name} is missing, and never was in training"


def _rows(count: int) -> str:
    return "only 1 training row has" if count == 1 else f"only {count:,} training rows have"


def _number(value: float) -> str:
    return f"{value:,.6g}"
