"""CleanData: correct the types of columns and mark missing values, without learning from the data.

Medians and other fitted values are deliberately not applied here. They are learned from the
training split when a model is fitted, so that test and holdout rows cannot influence them.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import polars as pl

from modelling_toolkit.core.cache import run_stage
from modelling_toolkit.core.checks import expect_dataset
from modelling_toolkit.core.dataset import Dataset, Exclusion, stage_meta
from modelling_toolkit.core.settings import announce
from modelling_toolkit.data.profile import profile_frame
from modelling_toolkit.data.roles import is_identifier_name

CODE = ("core", "data")
MISSING_SUFFIX = "__missing"


def CleanData(data: Dataset, *, flag_missing: bool = True, force: bool = False) -> Dataset:
    """Clean a loaded dataset.

    * Rows without a target (or with a missing or non-positive exposure) are dropped.
    * Blank text and non-finite numbers become missing.
    * Text features become categoricals, and 64-bit integers become 32-bit where they fit.
    * Columns with a single value are excluded from the features.
    * Each feature with missing values gains a ``<name>__missing`` indicator.

    Args:
        data: the result of ``LoadData``.
        flag_missing: add the missing-value indicators.
        force: ignore the cache.
    """
    expect_dataset(data, "CleanData")

    def compute() -> tuple[pl.DataFrame, dict[str, Any]]:
        return _clean(data, flag_missing)

    artefact = run_stage("clean", [data.fingerprint, flag_missing], compute, code=CODE, force=force)
    cleaned = Dataset.from_artefact(artefact, name=data.name, stage="cleaned")
    announce(
        f"{'Reloaded from cache' if artefact.hit else 'Cleaned'}: {cleaned.describe(since=data)}"
    )
    return cleaned


def _clean(data: Dataset, flag_missing: bool) -> tuple[pl.DataFrame, dict[str, Any]]:
    roles, notes = data.roles, list(data.notes)
    frame = tidy_values(data.frame)
    kept_ids = [name for name in roles.keep if is_identifier_name(name)]
    frame = frame.with_columns([as_text(frame[name]) for name in kept_ids])
    frame = _drop_unusable_rows(frame, roles.target, roles.exposure, notes)

    constant = {
        name: Exclusion("constant", "the same value on every row")
        for name in data.features
        if not frame[name].dtype.is_nested() and frame[name].n_unique() <= 1
    }
    roles = replace(roles, excluded={**roles.excluded, **constant})
    features = [name for name in data.features if name not in constant]

    frame = frame.with_columns(
        [pl.col(name).cast(pl.Categorical) for name in features if frame[name].dtype == pl.String]
        + [pl.col(name).cast(pl.Int32) for name in frame.columns if _fits_int32(frame[name])]
    )
    if flag_missing:
        gaps = [name for name in features if frame[name].null_count()]
        flags = {f"{name}{MISSING_SUFFIX}": pl.col(name).is_null() for name in gaps}
        if clash := [name for name in flags if name in frame.columns]:
            raise ValueError(f"Missing-value flags would overwrite existing columns: {clash}")
        frame = frame.with_columns(**flags)
    return frame, stage_meta(frame, roles, notes, profile_frame(frame))


def tidy_values(frame: pl.DataFrame) -> pl.DataFrame:
    expressions = []
    for name, dtype in frame.schema.items():
        column = pl.col(name)
        if dtype == pl.String:
            trimmed = column.str.strip_chars()
            expressions.append(pl.when(trimmed != "").then(trimmed).alias(name))
        elif dtype.is_float():
            expressions.append(pl.when(column.is_finite()).then(column).alias(name))
    return frame.with_columns(expressions)


def as_text(column: pl.Series) -> pl.Series:
    """Write values as text, with 12.0 as 12, so that a code reads the same in any type."""
    if column.dtype.is_float() and bool((column.drop_nulls() % 1 == 0).all()):
        column = column.cast(pl.Int64, strict=False)
    return column.cast(pl.String)


def _drop_unusable_rows(
    frame: pl.DataFrame, target: str | None, exposure: str | None, notes: list[str]
) -> pl.DataFrame:
    checks = []
    if target is not None:
        checks.append((pl.col(target).is_not_null(), f"no {target}"))
    if exposure is not None:
        checks.append((pl.col(exposure).fill_null(0) > 0, f"no positive {exposure}"))
    for usable, reason in checks:
        kept = frame.filter(usable)
        if dropped := frame.height - kept.height:
            lost = _share_lost(frame, kept, target)
            notes.append(f"Dropped {dropped:,} rows with {reason}{lost}.")
        frame = kept
    if frame.is_empty():
        raise ValueError("No usable rows are left after cleaning.")
    return frame


def _share_lost(before: pl.DataFrame, after: pl.DataFrame, target: str | None) -> str:
    """Describe the part of the target's total in the dropped rows, if a total makes sense."""
    if target is None or not before[target].dtype.is_numeric():
        return ""
    values = before[target].drop_nulls()
    is_label = values.n_unique() <= 2 and values.min() != 0
    if is_label or not len(values) or values.min() < 0:
        return ""
    lost = values.sum() - after[target].sum()
    if lost <= 0:
        return ""
    return f", which held {lost / values.sum():.2%} of all {target} ({lost:,.6g})"


def _fits_int32(column: pl.Series) -> bool:
    """Stop at 32 bits: smaller types would overflow in ordinary feature arithmetic."""
    if column.dtype != pl.Int64 or column.null_count() == len(column):
        return False
    return column.min() >= -(2**31) and column.max() < 2**31
