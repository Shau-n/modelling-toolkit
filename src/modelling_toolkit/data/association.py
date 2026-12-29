"""How well one column alone predicts another.

``is_copy`` finds columns that repeat the target exactly. ``strength`` scores everything else, in
one or two ways depending on the target:

* ``association``, from 0 to 1 on the scale of a correlation, for amounts, counts and classes. It is
  the largest of the Pearson correlation, the Spearman correlation, and how well the average of each
  group predicts a row that was left out of that average. Leaving the row out stops columns with
  many distinct values from looking predictive by chance.
* ``auc``, for yes or no targets and for whether a count or amount is above zero. AUC (area under
  the curve) is the chance that a row with an event ranks above a row without one. Correlations are
  small for rare events even when a column separates them almost perfectly. AUC is not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

MIN_ROWS = 30
MIN_EVENTS = 10
_BINS = 50
_MAX_CLASSES = 20
_REPEATS = 5
_GLANCE = 10_000


# --- Exact copies -------------------------------------------------------------------------------


def is_copy(feature: pl.Series, target: pl.Series) -> bool:
    """Whether a column holds the same information as the target, or as "is there an event?".

    True for a one-to-one recoding, a strictly monotone transform, and a column that is empty or
    zero exactly when there was no event.
    """
    if feature.dtype.is_nested() or len(target) < MIN_ROWS:
        return False
    # Nearly every column fails on the first rows, which avoids sorting all of them.
    if len(target) > 2 * _GLANCE and not _matches(feature.head(_GLANCE), target.head(_GLANCE), 1):
        return False
    return _matches(feature, target, MIN_EVENTS)


def _matches(feature: pl.Series, target: pl.Series, min_events: int) -> bool:
    if target.n_unique() < 2:
        return min_events < MIN_EVENTS  # nothing to judge yet, so look at all rows
    if _one_to_one(feature, target) or _same_order(feature, target):
        return True
    event = events(target)
    if event is None or not min_events <= event.sum() <= len(event) - min_events:
        return event is not None and min_events < MIN_EVENTS
    if _one_to_one(feature, event):
        return True
    empty = feature.is_null()
    if feature.dtype.is_numeric():
        empty = empty | (feature == 0).fill_null(False)
    return bool((empty != event).all() or (empty == event).all())


def _one_to_one(first: pl.Series, second: pl.Series) -> bool:
    """Each value of one goes with a single value of the other. Needs values that repeat."""
    distinct = second.n_unique()
    if distinct * _REPEATS > len(second) or first.n_unique() != distinct:
        return False
    pairs = pl.DataFrame({"first": first, "second": second})
    return pairs.n_unique() == distinct


def _same_order(first: pl.Series, second: pl.Series) -> bool:
    if not (_is_ordered(first.dtype) and _is_ordered(second.dtype)) or first.null_count():
        return False
    ranks = second.rank("dense")
    return bool(
        (first.rank("dense") == ranks).all()
        or (first.rank("dense", descending=True) == ranks).all()
    )


def events(target: pl.Series) -> pl.Series | None:
    """The target as yes or no: its two classes, or above zero if it has zeros."""
    if target.dtype == pl.Boolean:
        return target
    values = target.unique().drop_nulls()
    if len(values) == 2:
        return target.cast(pl.String) == str(values.cast(pl.String).sort()[1])
    if target.dtype.is_numeric() and (target == 0).any():
        return target != 0
    return None


# --- Strength -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetViews:
    """The target in the forms that ``strength`` needs."""

    values: np.ndarray | None
    event: np.ndarray | None

    @classmethod
    def of(cls, target: pl.Series) -> TargetViews:
        event = events(target)
        if event is not None:
            rare = min(event.sum(), len(event) - event.sum())
            event = event.to_numpy() if rare >= MIN_EVENTS else None
        if target.n_unique() == 2:
            return cls(None, event)
        if target.dtype.is_numeric():
            return cls(target.cast(pl.Float64).to_numpy().reshape(-1, 1), event)
        text = target.cast(pl.String)
        classes = text.alias("value").value_counts(sort=True)["value"].head(_MAX_CLASSES)
        return cls(np.column_stack([(text == value).to_numpy() for value in classes]) * 1.0, None)


def strength(
    feature: pl.Series, target: TargetViews, rng: np.random.Generator
) -> tuple[float | None, float | None]:
    """Return ``(association, auc)``, with None where a measure does not apply."""
    if feature.dtype.is_nested() or len(feature) < MIN_ROWS:
        return None, None
    codes = _group_codes(feature)
    numbers = None
    if _is_ordered(feature.dtype):
        numbers = feature.to_physical().cast(pl.Float64).to_numpy()
    association = auc = None
    if target.values is not None:
        association = _leave_one_out_fit(codes, target.values)
        if numbers is not None and target.values.shape[1] == 1:
            association = max(association, _correlation(numbers, target.values[:, 0]))
    if target.event is not None:
        auc = _cross_fitted_auc(codes, target.event, rng)
        if numbers is not None:
            known = ~np.isnan(numbers)
            direct = _auc(numbers[known], target.event[known])
            auc = max(auc, direct, 1 - direct)
    return association, auc


def _is_ordered(dtype: pl.DataType) -> bool:
    return dtype.is_numeric() or dtype.is_temporal() or dtype == pl.Boolean


def _group_codes(feature: pl.Series) -> np.ndarray:
    """Number the distinct values (or quantile bins, if there are many). Missing is a group."""
    if _is_ordered(feature.dtype) and feature.n_unique() > _BINS:
        # Average ranks keep tied values together, so a large block of zeros is its own bin.
        share = feature.to_physical().rank("average") / len(feature)
        feature = (share * _BINS).floor()
    return feature.rank("dense").fill_null(0).to_numpy().astype(np.int64)


def _leave_one_out_fit(codes: np.ndarray, target: np.ndarray) -> float:
    """Square root of the leave-one-out R² from predicting the target by group mean."""
    centred = target - target.mean(axis=0)
    total = (centred**2).sum()
    if total <= 0:
        return 0.0
    sizes = np.bincount(codes)
    residual = 0.0
    for column in centred.T:
        squares = np.bincount(codes, weights=column**2)
        sums = np.bincount(codes, weights=column)
        within = np.maximum(squares - sums**2 / np.maximum(sizes, 1), 0)
        # A group of one has nothing to learn from, so it falls back to the overall mean.
        inflation = (sizes / np.maximum(sizes - 1, 1)) ** 2
        residual += np.where(sizes > 1, within * inflation, squares).sum()
    return float(np.sqrt(max(0.0, 1 - residual / total)))


def _correlation(feature: np.ndarray, target: np.ndarray) -> float:
    """The larger of the absolute Pearson and Spearman correlations, over complete pairs."""
    usable = np.isfinite(feature) & np.isfinite(target)
    if usable.sum() < MIN_ROWS:
        return 0.0
    pairs = pl.DataFrame({"x": feature[usable], "y": target[usable]})
    if pairs["x"].n_unique() < 2 or pairs["y"].n_unique() < 2:
        return 0.0
    both = pairs.select(
        pl.corr("x", "y").alias("pearson"), pl.corr("x", "y", method="spearman").alias("spearman")
    ).row(0)
    return max(abs(value) for value in both if value is not None and np.isfinite(value))


def _cross_fitted_auc(codes: np.ndarray, event: np.ndarray, rng: np.random.Generator) -> float:
    """AUC of group event rates, each half of the rows being scored with rates from the other."""
    half = rng.random(len(codes)) < 0.5
    groups = codes.max() + 1
    overall = event.mean()
    scores = []
    for learn, score in ((half, ~half), (~half, half)):
        count = np.bincount(codes[learn], minlength=groups)
        hits = np.bincount(codes[learn], weights=event[learn], minlength=groups)
        rate = (hits + overall) / (count + 1)
        scores.append(_auc(rate[codes[score]], event[score]))
    return float(np.mean(scores))


def _auc(score: np.ndarray, event: np.ndarray) -> float:
    """Chance that an event outranks a non-event, or 0.5 with too few of either to say."""
    hits = int(event.sum())
    misses = len(event) - hits
    if min(hits, misses) < MIN_EVENTS // 2:
        return 0.5
    ranks = pl.Series(score).rank("average").to_numpy()
    return float((ranks[event].sum() - hits * (hits + 1) / 2) / (hits * misses))
