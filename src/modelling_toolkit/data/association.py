"""How completely does one column determine another?

``association`` returns a number between 0 and 1 on the scale of a correlation. It is the largest
of three measures, so it picks up the different ways a target can leak into a feature:

* Pearson correlation: a rescaled copy.
* Spearman correlation: any monotone transform.
* Group means, scored leave-one-out: categorical equivalents, non-monotone relationships and
  "this column is only filled in when there was a claim". Leaving each row out of its own group's
  mean stops high-cardinality columns from looking predictive by chance.

A target with many zeros is also tested as "zero or not", because a claim count determines
whether there is a claim cost without correlating strongly with its size.
"""

from __future__ import annotations

import numpy as np
import polars as pl

MIN_ROWS = 30
_BINS = 50
_MAX_CLASSES = 20
_ZERO_SHARE = 0.05


def association(feature: pl.Series, targets: list[np.ndarray]) -> float:
    """Strength of association with a target prepared by ``target_views``."""
    if feature.dtype.is_nested() or len(feature) < MIN_ROWS:
        return 0.0
    codes = _group_codes(feature)
    scores = [_leave_one_out_fit(codes, view) for view in targets]
    if _is_ordered(feature.dtype):
        numbers = feature.to_physical().cast(pl.Float64).to_numpy()
        for view in targets:
            if view.shape[1] == 1:
                scores.append(_correlation(numbers, view[:, 0]))
    return max(scores)


def target_views(target: pl.Series) -> list[np.ndarray]:
    """Express a target as numeric matrices: its values, or one indicator column per class."""
    if target.dtype.is_numeric() or target.dtype == pl.Boolean:
        values = target.cast(pl.Float64).to_numpy().reshape(-1, 1)
        views = [values]
        is_zero = values == 0
        if _ZERO_SHARE <= is_zero.mean() < 1 and len(np.unique(values)) > 2:
            views.append((~is_zero).astype(float))
        return views
    classes = target.cast(pl.String).value_counts(sort=True)[target.name].head(_MAX_CLASSES)
    text = target.cast(pl.String).to_numpy()
    return [np.column_stack([text == value for value in classes]).astype(float)]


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
