"""Summarise a table for the graph search: shapes of each column, and how they vary together.

A number becomes three curves of its rank (the first three Legendre polynomials). Curved
relationships are then found, and a few extreme values have no extra influence. A category becomes
one column for each common level.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from modelling_toolkit.models.objectives import Objective

_MOST_LEVELS = 20
_RARE = 0.005
_CAP_QUANTILE = 0.99
_CHUNKS = 200


def encode_feature(column: pl.Series) -> np.ndarray:
    """One to twenty numeric columns that stand for a feature, including whether it is missing."""
    empty = column.is_null().to_numpy()
    if column.dtype.is_numeric() or column.dtype.is_temporal() or column.dtype == pl.Boolean:
        share = (column.to_physical().rank("average") - 0.5) / max(len(column) - empty.sum(), 1)
        place = 2 * share.fill_null(0.5).to_numpy() - 1
        shapes = [place, 1.5 * place**2 - 0.5, 2.5 * place**3 - 1.5 * place]
        parts = shapes[: max(1, column.drop_nulls().n_unique() - 1)]
        if empty.mean() >= _RARE:
            parts.append(empty)
    else:
        text = column.cast(pl.String).fill_null("\x00missing").alias("level")
        levels = text.value_counts(sort=True).sort(["count", "level"], descending=[True, False])
        common = levels.filter(pl.col("count") >= _RARE * len(text))["level"][: _MOST_LEVELS + 1]
        # The most common level is implied by the others.
        parts = [(text == level).to_numpy() for level in common[1:]]
        if not parts:
            parts = [(text != levels["level"][0]).to_numpy()]
    return np.column_stack(parts).astype(float)


def encode_target(target: np.ndarray, weight: np.ndarray, objective: Objective) -> np.ndarray:
    """The target as one column whose average should not vary if nothing affects it."""
    if objective.name in ("binary", "gaussian"):
        return target / weight
    if objective.name == "gamma":
        return np.log(target / weight)
    if objective.name == "tweedie":  # a few huge claims would otherwise hide everything else
        target = np.minimum(target, np.quantile(target[target > 0], _CAP_QUANTILE))
    # Dividing by exposure would give the most influence to the shortest policies.
    return target - weight * target.sum() / weight.sum()


@dataclass(frozen=True)
class Moments:
    """Sums over chunks of rows, from which any half of the data can be summarised at once."""

    counts: np.ndarray
    sums: np.ndarray
    products: np.ndarray

    @classmethod
    def of(
        cls, columns: Sequence[np.ndarray], unit: np.ndarray, rng: np.random.Generator
    ) -> Moments:
        """``unit`` numbers the customer or row that each row belongs to. Units stay together."""
        table = np.column_stack(columns)
        table -= table.mean(axis=0)
        spread = table.std(axis=0)
        table /= np.where(spread > 0, spread, 1)
        chunk = rng.integers(0, _CHUNKS, unit.max() + 1)[unit]
        parts = [table[chunk == i] for i in range(_CHUNKS)]
        return cls(
            np.array([len(part) for part in parts]),
            np.array([part.sum(axis=0) for part in parts]),
            np.array([part.T @ part for part in parts]),
        )

    def covariance(self, chosen: np.ndarray | None = None) -> np.ndarray:
        chosen = np.arange(_CHUNKS) if chosen is None else chosen
        rows = self.counts[chosen].sum()
        mean = self.sums[chosen].sum(axis=0) / rows
        return self.products[chosen].sum(axis=0) / rows - np.outer(mean, mean)

    def halves(self, count: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
        """Covariances of random halves of the data."""
        for _ in range(count):
            yield self.covariance(rng.permutation(_CHUNKS)[: _CHUNKS // 2])


def as_blocks(columns: Sequence[np.ndarray]) -> list[slice]:
    """Where each feature's columns are once all are side by side."""
    ends = np.cumsum([0, *(part.shape[1] for part in columns)]).tolist()
    return [slice(start, end) for start, end in zip(ends, ends[1:], strict=False)]
