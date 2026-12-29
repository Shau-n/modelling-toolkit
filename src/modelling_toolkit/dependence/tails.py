"""How often two columns are extreme together, against what a copula gives."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl

LEVELS = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])
_SAMPLES = 250
_MOST_ROWS = 2000  # rows in each sample. With more data, the spread is scaled down to match
_FEWEST = 5  # rows that a level must have beyond it


def compare_tails(
    actual: np.ndarray, cut: np.ndarray, steps: list, draw: Callable[[int], np.ndarray]
) -> pl.DataFrame:
    """The tail concentration at each level, and where chance alone would put it.

    ``chance`` is how often samples from the copula stray this far at their worst level. It treats
    the copula as known, although it was fitted to the same rows. So it is slightly too high, and a
    poor fit can look acceptable.
    """
    count = len(actual)
    levels = LEVELS[LEVELS * count >= _FEWEST]
    size = min(count, _MOST_ROWS)
    drawn = draw(size * _SAMPLES)
    exact = _concentration(_step(drawn, steps), levels)
    samples = drawn.reshape(_SAMPLES, size, 2)
    # Each sample is ranked again, as the data was.
    order = np.argsort(np.argsort(samples, axis=1), axis=1)
    samples = _step((order + 0.5) / size, steps)
    found = np.array([_concentration(sample, levels) for sample in samples])
    spread = (found - found.mean(axis=0)) * np.sqrt(size / count)
    # A loss cut off at its limit may belong beyond a level that it does not reach.
    seen = _concentration(actual, levels, cut)
    # Where samples never differ, one row either way is still not a misfit.
    error = np.fmax(spread.std(axis=0), 1 / (count * np.concatenate([levels, levels])))
    worst = np.nanmax(np.abs(spread / error), axis=1)
    gap = np.nanmax(np.abs(seen - exact) / error)
    # Below half of a value that many rows share, no row is beyond the level, so there is no answer.
    low, high = np.quantile(spread, [0.025, 0.975], axis=0) + exact
    small = len(levels)
    return pl.DataFrame({
        "end": ["small"] * small + ["large"] * small,
        "level": np.concatenate([levels, 1 - levels]), "actual": seen, "expected": exact,
        "low": np.clip(low, 0, 1), "high": np.clip(high, 0, 1),
        "rows": np.concatenate([(actual <= q).all(axis=1).sum(keepdims=True) for q in levels]
                               + [(actual > 1 - q).all(axis=1).sum(keepdims=True) for q in levels]),
        "chance": float((worst >= gap).mean()),
    }).sort("level", maintain_order=True)  # fmt: skip


def _concentration(
    shares: np.ndarray, levels: np.ndarray, cut: np.ndarray | None = None
) -> np.ndarray:
    """Of the rows with either one beyond a level, on average, the share with both."""
    found = []
    for large in (False, True):
        for level in levels:
            beyond = shares > 1 - level if large else shares <= level
            if cut is not None and large:
                usable = ~(cut & ~beyond).any(axis=1)
                beyond = beyond[usable]
            one = beyond.sum() / 2
            found.append(beyond.all(axis=1).sum() / one if one else np.nan)
    return np.array(found)


def _step(shares: np.ndarray, steps: list) -> np.ndarray:
    """Give rows that would share one value, such as zero, the middle place of its range."""
    shares = shares.copy()
    for column, found in enumerate(steps):
        part = shares[..., column]
        for _, low, high in found:
            part[(part > low) & (part <= high)] = (low + high) / 2
    return shares
