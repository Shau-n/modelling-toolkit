"""Bins of equal exposure, shared by the tables."""

from __future__ import annotations

import numpy as np
import polars as pl


def equal_bins(values: pl.Series, weight: pl.Series, bins: int) -> pl.Series:
    """Number bins of roughly equal weight. Tied values stay together; missing comes last."""
    table = pl.DataFrame({"value": values, "weight": weight})
    sizes = table.drop_nulls("value").group_by("value").agg(pl.col("weight").sum()).sort("value")
    middle = pl.col("weight").cum_sum() - pl.col("weight") / 2
    sizes = sizes.select("value", bin=(middle / pl.col("weight").sum() * bins).floor())
    joined = table.join(sizes, on="value", how="left", maintain_order="left")
    return joined["bin"].fill_null(np.inf)


def range_label(ends: dict) -> str:
    low, high = ends["low"], ends["high"]
    if low is None:
        return "(missing)"
    return f"{low:.4g}" if low == high else f"{low:.4g} to {high:.4g}"
