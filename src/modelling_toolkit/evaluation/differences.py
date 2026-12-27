"""Arithmetic behind the charts of two models: ranges for rates, and bins for ratios."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.stats import chi2

from modelling_toolkit.models.objectives import Objective

_Z, _TAIL = 1.96, 0.025
_FURTHEST = 0.005  # share of rows at each end that go into the last bin
_FEWEST_BINS, _MOST_BINS = 10, 40
_MOST_DECIMALS = 8


def rate_range(
    objective: Objective, rate: float, error: float, exposure: float
) -> tuple[float | None, float | None]:
    """An approximate 95% range for an actual rate, from its standard error.

    It stays inside what the target allows. A rate that cannot be negative takes the exact range of
    a Poisson count with the same relative error, and a share takes Wilson's.
    """
    if objective.usual_link == "identity":
        return (rate - _Z * error, rate + _Z * error) if np.isfinite(error) else (None, None)
    if objective.usual_link == "logit":
        # ``exposure`` is the number of rows here.
        count = rate * (1 - rate) / error**2 if error > 0 else exposure
        if count <= 0:
            return None, None
        middle = (rate + _Z**2 / (2 * count)) / (1 + _Z**2 / count)
        spread = rate * (1 - rate) / count + _Z**2 / (4 * count**2)
        margin = _Z * np.sqrt(spread) / (1 + _Z**2 / count)
        return max(0.0, float(middle - margin)), min(1.0, float(middle + margin))
    if objective.name == "poisson":
        # A bin with few claims understates its own spread, so allow at least Poisson noise.
        error = max(error, np.sqrt(rate / exposure))
        if rate == 0:
            return 0.0, float(-np.log(_TAIL) / exposure)
    if rate <= 0 or error <= 0 or not np.isfinite(error):
        return None, None
    count = (rate / error) ** 2
    low, high = chi2.ppf(_TAIL, 2 * count), chi2.ppf(1 - _TAIL, 2 * count + 2)
    return float(rate * low / (2 * count)), float(rate * high / (2 * count))


def short_ranges(ends: Sequence[tuple[float | None, float | None]]) -> list[str]:
    """Names such as "0.86 to 0.93", with as few decimals as still tell the ends apart."""
    known = [end for pair in ends for end in pair if end is not None]
    largest = max((abs(end) for end in known), default=1) or 1
    fewest = int(np.clip(1 - np.floor(np.log10(largest)), 0, _MOST_DECIMALS))
    if 1 <= largest < 100:
        fewest = 2  # most ratios are near 1
    for places in range(fewest, _MOST_DECIMALS + 1):
        shown = [None if low is None else (fixed(low, places), fixed(high, places))
                 for low, high in ends]  # fmt: skip
        if all(
            pair is None or pair[0] != pair[1] or low == high
            for pair, (low, high) in zip(shown, ends, strict=True)
        ):
            break
    return ["(missing)" if pair is None else " to ".join(dict.fromkeys(pair)) for pair in shown]


def fixed(value: float, places: int) -> str:
    """A number with this many decimals, and a true minus sign unless it rounds to zero."""
    text = f"{abs(value):,.{places}f}"
    return f"−{text}" if value < 0 and float(text.replace(",", "")) else text


def count_differences(ratio: np.ndarray, weight: np.ndarray, beyond: float) -> pl.DataFrame:
    """Rows by their ratio, in bins that are equally wide on a log scale.

    Bins divide the space from ``1 - beyond`` to ``1 + beyond`` evenly and carry on outside it, so
    that none crosses either end.
    """
    if not 0 < beyond < 1:
        raise ValueError(f"beyond must be between 0 and 1, such as 0.1 for 10%, not {beyond}.")
    logs = np.log(ratio)
    inner_low, inner_high = np.log1p(-beyond), np.log1p(beyond)
    inside = inner_high - inner_low
    low = min(np.quantile(logs, _FURTHEST), inner_low)
    high = max(np.quantile(logs, 1 - _FURTHEST), inner_high)
    wanted = np.clip(2 * len(logs) ** (1 / 3), _FEWEST_BINS, _MOST_BINS)
    width = inside / max(1, round(wanted * inside / (high - low)))
    # At least one bin on each side, so that the chart always shows where the limits are.
    below = max(1, int(np.ceil((inner_low - low) / width - 1e-9)))
    within = round(inside / width)
    above = max(1, int(np.ceil((high - inner_high) / width - 1e-9)))
    # Exactly on a limit counts as within it, whatever rounding does.
    place = np.floor((logs - inner_low) / width).astype(int)
    place = np.where(ratio >= 1 - beyond, np.maximum(place, 0), np.minimum(place, -1))
    place = np.where(ratio <= 1 + beyond, np.minimum(place, within - 1),
                     np.maximum(place, within))  # fmt: skip
    place = np.clip(place, -below, within + above - 1) + below
    bins = below + within + above
    edges = np.expm1(inner_low + width * np.arange(-below, within + above + 1))
    edges[below], edges[below + within] = -beyond, beyond
    rows = np.bincount(place, minlength=bins)
    where = np.repeat(["lower", "within", "higher"], [below, within, above])
    return pl.DataFrame({
        "change_low": edges[:-1], "change_high": edges[1:], "group": where, "rows": rows,
        "share": rows / len(ratio), "exposure": np.bincount(place, weight, minlength=bins),
    })  # fmt: skip
