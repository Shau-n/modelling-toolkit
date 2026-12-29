"""What past forecasts and past seasons show, worked out from the results of ``ForecastSeries``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import norm, t

from modelling_toolkit.forecasting.series import Period

_LEAST = 3  # seasons, before saying which months are usually high or low
_LEVEL = 0.95
_FURTHEST = 30.0  # standard errors, for a season without any noise

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December")  # fmt: skip
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_WEEKS = tuple(str(week) for week in range(1, 54))
# What to call each part of a season
PLACES = {"month": MONTHS, "quarter": ("Q1", "Q2", "Q3", "Q4"), "day": DAYS, "week": _WEEKS}


def score(past: pl.DataFrame, by: Sequence[str] = ()) -> pl.DataFrame:
    """The ``error`` of each method, and the share of values ``inside`` its range.

    The error is the total miss as a share of the total actual value, or None if that is zero.
    """
    miss, size = (pl.col("actual") - pl.col("forecast")).abs().sum(), pl.col("actual").abs().sum()
    return past.group_by("method", *by, maintain_order=True).agg(
        error=pl.when(size > 0).then(miss / size),
        inside=pl.col("actual").is_between("low", "high").mean(),
    )


def score_tests(past: pl.DataFrame, by: Sequence[str]) -> pl.DataFrame:
    """The same for each test, over every series. ``test`` 1 is the latest."""
    back = pl.col("known_to").rank("dense", descending=True)
    numbered = past.with_columns(back.over(by) if by else back).drop(by)
    return score(numbered, ["known_to"]).rename({"known_to": "test"})


def change_ahead(history: np.ndarray, forecast: np.ndarray, season: int) -> float | None:
    """How far the forecast adds up to more or less than the last season over again."""
    again = np.resize(history[-season:], len(forecast)).sum()
    return float(forecast.sum() / again - 1) if again > 0 else None


def by_season(history: pl.DataFrame, period: Period) -> pl.DataFrame:
    """``history`` with the ``season`` that each period is in, and its ``place`` there from 0."""
    date = pl.col("period").dt
    season, place = {
        "month": (date.year(), date.month()),
        "quarter": (date.year(), date.quarter()),
        "week": (date.iso_year(), date.week()),
        "day": (date.truncate("1w"), date.weekday()),
    }[period.name]
    return history.with_columns(season=season, place=place.cast(pl.Int64) - 1)


def usual_season(
    actual: np.ndarray, places: np.ndarray, season: int, recent: np.ndarray | None = None
) -> pl.DataFrame:
    """How far each part of the season usually is from the season around it, with 95% ranges.

    Each value is compared with the mean of the season centred on it, which takes out any trend.
    ``gap`` is a share of that mean, or a difference if some mean is not above zero. Parts seen in
    fewer than three seasons are left out. ``recent`` says which values to judge by, if not all.
    """
    gaps, seen = _around(actual, season)
    if recent is not None:
        seen &= recent
    # Costs are skewed, and a t-test then finds low months that are only chance. The cube root of
    # a share is close to normal, for costs and for counts, and allows zero.
    even = np.cbrt(1 + gaps) if is_share(actual, season) else gaps
    kept = [place for place in np.unique(places) if (seen & (places == place)).sum() >= _LEAST]
    values = [even[seen & (places == place)] for place in kept]
    # The median, so that one quiet day in a week does not make the other six look busy.
    usual = np.median([each.mean() for each in values]) if kept else 0
    # A few seasons say little about how much one part varies, so all parts are judged together.
    # One that varies more than most, such as a month of storms, is judged by itself.
    freedom = sum(len(each) - 1 for each in values)
    spread = np.sqrt(sum(((each - each.mean()) ** 2).sum() for each in values) / max(freedom, 1))
    rows = []
    for place, each in zip(kept, values, strict=True):
        here = seen & (places == place)
        count, gap = int(here.sum()), gaps[here].mean()
        away, error = each.mean() - usual, max(each.std(ddof=1), spread) / np.sqrt(count)
        error *= np.sqrt(1 + np.pi / 2 / len(kept))  # the median is itself uncertain
        if away * gap <= 0 or abs(away) <= 1e-9 * max(abs(usual), np.abs(actual).max() * 1e-3):
            z = 0.0  # level with the rest, or the skew hides which way it is
        else:
            # The same chance on a normal curve, which is the range that find_misses expects.
            z = min(norm.isf(t.sf(abs(away) / max(error, 1e-300), freedom)), _FURTHEST)
        half = norm.ppf(0.5 + _LEVEL / 2) * abs(gap) / z if z > 0 else np.inf
        rows.append((int(place), float(gap), float(gap - half), float(gap + half), count))
    schema = {"place": pl.Int64, "gap": pl.Float64, "low": pl.Float64, "high": pl.Float64,
              "seasons": pl.Int64}  # fmt: skip
    return pl.DataFrame(rows, schema=schema, orient="row")


def is_share(actual: np.ndarray, season: int) -> bool:
    """Whether ``usual_season`` gives shares, and not differences."""
    middle = _centred(actual, season)
    return bool(len(middle) and middle.min() > 0 and actual.min() >= 0)


def _around(actual: np.ndarray, season: int) -> tuple[np.ndarray, np.ndarray]:
    seen, gaps = np.zeros(len(actual), bool), np.full(len(actual), np.nan)
    middle = _centred(actual, season)
    if not len(middle):
        return gaps, seen
    start = season // 2
    inner = slice(start, start + len(middle))
    seen[inner] = True
    gaps[inner] = actual[inner] - middle
    if is_share(actual, season):
        gaps[inner] /= middle
    return gaps, seen


def _centred(actual: np.ndarray, season: int) -> np.ndarray:
    """The mean of the season centred on each value, for all but half a season at each end."""
    weights = np.ones(season)
    if season % 2 == 0:  # 12 months centred on June run from half of one December to the next
        weights = np.concatenate([[0.5], np.ones(season - 1), [0.5]])
    if len(actual) < len(weights):
        return np.empty(0)
    return np.convolve(actual, weights / season, mode="valid")


def pick(frame: pl.DataFrame, by: Sequence[str], chosen: Sequence[Any]) -> pl.DataFrame:
    """The rows of one series. All of them if there is only one."""
    here = [pl.col(name).eq_missing(value) for name, value in zip(by, chosen, strict=True)]
    return frame.filter(*here) if here else frame
