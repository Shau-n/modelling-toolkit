"""The numbers behind the calibration curve, the Lorenz curve and the residuals.

Each comes with what chance alone would give, from simulated totals or exact quantiles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import isotonic_regression
from scipy.stats import beta, norm

from modelling_toolkit.evaluation.ranges import LEVEL, SEED, likely_totals, simulate_totals
from modelling_toolkit.models.distribution import Distribution
from modelling_toolkit.models.objectives import Objective

_TIMES = 1000
_MOST_COMPARED = 20_000  # rows that say how much is left to chance
_LEAST_LEFT = 0.01
_TAIL = (1 - LEVEL) / 2
_FURTHEST = 8.0  # standard normal values beyond this are too extreme to tell from one another
_MOST_POINTS = 120
_FEWEST_IN_TAIL = 20


@dataclass(frozen=True)
class Calibration:
    """``table`` has ``predicted``, ``actual`` (a curve that never falls) and the range by chance.

    ``chance`` is how often a model that is right would stray this far overall. ``stretch`` holds
    the first and last rows of the worst part outside the range, if there is one.
    """

    table: pl.DataFrame
    chance: float
    stretch: tuple[int, int] | None


def calibration(bins: pl.DataFrame, *, signed: bool = False) -> Calibration:
    """The best fit of actual to predicted that never falls, as in CORP (Dimitriadis, 2021)."""
    weight, actual, expected, variance = (
        bins[name].to_numpy() for name in ("weight", "actual", "expected", "variance")
    )
    predicted = expected / weight
    curve = isotonic_regression(actual / weight, weights=weight).x
    totals = simulate_totals(expected, variance, _TIMES, signed=signed)
    by_chance = np.array([isotonic_regression(r, weights=weight).x for r in totals / weight])
    low, high = np.quantile(by_chance, [_TAIL, 1 - _TAIL], axis=0)
    precision = weight**2 / np.maximum(variance, 1e-300)
    strays = ((np.vstack([curve, by_chance]) - predicted) ** 2) @ precision
    table = pl.DataFrame({
        "predicted": predicted, "actual": curve, "low_by_chance": low, "high_by_chance": high,
        "exposure": weight, "rows": bins["rows"], "actual_total": actual,
        "expected_total": expected,
    })  # fmt: skip
    chance = float(np.mean(strays[1:] >= strays[0]))
    side = np.where(curve > high, 1, np.where(curve < low, -1, 0))
    return Calibration(table, chance, _worst_stretch(side, weight * (curve - predicted)))


def _worst_stretch(side: np.ndarray, gap: np.ndarray) -> tuple[int, int] | None:
    """The run of neighbours on one side of the range with the largest total gap."""
    starts = np.flatnonzero(np.diff(side, prepend=2) != 0)
    ends = np.append(starts[1:], len(side)) - 1
    runs = [(int(a), int(b)) for a, b in zip(starts, ends, strict=True) if side[a] != 0]
    return max(runs, key=lambda run: abs(gap[run[0] : run[1] + 1].sum()), default=None)


@dataclass(frozen=True)
class Lorenz:
    """``table`` has the share of exposure, lowest prediction first, and of the target up to there.

    ``best_share`` is that of a perfect order.
    """

    table: pl.DataFrame
    gini: float
    low: float
    high: float


def lorenz(bins: pl.DataFrame, rate: np.ndarray, weight: np.ndarray, gini: float) -> Lorenz:
    """The Lorenz curve with ranges. ``rate`` and ``weight`` are those of each row.

    The range is for chance in the results. It takes the model and the exposure as they are.
    """
    exposure, actual = bins["weight"].to_numpy(), bins["actual"].to_numpy()
    size = bins["variance"].to_numpy() / np.maximum(bins["expected"].to_numpy(), 1e-300)
    totals = simulate_totals(actual, size * actual, _TIMES)
    totals = np.vstack([actual, totals[totals.sum(axis=1) > 0]])
    share = np.concatenate([[0], np.cumsum(exposure) / exposure.sum()])
    curves = np.cumsum(totals, axis=1) / totals.sum(axis=1, keepdims=True)
    curves = np.column_stack([np.zeros(len(curves)), curves])
    ginis = 1 - np.sum(np.diff(share) * (curves[:, 1:] + curves[:, :-1]), axis=1)
    low, high = np.quantile(ginis[1:] - ginis[0], [_TAIL, 1 - _TAIL])
    ends = np.quantile(curves[1:], [_TAIL, 1 - _TAIL], axis=0)

    order = np.argsort(rate, kind="stable")
    ranked = np.concatenate([[0], np.cumsum(weight[order]) / weight.sum()])
    reached = np.concatenate([[0], np.cumsum((rate * weight)[order]) / (rate @ weight)])
    table = pl.DataFrame({
        "exposure_share": share, "target_share": curves[0], "low": ends[0], "high": ends[1],
        "best_share": np.interp(share, ranked, reached),
    })  # fmt: skip
    return Lorenz(table, gini, gini + float(low), gini + float(high))


@dataclass(frozen=True)
class Residuals:
    """``table`` has a point for each result drawn: its residual and what is expected.

    ``tails`` has a row for the lowest and the highest results: how many times as many there are
    beyond a level as the distribution gives, with a range. It is empty if there is too little data.
    """

    table: pl.DataFrame
    tails: pl.DataFrame
    one_in: int


def quantile_residuals(
    objective: Objective,
    actual: np.ndarray,
    expected: np.ndarray,
    weight: np.ndarray,
    distribution: Distribution | None = None,
) -> Residuals:
    """Randomised quantile residuals (Dunn and Smyth, 1996), in order, beside a standard normal.

    ``distribution`` is a corrected one. The default is what the objective assumes.
    """
    if objective.name == "binary":
        raise ValueError(
            "A yes or no target has only one possible distribution, so there is nothing to check. "
            "Use plot_calibration to check the predicted chances."
        )
    rate, mean = actual / weight, expected / weight
    distribution = distribution or Distribution.usual(objective, rate, mean, weight)
    return place_residuals(distribution.chances(rate, mean, weight))


def place_residuals(chances: tuple[np.ndarray, np.ndarray, np.ndarray]) -> Residuals:
    """Where each residual should be, and the range by chance.

    ``chances`` are those of less than each result, of exactly that, and of more.
    """
    residuals = np.sort(residuals_of(chances))
    count = len(residuals)
    # Every result in the tails, and evenly spaced ones between them.
    ranks = np.arange(1, count + 1)
    if count > _MOST_POINTS:
        middle = norm.cdf(np.linspace(norm.ppf(0.5 / count), -norm.ppf(0.5 / count), 90)) * count
        ends = 6
        chosen = [ranks[:ends], np.ceil(middle).astype(int), ranks[-ends:]]
        ranks = np.unique(np.clip(np.concatenate(chosen), 1, count))
    left = _left_to_chance(chances, (ranks - 0.5) / count)
    among = [ranks / left, (count + 1 - ranks) / left]
    table = pl.DataFrame({
        "expected": norm.ppf((ranks - 0.5) / count), "residual": residuals[ranks - 1],
        "low_by_chance": norm.ppf(beta.ppf(_TAIL, *among)),
        "high_by_chance": norm.ppf(beta.ppf(1 - _TAIL, *among)),
    })  # fmt: skip
    one_in = 1000 if count >= 1000 * _FEWEST_IN_TAIL else 100
    tails = pl.DataFrame()
    if count >= one_in * _FEWEST_IN_TAIL:
        cut, usual = norm.isf(1 / one_in), np.full(2, count / one_in)
        seen = np.array([(residuals < -cut).sum(), (residuals > cut).sum()], dtype=float)
        left = _left_to_chance(chances, np.array([1 / one_in, 1 - 1 / one_in]))
        low, high = likely_totals(seen, usual, usual * left)
        tails = pl.DataFrame({"tail": ["low", "high"], "times": seen / usual,
                              "low": low / usual, "high": high / usual})  # fmt: skip
    return Residuals(table, tails, one_in)


def _left_to_chance(
    chances: tuple[np.ndarray, np.ndarray, np.ndarray], levels: np.ndarray
) -> np.ndarray:
    """How much the number of results below each level varies, as a share of what is usual.

    It is 1 for amounts. A result that covers a range of the distribution, such as no claims, has
    evenly spaced places in it, so less is left to chance: 1 - p at the low end if all have a chance
    p of no claims. In general, the variance is that of an average of ``level - min(a, b)``, where
    ``a`` and ``b`` are how much of any two results is below the level.
    """
    count = len(chances[0])
    some = slice(None)
    if count > _MOST_COMPARED:
        some = np.random.default_rng(SEED).choice(count, _MOST_COMPARED, replace=False)
    below, at, above = (part[some] for part in chances)
    ranks, found = 2 * np.arange(len(at))[::-1] + 1, []
    for level in levels:
        tail = min(level, 1 - level)  # the two ends mirror each other
        start = below if level <= 0.5 else above
        inside = np.divide(tail - start, at, out=(start < tail) * 1.0, where=at > 0)
        inside = np.sort(np.clip(inside, 0, 1))
        shared = inside @ ranks / len(at) ** 2
        found.append((tail - shared) / (tail * (1 - tail)))
    return np.clip(found, _LEAST_LEFT, 1)


def residuals_of(chances: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """A place on the scale of a standard normal for each result."""
    below, at, above = chances
    # A whole number, or nothing, covers a range of the distribution, so each needs a place in it.
    # Deal out evenly spaced places at random. Independent ones would add random variation. If most
    # results are 0, the low end would show nothing else.
    inside = (np.random.default_rng(SEED).permutation(len(at)) + 0.5) / len(at)
    return _normal(below + inside * at, above + (1 - inside) * at)


def _normal(below: np.ndarray, above: np.ndarray) -> np.ndarray:
    """Standard normal values from both tails, because 1 - 1e-20 is 1."""
    with np.errstate(divide="ignore"):
        values = np.where(below < above, norm.ppf(np.clip(below, 0, 1)),
                          norm.isf(np.clip(above, 0, 1)))  # fmt: skip
    return np.clip(values, -_FURTHEST, _FURTHEST)
