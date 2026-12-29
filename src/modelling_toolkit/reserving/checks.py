"""Whether a triangle grew as the chain ladder assumes, and which growth factors matter most.

The chain ladder assumes that growth from one age to the next does not depend on the origin period,
the calendar period or the size of the claims so far. Each step's gap from the average growth is put
in standard deviations. Their averages and trends are compared with what chance alone would give.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from modelling_toolkit.reserving.methods import Development, chain_ladder, develop
from modelling_toolkit.reserving.triangles import Triangles, latest_values

_DRAWS, _FEWEST_DRAWS, _MOST_NUMBERS = 4_000, 1_000, 8_000_000
_LEVEL = 0.95
_SIZES = 5  # groups of steps from small to large
TREND = -1
_NOTHING = 1e-9  # a relative gap that is only rounding


@dataclass(frozen=True)
class Growth:
    """Each step from one age to the next, by origin (rows) and age (columns).

    ``ratio`` is growth divided by the average at the same age. ``residual`` is the gap in standard
    deviations, with NaN where the spread cannot be measured. ``chance`` holds residuals that chance
    alone would give, by draw and then by step, for the steps in ``place``.
    """

    before: np.ndarray
    ratio: np.ndarray
    residual: np.ndarray
    place: tuple[np.ndarray, np.ndarray]
    chance: np.ndarray


@dataclass(frozen=True)
class Averages:
    """The average residual in each group, with the range where 95% would fall by chance."""

    names: list[str]
    average: np.ndarray
    low: np.ndarray
    high: np.ndarray
    steps: np.ndarray
    against_chance: np.ndarray  # each average over its own spread by chance, then the trend
    drawn: np.ndarray  # the same for each draw


def measure_growth(values: np.ndarray) -> Growth:
    """Residuals from Mack's model, and the same from random triangles with no pattern.

    With normal errors, how the residuals vary by chance depends only on the size of each running
    total, and not on the true factors or their variances. So the random ones are exact for any
    triangle, however small. The average is over every period, whatever ``recent=`` says, because
    the question is whether growth has changed.
    """
    before, after = values[:, :-1], values[:, 1:]
    known = ~np.isnan(after) & (np.nan_to_num(before) > 0)
    factors = develop(values).factors
    expected, ratio = before * factors, growth_ratio(values, factors)
    residual = np.full(before.shape, np.nan)
    rng = np.random.default_rng(0)
    draws = int(np.clip(_MOST_NUMBERS // max(known.sum(), 1), _FEWEST_DRAWS, _DRAWS))
    chance = []
    for j in range(before.shape[1]):
        rows = np.flatnonzero(known[:, j])
        size = before[rows, j]
        gap = after[rows, j] - expected[rows, j]
        if len(rows) < 2 or np.abs(gap).max() <= _NOTHING * size.max():
            continue
        root = np.sqrt(size)
        residual[rows, j] = _standardise((gap / root)[None], root)[0]
        noise = rng.standard_normal((draws, len(rows)))
        slope = noise @ root / size.sum()
        chance.append(_standardise(noise - slope[:, None] * root, root))
    column, row = np.nonzero(~np.isnan(residual.T))
    drawn = np.concatenate(chance, axis=1) if chance else np.zeros((draws, 0))
    return Growth(before, ratio, residual, (row, column), drawn)


def _standardise(gaps: np.ndarray, root: np.ndarray) -> np.ndarray:
    """Divide by the spread.

    A large step has a small gap, because it moves the average towards itself.
    """
    spread = np.sqrt((gaps**2).sum(axis=1) / (len(root) - 1))
    room = np.sqrt(np.maximum(1 - root**2 / (root**2).sum(), 1e-12))
    return gaps / (spread[:, None] * room)


def growth_ratio(values: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Each step's growth over the factor for its age, or NaN if either is not positive."""
    expected = np.nan_to_num(values[:, :-1] * factors)
    ratio = np.full(expected.shape, np.nan)
    np.divide(values[:, 1:], expected, out=ratio, where=expected > 0)
    return np.where(np.nan_to_num(ratio) > 0, ratio, np.nan)


def average_by(growth: Growth, groups: np.ndarray, names: Sequence[str]) -> Averages:
    """Average the residuals in each group. ``groups`` has a number for each step in ``place``."""
    residuals = growth.residual[growth.place]
    steps = np.bincount(groups, minlength=len(names))
    member = (groups == np.arange(len(names))[:, None]) / np.maximum(steps, 1)[:, None]
    drawn = growth.chance @ member.T
    spread = drawn.std(axis=0)
    average = np.where(steps > 0, member @ residuals, np.nan)
    # A steady change moves every average a little, so it is looked for as well.
    slope = groups - groups.mean() if len(groups) else np.zeros(0)
    trends = growth.chance @ slope
    # The range is made symmetrical, because chance is.
    reach = np.quantile(np.abs(drawn), _LEVEL, axis=0) if len(names) else np.zeros(0)
    reach = np.where(steps > 0, reach, np.nan)
    spread = np.append(spread, trends.std())
    size = np.where(spread > _NOTHING, spread, np.inf)  # two steps at one age always cancel out
    found = np.append(np.nan_to_num(average), slope @ residuals)
    return Averages(
        list(names),
        average,
        -reach,
        reach,
        steps,
        found / size,
        np.column_stack([drawn, trends]) / size,
    )


def find_unusual(*groupings: Averages) -> list[tuple[int, int]]:
    """Which averages and trends are too far out to be chance, furthest first.

    Each is its grouping, then its place in that, or ``TREND``. They are compared with the furthest
    of all of them in each random triangle, so in a triangle with no pattern, any at all are found
    only 5% of the time.
    """
    furthest = np.max([np.abs(g.drawn).max(axis=1, initial=0) for g in groupings], axis=0)
    needed = np.quantile(furthest, _LEVEL)
    found = [(abs(value), i, j if j < len(g.names) else TREND) for i, g in enumerate(groupings)
             for j, value in enumerate(g.against_chance) if abs(value) > needed]  # fmt: skip
    return [(i, j) for _, i, j in sorted(found, reverse=True)]


def by_origin(growth: Growth, triangles: Triangles) -> Averages:
    return average_by(growth, growth.place[0], triangles.origins)


def by_calendar(growth: Growth, triangles: Triangles) -> Averages:
    """By the period at the end of each step, which is a diagonal of the triangle."""
    names = name_diagonals(triangles)[1:]  # no step ends in the first
    return average_by(growth, sum(growth.place), names)


def by_age(growth: Growth) -> Averages:
    """Always near zero, because the factors are averages by age. So these are never tested."""
    ages = growth.before.shape[1]
    return average_by(growth, growth.place[1], [str(age + 1) for age in range(ages)])


def relative_size(growth: Growth) -> np.ndarray:
    """Each step's running total at its start, over the average at the same age."""
    before = np.where(np.isnan(growth.residual), np.nan, growth.before)
    row, column = growth.place
    count = np.maximum((~np.isnan(before)).sum(axis=0), 1)
    return before[row, column] / (np.nansum(before, axis=0) / count)[column]


def by_size(growth: Growth) -> tuple[Averages, np.ndarray]:
    """In up to five groups with as many steps each, and the middle relative size of each group."""
    size = relative_size(growth)
    count = max(1, min(_SIZES, len(size) // 4))
    order = np.argsort(np.argsort(size, kind="stable"), kind="stable")
    groups = order * count // max(len(size), 1)
    middles = np.array([np.median(size[groups == i]) for i in range(count)])
    return average_by(growth, groups, [str(i + 1) for i in range(count)]), middles


def name_diagonals(triangles: Triangles) -> list[str]:
    """The calendar period of each diagonal, from that of the first origin period."""
    origins, ages = triangles.origins, next(iter(triangles.values.values())).shape[1]
    known = ~np.isnan(next(iter(triangles.values.values())))
    rows, columns = np.nonzero(known)
    count = min(int((rows + columns).max()) + 1, len(origins) + ages - 1)
    names, last = origins[:count], origins[-1]
    for more in range(1, count - len(origins) + 1):  # claims followed after the last origin period
        is_year = len(last) == 4 and last.isdigit()
        names.append(str(int(last) + more) if is_year else f"{last} + {more}")
    return names


def weigh_factors(values: np.ndarray, development: Development) -> pl.DataFrame:
    """How far the chain ladder reserve moves if each growth factor is one standard error higher."""
    projection = chain_ladder(values, development)
    factors, weights = development.factors, development.weights
    errors = np.sqrt(np.divide(
        development.variances, weights, out=np.zeros_like(factors), where=weights > 0
    ))  # fmt: skip
    errors[errors < _NOTHING * np.abs(factors)] = 0
    ahead = np.isnan(values[:, 1:])
    grown = (ahead * projection.ultimate[:, None]).sum(axis=0)
    return pl.DataFrame({
        "age": np.arange(1, len(factors) + 1), "factor": factors, "standard_error": errors,
        "steps": (development.used & (np.nan_to_num(values[:, :-1]) > 0)).sum(axis=0),
        "reserve_moves": np.divide(
            errors * grown, factors, out=np.zeros_like(factors), where=factors != 0
        ),
    })  # fmt: skip


def chain_ladder_reserve(triangles: Triangles, basis: str, development: Development) -> float:
    """The chain ladder's total, whichever methods were asked for."""
    values = triangles.values[basis]
    settled = latest_values(triangles.values.get("paid", values)).sum()
    return float(chain_ladder(values, development).ultimate.sum() - settled)
