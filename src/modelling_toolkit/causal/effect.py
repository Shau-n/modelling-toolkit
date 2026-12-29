"""What would have happened without a change, by three methods, and how uncertain that is.

Each method takes a table of totals by unit and period, and returns what it expects for the affected
units together. The effect is the actual total after the change against the expected one. It is a
ratio when the target cannot be negative, so that a trend or a season moves every unit by the same
percentage, and otherwise a difference in the average.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

LEAST_DONORS = 5
_LEVEL = 0.95
LEAST_BEFORE_SERIES = 8
_LEAST_BEFORE_SYNTHETIC = 5
_SPARE = 4  # periods needed beyond the number of parameters in a time series
_SWEEPS = 500
_TINY = 1e-10


class NotEnoughData(ValueError):
    """There is too little data for a method."""


@dataclass(frozen=True)
class Panel:
    """Totals of the target, and of rows or exposure, with a line per unit and a column per period.

    ``start`` is the first period after the change. ``years`` is the time of each period in
    years, or None if the seasons are unknown. ``noise`` is the variance that each total has from
    single rows alone, where that is known.
    """

    total: np.ndarray
    weight: np.ndarray
    affected: np.ndarray
    start: int
    ratio: bool
    position: np.ndarray
    noise: np.ndarray
    years: np.ndarray | None = None

    def before_only(self) -> Panel | None:
        """The periods before the change, as if it had happened part of the way through them."""
        after = min(self.total.shape[1] - self.start, self.start // 2)
        if after == 0:
            return None
        years = None if self.years is None else self.years[: self.start]
        return replace(
            self, total=self.total[:, : self.start], weight=self.weight[:, : self.start],
            start=self.start - after, position=self.position[: self.start],
            noise=self.noise[:, : self.start], years=years,
        )  # fmt: skip


@dataclass(frozen=True)
class Estimate:
    """``expected`` has a total for each period. ``shares`` says what each unit counts for.

    ``reach`` gives how far a 95% range extends for any run of periods after the change: on a log
    scale for a ratio, and otherwise in units of the average. It is NaN if that cannot be known.
    """

    expected: np.ndarray
    effect: float
    low: float
    high: float
    reach: Callable[[slice], float]
    shares: np.ndarray | None = None
    seasonal: bool = False


def difference_in_differences(panel: Panel) -> Estimate:
    """Expect each unit to stay at its own level before the change, and to move as the comparison
    units did.

    The spread of single units around their group says how far apart two groups drift by chance.
    """
    if len(panel.affected) == 2 and panel.start >= LEAST_BEFORE_SERIES:
        return _against_one_series(panel)
    if len(panel.affected) == 2:
        raise NotEnoughData(
            f"With one total for each side, {LEAST_BEFORE_SERIES} periods are needed before the "
            f"change, and there are {panel.start}. Name a column in unit= if there is one."
        )
    level, movement = _levels(panel)
    others = ~panel.affected
    after = slice(panel.start, None)
    total, weight = panel.total[others, after].sum(0), panel.weight[others, after]
    if panel.ratio:
        base = level[others] @ weight
        if (base <= 0).any():
            raise NotEnoughData(
                "In some period after the change, no comparison unit has anything above zero from "
                "before it."
            )
        later = total / base
        expected = level[:, None] * np.concatenate([movement, later]) * panel.weight
    else:
        later = (total - level[others] @ weight) / weight.sum(0)
        expected = (level[:, None] + np.concatenate([movement, later])) * panel.weight

    groups = [np.flatnonzero(panel.affected), np.flatnonzero(others)]

    def variance(window: slice) -> float:
        gap = (panel.total - expected)[:, window].sum(1)
        size = (expected if panel.ratio else panel.weight)[:, window].sum(1)
        if any(size[group].sum() <= 0 for group in groups):
            raise NotEnoughData("One of the groups has nothing to compare.")
        residual = np.zeros(len(gap))
        for group in groups:
            middle = size[group] * gap[group].sum() / size[group].sum()
            residual[group] = (gap[group] - middle) * (len(group) / max(len(group) - 1, 1)) ** 0.5
        known = np.concatenate([group for group in groups if len(group) > 1])
        spread = _spread(residual[known], size[known])
        return sum(spread(size[group]).sum() / size[group].sum() ** 2 for group in groups)

    return _estimate(panel, expected[panel.affected].sum(0), variance, len(level) - 2)


def _against_one_series(panel: Panel) -> Estimate:
    """Difference in differences, for one total on each side in each period.

    There are no units to compare, so the spread is how far the two drifted apart from period to
    period before the change, allowing for good or bad runs that last.
    """
    start, others = panel.start, ~panel.affected
    before = slice(None, start)
    total, weight = panel.total[panel.affected].sum(0), panel.weight[panel.affected].sum(0)
    rest = panel.total[others].sum(0) / panel.weight[others].sum(0)
    if panel.ratio:
        size = rest * weight
        if (size <= 0).any() or total[before].sum() <= 0:
            raise NotEnoughData(
                "A percentage needs a comparison group above zero in every period, and an affected "
                "group above zero before the change."
            )
        size = expected = size * total[before].sum() / size[before].sum()
        error = (total / expected - 1)[before]
    else:
        apart = (total - rest * weight)[before].sum() / weight[before].sum()
        size, expected = weight, (rest + apart) * weight
        error = ((total - expected) / weight)[before]
    variance = _lasting_variance(np.ones((len(size), 1)), size, error)
    return _estimate(panel, expected, variance, start - 1)


def synthetic_control(panel: Panel) -> Estimate:
    """The mix of comparison units that moved most like the affected ones before the change.

    Units are compared by movement around their own level, so the affected ones can be the highest
    or lowest. Uncertainty comes from treating each comparison unit as if it had been affected.
    """
    if panel.start < _LEAST_BEFORE_SYNTHETIC:
        raise NotEnoughData(
            f"Synthetic control needs {_LEAST_BEFORE_SYNTHETIC} periods before the change, and "
            f"there are {panel.start}."
        )
    others = np.flatnonzero(~panel.affected)
    usable = (panel.weight[others] > 0).all(1)
    if panel.ratio:
        usable &= panel.total[others, : panel.start].sum(1) > 0
    donors = others[usable]
    if len(donors) < LEAST_DONORS:
        raise NotEnoughData(
            f"Synthetic control needs {LEAST_DONORS} comparison groups with data in every period, "
            f"and there are {len(donors)}."
        )
    affected = panel.affected
    total = np.vstack([panel.total[affected].sum(0), panel.total[donors]])
    weight = np.vstack([panel.weight[affected].sum(0), panel.weight[donors]])
    level = total[:, : panel.start].sum(1) / weight[:, : panel.start].sum(1)
    if panel.ratio and level[0] <= 0:
        raise NotEnoughData("The affected group has nothing but zeros before the change.")
    rate = total / weight
    moves = rate / level[:, None] if panel.ratio else rate - level[:, None]
    # As in synthetic difference-in-differences: noisy units, and a long period after, need more
    # units to share the weight.
    noise = np.diff(moves[:, : panel.start]).var(axis=1) * (moves.shape[1] - panel.start) ** 0.5

    def expect(unit: int, pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        shares = _mix(moves[unit, : panel.start], moves[pool, : panel.start], noise[pool])
        path = shares @ moves[pool]
        path = path * level[unit] if panel.ratio else path + level[unit]
        expected = path * weight[unit]
        known = slice(None, panel.start)
        if panel.ratio:
            expected *= total[unit, known].sum() / expected[known].sum()
        else:
            shift = (total[unit] - expected)[known].sum() / weight[unit, known].sum()
            expected += shift * weight[unit]
        return expected, shares

    expected, shares = expect(0, np.arange(1, len(total)))
    pretend = np.array([
        expect(i, np.array([j for j in range(1, len(total)) if j != i]))[0]
        for i in range(1, len(total))
    ])  # fmt: skip

    def variance(window: slice) -> float:
        gaps = (total[1:] - pretend)[:, window].sum(1)
        sizes = (pretend if panel.ratio else weight[1:])[:, window].sum(1)
        size = (expected if panel.ratio else weight[0])[window].sum()
        return float(_spread(gaps, sizes)(np.array([size]))[0]) / size**2

    every = np.zeros(len(affected))
    every[donors] = shares
    return _estimate(panel, expected, variance, len(donors) - 1, shares=every)


def interrupted_time_series(panel: Panel) -> Estimate:
    """The trend and season before the change, carried on.

    The range allows for error in the trend, and for good or bad runs that last several periods.
    """
    start = panel.start
    total, weight = panel.total[panel.affected].sum(0), panel.weight[panel.affected].sum(0)
    if start < LEAST_BEFORE_SERIES:
        raise NotEnoughData(
            f"A time series needs {LEAST_BEFORE_SERIES} periods before the change, and there are "
            f"{start}. A comparison group (affected=) needs fewer."
        )
    if panel.ratio and total[:start].sum() <= 0:
        raise NotEnoughData("The target is zero before the change.")
    design, seasonal = _design(panel)
    x, y, w = design[:start], total[:start] / weight[:start], weight[:start]
    if panel.ratio:
        beta = _fit_log(x, y, w)
        mean = np.exp(np.minimum(design @ beta, 700))
        size, error = mean * weight, (y - mean[:start]) / mean[:start]
    else:
        beta = _least_squares(x, y, w)
        mean = design @ beta
        size, error = weight, y - mean[:start]

    variance = _lasting_variance(design, size, error)
    spare = start - x.shape[1]
    return _estimate(panel, mean * weight, variance, spare, seasonal=seasonal)


METHODS: dict[str, Callable[[Panel], Estimate]] = {
    "difference_in_differences": difference_in_differences,
    "synthetic_control": synthetic_control,
    "interrupted_time_series": interrupted_time_series,
}


# --- Uncertainty --------------------------------------------------------------------------------


def _estimate(
    panel: Panel,
    expected: np.ndarray,
    variance: Callable[[slice], float],
    spare: int,
    **details,
) -> Estimate:
    """``variance`` is that of the effect over some periods after the change."""
    from scipy.stats import norm, t

    before, after = slice(None, panel.start), slice(panel.start, None)
    total, weight, noise = (
        table[panel.affected].sum(0) for table in (panel.total, panel.weight, panel.noise)
    )
    size = expected if panel.ratio else weight
    middle = (1 + _LEVEL) / 2

    def reach(window: slice) -> float:
        # A few units can agree by chance, so the range is never narrower than chance in the
        # affected group's own rows allows. A single period may have no claims, which would look
        # like no chance at all, so each has its part of the chance in all of them.
        here = size[window].sum()
        if here <= 0:
            return np.nan
        least = noise[before].sum() / _positive(size[before].sum()) ** 2
        least += noise[after].sum() / size[after].sum() / here
        wide = float(t.ppf(middle, spare)) * variance(window) ** 0.5
        return max(wide, float(norm.ppf(middle) * least**0.5))

    actual, base = total[after].sum(), expected[after].sum()
    if not panel.ratio:
        effect, wide = (actual - base) / weight[after].sum(), reach(after)
        return Estimate(expected, effect, effect - wide, effect + wide, reach, **details)
    if base <= 0:
        raise NotEnoughData("The affected group has nothing but zeros before the change.")
    if actual <= 0:
        raise NotEnoughData("The target is zero after the change, so no range can be calculated.")
    ratio, factor = actual / base, float(np.exp(min(reach(after), 700)))
    return Estimate(expected, ratio - 1, ratio / factor - 1, ratio * factor - 1, reach, **details)


def _spread(residual: np.ndarray, size: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """The variance of a unit's total, given its size, learned from all of the units.

    A small unit varies more by chance, and every unit has some movement of its own that size does
    not reduce (Ferman and Pinto, 2019). One affected unit has no spread, so it needs this.
    """
    from scipy.optimize import nnls

    keep = size > 0
    residual, size = residual[keep], size[keep]
    if not len(size):
        raise NotEnoughData("There is no data after the change to measure uncertainty from.")
    typical = size.mean()
    share = size / typical
    (own, chance), _ = nnls(np.column_stack([share, np.ones_like(share)]), residual**2 / share)
    return lambda sizes: own * (sizes / typical) ** 2 + chance * sizes / typical


def _lasting_variance(
    design: np.ndarray, size: np.ndarray, error: np.ndarray
) -> Callable[[slice], float]:
    """The variance of the effect over some periods, when good or bad runs can last several.

    ``design`` and ``size`` cover every period, and ``error`` those before the change. The effect is
    a weighted sum of the errors in every period, so its variance is exact once the correlation
    between neighbouring periods is known.
    """
    from scipy.linalg import matmul_toeplitz

    start = len(error)
    x = design[:start]
    fitted = np.linalg.solve((x.T * size[:start]) @ x, x.T * size[:start])
    correlation, scale = _persistence(x, error, size[:start])
    lasting = correlation ** np.arange(len(size))

    def variance(window: slice) -> float:
        combination = np.zeros(len(size))
        combination[window] = size[window] / size[window].sum()
        combination[:start] = -(combination[window] @ design[window]) @ fitted
        combination /= size**0.5
        return scale * float(combination @ matmul_toeplitz(lasting, combination))

    return variance


def _persistence(x: np.ndarray, error: np.ndarray, size: np.ndarray) -> tuple[float, float]:
    """The correlation between neighbouring periods, and the scale of the errors.

    It uses restricted likelihood, because plain residuals understate the correlation, and averages
    over how likely each value is, because a short series cannot settle on one.
    """
    from scipy.linalg import toeplitz

    root = size**0.5
    design, scaled = x * root[:, None], error * root
    spare = len(error) - x.shape[1]
    values = np.linspace(0, 0.9, 19)
    likelihood, scales = np.zeros(len(values)), np.zeros(len(values))
    for i, value in enumerate(values):
        lasting = toeplitz(value ** np.arange(len(error)))
        inverse = np.linalg.inv(lasting)
        inner = design.T @ inverse @ design
        left = scaled - design @ np.linalg.solve(inner, design.T @ inverse @ scaled)
        scales[i] = max(left @ inverse @ left / spare, _TINY**2)
        likelihood[i] = -0.5 * (
            np.linalg.slogdet(lasting)[1] + np.linalg.slogdet(inner)[1]
            + spare * np.log(scales[i])
        )  # fmt: skip
    chance = np.exp(likelihood - likelihood.max())
    chance /= chance.sum()
    return float(chance @ values), float(chance @ scales)


# --- Fitting ------------------------------------------------------------------------------------


def _levels(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """The level of each unit and the movement of each period, from before the change."""
    total, weight = panel.total[:, : panel.start], panel.weight[:, : panel.start]
    by_unit, by_period = total.sum(1), total.sum(0)
    if panel.ratio:
        movement = np.ones(panel.start)
        for _ in range(_SWEEPS):
            level = by_unit / _positive(weight @ movement)
            new = by_period / _positive(level @ weight)
            new /= _positive(new.mean())
            if np.abs(new - movement).max() < _TINY:
                break
            movement = new
        return by_unit / _positive(weight @ movement), movement
    movement = np.zeros(panel.start)
    for _ in range(_SWEEPS):
        level = (by_unit - weight @ movement) / _positive(weight.sum(1))
        new = (by_period - level @ weight) / _positive(weight.sum(0))
        new -= new.mean()
        if np.abs(new - movement).max() <= _TINY * (1 + np.abs(level).max()):
            break
        movement = new
    return (by_unit - weight @ movement) / _positive(weight.sum(1)), movement


def _positive(value):
    """Avoids dividing by zero, where the number above it is zero too."""
    return np.where(value > 0, value, 1.0)


def _mix(target: np.ndarray, donors: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Shares of at least zero that add up to one, and follow the target as closely as they can."""
    from scipy.optimize import nnls

    scale = float(np.sqrt((donors**2).mean() + (target**2).mean())) or 1.0
    penalty = np.diag((len(target) * noise) ** 0.5)
    total = 1e4 * scale
    left = np.vstack([donors.T, penalty, np.full(len(donors), total)])
    right = np.concatenate([target, np.zeros(len(donors)), [total]])
    shares, _ = nnls(left, right)
    return shares / shares.sum()


def _design(panel: Panel) -> tuple[np.ndarray, bool]:
    """A level, a trend and, with two years of dates before the change, a yearly season."""
    start, position = panel.start, panel.position
    trend = (position - position[:start].mean()) / np.ptp(position[:start])
    design = np.column_stack([np.ones(len(trend)), trend])
    if panel.years is None or np.ptp(panel.years[:start]) < 1.9:
        return design, False
    for times in (1, 2):
        angle = 2 * np.pi * times * panel.years
        for wave in (np.sin(angle), np.cos(angle)):
            wider = np.column_stack([design, wave])
            full = np.linalg.matrix_rank(wider[:start], tol=1e-2) == wider.shape[1]
            if full and start >= wider.shape[1] + _SPARE:
                design = wider
    return design, design.shape[1] > 2


def _least_squares(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.linalg.solve((x.T * w) @ x, (x.T * w) @ y)


def _fit_log(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Poisson regression, which only needs the mean to be right."""
    average = np.average(y, weights=w)
    eta = np.log((y + average) / 2)
    for _ in range(50):
        mean = np.exp(np.clip(eta, -700, 700))
        beta = _least_squares(x, eta + (y - mean) / mean, w * mean)
        new = x @ beta
        if np.abs(new - eta).max() < _TINY:
            break
        eta = new
    return beta
