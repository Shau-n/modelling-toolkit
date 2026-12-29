"""The chance that claims use up the premiums and the capital, worked out on a grid.

Claims arrive as a Poisson process, whose rate may be higher or lower in a whole year. Amounts are
rounded to a grid in a way that keeps their mean. Nothing here is simulated, so a small chance is as
exact as a large one. ``ruin.md`` in the design notes says how far off the grid can be.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import fft, optimize, signal, special, stats

# Cells, and steps of premium, across the capital. Later ones are for when that is too much work.
_FINE = (1000, 100), (500, 50), (250, 25)
_COARSE = (250, 40), (200, 20), (150, 12)  # for ranges, which only need the ratio between versions
_EVER = 4000, 2000  # cells for ruin at any time in the future, which needs no steps
_SHOCKS = 9, 5  # sizes of year, when the claim rate varies: for answers, then for ranges
_TILT = 20  # keeps what falls off the end of a Fourier transform below e^-20
_SPREAD = 8  # standard deviations of surplus to follow above what is expected
_NEGLIGIBLE = 1e-3  # of the chance at the largest capital, below which paths need not be followed
_BUDGET = 1e8  # cells times steps
_DOUBLINGS = 40
_CURVED, _PARTS = 10, 50  # cells where most claims are, and the parts to split each into


@dataclass(frozen=True)
class Book:
    """The claims and premium of a year, for one or more versions of the claim size curve.

    ``share_above`` takes amounts and returns versions by amounts, before any reinsurance. ``most``
    is the most that is paid for one claim, and ``mean`` is the average paid. ``variation``
    is how much the claim rate of a year varies, as a share of its average.
    """

    share_above: Callable[[np.ndarray], np.ndarray]
    mean: np.ndarray
    most: float
    rate: float
    premium: float
    variation: float = 0.0

    @property
    def used(self) -> np.ndarray:
        """The share of the premium that claims are expected to take."""
        return self.rate * self.mean / self.premium

    def sizes(self, cell: float, count: int) -> np.ndarray:
        """The chance of each amount on a grid, with larger claims left off the end.

        A claim between two points is shared between them so that its mean is kept.
        """
        above = self.averages(cell, count)
        return np.clip(np.hstack([1 - above[:, [0]], above[:, :-1] - above[:, 1:]]), 0, 1)

    def averages(self, cell: float, count: int) -> np.ndarray:
        """The average of ``share_above`` over each cell, by Simpson's rule.

        Differences between limited means would give the same, but lose too many digits.
        """
        first = min(_CURVED, count)
        close = self._simpson(np.arange(first * _PARTS) * cell / _PARTS, cell / _PARTS)
        close = close.reshape(len(close), first, _PARTS).sum(axis=2)
        return np.hstack([close, self._simpson(np.arange(first, count) * cell, cell)]) / cell

    def _simpson(self, low: np.ndarray, width: float) -> np.ndarray:
        """The area under ``share_above`` from each amount to ``width`` beyond it."""
        widths = np.clip(self.most - low, 0, width)  # nothing is paid above ``most``
        ends = self.share_above(np.append(low, low + widths))
        middle = self.share_above(low + widths / 2)
        return (ends[:, : len(low)] + 4 * middle + ends[:, len(low) :]) * widths / 6

    def shocks(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Sizes of year relative to an average one, and their weights, for a gamma spread."""
        if self.variation == 0:
            return np.ones(1), np.ones(1)
        nodes, weights = special.roots_hermitenorm(count)
        shape = 1 / self.variation**2
        sizes = stats.gamma.ppf(stats.norm.cdf(nodes), shape, scale=1 / shape)
        weights = weights / weights.sum()
        return sizes / (sizes @ weights), weights


def ruin_chance(
    book: Book, capital: np.ndarray, years: float | None, yearly: bool, fine: bool = True
) -> np.ndarray:
    """The chance of ruin for each version and each capital. ``years=None`` means ever."""
    capital = np.asarray(capital, dtype=float)
    found = np.empty((len(book.mean), len(capital)))
    size = np.maximum(capital, _typical(book, years))
    # A grid that suits a large capital is too coarse for one that is much smaller. That matters
    # less for the ratio between versions.
    level = np.ceil(np.log(size) / np.log(8)) if fine else np.zeros(len(size))
    for each in np.unique(level):
        group = level == each
        grid, chance = _curve(book, float(size[group].max()), years, yearly, fine)
        logs = np.log(np.maximum(chance, 1e-300))
        for i, row in enumerate(logs):
            found[i, group] = np.exp(np.interp(capital[group], grid, row))
    return found


def capital_for(
    book: Book, target: float, years: float | None, yearly: bool, near: float | None = None
) -> tuple[np.ndarray, float]:
    """The smallest capital that keeps the chance of ruin at or below ``target``, for each version.

    The second result is for the average chance, over every version after the first. Pass ``near``,
    the answer for the first version, to work out the rest on a coarser grid.
    """
    versions = len(book.mean)
    needed = np.full(versions + 1, np.nan)
    if years is None:
        certain = book.used >= 1
        needed[np.append(certain, versions > 1 and certain[1:].mean() >= target)] = np.inf
    top = 4 * _typical(book, years)
    if near is not None and np.isfinite(near):
        top = max(top, 2 * near)
    known = 0.0  # a capital that is too little for every version still sought
    for _ in range(_DOUBLINGS):
        grid, found = _curve(book, top, years, yearly, near is None)
        grid, found = grid[grid <= top], found[:, grid <= top]
        found = np.vstack([found, found[min(1, versions - 1) :].mean(axis=0)])
        for i in np.flatnonzero(np.isnan(needed)):
            if found[i, 0] <= target:
                needed[i] = 0
            elif found[i, -1] <= target:
                logs = np.log(np.maximum(found[i], 1e-300))
                needed[i] = max(known, np.interp(-np.log(target), -logs, grid))
        if not np.isnan(needed).any():
            break
        known, top = top, 4 * top
    needed = np.where(np.isnan(needed), np.inf, needed)
    return needed[:-1], float(needed[-1])


def adjustment(book: Book) -> float:
    """Lundberg's coefficient, for claims that have a limit: ruin is below exp(-it * capital).

    It is where the gain from premium balances the gain from claims, both on an exponential scale.
    """
    cells = 4000
    sizes = book.sizes(book.most / cells, cells + 1)[0]
    amounts = np.arange(cells + 1) / cells

    def balance(power: float) -> float:
        return sizes @ np.expm1(power * amounts) / power - book.premium / (book.rate * book.most)

    if book.used[0] >= 1:
        return 0.0
    high = 1.0
    while balance(high) < 0:
        high *= 2
    return optimize.brentq(balance, 1e-9, high) / book.most


def surplus_paths(
    book: Book, capital: float, years: float, count: int, steps: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Imagined futures, as paths by steps: the time as a share of the whole, and the surplus."""
    income = book.premium * years / steps
    cells = 4096
    cell = (capital + book.premium * years) / cells
    whole = max(1, round(years))
    shape = 1 / book.variation**2 if book.variation else np.inf
    factor = np.ones((count, whole)) if np.isinf(shape) else rng.gamma(
        shape, 1 / shape, (count, whole))  # fmt: skip
    year = np.minimum(np.arange(steps) * whole // steps, whole - 1)
    claims = rng.poisson(factor[:, year] * book.rate * years / steps)
    # A claim beyond the grid is more than all there could be, so its exact size does not matter.
    share = np.cumsum(book.sizes(cell, cells)[0])
    amounts = np.searchsorted(share, rng.random(claims.sum())) * cell
    ends = np.concatenate([[0], np.cumsum(amounts)])[np.cumsum(claims.ravel())]
    cost = np.diff(np.concatenate([[0], ends])).reshape(count, steps)
    surplus = capital + np.cumsum(income - cost, axis=1)
    return np.arange(steps + 1) / steps, np.hstack([np.full((count, 1), capital), surplus])


# --- On the grid ----------------------------------------------------------------------------------


def _curve(
    book: Book, largest: float, years: float | None, yearly: bool, fine: bool
) -> tuple[np.ndarray, np.ndarray]:
    if years is None:
        return _ever(book, largest, fine)
    return _within(book, largest, years, yearly, fine)


def _typical(book: Book, years: float | None) -> float:
    """A capital below which the chance hardly changes, so that a grid need be no finer."""
    typical = float(book.mean[0])
    if years is None:
        return typical
    count = book.rate * years
    varied = book.variation * book.rate * typical * np.sqrt(years)
    return float(np.hypot(typical * np.sqrt(max(count, 1)), varied)) / 2


def _ever(book: Book, largest: float, fine: bool) -> tuple[np.ndarray, np.ndarray]:
    """Pollaczek and Khinchine's formula. The largest fall in surplus is a sum of a random number
    of new lows, each the size of a claim's excess, so ruin is the chance that it exceeds capital.

    Each low is rounded up and then down, which puts the answer between the two. Their chances fall
    at rates a little either side of the true one, so the geometric mean is the closest.
    """
    cells = _EVER[0 if fine else 1]
    grid = np.arange(cells + 1) * largest / cells
    found = np.ones((len(book.mean), cells + 1))
    above = book.averages(grid[1], cells)
    for i in np.flatnonzero(book.used < 1):
        used = book.used[i]
        lows = above[i] * grid[1] / book.mean[i]
        sides = []
        for masses in (np.append(0, lows), np.append(lows, 0)):
            total = np.append(1, np.zeros(cells))
            chance = signal.lfilter(
                [1 - used], np.append(1, np.zeros(cells)) - used * masses, total
            )
            sides.append(1 - np.cumsum(chance))
        found[i] = np.sqrt(np.maximum(sides[0], 0) * np.maximum(sides[1], 0))
        found[i, 0] = used  # exact, whatever the size of a cell
    return grid, np.minimum.accumulate(found, axis=1)  # rounding error may rise again


def _within(
    book: Book, largest: float, years: float, yearly: bool, fine: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Work back from the end, one step of premium at a time.

    Within a step the claims come first and then the premium, which overstates ruin. The other order
    understates it, and is the same sum with one more step of premium. The geometric mean is very
    close to checking at every moment. A check at the end of each year is the second order, with one
    step a year.
    """
    # The rate changes with the year. Without that, the whole time can be treated as one period.
    split = yearly or book.variation > 0
    periods, length = (round(years), 1.0) if split else (1, years)
    income = book.premium * length
    top = _highest(book, largest, years)
    shocks, weights = book.shocks(_SHOCKS[0 if fine else 1])
    for cells, steps in _FINE if fine else _COARSE:
        each = 1 if yearly else int(np.ceil(income / largest * steps))
        jump = max(1, round(income / each / (largest / cells)))
        cell = income / each / jump
        count = int(np.ceil(top / cell)) + jump + 1
        work = count * each * periods * len(book.mean) * len(shocks)
        if work <= _BUDGET:
            break

    size = fft.next_fast_len(2 * count, real=True)
    workers = os.cpu_count() if len(book.mean) > 1 else 1
    tilt = np.exp(-_TILT / size * np.arange(count))
    sizes = fft.rfft(book.sizes(cell, count) * tilt, size)
    ruined = np.zeros((len(book.mean), count))
    parts = []
    for shock in shocks:
        rate = book.rate * shock * length / each
        claims = np.clip(fft.irfft(np.exp(rate * (sizes - 1)), size)[:, :count] / tilt, 0, 1)
        parts.append((fft.rfft(claims, size), np.clip(1 - np.cumsum(claims, axis=1), 0, 1)))
    for _ in range(periods):
        after = np.zeros_like(ruined)
        for weight, (claims, too_large) in zip(weights, parts, strict=True):
            now = ruined
            for _ in range(each):
                ahead = np.zeros_like(now)
                ahead[:, :-jump] = now[:, jump:]
                moved = fft.rfft(ahead, size, workers=workers) * claims
                kept = fft.irfft(moved, size, workers=workers)[:, :count]
                now = np.clip(too_large + kept, 0, 1)
            after += weight * now
        ruined = after
    last = count - jump
    paid_first = ruined[:, jump:]
    found = paid_first if yearly else np.sqrt(ruined[:, :last] * paid_first)
    grid, found = np.arange(last) * cell, np.minimum.accumulate(found, axis=1)
    if book.variation == 0 and (book.used < 1).any():
        # Ruin by a date is no likelier than ruin ever, which has no steps to be too large.
        near = grid <= largest
        wide, ever = _ever(book, largest, fine)
        for i, row in enumerate(ever):
            found[i, near] = np.minimum(found[i, near], np.interp(grid[near], wide, row))
    return grid, found


def _highest(book: Book, largest: float, years: float) -> float:
    """How high a surplus has to be followed. From above it, ruin is not worth counting."""
    cells = 1000
    sizes = book.sizes(largest / cells, cells)
    amounts = np.arange(cells) * largest / cells
    square = (sizes @ amounts**2 + largest**2 * (1 - sizes.sum(axis=1))).max()
    varied = book.variation * book.rate * book.mean[0]
    spread = book.rate * years * square + years * varied**2
    gain = max(book.premium - book.rate * book.mean.min(), 0) * years
    top = largest + min(gain + _SPREAD * np.sqrt(spread), book.premium * years)
    if book.variation == 0 and (book.used < 1).all():
        wide = largest
        now = _ever(book, largest, False)[1][:, -1]
        while wide < top:
            wide *= 2
            if (_ever(book, wide, False)[1][:, -1] <= _NEGLIGIBLE * now).all():
                return min(wide, top)
    return top
