"""The range of outcomes around the chain ladder, by simulation (England and Verrall, 2002)."""

from __future__ import annotations

import numpy as np

from modelling_toolkit.reserving.methods import Development, used_links

_MOST_CELLS = 10_000_000  # held in memory at once


def simulate_reserves(
    values: np.ndarray,
    development: Development,
    recent: int | None,
    simulations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulated reserves, one row for each simulation and one column for each origin.

    Residuals from an over-dispersed Poisson model are shuffled to make other triangles that could
    have happened. Each is projected again, and gamma noise is added to its future payments.
    """
    known = ~np.isnan(values)
    used = used_links(values, recent)
    ends = known.sum(axis=1) - 1
    # With only recent periods, an origin's history starts from the total before the first one used.
    starts = np.where(used.any(axis=1), used.argmax(axis=1), ends)
    ages = np.arange(values.shape[1])
    inside = known & (ages >= starts[:, None])
    first = ages == starts[:, None]

    def steps(running: np.ndarray) -> np.ndarray:
        change = np.diff(running, axis=1, prepend=0)
        return np.where(inside, np.where(first, running, change), 0)

    # Work back from the latest totals with the average factors.
    fitted = np.where(known, values, 0.0)
    for j in range(values.shape[1] - 2, -1, -1):
        earlier = known[:, j + 1]
        factor = development.factors[j]
        fitted[earlier, j] = fitted[earlier, j + 1] / factor if factor else 0
    mean = steps(fitted)
    size = np.sqrt(np.abs(mean))
    residuals = np.divide(steps(values) - mean, size, out=np.zeros_like(mean), where=size > 0)
    cells = int(inside.sum())
    spare = cells - len(values) - (values.shape[1] - 1)
    if spare < 1:
        raise ValueError("The triangle is too small to simulate. Pass simulations=0.")
    scale = float((residuals[inside] ** 2).sum() / spare)
    pool = residuals[inside] * np.sqrt(cells / spare)

    batch = max(1, _MOST_CELLS // values.size)
    parts = []
    for start in range(0, simulations, batch):
        count = min(batch, simulations - start)
        drawn = mean + size * rng.choice(pool, (count, *values.shape))
        running = np.where(inside, drawn, 0).cumsum(axis=2)
        before = (running[:, :, :-1] * used).sum(axis=1)
        after = (running[:, :, 1:] * used).sum(axis=1)
        factors = np.divide(after, before, out=np.ones_like(before), where=before > 0)
        reserves = np.zeros((count, len(values)))
        total = running[:, np.arange(len(values)), ends]
        for j in range(values.shape[1]):
            if j < values.shape[1] - 1:
                growing, factor = ends <= j, factors[:, [j]]
            else:
                growing, factor = np.ones(len(values), bool), np.array([[development.tail]])
            expected = np.where(growing, total * (factor - 1), 0)
            total = total + expected
            reserves += _with_noise(expected, scale, rng)
        parts.append(reserves)
    return np.concatenate(parts)


def _with_noise(expected: np.ndarray, scale: float, rng: np.random.Generator) -> np.ndarray:
    """Gamma amounts with variance ``scale`` times the mean. Negative ones are mirrored."""
    if scale == 0:
        return expected
    return np.sign(expected) * rng.standard_gamma(np.abs(expected) / scale) * scale
