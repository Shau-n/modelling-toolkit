"""A Bayesian reserving model, whose ranges were tested against real outcomes (Meyers, 2015, 2019).

The running total of origin ``w`` at age ``d`` is lognormal around

    level[w] + pattern[d] * (1 - speed) ** w + link * (how far origin w - 1 was from its own mean)

``speed`` lets claims settle a little faster or slower each period, and ``link`` lets neighbouring
origins be high or low together. The chain ladder has neither, which is why its ranges are too
narrow. Variation falls with age.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MOST_PERIODS = 15  # beyond this it is slow, and does not always settle

_CHAINS, _STEPS, _KEEP_EVERY = 60, 3_000, 10
_WIDE = 10.0  # the variance of the priors for levels and the pattern, on a log scale
_SPEED_SPREAD = 0.05
_LIMIT = 15.0  # of the logit of a variance, to stop it growing without limit


@dataclass(frozen=True)
class Posterior:
    """Simulated completed triangles, and what was learned about the two extra effects."""

    average: np.ndarray  # the expected triangle, with what is known left as it is
    ultimate: np.ndarray  # by simulation and origin, before the tail
    speed: np.ndarray
    link: np.ndarray
    mixing: float  # the R-hat statistic. Near 1 means that the simulation has settled


def fit_bayesian(values: np.ndarray, simulations: int, rng: np.random.Generator) -> Posterior:
    """Sample the model. Every known running total has to be positive."""
    model = _Model(values)
    kept, mixing = _sample(model, rng)
    draws = kept[rng.integers(len(kept), size=simulations)]
    average, ultimate = model.complete(draws, rng)
    return Posterior(average, ultimate, draws[:, 0], np.tanh(draws[:, 1]), mixing)


class _Model:
    """The levels and the pattern are linear, so they are solved exactly (integrated out).

    That leaves few enough numbers to sample quickly: speed, the inverse tanh of link, and one step
    of variance for each age (as a logit, because each is uniform from 0 to 1).
    """

    def __init__(self, values: np.ndarray) -> None:
        self.values = values
        self.origins, self.ages = values.shape
        self.size = 2 + self.ages
        known = ~np.isnan(values)
        self.row, self.column = np.nonzero(known)
        # Only relative levels matter, so start from the size of the first origin.
        self.base = np.log(values[known]).mean()
        self.y = np.log(values[known]) - self.base
        place = np.full(values.shape, -1)
        place[known] = np.arange(known.sum())
        above = np.vstack([np.full(self.ages, -1), place[:-1]])
        self.before = above[known]  # the cell for the previous origin at the same age
        self.linked = self.before >= 0
        # One level for each origin, then the pattern for each age but the last, where it is 0.
        self.terms = self.origins + self.ages - 1
        self.levels = np.zeros((len(self.y), self.terms))
        self.levels[np.arange(len(self.y)), self.row] = 1
        self.young = np.flatnonzero(self.column < self.ages - 1)

    def start(self, chains: int, rng: np.random.Generator) -> np.ndarray:
        return np.column_stack([
            rng.normal(0, 0.02, chains), rng.normal(0, 0.2, chains),
            rng.normal(-5, 1.5, (chains, self.ages)),
        ])  # fmt: skip

    def _variances(self, draws: np.ndarray) -> np.ndarray:
        steps = 1 / (1 + np.exp(-draws[:, 2:]))
        return steps[:, ::-1].cumsum(axis=1)[:, ::-1]

    def _solve(self, draws: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The Cholesky factor of the precision of the linear terms, and what goes with it."""
        design = np.repeat(self.levels[None], len(draws), axis=0)
        pattern = (1 - draws[:, [0]]) ** self.row[self.young]
        design[:, self.young, self.origins + self.column[self.young]] = pattern
        y = np.repeat(self.y[None], len(draws), axis=0)
        link = np.tanh(draws[:, 1])
        shifted = design[:, self.before[self.linked]]
        design[:, self.linked] -= link[:, None, None] * shifted
        y[:, self.linked] -= link[:, None] * self.y[self.before[self.linked]]
        scale = 1 / np.sqrt(self._variances(draws)[:, self.column])
        design *= scale[:, :, None]
        y *= scale
        turned = np.swapaxes(design, 1, 2)
        precision = turned @ design + np.eye(self.terms) / _WIDE
        factor = np.linalg.cholesky(precision)
        whitened = np.linalg.solve(factor, turned @ y[:, :, None])[:, :, 0]
        fit = np.log(scale).sum(axis=1) - (y**2).sum(axis=1) / 2
        return factor, whitened, fit

    def log_density(self, draws: np.ndarray) -> np.ndarray:
        inside = np.abs(draws[:, 2:]).max(axis=1) < _LIMIT
        inside &= (np.abs(draws[:, 0]) < 0.9) & (np.abs(draws[:, 1]) < 5)
        result = np.full(len(draws), -np.inf)
        some = draws[inside]
        if not len(some):
            return result
        factor, whitened, fit = self._solve(some)
        fit += (whitened**2).sum(axis=1) / 2
        fit -= np.log(np.diagonal(factor, axis1=1, axis2=2)).sum(axis=1)
        logits = some[:, 2:]
        fit -= (logits + 2 * np.log1p(np.exp(-logits))).sum(axis=1)
        fit -= (some[:, 0] / _SPEED_SPREAD) ** 2 / 2
        # The link is 2x - 1 with x from a beta(2, 2). One factor is that, and one is for the tanh.
        fit += 2 * np.log1p(-(np.tanh(some[:, 1]) ** 2))
        result[inside] = fit
        return result

    def complete(
        self, draws: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        terms = []
        for part in np.array_split(draws, max(1, len(draws) // 1_000)):
            factor, whitened, _ = self._solve(part)
            noisy = whitened + rng.standard_normal(whitened.shape)
            terms.append(np.linalg.solve(np.swapaxes(factor, 1, 2), noisy[:, :, None])[:, :, 0])
        terms = np.concatenate(terms)
        level = terms[:, : self.origins] + self.base
        pattern = np.column_stack([terms[:, self.origins :], np.zeros(len(draws))])
        spread, link = np.sqrt(self._variances(draws)), np.tanh(draws[:, 1])
        average = self.values.copy()
        ultimate = np.empty((len(draws), self.origins))
        for age in range(self.ages):
            above = np.zeros(len(draws))
            for origin in range(self.origins):
                mean = level[:, origin] + pattern[:, age] * (1 - draws[:, 0]) ** origin
                known = self.values[origin, age]
                if np.isnan(known):
                    centre = mean + link * above
                    total = centre + spread[:, age] * rng.standard_normal(len(draws))
                    average[origin, age] = np.exp(centre + spread[:, age] ** 2 / 2).mean()
                else:
                    total = np.full(len(draws), np.log(known))
                above = total - mean
                if age == self.ages - 1:
                    ultimate[:, origin] = np.exp(total)
        return average, ultimate


def _sample(model: _Model, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Many chains at once, each moving by the difference between two others (ter Braak, 2006)."""
    draws = model.start(_CHAINS, rng)
    density = model.log_density(draws)
    each = np.arange(_CHAINS)
    kept = []
    for step in range(_STEPS):
        one, two = ((each + rng.integers(1, _CHAINS, _CHAINS)) % _CHAINS for _ in range(2))
        # Smaller moves, and moves of only some of the numbers, are accepted more often.
        size = 2.38 / np.sqrt(2 * model.size) * rng.choice([0.3, 0.6, 1], (_CHAINS, 1))
        if step % 10 == 0:
            size = np.ones((_CHAINS, 1))  # lets a chain jump between separate peaks
        moved = rng.random(draws.shape) < rng.choice([0.3, 0.6, 1], (_CHAINS, 1))
        jitter = rng.normal(0, 1e-3, draws.shape)
        proposal = draws + moved * (size * (draws[one] - draws[two]) + jitter)
        there = model.log_density(proposal)
        accepted = np.log(rng.random(_CHAINS)) < there - density
        draws[accepted], density[accepted] = proposal[accepted], there[accepted]
        if step >= _STEPS // 3 and step % _KEEP_EVERY == 0:
            kept.append(draws.copy())
    history = np.stack(kept)
    return history.reshape(-1, model.size), _r_hat(history[:, :, :2])


def _r_hat(history: np.ndarray) -> float:
    """The largest R-hat over speed and link, with each chain cut in two."""
    half = len(history) // 2
    chains = np.concatenate([history[:half], history[half : 2 * half]], axis=1)
    within = chains.var(axis=0, ddof=1).mean(axis=0)
    between = chains.mean(axis=0).var(axis=0, ddof=1)
    return float(np.sqrt((half - 1) / half + between / within).max())
