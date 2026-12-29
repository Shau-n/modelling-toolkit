"""The arithmetic of Markov chains, on plain arrays.

A chain is ``Steps``. Its ``values`` hold a square matrix for each band of time: chances of each
move in one period, or rates of each move if ``rates``. ``cuts`` are the times at which one band
ends and the next starts. The last band goes on for ever. Arrays may have extra axes in front of
these three, so that a thousand simulated chains are handled at once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm, null_space
from scipy.sparse.csgraph import connected_components

_TINY = 1e-12


@dataclass(frozen=True)
class Steps:
    values: np.ndarray  # ..., bands, from, to
    cuts: tuple[float, ...] = ()
    rates: bool = False

    @property
    def size(self) -> int:
        return self.values.shape[-1]

    @property
    def last(self) -> np.ndarray:
        return self.values[..., -1, :, :]

    def band(self, time: float) -> int:
        return int(np.searchsorted(self.cuts, time + _TINY, side="right"))

    def between(self, start: float, stop: float) -> np.ndarray:
        """The chance of being in each state at ``stop``, from each state at ``start``."""
        found = np.broadcast_to(np.eye(self.size), self.last.shape)
        for band, length in self._pieces(start, stop):
            matrix = self.values[..., band, :, :]
            if self.rates:
                found = found @ expm(matrix * length)
            else:
                found = found @ np.linalg.matrix_power(matrix, round(length))
        return found

    def each_period(self, start: float, periods: int) -> np.ndarray:
        """``between`` for each of the next periods, with the periods as the first axis.

        Those in the same band are the same, so that each is worked out only once.
        """
        found: dict[float, np.ndarray] = {}
        matrices = []
        for step in range(periods):
            time = start + step
            # Periods that do not cross a cut depend only on their band.
            first, last = self.band(time), self.band(time + 1 - 1e-9)
            place = first if first == last else -time - 1
            if place not in found:
                found[place] = self.between(time, time + 1)
            matrices.append(found[place])
        if not matrices:
            return np.empty((0, *self.last.shape))
        return np.stack(matrices)

    def holding(self, states: np.ndarray) -> Steps:
        """The same chain, changed so that nobody leaves these states."""
        values = self.values.copy()
        values[..., states, :] = 0
        if not self.rates:
            values[..., states, states] = 1
        return replace(self, values=values)

    def _pieces(self, start: float, stop: float) -> list[tuple[int, float]]:
        edges = [start, *(cut for cut in self.cuts if start + _TINY < cut < stop - _TINY), stop]
        return [(self.band(a), b - a) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


def classes(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which group of states each belongs to, and whether that group is ever left.

    States are in one group if each can be reached from the other. A group that is never left holds
    everyone in the end.
    """
    links = (matrix > 0) & ~np.eye(len(matrix), dtype=bool)
    _, group = connected_components(links, connection="strong")
    leaves = (links & (group[:, None] != group[None, :])).any(axis=1)
    left = np.zeros(group.max() + 1, dtype=bool)
    np.logical_or.at(left, group, leaves)
    return group, left[group]


def can_reach(matrix: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Whether each state can ever get to one of the targets."""
    links = (matrix > 0) | np.eye(len(matrix), dtype=bool)
    reach = np.zeros(len(matrix), dtype=bool)
    reach[targets] = True
    for _ in range(len(matrix)):
        reach = links @ reach
    return reach


def long_run(steps: Steps) -> np.ndarray | None:
    """The share of time in each state in the end, or None if it depends on the first state."""
    matrix = steps.last
    group, left = classes(matrix)
    staying = np.unique(group[~left])
    if len(staying) != 1:
        return None
    members = np.flatnonzero(group == staying[0])
    inner = matrix[np.ix_(members, members)]
    found = null_space((inner if steps.rates else inner - np.eye(len(members))).T)[:, 0]
    share = np.zeros(len(matrix))
    share[members] = found / found.sum()
    return share


def cycle(matrix: np.ndarray) -> int:
    """How many periods a chain in one group takes to repeat its states.

    1 means that it settles to steady shares.
    """
    group, left = classes(matrix)
    links = matrix > 0
    members = np.flatnonzero(~left)
    if not len(members):
        return 1
    level = np.full(len(matrix), -1)
    level[members[0]], queue, found = 0, [members[0]], 0
    for here in queue:
        for there in np.flatnonzero(links[here]):
            if level[there] < 0:
                level[there] = level[here] + 1
                queue.append(there)
            found = np.gcd(found, level[here] + 1 - level[there])
    return int(abs(found)) or 1


def reaching(steps: Steps, targets: np.ndarray, start: float = 0) -> np.ndarray:
    """From each state (rows), the chance of ever getting to each target, before any other."""
    held = steps.holding(targets)
    ever = _reaching_at_last(held, targets)
    return held.between(start, max([start, *held.cuts])) @ ever


def time_reaching(steps: Steps, targets: np.ndarray, start: float = 0) -> np.ndarray:
    """From each state, the average time to get to any target, times the chance of doing so."""
    held = steps.holding(targets)
    inside = np.ones(steps.size)
    inside[targets] = 0
    ever = _reaching_at_last(held, targets).sum(axis=-1)
    reach = can_reach(np.where(np.eye(steps.size, dtype=bool), 0, held.last), targets)
    use = np.flatnonzero(reach & (inside > 0))
    time = np.zeros(steps.size)
    if len(use):
        time[use] = np.linalg.solve(_leaving(held)[np.ix_(use, use)], ever[use])
    for band, length in reversed(held._pieces(start, max([start, *held.cuts]))):
        matrix = held.values[band]
        if held.rates:
            zero = np.zeros_like(matrix)
            both = expm(np.block([[matrix, np.diag(inside)], [zero, matrix]]) * length)
            time = both[: steps.size, : steps.size] @ time + both[: steps.size, steps.size :] @ ever
            ever = expm(matrix * length) @ ever
        else:
            for _ in range(round(length)):
                ever = matrix @ ever
                time = matrix @ time + inside * ever
    return time


def average_stay(steps: Steps, start: float = 0) -> np.ndarray:
    """How long one visit to each state lasts on average, entering it at ``start``."""
    leaving = -np.einsum("bii->bi", steps.values) if steps.rates else (
        1 - np.einsum("bii->bi", steps.values))  # fmt: skip
    with np.errstate(divide="ignore"):
        stay = np.where(leaving[-1] > _TINY, 1 / np.maximum(leaving[-1], 1e-300), np.inf)
    for band, length in reversed(steps._pieces(start, max([start, *steps.cuts]))):
        if steps.rates:
            kept = np.exp(-leaving[band] * length)
            with np.errstate(divide="ignore", invalid="ignore"):
                inside = np.where(leaving[band] > _TINY, (1 - kept) / leaving[band], length)
        else:
            stays = 1 - leaving[band]
            powers = stays[None, :] ** np.arange(round(length))[:, None]
            kept, inside = stays ** round(length), powers.sum(axis=0)
        stay = inside + np.where(kept > 0, kept * np.where(kept > 0, stay, 0), 0)
    return stay


def _leaving(steps: Steps) -> np.ndarray:
    return -steps.last if steps.rates else np.eye(steps.size) - steps.last


def _reaching_at_last(held: Steps, targets: np.ndarray) -> np.ndarray:
    """``reaching`` once the last band has started."""
    size = held.size
    ever = np.zeros((size, len(targets)))
    ever[targets, np.arange(len(targets))] = 1
    reach = can_reach(np.where(np.eye(size, dtype=bool), 0, held.last), targets)
    use = np.setdiff1d(np.flatnonzero(reach), targets)
    if len(use):
        ever[use] = np.linalg.solve(
            _leaving(held)[np.ix_(use, use)], held.last[np.ix_(use, targets)]
        )
    return ever
