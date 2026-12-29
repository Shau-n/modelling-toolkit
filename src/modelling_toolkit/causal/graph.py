"""Find the graph of direct links that best explains a table, and which way its arrows must point.

A graph is scored by how well each column is predicted by its parents, less a cost for each extra
parameter. Everything is computed from one covariance matrix, so the cost of a search does not
depend on the number of rows.

The search is the best order score search (BOSS) of Andrews et al. (2023): move one column at a time
to its best place in an order of causes before effects, choosing parents among the earlier columns.

Several graphs can fit equally well, for example ``a -> b`` and ``b -> a``. ``settled_arrows`` keeps
only the arrows that all of them share.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from itertools import combinations, permutations
from statistics import NormalDist

import numpy as np

_RIDGE = 1e-6
_GAIN = 1e-6
_MOST_PARENTS = 12
_MOST_SWEEPS = 20

Parents = list[frozenset[int]]
Cost = Callable[[int], float]


def bic(rows: float, factor: float) -> Cost:
    """The Bayesian information criterion, times a factor. A sparse graph needs a larger one."""
    return lambda parameters: factor * float(np.log(rows)) * parameters


def equal_chance(rows: float) -> Cost:
    """A chi-squared threshold that a useless column passes equally rarely, whatever its size.

    With one parameter it equals BIC, whose threshold is far too high for a category with many
    levels.
    """
    normal = NormalDist()
    z = normal.inv_cdf(1 - 2 * normal.cdf(-(float(np.log(rows)) ** 0.5)))

    @lru_cache
    def cost(parameters: int) -> float:  # Wilson and Hilferty's approximation
        spread = 2 / (9 * parameters)
        return parameters * (1 - spread + z * spread**0.5) ** 3

    return cost


class Score:
    """How much a column's fit improves with each possible extra parent.

    Args:
        covariance: of the encoded columns, each scaled to a variance of about one.
        blocks: the encoded columns that belong to each original column.
        rows: how many independent rows the covariance stands for.
        cost: what a parent must gain to be worth adding, given its number of parameters.
    """

    def __init__(
        self, covariance: np.ndarray, blocks: Sequence[slice], rows: float, cost: Cost
    ) -> None:
        self._covariance = covariance + _RIDGE * np.eye(len(covariance))
        self._blocks = blocks
        self._rows = rows
        self._cost = cost
        starts = np.array([block.start for block in blocks])
        sizes = np.array([block.stop - block.start for block in blocks])
        self._same_size = [
            (np.flatnonzero(sizes == size), starts[sizes == size, None] + np.arange(size))
            for size in np.unique(sizes)
        ]
        self._gains: dict[tuple[int, frozenset[int]], np.ndarray] = {}

    def gains(self, child: int, parents: frozenset[int]) -> np.ndarray:
        """The change in score from adding each column to a child's parents."""
        key = (child, parents)
        if key not in self._gains:
            self._gains[key] = self._compute(child, parents)
        return self._gains[key]

    def explained(self, child: int, parents: frozenset[int], extra: int) -> float:
        """The share, from 0 to 1, of what the parents leave open that one more would explain."""
        sizes = [part.stop - part.start for part in (self._blocks[child], self._blocks[extra])]
        gain = float(self.gains(child, parents)[extra]) + self._cost(sizes[0] * sizes[1])
        return max(0.0, 1 - float(np.exp(-gain / self._rows)))

    def _compute(self, child: int, parents: frozenset[int]) -> np.ndarray:
        left, own = self._covariance, self._blocks[child]
        if parents:  # keep only what the parents do not explain
            given = np.concatenate([np.arange(len(left))[self._blocks[p]] for p in sorted(parents)])
            left = left - left[:, given] @ np.linalg.solve(left[np.ix_(given, given)], left[given])
        before = left[own, own]
        gains = np.full(len(self._blocks), -np.inf)
        for others, columns in self._same_size:  # solved together, which is much faster
            free = np.array([other != child and other not in parents for other in others])
            others, columns = others[free], columns[free]
            across = left[own][:, columns].transpose(1, 0, 2)
            within = left[columns[:, :, None], columns[:, None, :]]
            explained = across @ np.linalg.solve(within, across.transpose(0, 2, 1))
            remaining = np.linalg.slogdet(before - explained)[1]
            improvement = self._rows * (np.linalg.slogdet(before)[1] - remaining)
            gains[others] = improvement - self._cost(len(before) * columns.shape[1])
        return gains


def find_graph(score: Score, before: np.ndarray, rng: np.random.Generator) -> Parents:
    """The parents of each column in the best graph found.

    ``before[a, b]`` says that ``a`` comes before ``b``, so that ``b`` cannot be a cause of ``a``.
    If ``a`` is before ``b`` and ``b`` before ``c``, then ``a`` must be marked as before ``c``.
    """
    # Sorting by the number of earlier columns respects ``before``.
    shuffled = rng.permutation(len(before))
    order = shuffled[np.argsort(before.sum(axis=0)[shuffled], kind="stable")].tolist()
    for _ in range(_MOST_SWEEPS):
        moved = False
        for column in rng.permutation(len(before)).tolist():
            moved |= _place(column, order, before, score)
        if not moved:
            break
    parents: Parents = [frozenset()] * len(before)
    for place, column in enumerate(order):
        parents[column] = choose_parents(column, order[:place], score)[0]
    return parents


def _place(column: int, order: list[int], before: np.ndarray, score: Score) -> bool:
    """Move a column to its best place in the order. Returns whether it moved."""
    old = order.index(column)
    order.remove(column)
    first = max((i + 1 for i, other in enumerate(order) if before[other, column]), default=0)
    last = min((i for i, other in enumerate(order) if before[column, other]), default=len(order))
    totals = np.zeros(last - first + 1)
    for place in range(first, last + 1):
        totals[place - first] += choose_parents(column, order[:place], score)[1]
        if place < last:
            other, earlier = order[place], order[:place]
            totals[place - first + 1 :] += choose_parents(other, earlier, score)[1]
            totals[: place - first + 1] += choose_parents(other, [*earlier, column], score)[1]
    best = int(totals.argmax())
    if totals[best] <= totals[old - first] + _GAIN:
        best = old - first
    order.insert(first + best, column)
    return first + best != old


def choose_parents(
    child: int, candidates: Sequence[int], score: Score
) -> tuple[frozenset[int], float]:
    """Add the most useful parent until none helps, then drop any that no longer do."""
    parents: frozenset[int] = frozenset()
    total = 0.0
    allowed = np.array(candidates, dtype=int)
    while len(allowed) and len(parents) < _MOST_PARENTS:
        gains = score.gains(child, parents)[allowed]
        best = int(gains.argmax())
        if gains[best] <= _GAIN:
            break
        parents |= {int(allowed[best])}
        total += float(gains[best])
    while len(parents) > 1:
        without = {p: float(score.gains(child, parents - {p})[p]) for p in parents}
        weakest = min(without, key=without.get)
        if without[weakest] > 0:
            break
        parents -= {weakest}
        total -= without[weakest]
    return parents, total


def orient(parents: Parents, arrows: np.ndarray, before: np.ndarray) -> Parents:
    """Point each link the way that most halves of the data settled on, without making a cycle.

    One graph is then used for everything. The best graph on all the data picks a direction at
    random for a link that could go either way, so it is often wrong where the halves agree.

    ``arrows[a, b]`` is the share of the halves in which ``a -> b`` was settled.
    """
    earlier = [set(np.flatnonzero(before[:, column]).tolist()) for column in range(len(parents))]
    chosen: list[set[int]] = [set() for _ in parents]
    links = [(a, b) for b, found in enumerate(parents) for a in sorted(found)]
    for a, b in sorted(links, key=lambda ab: -abs(arrows[ab] - arrows[ab[::-1]])):
        if arrows[b, a] > arrows[a, b]:
            a, b = b, a
        if b in _ancestors(a, earlier):
            a, b = b, a
        chosen[b].add(a)
        earlier[b].add(a)
    return [frozenset(found) for found in chosen]


def _ancestors(column: int, parents: Sequence[set[int]]) -> set[int]:
    found, waiting = set(), [column]
    while waiting:
        new = parents[waiting.pop()] - found
        found |= new
        waiting += new
    return found


def settled_arrows(parents: Parents, before: np.ndarray) -> np.ndarray:
    """Arrows shared by every graph that fits as well and respects ``before``.

    ``result[a, b]`` is true for ``a -> b``. A link that could point either way is not included.
    """
    size = len(parents)
    linked = np.zeros((size, size), dtype=bool)
    for child, found in enumerate(parents):
        for parent in found:
            linked[parent, child] = linked[child, parent] = True
    arrow = np.zeros_like(linked)
    for child, found in enumerate(parents):
        for a, b in combinations(found, 2):
            if not linked[a, b]:  # two separate causes of one effect leave a pattern in the data
                arrow[a, child] = arrow[b, child] = True
    arrow |= linked & before
    arrow &= ~before.T  # what the user knows overrides a pattern in the data
    while _spread(linked, arrow):
        pass
    return arrow


def _spread(linked: np.ndarray, arrow: np.ndarray) -> bool:
    """Settle links that could only point one way without a cycle or a new pair of causes.

    These are the four rules of Meek (1995).
    """
    changed = False
    for a, b in permutations(range(len(linked)), 2):
        if not linked[a, b] or arrow[a, b] or arrow[b, a]:
            continue
        into_a = arrow[:, a] & ~linked[:, b]
        into_a[b] = False
        through = arrow[a] & arrow[:, b]
        open_to_a = linked[a] & ~arrow[a] & ~arrow[:, a]
        sides = np.flatnonzero(open_to_a & arrow[:, b])
        apart = any(not linked[c, d] for c, d in combinations(sides, 2))
        # a - d, d -> c, c -> b, with d and b apart and c linked to a
        chain = any(
            (arrow[d] & arrow[:, b] & linked[a]).any()
            for d in np.flatnonzero(open_to_a & ~linked[:, b])
            if d != b
        )
        if into_a.any() or through.any() or apart or chain:
            arrow[a, b] = changed = True
    return changed
