"""Copulas for any number of columns, built from pairs (a D-vine).

The columns are placed in an order. Each column is joined to the next by a pair copula. Then columns
two places apart are joined, after allowing for the column between them, and so on. A Gaussian or
Student t copula is one of these with the same family throughout, so every kind is fitted, compared
and simulated alike.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from modelling_toolkit.dependence.pairs import _FREEDOM, SUITS, Pair, Seen, fit_pair

_CLEAR = 1.96  # standard errors from zero before a pair is taken to fall
Edge = tuple[int, int]  # how many columns apart, then the place of the first


@dataclass(frozen=True)
class Vine:
    """``order`` holds the columns in line, and ``pairs`` a copula for every two of them."""

    order: tuple[int, ...]
    pairs: dict[Edge, Pair]

    @property
    def width(self) -> int:
        return len(self.order)

    @property
    def count(self) -> int:
        """How many parameters were fitted. A Student t throughout shares its degrees of freedom."""
        shared = {p.family for p in self.pairs.values()} == {"student t"} and self.width > 2
        return sum(1 if shared else pair.count for pair in self.pairs.values()) + shared

    def draw(self, shares: np.ndarray) -> np.ndarray:
        """Turn independent uniform numbers, a row for each case, into dependent ones."""
        rows, width = shares.shape
        found = np.empty((rows, width))
        # Each earlier column's place, given the columns after it so far
        given = [shares[:, 0]]
        found[:, 0] = shares[:, 0]
        for j in range(1, width):
            value = shares[:, j]
            steps = [value]  # the new column's place, given fewer and fewer of those before it
            for apart in range(j, 0, -1):
                value = self.pairs[apart, j - apart].invert(given[j - apart], value)
                steps.append(value)
            found[:, j] = value
            for apart in range(1, j + 1):
                i = j - apart
                given[i] = self.pairs[apart, i].first_given_second(given[i], steps[-apart])
            given.append(value)
        out = np.empty_like(found)
        out[:, list(self.order)] = found
        return out

    def log_likelihood(self, columns: list[Seen]) -> np.ndarray:
        total = np.zeros(len(columns[0].low))
        line = [columns[i] for i in self.order]
        for edge, first, second in walk(line, self.pairs.__getitem__):
            total += self.pairs[edge].log_likelihood(first, second)
        return total

    def moved(self, change: np.ndarray) -> Vine:
        """The same families, with ``place()`` moved by this much."""
        parts = change.reshape(-1, 2)
        pairs = {edge: pair.moved(parts[i]) for i, (edge, pair) in enumerate(self.pairs.items())}
        return Vine(self.order, pairs)

    def place(self) -> np.ndarray:
        return np.concatenate([pair.place() for pair in self.pairs.values()])

    def to_dict(self) -> dict:
        return {"order": list(self.order), "pairs": [
            [*edge, pair.family, list(pair.parameters), pair.falling]
            for edge, pair in self.pairs.items()
        ]}  # fmt: skip

    @classmethod
    def from_dict(cls, saved: dict) -> Vine:
        pairs = {
            (apart, i): Pair(family, tuple(parameters), falling)
            for apart, i, family, parameters, falling in saved["pairs"]
        }
        return cls(tuple(saved["order"]), pairs)


def walk(line: list[Seen], choose: Callable[[Edge], Pair]) -> Iterator[tuple[Edge, Seen, Seen]]:
    """Go through the pairs in order. ``choose`` gives each one's copula once it is yielded."""
    left, right = line[:-1], line[1:]
    for apart in range(1, len(line)):
        pairs = []
        for i, (first, second) in enumerate(zip(left, right, strict=True)):
            yield (apart, i), first, second
            pairs.append(choose((apart, i)))
        if apart == len(line) - 1:
            return
        # Given the column between: the first of each pair, and the second of the next
        seen = [pair.given_second(a, b) for pair, a, b in zip(pairs, left, right, strict=True)]
        after = [pair.given_first(a, b) for pair, a, b in zip(pairs, left, right, strict=True)]
        left, right = seen[:-1], after[1:]


def fit_vine(
    columns: list[Seen], order: tuple[int, ...], family: str, near: Vine | None = None
) -> tuple[Vine, float]:
    """Fit pair by pair, from neighbours outwards. Returns the log likelihood too.

    ``family`` is one of ``SUITS``, "independent", or "vine" to choose for each pair. ``near`` keeps
    its families, and starts from its parameters.
    """
    if family == "independent" and near is None:
        edges = [(k, i) for k in range(1, len(order)) for i in range(len(order) - k)]
        return Vine(order, {edge: Pair() for edge in edges}), 0.0
    if family == "student t" and len(order) > 2:
        return _fit_student(columns, order, near)
    return _fit_with(columns, order, lambda edge, a, b: _choose(edge, a, b, family, near))


def _fit_with(
    columns: list[Seen], order: tuple[int, ...], fit: Callable[..., tuple[Pair, float]]
) -> tuple[Vine, float]:
    pairs: dict[Edge, Pair] = {}
    total = 0.0
    for edge, first, second in walk([columns[i] for i in order], pairs.__getitem__):
        pairs[edge], gain = fit(edge, first, second)
        total += gain
    return Vine(order, pairs), total


def _choose(
    edge: Edge, first: Seen, second: Seen, family: str, near: Vine | None
) -> tuple[Pair, float]:
    if near is not None:
        old = near.pairs[edge]
        if old.family == "independent":
            return old, 0.0
        return fit_pair(first, second, old.family, falling=old.falling, near=old)
    falling = falls(first, second)
    if family != "vine":
        return fit_pair(first, second, family, falling=falling)
    found = [fit_pair(first, second, name, falling=falling) for name in SUITS]
    # Akaike's rule: another parameter must earn its place, and so must any dependence at all.
    return max([*found, (Pair(), 0.0)], key=lambda item: item[1] - item[0].count)


def _fit_student(
    columns: list[Seen], order: tuple[int, ...], near: Vine | None
) -> tuple[Vine, float]:
    """One Student t for all columns. Each step along the line then has one degree more."""
    from scipy.optimize import minimize_scalar

    def fit(log_freedom: float) -> tuple[Vine, float]:
        freedom = float(np.exp(log_freedom))
        return _fit_with(columns, order, lambda edge, a, b: fit_pair(
            a, b, "student t", falling=False, freedom=freedom + edge[0] - 1,
            near=near.pairs[edge] if near else None,
        ))  # fmt: skip

    ends = np.log(_FREEDOM)
    if near is not None:
        middle = np.log(near.pairs[1, 0].parameters[1])
        ends = max(ends[0], middle - 1), min(ends[1], middle + 1)
    found = minimize_scalar(
        lambda x: -fit(x)[1], bounds=ends, method="bounded", options={"xatol": 0.05}
    )
    return fit(float(found.x))


def falls(first: Seen, second: Seen) -> bool:
    """Whether one is clearly large when the other is small."""
    from scipy.stats import kendalltau

    tau = kendalltau(first.middle, second.middle).statistic
    return bool(tau < -_CLEAR * 2 / 3 / np.sqrt(max(len(first.low), 1)))


def line_up(strength: np.ndarray) -> tuple[int, ...]:
    """The order with the strongest dependence between neighbours, from a table of its size.

    Every order is considered, by keeping the best way to reach each column from each set of others.
    """
    count = len(strength)
    best = {(1 << i, i): (0.0, (i,)) for i in range(count)}
    for _ in range(count - 1):
        further: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
        for (used, last), (total, path) in best.items():
            for new in range(count):
                if used >> new & 1:
                    continue
                key, gain = (used | 1 << new, new), total + strength[last, new]
                if key not in further or gain > further[key][0]:
                    further[key] = gain, (*path, new)
        best = further
    path = max(best.values(), key=lambda item: item[0])[1]
    return min(path, path[::-1])
