"""Chances and rates of each move, from three kinds of record, and how sure each one is."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import chi2

from modelling_toolkit.markov.matrices import Steps

_GROUPS = 1000  # of subjects, that are drawn together when there are more
_FEWEST_SUBJECTS = 30  # with fewer, drawing subjects again says little about the range
_ILL_CONDITIONED = 1e8
_LEAST = 1e-300
_STEP = 1e-4  # in the log of a rate, for slopes
_FURTHEST = 25.0  # logs of rates are kept within this distance of 0
_UNSURE = 5.0  # standard error of a log rate, from which the data says nothing about it


@dataclass(frozen=True)
class Rows:
    """Moves as arrays: one entry for each stretch of time that somebody was watched."""

    first: np.ndarray  # the state at the start
    then: np.ndarray  # the state at the stop, or -1 if it is not known
    start: np.ndarray
    stop: np.ndarray
    weight: np.ndarray
    subject: np.ndarray | None  # 0, 1, 2 and so on
    size: int  # number of states

    def pick(self, kept: np.ndarray) -> Rows:
        subject = None if self.subject is None else self.subject[kept]
        parts = (part[kept] for part in (self.first, self.then, self.start, self.stop, self.weight))
        return Rows(*parts, subject, self.size)


@dataclass(frozen=True)
class Fit:
    steps: Steps
    moves: np.ndarray  # bands, from, to: how many were seen
    at_risk: np.ndarray  # bands, from: people-periods, or time
    likelihood: float  # its log
    free: int  # how many numbers were estimated
    draws: Steps | None = None
    unsure: list[tuple[int, int]] = field(default_factory=list)  # moves the data cannot settle


def cut_at(rows: Rows, cuts: tuple[float, ...]) -> Rows:
    """Split each stretch at the cuts, so that each piece is in one band."""
    pieces = []
    for low, high in zip((-np.inf, *cuts), (*cuts, np.inf), strict=True):
        start, stop = np.maximum(rows.start, low), np.minimum(rows.stop, high)
        # Someone who comes and goes at the same moment has no time at risk, but still moves.
        instant = (rows.start == rows.stop) & (rows.start >= low) & (rows.start < high)
        kept = (stop > start) | instant
        piece = rows.pick(kept)
        then = np.where(rows.stop[kept] <= high, piece.then, -1)
        pieces.append(Rows(piece.first, then, start[kept], stop[kept], piece.weight,
                           piece.subject, rows.size))  # fmt: skip
    joined = [np.concatenate([getattr(piece, name) for piece in pieces])
              for name in ("first", "then", "start", "stop", "weight")]  # fmt: skip
    subject = None if rows.subject is None else np.concatenate([p.subject for p in pieces])
    return Rows(*joined, subject, rows.size)


def count(rows: Rows, cuts: tuple[float, ...], timed: bool) -> tuple[np.ndarray, np.ndarray]:
    """Moves seen, and the time at risk of them (or how often they could have happened)."""
    bands, size = len(cuts) + 1, rows.size
    band = np.searchsorted(cuts, rows.start + 1e-9, side="right")
    known = rows.then >= 0
    place = (band * size + rows.first) * size + rows.then
    moves = np.bincount(place[known], rows.weight[known], minlength=bands * size * size)
    moves = moves.reshape(bands, size, size)
    if timed:
        moves[:, np.arange(size), np.arange(size)] = 0
        spent = rows.weight * (rows.stop - rows.start)
        at_risk = np.bincount(band * size + rows.first, spent, minlength=bands * size)
        return moves, at_risk.reshape(bands, size)
    return moves, moves.sum(axis=2)


def fit_counts(
    rows: Rows, cuts: tuple[float, ...], timed: bool, *, draws: int = 0,
    rng: np.random.Generator | None = None,
) -> Fit:  # fmt: skip
    """Where every move is seen: shares of moves, or moves for each unit of time."""
    if timed and cuts:
        rows = cut_at(rows, cuts)
    moves, at_risk = count(rows, cuts, timed)
    values = _divide(moves, at_risk, timed)
    logs = np.log(np.maximum(values, _LEAST))
    if timed:
        likelihood = float((moves * logs).sum() - (moves.sum(axis=2)).sum())
    else:
        likelihood = float((moves * logs).sum())
    free = (moves > 0).sum() - (0 if timed else (at_risk > 0).sum())
    simulated = None
    if draws:
        drawn = _draw_counts(rows, cuts, timed, moves, at_risk, draws, rng)
        simulated = Steps(drawn, cuts, timed)
    return Fit(Steps(values, cuts, timed), moves, at_risk, likelihood, int(free), simulated)


def _divide(moves: np.ndarray, at_risk: np.ndarray, timed: bool) -> np.ndarray:
    """A state that nobody was seen in for a band keeps its average over the other bands."""
    size = moves.shape[-1]
    here = np.arange(size)
    # The bands are the third axis from the end, with or without simulations in front.
    whole, risk = moves.sum(axis=-3, keepdims=True), at_risk.sum(axis=-2, keepdims=True)
    empty = at_risk <= 0
    moves = np.where(empty[..., None], whole, moves)
    at_risk = np.where(empty, risk, at_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where(at_risk[..., None] > 0, moves / at_risk[..., None], 0)
    if timed:
        values[..., here, here] = 0
        values[..., here, here] = -values.sum(axis=-1)
    else:  # never left, as far as anyone knows
        values[..., here, here] += values.sum(axis=-1) == 0
    return values


def _draw_counts(
    rows: Rows, cuts: tuple[float, ...], timed: bool, moves: np.ndarray, at_risk: np.ndarray,
    draws: int, rng: np.random.Generator,
) -> np.ndarray:  # fmt: skip
    """Simulated chances or rates.

    Moves by one subject are alike, so whole subjects are drawn (a Bayesian bootstrap: each gets a
    random weight). Without subjects, or with few of them, moves are taken as independent.
    """
    bands, size, _ = moves.shape
    subjects = 0 if rows.subject is None else int(rows.subject.max(initial=-1)) + 1
    if subjects < _FEWEST_SUBJECTS:
        drawn = rng.gamma(np.broadcast_to(moves, (draws, *moves.shape)))
        risk = np.broadcast_to(at_risk, (draws, *at_risk.shape)) if timed else drawn.sum(axis=-1)
        return _divide(drawn, risk, timed)
    group = rng.permutation(subjects) % _GROUPS if subjects > _GROUPS else np.arange(subjects)
    groups = int(group.max()) + 1
    band = np.searchsorted(cuts, rows.start + 1e-9, side="right")
    known = rows.then >= 0
    state = band * size + rows.first
    place = group[rows.subject] * bands * size * size + state * size + rows.then
    each = np.bincount(place[known], rows.weight[known], minlength=groups * bands * size * size)
    weights = rng.standard_exponential((draws, groups))
    drawn = (weights @ each.reshape(groups, -1)).reshape(draws, bands, size, size)
    if not timed:
        return _divide(drawn, drawn.sum(axis=-1), timed)
    spent = np.bincount(group[rows.subject] * bands * size + state,
                        rows.weight * (rows.stop - rows.start),
                        minlength=groups * bands * size)  # fmt: skip
    risk = (weights @ spent.reshape(groups, -1)).reshape(draws, bands, size)
    drawn[..., np.arange(size), np.arange(size)] = 0
    return _divide(drawn, risk, timed)


# --- Where changes happen unseen, between visits --------------------------------------------------


def fit_visits(
    rows: Rows, cuts: tuple[float, ...], allowed: np.ndarray, exact: np.ndarray, *,
    draws: int = 0, rng: np.random.Generator | None = None,
) -> Fit:  # fmt: skip
    """Rates that make the states seen at each visit most likely (Kalbfleisch and Lawless, 1985).

    ``allowed`` says which moves can happen in one step. The time of a move into an ``exact`` state
    is known, although not where it came from.
    """
    bands, pairs = len(cuts) + 1, np.argwhere(allowed)
    problem = _Visits(rows, cuts, pairs, exact)
    moves, _ = count(rows, cuts, timed=False)
    spent = cut_at(rows, cuts) if cuts else rows
    _, at_risk = count(spent, cuts, timed=True)
    seen = (moves[:, pairs[:, 0], pairs[:, 1]] + 0.5) / np.maximum(at_risk[:, pairs[:, 0]], 1e-9)
    found = minimize(problem.loss, np.log(seen).ravel(), jac=problem.slope, method="L-BFGS-B",
                     bounds=[(-_FURTHEST, _FURTHEST)] * seen.size,
                     options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-6})  # fmt: skip
    logs, curve = found.x, problem.curvature(found.x)
    for _ in range(3):  # Newton's steps, which settle the last few digits
        try:
            better = logs - np.linalg.solve(curve, problem.slope(logs))
        except np.linalg.LinAlgError:
            break
        if not np.abs(better - logs).max() < 1 or problem.loss(better) > problem.loss(logs):
            break
        moved = np.abs(better - logs).max()
        logs = better
        if moved < 1e-3:
            break
        curve = problem.curvature(logs)
    levels, turns = np.linalg.eigh(curve)
    # Flat directions, where a rate has gone to zero, would otherwise have no limit.
    spread = (turns / np.maximum(levels, _UNSURE**-2 / 4)) @ turns.T
    errors = np.sqrt(np.diag(spread)).reshape(bands, -1)
    unsure = [tuple(map(int, pairs[i])) for i in np.flatnonzero((errors > _UNSURE).any(axis=0))]
    simulated = None
    if draws:
        drawn = rng.multivariate_normal(logs, spread, size=draws, method="eigh")
        simulated = Steps(problem.rates(drawn), cuts, rates=True)
    steps = Steps(problem.rates(logs), cuts, rates=True)
    return Fit(steps, moves, at_risk, -problem.loss(logs), logs.size, simulated, unsure)


class _Visits:
    """The likelihood of what was seen at visits, for any rates."""

    def __init__(
        self, rows: Rows, cuts: tuple[float, ...], pairs: np.ndarray, exact: np.ndarray
    ) -> None:
        known = rows.then >= 0
        self.first, self.then = rows.first[known], rows.then[known]
        self.weight = rows.weight[known]
        self.pairs, self.size, self.bands = pairs, rows.size, len(cuts) + 1
        self.exact = exact[self.then]
        # The length of each stretch that falls in each band, worked out once for each length.
        self.lengths = []
        for low, high in zip((-np.inf, *cuts), (*cuts, np.inf), strict=True):
            inside = np.minimum(rows.stop, high) - np.maximum(rows.start, low)
            inside = np.round(np.maximum(inside[known], 0), 9)
            self.lengths.append(np.unique(inside, return_inverse=True))
        # The band in which each stretch ends, whose rates give the last move.
        self.ends = np.searchsorted(cuts, rows.stop[known] - 1e-9, side="right")

    def rates(self, logs: np.ndarray) -> np.ndarray:
        shape = logs.shape[:-1]
        values = np.zeros((*shape, self.bands, self.size, self.size))
        each = np.exp(np.clip(logs, -_FURTHEST * 2, _FURTHEST * 2))
        values[..., self.pairs[:, 0], self.pairs[:, 1]] = each.reshape(*shape, self.bands, -1)
        here = np.arange(self.size)
        values[..., here, here] = -values.sum(axis=-1)
        return values

    def loss(self, logs: np.ndarray) -> float:
        values = self.rates(logs)
        # Only the row for the state at the start is needed.
        chance = np.zeros((len(self.first), self.size))
        chance[np.arange(len(self.first)), self.first] = 1
        for matrix, (lengths, place) in zip(values, self.lengths, strict=True):
            chance = np.einsum("ni,nij->nj", chance, _grow(matrix, lengths)[place])
        # Into an exact state: anywhere else until then, and then the move itself.
        into = np.swapaxes(values[self.ends], 1, 2)[np.arange(len(self.then)), self.then]
        into = np.where(np.arange(self.size) == self.then[:, None], 0, into)
        last = np.where(self.exact, (chance * into).sum(axis=1),
                        chance[np.arange(len(self.then)), self.then])  # fmt: skip
        return -float(self.weight @ np.log(np.maximum(last, _LEAST)))

    def slope(self, logs: np.ndarray) -> np.ndarray:
        found = np.empty(len(logs))
        for i in range(len(logs)):
            step = np.zeros(len(logs))
            step[i] = _STEP
            found[i] = (self.loss(logs + step) - self.loss(logs - step)) / (2 * _STEP)
        return found

    def curvature(self, logs: np.ndarray) -> np.ndarray:
        step = 10 * _STEP
        found = np.stack([(self.slope(logs + step * unit) - self.slope(logs - step * unit))
                          / (2 * step) for unit in np.eye(len(logs))])  # fmt: skip
        return (found + found.T) / 2


def _grow(matrix: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """The matrix exponential for many lengths of time, through its eigenvalues if they are safe."""
    levels, turns = np.linalg.eig(matrix)
    if np.linalg.cond(turns) < _ILL_CONDITIONED:
        grown = (turns * np.exp(lengths[:, None] * levels)[:, None, :]) @ np.linalg.inv(turns)
        return np.maximum(grown.real, 0)
    return np.maximum(expm(matrix * lengths[:, None, None]), 0)


# --- Whether the chances depend on something ------------------------------------------------------


def compare_groups(moves: np.ndarray, at_risk: np.ndarray, timed: bool) -> tuple[float, int]:
    """Whether chances of moving differ between groups: twice the gain in log likelihood, and df.

    ``moves`` has groups as its first axis, then from and to.
    """
    whole, risk = moves.sum(axis=0), at_risk.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.where(risk[:, None] > 0, whole / risk[:, None], 0) * at_risk[..., None]
        gain = 2 * np.where(moves > 0, moves * np.log(moves / expected), 0).sum()
    groups = (at_risk > 0).sum(axis=0)
    kinds = (whole > 0).sum(axis=1) - (0 if timed else 1)
    free = int((np.maximum(groups - 1, 0) * np.maximum(kinds, 0)).sum())
    return float(gain), free


def chance_of(gain: float, free: int) -> float | None:
    return float(chi2.sf(gain, free)) if free > 0 else None
