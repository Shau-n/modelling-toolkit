"""How many will be in each state, when a state is reached, and what payments are worth."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy.linalg import expm

from modelling_toolkit.core.settings import announce
from modelling_toolkit.markov.matrices import Steps, average_stay, can_reach
from modelling_toolkit.markov.transitions import DAYS, lasting, plural
from modelling_toolkit.reserving.provision import discount

if TYPE_CHECKING:
    from modelling_toolkit.markov.fit import MarkovChain

_DRAWS = 1000
_MOST_PERIODS = 5000
_OVER = 1e-7  # the share still to be paid for, at which looking ahead stops
_FEWEST_FOR_RANGE = 30  # subjects, below which a total is far from normal
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(6)
_NODES, _WEIGHTS = (_NODES + 1) / 2, _WEIGHTS / 2  # to add up over one period

Starts = list[tuple[float, np.ndarray]]


def forecast_states(
    chain: MarkovChain, periods: int, starts: Starts, counted: bool
) -> pl.DataFrame:
    """Expected numbers, with ranges from drawing the chances again and then drawing each move."""
    size = len(chain.states)
    expected = np.zeros((periods + 1, size))
    draws = None if chain.fit is None else chain.fit.draws
    number = 0 if draws is None else len(draws.values)
    drawn = np.zeros((number, periods + 1, size))
    rng = np.random.default_rng(chain.options.seed)
    for elapsed, counts in starts:
        now = counts.astype(float)
        expected[0] += now
        for step, matrix in enumerate(chain.steps.each_period(elapsed, periods), start=1):
            now = now @ matrix
            expected[step] += now
        if not number:
            continue
        lucky = counted and np.allclose(counts, np.round(counts))
        here = np.broadcast_to(np.round(counts).astype(np.int64) if lucky else counts,
                               (number, size))  # fmt: skip
        drawn[:, 0] += here
        for step, matrix in enumerate(draws.each_period(elapsed, periods), start=1):
            if lucky:
                matrix = np.maximum(matrix, 0)
                matrix = matrix / matrix.sum(axis=-1, keepdims=True)
                here = rng.multinomial(here, matrix).sum(axis=1)
            else:
                here = np.einsum("di,dij->dj", here, matrix)
            drawn[:, step] += here
    columns = {
        "period": np.repeat(np.arange(periods + 1), size),
        "state": chain.states * (periods + 1),
        "expected": expected.ravel(),
    }
    if number:
        low, high = np.percentile(drawn, [2.5, 97.5], axis=0)
        columns |= {"low_95": low.ravel(), "high_95": high.ravel()}
    return pl.DataFrame(columns)


def reached_by(chain: MarkovChain, places: np.ndarray, periods: int | None) -> pl.DataFrame:
    """The chance of having been in a state by each time, from each other state."""
    held = chain.steps.holding(places)
    draws = None if chain.fit is None else chain.fit.draws
    if periods is None:  # until most of those who get there have
        stay = average_stay(held)
        longest = stay[np.isfinite(stay)].max(initial=1)
        periods = int(np.clip(np.ceil(3 * longest), 4, 200))
    frames = []
    ever = _run(held, periods)[..., places].sum(axis=-1)
    low = high = None
    if draws is not None:
        each = _run(draws.holding(places), periods)[..., places].sum(axis=-1)
        low, high = np.percentile(each, [2.5, 97.5], axis=1)
    for i, name in enumerate(chain.states):
        if i in places or name in chain.endings:
            continue
        columns = {"from": [name] * (periods + 1), "period": range(periods + 1),
                   "chance": ever[:, i]}  # fmt: skip
        if low is not None:
            columns |= {"low_95": low[:, i], "high_95": high[:, i]}
        frames.append(pl.DataFrame(columns))
    return pl.concat(frames)


def _run(steps: Steps, periods: int) -> np.ndarray:
    """The chances after 0, 1, 2 and so on periods, as the first axis."""
    now = np.broadcast_to(np.eye(steps.size), steps.last.shape)
    found = [now]
    for matrix in steps.each_period(0, periods):
        now = now @ matrix
        found.append(now)
    return np.stack(found)


# --- What payments are worth ----------------------------------------------------------------------


def value_payments(
    chain: MarkovChain, in_state: Mapping[str, float], on_move: Mapping[tuple[str, str], float],
    yields: float | Sequence[float] | None, periods: int | None, starts: Starts, counted: bool,
) -> pl.DataFrame:  # fmt: skip
    if not in_state and not on_move:
        raise ValueError(
            'Say what is paid: in_state={"open": 500} for each period in a state, or '
            'on_move={("open", "closed"): 12_000}.'
        )
    size = len(chain.states)
    stay, move = np.zeros(size), np.zeros((size, size))
    for name, amount in in_state.items():
        stay[chain._match(name)] = amount
    for pair, amount in on_move.items():
        if isinstance(pair, str) or len(pair) != 2:
            raise ValueError('on_move needs pairs of states, such as {("open", "closed"): 12_000}.')
        frm, into = chain._match(pair[0]), chain._match(pair[1])
        if set(frm) & set(into):
            raise ValueError(f"{pair[0]} to {pair[1]} is not a move. Use in_state for a stay.")
        move[np.ix_(frm, into)] = amount
    furthest = periods if periods is not None else _horizon(chain, stay, move, starts, yields)
    chain._check_periods(furthest, 0, whole=True)

    notes = []
    now = np.ones(furthest)
    if yields is not None:
        years = 1 / 12 if chain.unit == "month" else DAYS.get(chain.unit, 365.25) / 365.25
        if chain.unit == "period":
            notes.append("Each period was taken as a year, for yields. Pass period= if it is not.")
        now = discount(yields, (np.arange(furthest) + 0.5) * years)
    else:
        notes.append("Not discounted. Pass yields= to discount.")

    each, spread, total = np.zeros(size), np.zeros(size), np.zeros(size)
    number, draws = np.zeros(size), None if chain.fit is None else chain.fit.draws
    drawn = np.zeros((0 if draws is None else len(draws.values), size))
    for elapsed, counts in starts:
        worth, variance = _work_back(chain.steps, elapsed, now, stay, move)
        total += counts * worth
        spread += counts * variance
        number += counts
        if draws is not None:
            drawn += counts * _work_back(draws, elapsed, now, stay, move, average_only=True)[0]
    # With several times since the origin, one subject's value is the average over them.
    used = number > 0
    each[used] = total[used] / number[used]
    variance = np.zeros(size)
    variance[used] = spread[used] / number[used]
    rows = pl.DataFrame({
        "state": np.array(chain.states)[used], "number": number[used], "each": each[used],
        "standard_deviation": np.sqrt(np.maximum(variance[used], 0)), "value": total[used],
    })  # fmt: skip
    ranges = {"enough_75": None, "enough_95": None}
    if len(drawn) and counted and number.sum() >= _FEWEST_FOR_RANGE:
        rng = np.random.default_rng(chain.options.seed)
        luck = rng.standard_normal(len(drawn)) * np.sqrt(max(spread.sum(), 0))
        # The draws say how unsure the chances are. The estimate itself is the middle.
        outcomes = drawn.sum(axis=1) - drawn.sum(axis=1).mean() + total.sum() + luck
        ranges = {"enough_75": float(np.percentile(outcomes, 75)),
                  "enough_95": float(np.percentile(outcomes, 95))}  # fmt: skip
    elif len(drawn) and counted:
        notes.append(f"No range is given for fewer than {_FEWEST_FOR_RANGE} subjects.")
    schema = {name: pl.Float64 for name in ranges}
    rows = rows.with_columns(**{name: pl.lit(None, pl.Float64) for name in ranges})
    if counted:
        whole = pl.DataFrame({
            "state": ["Total"], "number": [number.sum()],
            "each": [total.sum() / number.sum()], "standard_deviation": [None],
            "value": [total.sum()], **{name: [value] for name, value in ranges.items()},
        }, schema_overrides={"standard_deviation": pl.Float64, **schema})  # fmt: skip
        rows = pl.concat([rows, whole])
    lines = [f"Value for {chain.name!r}, {lasting(furthest, chain.unit)} ahead: {total.sum():,.0f}"]
    announce("\n".join([*lines, *(f"  note: {note}" for note in notes)]))
    return rows


def _horizon(
    chain: MarkovChain, stay: np.ndarray, move: np.ndarray, starts: Starts, yields: object
) -> int:
    """How many periods until nobody can still be paid for."""
    values = chain.steps.last
    paying = np.flatnonzero((stay != 0) | ((move != 0) & (values > 0)).any(axis=1))
    if not len(paying):
        return 1
    alive = can_reach(values, paying)
    for band in chain.steps.values[:-1]:
        alive = alive | can_reach((band + values), paying)
    furthest = 0
    for elapsed, counts in starts:
        now = counts / max(counts.sum(), 1e-300)
        matrix, step = None, 0
        until = max([0.0, *chain.steps.cuts]) - elapsed
        while (now * alive).sum() > _OVER:
            if step >= _MOST_PERIODS:
                raise ValueError(
                    f"These payments go on for more than {_MOST_PERIODS:,} {plural(chain.unit)}, "
                    "or never end. Say how far to look ahead with periods=."
                )
            if matrix is None or step <= until + 1:
                matrix = chain.steps.between(elapsed + step, elapsed + step + 1)
            now, step = now @ matrix, step + 1
        furthest = max(furthest, step)
    return max(furthest, 1)


def _work_back(
    steps: Steps, elapsed: float, now: np.ndarray, stay: np.ndarray, move: np.ndarray,
    average_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The average and the variance of what one subject costs, from each state.

    It goes back from the last period. ``now`` is what 1 paid in each period is worth today. The
    variance adds up the spread at each move (Hattendorff's theorem).
    """
    worth = np.zeros(steps.values.shape[:-3] + (steps.size,))
    variance = np.zeros_like(worth)
    pieces: dict[tuple[int, int], _Piece] = {}
    for period in reversed(range(len(now))):
        time = elapsed + period
        first, last = steps.band(time), steps.band(time + 1 - 1e-9)
        place = (first, last) if first == last else (-1, period)
        if place not in pieces:
            pieces[place] = _Piece(steps, time, stay, move, average_only)
        worth, variance = pieces[place].back(worth, variance, now[period])
    return worth, variance


class _Piece:
    """What one period adds, for the chances that hold in it."""

    def __init__(
        self, steps: Steps, time: float, stay: np.ndarray, move: np.ndarray, average_only: bool
    ) -> None:
        self.stay, self.move, self.average_only = stay, move, average_only
        self.rates = steps.rates
        if not steps.rates:
            self.matrix = steps.values[..., steps.band(time), :, :]
            self.paid = stay + (self.matrix * move).sum(axis=-1)
            return
        # Each part of the period with the same rates, last first
        self.parts = []
        for band, length in reversed(steps._pieces(time, time + 1)):
            rates = steps.values[..., band, :, :]
            flow = stay + (np.where(np.eye(steps.size, dtype=bool), 0, rates) * move).sum(axis=-1)
            whole = expm(rates * length)
            bigger = np.zeros((*rates.shape[:-2], steps.size + 1, steps.size + 1))
            bigger[..., :-1, :-1], bigger[..., :-1, -1] = rates, flow
            paid = expm(bigger * length)[..., :-1, -1]
            nodes = []
            if not average_only:
                for node, weight in zip(_NODES, _WEIGHTS, strict=True):
                    left = expm(bigger * length * (1 - node))[..., :-1, :]
                    nodes.append((weight * length, expm(rates * length * node), left))
            self.parts.append((rates, whole, paid, nodes))

    def back(
        self, worth: np.ndarray, variance: np.ndarray, now: float
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.rates:
            after = self.move * now + worth[..., None, :]
            average = (self.matrix * after).sum(axis=-1)
            if not self.average_only:
                spread = (self.matrix * (after - average[..., None]) ** 2).sum(axis=-1)
                variance = spread + (self.matrix @ variance[..., None])[..., 0]
            return average + self.stay * now, variance
        for rates, whole, paid, nodes in self.parts:
            if nodes:
                later = (whole @ variance[..., None])[..., 0]
                for weight, until, left in nodes:
                    # What is still to come, at a moment inside the period
                    here = left[..., :-1] @ worth + left[..., -1] * now
                    jump = self.move * now + here[None, :] - here[:, None]
                    apart = np.where(np.eye(len(here), dtype=bool), 0, rates)
                    later = later + weight * until @ (apart * jump**2).sum(axis=-1)
                variance = later
            worth = (whole @ worth[..., None])[..., 0] + paid * now
        return worth, variance
