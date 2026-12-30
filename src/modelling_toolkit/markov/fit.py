"""FitMarkov: the chance or rate of each move, and what follows from them."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.core.checks import as_frame, did_you_mean, expect_columns, expect_one_of
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.data.clean import as_text
from modelling_toolkit.markov.estimate import Fit, fit_counts, fit_visits
from modelling_toolkit.markov.matrices import (
    Steps,
    average_stay,
    cycle,
    long_run,
    reaching,
    time_reaching,
)
from modelling_toolkit.markov.transitions import DAYS, ELAPSED, Transitions, lasting, plural

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions
    from modelling_toolkit.markov.effects import MoveModels

_RANGE = (2.5, 97.5)
_MOST_GROUPS = 30  # of times since the origin, to forecast from
_FEW = 30  # chances to move, below which a share says little
_MOST_LISTED = 4
_ROUNDING = 1e-6

Start = str | Mapping[str, float] | None


def FitMarkov(
    transitions: Transitions,
    *,
    changes_at: Sequence[float] | None = None,
    moves: Collection[tuple[str, str]] | None = None,
    engine: str | None = None,
    features: Sequence[str] | None = None,
    params: dict[str, Any] | None = None,
    simulations: int = 1000,
    seed: int | None = None,
) -> MarkovChain:
    """Estimate the chance or rate of each move, and test whether a Markov chain suits the data.

    Data seen once a period gives the chance of each move in one period. With exact times, or
    visits, it gives the rate of each move for each unit of time.

    Args:
        transitions: from ``MakeTransitions``.
        changes_at: times since the origin at which the chances change, such as ``[1, 2, 5]`` for a
            set of chances up to 1, another from 1 to 2, and so on. The default is one set
            throughout.
        moves: for visits, the moves that can happen in one step, such as ``[("well", "ill")]``.
            The default is every one that was seen between two visits, although some of those may
            have gone through another state.
        engine: let the chances depend on your other columns, with a model for each move: "glm",
            "xgboost" or any other that ``FitModel`` takes. ``given()`` and ``predict()`` use them.
        features: the columns for ``engine`` to use. The default is all of them, and "elapsed", the
            time since the origin.
        params: settings for ``engine``, as in ``FitModel``.
        simulations: how many times to draw the chances again, for ranges. Use 0 for none.
        seed: the default is ``settings.seed``.
    """
    if not isinstance(transitions, Transitions):
        raise TypeError(
            f"FitMarkov takes the result of MakeTransitions, not {type(transitions).__name__}."
        )
    cuts = _check_cuts(transitions, changes_at)
    if engine is None and (features is not None or params is not None):
        raise ValueError('features= and params= are for a model. Name one, such as engine="glm".')
    if engine is not None and cuts:
        raise ValueError("Pass changes_at= or engine=, not both. A model can use the elapsed time.")
    if moves is not None and transitions.observed != "visits":
        raise ValueError("moves= is only for visits. Otherwise, each move was seen.")
    seed = settings.seed if seed is None else seed
    options = _Options(cuts, tuple(moves) if moves is not None else None, simulations, seed)
    notes = [note for note in transitions.notes if note.startswith("Decision needed")]
    fit = _fit(transitions, options, notes)
    models = None
    if engine is not None:
        from modelling_toolkit.markov.effects import fit_moves

        models = fit_moves(transitions, engine, features, params, seed)
        notes += models.notes
    notes += _describe_gaps(transitions, fit)
    chain = MarkovChain(
        states=transitions.states, steps=fit.steps, unit=transitions.unit, transitions=transitions,
        fit=fit, models=models, notes=notes, options=options, name=transitions.name,
    )  # fmt: skip
    if transitions.observed != "visits":
        from modelling_toolkit.markov.checks import ELAPSED as TIME
        from modelling_toolkit.markov.checks import describe_checks

        settled = [TIME] if models is not None and ELAPSED in models.features else []
        notes += describe_checks(chain.checks, transitions, settled)
    announce(repr(chain))
    return chain


def MakeChain(
    table: Mapping[str, Mapping[str, float]] | pl.DataFrame | Any,
    *,
    rates: bool = False,
    period: str = "period",
    name: str = "chain",
) -> MarkovChain:
    """A Markov chain from chances or rates that you already have, with no data to fit.

    Use it for published tables, the rules of a bonus scheme, or your own assumptions.

    Args:
        table: the chance of each move in one period. Pass a dictionary for each state, such as
            ``{"well": {"well": 0.9, "ill": 0.1}, "ill": {"ill": 1}}``, or a frame with the state
            moved from in the first column and a column for each state moved to.
        rates: whether the numbers are rates for each unit of time, instead of chances.
        period: how long one period, or unit of time, is: "month", "year" and so on.
        name: a label for messages.
    """
    expect_one_of("period", period, (*DAYS, "period"))
    if isinstance(table, Mapping):
        wide = {str(a): {str(b): v for b, v in row.items()} for a, row in table.items()}
    else:
        frame = as_frame(table)
        first, *others = frame.columns
        frame = frame.with_columns(as_text(frame[first]))
        wide = {row[first]: {n: row[n] for n in others} for row in frame.iter_rows(named=True)}
    states = list(dict.fromkeys([*wide, *(to for row in wide.values() for to in row)]))
    values = np.array([[wide.get(a, {}).get(b) or 0 for b in states] for a in states], dtype=float)
    here = np.arange(len(states))
    apart = values.copy()
    apart[here, here] = 0
    if not np.isfinite(values).all() or (apart < 0).any():
        raise ValueError("Every chance or rate must be a number of 0 or more.")
    if rates:
        values = apart
        values[here, here] = -apart.sum(axis=1)
    else:
        total = values.sum(axis=1)
        values[here, here] = np.where(total == 0, 1, values[here, here])  # with no row: an ending
        off = (np.abs(values.sum(axis=1) - 1) > _ROUNDING) | (values[here, here] < 0)
        if off.any():
            worst = states[int(np.flatnonzero(off)[0])]
            raise ValueError(
                f"The chances of moving from {worst} add up to "
                f"{values.sum(axis=1)[off][0]:.4f}, not 1. If they are rates, pass rates=True."
            )
    chain = MarkovChain(states, Steps(values[None], (), rates), period, name=name)
    announce(repr(chain))
    return chain


@dataclass(frozen=True)
class _Options:
    cuts: tuple[float, ...] = ()
    moves: tuple[tuple[str, str], ...] | None = None
    simulations: int = 0
    seed: int = 42


@dataclass(frozen=True, repr=False)
class MarkovChain:
    """The chance or rate of each move, and what follows from them.

    * ``moves``: each move, with its chance or rate and a 95% range. ``plot()`` draws them
    * ``matrix(periods)``: the chance of being in each state later
    * ``summary``: how long each state lasts, and the share of time in it in the long run
    * ``endings_from()``: which ending each state leads to, and how long that takes
    * ``time_to(state)``: how likely and how soon a state is reached
    * ``forecast(periods)``: how many will be in each state. ``plot_forecast()`` draws it
    * ``value(...)``: the expected cost of what is paid in each state or on each move
    * ``checks``: whether the chances depend on more than the present state. A Markov chain assumes
      that they do not. ``past`` and ``look_back()`` compare it with what happened
    * ``explain()``: the results in words

    Ranges are 95% ranges. They allow for the amount of data, but not for a change in the future.
    """

    states: list[str]
    steps: Steps
    unit: str
    transitions: Transitions | None = None
    fit: Fit | None = None
    models: MoveModels | None = None
    notes: list[str] = field(default_factory=list)
    options: _Options = field(default_factory=_Options)
    name: str = "chain"

    # --- What was fitted ---

    @property
    def endings(self) -> list[str]:
        """The states that are never left, at any time since the origin."""
        left = _is_left(self.steps.values).any(axis=0)
        return [name for name, each in zip(self.states, left, strict=True) if not each]

    @property
    def measure(self) -> str:
        """What each move has: a "chance" in each period, or a "rate" over time."""
        return "rate" if self.steps.rates else "chance"

    @cached_property
    def moves(self) -> pl.DataFrame:
        """Each move, with how often it was seen, out of how many (or how much time) at risk."""
        values, cuts = self.steps.values, self.steps.cuts
        if self.steps.rates:
            values = np.where(np.eye(self.steps.size, dtype=bool), 0, values)
        columns: dict[str, list] = {}
        places = [(b, i, j) for b, i, j in np.argwhere(values > 0)
                  if self.states[i] not in self.endings]  # fmt: skip
        if cuts:
            columns["elapsed"] = [name_band(cuts, b) for b, _, _ in places]
        columns["from"] = [self.states[i] for _, i, _ in places]
        columns["to"] = [self.states[j] for _, _, j in places]
        if self.fit is not None:
            seen = self.transitions.observed != "visits"
            columns["moves" if seen else "seen_next"] = [self.fit.moves[p] for p in places]
            risk = "at_risk" if not self.steps.rates else f"{plural(self.unit)}_at_risk"
            columns[risk] = [self.fit.at_risk[b, i] for b, i, _ in places]
        columns[self.measure] = [values[p] for p in places]
        if self.fit is not None and self.fit.draws is not None:
            low, high = np.percentile(self.fit.draws.values, _RANGE, axis=0)
            columns["low_95"] = [low[p] for p in places]
            columns["high_95"] = [high[p] for p in places]
        return pl.DataFrame(columns)

    @cached_property
    def summary(self) -> pl.DataFrame:
        """One row for each state. ``long_run`` is null if it depends on where someone starts."""
        share = long_run(self.steps)
        columns: dict[str, Any] = {"state": self.states}
        if self.transitions is not None and self.transitions.latest.height:
            now = dict(self.transitions.latest.group_by("state").agg(pl.col("count").sum())
                       .iter_rows())  # fmt: skip
            columns["now"] = [now.get(name, 0.0) for name in self.states]
        stay = average_stay(self.steps)
        columns["average_stay"] = [None if np.isinf(each) else float(each) for each in stay]
        columns["long_run"] = [None] * len(self.states) if share is None else share
        return pl.DataFrame(columns, schema_overrides={"long_run": pl.Float64})

    # --- What follows from it ---

    def matrix(self, periods: float = 1, *, start: float = 0) -> pl.DataFrame:
        """The chance of being in each state after some periods (columns), from each state (rows).

        ``start`` is how long it had been since the origin, which matters with ``changes_at=``.
        """
        self._check_periods(periods, start)
        values = self.steps.between(start, start + periods)
        return pl.DataFrame({"from": self.states, **dict(zip(self.states, values.T, strict=True))})

    def _reach_endings(self, start: float) -> tuple[np.ndarray, np.ndarray]:
        places = np.array([self.states.index(name) for name in self.endings], dtype=int)
        if not len(places):
            raise ValueError("No state is an ending: each can be left.")
        return reaching(self.steps, places, start), time_reaching(self.steps, places, start)

    def endings_from(self, start: float = 0) -> pl.DataFrame:
        """The chance of each ending from each other state, and the average time to it."""
        chance, time = self._reach_endings(start)
        kept = [i for i, name in enumerate(self.states) if name not in self.endings]
        sure = chance.sum(axis=1)
        columns = {"from": [self.states[i] for i in kept]}
        columns |= {name: chance[kept, j] for j, name in enumerate(self.endings)}
        columns["average_time"] = _divide(time[kept], sure[kept])
        return pl.DataFrame(columns)

    def time_to(self, state: str, *, start: float = 0) -> pl.DataFrame:
        """The chance of ever getting to a state, and the average time it takes those who do."""
        places = self._match(state)
        chance = reaching(self.steps, places, start).sum(axis=1)
        time = time_reaching(self.steps, places, start)
        kept = [i for i in range(len(self.states)) if i not in places]
        return pl.DataFrame({
            "from": [self.states[i] for i in kept], "chance": chance[kept],
            "average_time": _divide(time[kept], chance[kept]),
        })  # fmt: skip

    def forecast(self, periods: int = 12, start: Start = None) -> pl.DataFrame:
        """How many will be in each state at the end of each of the next periods.

        Ranges allow for uncertainty in the chances, and for chance in what happens.

        Args:
            periods: how many to look ahead.
            start: how many are in each state now, such as ``{"open": 120}``, or the name of one
                state for the share of those who start in it. The default is where everyone in the
                data was when last seen.
        """
        from modelling_toolkit.markov.forecast import forecast_states

        self._check_periods(periods, 0, whole=True)
        return forecast_states(self, periods, *self._starts(start))

    def value(
        self,
        in_state: Mapping[str, float] | None = None,
        on_move: Mapping[tuple[str, str], float] | None = None,
        *,
        yields: float | Sequence[float] | None = None,
        periods: int | None = None,
        start: Start = None,
    ) -> pl.DataFrame:
        """The expected value now of all future payments, for each state and in total.

        ``each`` is for one subject, with the ``standard_deviation`` of what one could cost.
        ``enough_75`` and ``enough_95`` are for the total, and allow for chance in what happens and
        for uncertainty in the chances, but not for uncertainty in the amounts.

        Args:
            in_state: what is paid for each period in a state, such as ``{"disabled": 60_000}``.
                For chances, it is paid for each period that starts in the state.
            on_move: what is paid on each move, such as ``{("open", "closed"): 12_000}``.
            yields: yields a year, as one rate or a list with one for each year ahead. Payments are
                taken as made in the middle of each period. The default is not to discount.
            periods: how far to look ahead. The default is until nothing more can be paid.
            start: as in ``forecast``.
        """
        from modelling_toolkit.markov.forecast import value_payments

        return value_payments(self, in_state or {}, on_move or {}, yields, periods,
                              *self._starts(start))  # fmt: skip

    def simulate(
        self, subjects: int, periods: int, start: str | None = None, *, seed: int | None = None
    ) -> pl.DataFrame:
        """Simulated histories, with a row for each subject and period, from the fitted chances.

        ``start`` is the state that all of them begin in. The default is the first.
        """
        place = self._match(start or self.states[0])
        if len(place) > 1:
            place = place[:1]  # the start of a state that was split
        rng = np.random.default_rng(self.options.seed if seed is None else seed)
        now, path = np.full(subjects, place[0]), []
        path.append(now)
        for matrix in self.steps.each_period(0, periods):
            upto = matrix.cumsum(axis=1)[now]
            now = np.minimum((rng.random(subjects)[:, None] > upto).sum(axis=1), len(matrix) - 1)
            path.append(now)
        return pl.DataFrame({
            "subject": np.repeat(np.arange(1, subjects + 1), periods + 1),
            "period": np.tile(np.arange(periods + 1), subjects),
            "state": np.array(self.states)[np.stack(path, axis=1).ravel()],
        })  # fmt: skip

    # --- Your other columns ---

    def given(self, row: Mapping[str, Any] | pl.DataFrame | None = None, **values: Any) -> (
        MarkovChain):  # fmt: skip
        """The chain for one kind of subject, such as ``given(sex="F", age=40)``. Needs a model.

        A column that is left out counts as missing. Those that change with time stay as given,
        except for the time elapsed. It has no ranges.
        """
        models = self._need_models()
        if isinstance(row, pl.DataFrame):
            if row.height != 1:
                raise ValueError(f"given() takes one row, not {row.height:,}.")
            row = row.row(0, named=True)
        values = {**(row or {}), **values}
        expect_columns([n for n in values if n != self.transitions.column], models.features)
        steps, notes = models.chain_for(values)
        shown = ", ".join(f"{name}={value}" for name, value in values.items())
        return replace(self, steps=steps, fit=None, models=None, name=f"{self.name}, {shown}",
                       notes=notes)  # fmt: skip

    def predict(self, data: pl.DataFrame | Any, periods: int = 1) -> pl.DataFrame:
        """The chance that each row is in each state after some periods, from the one it is in now.

        The data needs your column of states, and any that the model uses. ``elapsed``, the time
        since the origin, is taken as 0 without a column for it.
        """
        self._check_periods(periods, 0, whole=True)
        frame = data.frame if hasattr(data, "roles") else as_frame(data)
        column = self.transitions.column if self.transitions is not None else "state"
        expect_columns([column], frame.columns)
        names = as_text(frame[column])
        if unknown := sorted(set(names.drop_nulls()) - set(self.states)):
            raise ValueError(
                f"{column} has {unknown[:5]}, not among the states {', '.join(self.states)}."
            )
        if names.null_count():
            raise ValueError(f"{names.null_count():,} rows have no {column}.")
        timed = bool(self.steps.cuts) if self.models is None else ELAPSED in self.models.features
        if ELAPSED in frame.columns:
            elapsed = frame[ELAPSED].cast(pl.Float64).fill_null(0).to_numpy()
        else:
            elapsed = np.zeros(frame.height)
            if timed:
                announce(f"Scoring: No {ELAPSED} column, so 0 was assumed for each row.")
        place = names.replace_strict({n: i for i, n in enumerate(self.states)},
                                     return_dtype=pl.Int64).to_numpy()  # fmt: skip
        chance = np.zeros((frame.height, len(self.states)))
        chance[np.arange(frame.height), place] = 1
        if self.models is not None:
            before = each = None
            for step in range(periods):
                time = self.models.hold(elapsed + step, frame.height)
                if before is None or (timed and (time != before).any()):
                    each = self.models.period_matrices(frame, time)
                    before = time
                chance = np.einsum("ni,nij->nj", chance, each)
        else:
            at, which = np.unique(elapsed, return_inverse=True)
            for i, time in enumerate(at):
                rows = which == i
                chance[rows] = chance[rows] @ self.steps.between(time, time + periods)
        return pl.DataFrame(dict(zip(self.states, chance.T, strict=True)))

    # --- Whether to trust it ---

    @cached_property
    def checks(self) -> pl.DataFrame:
        """Whether the chances depend on more than the present state.

        Each row is something that they should not depend on. A low ``p_value`` says that they do.
        With much data, a small and harmless difference has one too, so look at the move that
        differs most: its chance or rate ``there``, and ``overall``.
        """
        from modelling_toolkit.markov.checks import check_assumptions

        return check_assumptions(self._need_data())

    def check_by(self, column: str) -> pl.DataFrame:
        """The chance or rate of each move by one of your columns, and whether it differs."""
        from modelling_toolkit.markov.checks import check_column

        self._need_data()
        expect_columns([column], self.transitions.features)
        return check_column(self, column)

    @cached_property
    def past(self) -> pl.DataFrame:
        """The share in each state by the time since the origin, against what the chain expects."""
        from modelling_toolkit.markov.checks import compare_past

        return compare_past(self._need_data())

    def past_from(self, state: str, at: float = 0) -> pl.DataFrame:
        """As ``past``, for those who were in a state at one time since the origin.

        ``actual`` does not need the chances to depend only on the present state. If ``checks`` says
        that they do not, trust it over ``matrix`` and ``forecast``.
        """
        from modelling_toolkit.markov.checks import compare_past

        self._check_periods(0, at)
        return compare_past(self._need_data(), state, at)

    def look_back(self, periods: float = 1) -> pl.DataFrame:
        """Fit on data up to some periods ago, and compare the moves since with those expected.

        It needs dates. ``low_95`` to ``high_95`` is where the number of moves would be 95% of the
        time if nothing has changed.
        """
        from modelling_toolkit.markov.checks import compare_latest

        return compare_latest(self._need_data(), periods)

    def refit(self, transitions: Transitions, **changes: Any) -> Fit:
        """The same choices on other data, without ranges or messages."""
        return _fit(transitions, replace(self.options, **{"simulations": 0, **changes}), [])

    def explain(self) -> str:
        """What the chain says, how far to trust it, and what to look at, in words."""
        from modelling_toolkit.markov.explain import explain_chain

        return explain_chain(self)

    # --- Charts. ``options`` are the same for every chart. See docs/charts.md ---

    def plot(
        self, periods: float | None = None, *, start: float = 0, **options: Unpack[ChartOptions]
    ) -> Chart:
        """The chance of being in each state after some periods, from each state, as a heatmap.

        The default is one period, or with rates, about how long it takes for things to change.
        """
        from modelling_toolkit.markov.plot import plot_matrix

        return plot_matrix(self, self._usual_periods() if periods is None else periods, start,
                           options=options)  # fmt: skip

    def plot_moves(self, **options: Unpack[ChartOptions]) -> Chart:
        """The states as boxes, with an arrow for each move, thicker if it is likelier."""
        from modelling_toolkit.markov.plot import plot_moves

        return plot_moves(self, options=options)

    def plot_rates(self, **options: Unpack[ChartOptions]) -> Chart:
        """Each move's chance or rate with its range, by elapsed time if there are several."""
        from modelling_toolkit.markov.plot import plot_rates

        return plot_rates(self, options=options)

    def plot_forecast(
        self, periods: int = 12, start: Start = None, **options: Unpack[ChartOptions]
    ) -> Chart:
        """How many will be in each state. The arguments are those of ``forecast``."""
        from modelling_toolkit.markov.plot import plot_forecast

        return plot_forecast(self, self.forecast(periods, start), start, options=options)

    def plot_past(
        self, start: str | None = None, at: float = 0, **options: Unpack[ChartOptions]
    ) -> Chart:
        """The share in each state over time, against what the chain expects.

        ``start`` and ``at`` follow only those who were in a state at one time, as ``past_from``.
        """
        from modelling_toolkit.markov.plot import plot_past

        table = self.past if start is None else self.past_from(start, at)
        return plot_past(self, table, start, at, options=options)

    def plot_time_to(
        self, state: str, periods: int | None = None, **options: Unpack[ChartOptions]
    ) -> Chart:
        """The chance of having reached a state by each time, from each other state."""
        from modelling_toolkit.markov.forecast import reached_by
        from modelling_toolkit.markov.plot import plot_time_to

        return plot_time_to(self, state, reached_by(self, self._match(state), periods),
                            options=options)  # fmt: skip

    def __repr__(self) -> str:
        head = f"Markov chain for {self.name!r}: {len(self.states)} states"
        if self.fit is not None:
            at_risk = self.fit.at_risk.sum()
            changed = self.fit.moves.sum() - np.einsum("bii->", self.fit.moves)
            what = plural(self.unit) if self.steps.rates else f"{self.unit}s in total"
            head += f", from {changed:,.0f} moves in {at_risk:,.0f} {what}"
        if self.steps.cuts:
            head += f", with chances that change at {', '.join(f'{c:g}' for c in self.steps.cuts)}"
        if self.models is not None:
            head += f", and a {self.models.engine} model for each move"
        lines = [head]
        stay = average_stay(self.steps)
        for i, name in enumerate(self.states):
            if name in self.endings:
                continue
            text = f"  {name}: lasts {lasting(stay[i], self.unit)} on average"
            if np.isinf(stay[i]):
                text = f"  {name}: some never leave"
            rest = np.where(np.arange(len(self.states)) == i, 0, self.steps.values[0, i])
            order = [j for j in np.argsort(-rest, kind="stable") if rest[j] > 0][:_MOST_LISTED]
            into = [f"{self.states[j]} {rest[j] / rest.sum():.0%}" for j in order]
            lines.append(f"{text}, then {', '.join(into)}" if into else text)
        return "\n".join([*lines, *(f"  note: {note}" for note in self.notes)])

    # --- Inside ---

    def _match(self, name: str) -> np.ndarray:
        if self.transitions is not None:
            return np.array(self.transitions.match(name))
        if name not in self.states:
            hint = did_you_mean(name, self.states)
            raise ValueError(f"There is no state {name!r}.{hint} They are {self.states}.")
        return np.array([self.states.index(name)])

    def _need_data(self) -> MarkovChain:
        if self.fit is None:
            raise ValueError("This chain was not fitted to data, so there is nothing to compare.")
        return self

    def _need_models(self) -> MoveModels:
        if self.models is None:
            raise ValueError(
                "This chain is the same for everyone. Fit it with a model, such as "
                'FitMarkov(transitions, engine="glm").'
            )
        return self.models

    def _check_periods(self, periods: float, start: float, whole: bool = False) -> None:
        whole = whole or not self.steps.rates
        if periods < 0 or start < 0 or (whole and (periods % 1 or start % 1)):
            kind = "whole numbers" if whole else "numbers"
            raise ValueError(f"periods and start must be {kind} of 0 or more.")

    def _usual_periods(self) -> float:
        if not self.steps.rates:
            return 1
        stay = average_stay(self.steps)
        typical = float(np.median(stay[np.isfinite(stay)])) if np.isfinite(stay).any() else 1
        return float(f"{typical:.1g}")

    def _starts(self, start: Start) -> tuple[list[tuple[float, np.ndarray]], bool]:
        """How many are in each state, by time since the origin, and whether they are numbers."""
        size = len(self.states)
        if isinstance(start, str):
            counts = np.zeros(size)
            counts[self._match(start)[0]] = 1
            return [(0.0, counts)], False
        if start is not None:
            counts = np.zeros(size)
            for name, number in start.items():
                if not number >= 0:
                    raise ValueError(f"start= needs a number of 0 or more for {name}.")
                counts[self._match(name)[0]] += number
            if not counts.sum():
                raise ValueError("start= has nobody in any state.")
            return [(0.0, counts)], True
        if self.transitions is None or self.transitions.latest.is_empty():
            raise ValueError(
                "The data does not say where everyone is now. Pass start=, such as "
                f'start={{"{self.states[0]}": 100}} or start="{self.states[0]}".'
            )
        latest = self.transitions.latest
        last = self.steps.cuts[-1] if self.steps.cuts else 0.0
        elapsed = np.minimum(latest["elapsed"].to_numpy(), last)
        if len(np.unique(elapsed)) > _MOST_GROUPS:  # exact times: near enough is good enough
            width = last / _MOST_GROUPS
            elapsed = np.minimum(np.round(elapsed / width) * width, last)
        codes = latest["state"].replace_strict({n: i for i, n in enumerate(self.states)},
                                               return_dtype=pl.Int64).to_numpy()  # fmt: skip
        found = []
        for time in np.unique(elapsed):
            rows = elapsed == time
            counts = np.bincount(codes[rows], latest["count"].to_numpy()[rows], minlength=size)
            found.append((float(time), counts))
        return found, True


def _is_left(values: np.ndarray) -> np.ndarray:
    """Whether there is a move out of each state, in each band."""
    return (np.where(np.eye(values.shape[-1], dtype=bool), 0, values) > 0).any(axis=-1)


def name_band(cuts: tuple[float, ...], band: int) -> str:
    if band == len(cuts):
        return f"from {cuts[-1]:g}"
    return f"{cuts[band - 1] if band else 0:g} to {cuts[band]:g}"


def _divide(top: np.ndarray, bottom: np.ndarray) -> list[float | None]:
    return [float(a / b) if b > 0 else None for a, b in zip(top, bottom, strict=True)]


def _check_cuts(transitions: Transitions, changes_at: Sequence[float] | None) -> tuple[float, ...]:
    if changes_at is None:
        return ()
    given = [changes_at] if isinstance(changes_at, (int, float)) else list(changes_at)
    cuts = tuple(float(cut) for cut in given)
    if not cuts or min(cuts) <= 0 or list(cuts) != sorted(set(cuts)):
        raise ValueError("changes_at needs times above 0 in order, such as [1, 2, 5].")
    if transitions.observed == "periods" and any(cut % 1 for cut in cuts):
        raise ValueError(f"changes_at must be whole numbers of {plural(transitions.unit)}.")
    if transitions.rows["_subject"].null_count():
        raise ValueError("changes_at needs a record of states over time, not finished counts.")
    last = transitions.rows["_stop"].max()
    if cuts[-1] >= last:
        raise ValueError(f"The data ends {last:g} {plural(transitions.unit)} after the origin, so "
                         f"nothing changes at {cuts[-1]:g}.")  # fmt: skip
    return cuts


def _fit(transitions: Transitions, options: _Options, notes: list[str]) -> Fit:
    rows = transitions.arrays()
    rng = np.random.default_rng(options.seed)
    timed = transitions.observed == "changes"
    if transitions.observed != "visits":
        return fit_counts(rows, options.cuts, timed, draws=options.simulations, rng=rng)
    size = len(transitions.states)
    allowed = np.zeros((size, size), dtype=bool)
    if options.moves is None:
        known = rows.then >= 0
        allowed[rows.first[known], rows.then[known]] = True
        np.fill_diagonal(allowed, False)
        if size > 2 and len(transitions.live) > 1:
            notes.append(
                "Decision needed: every move seen between two visits is taken as possible in one "
                "step. If some only happen through another state, pass moves= with those that can "
                'happen, such as moves=[("' + '", "'.join(transitions.states[:2]) + '")].'
            )
    else:
        for pair in options.moves:
            if isinstance(pair, str) or len(pair) != 2:
                raise ValueError('moves= needs pairs of states, such as [("well", "ill")].')
            for i in transitions.match(str(pair[0])):
                allowed[i, transitions.match(str(pair[1]))] = True
        if stuck := [a for i, a in enumerate(transitions.states)
                     if a in transitions.endings and allowed[i].any()]:  # fmt: skip
            raise ValueError(f"moves= has moves out of {stuck[0]}, which nobody was seen to leave.")
        possible = _reachable(allowed)
        known = rows.then >= 0
        wrong = ~possible[rows.first[known], rows.then[known]]
        if wrong.any():
            i = int(np.flatnonzero(wrong)[0])
            a, b = rows.first[known][i], rows.then[known][i]
            raise ValueError(
                f"moves= gives no way from {transitions.states[a]} to {transitions.states[b]}, "
                f"but {int(wrong.sum()):,} pairs of visits need one."
            )
    exact = np.array([name in transitions.exact for name in transitions.states])
    fit = fit_visits(rows, options.cuts, allowed, exact, draws=options.simulations, rng=rng)
    if fit.unsure:
        names = [f"{transitions.states[a]} to {transitions.states[b]}" for a, b in fit.unsure]
        notes.append(
            f"The data do not determine the rate of {', '.join(names)}, so do not rely on its "
            "range. "
            "Leave it out with moves=, or use fewer times in changes_at=."
        )
    return fit


def _reachable(allowed: np.ndarray) -> np.ndarray:
    links = allowed | np.eye(len(allowed), dtype=bool)
    for _ in range(len(allowed)):
        links = links @ links
    return links


def _describe_gaps(transitions: Transitions, fit: Fit) -> list[str]:
    """States that say little, and groups of states that never meet."""
    notes = []
    names = transitions.states
    live = [names.index(name) for name in transitions.live]
    people = np.bincount(transitions.arrays().first, transitions.rows["_weight"].to_numpy(),
                         minlength=len(names))  # fmt: skip
    if thin := [names[i] for i in live if people[i] < _FEW]:
        notes.append(f"Fewer than {_FEW} chances to move were seen from {', '.join(thin)}.")
    if fit.steps.cuts and (empty := (fit.at_risk[:, live] <= 0)).any():
        band, place = np.argwhere(empty)[0]
        notes.append(
            f"Nobody was seen in {names[live[place]]} {name_band(fit.steps.cuts, band)}, so its "
            "average over all times was used there."
        )
    stuck = [names[i] for i in live if not _is_left(fit.steps.last)[i]]
    if fit.steps.cuts and stuck:
        band = name_band(fit.steps.cuts, len(fit.steps.cuts))
        notes.append(
            f"Nobody was seen to leave {', '.join(stuck)} {band}, so the chain keeps those still "
            "there for ever. If that is only because few were watched, use fewer bands."
        )
    if not fit.steps.rates and (turns := cycle(fit.steps.last)) > 1:
        notes.append(
            f"The states repeat in a cycle of {turns} periods, so the share in each state never "
            "becomes steady."
        )
    return notes
