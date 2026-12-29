"""A model for each move, so that its chance or rate depends on the features of each subject."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.checks import expect_columns
from modelling_toolkit.core.settings import quiet
from modelling_toolkit.data.clean import CleanData
from modelling_toolkit.markov.estimate import cut_at
from modelling_toolkit.markov.matrices import Steps
from modelling_toolkit.markov.transitions import ELAPSED, Transitions
from modelling_toolkit.models.fit import FitModel
from modelling_toolkit.models.model import Model

_FEWEST_MOVES = 20  # of one kind, below which it keeps the same chance for everyone
_FURTHEST = 0.99  # of the times in the data, after which chances are held where they are
_MOST_BANDS = 60


@dataclass(frozen=True)
class MoveModels:
    """``models`` has one for each move, by the states moved from and to."""

    engine: str
    features: list[str]
    models: dict[tuple[str, str], Model]
    states: list[str]
    rates: bool
    plain: np.ndarray  # the chances that are the same for everyone, for moves without a model
    furthest: int  # periods since the origin, after which nothing more changes
    width: int = 1  # periods for which a chance is held, in a chain for one kind of subject
    rest: dict[str, str] = field(default_factory=dict)  # where all others from a state go
    notes: list[str] = field(default_factory=list)

    def hold(self, elapsed: Any, rows: int) -> np.ndarray:
        """The time that the models are asked about: the start of its band."""
        time = np.minimum(np.broadcast_to(np.asarray(elapsed, dtype=float), rows), self.furthest)
        return np.floor(time / self.width) * self.width

    def period_matrices(self, frame: pl.DataFrame, elapsed: Any) -> np.ndarray:
        """The chance of each move in the next period, for each row: rows, from, to."""
        values = self.values(frame, elapsed)
        if not self.rates:
            return values
        return Steps(values[:, None], (), rates=True).between(0, 1)

    def values(self, frame: pl.DataFrame, elapsed: Any) -> np.ndarray:
        """The chance or rate of each move, for each row."""
        size, rows = len(self.states), frame.height
        found = np.broadcast_to(self.plain, (rows, size, size)).copy()
        if ELAPSED in self.features:
            frame = frame.with_columns(pl.Series(ELAPSED, self.hold(elapsed, rows)))
        for (a, b), model in self.models.items():
            place = self.states.index(a), self.states.index(b)
            found[:, *place] = model.score(frame, per_unit=True)[0].to_numpy()
        here = np.arange(size)
        if self.rates:
            found[:, here, here] = 0
            found[:, here, here] = -found.sum(axis=2)
            return found
        # Each move was modelled against all others, so they add up to nearly 1.
        found = np.maximum(found, 0)
        for a, b in self.rest.items():
            i, j = self.states.index(a), self.states.index(b)
            found[:, i, j] = 0
            found[:, i, j] = np.maximum(1 - found[:, i].sum(axis=1), 0)
        return found / found.sum(axis=2, keepdims=True)

    def chain_for(self, values: Mapping[str, Any]) -> tuple[Steps, list[str]]:
        """The chain for one kind of subject, with a band for each period if time matters."""
        absent = [name for name in self.features if name not in values and name != ELAPSED]
        notes = [f"No {', '.join(absent)} was given, so it counts as missing."] if absent else []
        timed = ELAPSED in self.features and ELAPSED not in values
        bands = self.furthest // self.width + 1 if timed else 1
        row = {name: [value] * bands for name, value in values.items()} or {"_": [0] * bands}
        frame = pl.DataFrame(row, strict=False)
        at = np.arange(bands) * self.width if timed else values.get(ELAPSED, 0)
        cuts = tuple(float(cut * self.width) for cut in range(1, bands))
        return Steps(self.values(frame, at), cuts, self.rates), notes


def fit_moves(
    transitions: Transitions, engine: str, features: Sequence[str] | None,
    params: dict[str, Any] | None, seed: int,
) -> MoveModels:  # fmt: skip
    """Fit each move against the others from the same state.

    For exact times, it is the number of moves, with the time at risk as exposure.
    """
    if transitions.observed == "visits":
        raise ValueError(
            "A model for each move needs to see the moves, and visits only show where they led. "
            "Leave engine= out, or fit each group on its own."
        )
    if transitions.rows["_weight"].ne(1).any():
        raise ValueError("A model needs a row for each subject, not finished counts of moves.")
    available = [name for name in transitions.features if name != ELAPSED]
    chosen = [*available, ELAPSED] if features is None else list(dict.fromkeys(features))
    expect_columns(chosen, [*available, ELAPSED])
    if not chosen:
        raise ValueError("There are no columns for the models to use.")
    timed = transitions.observed == "changes"
    furthest = int(np.ceil(transitions.rows["_start"].quantile(_FURTHEST)))
    width = int(np.ceil(furthest / _MOST_BANDS)) if furthest else 1
    data = _split_time(transitions, furthest, width) if timed and ELAPSED in chosen else transitions
    size, names = len(data.states), data.states
    models, rest, notes = {}, {}, []
    plain = np.zeros((size, size))
    for i, a in enumerate(names):
        rows = data.rows.filter(pl.col("_state") == a)
        if a in data.endings or rows.is_empty():
            plain[i, i] = 0 if timed else 1
            continue
        risk = (rows["_stop"] - rows["_start"]).sum() if timed else rows.height
        into = [b for b in names if b in set(rows["_next"].drop_nulls())]
        if not timed and len(into) == 2:  # one model gives both chances
            rest[a] = a if a in into else into[-1]
        for b in into:
            moves = rows.filter(pl.col("_next") == b).height
            if (timed and a == b) or rest.get(a) == b:
                continue
            plain[i, names.index(b)] = moves / risk
            if min(moves, rows.height - moves if not timed else moves) < _FEWEST_MOVES:
                notes.append(
                    f"{a} to {b} has too few moves for a model ({moves:,} of {rows.height:,}), so "
                    "it is the same for everyone."
                )
                continue
            with quiet():  # it is one of many
                models[a, b] = _fit_move(data, a, b, chosen, engine, params, seed)
    if not models:
        raise ValueError("No move was seen often enough to fit a model.")
    return MoveModels(engine, chosen, models, names, timed, plain, furthest, width, rest, notes)


def _fit_move(
    data: Transitions, a: str, b: str, chosen: list[str], engine: str,
    params: dict[str, Any] | None, seed: int,
) -> Model:  # fmt: skip
    train = CleanData(data.dataset(a, b))
    given = dict(params or {})
    given.setdefault("only", [name for name in chosen if name in train.features])
    objective = "poisson" if data.observed == "changes" else "binary"
    return FitModel(train, engine, objective=objective, params=given, seed=seed)


def _split_time(transitions: Transitions, furthest: int, width: int) -> Transitions:
    """Split each stretch at even times since the origin, so that time can be a feature."""
    rows = transitions.arrays()
    numbered = replace(rows, subject=np.arange(len(rows.first)))
    pieces = cut_at(numbered, tuple(float(cut) for cut in range(width, furthest + 1, width)))
    codes = pl.Series(pieces.then).replace_strict(
        dict(enumerate(transitions.states)), default=None, return_dtype=pl.String
    )
    found = transitions.rows[pieces.subject].with_columns(
        _start=pl.Series(pieces.start), _stop=pl.Series(pieces.stop), _next=codes
    )
    return replace(transitions, rows=found)
