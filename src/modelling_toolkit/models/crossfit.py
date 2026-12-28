"""Folds that respect time and customers, and predictions for rows a model was not fitted on."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.data.split import at_random, by_group, choose_method
from modelling_toolkit.models.fit import fit_dataset
from modelling_toolkit.models.model import Model
from modelling_toolkit.models.objectives import Objective

FIRST_TRAINING_SHARE = 0.4
# The same hashes choose the test set (seed) and the early stopping rows (seed + 1), so folds need
# their own. Otherwise every training customer would hash to the same few folds.
_SEED_OFFSET = 2


@dataclass(frozen=True)
class Folds:
    """Which rows each fold scores and trains on.

    scored: the fold that scores each row, or -1 for rows that are only trained on.
    group: the fold that leaves each row's customer out of training, when folds go by time.
    seen: whether the row's customer was in the training data of the fold that scores it.
    """

    method: str
    column: str | None
    scored: np.ndarray
    group: np.ndarray | None
    seen: np.ndarray

    @property
    def count(self) -> int:
        return int(self.scored.max()) + 1

    def training_rows(self, fold: int) -> np.ndarray:
        if self.method != "time":
            return self.scored != fold
        earlier = self.scored < fold
        return earlier if self.group is None else earlier & (self.group != fold)


def make_folds(frame: pl.DataFrame, data: Dataset, count: int, method: str, seed: int) -> Folds:
    """Divide rows the way ``SplitData`` would.

    By time, each fold trains on the past and scores the next period. If customers also repeat,
    each fold leaves some of them out of training, so that there are always both customers the
    model has seen and customers it has not.
    """
    plan = choose_method(frame, data, method)
    seed += _SEED_OFFSET
    cuts = tuple(np.arange(1, count) / count)
    seen = np.zeros(frame.height, dtype=bool)
    if plan.method == "random":
        target = frame[data.roles.target]
        scored = at_random(frame.height, target, cuts, seed, repeats=plan.repeats)
        return Folds("random", None, _renumber(scored), None, seen)
    if plan.method == "group":
        return Folds("group", plan.column, _renumber(by_group(frame[plan.column], cuts, seed)),
                     None, seen)  # fmt: skip

    scored = _by_period(frame[plan.column], count)
    if data.roles.group is None:
        return Folds("time", plan.column, scored, None, seen)
    customers = frame[data.roles.group]
    count = int(scored.max()) + 1
    group = by_group(customers, tuple(np.arange(1, count) / count), seed).astype(int)
    folds = Folds("time", plan.column, scored, group, seen)
    for fold in range(count):
        rows = scored == fold
        known = customers.filter(pl.Series(folds.training_rows(fold))).drop_nulls().unique()
        seen[rows] = customers.filter(pl.Series(rows)).is_in(known.implode()).fill_null(False)
    return folds


def _by_period(times: pl.Series, count: int) -> np.ndarray:
    """Number consecutive periods of similar size, after a first one that is only trained on.

    A time value is never split, so there may be fewer periods than asked for. Rows without a time
    are only trained on.
    """
    sizes = times.drop_nulls().value_counts().sort(times.name)
    share = (sizes["count"].cum_sum() / sizes["count"].sum()).to_numpy()
    wanted = FIRST_TRAINING_SHARE + np.arange(count) * (1 - FIRST_TRAINING_SHARE) / count
    ends = sorted({min(int(np.abs(share - cut).argmin()), len(share) - 2) for cut in wanted})
    period = np.full(len(times), -1)
    for end in ends:
        period += (times > sizes[times.name][end]).fill_null(False).to_numpy()
    return period


def _renumber(folds: np.ndarray) -> np.ndarray:
    """Number the folds again without gaps, because with few customers some folds can be empty."""
    present, numbers = np.unique(folds, return_inverse=True)
    if len(present) < 2:
        raise ValueError("There are too few rows or customers for more than one fold.")
    return numbers


def predict_unseen(
    frame: pl.DataFrame,
    data: Dataset,
    folds: Folds,
    engine: str,
    objective: Objective,
    params: dict[str, Any],
    seed: int,
) -> np.ndarray:
    """Expected totals from models that were not fitted on the row. NaN where none scores it."""
    expected = np.full(frame.height, np.nan)
    for fold in range(folds.count):
        part = frame.filter(pl.Series(folds.training_rows(fold)))
        if part[data.roles.target].n_unique() < 2:
            raise ValueError(
                f"The training rows of fold {fold + 1} all have the same {data.roles.target}. "
                "Use fewer folds."
            )
        train = Dataset(
            name=data.name, stage="train", fingerprint="", roles=data.roles,
            n_rows=part.height, columns=data.columns, frame=part,
        )  # fmt: skip
        power = {"tweedie_power": objective.power} if objective.name == "tweedie" else {}
        terms, meta, state = fit_dataset(
            train, engine, objective.name, params=params, seed=seed, **power
        )
        rows = folds.scored == fold
        scores, _ = Model("", meta, terms, state).score(frame.filter(pl.Series(rows)))
        expected[rows] = scores.to_numpy()
    return expected
