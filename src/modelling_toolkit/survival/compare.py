"""CompareSurvival: which survival model does best on rows that it was not fitted on."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from functools import cached_property, partial
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import Artefact, read_frame, run_stage, this_system
from modelling_toolkit.core.checks import expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.evaluation.compare import (
    Comparison,
    Specification,
    read_models,
)
from modelling_toolkit.models.crossfit import Folds, make_folds
from modelling_toolkit.models.engines import find_engine, libraries_for
from modelling_toolkit.models.fit import choose_columns
from modelling_toolkit.survival.fit import (
    CODE,
    LIBRARIES,
    OWN,
    FitSurvival,
    fit_lives,
    read_engine,
)
from modelling_toolkit.survival.lives import Lives, Pieces, cut_evenly, cut_lives, read_lives
from modelling_toolkit.survival.model import SurvivalModel

_BANDS = 10  # of time, for each ending
_MOST_FOLDS = 20


def CompareSurvival(
    train: Dataset,
    models: Sequence[str] | Mapping[str, Specification] = ("cox", "xgboost"),
    *,
    folds: int = 5,
    method: str = "auto",
    seed: int | None = None,
    force: bool = False,
) -> Comparison:
    """Compare survival models by cross-validation on the training set, or reload the results.

    The result is the same as that of ``CompareModels``, with the same tables and charts. Time is
    cut into bands, so a model gains from knowing when a row will end as well as which rows end
    first. A model with no factors is always included. With several kinds of ending, all of them
    count.

    Args:
        train: the training set. The test and holdout sets are not needed.
        models: engines of ``FitSurvival``, or a dictionary of your own names, each with an engine
            or an ``(engine, params)`` pair, as in ``CompareModels``.
        folds: how many times each model is fitted.
        method: "auto", "time", "group" or "random", as in ``SplitData``.
        seed: the default is ``settings.seed``.
        force: ignore the cache.
    """
    expect_dataset(train, "CompareSurvival")
    if train.stage in ("test", "holdout"):
        raise ValueError(f"This is the {train.stage} set. Compare models on the training set.")
    if not 2 <= folds <= _MOST_FOLDS:
        raise ValueError(f"folds must be between 2 and {_MOST_FOLDS}.")
    specifications = read_models(models, partial(read_engine, data=train))
    for _, params in specifications.values():
        choose_columns(train, params)  # stop now if one is misspelt
    seed = settings.seed if seed is None else seed
    prepared = _Prepared(train, folds, method, seed)
    shared = [train.fingerprint, folds, method, seed]
    code = (*CODE, "evaluation")
    base = run_stage(
        "survival_folds", shared, prepared.describe, code=code, libraries=LIBRARIES, force=force
    )
    expected = {}
    for name, (engine, params) in specifications.items():
        own = engine in OWN

        def compute(engine=engine, params=params) -> tuple[pl.DataFrame, dict[str, Any]]:
            return pl.DataFrame({"expected": prepared.predict(engine, params)}), {}

        started = time.perf_counter()
        artefact = run_stage(
            "survival_crossfit",
            [*shared, engine, params, "" if own else find_engine(engine).source],
            compute, code=CODE, per_system=not own, force=force,
            libraries=LIBRARIES if own else (*LIBRARIES, *libraries_for(engine, params)),
        )  # fmt: skip
        verb = "Reloaded from cache" if artefact.hit else "Cross-validated"
        took = time.perf_counter() - started
        spent = f", {took:,.0f} s" if took >= 1 and not artefact.hit else ""
        announce(f"{verb}: {name}, {base.meta['folds']} folds{spent}")
        expected[name] = _frame_of(artefact)["expected"]
    frame = _frame_of(base).with_columns(**{f"expected: {n}": v for n, v in expected.items()})
    comparison = Comparison(
        frame.filter(pl.col("fold") > 0), specifications, {**base.meta, "system": this_system()},
        partial(FitSurvival, train, seed=seed),
    )  # fmt: skip
    announce(repr(comparison))
    return comparison


def _frame_of(artefact: Artefact) -> pl.DataFrame:
    return artefact.frame if artefact.frame is not None else read_frame(artefact.path)


class _Prepared:
    """The rows, folds and pieces of time, worked out only if something is not in the cache."""

    def __init__(self, data: Dataset, count: int, method: str, seed: int) -> None:
        self._data, self._count, self._method, self._seed = data, count, method, seed

    @cached_property
    def _read(self) -> tuple[Lives, pl.DataFrame]:
        return read_lives(self._data, "CompareSurvival")

    @cached_property
    def _folds(self) -> Folds:
        return make_folds(self._read[1], self._data, self._count, self._method, self._seed)

    @cached_property
    def _cut(self) -> list[tuple[np.ndarray, Pieces]]:
        """The ends of the bands and the pieces of time, for each ending."""
        lives, _ = self._read
        found = []
        for cause in range(1, len(lives.causes) + 1):
            cuts = cut_evenly(lives.stop[lives.cause == cause], _BANDS)
            edges = np.concatenate([[0.0], cuts, [lives.stop.max()]])
            found.append((edges, cut_lives(lives, cuts)))
        return found

    def predict(self, engine: str, params: dict[str, Any]) -> np.ndarray:
        """What models that were not fitted on a row expect of it, in each piece of time."""
        lives, frame = self._read
        found = [np.full(len(pieces.row), np.nan) for _, pieces in self._cut]
        for fold in range(self._folds.count):
            known = self._folds.training_rows(fold)
            terms, meta, hazards = fit_lives(
                self._data, lives.take(known), frame.filter(pl.Series(known)), engine, params,
                self._seed,
            )  # fmt: skip
            model = SurvivalModel.of(terms, meta, hazards, self._data)
            scored = np.flatnonzero(self._folds.scored == fold)
            place = np.full(frame.height, -1)
            place[scored] = np.arange(len(scored))
            rows = frame[scored]
            entry, stop = lives.entry[scored, None], lives.stop[scored, None]
            for k, (edges, pieces) in enumerate(self._cut):
                total = model.total_hazard(rows, np.clip(edges[None, :], entry, stop), [k + 1])
                mine = np.flatnonzero(place[pieces.row] >= 0)
                at = place[pieces.row[mine]], pieces.band[mine]
                found[k][mine] = np.diff(total, axis=1)[at]
        return np.concatenate(found)

    def describe(self) -> tuple[pl.DataFrame, dict[str, Any]]:
        lives, frame = self._read
        folds, roles = self._folds, self._data.roles
        # A row's pieces are related, so without a customer, each row counts as one customer.
        alone = pl.Series([f"row {i}" for i in range(frame.height)])
        customers = alone if roles.group is None else pl.select(
            pl.coalesce(frame[roles.group].cast(pl.String), alone)
        ).to_series()  # fmt: skip
        parts = [
            pl.DataFrame({
                "row": pieces.row,
                "fold": folds.scored[pieces.row] + 1,
                "seen": folds.seen[pieces.row],
                "group": customers[pieces.row],
                "actual": (pieces.cause == k + 1).astype(float),
                "weight": pieces.stop - pieces.start,
            })
            for k, (_, pieces) in enumerate(self._cut)
        ]  # fmt: skip
        table = pl.concat(parts)
        notes = []
        if folds.count < self._count:
            notes.append(f"Only {folds.count} of the {self._count} folds could be filled.")
        rows = int((folds.scored >= 0).sum())
        meta = {
            "name": self._data.name, "target": roles.target, "exposure": roles.exposure,
            "group": roles.group or "row", "method": folds.method, "column": folds.column,
            "folds": folds.count, "periods": None, "objective": "poisson", "power": 1,
            "notes": notes, "open_decisions": self._data.open_decisions,
            "size": f"{rows:,} rows in {table.height:,} pieces of time",
        }  # fmt: skip
        return table, meta
