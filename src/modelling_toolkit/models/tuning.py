"""What ``+ tuning`` does: a short search for better settings, for any engine.

1. Optuna proposes settings, learning from the trials so far. Each trial is scored by
   cross-validation on the training rows, with one fit where the engine would average several.
2. The best trial is compared with the defaults on new folds, with every fit. The defaults are kept
   unless it beats them by more than chance, because the best of many trials is partly luck.

An engine lists what to search in ``tunable``. The search is repeated inside every fold of
``CompareModels``, so a comparison allows for the chance of choosing poor settings.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.models.crossfit import Folds, make_folds, predict_unseen
from modelling_toolkit.models.engines import Range, find_engine, require
from modelling_toolkit.models.objectives import Objective

TRIALS = 25
TRIALS_EACH = 10  # fewer trials are enough for an engine with only one or two settings
FOLDS = 3
LEAST_T = 1.0  # the gain must be this many standard errors above zero
_WIDE = 10  # a range whose ends differ by this factor is searched on a log scale
_SEED_OFFSET = 4  # and 5. The splits, early stopping, CompareModels and features use 0 to 3


@dataclass(frozen=True)
class Tuned:
    """The settings to use, which are empty if the defaults were kept, and how they were found.

    default: the deviance of the defaults, scored in the same way as the trials.
    check: the share of deviance that the best trial takes off the defaults in the second check,
        with a 95% range, and whether that check had folds of its own.
    """

    params: dict[str, Any]
    trials: list[dict[str, Any]]
    note: str
    default: float | None = None
    check: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """What is saved with the model. The note is saved with the others."""
        return {name: value for name, value in vars(self).items() if name != "note"}


def tune(
    wanted: Any,
    train: Dataset,
    frame: pl.DataFrame,
    engine: str,
    objective: Objective,
    params: dict[str, Any],
    rate: np.ndarray,
    weight: np.ndarray,
    seed: int,
) -> Tuned:
    """Search for settings, leaving alone those already in ``params``."""
    ranges, trials = read_options(wanted, engine, params)
    if not ranges:
        return Tuned({}, [], f"Nothing to tune: {engine} has no settings left to search.")
    optuna = require("optuna", "tuning")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    fixed = _without_searches(params, engine)
    judge = partial(_losses, train, frame, engine, objective, rate, weight, seed)
    first, second = (
        make_folds(frame, train, FOLDS, "auto", seed + _SEED_OFFSET + i) for i in range(2)
    )
    cheap = {**fixed, **find_engine(engine).quick}

    def score(trial: Any) -> float:
        chosen = {name: _suggest(trial, name, ends) for name, ends in ranges.items()}
        trial.set_user_attr("params", chosen)
        try:
            return float(judge({**cheap, **chosen}, first).sum())
        except ValueError:  # such as a network that diverges
            return math.nan

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(10, trials // 2))
    study = optuna.create_study(sampler=sampler)
    study.optimize(score, n_trials=trials)
    size = weight[first.scored >= 0].sum()
    try:
        usual = float(judge(cheap, first).sum() / size)
    except ValueError:
        usual = None
    tried = [
        {"params": trial.user_attrs["params"], "deviance": trial.value and trial.value / size}
        for trial in study.trials
    ]
    kept = f"Tuning kept the defaults, because none of {trials} trials was clearly better."
    if all(trial["deviance"] is None for trial in tried):
        return Tuned({}, tried, kept, usual)

    best = study.best_trial.user_attrs["params"]
    default = judge(fixed, second)
    try:
        gain = default - judge({**fixed, **best}, second)
    except ValueError:
        return Tuned({}, tried, kept, usual)
    check = {
        **_share_gained(gain, default.sum(), train, frame.filter(pl.Series(second.scored >= 0))),
        "new_folds": bool((first.scored != second.scored).any()),
    }
    if not gain.sum() > LEAST_T * gain.std() * math.sqrt(len(gain)):
        return Tuned({}, tried, kept, usual, check)
    settings = ", ".join(f"{name}={value:g}" for name, value in best.items())
    share = gain.sum() / default.sum()
    note = f"Tuned over {trials} trials: {settings}. Deviance of unseen rows fell by {share:.1%}."
    return Tuned(best, tried, note, usual, check)


def _share_gained(
    gain: np.ndarray, total: float, train: Dataset, scored: pl.DataFrame
) -> dict[str, float]:
    """What was gained as a share of ``total``, with a 95% range. A customer's rows count as one."""
    parts = gain
    if train.roles.group is not None:
        customers = scored[train.roles.group].cast(pl.String)
        alone = "row " + pl.int_range(pl.len()).cast(pl.String)
        rows = pl.DataFrame({"gain": gain, "customer": customers})
        rows = rows.with_columns(pl.coalesce("customer", alone).alias("customer"))
        parts = (
            rows.group_by("customer", maintain_order=True)
            .agg(pl.col("gain").sum())["gain"]
            .to_numpy()
        )
    middle, margin = gain.sum(), 1.96 * parts.std() * math.sqrt(len(parts))
    return {
        "gain": float(middle / total),
        "low": float((middle - margin) / total),
        "high": float((middle + margin) / total),
    }


def list_trials(saved: dict[str, Any] | None) -> pl.DataFrame:
    """Every trial, its deviance, how that compares with the defaults, and its settings."""
    if not saved or not saved["trials"]:
        raise ValueError("This model was not tuned. Fit it with ' + tuning'.")
    if saved.get("default") is None:
        raise ValueError(
            "This model does not say how the defaults did, so there is nothing to compare its "
            "trials with. Fit it again."
        )
    trials = pl.DataFrame([
        {"trial": i, "deviance": trial["deviance"], **trial["params"]}
        for i, trial in enumerate(saved["trials"], 1)
    ], infer_schema_length=None)  # fmt: skip
    deviance = pl.col("deviance").cast(pl.Float64)
    return trials.select(
        "trial", deviance, (deviance / saved["default"] - 1).alias("change"),
        pl.exclude("trial", "deviance"),
    )  # fmt: skip


def _losses(
    train: Dataset,
    frame: pl.DataFrame,
    engine: str,
    objective: Objective,
    rate: np.ndarray,
    weight: np.ndarray,
    seed: int,
    params: dict[str, Any],
    folds: Folds,
) -> np.ndarray:
    """The deviance of each row that a fold scores, from models that were not fitted on it."""
    expected = predict_unseen(frame, train, folds, engine, objective, params, seed)
    rows = folds.scored >= 0
    return objective.unit_deviance(rate[rows], expected[rows] / weight[rows]) * weight[rows]


def read_options(wanted: Any, engine: str, params: dict[str, Any]) -> tuple[dict[str, Range], int]:
    """The range of each setting to search, and the number of trials."""
    options = dict(wanted) if isinstance(wanted, Mapping) else {}
    if wanted != "auto" and not options:
        options = {"trials": wanted}
    trials = options.pop("trials", None)
    ranges = options.pop("ranges", None)
    whole = isinstance(trials, int) and not isinstance(trials, bool) and trials > 0
    if options or not (trials is None or whole):
        raise ValueError(
            "tuning must be 'auto', a number of trials, or a dictionary with 'trials' and "
            f"'ranges', not {wanted!r}."
        )
    if ranges is None:
        tunable = find_engine(engine).tunable
        ranges = {name: ends for name, ends in tunable.items() if name not in params}
    elif both := sorted(set(ranges) & set(params)):
        raise ValueError(f"{both[0]} has both a value and a range to tune. Give one of them.")
    for name, ends in ranges.items():
        pair = isinstance(ends, (tuple, list)) and len(ends) == 2
        numbers = pair and all(isinstance(end, (int, float)) for end in ends)
        if not numbers or not ends[0] < ends[1]:
            raise ValueError(f"The range for {name} must be (lowest, highest), not {ends!r}.")
    return ranges, trials or min(TRIALS, TRIALS_EACH * len(ranges))


def _without_searches(params: dict[str, Any], engine: str) -> dict[str, Any]:
    """Drop what would search or refit in every trial. It is added after tuning."""
    slow = {"spatial", "tails"}
    if params.get("features") == "auto":
        slow.add("features")
    if params.get("interactions") == "auto" or not find_engine(engine).own_interactions:
        slow.add("interactions")
    return {name: value for name, value in params.items() if name not in slow}


def _suggest(trial: Any, name: str, ends: Range) -> float:
    low, high = ends
    log = low > 0 and high / low >= _WIDE
    if isinstance(low, int) and isinstance(high, int):
        return trial.suggest_int(name, low, high, log=log)
    value = float(f"{trial.suggest_float(name, low, high, log=log):.3g}")
    return min(max(value, low), high)
