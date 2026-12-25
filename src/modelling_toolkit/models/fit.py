"""FitModel: infer the objective, fit, and store the result."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import run_stage, this_system
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.data.split import at_random, by_group, latest
from modelling_toolkit.models.encoding import encode, learn_encoding
from modelling_toolkit.models.engines import Task, find_engine, read_specification
from modelling_toolkit.models.metrics import summarise
from modelling_toolkit.models.model import CODE, Model
from modelling_toolkit.models.objectives import (
    Objective,
    as_numbers,
    infer_objective,
    positive_class,
)

VALIDATION_FOLDS = 5
LATEST_SHARE = 0.15


def FitModel(
    train: Dataset,
    engine: str = "xgboost",
    *,
    objective: str = "auto",
    tweedie_power: float = 1.5,
    params: dict[str, Any] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> Model:
    """Fit a model, or reload it if nothing has changed.

    With an exposure column, the model is for the target per unit of exposure, weighted by
    exposure. For claim severity, load the data with the total cost as the target and
    ``exposure="<claim count column>"``.

    Args:
        train: the training set from ``SplitData``.
        engine: "xgboost", "lightgbm", "catboost", "glm", "ebm", "kumo", "tabm",
            "neural_network", "bayesian_network", or "mean" for a model with no factors.
            Add " + interactions", as in "glm + interactions", to find pairs of features that
            matter together.
        objective: "poisson", "gamma", "tweedie", "gaussian" or "binary". The default is
            inferred from the target.
        tweedie_power: the variance power of a tweedie objective.
        params: settings passed to the library, over the defaults. "glm" also takes ``prior_sd``
            and ``knot_quantiles``. Most others average ``fits`` models, 5 by default. For
            boosting, ``n_estimators`` turns off early stopping and averaging. All take
            ``interactions``: "auto", or a list of pairs of features. See docs/models.md.
        seed: the default is ``settings.seed``.
        force: ignore the cache.
    """
    engine, params = read_specification(engine, params)
    wrapper = find_engine(engine)
    if train.roles.target is None:
        raise ValueError("The data has no target. Pass target= to LoadData.")
    if train.stage == "holdout":
        raise ValueError("This is the holdout set. Fit on the training set.")
    if train.stage == "test":
        announce("Fitting on the test set, so it can no longer be used to compare this model.")
    seed = settings.seed if seed is None else seed

    def compute() -> tuple[pl.DataFrame, dict[str, Any], bytes]:
        return fit_dataset(
            train, engine, objective, tweedie_power=tweedie_power, params=params, seed=seed
        )

    inputs = [train.fingerprint, engine, objective, tweedie_power, params, seed]
    artefact = run_stage(
        "fit",
        inputs,
        compute,
        code=CODE,
        libraries=wrapper.depends_on,
        per_system=True,
        force=force,
    )
    model = Model.from_artefact(artefact)
    announce(f"{'Reloaded from cache' if artefact.hit else 'Fitted'}: {model!r}")
    return model


def usable_rows(data: Dataset) -> pl.DataFrame:
    """Rows with a target and, if there is an exposure column, a positive exposure."""
    frame = data.frame.filter(pl.col(data.roles.target).is_not_null())
    if data.roles.exposure is not None:
        frame = frame.filter(pl.col(data.roles.exposure) > 0)
    if frame.is_empty():
        raise ValueError("There are no rows with a target (and a positive exposure).")
    return frame


def resolve_objective(
    target: pl.Series, has_exposure: bool, chosen: str, tweedie_power: float
) -> tuple[Objective, str | float | None, list[str]]:
    """The objective, the class to predict (None if the target is already 0 or 1), and notes."""
    notes = []
    name = chosen
    if chosen == "auto":
        name, reason = infer_objective(target, has_exposure)
        notes.append(f"Objective {name}, because {reason}.")
    objective = Objective.named(name, tweedie_power)
    positive = None
    if objective.name == "binary" or not target.dtype.is_numeric():
        positive = positive_class(target)
    if positive is not None:
        label = positive if isinstance(positive, str) else f"{positive:g}"
        notes.append(f"Predicts the probability that {target.name} is {label!r}.")
    return objective, positive, notes


def fit_dataset(
    train: Dataset,
    engine: str,
    chosen: str,
    *,
    tweedie_power: float = 1.5,
    params: dict[str, Any],
    seed: int,
) -> tuple[pl.DataFrame, dict[str, Any], bytes]:
    """Fit without the cache. Returns a model's terms, metadata and state."""
    target_name, exposure_name = train.roles.target, train.roles.exposure
    frame = usable_rows(train)
    objective, positive, notes = resolve_objective(
        frame[target_name], exposure_name is not None, chosen, tweedie_power
    )

    target = as_numbers(frame[target_name], positive).to_numpy()
    objective.check(target)
    if target.min() == target.max() and exposure_name is None:
        raise ValueError(f"{target_name} is the same on every row, so there is nothing to model.")

    if exposure_name is not None and not objective.per_unit:
        notes.append(f"{exposure_name} is not used, because the target is a yes or no.")
        exposure_name = None
    weight = np.ones(frame.height)
    if exposure_name is not None:
        weight = frame[exposure_name].cast(pl.Float64).to_numpy()
    rate = target / weight
    mean = float(np.average(rate, weights=weight))

    encoding, extra = learn_encoding(frame, train.features)
    inputs, _ = encode(frame, encoding)
    scale = _scale(objective, rate, weight)
    task = Task(
        inputs=inputs,
        encoding=encoding,
        target_name=target_name,
        target=rate / scale,
        # Counts keep their weights, whose size says how much is known. Others only need them
        # relative to one another.
        weight=weight if objective.name == "poisson" else weight / weight.mean(),
        objective=objective,
        validation=lambda fold=0: _validation_rows(train, frame, seed, fold),
        params=params,
        seed=seed,
    )
    wrapper = find_engine(engine)
    fitted = wrapper.fit(task)
    # Slow engines are checked on a sample of the training rows.
    most = wrapper.checked_rows
    if most is not None and frame.height > most:
        rows = np.zeros(frame.height, dtype=bool)
        rows[np.random.default_rng(seed).choice(frame.height, most, replace=False)] = True
        inputs, rate, weight = inputs.take(rows), rate[rows], weight[rows]
        extra = [*extra, f"Training figures come from a sample of {most:,} rows."]
    expected = wrapper.predict(fitted.state, inputs, encoding, objective) * scale
    # Make total expected equal total actual on the training data.
    balance = 1.0
    if objective.link == "log" and not wrapper.matches_total:
        balance = mean / float(np.average(expected, weights=weight))

    meta = {
        "engine": engine,
        "system": this_system(),
        "objective": objective.name,
        "power": objective.power,
        "target": target_name,
        "positive_class": positive,
        "exposure": exposure_name,
        "numeric": encoding.numeric,
        "categorical": encoding.categorical,
        "scale": scale,
        "balance": balance,
        "mean": mean,
        "n_rows": frame.height,
        "info": fitted.info,
        "notes": [*notes, *extra, *fitted.notes],
        "open_decisions": train.open_decisions,
        "training_metrics": summarise(objective, rate, expected * balance, weight, mean),
    }
    return fitted.terms, meta, fitted.state


def _scale(objective: Objective, rate: np.ndarray, weight: np.ndarray) -> float:
    if objective.name in ("poisson", "binary"):
        return 1.0
    mean = np.average(rate, weights=weight)
    if objective.name == "gaussian":
        return float(np.sqrt(np.average((rate - mean) ** 2, weights=weight))) or 1.0
    return float(mean)


def _validation_rows(train: Dataset, frame: pl.DataFrame, seed: int, fold: int = 0) -> np.ndarray:
    """Rows for early stopping, chosen the way ``SplitData`` would choose them.

    By time, these are the latest rows whatever the fold. Otherwise each fold is a different fifth.
    """
    time, group = train.roles.time, train.roles.group
    if time is not None and frame[time].drop_nulls().n_unique() > 1:
        return latest(frame[time], LATEST_SHARE)
    cuts = tuple(np.arange(1, VALIDATION_FOLDS) / VALIDATION_FOLDS)
    fold %= VALIDATION_FOLDS
    # A different seed from the main split, whose hashes would otherwise all fall on one side.
    seed += 1
    if group is not None:
        rows = by_group(frame[group], cuts, seed) == fold
        if 0 < rows.sum() < len(rows):
            return rows
    return at_random(frame.height, frame[train.roles.target], cuts, seed) == fold
