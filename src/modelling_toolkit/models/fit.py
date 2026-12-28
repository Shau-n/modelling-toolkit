"""FitModel: infer the objective, fit, and store the result."""

from __future__ import annotations

import datetime as dt
import json
import platform
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import LIBRARIES, library_version, run_stage, this_system
from modelling_toolkit.core.checks import expect_columns, expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.data.split import at_random, by_group, find_repeats, latest
from modelling_toolkit.models.distribution import Distribution, learn_distribution
from modelling_toolkit.models.encoding import encode, learn_encoding
from modelling_toolkit.models.engines import (
    COLUMN_CHOICES,
    SHARED,
    Task,
    find_engine,
    libraries_for,
    read_specification,
)
from modelling_toolkit.models.feature_search import find_features
from modelling_toolkit.models.features import Feature, as_column, parse
from modelling_toolkit.models.links import LINK_ALONE
from modelling_toolkit.models.metrics import summarise
from modelling_toolkit.models.model import CODE, Model
from modelling_toolkit.models.monotone import (
    check,
    check_directions,
    check_parts,
    check_types,
    read_directions,
    words,
)
from modelling_toolkit.models.objectives import (
    Objective,
    as_numbers,
    infer_objective,
    positive_class,
)
from modelling_toolkit.models.ridge import one_blas_thread
from modelling_toolkit.models.spatial import (
    add_surface,
    leave_out,
    match_total,
)
from modelling_toolkit.models.tails import (
    Options as TailOptions,
)
from modelling_toolkit.models.tails import (
    cap_losses,
    describe_tails,
    learn_tails,
    predict_corrected,
    settle,
)
from modelling_toolkit.models.words import find_text

VALIDATION_FOLDS = 5
SPREAD_FOLDS = 5
LATEST_SHARE = 0.15
FEATURE_FOLDS = 5
_FEATURE_SEED_OFFSET = 3  # the splits, early stopping and CompareModels use 0 to 2
# Columns of ``terms`` that are in units of the target when effects add up instead of multiplying
_AMOUNTS = ("coefficient", "std_error", "glm_coefficient", "varies_from", "varies_to")


def FitModel(
    train: Dataset,
    engine: str = "xgboost",
    *,
    objective: str = "auto",
    tweedie_power: float = 1.5,
    params: dict[str, Any] | None = None,
    monotone: Mapping[str, str] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> Model:
    """Fit a model, or reload it if nothing has changed.

    With an exposure column, the model is for the target per unit of exposure, weighted by
    exposure. For claim severity, load the data with the total cost as the target and
    ``exposure="<claim count column>"``.

    Args:
        train: the training set from ``SplitData``.
        engine: "xgboost", "lightgbm", "catboost", "glm", "gam", "iblm", "ebm", "kumo",
            "tabicl", "tabfm", "tabm", "neural_network", "bayesian_network", "mean" for a model with
            no factors, or one of your own (docs/engines.md).
            Add " + features", as in "glm + features", to find features that improve it, and
            " + interactions" to find pairs of features that matter together, and " + spatial" to
            map what is left by latitude and longitude. " + tails" corrects the ends of features and
            the largest losses. " + tuning" searches for better settings.
            Join engines with "then", as in "glm then xgboost", for each to correct the ones before
            it, or with "and" to average them (docs/combining.md).
        objective: "poisson", "gamma", "tweedie", "gaussian" or "binary". The default is
            inferred from the target.
        tweedie_power: the variance power of a tweedie objective.
        params: which columns to use, with ``{"without": "Region"}`` or ``{"only": ["DrivAge"]}``,
            and settings passed to the library, over the defaults. "glm" takes ``link``: "log",
            "identity", "root" or a power, or "logit", "probit" or "cloglog" for a yes or no
            (docs/transforms.md). "glm" and "iblm" also take ``prior_sd``, and those and "gam" take
            ``knot_quantiles``. Most others average ``fits`` models, 5 by default. For boosting,
            ``n_estimators`` turns off early stopping and averaging. All take
            ``features``: "auto", or a list of features to add, such as ``["income / debt"]``, and
            ``interactions``: "auto", or a list of pairs of features. ``spatial`` is "auto",
            "thin plate", "kriging", or a dictionary (docs/spatial.md). ``tails`` is "auto",
            "features", "losses", "distribution", "spline", "factor", or a dictionary
            (docs/tails.md). ``tuning`` is "auto", a number of trials, or a dictionary
            (docs/tuning.md). See docs/models.md.
            For engines joined together, name the engine first, as in ``{"xgboost.max_depth": 3}``.
            "then" also takes ``limit``: 0.1 keeps predictions within 10% of the first model's. Or
            pass a function of corrected / first prediction: ``lambda r: min(max(r, 0.9), 1.1)``.
            "and" takes ``weights``: "auto", "equal" or a list.
        monotone: features whose effect may only go one way, such as ``{"BonusMalus":
            "increasing"}``. No row's prediction then falls when that feature rises and the others
            stay the same. "decreasing" is the opposite. It works with every engine
            (docs/monotone.md).
        seed: the default is ``settings.seed``.
        force: ignore the cache.
    """
    expect_dataset(train, "FitModel")
    engine, params = read_specification(engine, params)
    wrapper = find_engine(engine)
    if train.roles.target is None:
        raise ValueError("The data has no target. Pass target= to LoadData.")
    if train.stage == "holdout":
        raise ValueError("This is the holdout set. Fit on the training set.")
    if train.stage == "test":
        announce("Fitting on the test set, so it can no longer be used to compare this model.")
    params = with_directions(train, params, monotone)
    seed = settings.seed if seed is None else seed

    libraries = libraries_for(engine, params)

    def compute() -> tuple[pl.DataFrame, dict[str, Any], bytes]:
        terms, meta, state = fit_dataset(
            train, engine, objective, tweedie_power=tweedie_power, params=params, seed=seed
        )
        meta["record"] = describe_fit(train, params, seed, libraries)
        return terms, meta, state

    inputs = [train.fingerprint, engine, objective, tweedie_power, params, seed, wrapper.source]
    artefact = run_stage(
        "fit",
        inputs,
        compute,
        code=CODE,
        libraries=libraries,
        per_system=True,
        force=force,
    )
    model = Model.from_artefact(artefact)
    # Identical data shares one saved fit, whatever the file was called.
    model.meta["record"]["data"] = f"{train.name} ({train.stage})"
    announce(f"{'Reloaded from cache' if artefact.hit else 'Fitted'}: {model!r}")
    return model


def with_directions(train: Dataset, params: dict[str, Any], monotone: Any) -> dict[str, Any]:
    """Put ``monotone`` among the params, and stop now if a name or a direction is wrong."""
    if monotone is not None:
        if "monotone" in params:
            raise ValueError("Pass monotone by itself or in params, not both.")
        params = {**params, "monotone": monotone}
    check_directions(params, train.columns, choose_columns(train, params))
    return params


def describe_fit(
    train: Dataset, params: dict[str, Any], seed: int, libraries: tuple[str, ...]
) -> dict[str, Any]:
    """What a reader needs to repeat the fit, for ``Evaluation.save_record``."""
    used = choose_columns(train, params)
    dropped = {name: "not used in this model" for name in train.features if name not in used}
    names = ("modelling-toolkit", *dict.fromkeys((*LIBRARIES, *libraries)))
    return {
        "data_fingerprint": train.fingerprint,
        "data_notes": train.notes,
        "excluded": {name: item.reason for name, item in train.roles.excluded.items()} | dropped,
        "params": json.loads(json.dumps(params, default=str)),
        "seed": seed,
        "fitted_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            **{name: library_version(name) for name in names},
        },
    }


def usable_rows(data: Dataset) -> pl.DataFrame:
    """Rows with a target and, if there is an exposure column, a positive exposure."""
    frame = data.frame.filter(pl.col(data.roles.target).is_not_null())
    if data.roles.exposure is not None:
        frame = frame.filter(pl.col(data.roles.exposure) > 0)
    if frame.is_empty():
        raise ValueError("There are no rows with a target (and a positive exposure).")
    return frame


def rows_left_out(data: Dataset, used: pl.DataFrame) -> list[str]:
    """A note if ``usable_rows`` dropped any. After ``CleanData`` there are none to drop."""
    if not (lost := data.n_rows - used.height):
        return []
    why = "a target" if data.roles.exposure is None else "a target and a positive exposure"
    return [f"{lost:,} of {data.n_rows:,} rows were left out, because they do not have {why}."]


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
    notes += rows_left_out(train, frame)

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

    params = dict(params)
    objective = objective.with_link(params.pop("link", None))
    if objective.chosen_link is not None:
        others = ("interactions", "monotone", "spatial", "tails")
        if any(params.get(name) not in (None, False, {}) for name in others):
            raise ValueError(LINK_ALONE)
        if objective.per_unit and mean <= 0:
            raise ValueError("The average must be above 0 for this link.")
    columns = choose_columns(train, params)
    texts = find_text(train, frame, params) if params.get("features") else []
    directions = read_directions(params.get("monotone"))
    check_types(directions, frame)
    tuned = None
    if (search := params.pop("tuning", None)) not in (None, False):
        from modelling_toolkit.models.tuning import tune  # it fits models with this function

        tuned = tune(search, train, frame, engine, objective, params, rate, weight, seed)
        params = {**tuned.params, **params}
        notes.append(tuned.note)
    for name in (*COLUMN_CHOICES, *SHARED):
        params.pop(name, None)
    wanted = params.pop("features", [])
    over_map = params.pop("spatial", None)
    at_ends = params.pop("tails", None)
    encoding, extra = learn_encoding(frame, columns)
    scale = _scale(objective, rate, weight)
    task = Task(
        inputs=encode(frame, encoding)[0],
        encoding=encoding,
        target_name=target_name,
        target=rate / scale,
        # Counts keep their weights, whose size says how much is known. Others only need them
        # relative to one another.
        weight=weight if objective.name == "poisson" else weight / weight.mean(),
        objective=objective,
        validation=lambda fold=0: validation_rows(train, frame, seed, fold),
        params=params,
        seed=seed,
        monotone=directions,
    )
    added: list[Feature] = []
    if wanted:
        folds = partial(_feature_folds, train, frame, seed)
        added, wider = _add_features(wanted, engine, task, frame, columns, rate, folds, texts)
        check_parts(directions, {feature.name: feature.columns for feature in added})
        names = [feature.name for feature in added]
        encoding, extra = learn_encoding(wider, [*columns, *names])
        task = replace(task, encoding=encoding, inputs=encode(wider, encoding)[0])
        extra.append(f"Features added: {', '.join(names) or 'none, because none would help'}.")
    wrapper = find_engine(engine)
    folds = partial(_feature_folds, train, frame, seed)
    cap, options, uncapped = None, None, task
    if at_ends:
        options = TailOptions.read(at_ends, objective, encoding.numeric)
        if options.losses:
            cap, note = cap_losses(options, wrapper, task, rate * weight, folds)
            extra.append(note)
        if cap:
            task = replace(task, target=cap.target)
    surface, heights = None, pl.DataFrame()
    seen = task
    if over_map:
        surface, heights, note = add_surface(over_map, wrapper, task, folds)
        extra.append(note)
    if surface:
        inputs, others = leave_out(surface["columns"], task.inputs, encoding)
        seen = replace(task, inputs=inputs, encoding=others)
    fitted = wrapper.fit(seen)
    tails = distribution = None
    if options:
        cluster = None
        if train.roles.group is not None:
            cluster = frame[train.roles.group].rank("dense").fill_null(0).to_numpy().astype(int)
        tails, unseen, part, found = learn_tails(
            options, wrapper, seen, surface, task.inputs, cap, folds, cluster
        )
        extra += found
        if options.distribution:
            shown = (rate[part], unseen * scale, weight[part])
            with one_blas_thread():
                found, note = learn_distribution(
                    objective, *shown, folds(SPREAD_FOLDS)[part],
                    None if cluster is None else cluster[part],
                )  # fmt: skip
            usual = Distribution.usual(objective, *shown)
            distribution = {**found.to_dict(), "usual_size": usual.size}
            extra.append(note)
    # Slow engines are checked on a sample of the training rows.
    most = wrapper.checked_rows
    if most is not None and frame.height > most:
        rows = np.zeros(frame.height, dtype=bool)
        rows[np.random.default_rng(seed).choice(frame.height, most, replace=False)] = True
        task, uncapped = task.take(rows), uncapped.take(rows)
        rate, weight = rate[rows], weight[rows]
        extra = [*extra, f"Training figures come from a sample of {most:,} rows."]
    predict = partial(
        predict_corrected,
        engine=wrapper,
        state=fitted.state,
        inputs=task.inputs,
        encoding=encoding,
        objective=objective,
    )
    expected = predict(None, surface)
    if surface and objective.link != "log":
        surface = match_total(surface, task, expected)
        expected = predict(None, surface)
    if tails:
        tails = settle(tails, task, expected, task.inputs, uncapped.target)
        expected = predict(tails, surface)
        found = describe_tails(tails, task.inputs, weight, objective.link != "identity")
        heights = pl.concat([heights, found], how="diagonal")
    if directions:  # of the whole model, so after everything that is added to the engine
        extra += check(
            lambda rows: objective.link_of(predict(tails, surface, inputs=rows)),
            task.inputs, encoding, directions, seed=seed, slow=wrapper.checked_rows is not None,
        )  # fmt: skip
    expected = expected * scale
    # Make total expected equal total actual on the training data.
    balance = 1.0
    adds_up = objective.link == "log" or (objective.per_unit and objective.chosen_link)
    if adds_up and not wrapper.matches_total and mean > 0:
        balance = mean / float(np.average(expected, weights=weight))

    meta = {
        "engine": engine,
        "system": this_system(),
        "objective": objective.name,
        "power": objective.power,
        "link": objective.chosen_link,
        "target": target_name,
        "positive_class": positive,
        "exposure": exposure_name,
        "numeric": encoding.numeric,
        "categorical": encoding.categorical,
        "added": [feature.to_dict() for feature in added],
        "spatial": surface,
        "tails": tails,
        "distribution": distribution,
        "tuning": tuned.to_dict() if tuned else None,
        "monotone": words(directions),
        "scale": scale,
        "balance": balance,
        "mean": mean,
        "n_rows": frame.height,
        "info": fitted.info,
        "notes": [*notes, *extra, *fitted.notes],
        "open_decisions": train.open_decisions,
        "training_metrics": summarise(objective, rate, expected * balance, weight, mean),
    }
    terms = pl.concat([fitted.terms, heights], how="diagonal")
    if objective.link == "identity":  # a relativity needs no scale, but an amount does
        terms = terms.with_columns(pl.col(set(_AMOUNTS) & set(terms.columns)) * scale)
    return terms, meta, fitted.state


def choose_columns(data: Dataset, params: dict[str, Any]) -> list[str]:
    """The features to use, after ``only`` and ``without`` in ``params``."""
    chosen = {name: params.get(name) for name in COLUMN_CHOICES}
    only, without = (
        None if names is None else [names] if isinstance(names, str) else list(names)
        for names in chosen.values()
    )
    expect_columns([*(only or []), *(without or [])], data.columns)
    if only is not None and without is not None:
        raise ValueError("Pass only= or without=, not both.")
    if barred := [name for name in only or [] if name not in data.features]:
        raise ValueError(
            f"The model may not use {', '.join(barred)}, so only= cannot name it. Look at "
            "data.profile for the reason, and pass keep= to LoadData to allow it."
        )
    if only is not None:
        return [name for name in data.features if name in only]
    return [name for name in data.features if name not in (without or [])]


def _add_features(
    wanted: str | list[str],
    engine: str,
    task: Task,
    frame: pl.DataFrame,
    columns: list[str],
    rate: np.ndarray,
    folds: Callable[[int], np.ndarray],
    texts: list[str],
) -> tuple[list[Feature], pl.DataFrame]:
    """Find or read the features, learn them, and add them to the training rows."""
    usual = replace(task, objective=task.objective.with_link(None))
    if wanted == "auto":
        chosen = find_features(engine, usual, frame, rate, folds, texts)
    elif isinstance(wanted, str):
        raise ValueError(f"features must be 'auto' or a list of names, not {wanted!r}.")
    else:
        chosen = [parse(name, columns, texts) for name in dict.fromkeys(wanted)]
    learned = [feature.learn(frame, rate, task.weight, usual.objective) for feature in chosen]
    unseen = folds(FEATURE_FOLDS)
    values = [
        as_column(
            feature.name,
            feature.build_unseen(frame, rate, task.weight, unseen, usual.objective),
        )
        for feature in chosen
    ]
    return learned, frame.with_columns(values)


def _feature_folds(train: Dataset, frame: pl.DataFrame, seed: int, count: int) -> np.ndarray:
    """Folds for learning features from the target. A customer's rows, or repeats, stay together."""
    cuts = tuple(np.arange(1, count) / count)
    seed += _FEATURE_SEED_OFFSET
    if train.roles.group is not None:
        folds = by_group(frame[train.roles.group], cuts, seed).astype(int)
        if len(np.unique(folds)) == count:
            return folds
    return _at_random(train, frame, cuts, seed).astype(int)


def _at_random(
    train: Dataset, frame: pl.DataFrame, cuts: tuple[float, ...], seed: int
) -> np.ndarray:
    """Random parts that keep rows with the same features together, as ``SplitData`` does."""
    repeats = find_repeats(frame, [name for name in train.features if name in frame.columns])
    return at_random(frame.height, frame[train.roles.target], cuts, seed, repeats=repeats)


def _scale(objective: Objective, rate: np.ndarray, weight: np.ndarray) -> float:
    if objective.name in ("poisson", "binary"):
        return 1.0
    mean = np.average(rate, weights=weight)
    if objective.name == "gaussian":
        return float(np.sqrt(np.average((rate - mean) ** 2, weights=weight))) or 1.0
    return float(mean)


def validation_rows(train: Dataset, frame: pl.DataFrame, seed: int, fold: int = 0) -> np.ndarray:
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
    return _at_random(train, frame, cuts, seed) == fold
