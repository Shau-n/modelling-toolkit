"""FitQuantiles: predict chosen quantiles of an amount, such as the 90th percentile of a claim.

By default, each quantile has its own XGBoost model of the pinball loss, which averages several fits
as usual. With "kumo" or "tabicl", one pretrained network gives them all.

Amounts are fitted as logs: a quantile of the logs is the log of the quantile, so nothing needs
correcting afterwards, and a few very large claims cannot dominate the fit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import run_stage, this_system
from modelling_toolkit.core.checks import as_frame, did_you_mean, expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.models.boosting import join_states, separate_states
from modelling_toolkit.models.encoding import encode, learn_encoding
from modelling_toolkit.models.engines import (
    COLUMN_CHOICES,
    EXTRAS,
    SHARED,
    Task,
    check_installed,
    check_settings,
    find_engine,
)
from modelling_toolkit.models.fit import (
    choose_columns,
    rows_left_out,
    usable_rows,
    validation_rows,
    with_directions,
)
from modelling_toolkit.models.model import CODE, Model
from modelling_toolkit.models.monotone import check, check_types, read_directions, words
from modelling_toolkit.models.objectives import Objective

PRETRAINED = ("kumo", "tabicl")
ENGINES = ("xgboost", *PRETRAINED)
MAX_DEPTH = 4
# A leaf holds about this many rows beyond the quantile, so that a few large claims cannot set it
_BEYOND_IN_LEAF = 10
_SMALLEST_LEAF = 20
_LARGEST_LEAF_SHARE = 0.05
_FEW_BEYOND = 50


def FitQuantiles(
    train: Dataset,
    levels: float | Sequence[float] = (0.5, 0.75, 0.9, 0.95),
    *,
    engine: str = "xgboost",
    params: dict[str, Any] | None = None,
    monotone: Mapping[str, str] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> QuantileModel:
    """Fit a model for each quantile of an amount, or reload them if nothing has changed.

    Check the result with ``EvaluateModel(quantiles, test)``.

    A quantile of a total does not grow in line with exposure, as a mean does. So if there is an
    exposure column it is used as a feature, and predictions are for the row's own total.

    Args:
        train: the training set from ``SplitData``, usually with one row for each claim.
        levels: the quantiles, between 0 and 1. 0.9 is the amount that 90% of claims fall below.
        engine: "xgboost", "kumo" or "tabicl". "kumo" is often better when the features tell a lot
            about the amount (docs/quantiles.md).
        params: the engine's settings, over the defaults. For XGBoost, ``{"fits": 1}`` is about 5
            times faster. It can also choose columns, with ``only`` or ``without`` as in
            ``FitModel``.
        monotone: features that may only move every quantile one way, as in ``FitModel``. Only for
            XGBoost.
        seed: the default is ``settings.seed``.
        force: ignore the cache.
    """
    expect_dataset(train, "FitQuantiles")
    levels = [levels] if isinstance(levels, (int, float)) else levels
    levels = sorted({float(level) for level in levels})
    if not levels or not all(0 < level < 1 for level in levels):
        raise ValueError(
            "levels must be numbers between 0 and 1, such as [0.5, 0.9]. "
            "The 90th percentile is 0.9."
        )
    if engine not in ENGINES:
        hint = did_you_mean(engine, ENGINES)
        raise ValueError(f"FitQuantiles works with {', '.join(ENGINES)}, not {engine!r}.{hint}")
    params = dict(params or {})
    if unsupported := {*EXTRAS, "objective", "quantile_alpha"} & set(params):
        raise ValueError(f"FitQuantiles does not take {', '.join(sorted(unsupported))} in params.")
    check_installed(engine, params)
    check_settings(engine, params)
    if train.roles.target is None:
        raise ValueError("The data has no target. Pass target= to LoadData.")
    if train.stage == "holdout":
        raise ValueError("This is the holdout set. Fit on the training set.")
    if train.stage == "test":
        announce("Fitting on the test set, so it can no longer be used to check this model.")
    seed = settings.seed if seed is None else seed
    params = with_directions(train, params, monotone)
    if engine in PRETRAINED and read_directions(params.get("monotone")):
        raise ValueError(f"Quantiles from {engine} cannot keep to monotone. Use engine='xgboost'.")

    artefact = run_stage(
        "quantiles",
        [train.fingerprint, levels, engine, params, seed],
        lambda: _fit(train, levels, engine, params, seed),
        code=CODE,
        libraries=find_engine(engine).depends_on,
        per_system=True,
        force=force,
    )
    model = QuantileModel.from_artefact(artefact)
    announce(f"{'Reloaded from cache' if artefact.hit else 'Fitted'}: {model!r}")
    return model


class QuantileModel(Model):
    """Fitted quantiles. ``terms`` has the importance of each feature to each quantile."""

    @property
    def levels(self) -> dict[str, float]:
        """The name of each column of predictions, such as "q90", and its level."""
        return {level_name(level): level for level in self.meta["levels"]}

    def predict(self, data: Dataset | pl.DataFrame | Any) -> pl.DataFrame:
        """One column for each quantile and one row for each row of a Dataset or raw frame.

        They never cross: a higher quantile is never below a lower one.
        """
        if isinstance(data, Dataset):
            data = data.frame
        found, notes = self.score(as_frame(data))
        for note in notes:
            announce(f"Scoring: {note}")
        return found

    def score(self, frame: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
        """``predict`` for a table. Returns the notes, not announcing them."""
        inputs, notes = encode(frame, self.encoding)
        engine, objective = find_engine(self.engine), Objective.named("gaussian")
        if self.engine in PRETRAINED:
            levels = self.meta["levels"]
            found = engine.predict_quantiles(self._state, inputs, self.encoding, levels)
        else:
            found = np.column_stack([
                engine.predict(state, inputs, self.encoding, objective)
                for state in separate_states(self._state)
            ])  # fmt: skip
        # Each quantile is fitted by itself, so two that are close can come out in the wrong order.
        amounts = _to_amounts(np.sort(found, axis=1), self.meta["scale"])
        amounts = np.maximum(amounts, self.meta["lowest"])
        return pl.DataFrame(amounts, schema=list(self.levels)), notes

    def __repr__(self) -> str:
        meta = self.meta
        lines = [
            f"Quantiles of {self.target}: {', '.join(self.levels)}, {len(self.features)} features, "
            f"{meta['n_rows']:,} rows"
        ]
        return "\n".join([*lines, *(f"  note: {note}" for note in meta["notes"])])


def level_name(level: float) -> str:
    return f"q{100 * level:.10g}"


def pinball_loss(actual: np.ndarray, quantile: np.ndarray, level: float) -> np.ndarray:
    """The loss of each row, whose average is lowest at the true quantile."""
    gap = actual - quantile
    return np.maximum(level * gap, (level - 1) * gap)


def _fit(
    train: Dataset, levels: list[float], engine: str, params: dict[str, Any], seed: int
) -> tuple[pl.DataFrame, dict[str, Any], bytes]:
    target_name, exposure = train.roles.target, train.roles.exposure
    frame = usable_rows(train)
    if not frame[target_name].dtype.is_numeric() or frame[target_name].n_unique() < 3:
        raise ValueError(f"{target_name} is not an amount, so it has no useful quantiles.")
    target = frame[target_name].cast(pl.Float64).to_numpy()
    notes, features = rows_left_out(train, frame), choose_columns(train, params)
    if exposure is not None:
        features.append(exposure)
        notes.append(f"{exposure} is used as a feature, because quantiles do not scale with it.")
    for level in levels:
        beyond = min(level, 1 - level) * len(target)
        if beyond < _FEW_BEYOND:
            side = "above" if level > 0.5 else "below"
            notes.append(
                f"Only about {beyond:.0f} training rows are {side} {level_name(level)}, so it is a "
                "rough estimate."
            )

    directions = read_directions(params.get("monotone"))
    check_types(directions, frame)
    params = {
        name: value for name, value in params.items() if name not in (*COLUMN_CHOICES, *SHARED)
    }
    encoding, extra = learn_encoding(frame, features)
    inputs = encode(frame, encoding)[0]
    # Logs need positive amounts. For others, a curve that is close to a log for large amounts.
    scale = None if target.min() > 0 else float(np.abs(target).mean())
    values = np.log(target) if scale is None else np.arcsinh(target / scale)
    task = Task(
        inputs=inputs, encoding=encoding, target_name=target_name, target=values,
        weight=np.ones(frame.height), objective=Objective.named("gaussian"),
        validation=lambda fold=0: validation_rows(train, frame, seed, fold),
        params=params, seed=seed, monotone=directions,
    )  # fmt: skip
    wrapper, info = find_engine(engine), {}
    if engine in PRETRAINED:
        state, tables = wrapper.fit_quantiles(task, levels)
    else:
        states, tables = [], []
        for level in levels:
            own = {
                "objective": "reg:quantileerror", "quantile_alpha": level,
                "base_score": float(np.quantile(values, level)),
                "max_depth": MAX_DEPTH, "min_child_weight": _smallest_leaf(level, frame.height),
            }  # fmt: skip
            fitted = wrapper.fit(replace(task, params={**own, **params}))
            extra += check(
                partial(
                    wrapper.predict, fitted.state, encoding=encoding, objective=task.objective
                ),
                inputs, encoding, directions, seed=seed, slow=False,
            )  # fmt: skip
            states.append(fitted.state)
            tables.append(fitted.terms)
            info[level_name(level)] = fitted.info
        state = join_states(states)
    tables = [
        table.rename({"importance": level_name(level)})
        for table, level in zip(tables, levels, strict=True)
    ]

    terms = tables[0]
    for table in tables[1:]:
        terms = terms.join(table, on="feature", maintain_order="left")
    meta = {
        "engine": engine,
        "system": this_system(),
        "objective": "quantile",
        "power": None,
        "levels": levels,
        "target": target_name,
        "positive_class": None,
        "exposure": exposure,
        "numeric": encoding.numeric,
        "categorical": encoding.categorical,
        "monotone": words(directions),
        "scale": scale,
        "lowest": float(target.min()),
        "overall": np.quantile(target, levels).tolist(),
        "n_rows": frame.height,
        "info": info,
        "notes": [*notes, *extra],
        "open_decisions": train.open_decisions,
        "training_metrics": {},
    }
    return terms, meta, state


def _smallest_leaf(level: float, rows: int) -> float:
    wanted = max(_SMALLEST_LEAF, _BEYOND_IN_LEAF / min(level, 1 - level))
    return min(wanted, max(1.0, _LARGEST_LEAF_SHARE * rows))


def _to_amounts(values: np.ndarray, scale: float | None) -> np.ndarray:
    return np.exp(values) if scale is None else np.sinh(values) * scale
