"""Generalised linear models, fitted with glum.

Numeric features enter as piecewise-linear curves through a few quantile knots, flat beyond the
outer ones. This fits a curve over age, for example, without bands made by hand. It does not
continue a slope beyond the data.

A light ridge penalty pulls effects towards none when there is little data, which actuaries call
credibility. It equals a normal prior on every effect, with standard deviation ``prior_sd`` on the
link scale. Levels with little data move towards the average, and those with much data hardly
change.

Two-way interactions are fitted together with the main effects, as surfaces through the same knots.
See ``interactions.py`` for how they are found.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task, engine
from modelling_toolkit.models.interactions import (
    KNOT_QUANTILES,
    MISSING,
    Axis,
    Found,
    cells,
    describe,
    describe_search,
    direction_rules,
    divide,
    find_pairs,
    fit_surfaces,
    interaction_effect,
    make_axes,
    named_pairs,
    place_knots,
    separate,
    shares,
)
from modelling_toolkit.models.links import LINK_ALONE, make_link
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.models.ridge import Fitting, Rules, glum_settings

PRIOR_SD = 1.0


@engine("glm")
class Glm(Engine):
    suits = "A rating table you can explain"
    readable = True
    keeps_directions = True
    libraries = ("glum",)
    tunable = {"prior_sd": (0.03, 3.0)}
    own_interactions = True

    def settings(self) -> set[str]:
        return {"prior_sd", "knot_quantiles", "link", *glum_settings()}

    def fit(self, task: Task) -> Fitted:
        params = dict(task.params)
        quantiles = params.pop("knot_quantiles", KNOT_QUANTILES)
        prior_sd = params.pop("prior_sd", PRIOR_SD)
        wanted = params.pop("interactions", None)

        chosen = task.objective.chosen_link
        if "link" in params or (chosen is not None and (wanted or task.monotone)):
            raise ValueError(LINK_ALONE)
        blocks, owners, curves = _main_effects(task, quantiles)
        spread = prior_sd if chosen is None else prior_sd * _one_unit(task)
        fitting = Fitting(task, spread, params)
        places = {name: (owners.tolist().index(name), len(knots)) for name, knots in curves.items()}
        rules = direction_rules(task.monotone, places, [], len(owners))
        model = fitting.fit(blocks, rules=rules) if chosen is None else _fit_link(fitting, blocks)
        found: list[Found] = []
        notes, tables = [], []
        if wanted:
            axes = make_axes(task.encoding, curves)
            pairs = named_pairs(wanted, axes)
            found = _find(task, fitting, blocks, model, axes, pairs, rules)
            notes.append(describe_search(found, chosen=pairs is not None))
        if found:
            sides = [(axes[pair.first], axes[pair.second]) for pair in found]
            model, surfaces = fit_surfaces(fitting, blocks, sides, curves=places)
            tables = [(*pair, effects) for pair, effects in zip(sides, surfaces, strict=True)]
        main = model.coef_[: len(owners)].copy()
        for i, (first, second, effects) in enumerate(tables):
            # Each feature's own coefficients carry its average effect, so that a combination only
            # shows how it differs. Predictions are unchanged.
            ours, theirs, joint = separate(effects, shares(first, second, task))
            main[owners == first.feature] += first.spread(ours, _learned(first, task))
            main[owners == second.feature] += second.spread(theirs, _learned(second, task))
            tables[i] = first, second, joint
        effects = {name: main[owners == name] for name in dict.fromkeys(owners.tolist())}
        state, terms = _rebase(float(model.intercept_), effects, curves, task)
        if tables:
            state["interactions"] = [describe(*table) for table in tables]
            terms = pl.concat([terms, *(cells(*table, task) for table in tables)])
        if task.objective.link in ("log", "logit", "cloglog"):
            terms = terms.with_columns(relativity=pl.col("coefficient").exp())
        info = {
            "alpha": fitting.alpha(task.weight),
            "prior_sd": prior_sd, "iterations": int(model.n_iter_),
        }  # fmt: skip
        if wanted:
            info["interactions"] = [pair.as_row() for pair in found]
        return Fitted(json.dumps(state).encode(), terms, info, notes)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        return objective.inverse_link(linear_predictor(state, inputs))


def linear_predictor(state: bytes, inputs: Inputs) -> np.ndarray:
    """The GLM's prediction before the inverse link: the intercept plus every effect."""
    saved = json.loads(state)
    eta = np.full(inputs.n_rows, saved["intercept"])
    for name, curve in saved["numeric"].items():
        values = inputs.numeric[name]
        effect = np.interp(values, curve["knots"], curve["effects"])
        eta += np.where(np.isnan(values), curve["unknown"], effect)
    for name, effects in saved["categorical"].items():
        eta += np.array(effects)[inputs.codes[name]]  # -1 picks the last, "unknown"
    for pair in saved.get("interactions", []):
        eta += interaction_effect(pair, inputs)
    return eta


def _fit_link(fitting: Fitting, blocks: list):
    """Fit with a link other than the usual one, some of which cannot follow every target."""
    problem = ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # one that did not settle is refused below
        try:
            model = fitting.fit(blocks)
        except (np.linalg.LinAlgError, ValueError) as error:
            problem = str(error)
    if not problem and model.n_iter_ < model.max_iter and np.isfinite(model.coef_).all():
        return model
    raise FloatingPointError(
        f"The fit with link={fitting.task.objective.link!r} did not settle. That is usual for "
        "a link whose straight lines would take the average below zero. Try one nearer to log."
    )


def _one_unit(task: Task) -> float:
    """What 1 on the usual log or logit scale comes to on the chosen link's, at the average.

    It gives every link the same prior, whatever the size of its numbers.
    """
    mean = float(np.average(task.target, weights=task.weight))
    link = make_link(task.objective.link)
    change = mean * (1 - mean) if task.objective.name == "binary" else mean
    return change / float(link.slope(link.of(np.array(mean))))


def _main_effects(
    task: Task, quantiles: tuple[float, ...]
) -> tuple[list, np.ndarray, dict[str, list[float]]]:
    """Columns for each feature alone, the feature that owns each column, and the knots."""
    import tabmat

    blocks, owners, curves = [], [], {}
    for name, values in task.inputs.numeric.items():
        learned = task.encoding.numeric[name]
        curves[name] = knots = place_knots(values, quantiles)
        hats = _hats(np.where(np.isnan(values), learned["median"], values), knots)
        blocks.append(tabmat.DenseMatrix(np.asfortranarray(hats)))
        owners += [name] * len(knots)
        if learned["missing"]:
            flag = np.isnan(values).astype(float).reshape(-1, 1)
            blocks.append(tabmat.DenseMatrix(np.asfortranarray(flag)))
            owners.append(name)
    for name, codes in task.inputs.codes.items():
        learned = task.encoding.categorical[name]
        levels = [*learned["levels"], *([MISSING] if learned["missing"] else [])]
        index = np.where(codes < 0, len(levels) - 1, codes)
        blocks.append(tabmat.CategoricalMatrix(index, categories=np.arange(len(levels))))
        owners += [name] * len(levels)
    return blocks, np.array(owners), curves


def _find(
    task: Task,
    fitting: Fitting,
    blocks: list,
    main,
    axes: dict[str, Axis],
    pairs: list[tuple[str, str]] | None,
    rules: Rules | None,
) -> list[Found]:
    """Search for pairs, starting from main effects fitted without the rows being predicted.

    The rows are divided as for early stopping. With dates, only the latest rows are scored.
    """
    import tabmat

    folds, scored = divide(task)
    by_time = len(scored) == 1
    x = tabmat.SplitMatrix(blocks)
    start = np.append(main.intercept_, main.coef_)
    fitted = main.intercept_ + x.matvec(main.coef_)
    eta = fitted.copy()
    for fold in scored:
        held = folds == fold
        if held.all() or np.ptp(task.target[~held]) == 0:
            return []
        model = fitting.fit(blocks, held, start=start, rules=rules)
        rows = np.ones_like(held) if by_time else held
        eta[rows] = (model.intercept_ + x.matvec(model.coef_))[rows]
    return find_pairs(
        axes, task, eta, (fitted.min(), fitted.max()), folds, scored,
        pairs,
    )  # fmt: skip


def _learned(axis: Axis, task: Task) -> dict[str, Any]:
    return (task.encoding.categorical if axis.knots is None else task.encoding.numeric)[
        axis.feature
    ]


def _hats(values: np.ndarray, knots: list[float]) -> np.ndarray:
    """Linear B-splines: each column is 1 at its own knot and falls to 0 at the neighbours."""
    if len(knots) == 1:
        return np.ones((len(values), 1))
    position = np.interp(values, knots, np.arange(len(knots)))
    lower = np.minimum(position.astype(int), len(knots) - 2)
    share, rows = position - lower, np.arange(len(values))
    hats = np.zeros((len(values), len(knots)), order="F")
    hats[rows, lower] = 1 - share
    hats[rows, lower + 1] = share
    return hats


def _rebase(
    intercept: float,
    effects: dict[str, np.ndarray],
    curves: dict[str, list[float]],
    task: Task,
) -> tuple[dict, pl.DataFrame]:
    """Express effects relative to each feature's most common level. Predictions are unchanged."""
    weight = task.weight
    numeric, categorical, rows = {}, {}, []

    def record(name: str, levels: list[str], values: list[float], share: np.ndarray, base: int):
        for i, level in enumerate(levels):
            rows.append((name, level, float(share[i]), values[i], i == base))

    for name, knots in curves.items():
        values = task.inputs.numeric[name]
        learned = task.encoding.numeric[name]
        curve = effects[name][: len(knots)]
        known = ~np.isnan(values)
        nearest = np.abs(values[known, None] - np.array(knots)).argmin(axis=1)
        share = np.bincount(nearest, weights=weight[known], minlength=len(knots)) / weight.sum()
        base = int(share.argmax())
        shift = curve[base]
        intercept += float(shift)
        curve = curve - shift
        unknown = float(np.interp(learned["median"], knots, curve))
        unknown += float(effects[name][len(knots) :].sum())  # the missing flag, if there is one
        numeric[name] = {"knots": knots, "effects": curve.tolist(), "unknown": unknown}
        levels = [f"{knot:g}" for knot in knots]
        listed = curve.tolist()
        if learned["missing"]:
            levels, listed = [*levels, MISSING], [*listed, unknown]
            share = np.append(share, 1 - share.sum())
        record(name, levels, listed, share, base)

    for name, codes in task.inputs.codes.items():
        learned = task.encoding.categorical[name]
        levels = [*learned["levels"], *([MISSING] if learned["missing"] else [])]
        listed = effects[name]
        index = np.where(codes < 0, len(levels) - 1, codes)
        share = np.bincount(index, weights=weight, minlength=len(levels)) / weight.sum()
        shift = listed[0]
        intercept += float(shift)
        listed = listed - shift
        unknown = float(listed[-1] if learned["missing"] else listed @ share)
        categorical[name] = [*listed.tolist(), unknown]
        record(name, levels, listed.tolist(), share, 0)

    schema = ["feature", "level", "exposure_share", "coefficient", "is_base"]
    terms = pl.DataFrame(rows, schema=schema, orient="row")
    return {"intercept": intercept, "numeric": numeric, "categorical": categorical}, terms
