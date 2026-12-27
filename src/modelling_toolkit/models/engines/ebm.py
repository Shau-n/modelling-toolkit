"""Explainable boosting machine, fitted with InterpretML.

It is an additive model like a GLM: one curve for each feature, plus the pairs of features that
interact most. The curves are found by boosting, so nothing has to be banded or chosen by hand, and
the prediction is still a product of factors that can be read, plotted and filed.
"""

from __future__ import annotations

import json
import warnings
from itertools import combinations
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task, arguments_of, engine, require
from modelling_toolkit.models.interactions import named_pairs
from modelling_toolkit.models.monotone import held, pool
from modelling_toolkit.models.objectives import Objective

FITS = 5
MISSING = "(missing)"
INTERACTIONS = "1x"  # as many pairs as there are features


@engine("ebm")
class Ebm(Engine):
    suits = "Accurate curves you can read"
    readable = True
    keeps_directions = True
    libraries = ("interpret-core",)
    extra = "boosting"
    own_interactions = True
    quick = {"fits": 1}
    tunable = {
        "learning_rate": (0.004, 0.06),
        "max_leaves": (2, 4),
        "min_samples_leaf": (2, 50),
        "smoothing_rounds": (25, 1000),
    }

    def settings(self) -> set[str]:
        glassbox = require("interpret.glassbox")
        return {"fits", *arguments_of(glassbox.ExplainableBoostingRegressor.__init__)}

    def fit(self, task: Task) -> Fitted:
        glassbox = require("interpret.glassbox")
        params = dict(task.params)
        fits = params.pop("fits", FITS)
        names = task.encoding.features
        pairs = _pairs(params.pop("interactions", "auto"), names)
        ways = held(task)
        for pair in pairs if isinstance(pairs, list) else []:
            if both := [names[i] for i in pair if names[i] in ways]:
                raise ValueError(
                    f"EBM cannot hold {both[0]} to one direction inside an interaction. Leave that "
                    'pair out, or use another engine, such as "glm" or "gam".'
                )
        settings = {
            "feature_names": names,
            "feature_types": ["continuous"] * len(task.encoding.numeric)
            + ["nominal"] * len(task.encoding.categorical),
            "outer_bags": fits,
            "random_state": task.seed,
            "interactions": pairs,
            **params,
        }
        if ways:
            # A surface could turn the effect of a held feature around
            settings["exclude"] = [
                *settings.get("exclude", ()),
                *(pair for pair in combinations(range(len(names)), 2)
                  if any(names[i] in ways for i in pair)),
            ]  # fmt: skip
        kind = "Classifier" if task.objective.name == "binary" else "Regressor"
        if kind == "Regressor":
            settings.setdefault("objective", _loss(task.objective))
        model = getattr(glassbox, f"ExplainableBoosting{kind}")(**settings)
        target = task.target.astype(int) if kind == "Classifier" else task.target
        with warnings.catch_warnings():  # that its own charts, unused here, do not show gaps
            warnings.simplefilter("ignore", UserWarning)
            model.fit(
                _array(task.inputs), target, sample_weight=task.weight, bags=_bags(task, fits)
            )
        state = _state(model, len(task.encoding.numeric))
        for term in state["terms"]:
            way = ways.get(names[term["features"][0]])
            if way:  # then it is alone in its term
                # Correcting the curve afterwards did better than the library's own constraint, and
                # is what its authors advise. Position 0 is for gaps, and the last for unknown ones.
                scores, weights = np.array(term["scores"]), np.array(term["weights"])
                scores[1:-1] = way * pool(way * scores[1:-1], weights[1:-1] + 1e-9)
                term["scores"] = scores.tolist()
        kept = [term["features"] for term in state["terms"] if len(term["features"]) > 1]
        info = {
            "pairs": len(kept),
            "interactions": [{"first": names[a], "second": names[b]} for a, b in kept],
            "fits": fits,
            "params": {"interactions": pairs, **params},
        }
        return Fitted(json.dumps(state).encode(), _terms(state, task), info)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        saved = json.loads(state)
        eta = np.full(inputs.n_rows, saved["intercept"])
        columns = [*inputs.numeric.values(), *inputs.codes.values()]
        for term in saved["terms"]:
            eta += _scores(term, columns)
        return objective.inverse_link(eta)


def _pairs(wanted: Any, features: list[str]) -> Any:
    """The library's own setting for pairs, which knows features by position and not by name."""
    if wanted is None or wanted == "auto":
        return INTERACTIONS
    if wanted is False:
        return 0
    if isinstance(wanted, (str, int, float)) and wanted is not True:
        return wanted
    named = named_pairs(wanted, dict.fromkeys(features))
    return [(features.index(first), features.index(second)) for first, second in named]


def _loss(objective: Objective) -> str:
    if objective.name == "gaussian":
        return "rmse"
    if objective.name == "tweedie":
        return f"tweedie_deviance:variance_power={objective.power}"
    return f"{objective.name}_deviance"


def _array(inputs: Inputs) -> np.ndarray:
    codes = [np.where(values < 0, np.nan, values) for values in inputs.codes.values()]
    return np.column_stack([*inputs.numeric.values(), *codes]).astype(float)


def _bags(task: Task, fits: int) -> np.ndarray:
    """Rows to train on (1) and to stop on (-1), one column for each fit.

    With dates, every fit would stop on the same latest rows and none would learn from them, so a
    random fifth is used instead.
    """
    held_out = [task.validation(fold) for fold in range(fits)]
    if fits > 1 and (held_out[0] == held_out[1]).all():
        fold = np.random.default_rng(task.seed).integers(5, size=len(task.target))
        held_out = [fold == i % 5 for i in range(fits)]
    return np.where(np.column_stack(held_out), -1, 1).astype(np.int8)


def _state(model: Any, numeric: int) -> dict[str, Any]:
    """The fitted scores as plain numbers. Position 0 is for gaps and unknown levels."""
    terms = []
    for features, scores, weights in zip(
        model.term_features_, model.term_scores_, model.bin_weights_, strict=True
    ):
        axes = []
        for feature in features:
            bins = model.bins_[feature][min(len(model.bins_[feature]), len(features)) - 1]
            if feature < numeric:
                axes.append({"cuts": bins.tolist()})
            else:
                axes.append({"bins": {str(int(float(k))): int(v) for k, v in bins.items()}})
        terms.append(
            {
                "features": list(features),
                "axes": axes,
                "scores": scores.tolist(),
                "weights": weights.tolist(),
            }
        )
    return {"intercept": float(np.ravel(model.intercept_)[0]), "terms": terms}


def _scores(term: dict[str, Any], columns: list[np.ndarray]) -> np.ndarray:
    index = []
    for feature, axis in zip(term["features"], term["axes"], strict=True):
        values = columns[feature]
        if "cuts" in axis:
            found = np.searchsorted(axis["cuts"], values, side="right") + 1
            index.append(np.where(np.isnan(values), 0, found))
        else:
            bins = {int(level): position for level, position in axis["bins"].items()}
            lookup = np.zeros(max([values.max(initial=0), *bins]) + 2, dtype=int)
            lookup[list(bins)] = list(bins.values())
            index.append(lookup[values])  # -1 reads the last entry, which is 0
    return np.array(term["scores"])[tuple(index)]


def _terms(state: dict[str, Any], task: Task) -> pl.DataFrame:
    """Each curve, relative to the average, and the strength of each term.

    A pair of features has one row for its strength. Its effect is a surface, not a list.
    """
    names, rows = task.encoding.features, []
    total = task.weight.sum()
    strength = []
    for term in state["terms"]:
        scores, weights = np.array(term["scores"]), np.array(term["weights"])
        strength.append(float((np.abs(scores) * weights).sum() / weights.sum()))
    for term, importance in zip(state["terms"], strength, strict=True):
        name = " & ".join(names[feature] for feature in term["features"])
        importance /= sum(strength) or 1.0
        if len(term["features"]) > 1:
            rows.append((name, None, None, None, importance))
            continue
        (axis,) = term["axes"]
        if "cuts" in axis:
            learned = task.encoding.numeric[name]
            edges = [f"{edge:g}" for edge in (learned["low"], *axis["cuts"], learned["high"])]
            levels = {i + 1: f"{edges[i]} to {edges[i + 1]}" for i in range(len(edges) - 1)}
        else:
            known = task.encoding.categorical[name]["levels"]
            levels = {position: known[int(code)] for code, position in axis["bins"].items()}
        for position, level in {**levels, 0: MISSING}.items():
            share = term["weights"][position] / total
            if position or share:
                rows.append((name, level, share, term["scores"][position], importance))
    schema = {
        "feature": pl.String, "level": pl.String, "exposure_share": pl.Float64,
        "coefficient": pl.Float64, "importance": pl.Float64,
    }  # fmt: skip
    table = pl.DataFrame(rows, schema=schema, orient="row")
    if task.objective.link != "identity":
        table = table.with_columns(relativity=pl.col("coefficient").exp())
    return table.sort("importance", descending=True, maintain_order=True)
