"""A Bayesian network that predicts the target.

Every column becomes a few levels, and the network is a set of tables: how common each level of a
feature is, given the target and at most a couple of other features. Bayes' rule turns these into
the chance of each target level for a new row.

By default each feature may depend on one other, and the best such tree is found from the data
(Friedman, Geiger and Goldszmidt, 1997). ``edges`` uses a network of your own instead.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.settings import announce
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task, engine
from modelling_toolkit.models.objectives import Objective

BINS = 10
TARGET_LEVELS = 5
MAX_LEVELS = 50  # the rarest levels of a category share the last one
MAX_PARENTS = 2  # for each feature, besides the target
PRIOR_ROWS = 20.0  # how many rows' worth of evidence it takes to move halfway from the prior
STRUCTURE_ROWS = 100_000
CONFIDENCE = np.linspace(0, 1.2, 25)


@engine("bayesian_network")
class BayesianNetwork(Engine):
    suits = "How features are connected"
    tunable = {"bins": (4, 20), "prior_rows": (2.0, 200.0)}

    def settings(self) -> set[str]:
        return {"bins", "prior_rows", "edges"}

    def fit(self, task: Task) -> Fitted:
        params = {"bins": BINS, "prior_rows": PRIOR_ROWS, **task.params}
        edges = params.pop("edges", None)
        grid = _grid(task, params["bins"])
        levels = _levels(task.inputs, grid)
        sizes = _sizes(grid)
        state, values = _target_levels(task)
        weight = task.weight / task.weight.mean()  # so that a table counts rows

        if edges is None:
            parents = _tree(levels, sizes, state, len(values), weight, task.seed)
        else:
            parents = _from_edges(edges, task.encoding.features, task.target_name)
        prior = params["prior_rows"]

        def tables(rows):
            shares = np.bincount(state[rows], weights=weight[rows], minlength=len(values))
            shares = (shares + 1e-9) / (shares + 1e-9).sum()
            found = {
                name: _table(
                    [levels[p][rows] for p in given], [sizes[p] for p in given],
                    levels[name][rows], sizes[name], state[rows], len(values), weight[rows], prior,
                )
                for name, given in parents.items()
            }  # fmt: skip
            return shares, found

        # Features carry overlapping information, so the network's chances are too extreme. Rows
        # left out of the fit show by how much.
        held_out = task.validation()
        shares, found = tables(~held_out)
        evidence = _evidence(found, parents, _select(levels, held_out))

        def loss(names, confidence: float = 1.0) -> float:
            total = confidence * sum((evidence[name] for name in names), np.zeros((1, 1)))
            expected = _expected(shares, total, values)
            return task.objective.deviance(task.target[held_out], expected, task.weight[held_out])

        if edges is None:
            parents = {name: parents[name] for name in _useful(list(parents), loss)}
        losses = [loss(parents, confidence) for confidence in CONFIDENCE]
        confidence = float(CONFIDENCE[int(np.argmin(losses))])

        shares, found = tables(np.ones(len(state), dtype=bool))
        saved = {
            "grid": grid,
            "parents": parents,
            "shares": shares.tolist(),
            "values": values.tolist(),
            "confidence": confidence,
            "tables": {name: table.tolist() for name, table in found.items()},
        }
        info = {
            "confidence": confidence,
            "validation_loss": float(min(losses)),
            "target_levels": len(values),
            "params": params,
        }
        terms = _terms(parents, levels, sizes, state, len(values), weight)
        return Fitted(json.dumps(saved).encode(), terms, info)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        saved = json.loads(state)
        tables = {name: np.array(table) for name, table in saved["tables"].items()}
        shares, values = np.array(saved["shares"]), np.array(saved["values"])
        found = _evidence(tables, saved["parents"], _levels(inputs, saved["grid"]))
        evidence = sum(found.values(), np.zeros((inputs.n_rows, len(values))))
        return _expected(shares, saved["confidence"] * evidence, values)


# --- Levels -------------------------------------------------------------------------------------


def _grid(task: Task, bins: int) -> dict[str, Any]:
    """Cut points for each number, and how many levels each category keeps."""
    grid: dict[str, Any] = {}
    for name, values in task.inputs.numeric.items():
        known = values[~np.isnan(values)]
        cuts = np.quantile(known, np.arange(1, bins) / bins, method="nearest") if len(known) else []
        # A cut at the lowest value would leave nothing below it
        grid[name] = [float(cut) for cut in np.unique(cuts) if cut > known.min()]
        if len(known) and not grid[name] and known.max() > known.min():
            grid[name] = [float(np.min(known[known > known.min()]))]
    for name, learned in task.encoding.categorical.items():
        grid[name] = min(len(learned["levels"]), MAX_LEVELS)
    return grid


def _sizes(grid: dict[str, Any]) -> dict[str, int]:
    """Levels of each feature, with one more for unknown."""
    return {name: (g if isinstance(g, int) else len(g) + 1) + 1 for name, g in grid.items()}


def _levels(inputs: Inputs, grid: dict[str, Any]) -> dict[str, np.ndarray]:
    """The level of each value. Gaps and unseen categories are the last level."""
    found = {}
    for name, values in inputs.numeric.items():
        cuts = grid[name]
        index = np.searchsorted(cuts, values, side="right")
        found[name] = np.where(np.isnan(values), len(cuts) + 1, index)
    for name, codes in inputs.codes.items():
        found[name] = np.where(codes < 0, grid[name], np.minimum(codes, grid[name] - 1))
    return found


def _target_levels(task: Task) -> tuple[np.ndarray, np.ndarray]:
    """The target as a few levels, and the average of each.

    Classes, and whether there was a claim, are two levels. Amounts and larger counts are split into
    equal shares, after a level for nothing at all.
    """
    y = task.target
    if task.objective.name == "binary" or (task.objective.name == "poisson" and np.median(y) == 0):
        state = (y > 0).astype(int)
    else:
        zero = (y == 0) & (task.objective.name in ("poisson", "tweedie"))
        cuts = np.unique(np.quantile(y[~zero], np.arange(1, TARGET_LEVELS) / TARGET_LEVELS))
        state = np.where(zero, 0, np.searchsorted(cuts, y, side="right") + 1)
    _, state = np.unique(state, return_inverse=True)
    totals = np.bincount(state, weights=task.weight)
    return state, np.bincount(state, weights=task.weight * y) / totals


# --- Structure ----------------------------------------------------------------------------------


def _information(a: np.ndarray, b: np.ndarray, sizes: tuple[int, int], weight) -> float:
    """Mutual information between two columns of levels."""
    joint = np.bincount(a * sizes[1] + b, weights=weight, minlength=sizes[0] * sizes[1])
    joint = joint.reshape(sizes) / weight.sum()
    apart = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
    some = joint > 0
    return float((joint[some] * np.log(joint[some] / apart[some])).sum())


def _tree(levels, sizes, state, states: int, weight, seed: int) -> dict[str, list[str]]:
    """The tree that keeps the most information between features, given the target."""
    if len(state) > STRUCTURE_ROWS:
        rows = np.random.default_rng(seed).choice(len(state), STRUCTURE_ROWS, replace=False)
        levels, state, weight = _select(levels, rows), state[rows], weight[rows]
    names = list(levels)
    alone = [_information(levels[name], state, (sizes[name], states), weight) for name in names]
    with_target = {name: levels[name] * states + state for name in names}
    # Start from the strongest feature and keep adding the one most tied to those already in.
    root = int(np.argmax(alone))
    parents: dict[str, list[str]] = {names[root]: []}
    best = {name: (-np.inf, "") for name in names if name != names[root]}
    newest = names[root]
    while best:
        for name in best:
            # I(a; b | target) = I(a; b and target) - I(a; target)
            tie = (
                _information(
                    levels[name], with_target[newest], (sizes[name], sizes[newest] * states), weight
                )
                - alone[names.index(name)]
            )
            # What chance alone would give, so that features with many levels are not favoured
            tie -= (sizes[name] - 1) * (sizes[newest] - 1) * states / (2 * len(state))
            best[name] = max(best[name], (tie, newest))
        newest = max(best, key=lambda name: best[name][0])
        tie, parent = best.pop(newest)
        parents[newest] = [parent] if tie > 0 else []
    return parents


def _useful(names: list[str], loss: Callable[[list[str]], float]) -> list[str]:
    """Add the feature that helps held-out rows most, until none does.

    Without this, features that repeat one another are counted again and again.
    """
    chosen: list[str] = []
    best = loss(chosen)
    while rest := [name for name in names if name not in chosen]:
        scores = [loss([*chosen, name]) for name in rest]
        if min(scores) >= best:
            break
        best = min(scores)
        chosen.append(rest[int(np.argmin(scores))])
    return chosen


def _from_edges(
    edges: Iterable[tuple[str, str]], features: list[str], target: str
) -> dict[str, list[str]]:
    """The features tied to the target, each with the features it depends on.

    An arrow into the target is used like one out of it, because a table for every combination of
    its causes would be mostly empty. What lies behind such a cause says nothing more about the
    target, so the cause depends only on other features tied to the target. Arrows to columns the
    model does not have, such as a date, are left out.
    """
    pairs = [(str(a), str(b)) for a, b in edges]
    if not any(target in pair for pair in pairs):
        announce(f"No edge touches {target}, so every row gets the average.")
    causes = {a for a, b in pairs if b == target}
    near = dict.fromkeys(a if b == target else b for a, b in pairs if target in (a, b))

    def depends_on(name: str) -> list[str]:
        given = [a for a, b in pairs if b == name and a in features]
        return [a for a in given if name not in causes or a in near][:MAX_PARENTS]

    return {name: depends_on(name) for name in near if name in features}


# --- Tables -------------------------------------------------------------------------------------


def _table(given, given_sizes, child, size, state, states: int, weight, prior: float):
    """Chance of each level of a feature, given the target level and the feature's parents.

    The axes are the parents in reverse, then the target, then the feature. Thin rows of the table
    move towards the same row without the last parent, and that towards the feature alone.
    """
    cell, cells = child, size
    counts = np.bincount(cell, weights=weight, minlength=cells)
    chance = (counts + 1 / size) / (counts.sum() + 1)
    for column, levels in ((state, states), *zip(given, given_sizes, strict=True)):
        cell, cells = column * cells + cell, levels * cells
        counts = np.bincount(cell, weights=weight, minlength=cells).reshape(levels, *chance.shape)
        chance = (counts + prior * chance) / (counts.sum(-1, keepdims=True) + prior)
    return chance


def _evidence(tables, parents, levels) -> dict[str, np.ndarray]:
    """For each feature, the log chance of each row's level under each target level."""
    found = {}
    for name, table in tables.items():
        given = [levels[parent] for parent in reversed(parents[name])]
        # Move the target axis last: parents, feature, target
        found[name] = np.log(np.moveaxis(table, -2, -1))[(*given, levels[name])]
    return found


def _expected(shares: np.ndarray, evidence: np.ndarray, values: np.ndarray) -> np.ndarray:
    score = np.log(shares) + evidence
    score = np.exp(score - score.max(axis=1, keepdims=True))
    return score @ values / score.sum(axis=1)


def _select(levels: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    return {name: values[rows] for name, values in levels.items()}


def _terms(parents, levels, sizes, state, states: int, weight) -> pl.DataFrame:
    """The network, and how much each feature alone says about the target."""
    strength = [_information(levels[n], state, (sizes[n], states), weight) for n in parents]
    return pl.DataFrame(
        {
            "feature": list(parents),
            "depends_on": [", ".join(given) for given in parents.values()],
            "importance": np.array(strength) / (sum(strength) or 1.0),
        },
        schema={"feature": pl.String, "depends_on": pl.String, "importance": pl.Float64},
    ).sort("importance", descending=True)
