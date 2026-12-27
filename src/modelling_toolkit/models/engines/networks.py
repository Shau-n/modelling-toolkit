"""Neural networks, fitted with PyTorch on the same deviance that ranks every other model.

``neural_network`` is a plain feed-forward network. ``tabm`` is TabM (Gorishniy et al., ICLR 2025):
16 networks that share most of their weights, trained together and averaged.

Both see numbers as piecewise-linear curves through quantiles, flat beyond the training range, and
categories as one column for each level. Training stops when held-out rows stop improving.

A feature that is held to one direction (``monotone``) does not go into the network. Instead, the
network says how far the prediction moves over each of a few stretches of that feature, as numbers
that cannot be negative. The direction then holds by construction, and the size of each step can
still depend on every other feature that is not held.
"""

from __future__ import annotations

import io
import json
import warnings
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.boosting import Boosting, importance_table
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Fitted, Task, engine, require
from modelling_toolkit.models.monotone import held
from modelling_toolkit.models.objectives import Objective

KNOTS = 49
HELD_KNOTS = 13  # of a feature that is held to one direction
_FIRST_STEP = -3.0  # where such steps start, before softplus: close to none
MAX_EPOCHS = 200
PATIENCE = 10
IMPORTANCE_ROWS = 20_000
_SCORING_ROWS = 8192
SHAPE = ("n_blocks", "d_block", "dropout", "k", "arch_type")
DEFAULTS = {
    "n_blocks": 2,
    "d_block": 256,
    "dropout": 0.0,
    "d_embedding": 16,
    "learning_rate": 2e-3,
    "weight_decay": 3e-4,
}


class Network(Boosting):
    """Trains one network for each fit. ``Boosting`` averages them."""

    libraries = ("torch", "tabm")
    extra = "neural"
    rounds = "epochs"
    keeps_directions = True
    tunable = {
        "n_blocks": (1, 4),
        "d_block": (64, 512),
        "dropout": (0.0, 0.5),
        "learning_rate": (3e-4, 1e-2),
        "weight_decay": (1e-5, 1e-1),
    }
    shape: dict[str, Any]

    def library_settings(self) -> set[str]:
        return {*DEFAULTS, *SHAPE, "batch_size"}

    def fit_once(self, task: Task) -> Fitted:
        torch = require("torch", "neural")
        params = {**DEFAULTS, **self.shape, "batch_size": _batch_size(task), **task.params}
        epochs = params.pop("epochs", None)
        design = _design(task)
        columns = _columns(task.inputs, design)
        everything = np.arange(len(task.target))
        held_out = task.validation()
        info: dict[str, Any] = {}

        def train(rows, epochs, check=None):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(task.seed)
                return _train(torch, task, design, params, columns, rows, epochs, check)

        if epochs is None:
            checked = np.flatnonzero(held_out)
            network, epochs, loss = train(np.flatnonzero(~held_out), MAX_EPOCHS, checked)
            info["validation_loss"] = loss
            # Averaged fits leave out different rows, so together they use all the data. With dates
            # they all leave out the latest rows, which matter most, so fit again with those.
            if (task.validation(0) == task.validation(1)).all():
                network, *_ = train(everything, epochs)
        else:
            network, *_ = train(everything, epochs)

        _match_total(torch, network, task, columns)
        importance = _importance(torch, network, task, design, columns, np.flatnonzero(held_out))
        header = {"design": design, "params": params}
        state = io.BytesIO()
        weights = {name: value.numpy() for name, value in network.state_dict().items()}
        np.savez(state, header=np.array(json.dumps(header)), **weights)
        info = {"epochs": epochs, **info, "params": params}
        return Fitted(state.getvalue(), importance, info)

    def predict_once(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        torch = require("torch", "neural")
        with np.load(io.BytesIO(state), allow_pickle=False) as saved:
            header = json.loads(str(saved["header"]))
            weights = {name: torch.from_numpy(saved[name]) for name in saved if name != "header"}
        network = _build(torch, header["design"], header["params"])
        network.load_state_dict(weights)
        return _predict(torch, network, _columns(inputs, header["design"]), objective)


@engine("neural_network")
class NeuralNetwork(Network):
    suits = "A second opinion, not trees"
    shape = {"arch_type": "tabm-packed", "k": 1}


@engine("tabm")
class TabM(Network):
    suits = "A second opinion, not trees"
    # Half the members and a quarter of the width of the paper's default, to suit a computer without
    # a graphics card.
    shape = {"arch_type": "tabm", "k": 16, "d_block": 128}
    tunable = {**Network.tunable, "d_block": (64, 256)}


def _batch_size(task: Task) -> int:
    """About 100 steps an epoch, within limits that suit small data and memory."""
    return int(np.clip(len(task.target) // 100, 128, 2048))


def _design(task: Task) -> dict[str, Any]:
    """Quantile knots for each number, and the number of levels of each category."""
    knots, flags, ways = {}, [], held(task)
    for name, values in task.inputs.numeric.items():
        known = values[~np.isnan(values)]
        if len(known):
            count = HELD_KNOTS if name in ways else KNOTS
            found = np.unique(np.quantile(known, np.linspace(0, 1, count), method="nearest"))
        if not len(known) or len(found) < 2:
            found = np.array([0.0, 1.0])
        knots[name] = found.tolist()
        if task.encoding.numeric[name]["missing"]:
            flags.append(name)
    missing = {name: learned["missing"] for name, learned in task.encoding.categorical.items()}
    levels = {
        name: len(learned["levels"]) + learned["missing"]
        for name, learned in task.encoding.categorical.items()
    }
    medians = {name: learned["median"] for name, learned in task.encoding.numeric.items()}
    bias = float(np.average(task.target, weights=task.weight))
    if task.objective.link == "log":
        bias = float(np.log(bias))
    elif task.objective.link == "logit":
        bias = float(np.log(bias / (1 - bias)))
    return {
        "knots": knots, "medians": medians, "flags": flags,
        "levels": levels, "missing": missing, "bias": bias, "held": ways,
    }  # fmt: skip


def _steps(design: dict[str, Any]) -> dict[str, int]:
    """The features held to one direction, and the number of steps in each."""
    return {name: len(design["knots"][name]) - 1 for name in design.get("held", {})}


def _columns(inputs: Inputs, design: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Numbers as positions between their knots from -1 to 1, and categories as level numbers.

    A held feature comes last, with a column for how much of each of its steps is behind it.
    """
    numeric, steps, ways = [], [], design.get("held", {})
    for name, values in inputs.numeric.items():
        knots = design["knots"][name]
        known = np.where(np.isnan(values), design["medians"][name], values)
        if name in ways:
            passed = np.interp(known, knots, np.arange(len(knots)))[:, None]
            steps.append(ways[name] * np.clip(passed - np.arange(len(knots) - 1), 0, 1))
        else:
            numeric.append(np.interp(known, knots, np.linspace(-1, 1, len(knots))))
    numeric += [np.where(np.isnan(inputs.numeric[name]), 1.0, -1.0) for name in design["flags"]]
    codes = []
    for name, values in inputs.codes.items():
        # Gaps are the last level if there were any in training. If not, a gap or a new level is
        # treated as the most common one, which is the first.
        unknown = design["levels"][name] - 1 if design["missing"][name] else 0
        codes.append(np.where(values < 0, unknown, values))
    empty = np.empty((inputs.n_rows, 0))
    return (
        # TabM needs at least one number
        np.column_stack([*(numeric or [np.zeros(inputs.n_rows)]), *steps]).astype(np.float32),
        np.column_stack([empty, *codes]).astype(np.int64),
    )


def _build(torch, design: dict[str, Any], params: dict[str, Any]):
    tabm = require("tabm", "neural")
    import rtdl_num_embeddings as embeddings

    steps = _steps(design)
    sizes = [len(knots) for name, knots in design["knots"].items() if name not in steps]
    sizes += [2 for _ in design["flags"]]
    bins = [torch.linspace(-1, 1, size) for size in sizes or [2]]
    with warnings.catch_warnings():  # about yes/no columns, which need only one bin
        warnings.simplefilter("ignore")
        curves = embeddings.PiecewiseLinearEmbeddings(
            bins, params["d_embedding"], activation=False, version="B"
        )
    network = tabm.TabM.make(
        n_num_features=len(bins), cat_cardinalities=list(design["levels"].values()),
        d_out=1 + sum(steps.values()), num_embeddings=curves,
        **{name: params[name] for name in SHAPE},
    )  # fmt: skip
    network.steps = sum(steps.values())
    return network


def _train(torch, task: Task, design, params, columns, rows, epochs, check):
    """Returns the network, its number of epochs, and its loss on the rows to ``check``."""
    network = _build(torch, design, params)
    with torch.no_grad():
        network.output.weight.zero_()
        network.output.bias.fill_(_FIRST_STEP)
        network.output.bias[..., 0] = design["bias"]  # start from the average
    decayed = [value for value in network.parameters() if value.ndim > 1]
    others = [value for value in network.parameters() if value.ndim <= 1]
    optimiser = torch.optim.AdamW(
        [{"params": decayed}, {"params": others, "weight_decay": 0.0}],
        lr=params["learning_rate"], weight_decay=params["weight_decay"],
    )  # fmt: skip
    numbers, codes = (torch.from_numpy(part) for part in columns)
    target = torch.from_numpy(task.target.astype(np.float32))
    weight = torch.from_numpy((task.weight / task.weight[rows].mean()).astype(np.float32))
    rows = torch.from_numpy(rows)
    size = min(params["batch_size"], len(rows))

    best, best_loss, best_epoch = None, np.inf, 0
    for epoch in range(1, epochs + 1):
        network.train()
        order = rows[torch.randperm(len(rows))]
        for start in range(0, len(rows) - size + 1, size):
            batch = order[start : start + size]
            eta = _forward(torch, network, numbers[batch], codes[batch])
            losses = _loss(torch, task.objective, eta, target[batch, None])
            loss = (losses.mean(1) * weight[batch]).mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimiser.step()
        if check is None:
            continue
        expected = _predict(torch, network, [part[check] for part in columns], task.objective)
        loss = task.objective.deviance(task.target[check], expected, task.weight[check])
        if loss < best_loss:
            best = {name: value.clone() for name, value in network.state_dict().items()}
            best_loss, best_epoch = loss, epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    if check is None:
        return network, epochs, None
    if best is None:
        raise ValueError("Training diverged. Try a lower learning_rate.")
    network.load_state_dict(best)
    return network, best_epoch, float(best_loss)


def _match_total(torch, network, task: Task, columns) -> None:
    """Move the intercept until total expected equals total actual, as a GLM's would.

    Training that stops early leaves a gap. With a log link, ``FitModel`` closes it for any engine.
    """
    if task.objective.link == "log":
        return
    for _ in range(5 if task.objective.link == "logit" else 1):
        expected = _predict(torch, network, columns, task.objective)
        gap = np.average(task.target - expected, weights=task.weight)
        slope = 1.0
        if task.objective.link == "logit":
            slope = np.average(task.objective.variance(expected), weights=task.weight)
        with torch.no_grad():
            network.output.bias[..., 0] += float(gap / max(slope, 1e-6))


def _forward(torch, network, numbers, codes):
    """The linear predictor of each member, by row."""
    free = numbers.shape[1] - network.steps
    found = network(numbers[:, :free], codes if codes.shape[1] else None)
    level, steps = found[..., 0], found[..., 1:]
    if not network.steps:
        return level
    return level + (torch.nn.functional.softplus(steps) * numbers[:, None, free:]).sum(-1)


def _loss(torch, objective: Objective, eta, y):
    """Half the unit deviance, without the terms that do not depend on the prediction."""
    p = objective.power
    if p is None:
        return torch.nn.functional.softplus(eta) - y * eta
    if p == 0:
        return (y - eta) ** 2 / 2
    if p == 1:
        return torch.exp(eta) - y * eta
    if p == 2:
        return y * torch.exp(-eta) + eta
    return torch.exp((2 - p) * eta) / (2 - p) - y * torch.exp((1 - p) * eta) / (1 - p)


def _predict(torch, network, columns, objective: Objective) -> np.ndarray:
    network.eval()
    numbers, codes = (torch.from_numpy(part) for part in columns)
    found = []
    with torch.inference_mode():
        for start in range(0, len(numbers), _SCORING_ROWS):
            part = slice(start, start + _SCORING_ROWS)
            found.append(_forward(torch, network, numbers[part], codes[part]).double().numpy())
    if not found:
        return np.empty(0)
    return objective.inverse_link(np.concatenate(found)).mean(axis=1)


def _owners(design: dict[str, Any]) -> list[str | None]:
    """The feature behind each column of numbers."""
    steps = _steps(design)
    free = [*(name for name in design["knots"] if name not in steps), *design["flags"]]
    return [*(free or [None]), *(name for name, count in steps.items() for _ in range(count))]


def _importance(torch, network, task: Task, design, columns, rows: np.ndarray) -> pl.DataFrame:
    """How much the deviance rises when each feature is shuffled."""
    rng = np.random.default_rng(task.seed)
    if len(rows) > IMPORTANCE_ROWS:
        rows = rng.choice(rows, IMPORTANCE_ROWS, replace=False)
    parts = [part[rows] for part in columns]
    order = rng.permutation(len(rows))
    owners = _owners(design)

    def deviance() -> float:
        expected = _predict(torch, network, parts, task.objective)
        return task.objective.deviance(task.target[rows], expected, task.weight[rows])

    base, rises = deviance(), []
    for name in task.encoding.features:
        if name in task.encoding.numeric:
            values, owned = parts[0], [i for i, owner in enumerate(owners) if owner == name]
        else:
            values, owned = parts[1], [list(task.encoding.categorical).index(name)]
        kept = values[:, owned].copy()
        values[:, owned] = kept[order]
        rises.append(max(deviance() - base, 0.0))
        values[:, owned] = kept
    return importance_table(task.encoding, rises)
