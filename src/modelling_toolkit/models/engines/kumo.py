"""NVIDIA Kumo Tabular, a network trained once on millions of invented tables.

Nothing is fitted to your data. The model keeps a sample of training rows, and reads them beside
each new row to predict it, much as a language model uses examples in its prompt. The network's
weights (about 110 MB for the small one) are downloaded once from Hugging Face.

It has no weights, exposure or claims distribution, so both are put into the choice of rows:

- Rows are drawn in proportion to their exposure.
- For counts and costs that are mostly zero, one group of rows is drawn in proportion to exposure
  and another in proportion to claims, and the network says which group a new row looks more like.
  Those odds are the claim rate relative to the average. This also fills the sample with claims.
"""

from __future__ import annotations

import io
import json
from functools import lru_cache
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.settings import announce
from modelling_toolkit.models.boosting import importance_table
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task, engine, require
from modelling_toolkit.models.objectives import Objective

DEFAULTS = {"rows": 10_000, "size": "small"}
SMALL = 3000  # with fewer rows than this there is time to average 4 passes instead of 1
IMPORTANCE_ROWS = 10_000  # over all features
ENOUGH_UNSEEN = 1000  # rows outside the sample, to check the average prediction on
_SCORING_ROWS = 4096
_LOWEST = 0.02  # the lowest rate it may predict, as a share of the average


@engine("kumo")
class Kumo(Engine):
    suits = "Small data, without fitting"
    libraries = ("structured-data-models", "torch")
    extra = "neural"
    # Reading the sample beside every row is slow, so training figures come from this many rows.
    checked_rows = 5000
    # It remembers the rows in its sample, so matching the total on training rows would mislead.
    matches_total = True

    def settings(self) -> set[str]:
        return {*DEFAULTS, "estimators"}

    def fit(self, task: Task) -> Fitted:
        few = len(task.target) < SMALL
        params = {**DEFAULTS, "estimators": 4 if few else 1, **task.params}
        rng = np.random.default_rng(task.seed)
        y, weight = task.target, task.weight
        size = params["rows"]
        mean = float(np.average(y, weights=weight))
        if task.objective.name == "binary":
            use, rows, scale = "class", _draw(rng, weight, size), 1.0
            label = y[rows]
        elif task.objective.power and (y == 0).mean() > 0.5:
            events = _draw(rng, weight * y, min(size // 2, int((y > 0).sum())))
            others = _draw(rng, weight, size - len(events))
            use, rows = "odds", np.concatenate([others, events])
            label = np.repeat([0.0, 1.0], [len(others), len(events)])
            scale = mean * len(others) / len(events)
        else:
            use, rows, scale = "amount", _draw(rng, weight, size), 1.0
            label = y[rows]

        header = {"use": use, "scale": scale, "lowest": mean * _LOWEST, "seed": task.seed}
        header["params"] = params
        x = _array(task.inputs)[rows]
        state = _pack(header, x, label)
        unseen = np.ones(len(y), dtype=bool)
        unseen[rows] = False
        if task.objective.link == "log" and unseen.sum() >= ENOUGH_UNSEEN:
            checked = np.zeros(len(y), dtype=bool)
            some = min(self.checked_rows, int(unseen.sum()))
            checked[rng.choice(np.flatnonzero(unseen), some, replace=False)] = True
            expected = self.predict(state, task.inputs.take(checked), task.encoding, task.objective)
            header["level"] = mean / float(np.average(expected, weights=weight[checked]))
            state = _pack(header, x, label)
        info = {"rows": len(rows), "params": params}
        return Fitted(state, self._importance(state, task, rng), info)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        if not inputs.n_rows:
            return np.empty(0)
        numeric = len(encoding.numeric)
        with np.load(io.BytesIO(state), allow_pickle=False) as saved:
            header = json.loads(str(saved["header"]))
            sample = (saved["x"].tobytes(), saved["y"].tobytes())
        params = json.dumps(header["params"])
        model = _prepare(*sample, numeric, header["use"] == "amount", header["seed"], params)
        x, found = _array(inputs), []
        for start in range(0, len(x), _SCORING_ROWS):
            table = model.predict(_table(x[start : start + _SCORING_ROWS], numeric))
            if header["use"] == "amount":
                values = table.numerical.mean(-1)  # of the quantiles
            else:
                # By name, because the library shuffles the classes, in an order set by the seed
                values = table.numerical[..., table.numerical_columns.index("1")]
            found.append(values.double().cpu().numpy().ravel())
        found = np.concatenate(found)
        if header["use"] == "odds":
            found = np.clip(found, 1e-6, 1 - 1e-6)
            found = header["scale"] * found / (1 - found)
        if objective.link == "log":
            found = np.maximum(found, header["lowest"]) * header.get("level", 1.0)
        return found

    def _importance(self, state: bytes, task: Task, rng: np.random.Generator) -> pl.DataFrame:
        """How far predictions move when each feature is shuffled."""
        rows = np.zeros(len(task.target), dtype=bool)
        most = min(1000, IMPORTANCE_ROWS // len(task.encoding.features) + 1, len(rows))
        rows[rng.choice(len(rows), most, replace=False)] = True
        part = task.inputs.take(rows)
        order = rng.permutation(part.n_rows)
        versions = [part]
        for name in task.encoding.features:
            numeric, codes = dict(part.numeric), dict(part.codes)
            owner = numeric if name in numeric else codes
            owner[name] = owner[name][order]
            versions.append(Inputs(numeric, codes, part.n_rows))
        # All at once, because reading the sample takes longer than the rows do
        together = Inputs(
            {n: np.concatenate([v.numeric[n] for v in versions]) for n in part.numeric},
            {n: np.concatenate([v.codes[n] for v in versions]) for n in part.codes},
            part.n_rows * len(versions),
        )
        found = self.predict(state, together, task.encoding, task.objective)
        base, *moved = found.reshape(len(versions), part.n_rows)
        return importance_table(
            task.encoding, [float(np.abs(values - base).mean()) for values in moved]
        )


def _pack(header: dict[str, Any], x: np.ndarray, y: np.ndarray) -> bytes:
    state = io.BytesIO()
    np.savez_compressed(state, header=np.array(json.dumps(header)), x=x, y=y.astype(np.float32))
    return state.getvalue()


def _draw(rng: np.random.Generator, weight: np.ndarray, size: int) -> np.ndarray:
    """Rows drawn in proportion to their weight, at even steps so that few are repeated."""
    if len(weight) <= size and weight.min() == weight.max():
        return np.arange(len(weight))
    size = min(size, len(weight))
    order = rng.permutation(len(weight))
    ends = np.cumsum(weight[order])
    steps = (np.arange(size) + rng.random()) / size * ends[-1]
    return order[np.minimum(np.searchsorted(ends, steps, side="right"), len(order) - 1)]


def _array(inputs: Inputs) -> np.ndarray:
    """Numbers, then level numbers. Gaps and unseen levels are NaN."""
    codes = [np.where(values < 0, np.nan, values) for values in inputs.codes.values()]
    return np.column_stack([*inputs.numeric.values(), *codes]).astype(np.float32)


def _table(values: np.ndarray, numeric: int):
    """The library's own table, with columns after the first ``numeric`` as categories."""
    sdm = require("sdm", "neural")
    device = "cuda" if require("torch", "neural").cuda.is_available() else "cpu"
    frame = pl.DataFrame(values, schema=[f"x{i}" for i in range(values.shape[1])])
    frame = frame.fill_nan(None).with_columns(pl.nth(range(numeric, frame.width)).cast(pl.Int64))
    kinds = ["numerical"] * numeric + ["categorical"] * (frame.width - numeric)
    stypes = dict(zip(frame.columns, kinds, strict=True))
    return sdm.TableTensor.from_arrow(frame.to_arrow(), stypes=stypes, device=device)


@lru_cache(maxsize=1)
def _prepare(x: bytes, y: bytes, numeric: int, amounts: bool, seed: int, params: str):
    """Read the sample once, and keep the result for the next rows to score."""
    torch = require("torch", "neural")
    settings = json.loads(params)
    y = np.frombuffer(y, dtype=np.float32).reshape(-1, 1)
    x = np.frombuffer(x, dtype=np.float32).reshape(len(y), -1)
    label = _table(y, int(amounts))
    model = _network("regression" if amounts else "classification", settings["size"])
    generator = torch.Generator(label.device).manual_seed(seed)
    model.fit(_table(x, numeric), label, num_estimators=settings["estimators"], generator=generator)
    return model


@lru_cache(maxsize=2)
def _network(task: str, size: str):
    sdm = require("sdm", "neural")
    device = "cuda" if require("torch", "neural").cuda.is_available() else "cpu"
    announce(f"Using Kumo Tabular ({size}), which is downloaded from Hugging Face the first time.")
    return sdm.models.KumoTabular(task=task, size=size, device=device)
