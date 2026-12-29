"""What the pretrained networks share: ``kumo``, ``tabicl`` and ``tabfm``.

Each was trained once, on millions of invented tables. Nothing is fitted to your data. The network
keeps a sample of training rows, and reads them beside each new row to predict it, much as a
language model uses examples in its prompt. The network's own numbers are downloaded once from
Hugging Face.

They cannot take a weight or an exposure for each row, and have no claims distribution. The choice
of rows allows for both instead:

- Rows are drawn in proportion to their exposure.
- For counts and costs that are mostly zero, one group of rows is drawn in proportion to exposure
  and another in proportion to claims, and the network says which group a new row looks more like.
  Those odds are the claim rate relative to the average. This also fills the sample with claims.
- For a rare yes or no, up to half of the rows have the rare answer. The odds are then put right.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.boosting import importance_table
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task, require
from modelling_toolkit.models.objectives import Objective

ROWS = 10_000  # in the sample, unless ``params`` says otherwise
SMALL = 3000  # with fewer rows than this there is time to average 4 passes instead of 1
IMPORTANCE_ROWS = 10_000  # over all features
RARE = 0.2  # a yes or no answer less common than this fills up to half of the sample
ENOUGH_UNSEEN = 1000  # with fewer rows outside the sample, the total is left as it is
_SCORING_ROWS = 4096
_QUANTILES = 999  # the network's own, from 0.1% to 99.9%
_STEP = 1 / (_QUANTILES + 1)
_LOWEST = 0.02  # the lowest rate it may predict, as a share of the average


class Pretrained(Engine):
    """Everything that the pretrained networks share.

    Each one adds only its own network and how to load it.
    """

    libraries = ("structured-data-models", "torch")
    extra = "neural"
    # Reading the sample beside every row is slow, so training figures come from this many rows.
    checked_rows = 5000
    # It remembers the rows in its sample, so matching the total on training rows would mislead.
    matches_total = True
    # The network's own settings, and the default of each
    own: dict[str, Any] = {}

    def load(self, task: str, params: dict[str, Any], device: str) -> Any:
        """The network for "classification" or "regression", from the library."""
        raise NotImplementedError

    def settings(self) -> set[str]:
        return {"rows", "estimators", *self.own}

    def fit(self, task: Task) -> Fitted:
        params, rng = self._params(task), np.random.default_rng(task.seed)
        y, weight = task.target, task.weight
        size = params["rows"]
        mean = float(np.average(y, weights=weight))
        if task.objective.name == "binary":
            use, rows, scale = "class", _draw(rng, weight, size), 1.0
            rare = y == float(mean < 0.5)
            if len(y) > size and min(mean, 1 - mean) < RARE:
                events = _draw(rng, weight * rare, min(size // 2, int(rare.sum())))
                rows = np.concatenate([_draw(rng, weight * ~rare, size - len(events)), events])
                scale = _odds(mean) / _odds(y[rows].mean())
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
        x = _array(task.inputs, task.encoding)[rows]
        state = _pack(header, x, label)
        if task.objective.link == "log" and len(y) - len(np.unique(rows)) >= ENOUGH_UNSEEN:
            # From all rows. Those outside the sample are not typical, because rows with claims or
            # long exposure are the likeliest to be in it.
            checked = np.zeros(len(y), dtype=bool)
            some = min(self.checked_rows, len(y))
            checked[rng.choice(len(y), some, replace=False)] = True
            expected = self.predict(state, task.inputs.take(checked), task.encoding, task.objective)
            header["level"] = mean / float(np.average(expected, weights=weight[checked]))
            state = _pack(header, x, label)
        info = {"rows": len(rows), "params": params}
        terms = self._importance(
            lambda inputs: self.predict(state, inputs, task.encoding, task.objective), task, rng
        )[0]
        return Fitted(state, terms, info)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        header, found = self._score(state, inputs, encoding, lambda table: table.mean(-1))
        if header["use"] == "odds":
            found = header["scale"] * _odds(found)
        elif header["use"] == "class" and header["scale"] != 1:
            found = header["scale"] * _odds(found)
            found = found / (1 + found)
        if objective.link == "log":
            found = np.maximum(found, header["lowest"]) * header.get("level", 1.0)
        return found

    def fit_quantiles(self, task: Task, levels: list[float]) -> tuple[bytes, list[pl.DataFrame]]:
        """One state for every quantile, and the importance of each feature to each.

        The network was trained to predict 999 quantiles, so nothing is fitted for each level.
        """
        if levels[0] < _STEP - 1e-9 or levels[-1] > 1 - _STEP + 1e-9:
            raise ValueError(f"This engine predicts quantiles from {_STEP:g} to {1 - _STEP:g}.")
        params, rng = self._params(task), np.random.default_rng(task.seed)
        rows = _draw(rng, task.weight, params["rows"])
        header = {"use": "amount", "seed": task.seed, "params": params}
        state = _pack(header, _array(task.inputs, task.encoding)[rows], task.target[rows])
        return state, self._importance(
            lambda inputs: self.predict_quantiles(state, inputs, task.encoding, levels), task, rng
        )

    def predict_quantiles(
        self, state: bytes, inputs: Inputs, encoding: Encoding, levels: list[float]
    ) -> np.ndarray:
        """One column for each level. Between two of the network's quantiles, a straight line."""
        place = np.clip(np.array(levels) / _STEP - 1, 0, _QUANTILES - 1)
        low = np.floor(place + 1e-9).astype(int)
        high = np.minimum(low + 1, _QUANTILES - 1)
        share = np.clip(place - low, 0, 1)

        def pick(table: np.ndarray) -> np.ndarray:
            return table[:, low] * (1 - share) + table[:, high] * share

        found = self._score(state, inputs, encoding, pick)[1]
        return found.reshape(inputs.n_rows, len(levels))

    def _params(self, task: Task) -> dict[str, Any]:
        few = len(task.target) < SMALL
        return {"rows": ROWS, "estimators": 4 if few else 1, **self.own, **task.params}

    def _score(
        self,
        state: bytes,
        inputs: Inputs,
        encoding: Encoding,
        summary: Callable[[np.ndarray], np.ndarray],
    ) -> tuple[dict[str, Any], np.ndarray]:
        """For each row, the chance of the second class, or for amounts a summary of its quantiles.

        Quantiles are summarised a few rows at a time, because all 999 would fill the memory.
        """
        numeric = len(encoding.numeric)
        with np.load(io.BytesIO(state), allow_pickle=False) as saved:
            header = json.loads(str(saved["header"]))
            sample = (saved["x"].tobytes(), saved["y"].tobytes())
        amounts = header["use"] == "amount"
        if not inputs.n_rows:
            return header, np.empty(0)
        params = json.dumps(header["params"])
        model = _prepare(self, *sample, numeric, amounts, header["seed"], params)
        x, found = _array(inputs, encoding), []
        for start in range(0, len(x), _SCORING_ROWS):
            table = model.predict(_table(x[start : start + _SCORING_ROWS], numeric))
            values = table.numerical.double().cpu().numpy().reshape(-1, table.numerical.shape[-1])
            # The class by name, because the library shuffles them, in an order set by the seed
            second = None if amounts else table.numerical_columns.index("1")
            found.append(summary(values) if amounts else values[:, second])
        return header, np.concatenate(found)

    def _importance(
        self, score: Callable[[Inputs], np.ndarray], task: Task, rng: np.random.Generator
    ) -> list[pl.DataFrame]:
        """How far predictions move when each feature is shuffled. A table for each column."""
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
        base, *moved = score(together).reshape(len(versions), part.n_rows, -1)
        gaps = np.array([np.abs(values - base).mean(axis=0) for values in moved])
        return [importance_table(task.encoding, column.tolist()) for column in gaps.T]


def _odds(chance: Any) -> Any:
    chance = np.clip(chance, 1e-6, 1 - 1e-6)
    return chance / (1 - chance)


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


def _array(inputs: Inputs, encoding: Encoding) -> np.ndarray:
    """Numbers, then level numbers. Gaps and unseen levels are NaN.

    Numbers outside the training range count as the nearest one in it, as in the other engines.
    Without this, the network's predictions can change direction beyond that range.
    """
    numeric = []
    for name, values in inputs.numeric.items():
        low, high = encoding.numeric[name].get("low"), encoding.numeric[name].get("high")
        # Neither is known for a column of gaps, or a model saved before they were recorded
        numeric.append(values if low is None else np.clip(values, low, high))
    codes = [np.where(values < 0, np.nan, values) for values in inputs.codes.values()]
    return np.column_stack([*numeric, *codes]).astype(np.float32)


def _table(values: np.ndarray, numeric: int):
    """The library's own table, with columns after the first ``numeric`` as categories."""
    sdm = require("sdm", "neural")
    device = "cuda" if require("torch", "neural").cuda.is_available() else "cpu"
    frame = pl.DataFrame(values, schema=[f"x{i}" for i in range(values.shape[1])])
    frame = frame.fill_nan(None).with_columns(pl.nth(range(numeric, frame.width)).cast(pl.Int64))
    kinds = ["numerical"] * numeric + ["categorical"] * (frame.width - numeric)
    stypes = dict(zip(frame.columns, kinds, strict=True))
    return sdm.TableTensor.from_arrow(frame.to_arrow(), stypes=stypes, device=device)


# One at a time, because every sample for the same network is kept inside that network
@lru_cache(maxsize=1)
def _prepare(
    engine: Pretrained, x: bytes, y: bytes, numeric: int, amounts: bool, seed: int, params: str
):
    """Read the sample once, and keep the result for the next rows to score."""
    torch = require("torch", "neural")
    settings = json.loads(params)
    y = np.frombuffer(y, dtype=np.float32).reshape(-1, 1)
    x = np.frombuffer(x, dtype=np.float32).reshape(len(y), -1)
    label = _table(y, int(amounts))
    own = json.dumps({name: settings[name] for name in engine.own}, sort_keys=True)
    model = _network(engine, "regression" if amounts else "classification", own)
    generator = torch.Generator(label.device).manual_seed(seed)
    model.fit(_table(x, numeric), label, num_estimators=settings["estimators"], generator=generator)
    return model


@lru_cache(maxsize=2)
def _network(engine: Pretrained, task: str, own: str):
    device = "cuda" if require("torch", "neural").cuda.is_available() else "cpu"
    return engine.load(task, json.loads(own), device)
