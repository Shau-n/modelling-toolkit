"""The no-factor model, which gives everyone the average. Any useful model must beat it."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task, engine
from modelling_toolkit.models.objectives import Objective


@engine("mean")
class Mean(Engine):
    suits = "No factors, the score to beat"
    keeps_directions = True  # as nothing moves it

    def settings(self) -> tuple[str, ...]:
        return ()

    def fit(self, task: Task) -> Fitted:
        mean = float(np.average(task.target, weights=task.weight))
        return Fitted(json.dumps(mean).encode(), pl.DataFrame({"mean": [mean]}))

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        return np.full(inputs.n_rows, json.loads(state))
