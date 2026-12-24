"""The interface every modelling library is wrapped in.

To add one, write a class with ``library``, ``fit`` and ``predict`` in its own module, decorate it
with ``@engine("name")`` and import the module at the bottom of this file. Targets arrive per unit
of exposure and scaled to a typical size of 1 (except counts and classes), so engine defaults do
not depend on the units of the data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.objectives import Objective


@dataclass(frozen=True)
class Task:
    """Everything an engine needs to fit."""

    inputs: Inputs
    encoding: Encoding
    target: np.ndarray
    weight: np.ndarray
    objective: Objective
    validation: Callable[[], np.ndarray]  # marks rows for early stopping, if an engine wants it
    params: dict[str, Any]
    seed: int


@dataclass(frozen=True)
class Fitted:
    """An engine's result.

    state: whatever ``predict`` needs, in a format that is safe to load (never a pickle).
    terms: a table that explains the model, such as relativities or importance.
    info: settings worth reporting.
    """

    state: bytes
    terms: pl.DataFrame
    info: dict[str, Any] = field(default_factory=dict)


class Engine(Protocol):
    library: str

    def fit(self, task: Task) -> Fitted: ...

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        """Expected target per unit of exposure, on the scale the engine was given."""
        ...


ENGINES: dict[str, Engine] = {}


def engine(name: str) -> Callable[[type], type]:
    def register(cls: type) -> type:
        ENGINES[name] = cls()
        return cls

    return register


def find_engine(name: str) -> Engine:
    if name not in ENGINES:
        raise ValueError(f"No engine called {name!r}. Available: {', '.join(sorted(ENGINES))}.")
    return ENGINES[name]


from modelling_toolkit.models import glm, mean, xgb  # noqa: E402, F401
