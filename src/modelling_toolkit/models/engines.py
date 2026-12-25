"""The interface every modelling library is wrapped in.

To add one, write a class with ``library``, ``fit`` and ``predict`` in its own module, decorate it
with ``@engine("name")`` and import the module at the bottom of this file. Targets arrive per unit
of exposure and scaled to a typical size of 1 (except counts and classes), so engine defaults do
not depend on the units of the data.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from types import ModuleType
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
    # Marks rows for early stopping, if an engine wants them. Folds 0 to 4 are different rows,
    # unless the data has dates, when it is always the latest.
    validation: Callable[..., np.ndarray]
    params: dict[str, Any]
    seed: int

    def take(self, rows: np.ndarray) -> Task:
        """The same task on the marked rows only."""
        return replace(
            self,
            inputs=self.inputs.take(rows),
            target=self.target[rows],
            weight=self.weight[rows],
            validation=lambda fold=0: self.validation(fold)[rows],
        )


@dataclass(frozen=True)
class Fitted:
    """An engine's result.

    state: whatever ``predict`` needs, in a format that is safe to load (never a pickle).
    terms: a table that explains the model, such as relativities or importance.
    info: settings worth reporting.
    notes: decisions made while fitting, to announce with the model.
    """

    state: bytes
    terms: pl.DataFrame
    info: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Engine(Protocol):
    """What an engine must have. ``+ features`` and ``+ interactions`` work with any engine, and
    read these attributes if they are there:

    quick: settings for a faster fit, used while searching.
    own_interactions: True if the engine reads ``params["interactions"]`` itself.
    trees: True if the engine splits columns itself, and so has no use for averages of the target.
    checked_rows: the most rows to predict while searching, for an engine that is slow to score.
    """

    library: str

    def fit(self, task: Task) -> Fitted: ...

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        """Expected target per unit of exposure, on the scale the engine was given."""
        ...


ENGINES: dict[str, Engine] = {}
# What can follow an engine's name, as in "glm + features". Each is a setting with an "auto" value.
EXTRAS = ("features", "interactions")


def engine(name: str) -> Callable[[type], type]:
    """Register an engine, and add interactions unless it says that it handles them itself."""
    from modelling_toolkit.models.corrections import WithInteractions

    def register(cls: type) -> type:
        if not getattr(cls, "own_interactions", False):
            cls = type(cls.__name__, (WithInteractions, cls), {"__module__": cls.__module__})
        ENGINES[name] = cls()
        return cls

    return register


def find_engine(name: str) -> Engine:
    if name not in ENGINES:
        raise ValueError(f"No engine called {name!r}. Available: {', '.join(sorted(ENGINES))}.")
    return ENGINES[name]


def read_specification(engine: str, params: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Read "glm + features" as the glm engine with ``features="auto"`` among its params."""
    name, *extras = (part.strip() for part in engine.split("+"))
    find_engine(name)
    if unknown := [extra for extra in extras if extra not in EXTRAS]:
        raise ValueError(f"Cannot add {unknown[0]!r} to {name}. Available: {', '.join(EXTRAS)}.")
    return name, {**{extra: "auto" for extra in extras}, **(params or {})}


def require(library: str) -> ModuleType:
    """Import an optional library, or say how to install it."""
    try:
        return importlib.import_module(library)
    except ImportError as error:
        raise ImportError(
            f"The {library} engine needs {library}. Install it with: "
            'uv sync --extra boosting, or pip install -e ".[boosting]"'
        ) from error


from modelling_toolkit.models import cat, glm, lgbm, mean, xgb  # noqa: E402, F401
