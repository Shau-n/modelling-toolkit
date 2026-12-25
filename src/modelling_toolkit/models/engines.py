"""The interface every modelling library is wrapped in.

To add one, subclass ``Engine`` in its own module, decorate it with ``@engine("name")`` and import
the module at the bottom of this file. docs/developing.md lists the other steps.

Targets arrive per unit of exposure and scaled to a typical size of 1 (except counts and classes),
so engine defaults do not depend on the units of the data.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.objectives import Objective


@dataclass(frozen=True)
class Task:
    """Everything an engine needs to fit."""

    inputs: Inputs
    encoding: Encoding
    target_name: str
    target: np.ndarray
    weight: np.ndarray
    objective: Objective
    # Marks rows for early stopping, if an engine wants them. Folds 0 to 4 are different rows,
    # unless the data has dates, when it is always the latest.
    validation: Callable[..., np.ndarray]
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


class Engine:
    """What the rest of the toolkit needs to know about a modelling library."""

    # Packages, by the names pip knows them by, whose upgrade should refresh cached results
    libraries: tuple[str, ...] = ()
    # Slow engines can work out their training figures on a sample of this many rows.
    checked_rows: int | None = None
    # True if the engine matches the total itself, so that ``FitModel`` leaves the total alone
    matches_total = False

    @property
    def depends_on(self) -> tuple[str, ...]:
        """Every package that can change a result."""
        return ("polars", "numpy", *self.libraries)

    def fit(self, task: Task) -> Fitted:
        raise NotImplementedError

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        """Expected target per unit of exposure, on the scale the engine was given."""
        raise NotImplementedError


ENGINES: dict[str, Engine] = {}


def engine(name: str) -> Callable[[type[Engine]], type[Engine]]:
    def register(cls: type[Engine]) -> type[Engine]:
        ENGINES[name] = cls()
        return cls

    return register


def find_engine(name: str) -> Engine:
    if name not in ENGINES:
        raise ValueError(f"No engine called {name!r}. Available: {', '.join(sorted(ENGINES))}.")
    return ENGINES[name]


def require(module: str, extra: str = "boosting") -> ModuleType:
    """Import an optional library, or say which extra in pyproject.toml installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(
            f"This engine needs {module}. Install it with: "
            f'uv sync --extra {extra}, or pip install -e ".[{extra}]"'
        ) from error


from modelling_toolkit.models import bayes, cat, ebm, glm, kumo, lgbm, mean, networks, xgb  # noqa: E402, F401
