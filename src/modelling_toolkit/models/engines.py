"""The interface every modelling library is wrapped in.

To add one, subclass ``Engine`` in its own module, decorate it with ``@engine("name")`` and import
the module at the bottom of this file. docs/developing.md lists the other steps.

Targets arrive per unit of exposure and scaled to a typical size of 1 (except counts and classes),
so engine defaults do not depend on the units of the data.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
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


class Engine:
    """What the rest of the toolkit needs to know about a modelling library."""

    # Packages, by the names pip knows them by, whose upgrade should refresh cached results
    libraries: tuple[str, ...] = ()
    # For engines that are slow to score: the most rows to predict while searching for features, or
    # to work out training figures on
    checked_rows: int | None = None
    # True if the engine matches the total itself, so that ``FitModel`` leaves the total alone
    matches_total = False
    # Cheaper settings, for the extra fits that ``+ features`` and ``+ interactions`` need
    quick: dict[str, Any] = {}
    # True if the engine reads ``params["interactions"]`` itself. Otherwise ``WithInteractions``
    # takes that setting out and corrects the engine's predictions.
    own_interactions = False
    # True if the engine splits columns itself, and so has no use for averages of the target
    trees = False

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
# What can follow an engine's name, as in "glm + features". Each is a setting with an "auto" value.
EXTRAS = ("features", "interactions")


def engine(name: str) -> Callable[[type[Engine]], type[Engine]]:
    """Register an engine, and add interactions unless it says that it handles them itself."""
    from modelling_toolkit.models.corrections import WithInteractions

    def register(cls: type[Engine]) -> type[Engine]:
        if not cls.own_interactions:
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
