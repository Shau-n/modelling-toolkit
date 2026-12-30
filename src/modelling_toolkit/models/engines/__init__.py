"""The common interface for every modelling library, and the engines, one to a file.

To add one, put a file in this folder with a subclass of ``Engine`` decorated ``@engine("name")``.
Every file here is imported automatically. docs/developing.md lists the other steps, and
docs/engines.md says how to keep one outside the toolkit.

Targets arrive per unit of exposure and scaled to a typical size of 1 (except counts and classes),
so engine defaults do not depend on the units of the data.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import library_version
from modelling_toolkit.core.checks import did_you_mean
from modelling_toolkit.core.settings import settings
from modelling_toolkit.models import private
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.objectives import Objective

# The lowest and highest value to try for a setting. Two whole numbers mean whole numbers only.
Range = tuple[float, float]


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
    averaged: bool = False  # True if this is one of several fits to average
    # Features that may only move the prediction one way: 1 to raise it, -1 to lower it. An engine
    # that sets ``keeps_directions`` must do so. Others are corrected.
    monotone: dict[str, int] = field(default_factory=dict)
    # A linear predictor for the model to add to, for engines with ``can_start``
    start: np.ndarray | None = None

    def take(self, rows: np.ndarray) -> Task:
        """The same task on the marked rows only."""
        return replace(
            self,
            inputs=self.inputs.take(rows),
            target=self.target[rows],
            weight=self.weight[rows],
            start=None if self.start is None else self.start[rows],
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
    # Cheaper settings, for the extra fits that ``+ features``, ``+ interactions`` and ``+ tuning``
    # need
    quick: dict[str, Any] = {}
    # The settings that ``+ tuning`` searches, and the range of each
    tunable: dict[str, Range] = {}
    # What it is good for, in at most 30 characters, for ``list_engines``
    suits = ""
    # True if its ``terms`` can be read as a rating table
    readable = False
    # The extra in pyproject.toml that installs ``libraries``, if they are optional
    extra: str | None = None
    # True if the engine reads ``params["interactions"]`` itself. Otherwise ``WithInteractions``
    # takes that setting out and corrects the engine's predictions.
    own_interactions = False
    # True if the engine keeps to ``task.monotone`` itself. Otherwise ``KeepsDirections`` corrects
    # its predictions, which takes longer.
    keeps_directions = False
    # True if the engine splits columns itself, and so has no use for averages of the target
    trees = False
    # True if the engine can add to ``Task.start``. It is then given one for a yes or no target when
    # it corrects another model. Its own prediction must leave the start out.
    can_start = False
    # A fingerprint of the code of an engine from outside the toolkit, set when it is registered
    source = ""
    # The engines that this one is made of, for a combination such as "glm then xgboost"
    parts: Sequence[Any] = ()

    @property
    def depends_on(self) -> tuple[str, ...]:
        """Every package that can change a result."""
        return ("polars", "numpy", *self.libraries)

    def settings(self) -> Iterable[str] | None:
        """Every setting that ``params`` may have, so that a misspelt one is caught before fitting.

        None leaves it to ``fit`` to refuse those it does not know.
        """
        return None

    def unknown_settings(self, params: dict[str, Any]) -> list[str]:
        """Those of ``params`` that would do nothing or stop the fit."""
        known = self.settings()
        return [] if known is None else [name for name in params if name not in set(known)]

    def check_params(self, params: dict[str, Any]) -> None:
        """Raise ``ValueError`` if the engine cannot be used with these settings at all."""

    def fit(self, task: Task) -> Fitted:
        """Fit to the rows of ``task``. What it returns is saved and given to ``predict``."""
        raise NotImplementedError

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        """Expected target per unit of exposure, on the scale the engine was given."""
        raise NotImplementedError


ENGINES: dict[str, Engine] = {}
BUILT_IN: frozenset[str] = frozenset()  # the names of those in this folder
# What can follow an engine's name, as in "glm + features". Each is a setting with an "auto" value.
EXTRAS = ("features", "interactions", "spatial", "tails", "tuning")
# Params that choose which columns a model sees. They work with every engine.
COLUMN_CHOICES = ("only", "without")
# Other params that work with every engine
SHARED = ("monotone",)


def engine(name: str) -> Callable[[type[Engine]], type[Engine]]:
    """Register an engine, and add interactions and directions unless it handles them itself."""
    from modelling_toolkit.models.corrections import WithInteractions
    from modelling_toolkit.models.projection import KeepsDirections

    def register(cls: type[Engine]) -> type[Engine]:
        source = private.source_of(cls)
        if source and name in BUILT_IN:
            raise ValueError(f"{name!r} is an engine in the toolkit. Give yours another name.")
        other = ENGINES.get(name)
        same_code = other is not None and source and other.source == source
        if same_code and type(other).__module__ != cls.__module__:
            raise ValueError(f"Two files in {settings.engines_dir} have an engine {name!r}.")
        if not cls.keeps_directions:
            cls = type(cls.__name__, (KeepsDirections, cls), {"__module__": cls.__module__})
        if not cls.own_interactions:
            cls = type(cls.__name__, (WithInteractions, cls), {"__module__": cls.__module__})
        ENGINES[name] = cls()
        ENGINES[name].source = source
        return cls

    return register


def find_engine(name: str) -> Engine:
    """The engine with this name, or several as one for a name like "glm then xgboost"."""
    if name not in ENGINES and is_combination(name):
        from modelling_toolkit.models import combined  # it is made of engines

        return combined.read(name)[0]
    if name not in ENGINES:
        private.refresh(ENGINES)
    if name not in ENGINES:
        hint = "" if settings.engines_dir else " For your own, set settings.engines_dir."
        meant = did_you_mean(name, ENGINES)
        raise ValueError(
            f"No engine called {name!r}.{meant} Available: {', '.join(sorted(ENGINES))}.{hint}"
        )
    return ENGINES[name]


def is_combination(name: str) -> bool:
    return not {"then", "and"}.isdisjoint(re.split(r"[\s()+]+", name))


def read_combination(text: str) -> tuple[str, list[str]]:
    """The name of a combination in its usual form, and what is added to all of it with "+"."""
    from modelling_toolkit.models import combined

    whole, extras = combined.read(text)
    return whole.name, extras


def libraries_for(name: str, params: dict[str, Any]) -> tuple[str, ...]:
    """Every package that can change a fit with these params."""
    search = ("optuna",) if params.get("tuning") else ()
    return (*find_engine(name).depends_on, *search)


def read_specification(engine: str, params: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Read "glm + features" as the glm engine with ``features="auto"`` among its params.

    What is added at the end of a combination, as in "glm then xgboost + tuning", is for all of it.
    """
    name, *extras = (part.strip() for part in engine.split("+"))
    if name not in BUILT_IN:
        private.refresh(ENGINES)  # only here, so that an edit cannot change an engine mid-fit
    if is_combination(engine) and not (name in ENGINES and set(extras) <= set(EXTRAS)):
        name, extras = read_combination(engine)
    find_engine(name)
    if unknown := [extra for extra in extras if extra not in EXTRAS]:
        hint = did_you_mean(unknown[0], EXTRAS)
        raise ValueError(
            f"Cannot add {unknown[0]!r} to {name}.{hint} Available: {', '.join(EXTRAS)}."
        )
    params = {**{extra: "auto" for extra in extras}, **(params or {})}
    if is_combination(name) and callable(params.get("limit")):
        from modelling_toolkit.models.limits import read_limit

        params["limit"] = read_limit(params["limit"])  # as numbers, which can be saved and cached
    check_installed(name, params)
    check_settings(name, params)
    return name, params


def check_installed(name: str, params: dict[str, Any]) -> None:
    """Stop before anything is fitted if an optional package that will be needed is absent."""
    wrapper = find_engine(name)
    for part in wrapper.parts:
        check_installed(part.name, {})
    for library in libraries_for(name, params):
        extra = "tuning" if library == "optuna" else wrapper.extra
        if extra is not None and library_version(library) is None:
            raise ImportError(_how_to_install(library, extra))


def check_settings(name: str, params: dict[str, Any]) -> None:
    """Stop if the engine has no such setting. Some libraries would only ignore it."""
    wrapper = find_engine(name)
    tuning = params.get("tuning")
    ranges = (tuning.get("ranges") or {}) if isinstance(tuning, Mapping) else {}
    given = {**dict.fromkeys(ranges, 1), **params}
    # Not looking further at the usual ones leaves slow libraries unloaded when results are cached
    usual = {*EXTRAS, *COLUMN_CHOICES, *SHARED, *wrapper.tunable, *wrapper.quick}
    given = {key: value for key, value in given.items() if key not in usual}
    if given and (unknown := wrapper.unknown_settings(given)):
        known = {*(wrapper.settings() or ()), *usual}
        # In a combination each part has its own: "max_depth" is "xgboost.max_depth"
        owned = [option for option in sorted(known) if option.partition(".")[2] in unknown]
        hint = f" Did you mean {' or '.join(map(repr, owned))}?" if owned else ""
        hint = hint or did_you_mean(unknown, known)
        raise ValueError(f"{name} has no setting called {', '.join(map(repr, unknown))}.{hint}")
    wrapper.check_params(params)


def list_engines() -> pl.DataFrame:
    """Every engine, what it is good for, and how to install the ones that are not yet.

    Any of them can be followed by " + features", " + interactions", " + spatial",
    " + tails" or " + tuning".
    Join several with "then", for each to correct the one before, or "and", to average them.
    """
    private.refresh(ENGINES)
    rows = []
    for name, wrapper in ENGINES.items():
        absent = any(library_version(library) is None for library in wrapper.libraries)
        needed = wrapper.extra if absent else None
        rows.append(
            {
                "engine": name,
                "suits": wrapper.suits or "Your own engine",
                "readable": wrapper.readable,
                "installed": needed is None,
                "to_install": needed and f"uv sync --inexact --extra {needed}",
            }
        )
    schema = {"engine": pl.String, "suits": pl.String, "readable": pl.Boolean,
              "installed": pl.Boolean, "to_install": pl.String}  # fmt: skip
    return pl.DataFrame(rows, schema).sort("installed", "engine", descending=[True, False])


def arguments_of(function: Callable) -> set[str]:
    """What a function can be given by name, for engines whose library lists its settings there."""
    return set(inspect.signature(function).parameters) - {"self"}


def require(module: str, extra: str = "boosting") -> ModuleType:
    """Import an optional library, or say which extra in pyproject.toml installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(_how_to_install(module, extra)) from error


def _how_to_install(library: str, extra: str) -> str:
    # Without --inexact, uv would remove the extras that are already there
    return (
        f"This needs {library}, which is not installed. Use: "
        f'uv sync --inexact --extra {extra}, or pip install -e ".[{extra}]"'
    )


for _file in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_file.name}")
BUILT_IN = frozenset(ENGINES)
