"""Package-wide settings and logging."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CACHE_ENV_VAR = "MODELLING_TOOLKIT_CACHE"
ENGINES_ENV_VAR = "MODELLING_TOOLKIT_ENGINES"


def _default_cache_dir() -> Path:
    return Path(os.environ.get(CACHE_ENV_VAR, ".modelling_cache")).expanduser().absolute()


def _default_engines_dir() -> Path | None:
    folder = os.environ.get(ENGINES_ENV_VAR)
    return Path(folder).expanduser().absolute() if folder else None


@dataclass
class Settings:
    """Mutable settings, shared through the ``settings`` instance.

    cache_dir: where saved results are stored. Resolved to an absolute path on import, so a later
        change of working directory does not split the cache.
    engines_dir: a folder of your own engines, one to a file. See docs/engines.md.
    seed: default seed for anything random.
    verbose: print what each stage inferred and whether it came from the cache.
    chart_colours: your own colours for every chart, as a list such as ``["#1f6fd0", "#dd5a1c"]``,
        or by name. Names and order: actual, expected, second, fourth, exposure.
    chart_font: the name of an installed font, or the path of a .ttf or .otf file.
    chart_labels: readable names for every chart, such as ``{"DrivAge": "Driver age"}``.
    """

    cache_dir: Path | str = field(default_factory=_default_cache_dir)
    engines_dir: Path | str | None = field(default_factory=_default_engines_dir)
    seed: int = 42
    verbose: bool = True
    chart_colours: dict[str, str] | list[str] = field(default_factory=dict)
    chart_font: str | None = None
    chart_labels: dict[str, str] = field(default_factory=dict)

    def __setattr__(self, name: str, value: Any) -> None:
        """Refuse a misspelt setting, which would do nothing, and take a folder as text."""
        names = list(type(self).__dataclass_fields__)
        if name not in names:
            raise AttributeError(f"There is no setting {name!r}. Available: {', '.join(names)}.")
        if name in ("cache_dir", "engines_dir") and value is not None:
            value = Path(value).expanduser().absolute()
        super().__setattr__(name, value)


settings = Settings()

log = logging.getLogger("modelling_toolkit")
log.addHandler(logging.NullHandler())


def announce(message: str) -> None:
    """Tell the user something, through logging and (when verbose) on screen."""
    log.info(message)
    if settings.verbose:
        print(message)


@contextmanager
def quiet() -> Iterator[None]:
    """Hide the messages of every step inside a ``with quiet():`` block.

    Read them once first: a line that starts "Decision needed" is easy to miss here.
    """
    before, settings.verbose = settings.verbose, False
    try:
        yield
    finally:
        settings.verbose = before
