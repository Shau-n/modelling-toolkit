"""Package-wide settings and logging."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

CACHE_ENV_VAR = "MODELLING_TOOLKIT_CACHE"


def _default_cache_dir() -> Path:
    return Path(os.environ.get(CACHE_ENV_VAR, ".modelling_cache")).expanduser().absolute()


@dataclass
class Settings:
    """Mutable settings, shared through the ``settings`` instance.

    cache_dir: where artefacts are stored. Resolved to an absolute path on import, so a later
        change of working directory does not split the cache.
    seed: default seed for anything random.
    verbose: print what each stage inferred and whether it came from the cache.
    """

    cache_dir: Path = field(default_factory=_default_cache_dir)
    seed: int = 42
    verbose: bool = True


settings = Settings()

log = logging.getLogger("modelling_toolkit")
log.addHandler(logging.NullHandler())


def announce(message: str) -> None:
    """Tell the user something, through logging and (when verbose) on screen."""
    log.info(message)
    if settings.verbose:
        print(f"[modelling_toolkit] {message}")
