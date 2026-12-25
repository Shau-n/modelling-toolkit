"""Engines kept outside the toolkit: in the folder ``settings.engines_dir``, or in a notebook.

The folder is read when an engine that is not part of the toolkit is asked for, and again when a
file in it has changed. An engine keeps a fingerprint of the code it was loaded from, which is part
of the key of every cached result, so editing it refits.
"""

from __future__ import annotations

import importlib
import linecache
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType, ModuleType

from modelling_toolkit.core.cache import fingerprint
from modelling_toolkit.core.settings import settings

_PACKAGE = "modelling_toolkit_private_engines"
_loaded: tuple[Path, str] | None = None  # the folder, and the fingerprint of its code


def refresh(engines: dict[str, object]) -> None:
    """Make the private engines in ``engines`` those that are in the folder now."""
    global _loaded
    folder = None
    if settings.engines_dir is not None:
        folder = Path(settings.engines_dir).expanduser().absolute()
        if not folder.is_dir():
            raise FileNotFoundError(f"settings.engines_dir is {folder}, which is not a folder.")
    found = (folder, _fingerprint_folder(folder)) if folder else None
    if found == _loaded:
        return
    _forget(engines)
    if found is None:
        return
    _loaded = found  # before importing, because each engine takes its fingerprint from here
    try:
        with _importing(folder):
            for file in sorted(folder.glob("*.py")):
                if not file.name.startswith("_"):
                    importlib.import_module(f"{_PACKAGE}.{file.stem}")
    except BaseException:
        _forget(engines)
        raise


def source_of(cls: type) -> str:
    """A fingerprint of the code of an engine from outside the toolkit, or "" for one inside."""
    if _within(cls.__module__, "modelling_toolkit"):
        return ""
    if _within(cls.__module__, _PACKAGE):
        return _loaded[1]
    files = {
        value.__code__.co_filename
        for parent in cls.__mro__
        if parent is not object and not _within(parent.__module__, "modelling_toolkit")
        for value in vars(parent).values()
        if isinstance(value, FunctionType)
    }
    linecache.checkcache()
    sources = ["".join(linecache.getlines(file)) for file in sorted(files)]
    # Without its code there is no telling if the engine has changed, so nothing is reused.
    return fingerprint(sources) if sources and all(sources) else uuid.uuid4().hex


def _within(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def _fingerprint_folder(folder: Path) -> str:
    """Of every Python file, helpers included. Line endings do not count."""
    files = sorted(folder.rglob("*.py"), key=lambda file: file.relative_to(folder).as_posix())
    return fingerprint(
        [
            (file.relative_to(folder).as_posix(), file.read_bytes().replace(b"\r\n", b"\n").hex())
            for file in files
        ]
    )


def _forget(engines: dict[str, object]) -> None:
    global _loaded
    _loaded = None
    for name in [n for n, e in engines.items() if _within(type(e).__module__, _PACKAGE)]:
        del engines[name]
    for name in [name for name in sys.modules if _within(name, _PACKAGE)]:
        del sys.modules[name]


@contextmanager
def _importing(folder: Path) -> Iterator[None]:
    """Treat the folder as a package, so that ``from ._helpers import x`` works in it.

    No bytecode is kept. Python only compares a file's size and the second it was saved, so a quick
    edit could go unnoticed.
    """
    package = ModuleType(_PACKAGE)
    package.__path__ = [str(folder)]
    sys.modules[_PACKAGE] = package
    importlib.invalidate_caches()
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        yield
    finally:
        sys.dont_write_bytecode = before
