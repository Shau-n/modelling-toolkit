"""Saved results of each step, so that a step runs again only when something it uses has changed.

Every result is in ``<cache_dir>/<stage>/<key>/``. The key is a hash: a short code worked out from
everything that can change the result. That is the input's fingerprint, the options, the source code
of the relevant subpackages and the versions of the libraries used. If any of them changes, so does
the key, and the step runs again. Old results therefore never need to be marked as out of date.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import platform
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import polars as pl

from modelling_toolkit.core.settings import announce, settings

META_FILE = "meta.json"
DATA_FILE = "data.parquet"
BLOB_FILE = "blob.bin"
PARTIAL_PREFIX = ".partial-"
LIBRARIES = ("polars", "numpy")
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_ONLY_DRAWS = re.compile(r"(.+_)?plots?\.py")


# --- Fingerprints -------------------------------------------------------------------------------


def fingerprint(*parts: Any) -> str:
    """Hash JSON-serialisable parts into a short, stable key."""
    payload = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.blake2b(payload, digest_size=12).hexdigest()


def fingerprint_frame(frame: pl.DataFrame) -> str:
    """Hash a frame's contents, column names and types.

    Equal frames hash alike however they were made. Hashing a file format or the memory layout
    would not guarantee that: null flags may be stored or left out, the bytes beneath nulls are
    arbitrary, and categorical codes depend on the order in which the categories were met.
    """
    digest = hashlib.blake2b(digest_size=12)
    for column in frame.get_columns():
        digest.update(fingerprint(column.name, str(column.dtype), len(column)).encode())
        for part in _canonical_bytes(column):
            digest.update(part)
    return digest.hexdigest()


def _canonical_bytes(column: pl.Series) -> Iterator[bytes]:
    dtype = column.dtype
    if dtype.is_nested() or dtype in (pl.Binary, pl.Object):
        yield repr(column.to_list()).encode()
        return
    yield column.is_null().to_numpy().tobytes()
    if dtype.is_float() or dtype.is_integer() or dtype.is_temporal() or dtype == pl.Boolean:
        numbers = column.to_physical()
        yield numbers.fill_null(pl.Series([0]).cast(numbers.dtype)[0]).to_numpy().tobytes()
        return
    text = column.cast(pl.String).fill_null("")
    yield text.str.len_bytes().to_numpy().tobytes()
    yield text.str.join("")[0].encode()


def fingerprint_file(path: Path, *, force: bool = False) -> str:
    """Hash a file's contents, skipping the read if its size and modified time are unchanged.

    An edit that preserves both size and modified time goes unnoticed; ``force`` re-hashes.
    """
    path = path.resolve()
    stat = path.stat()
    stamp = [stat.st_size, stat.st_mtime_ns]
    memo = settings.cache_dir / "sources" / f"{fingerprint(str(path))}.json"
    if not force:
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            saved = json.loads(memo.read_text(encoding="utf-8"))
            if saved["stamp"] == stamp:
                return saved["digest"]
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, lambda: hashlib.blake2b(digest_size=12)).hexdigest()
    with contextlib.suppress(OSError):
        _prepare_root()
        memo.parent.mkdir(exist_ok=True)
        partial = memo.with_suffix(f".{os.getpid()}.tmp")
        partial.write_text(json.dumps({"stamp": stamp, "digest": digest}), encoding="utf-8")
        partial.replace(memo)
    return digest


@lru_cache
def code_fingerprint(subpackages: tuple[str, ...]) -> str:
    """Hash the source of the given subpackages, so that editing them makes their steps run again.

    Line endings are ignored, because Git often changes them on Windows. Files that only draw,
    such as ``plots.py``, are left out, so that a change to a chart does not fit any model again.
    """
    files = [
        file
        for name in subpackages
        for file in (_PACKAGE_ROOT / name).rglob("*.py")
        if not _ONLY_DRAWS.fullmatch(file.name)
    ]
    sources = [
        file.read_bytes().replace(b"\r\n", b"\n") for file in sorted(files, key=Path.as_posix)
    ]
    return fingerprint([hashlib.blake2b(source).hexdigest() for source in sources])


def this_system() -> str:
    """The operating system: Windows, Linux or macOS."""
    name = platform.system()
    return "macOS" if name == "Darwin" else name


def library_version(library: str) -> str | None:
    try:
        return version(library)
    except PackageNotFoundError:
        return None  # an optional extra; the stage explains how to install it


# --- Storage ------------------------------------------------------------------------------------


@dataclass
class Artefact:
    """A stage result: metadata now, and the frame either in memory or on disk.

    ``blob`` holds the bytes of anything that is not a table or metadata, such as a fitted model.
    """

    key: str
    meta: dict[str, Any]
    path: Path | None
    frame: pl.DataFrame | None
    hit: bool
    blob: bytes = b""


def run_stage(
    stage: str,
    inputs: Iterable[Any],
    compute: Callable[
        [], tuple[pl.DataFrame, dict[str, Any]] | tuple[pl.DataFrame, dict[str, Any], bytes]
    ],
    *,
    code: tuple[str, ...],
    libraries: tuple[str, ...] = LIBRARIES,
    per_system: bool = False,
    force: bool = False,
) -> Artefact:
    """Return the cached result of a stage, or compute and store it.

    ``compute`` returns a frame and a metadata dictionary, and optionally some bytes.
    ``per_system`` keeps a result for each operating system, for libraries whose random numbers
    differ between them.
    """
    versions = {name: library_version(name) for name in libraries}
    system = [this_system()] if per_system else []
    key = fingerprint(stage, list(inputs), code_fingerprint(code), versions, *system)
    folder = settings.cache_dir / stage / key

    if not force and (meta := _read_meta(folder)) is not None:
        blob = (folder / BLOB_FILE).read_bytes() if (folder / BLOB_FILE).exists() else b""
        return Artefact(key, meta, folder / DATA_FILE, None, hit=True, blob=blob)

    frame, meta, *rest = compute()
    blob = rest[0] if rest else b""
    # A round trip makes a fresh result identical to a cached one (tuples become lists, and so on).
    meta = json.loads(json.dumps(meta, default=str))
    try:
        _write(folder, frame, meta, blob, force=force)
    except OSError as error:
        announce(f"Could not write to the cache, continuing without it: {error}")
        return Artefact(key, meta, None, frame, hit=False, blob=blob)
    return Artefact(key, meta, folder / DATA_FILE, frame, hit=False, blob=blob)


def read_frame(path: Path) -> pl.DataFrame:
    """Read a cached frame fully into memory, so that no file stays open (Windows locks those)."""
    try:
        return pl.read_parquet(io.BytesIO(path.read_bytes()))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"The cached data at {path} was deleted. Run the stage again to rebuild it."
        ) from error
    except pl.exceptions.PolarsError as error:
        raise OSError(
            f"The cached data at {path} is damaged. Run the stage again with force=True."
        ) from error


def _read_meta(folder: Path) -> dict[str, Any] | None:
    """Return an entry's metadata, or None if it is absent or damaged.

    The size check catches truncated data without reading it, which keeps a cache hit fast.
    """
    try:
        saved = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        intact = saved["data_bytes"] == (folder / DATA_FILE).stat().st_size
        if saved["blob_bytes"]:
            intact &= saved["blob_bytes"] == (folder / BLOB_FILE).stat().st_size
        return saved["meta"] if intact else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _prepare_root() -> Path:
    """Create the cache folder with its own .gitignore, because it holds copies of the data."""
    root = settings.cache_dir
    root.mkdir(parents=True, exist_ok=True)
    ignore = root / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf-8")
    return root


def _write(
    folder: Path, frame: pl.DataFrame, meta: dict[str, Any], blob: bytes, *, force: bool
) -> None:
    """Write to a temporary folder and rename it, so an interrupted run leaves no partial entry.

    If a simultaneous run has stored the same entry first, that one is kept: another process may
    be about to read it.
    """
    root = _prepare_root()
    folder.parent.mkdir(exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=PARTIAL_PREFIX, dir=root))
    try:
        frame.write_parquet(partial / DATA_FILE, compression="zstd", compression_level=1)
        if blob:
            (partial / BLOB_FILE).write_bytes(blob)
        saved = {
            "data_bytes": (partial / DATA_FILE).stat().st_size,
            "blob_bytes": len(blob),
            "meta": meta,
        }
        (partial / META_FILE).write_text(json.dumps(saved), encoding="utf-8")
        try:
            partial.replace(folder)  # fails if the entry exists
        except OSError:
            if not force and _read_meta(folder) is not None:
                return
            if folder.exists():
                shutil.rmtree(folder)
            partial.replace(folder)
    finally:
        shutil.rmtree(partial, ignore_errors=True)


# --- Housekeeping -------------------------------------------------------------------------------


def _entries(stage: str | None) -> list[Path]:
    pattern = f"{stage or '*'}/*/{META_FILE}"
    return [meta.parent for meta in settings.cache_dir.glob(pattern)]


def _interrupted() -> list[Path]:
    """Folders left behind by a process that was killed while writing."""
    return list(settings.cache_dir.glob(f"{PARTIAL_PREFIX}*"))


def cache_info() -> pl.DataFrame:
    """List saved results with their size and age, largest first.

    Remains of interrupted writes are listed under the stage "(interrupted)".
    """
    rows = [
        {
            "stage": stage,
            "key": entry.name,
            "megabytes": sum(file.stat().st_size for file in entry.iterdir()) / 1e6,
            "age_days": (time.time() - entry.stat().st_mtime) / 86400,
        }
        for stage, entry in [
            *((entry.parent.name, entry) for entry in _entries(None)),
            *(("(interrupted)", entry) for entry in _interrupted()),
        ]
    ]
    schema = {"stage": pl.String, "key": pl.String, "megabytes": pl.Float64, "age_days": pl.Float64}
    return pl.DataFrame(rows, schema=schema).sort("megabytes", descending=True)


def clear_cache(stage: str | None = None, *, older_than_days: float = 0) -> int:
    """Delete saved results, optionally for one stage or above an age. Returns the count.

    Clearing every stage also removes the remains of interrupted writes.
    """
    cutoff = time.time() - older_than_days * 86400
    candidates = _entries(stage) + (_interrupted() if stage is None else [])
    stale = [entry for entry in candidates if entry.stat().st_mtime <= cutoff]
    for entry in stale:
        shutil.rmtree(entry)
    return len(stale)
