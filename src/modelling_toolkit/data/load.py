"""LoadData: read a file once, then reload it from the cache."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

from modelling_toolkit.core.cache import LIBRARIES, fingerprint_file, fingerprint_frame, run_stage
from modelling_toolkit.core.dataset import Dataset, Exclusion, Roles, stage_meta
from modelling_toolkit.core.settings import announce
from modelling_toolkit.data.parse import NULL_TOKENS, parse_text_columns
from modelling_toolkit.data.profile import profile_frame
from modelling_toolkit.data.readers import find_reader
from modelling_toolkit.data.roles import (
    AUTO,
    find_copies,
    find_identifiers,
    infer_exposure,
    infer_time,
)

CODE = ("core", "data")


def LoadData(
    source: str | Path | pl.DataFrame | Any,
    target: str | None = None,
    *,
    exposure: str | None = AUTO,
    time: str | None = AUTO,
    group: str | None = AUTO,
    exclude: Sequence[str] = (),
    keep: Sequence[str] = (),
    sheet: str | None = None,
    null_values: Sequence[str] = (),
    day_first: bool = True,
    name: str | None = None,
    force: bool = False,
) -> Dataset:
    """Load a data file (or a polars or pandas frame) and work out what its columns are for.

    Args:
        source: a path to a CSV, TSV, Excel, Parquet, Feather, JSON, SAS, SPSS or Stata file,
            or a frame.
        target: the column to predict. This is the one thing worth always naming: without it
            there is no leakage check. Exact copies of the target are excluded here, and
            ``SplitData`` asks about other suspiciously strong predictors.
        exposure, time, group: inferred by default. Pass a column name to choose one, or None
            to have none.
        exclude: columns that must not be used as features.
        keep: columns that must stay features, whatever the key and leakage checks say. A kept
            identifier is used as a category, never as a number.
        sheet: the Excel sheet to read. The default is the first.
        null_values: extra text values that mean missing, on top of blanks, NA, NULL and NaN.
        day_first: read 01/02/2024 as 1 February when a column's values allow both readings.
        name: a label for messages. The default is the file name.
        force: ignore the cache and read the source again.
    """
    exclude, keep = [_as_list(value) for value in (exclude, keep)]
    null_tokens = (*NULL_TOKENS, *_as_list(null_values))

    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"No file at {path.absolute()}")
        reader = find_reader(path)
        origin = [path.suffixes, fingerprint_file(path, force=force)]
        libraries = (*LIBRARIES, reader.library) if reader.library else LIBRARIES
        label = name or path.name.split(".")[0]

        def read() -> tuple[pl.DataFrame, list[str]]:
            frame = _strip_names(reader.read(path, sheet))
            if reader.typed:
                return frame, []
            return parse_text_columns(frame, null_tokens=null_tokens, day_first=day_first)

    else:
        given = source if isinstance(source, pl.DataFrame) else pl.from_pandas(source)
        origin = ["frame", fingerprint_frame(given)]
        libraries = LIBRARIES
        label = name or "data"

        def read() -> tuple[pl.DataFrame, list[str]]:
            return _strip_names(given), []

    def compute() -> tuple[pl.DataFrame, dict[str, Any]]:
        frame, notes = read()
        if frame.is_empty():
            raise ValueError(f"{label} has no rows.")
        roles, role_notes = _assign_roles(frame, target, exposure, time, group, exclude, keep)
        notes += role_notes
        if duplicates := int(frame.is_duplicated().sum()):
            notes.append(f"{duplicates:,} rows are exact copies of another row, and were kept.")
        return frame, stage_meta(frame, roles, notes, profile_frame(frame))

    options = [target, exposure, time, group, exclude, keep, sheet, null_tokens, day_first]
    artefact = run_stage(
        "load", [origin, options], compute, code=CODE, libraries=libraries, force=force
    )
    data = Dataset.from_artefact(artefact, name=label, stage="loaded")
    announce(f"{'Reloaded from cache' if artefact.hit else 'Loaded'}: {data!r}")
    return data


def _as_list(value: str | Sequence[str]) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def _strip_names(frame: pl.DataFrame) -> pl.DataFrame:
    stripped = [name.strip() for name in frame.columns]
    return frame.rename(dict(zip(frame.columns, stripped, strict=True)))


def _assign_roles(
    frame: pl.DataFrame,
    target: str | None,
    exposure: str | None,
    time: str | None,
    group: str | None,
    exclude: list[str],
    keep: list[str],
) -> tuple[Roles, list[str]]:
    chosen = [name for name in (target, exposure, time, group) if name not in (None, AUTO)]
    if unknown := [name for name in (*chosen, *exclude, *keep) if name not in frame.columns]:
        raise ValueError(f"Not in the data: {unknown}. Columns: {frame.columns}")
    if both := sorted(set(exclude) & set(keep)):
        raise ValueError(f"In both exclude and keep: {both}")

    notes: list[str] = []
    unassigned = frame.drop({*chosen, *exclude, *keep} - {target})
    if exposure == AUTO:
        exposure, extra = infer_exposure(unassigned, target)
        notes += extra
    if time == AUTO:
        time, extra = infer_time(unassigned, target)
        notes += extra

    reserved = {target, exposure, time, *exclude, *keep}
    candidates = [name for name in frame.columns if name not in reserved]
    identifiers, repeated, extra = find_identifiers(frame, candidates)
    if group == AUTO:
        group = repeated
    elif group is not None and group not in reserved:
        identifiers[group] = Exclusion("key", "chosen as the group")
        extra = [note for note in extra if not note.startswith(f"Decision needed on {group}:")]
    notes += extra

    leaks: dict[str, Exclusion] = {}
    if target is None:
        notes.append("No target named, so there was no leakage check.")
    else:
        candidates = [name for name in candidates if name not in identifiers]
        leaks = find_copies(frame, target, candidates)

    excluded = {name: Exclusion("user", "excluded by you") for name in exclude}
    roles = Roles(target, exposure, time, group, excluded, tuple(keep))
    return roles.excluding(identifiers | leaks), notes
