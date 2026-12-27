"""Read a file, a frame or a Dataset as a table, for steps that do not need its columns' roles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from modelling_toolkit.core.checks import as_frame, existing_file
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.data.parse import NULL_TOKENS, parse_text_columns
from modelling_toolkit.data.readers import find_reader

Source = str | Path | pl.DataFrame | Dataset | Any


def read_source(
    source: Source, day_first: bool, notes: list[str], label: str
) -> tuple[pl.DataFrame, str]:
    """The table and a name for it, which is ``label`` for a frame. Adds to ``notes``."""
    if isinstance(source, Dataset):
        return source.frame, source.name
    if not isinstance(source, (str, Path)):
        return as_frame(source), label
    path = existing_file(source)
    reader = find_reader(path)
    frame = reader.read(path, None)
    frame = frame.rename({column: column.strip() for column in frame.columns})
    if not reader.typed:
        frame, extra = parse_text_columns(frame, null_tokens=NULL_TOKENS, day_first=day_first)
        notes += extra
    return frame, path.name.split(".")[0]
