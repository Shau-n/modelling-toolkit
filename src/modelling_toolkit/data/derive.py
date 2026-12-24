"""Rebuild a Dataset after the user has changed its table."""

from __future__ import annotations

import polars as pl

from modelling_toolkit.core.cache import fingerprint, fingerprint_frame
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.data.roles import find_identifiers, find_leakage


def derive(data: Dataset, frame: pl.DataFrame) -> Dataset:
    """Carry roles over to a changed table, and check the columns that were added."""
    roles = data.roles.limited_to(frame.columns)
    added = [name for name in frame.columns if name not in data.columns]
    notes: list[str] = []
    found, _ = find_identifiers(frame, added)
    if roles.target is not None:
        rest = [name for name in added if name not in found]
        leaks, notes = find_leakage(frame, roles.target, rest)
        found |= leaks
    roles = roles.excluding(found)
    return Dataset(
        name=data.name,
        stage=data.stage,
        fingerprint=fingerprint(data.fingerprint, fingerprint_frame(frame)),
        roles=roles,
        n_rows=frame.height,
        columns=frame.columns,
        notes=[*data.notes, *notes],
        frame=frame,
    )
