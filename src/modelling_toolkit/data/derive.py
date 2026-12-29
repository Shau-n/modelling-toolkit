"""Rebuild a Dataset after the user has changed its table."""

from __future__ import annotations

import polars as pl

from modelling_toolkit.core.cache import fingerprint, fingerprint_frame
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.data.roles import (
    ask_about,
    find_copies,
    find_identifiers,
    rank_predictors,
)


def derive(data: Dataset, frame: pl.DataFrame) -> Dataset:
    """Carry roles over to a changed table, and check columns that were added or overwritten."""
    roles = data.roles.limited_to(frame.columns)
    before = data.frame
    features = set(data.features)
    changed = [
        name
        for name in frame.columns
        if name not in before.columns
        or (name in features and not frame[name].equals(before[name], check_dtypes=True))
    ]
    found, _, notes = find_identifiers(frame, changed)
    if roles.target is not None:
        rest = [name for name in changed if name not in found]
        found |= find_copies(frame, roles.target, rest)
        if data.stage == "train":  # otherwise SplitData will do this, on training rows
            rest = [name for name in rest if name not in found]
            notes += ask_about(rank_predictors(frame, roles.target, rest), roles.target, roles.keep)
    roles = roles.excluding(found)
    derived = Dataset(
        name=data.name,
        stage=data.stage,
        fingerprint=fingerprint(data.fingerprint, fingerprint_frame(frame)),
        roles=roles,
        n_rows=frame.height,
        columns=frame.columns,
        notes=[*data.notes, *notes],
        frame=frame,
        split=data._split,
    )
    if found or notes:
        announce(f"Changed: {derived.describe(since=data)}")
    return derived
