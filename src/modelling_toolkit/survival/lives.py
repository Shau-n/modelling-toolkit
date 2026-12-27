"""What every survival method works from: when each row starts and stops, and how it ended."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from modelling_toolkit.core.checks import expect_columns, expect_dataset
from modelling_toolkit.core.dataset import Dataset

ONGOING = "ongoing"  # the target of a row that had not ended when it was last seen
ENTRY = "entry"  # the kind of exclusion that marks the column with the time already passed
_NOT_ENDED = {ONGOING, "no", "n", "false", "0"}
_MOST_CAUSES = 12


@dataclass(frozen=True)
class Lives:
    """Rows that are each watched from ``entry`` to ``stop``, in time since the start.

    ``cause`` is 0 for a row that was still going when last seen, and otherwise counts from 1
    through ``causes``. ``subject`` numbers the person or policy behind each row, if several rows
    can share one.
    """

    entry: np.ndarray
    stop: np.ndarray
    cause: np.ndarray
    causes: list[str]
    subject: np.ndarray | None = None

    def take(self, rows: np.ndarray) -> Lives:
        subject = None if self.subject is None else self.subject[rows]
        return Lives(self.entry[rows], self.stop[rows], self.cause[rows], self.causes, subject)

    @property
    def ended(self) -> np.ndarray:
        return self.cause > 0

    @property
    def late(self) -> bool:
        """Whether some rows were first seen after they started."""
        return bool((self.entry > 0).any())


def read_lives(
    data: Dataset, step: str, causes: list[str] | None = None
) -> tuple[Lives, pl.DataFrame]:
    """The lives in a dataset, and its usable rows in the same order.

    The target says how each row ended, the exposure how long it was watched, and a column excluded
    as "entry" how much time had passed before that. ``causes`` keeps the numbering of a fit.
    """
    expect_dataset(data, step)
    roles = data.roles
    if roles.target is None or roles.exposure is None:
        raise ValueError(
            f"{step} needs to know how each row ended and how long it lasted. Use MakeLifetimes, "
            'or LoadData(source, target="<ended>", exposure="<time>").'
        )
    frame = data.frame
    frame = frame.filter(
        pl.col(roles.target).is_not_null(), pl.col(roles.exposure).cast(pl.Float64) > 0
    )
    if frame.is_empty():
        raise ValueError("No row has both an ending (or that it is ongoing) and a time above zero.")
    cause, causes = _read_causes(frame[roles.target], causes)
    entry = np.zeros(frame.height)
    if (name := entry_column(data)) is not None:
        entry = frame[name].cast(pl.Float64).fill_null(0.0).to_numpy()
        if entry.min() < 0:
            raise ValueError(f"{name} is negative on some rows. It is the time already passed.")
    stop = entry + frame[roles.exposure].cast(pl.Float64).to_numpy()
    subject = None
    if roles.group is not None and frame[roles.group].drop_nulls().is_duplicated().any():
        names = frame[roles.group].cast(pl.String)
        alone = pl.Series([f"\x00row {i}" for i in range(frame.height)])
        names = names.to_frame("name").select(pl.coalesce("name", alone)).to_series()
        subject = (names.rank("dense") - 1).to_numpy().astype(int)
    return Lives(entry, stop, cause, causes, subject), frame


def entry_column(data: Dataset) -> str | None:
    return next((n for n, item in data.roles.excluded.items() if item.kind == ENTRY), None)


def _read_causes(target: pl.Series, known: list[str] | None) -> tuple[np.ndarray, list[str]]:
    name = target.name
    if target.dtype == pl.Boolean:
        target = target.cast(pl.Int8)
    if target.dtype.is_numeric():
        if not target.is_in([0, 1]).all():
            raise ValueError(
                f"{name} must be 1 for a row that ended and 0 for one still going, or name how "
                f'each one ended, with "{ONGOING}" for the rest. It has '
                f"{target.unique()[:5].to_list()}."
            )
        found = target.to_numpy().astype(int)
        if known is not None and known != [name]:
            raise ValueError(
                f"The model knows the endings {', '.join(known)}, but this has 0 or 1."
            )
        return found, [name]
    text = target.cast(pl.String).str.strip_chars()
    going = text.str.to_lowercase().is_in(list(_NOT_ENDED))
    ends = text.filter(~going)
    # One ending called "yes" is better known by the name of its column.
    plain = ends.str.to_lowercase().is_in(["yes", "y", "true", "1", "ended"]).all()
    if plain and len(ends):
        text, ends = (
            pl.select(pl.when(going).then(text).otherwise(pl.lit(name))).to_series(),
            [name],
        )
    causes = known or pl.Series(ends, dtype=pl.String).value_counts().sort(
        ["count", pl.nth(0)], descending=[True, False]
    ).to_series(0).to_list()  # fmt: skip
    if len(causes) > _MOST_CAUSES:
        raise ValueError(
            f"{name} has {len(causes)} kinds of ending, and at most {_MOST_CAUSES} can be used. "
            "Group the rare ones together."
        )
    if unknown := sorted(set(ends) - set(causes)):
        raise ValueError(f"The model was not fitted on these endings: {', '.join(unknown[:5])}.")
    codes = text.replace_strict(causes, list(range(1, len(causes) + 1)), default=0)
    return pl.select(pl.when(going).then(0).otherwise(codes)).to_series().to_numpy(), causes


def find_cause(cause: str | None, causes: list[str]) -> int | None:
    """The number of an ending, from 1, or None if none was named."""
    if cause is None:
        return None
    expect_columns([cause], causes)
    return causes.index(cause) + 1


def cause_or_only(cause: str | None, causes: list[str]) -> int:
    """The number of the ending meant, which must be named if there are several."""
    if cause is None and len(causes) > 1:
        raise ValueError(f"There are several endings. Pass cause= one of {', '.join(causes)}.")
    return find_cause(cause, causes) or 1


@dataclass(frozen=True)
class Pieces:
    """Rows cut wherever they cross a time in ``cuts``. ``row`` is where each piece came from."""

    row: np.ndarray
    band: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    cause: np.ndarray


def cut_lives(lives: Lives, cuts: np.ndarray) -> Pieces:
    """Cut each row at the times it crosses. An ending belongs to the last piece.

    Band ``b`` runs from just after ``cuts[b - 1]`` up to and including ``cuts[b]``.
    """
    first = np.searchsorted(cuts, lives.entry, side="right")
    last = np.searchsorted(cuts, lives.stop, side="left")
    count = last - first + 1
    row = np.repeat(np.arange(len(count)), count)
    place = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)
    band = first[row] + place
    edges = np.concatenate([[0.0], cuts, [np.inf]])
    start = np.maximum(edges[band], lives.entry[row])
    stop = np.minimum(edges[band + 1], lives.stop[row])
    return Pieces(row, band, start, stop, np.where(band == last[row], lives.cause[row], 0))


def cut_evenly(times: np.ndarray, bands: int) -> np.ndarray:
    """Times that share out the endings evenly. Fewer than ``bands`` if many end at one time."""
    if not len(times):
        return np.zeros(0)
    cuts = np.unique(np.quantile(times, np.arange(1, bands) / bands, method="nearest"))
    return cuts[cuts < times.max()]
