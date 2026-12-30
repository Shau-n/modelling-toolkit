"""The Dataset object that every stage takes and returns."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Unpack

import polars as pl

from modelling_toolkit.charts.options import ChartOptions
from modelling_toolkit.core.cache import Artefact, read_frame

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart


@dataclass(frozen=True)
class Exclusion:
    """Why a column is kept out of the model."""

    kind: str  # "key", "text", "leakage", "constant", "undecided", "saved" or "user"
    reason: str


@dataclass(frozen=True)
class Roles:
    """What each special column is for. Anything without a role is a feature."""

    target: str | None = None
    exposure: str | None = None
    time: str | None = None
    group: str | None = None  # a repeated identifier, kept on one side of a split
    excluded: dict[str, Exclusion] = field(default_factory=dict)
    keep: tuple[str, ...] = ()  # columns the user has said must stay features

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Roles:
        """Roles from the form that they are saved in."""
        excluded = {name: Exclusion(**item) for name, item in data["excluded"].items()}
        return cls(**{**data, "excluded": excluded, "keep": tuple(data["keep"])})

    def excluding(self, extra: dict[str, Exclusion]) -> Roles:
        """Add exclusions, leaving existing ones and the columns in ``keep`` alone."""
        allowed = {name: item for name, item in extra.items() if name not in self.keep}
        return replace(self, excluded={**allowed, **self.excluded})

    def limited_to(self, columns: Iterable[str]) -> Roles:
        """Forget roles whose column no longer exists."""
        present = set(columns)
        single = {
            role: name if (name := getattr(self, role)) in present else None
            for role in ("target", "exposure", "time", "group")
        }
        excluded = {name: item for name, item in self.excluded.items() if name in present}
        return replace(self, **single, excluded=excluded)


class Dataset:
    """A table plus the roles of its columns and a fingerprint of its contents.

    The table is read from the cache only when ``frame`` is first used, so stages that are
    already cached cost almost nothing.
    """

    def __init__(
        self,
        *,
        name: str,
        stage: str,
        fingerprint: str,
        roles: Roles,
        n_rows: int,
        columns: list[str],
        notes: list[str] | None = None,
        profile: list[dict[str, Any]] | None = None,
        frame: pl.DataFrame | None = None,
        loader: Callable[[], pl.DataFrame] | None = None,
        strongest: list[dict[str, Any]] | None = None,
        split: Any = None,
    ) -> None:
        if frame is None and loader is None:
            raise ValueError("A Dataset needs a frame or a loader.")
        self.name = name
        self.stage = stage
        self.fingerprint = fingerprint
        self.roles = roles
        self.n_rows = n_rows
        self.columns = columns
        self.notes: list[str] = notes or []
        self._profile = profile
        self._frame = frame
        self._loader = loader
        self._strongest = strongest
        self._split = split  # how ``SplitData`` made this part, to split another table alike

    @classmethod
    def from_artefact(cls, artefact: Artefact, *, name: str, stage: str) -> Dataset:
        """A dataset from the saved result of a step."""
        meta = artefact.meta
        return cls(
            name=name,
            stage=stage,
            fingerprint=artefact.key,
            roles=Roles.from_dict(meta["roles"]),
            n_rows=meta["n_rows"],
            columns=meta["columns"],
            notes=meta["notes"],
            profile=meta["profile"],
            frame=artefact.frame,
            loader=partial(read_frame, artefact.path) if artefact.path else None,
        )

    @property
    def frame(self) -> pl.DataFrame:
        """The table, as a cheap copy: changing it in place does not change this Dataset."""
        if self._frame is None:
            self._frame = self._loader()
        return self._frame.clone()

    @property
    def features(self) -> list[str]:
        """Columns a model may use."""
        roles = self.roles
        reserved = {roles.target, roles.exposure, roles.time, *roles.excluded}
        return [name for name in self.columns if name not in reserved]

    @property
    def profile(self) -> pl.DataFrame:
        """One row per column: type, missing share, distinct values, range and role."""
        from modelling_toolkit.data.profile import profile_frame

        if self._profile is None:
            self._profile = profile_frame(self.frame)
        rows = [{**row, "role": self._role_of(row["column"])} for row in self._profile]
        return pl.DataFrame(rows, infer_schema_length=None)

    @property
    def strongest(self) -> pl.DataFrame | None:
        """How well each feature alone predicts the target, strongest first.

        Only the training set has this, so that test and holdout rows cannot guide your choices.
        """
        if self._strongest is None:
            return None
        schema = {"column": pl.String, "association": pl.Float64, "auc": pl.Float64}
        return pl.DataFrame(self._strongest, schema=schema)

    @property
    def open_decisions(self) -> list[str]:
        """Questions that the data could not settle and you have not answered."""
        return [note for note in self.notes if note.startswith("Decision needed")]

    def save_decisions(self, path: str | Path) -> Path:
        """Write what each column is for to a readable file, replacing any that is there.

        Edit it to change or settle a decision, and pass it to ``LoadData`` for the next extract.
        Call this on the result of ``LoadData``, before adding columns of your own.
        """
        from modelling_toolkit.data.decisions import write_decisions

        return write_decisions(self, path)

    def with_frame(self, frame: pl.DataFrame) -> Dataset:
        """Return a new Dataset after your own feature engineering.

        Roles carry over, and columns you added or overwrote are checked for keys and
        copies of the target.
        """
        from modelling_toolkit.data.derive import derive

        return derive(self, frame)

    # Every chart takes the options in docs/charts.md. docs/data.md shows what each one is for.

    def plot(self, columns: Sequence[str] | None = None, **options: Unpack[ChartOptions]) -> Chart:
        """Every column at a glance: its shape, range, share missing and distinct values."""
        from modelling_toolkit.data import plots, summaries

        chosen = None if columns is None else summaries.check_columns(self, columns)
        return plots.plot_overview(self, chosen, options=options)

    def plot_column(
        self, column: str, *, log: bool | None = None, **options: Unpack[ChartOptions]
    ) -> Chart:
        """How one column is spread. ``log=None`` uses a log scale if there is a long tail."""
        from modelling_toolkit.data import plots, summaries

        summaries.check_columns(self, [column])
        return plots.plot_spread(self, column, log, options=options)

    def plot_target(self, column: str, bins: int = 10, **options: Unpack[ChartOptions]) -> Chart:
        """How the target moves with one factor, before any model. Not for test or holdout sets."""
        from modelling_toolkit.data import plots, summaries

        summaries.check_target(self, column, bins)
        return plots.plot_target(self, column, bins, options=options)

    def plot_missing(self, **options: Unpack[ChartOptions]) -> Chart:
        """Where values are missing, along time or the file, and which columns share their gaps."""
        from modelling_toolkit.data.plots import plot_missing

        return plot_missing(self, options=options)

    def plot_related(self, **options: Unpack[ChartOptions]) -> Chart:
        """Which features carry the same information, from 0 for none to 1 for all."""
        from modelling_toolkit.data.plots import plot_related

        return plot_related(self, options=options)

    def plot_mix(
        self,
        other: Dataset | None = None,
        columns: Sequence[str] | None = None,
        bins: int = 5,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """What has changed between this set and another, or between earlier and later rows."""
        from modelling_toolkit.data import plots, summaries

        if columns is not None:
            for each in (self, *([other] if other is not None else [])):
                columns = summaries.check_columns(each, columns)
        return plots.plot_mix(self, other, columns, bins, options=options)

    def _role_of(self, column: str) -> str:
        for role in ("target", "exposure", "time"):
            if getattr(self.roles, role) == column:
                return role
        if column in self.roles.excluded:
            return f"excluded ({self.roles.excluded[column].kind})"
        return "feature"

    def __len__(self) -> int:
        return self.n_rows

    def __repr__(self) -> str:
        return self.describe()

    def describe(self, since: Dataset | None = None) -> str:
        """Summarise the dataset, leaving out roles, exclusions and notes already in ``since``."""
        roles = self.roles
        named = {
            role: getattr(roles, role)
            for role in ("target", "exposure", "time", "group")
            if getattr(roles, role) != (getattr(since.roles, role) if since else None)
        }
        known = set(since.roles.excluded) if since else set()
        told = set(since.notes) if since else set()
        lines = [
            f"{self.name} ({self.stage}), {self.n_rows:,} rows, {len(self.features)} features",
            *(f"  {role}: {column}" for role, column in named.items()),
        ]
        lines += [
            f"  excluded {name}: {item.reason}"
            for name, item in roles.excluded.items()
            if name not in known
        ]
        lines += [f"  note: {note}" for note in self.notes if note not in told]
        return "\n".join(lines)


def stage_meta(
    frame: pl.DataFrame, roles: Roles, notes: list[str], profile: list[dict[str, Any]]
) -> dict[str, Any]:
    """The metadata that ``Dataset.from_artefact`` reads back."""
    return {
        "roles": asdict(roles),
        "n_rows": frame.height,
        "columns": frame.columns,
        "notes": notes,
        "profile": profile,
    }
