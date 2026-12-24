"""Infer what each column is for: exposure, time, identifiers and leaked copies of the target."""

from __future__ import annotations

import re
from collections.abc import Iterable

import polars as pl

from modelling_toolkit.core.dataset import Exclusion
from modelling_toolkit.data.association import MIN_ROWS, association, target_views

AUTO = "auto"

# On the scale of a correlation. Strong but honest predictors, such as last year's value of the
# same measure, can exceed 0.9, so those are only pointed out.
LEAK_THRESHOLD = 0.98
SUSPECT_THRESHOLD = 0.90
_LEAK_SAMPLE = 200_000

_MIN_KEY_ROWS = 20
_IDENTIFIER_SHARE = 0.05  # an ID-named column needs at least this many distinct values per row
_TEXT_SHARE = 0.5

_EXPOSURE = re.compile(
    r"^((earned|policy|vehicle|car|risk)_)?(exposures?|years_exposed|vehicle_years|policy_years"
    r"|car_years|life_years)(_(years?|yrs?|days|months))?$"
)
_ID_NAME = re.compile(r"(^|_)(id|ids|key|uuid|guid|number|no|ref|reference|index)$|^id_|^row_nr$")
_TIME_YEAR = re.compile(
    r"^((accident|loss|uw|underwriting|policy|calendar|financial|fiscal|inception|renewal)_)?year$"
)
# Dates that describe the risk or happen after the event are poor choices for a time split.
_NOT_TIME = re.compile(
    r"birth|dob|expir|end|settle|clos|paid|payment|report|lodge|notif|built|manufact|cancel"
    r"|updat|modif"
)
_TIME_PREFERENCE = ("accident", "loss", "incident", "event", "inception", "effective", "start",
                    "transaction", "period", "month", "date")  # fmt: skip


def normalise(name: str) -> str:
    """Turn 'PolicyID', 'policy id' and 'IDpol' into snake case."""
    name = re.sub(r"^ID(?=[a-z])", "id_", name)
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def infer_exposure(frame: pl.DataFrame, target: str | None) -> tuple[str | None, list[str]]:
    matches = [
        name
        for name, dtype in frame.schema.items()
        if name != target
        and dtype.is_numeric()
        and _EXPOSURE.match(normalise(name))
        and (frame[name].min() or 0) >= 0
    ]
    if len(matches) == 1:
        return matches[0], [f"{matches[0]}: used as exposure, based on its name."]
    if matches:
        return None, [f"Several columns look like exposure ({', '.join(matches)}). Pass exposure=."]
    return None, []


def infer_time(frame: pl.DataFrame, target: str | None) -> tuple[str | None, list[str]]:
    dates, years = [], []
    for name, dtype in frame.schema.items():
        plain = normalise(name)
        if name == target or _NOT_TIME.search(plain) or frame[name].n_unique() < 3:
            continue
        if dtype in (pl.Date, pl.Datetime):
            dates.append(name)
        elif dtype.is_integer() and _TIME_YEAR.match(plain) and _is_calendar_year(frame[name]):
            years.append(name)
    matches = dates or years
    if not matches:
        return None, []

    def preference(name: str) -> int:
        plain = normalise(name)
        return next((i for i, word in enumerate(_TIME_PREFERENCE) if word in plain), 99)

    chosen = min(matches, key=preference)
    note = f"{chosen}: used as the time column, so splits will be by time."
    if len(matches) > 1:
        note += f" Other candidates: {', '.join(n for n in matches if n != chosen)}."
    return chosen, [note]


def _is_calendar_year(column: pl.Series) -> bool:
    low, high = column.min(), column.max()
    return low is not None and low >= 1900 and high <= 2100


def find_identifiers(
    frame: pl.DataFrame, columns: Iterable[str]
) -> tuple[dict[str, Exclusion], str | None]:
    """Find keys and near-unique text. Also return the coarsest identifier that repeats."""
    found: dict[str, Exclusion] = {}
    repeated: dict[str, int] = {}
    rows = frame.height
    if rows < _MIN_KEY_ROWS:
        return found, None
    for name in columns:
        column = frame[name]
        is_text = column.dtype in (pl.String, pl.Categorical, pl.Enum)
        if not (is_text or _is_whole(column)):
            continue
        distinct = column.drop_nulls().n_unique()
        unique = distinct == rows
        named = bool(_ID_NAME.search(normalise(name)))
        if unique and (is_text or named or _is_sequence(column)):
            found[name] = Exclusion("key", "a different value on every row, so it is a key")
        elif named and distinct > max(_IDENTIFIER_SHARE * rows, 1):
            found[name] = Exclusion("key", f"named like an identifier, {distinct:,} values")
            repeated[name] = distinct
        elif is_text and distinct > _TEXT_SHARE * rows:
            found[name] = Exclusion("text", f"text that rarely repeats, {distinct:,} values")
    return found, min(repeated, key=repeated.get) if repeated else None


def _is_whole(column: pl.Series) -> bool:
    """Integers often arrive as floats, from 1e+05 in a text file or gaps in a pandas column."""
    if column.dtype.is_float():
        return bool((column.drop_nulls() % 1 == 0).all())
    return column.dtype.is_integer()


def _is_sequence(column: pl.Series) -> bool:
    return column.max() - column.min() + 1 == len(column)


def find_leakage(
    frame: pl.DataFrame, target: str, columns: Iterable[str]
) -> tuple[dict[str, Exclusion], list[str]]:
    """Find columns that all but determine the target."""
    known = frame.filter(pl.col(target).is_not_null())
    if known.height < MIN_ROWS:
        return {}, []
    if known.height > _LEAK_SAMPLE:
        known = known.sample(_LEAK_SAMPLE, seed=0)
    views = target_views(known[target])
    found: dict[str, Exclusion] = {}
    notes: list[str] = []
    for name in columns:
        strength = association(known[name], views)
        if strength >= LEAK_THRESHOLD:
            found[name] = Exclusion(
                "leakage", f"almost determines {target} (association {strength:.3f})"
            )
        elif strength >= SUSPECT_THRESHOLD:
            notes.append(
                f"{name}: strongly associated with {target} ({strength:.3f}) and kept. "
                "Check that it is known before the outcome, or pass exclude=."
            )
    return found, notes
