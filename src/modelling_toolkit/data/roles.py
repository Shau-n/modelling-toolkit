"""Infer what each column is for: exposure, time, identifiers and copies of the target."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.dataset import Exclusion
from modelling_toolkit.data.association import MIN_ROWS, TargetViews, is_copy, strength

AUTO = "auto"

# Above either of these, a column alone predicts the target so well that it may have been recorded
# afterwards. Only the user can tell, because honest predictors, such as last year's premium, can be
# just as strong. So these columns are asked about, never dropped.
ASK_ASSOCIATION = 0.90
ASK_AUC = 0.90
_MOST_QUESTIONS = 5
_STRENGTH_SAMPLE = 200_000

_MIN_KEY_ROWS = 20
_IDENTIFIER_SHARE = 0.05  # an ID-named column needs at least this many distinct values per row
_TEXT_SHARE = 0.5

_EXPOSURE = re.compile(
    r"^((earned|policy|vehicle|car|risk)_)?(exposures?|years_exposed|vehicle_years|policy_years"
    r"|car_years|life_years)(_(years?|yrs?|days|months))?$"
)
# "policy_id" is certainly an identifier. "policy_number" is one only because of the first word,
# while "claims_no" and "price_index" may well be quantities.
_ID_NAME = re.compile(r"(^|_)(ids?|key|uuid|guid)$|^id_|^row_nr$")
_NUMBER_NAME = re.compile(r"(^|_)(number|no|ref|reference|index)$")
# Things whose rows must stay on one side of a split, because their history repeats.
_ENTITY = re.compile(
    r"(^|_)(policy|policyholder|pol|customer|cust|client|member|insured|person|patient|subject"
    r"|account|contract|household|user|employee|driver|claimant|claim)(_|$)"
)
_BARE_ID = re.compile(r"^(row_)?(ids?|key|uuid|guid)$")
_MIN_ENTITIES = 20
_TIME_YEAR = re.compile(
    r"^((accident|loss|uw|underwriting|policy|calendar|financial|fiscal|inception|renewal)_)?year$"
)
# Dates that describe the risk or happen after the event are poor choices for a time split.
_NOT_TIME = re.compile(
    r"birth|dob|expir|end|settle|clos|paid|payment|report|lodge|notif|built|manufact|cancel"
    r"|updat|modif"
)
_FIXED_DATE = re.compile(r"birth|dob|built|manufact")
_TIME_PREFERENCE = ("accident", "loss", "incident", "event", "inception", "effective", "start",
                    "transaction", "period", "month", "date")  # fmt: skip

_AGE = re.compile(r"(^|_)age(_|$)")
_ONLY_AGE = re.compile(
    r"^age(_(in_)?(years?|yrs?|group|band|bracket|range|class|category|cat|bin))?$"
)
_PERSON = re.compile(r"(^|_)(driv|driver|insured|customer|person|holder|policyholder|client"
                     r"|patient|member|owner|applicant|claimant)(_|$)")  # fmt: skip
_THING = re.compile(r"(^|_)(veh|vehicle|car|building|property|house|home|roof|policy)(_|$)")
# Australian discrimination law protects all of these. Insurers may use age, sex and disability with
# data to support it, but federal law has no such exemption for the first group.
_NO_EXEMPTION = re.compile(
    r"(^|_)(race|ethnic\w*|nationality|national_origin|ancestry|indigenous|aboriginal|immigra\w*"
    r"|birth_country|birthplace|marital|mari_stat|marriage|married|relationship_status"
    r"|pregnan\w*|breastfeeding|sexuality|sexual_orientation|gender_identity|intersex"
    r"|family_responsibilit\w*)(_|$)|(country|place)_of_birth"
)
_EXEMPTION = re.compile(
    r"(^|_)(sex|gender|disab\w*|dob|yob|birth_?(date|day|year)|(date|year)_of_birth)(_|$)"
)


def normalise(name: str) -> str:
    """Turn 'PolicyID', 'policy id' and 'IDpol' into snake case."""
    name = re.sub(r"^ID(?=[a-z])", "id_", name)
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def infer_exposure(frame: pl.DataFrame, target: str | None) -> tuple[str | None, list[str]]:
    named = [
        name
        for name, dtype in frame.schema.items()
        if name != target and dtype.is_numeric() and _EXPOSURE.match(normalise(name))
    ]
    matches = [name for name in named if (frame[name].min() or 0) >= 0]
    if len(matches) == 1:
        return matches[0], [f"{matches[0]}: used as exposure, based on its name."]
    if matches:
        return None, [f"Several columns look like exposure ({', '.join(matches)}). Pass exposure=."]
    if named:
        below = int((frame[named[0]] < 0).sum())
        return None, [
            f"{named[0]}: looks like exposure, but is below 0 on {below:,} rows, so it is an "
            "ordinary feature. Correct those rows, or pass exposure= to leave them out."
        ]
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


def ask_about_dates(frame: pl.DataFrame, features: list[str], time: str) -> list[str]:
    """Point out dates used as features that keep rising, so that new rows are outside training."""
    return [
        f"{name}: a second date. New rows will have later ones than any in training, so a model "
        f"learns little from it. Replace it with the days since {time}, or exclude it."
        for name in features
        if frame.schema[name] in (pl.Date, pl.Datetime) and not _FIXED_DATE.search(normalise(name))
    ]


def _is_calendar_year(column: pl.Series) -> bool:
    low, high = column.min(), column.max()
    return low is not None and low >= 1900 and high <= 2100


def find_identifiers(
    frame: pl.DataFrame, columns: Iterable[str]
) -> tuple[dict[str, Exclusion], str | None, list[str]]:
    """Find identifiers and near-unique text.

    Returns the columns to exclude, the identifier to group splits by, and decisions for the user.
    """
    found: dict[str, Exclusion] = {}
    entities: dict[str, int] = {}
    others: dict[str, int] = {}
    notes: list[str] = []
    rows = frame.height
    if rows < _MIN_KEY_ROWS:
        return found, None, notes
    for name in columns:
        column = frame[name]
        is_text = column.dtype in (pl.String, pl.Categorical, pl.Enum)
        if not (is_text or _is_whole(column)):
            continue
        plain = normalise(name)
        distinct = column.drop_nulls().n_unique()
        varied = distinct > max(_IDENTIFIER_SHARE * rows, 1)
        named = bool(_ID_NAME.search(plain))
        numbered = bool(_NUMBER_NAME.search(plain))
        entity = bool(_BARE_ID.search(plain) or _ENTITY.search(plain)) and (named or numbered)
        if distinct == rows and (is_text or named or numbered or _is_sequence(column)):
            found[name] = Exclusion("key", "a different value on every row, so it is a key")
        elif (named or numbered) and varied or entity and distinct >= _MIN_ENTITIES:
            found[name] = Exclusion("key", f"named like an identifier, {distinct:,} values")
            (entities if entity else others)[name] = distinct
        elif named and distinct > 2:  # two values make a flag, not an identifier
            found[name] = Exclusion(
                "undecided", f"an identifier with only {distinct:,} values, which could be a factor"
            )
            notes.append(
                f"Decision needed on {name}: it is left out for now. To use it as a category, "
                f"pass keep={[name]}. To keep each one's rows on one side of the split, pass "
                f"group={name!r}. To settle leaving it out, pass exclude={[name]}."
            )
        elif is_text and distinct > _TEXT_SHARE * rows:
            found[name] = Exclusion(
                "text",
                f"text that rarely repeats, {distinct:,} values. + features can use its words",
            )
    repeated = entities or others
    # The coarsest one, because a customer can hold several policies.
    return found, min(repeated, key=repeated.get) if repeated else None, notes


def is_identifier_name(name: str) -> bool:
    plain = normalise(name)
    numbered = _NUMBER_NAME.search(plain) and _ENTITY.search(plain)
    return bool(_ID_NAME.search(plain) or numbered)


def is_personal_age(name: str) -> bool:
    """Whether a name is that of a person's age, and not a vehicle's or a building's."""
    plain = normalise(name)
    if _ONLY_AGE.search(plain):
        return True
    return bool(_AGE.search(plain) and _PERSON.search(plain) and not _THING.search(plain))


def find_protected(columns: Iterable[str]) -> tuple[list[str], list[str]]:
    """Columns that discrimination law may protect, by name.

    Those with no exemption for insurance come first, then those with one.
    """
    without, others = [], []
    for name in columns:
        plain = normalise(name)
        if _NO_EXEMPTION.search(plain):
            without.append(name)
        elif _EXEMPTION.search(plain) or is_personal_age(name):
            others.append(name)
    return without, others


def describe_protected(columns: Iterable[str]) -> list[str]:
    without, others = find_protected(columns)
    notes = []
    if without:
        notes.append(
            f"{', '.join(without)}: Australian discrimination law protects this, with no exemption "
            "for insurance in federal law, whatever the data shows. Exclude it, or get legal "
            "advice before using it (docs/professional_guidance.md)."
        )
    if others:
        notes.append(
            f"{', '.join(others)}: Australian discrimination law protects this. The exemptions for "
            "insurers are limited and rest on reliable data, so keep the evidence "
            "(docs/professional_guidance.md)."
        )
    return notes


def _is_whole(column: pl.Series) -> bool:
    """Integers often arrive as floats, from 1e+05 in a text file or gaps in a pandas column."""
    if column.dtype.is_float():
        return bool((column.drop_nulls() % 1 == 0).all())
    return column.dtype.is_integer()


def _is_sequence(column: pl.Series) -> bool:
    return column.max() - column.min() + 1 == len(column)


def find_copies(frame: pl.DataFrame, target: str, columns: Iterable[str]) -> dict[str, Exclusion]:
    """Find columns that repeat the target exactly, in any coding."""
    known = frame.filter(pl.col(target).is_not_null())
    reason = f"gives away {target} exactly, so it is a copy or was recorded afterwards"
    return {
        name: Exclusion("leakage", reason)
        for name in columns
        if is_copy(known[name], known[target])
    }


def rank_predictors(
    frame: pl.DataFrame, target: str, columns: Iterable[str]
) -> list[dict[str, Any]]:
    """Score how well each column alone predicts the target, strongest first.

    Call this on training rows only: what it shows influences which features are chosen.
    """
    known = frame.filter(pl.col(target).is_not_null())
    if known.height < MIN_ROWS or known[target].n_unique() < 2:
        return []
    if known.height > _STRENGTH_SAMPLE:
        known = known.sample(_STRENGTH_SAMPLE, seed=0)
    views = TargetViews.of(known[target])
    rows = []
    for name in columns:
        association, auc = strength(known[name], views, np.random.default_rng(0))
        if association is not None or auc is not None:
            rows.append({"column": name, "association": association, "auc": auc})
    return sorted(rows, key=lambda row: -max(row["association"] or 0, 2 * (row["auc"] or 0.5) - 1))


def ask_about(ranked: list[dict[str, Any]], target: str, settled: Iterable[str]) -> list[str]:
    """Ask whether the strongest predictors were known in time, except those already settled."""
    settled = set(settled)
    doubtful = [
        row
        for row in ranked
        if row["column"] not in settled
        and ((row["association"] or 0) >= ASK_ASSOCIATION or (row["auc"] or 0) >= ASK_AUC)
    ]
    if not doubtful:
        return []
    listed = ", ".join(describe_strength(row) for row in doubtful[:_MOST_QUESTIONS])
    more = len(doubtful) - _MOST_QUESTIONS
    if more > 0:
        listed += f" and {more} more (see strongest)"
    return [
        f"Decision needed: was this known before {target}? Alone, these predict it very well: "
        f"{listed}. They are kept for now. In LoadData, pass exclude= for any that were not "
        "known, and keep= for the rest to settle this."
    ]


def describe_strength(row: dict[str, Any]) -> str:
    scores = {"association": row["association"], "AUC": row["auc"]}
    known = [f"{name} {value:.3f}" for name, value in scores.items() if value is not None]
    return f"{row['column']} ({', '.join(known)})"
