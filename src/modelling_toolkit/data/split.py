"""SplitData: reproducible training, test and holdout sets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cached_property, partial
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import Artefact, fingerprint, read_frame, run_stage
from modelling_toolkit.core.checks import expect_dataset, expect_one_of
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.data.clean import MISSING_SUFFIX
from modelling_toolkit.data.roles import ask_about, describe_strength, rank_predictors

CODE = ("core", "data")
PARTS = ("train", "test", "holdout")
METHODS = ("auto", "time", "group", "random")
_GOLDEN = (5**0.5 - 1) / 2
# Rows with the same features are taken for repeats of one risk if at least this share of all
# combinations is distinct. With few or broad features, they are only alike.
_LEAST_DISTINCT = 0.5
_LEAST_REPEATED = 0.01  # with fewer rows like another, results hardly depend on where they go
_LARGEST_REPEAT = 0.05  # a larger share of rows in one combination could not be shared out


@dataclass(frozen=True)
class _Plan:
    method: str
    column: str | None
    note: str | None = None
    repeats: np.ndarray | None = None  # from ``find_repeats``, for a random split


def SplitData(
    data: Dataset,
    *,
    test: float = 0.2,
    holdout: float = 0.2,
    method: str = "auto",
    seed: int | None = None,
    force: bool = False,
) -> tuple[Dataset, Dataset, Dataset]:
    """Split into training, test and holdout sets.

    With ``method="auto"`` the split is:

    * by time, if there is a time column: test is later than training, and holdout is latest.
      Rows sharing a time value stay together.
    * otherwise by group, if an identifier repeats: all rows of a policy or customer stay
      together. Membership depends only on the identifier and the seed, so it does not change
      when rows are added.
    * otherwise random, balanced on the target. Rows with the same value in every feature stay
      together, because they are often one risk recorded twice, and a model tested on a risk that
      it was fitted on looks better than it is. ``method="random"`` splits them too.

    The training set also gets ``strongest``, a ranking of how well each feature alone predicts
    the target. Any that do so suspiciously well are printed as a decision for you.

    Compare models on the test set. Keep the holdout for one final check.

    Args:
        data: the result of ``CleanData``.
        test, holdout: shares of rows. The rest is training data.
        method: "auto", "time", "group" or "random".
        seed: the default is ``settings.seed``. Not used when splitting by time.
        force: ignore the cache.
    """
    expect_dataset(data, "SplitData")
    if test <= 0 or holdout <= 0 or test + holdout >= 1:
        raise ValueError("test and holdout must be positive and sum to less than 1.")
    expect_one_of("method", method, METHODS)
    seed = settings.seed if seed is None else seed
    cuts = (1 - test - holdout, 1 - holdout)

    def compute() -> tuple[pl.DataFrame, dict[str, Any]]:
        frame = data.frame
        plan = choose_method(frame, data, method)
        parts = _assign(frame, data, plan, cuts, seed)
        if len(np.unique(parts)) < len(PARTS):
            raise ValueError("A split came out empty: there is too little data for these shares.")
        summary = _summarise(frame, data, parts, plan)
        meta = {"method": plan.method, "column": plan.column, "summary": summary, "note": plan.note}
        target = data.roles.target
        if target is not None:
            candidates = [n for n in data.features if not n.endswith(MISSING_SUFFIX)]
            train_rows = frame.filter(pl.Series(parts == 0))
            meta["strongest"] = rank_predictors(train_rows, target, candidates)
            meta["questions"] = ask_about(meta["strongest"], target, data.roles.keep)
        return pl.DataFrame({"part": parts}), meta

    inputs = [data.fingerprint, cuts, method, seed]
    artefact = run_stage("split", inputs, compute, code=CODE, force=force)
    meta = artefact.meta
    if meta["note"]:
        announce(meta["note"])
    source = f" on {meta['column']}" if meta["column"] else ""
    verb = "Reloaded split from cache" if artefact.hit else "Split"
    announce(f"{verb}: {data.name!r}, {meta['method']}{source}")
    for line in meta["summary"]:
        announce(f"  {line['part']}: {line['rows']:,} rows{line['detail']}")

    if strongest := meta.get("strongest"):
        announce(f"  strongest alone: {', '.join(describe_strength(r) for r in strongest[:3])}")
    for question in meta.get("questions", []):
        announce(question)

    membership = _Membership(artefact)
    train, test_part, holdout_part = (
        Dataset(
            name=data.name,
            stage=part,
            fingerprint=fingerprint(artefact.key, part),
            roles=data.roles,
            n_rows=meta["summary"][index]["rows"],
            columns=data.columns,
            notes=[*data.notes, *(meta.get("questions", []) if index == 0 else [])],
            strongest=meta.get("strongest") if index == 0 else None,
            loader=partial(_take, data, membership, index),
        )
        for index, part in enumerate(PARTS)
    )
    return train, test_part, holdout_part


class _Membership:
    """Which part each row belongs to, read once and shared by the three parts."""

    def __init__(self, artefact: Artefact) -> None:
        self._artefact = artefact

    @cached_property
    def parts(self) -> pl.Series:
        artefact = self._artefact
        frame = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
        return frame["part"]


def _take(data: Dataset, membership: _Membership, index: int) -> pl.DataFrame:
    return data.frame.filter(membership.parts == index)


def choose_method(frame: pl.DataFrame, data: Dataset, method: str) -> _Plan:
    """Decide how to split, falling back only when the user has not asked for a method."""
    time, group = data.roles.time, data.roles.group
    if method == "time" and time is None:
        raise ValueError("There is no time column. Pass time= to LoadData.")
    if method == "group" and group is None:
        raise ValueError("There is no repeated identifier. Pass group= to LoadData.")
    note = None
    if time is not None and method in ("auto", "time"):
        if frame[time].drop_nulls().n_unique() >= len(PARTS):
            return _Plan("time", time)
        note = f"{time} has fewer than {len(PARTS)} distinct values, so it cannot order a split."
        if method == "time":
            raise ValueError(note)
    if group is not None and method in ("auto", "group"):
        return _Plan("group", group, note)
    repeats = find_repeats(frame, data.features) if method == "auto" else None
    if repeats is not None:
        share = float((np.bincount(repeats)[repeats] > 1).mean())
        found = (
            f"{share:.1%} of rows have the same features as another row, so such rows stay "
            'together. To split them too, pass method="random".'
        )
        note = f"{note} {found}" if note else found
    return _Plan("random", None, note, repeats)


def find_repeats(frame: pl.DataFrame, features: list[str]) -> np.ndarray | None:
    """Number each combination of features in order of appearance, if some are repeated.

    None if there is nothing to keep together: hardly any two rows are the same, or the features are
    so few or so broad that many different risks share a combination.
    """
    used = [name for name in features if not frame.schema[name].is_nested()]
    if not used or not frame.height:
        return None
    _, first, number = np.unique(
        frame.select(used).hash_rows().to_numpy(), return_index=True, return_inverse=True
    )
    alike = np.bincount(number)
    if (
        len(first) < _LEAST_DISTINCT * frame.height
        or alike[alike > 1].sum() < max(_LEAST_REPEATED * frame.height, 2)
        or alike.max() > max(_LARGEST_REPEAT * frame.height, 2)
    ):
        return None
    order = np.empty(len(first), dtype=int)
    order[np.argsort(first)] = np.arange(len(first))
    return order[number]


def latest(times: pl.Series, share: float) -> np.ndarray:
    """Mark roughly the latest share of rows, never splitting a time value."""
    counts = times.drop_nulls().value_counts().sort(times.name)
    after = 1 - (counts["count"].cum_sum() / counts["count"].sum()).to_numpy()
    cut = min(int(np.abs(after - share).argmin()), max(len(after) - 2, 0))
    return (times > counts[times.name][cut]).fill_null(False).to_numpy()


def _assign(
    frame: pl.DataFrame, data: Dataset, plan: _Plan, cuts: tuple[float, float], seed: int
) -> np.ndarray:
    if plan.method == "time":
        return _by_time(frame[plan.column], cuts)
    if plan.method == "group":
        return by_group(frame[plan.column], cuts, seed)
    target = data.roles.target
    return at_random(
        frame.height, frame[target] if target else None, cuts, seed, repeats=plan.repeats
    )


def _by_time(times: pl.Series, cuts: tuple[float, float]) -> np.ndarray:
    """Cut between distinct times, as near to the requested shares as possible.

    Rows without a time go to training, where they cannot flatter a later period.
    """
    counts = times.drop_nulls().value_counts().sort(times.name)
    share = (counts["count"].cum_sum() / counts["count"].sum()).to_numpy()
    last = len(share) - 1
    first_cut = min(int(np.abs(share - cuts[0]).argmin()), last - 2)
    second_cut = min(max(int(np.abs(share - cuts[1]).argmin()), first_cut + 1), last - 1)
    train_end, test_end = counts[times.name][first_cut], counts[times.name][second_cut]
    later = (times > train_end).fill_null(False).cast(pl.UInt8)
    latest = (times > test_end).fill_null(False).cast(pl.UInt8)
    return (later + latest).to_numpy()


def by_group(groups: pl.Series, cuts: tuple[float, ...], seed: int) -> np.ndarray:
    """Hash each identifier to a number in [0, 1). Rows without one are separate groups."""
    keys = groups.cast(pl.String)
    if keys.null_count():
        row = pl.Series([f"\x00row {i}" for i in range(len(keys))])
        keys = keys.to_frame("key").select(pl.coalesce("key", row)).to_series()
    distinct = keys.unique()
    salt = str(seed).encode()[:16]
    position = [
        int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8, salt=salt).digest()) / 2**64
        for key in distinct
    ]
    part = np.searchsorted(cuts, position, side="right").astype(np.uint8)
    return keys.replace_strict(distinct, pl.Series(part), return_dtype=pl.UInt8).to_numpy()


def at_random(
    rows: int,
    target: pl.Series | None,
    cuts: tuple[float, ...],
    seed: int,
    *,
    repeats: np.ndarray | None = None,
) -> np.ndarray:
    """Shuffle, sort by target, then deal rows out with a low-discrepancy sequence.

    Every stretch of the sorted target is shared out in the requested proportions. This balances
    rare classes, zero-heavy counts and long tails alike, without choosing strata.

    With ``repeats``, rows with the same number are dealt out as one, by their highest target.
    """
    ranks = None if target is None else target.rank("dense").to_numpy()
    if repeats is not None:
        rows = int(repeats.max()) + 1
        if ranks is not None:
            highest = np.zeros(rows)
            np.maximum.at(highest, repeats, np.nan_to_num(ranks.astype(float)))
            ranks = highest
    rng = np.random.default_rng(seed)
    order = rng.permutation(rows)
    if ranks is not None:
        order = order[np.argsort(ranks[order], kind="stable")]
    position = (rng.random() + np.arange(rows) * _GOLDEN) % 1
    parts = np.empty(rows, dtype=np.uint8)
    parts[order] = np.searchsorted(cuts, position, side="right")
    return parts if repeats is None else parts[repeats]


def _summarise(
    frame: pl.DataFrame, data: Dataset, parts: np.ndarray, plan: _Plan
) -> list[dict[str, Any]]:
    """Describe each part, so an unbalanced split is visible straight away."""
    target, exposure = data.roles.target, data.roles.exposure
    summary = []
    for index, name in enumerate(PARTS):
        part = frame.filter(pl.Series(parts == index))
        detail = f" ({part.height / frame.height:.1%})"
        if plan.method == "time" and part.height:
            detail += f", {part[plan.column].min()} to {part[plan.column].max()}"
        if exposure is not None:
            detail += f", {exposure} {part[exposure].sum():,.0f}"
        if target is not None and _has_mean(part[target].dtype):
            detail += f", mean {target} {part[target].mean() or 0:.4g}"
        summary.append({"part": name, "rows": part.height, "detail": detail})
    return summary


def _has_mean(dtype: pl.DataType) -> bool:
    return dtype.is_numeric() or dtype == pl.Boolean
