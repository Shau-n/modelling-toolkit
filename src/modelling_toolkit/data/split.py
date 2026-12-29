"""SplitData: reproducible training, test and holdout sets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime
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

# A feature is named in a message if this share of rows has moved between training and test. See
# docs/design/preparing.md for the tests behind it.
_SHIFTED = 0.25
_MOST_NAMED = 3
_DEFAULTS = {"test": 0.2, "holdout": 0.2, "method": "auto", "seed": None}


@dataclass(frozen=True)
class _Plan:
    method: str  # one of METHODS, or "like" for the same split as another table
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
    like: Dataset | None = None,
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

    **For two tables about the same policies,** such as policies and their claims, split the second
    with ``like=train``, where ``train`` is from the first. Each claim then goes where its policy
    went. Otherwise a price made from both models is tested on claims that one was fitted on.

    Args:
        data: the result of ``CleanData``.
        test, holdout: shares of rows. The rest is training data.
        method: "auto", "time", "group" or "random".
        seed: the default is ``settings.seed``. Not used when splitting by time.
        like: a part of an earlier split, to split this table in the same way. Rows are matched on
            an identifier that both tables have. Without one, the same dates are used.
        force: ignore the cache.
    """
    expect_dataset(data, "SplitData")
    if like is not None:
        given = {"test": test, "holdout": holdout, "method": method, "seed": seed}
        _check_like(data, like, [name for name in given if given[name] != _DEFAULTS[name]])
    if test <= 0 or holdout <= 0 or test + holdout >= 1:
        raise ValueError("test and holdout must be positive and sum to less than 1.")
    expect_one_of("method", method, METHODS)
    seed = settings.seed if seed is None else seed
    cuts = (1 - test - holdout, 1 - holdout)

    def compute() -> tuple[pl.DataFrame, dict[str, Any]]:
        frame = data.frame
        if like is not None:
            plan, parts, ends = like._split.apply(data)
        else:
            plan = choose_method(frame, data, method)
            parts, ends = _assign(frame, data, plan, cuts, seed)
            if len(np.unique(parts)) < len(PARTS):
                raise ValueError(
                    "A split came out empty: there is too little data for these shares."
                )
        summary = _summarise(frame, data, parts, plan)
        meta = {"method": plan.method, "column": plan.column, "summary": summary, "note": plan.note,
                "ends": ends}  # fmt: skip
        if data.roles.time is not None and plan.method in ("time", "like"):
            meta["shifted"] = _describe_shifts(frame, data, parts)
        target = data.roles.target
        if target is not None:
            candidates = [n for n in data.features if not n.endswith(MISSING_SUFFIX)]
            train_rows = frame.filter(pl.Series(parts == 0))
            meta["strongest"] = rank_predictors(train_rows, target, candidates)
            meta["questions"] = ask_about(meta["strongest"], target, data.roles.keep)
        return pl.DataFrame({"part": parts}), meta

    inputs = [data.fingerprint, cuts, method, seed]
    if like is not None:
        inputs = [data.fingerprint, "like", like._split.artefact.key]
    artefact = run_stage("split", inputs, compute, code=CODE, force=force)
    meta = artefact.meta
    if meta["note"]:
        announce(meta["note"])
    source = f" on {meta['column']}" if meta["column"] else ""
    way = f"like {like.name!r}" if like is not None else meta["method"]
    verb = "Reloaded split from cache" if artefact.hit else "Split"
    announce(f"{verb}: {data.name!r}, {way}{source}")
    for line in meta["summary"]:
        announce(f"  {line['part']}: {line['rows']:,} rows{line['detail']}")

    if strongest := meta.get("strongest"):
        announce(f"  strongest alone: {', '.join(describe_strength(r) for r in strongest[:3])}")
    told = [*([meta["shifted"]] if meta.get("shifted") else []), *meta.get("questions", [])]
    for note in told:
        announce(note)

    membership = _Membership(artefact)
    done = like._split if like is not None else _Split(data, artefact, membership, cuts, seed)
    train, test_part, holdout_part = (
        Dataset(
            name=data.name,
            stage=part,
            fingerprint=fingerprint(artefact.key, part),
            roles=data.roles,
            n_rows=meta["summary"][index]["rows"],
            columns=data.columns,
            notes=[*data.notes, *(told if index == 0 else [])],
            strongest=meta.get("strongest") if index == 0 else None,
            loader=partial(_take, data, membership, index),
            split=done,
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


@dataclass(frozen=True)
class _Split:
    """A split that was made, to split another table in the same way."""

    data: Dataset
    artefact: Artefact
    membership: _Membership
    cuts: tuple[float, float]
    seed: int

    def apply(self, other: Dataset) -> tuple[_Plan, np.ndarray, list[Any] | None]:
        """The part of each row of another table."""
        ends, time = self.artefact.meta["ends"], other.roles.time
        dated = ends is not None and time is not None
        times = other.frame[time] if dated else None
        key = self._shared_key(other)
        if key is None:
            if not dated:
                raise ValueError(
                    "like= needs a column in both tables that says which rows belong together, "
                    "such as a policy number, and each number must be in one part only. LoadData "
                    "finds one, or name it with group=."
                )
            return _Plan("like", time), _by_dates(times, _read_ends(times, ends)), ends
        text = pl.col(key).cast(pl.String).alias("key")
        known = self.data.frame.select(text, part=self.membership.parts).drop_nulls().unique()
        rows = other.frame.select(text)
        parts = rows.join(known, on="key", how="left", maintain_order="left")["part"]
        note = None
        if new := parts.is_null().sum():
            # Not in the first table, so no model was fitted on them there
            if dated:
                rest = _by_dates(times, _read_ends(times, ends))
            else:
                rest = by_group(other.frame[key], self.cuts, self.seed)
            parts = pl.select(pl.coalesce(parts, pl.Series(rest).cast(pl.UInt8))).to_series()
            how = "their date" if dated else f"their {key}"
            note = f"{new:,} rows have a {key} that {self.data.name!r} does not, so {how} decided."
        return _Plan("like", key, note), parts.to_numpy(), ends

    def _shared_key(self, other: Dataset) -> str | None:
        """An identifier in both tables whose rows were kept in one part."""
        for name in _identifiers(self.data):
            if name not in _identifiers(other):
                continue
            pairs = pl.DataFrame({"key": self.data.frame[name], "part": self.membership.parts})
            pairs = pairs.drop_nulls("key").unique()
            if pairs["key"].is_unique().all():
                return name
        return None


def _identifiers(data: Dataset) -> list[str]:
    named = [name for name, item in data.roles.excluded.items() if item.kind == "key"]
    group = data.roles.group
    return list(dict.fromkeys([*([group] if group else []), *named]))


def _check_like(data: Dataset, like: Dataset, given: list[str]) -> None:
    if given:
        raise ValueError(f"like= repeats an earlier split, so leave out {', '.join(given)}.")
    if not isinstance(like, Dataset) or like._split is None:
        raise ValueError(
            "like= takes a part of an earlier split, such as train from "
            "train, test, holdout = SplitData(data)."
        )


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
) -> tuple[np.ndarray, list[Any] | None]:
    """The part of each row, and the last time in training and in test if it was split by time."""
    if plan.method == "time":
        times = frame[plan.column]
        ends = _find_ends(times, cuts)
        return _by_dates(times, ends), [_as_saved(end) for end in ends]
    if plan.method == "group":
        return by_group(frame[plan.column], cuts, seed), None
    target = data.roles.target
    values = frame[target] if target else None
    return at_random(frame.height, values, cuts, seed, repeats=plan.repeats), None


def _find_ends(times: pl.Series, cuts: tuple[float, float]) -> list[Any]:
    """The last time in training and in test, as near to the requested shares as possible."""
    counts = times.drop_nulls().value_counts().sort(times.name)
    share = (counts["count"].cum_sum() / counts["count"].sum()).to_numpy()
    last = len(share) - 1
    first_cut = min(int(np.abs(share - cuts[0]).argmin()), last - 2)
    second_cut = min(max(int(np.abs(share - cuts[1]).argmin()), first_cut + 1), last - 1)
    return [counts[times.name][first_cut], counts[times.name][second_cut]]


def _as_saved(end: Any) -> Any:
    """A time in a form that the cache can store."""
    return end.isoformat() if isinstance(end, date) else end


def _read_ends(times: pl.Series, ends: list[Any]) -> list[Any]:
    """The saved ends of an earlier split, to compare with the times of another table."""
    kinds = [times.dtype.is_temporal(), times.dtype.is_numeric()]
    if kinds[0] and isinstance(ends[0], str):
        return [datetime.fromisoformat(end) for end in ends]
    if any(kinds) == isinstance(ends[0], str):
        raise ValueError(
            f"like= cannot use the same dates, because {times.name} holds {times.dtype} and the "
            f"earlier split was at {ends[0]!r}."
        )
    return ends


def _by_dates(times: pl.Series, ends: list[Any]) -> np.ndarray:
    """Rows without a time go to training, where they cannot improve the results of a later one."""
    if isinstance(ends[0], datetime):
        times = times.cast(pl.Datetime("us"))
    later, latest = ((times > end).fill_null(False).cast(pl.UInt8) for end in ends)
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
        time = data.roles.time if plan.method == "like" else plan.column
        if plan.method in ("time", "like") and time is not None and part.height:
            detail += f", {part[time].min()} to {part[time].max()}"
        if exposure is not None:
            detail += f", {exposure} {part[exposure].sum():,.0f}"
        if target is not None and _has_mean(part[target].dtype):
            detail += f", mean {target} {part[target].mean() or 0:.4g}"
        summary.append({"part": name, "rows": part.height, "detail": detail})
    return summary


def _describe_shifts(frame: pl.DataFrame, data: Dataset, parts: np.ndarray) -> str | None:
    """Name the features whose values have moved most between training and test."""
    before, after = (frame.filter(pl.Series(parts == part)) for part in (0, 1))
    if before.is_empty() or after.is_empty():
        return None
    names = [name for name in data.features if not name.endswith(MISSING_SUFFIX)]
    moved = {name: share_moved(before[name], after[name]) for name in names
             if not frame.schema[name].is_nested()}  # fmt: skip
    found = sorted((name for name in moved if moved[name] > _SHIFTED), key=lambda n: -moved[n])
    if not found:
        return None
    listed = ", ".join(f"{name} ({moved[name]:.0%} of rows)" for name in found[:_MOST_NAMED])
    if (more := len(found) - _MOST_NAMED) > 0:
        listed += f" and {more} more"
    return (
        f"Different in the test period: {listed}. Check that each means the same in both periods. "
        "Amounts of money and interest rates often do not. To see what moved, use "
        "train.plot_mix(test)."
    )


def share_moved(before: pl.Series, after: pl.Series) -> float:
    """The least share of rows that would have to change for one set to look like the other.

    For numbers, it only counts moves in one direction (the Kolmogorov-Smirnov distance). What
    chance alone would give is subtracted, because many small groups never match exactly.
    """
    sizes = 1 / len(before) + 1 / len(after)
    if before.dtype.is_numeric() or before.dtype.is_temporal():
        first, second = (
            np.sort(each.cast(pl.Float64).fill_null(np.inf).to_numpy()) for each in (before, after)
        )
        values = np.unique(np.concatenate([first, second]))
        shares = [np.searchsorted(each, values, side="right") / len(each)
                  for each in (first, second)]  # fmt: skip
        return max(0.0, float(np.abs(shares[0] - shares[1]).max() - np.sqrt(sizes)))
    first, second = (
        each.cast(pl.String).fill_null("").alias("level").value_counts() for each in (before, after)
    )
    both = first.join(second, on="level", how="full", coalesce=True).fill_null(0)
    counts = both.select("count", "count_right").to_numpy()
    shares = counts / counts.sum(axis=0)
    overall = counts.sum(axis=1) / counts.sum()
    chance = np.sqrt(2 / np.pi * overall * (1 - overall) * sizes).sum()
    return max(0.0, float((np.abs(shares[:, 0] - shares[:, 1]).sum() - chance) / 2))


def _has_mean(dtype: pl.DataType) -> bool:
    return dtype.is_numeric() or dtype == pl.Boolean
