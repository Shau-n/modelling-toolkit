"""SuggestCauses: which columns may cause the target, and one another."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cached_property
from itertools import permutations
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.causal.encode import Moments, as_blocks, encode_feature, encode_target
from modelling_toolkit.causal.graph import (
    Score,
    bic,
    choose_parents,
    equal_chance,
    find_graph,
    orient,
    settled_arrows,
)
from modelling_toolkit.core.cache import read_frame, run_stage
from modelling_toolkit.core.checks import did_you_mean, expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.data.association import TargetViews, strength
from modelling_toolkit.data.clean import MISSING_SUFFIX
from modelling_toolkit.data.roles import normalise
from modelling_toolkit.models.fit import resolve_objective, usable_rows
from modelling_toolkit.models.model import CODE as MODEL_CODE
from modelling_toolkit.models.objectives import as_numbers

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

CODE = (*MODEL_CODE, "causal")
STRONG, LIKELY = 0.9, 0.6

_HALVES = 30
_MOST_FEATURES = 40
_MOST_ROWS = 500_000
# With more rows than this, links between features appear that only reflect the limits of the score.
_TELLING_ROWS = 10_000
_FEATURE_PENALTY = 2.0
_SAME = 0.97  # one column determines another: 94% of the variance
_WORTH_CHECKING = 0.3
_PAIR_SAMPLE = 20_000

# Nothing else in the data can change these. A vehicle's age is not one: people choose their car.
_FIXED = re.compile(r"(^|_)(sex|gender|birth|birthday|dob|yob|ethnicity|race)(_|$)")
_AGE = re.compile(r"(^|_)age(_|$)")
_PERSON = re.compile(r"^age$|(^|_)(driv|driver|insured|customer|person|holder|policyholder|client"
                     r"|patient|member|owner|applicant|claimant)(_|$)")  # fmt: skip

Order = Sequence[str | Sequence[str]]


def SuggestCauses(
    train: Dataset,
    *,
    order: Order = (),
    objective: str = "auto",
    seed: int | None = None,
    force: bool = False,
) -> Causes:
    """Suggest possible causes of the target, and links between features.

    These are suggestions to check, not proof. They assume that every feature was known before the
    target, and that nothing missing from the data affects two of its columns at once.

    Args:
        train: the training set from ``SplitData``.
        order: what you know about timing, earliest first, such as ``["Area", ["VehAge", "VehGas"],
            "BonusMalus"]``. A column cannot be caused by one that comes later. Columns that you
            leave out can go anywhere.
        objective: what kind of number the target is, as in ``FitModel``.
        seed: the default is ``settings.seed``.
        force: ignore the cache.
    """
    expect_dataset(train, "SuggestCauses")
    if train.roles.target is None:
        raise ValueError("The data has no target. Pass target= to LoadData.")
    if train.stage in ("test", "holdout"):
        raise ValueError(f"This is the {train.stage} set. Look for causes in the training set.")
    steps = [[step] if isinstance(step, str) else list(step) for step in order]
    _check_order(steps, [*train.features, train.roles.time])
    seed = settings.seed if seed is None else seed

    def compute() -> tuple[pl.DataFrame, dict[str, Any]]:
        return _suggest(train, steps, objective, seed)

    inputs = [train.fingerprint, steps, objective, seed]
    artefact = run_stage("causes", inputs, compute, code=CODE, force=force)
    links = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
    causes = Causes(links, artefact.meta)
    announce(f"{'Reloaded from cache' if artefact.hit else 'Searched'}: {causes!r}")
    return causes


class Causes:
    """What adds information about the target, and how the columns may affect one another.

    ``links`` has one row for each pair that is linked even when all other columns are known:

    * ``cause`` and ``effect``, in the direction that most halves of the data settled on
    * ``link_stability``, the share of random halves of the data in which the link appears
    * ``arrow_stability``, the share in which the direction is also settled
    * ``direction``: "assumed" from timing, "strong", "likely", or "unsettled"
    * ``strength``, from 0 to 1, the share of the effect's variation that only this cause explains

    Stability says how repeatable a finding is, not how likely it is to be a cause. A column that
    stands in for something missing from the data can be perfectly stable.
    """

    def __init__(self, links: pl.DataFrame, meta: dict[str, Any]) -> None:
        self.links = links
        self.meta = meta

    @cached_property
    def drivers(self) -> pl.DataFrame:
        """One row per feature: how it relates to the target.

        ``role`` is "direct" if it adds information whatever else is known, "indirect" if it may
        act through a direct one, "related" if it predicts the target alone but only
        by moving with the direct ones, and "none" if there is no sign of a relationship.
        ``through`` names the direct ones that it is linked to.
        """
        schema = {
            "column": pl.String, "role": pl.String, "stability": pl.Float64,
            "strength": pl.Float64, "strength_alone": pl.Float64, "through": pl.List(pl.String),
        }  # fmt: skip
        return pl.DataFrame(self.meta["drivers"], schema=schema)

    @property
    def edges(self) -> list[tuple[str, str]]:
        """The graph as (cause, effect) pairs without cycles, for a Bayesian network.

        These are the rows of ``links``, including those whose direction is unsettled.
        """
        return [(cause, effect) for cause, effect in self.meta["edges"]]

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """Draw the graph. ``options`` are those of every chart: see docs/charts.md."""
        from modelling_toolkit.causal.plot import plot_causes

        return plot_causes(self, options=options)

    def plot_drivers(self, **options: Unpack[ChartOptions]) -> Chart:
        """Draw how much each feature says about the target, and how repeatable that is."""
        from modelling_toolkit.causal.plot import plot_drivers

        return plot_drivers(self, options=options)

    def __repr__(self) -> str:
        meta, target = self.meta, self.meta["target"]
        lines = [
            f"What adds information about {target} in {meta['name']!r}, {meta['n_rows']:,} rows"
        ]
        by_role = {role: self.drivers.filter(pl.col("role") == role) for role in _ROLES}
        for role, meaning in _ROLES.items():
            rows = by_role[role]
            if rows.height:
                listed = ", ".join(_label(row) for row in rows.iter_rows(named=True))
                lines.append(f"  {role} ({meaning}): {listed}")
        if not by_role["direct"].height:
            lines.append(f"  Nothing in the data is clearly linked to {target}.")
        between = self.links.filter(pl.col("effect") != target)
        settled = between.filter(pl.col("direction") != "unsettled").height
        lines.append(
            f"  {between.height} links between features, {settled} with a suggested direction. "
            "See links and plot()."
        )
        lines += [f"  note: {note}" for note in meta["notes"]]
        lines.append(
            "  These are possible causes to check, not proof. Even a direct one may only stand in "
            "for something missing from the data, as past claims do for driving skill."
        )
        return "\n".join(lines)


_ROLES = {
    "direct": "adds information whatever else is known",
    "indirect": "may act through a direct one",
    "related": "adds nothing once the direct ones are known",
}


def _label(row: dict[str, Any]) -> str:
    if row["role"] == "direct":
        doubt = "" if row["stability"] >= STRONG else f" ({row['stability']:.0%} stable)"
        return f"{row['column']}{doubt}"
    through = f" via {' and '.join(row['through'])}" if row["through"] else ""
    return f"{row['column']}{through}"


# --- The stage ----------------------------------------------------------------------------------


def _suggest(
    train: Dataset, steps: list[list[str]], chosen: str, seed: int
) -> tuple[pl.DataFrame, dict[str, Any]]:
    roles, rng = train.roles, np.random.default_rng(seed)
    frame = usable_rows(train)
    notes: list[str] = []
    if frame.height > _MOST_ROWS:
        notes.append(f"Based on {_MOST_ROWS:,} of {frame.height:,} rows, chosen at random.")
        frame = frame.sample(_MOST_ROWS, seed=seed)
    objective, positive, _ = resolve_objective(
        frame[roles.target], roles.exposure is not None, chosen, 1.5
    )
    target = as_numbers(frame[roles.target], positive).to_numpy()
    weight = np.ones(frame.height)
    if roles.exposure is not None and objective.per_unit:
        weight = frame[roles.exposure].cast(pl.Float64).to_numpy()
    outcome = encode_target(target, weight, objective).reshape(-1, 1)

    names = _choose_columns(train, frame, notes)
    encoded = [encode_feature(frame[name]) for name in names]
    unit = _units(frame, roles.group)
    moments = Moments.of([*encoded, outcome], unit, rng)
    blocks = as_blocks([*encoded, outcome])
    derived = _find_derived(frame, names, moments.covariance(), blocks, notes)
    kept = [i for i, name in enumerate(names) if name not in derived]
    names = [names[i] for i in kept]
    blocks = [blocks[i] for i in [*kept, len(blocks) - 1]]

    fixed = [name for name in names if is_fixed(name) and not any(name in s for s in steps)]
    if fixed:
        notes.append(
            f"{', '.join(fixed)}: assumed not to be caused by other columns, based on the name. "
            "Name a column in order= to replace this."
        )
    before = _known_order(names, roles.time, fixed, steps)
    search = _Search(blocks, before, int(unit.max()) + 1)

    covariance = moments.covariance()
    parents, _ = search.run(covariance, 1.0, rng)
    size = len(names) + 1
    linked, arrows = np.zeros((size, size)), np.zeros((size, size))
    for half in moments.halves(_HALVES, rng):
        found, settled = search.run(half, 0.5, rng)
        for child, chosen in enumerate(found):
            for parent in chosen:
                linked[parent, child] += 1
        arrows += settled
    linked, arrows = (linked + linked.T) / _HALVES, arrows / _HALVES
    before = np.pad(before, (0, 1), constant_values=False)
    before[:-1, -1] = True  # every feature was known before the target
    parents = orient(parents, arrows, before)

    score = search.score(covariance, 1.0)
    links = _describe_links([*names, roles.target], parents, linked, arrows, before, score)
    meta = {
        "name": train.name, "target": roles.target, "n_rows": frame.height, "notes": notes,
        "derived": derived,
        "edges": [
            ([*names, roles.target][parent], [*names, roles.target][child])
            for child, chosen in enumerate(parents) for parent in sorted(chosen)
        ],
        "drivers": _describe_drivers(names, parents[-1], links, linked[:, -1], score),
    }  # fmt: skip
    return links, meta


class _Search:
    """The graph of the features, then the target's causes among them.

    Features are known before the target, so the two parts do not affect each other. The target
    gets all the rows as evidence, because the causes of a rare event are weak in each row.
    """

    def __init__(self, blocks: list[slice], before: np.ndarray, rows: int) -> None:
        self._blocks, self._before, self._rows = blocks, before, rows

    def score(self, covariance: np.ndarray, share: float) -> Score:
        rows = max(self._rows * share, 2)
        return Score(covariance, self._blocks, rows, equal_chance(rows))

    def run(
        self, covariance: np.ndarray, share: float, rng: np.random.Generator
    ) -> tuple[list[frozenset[int]], np.ndarray]:
        """The parents of each column, the target last, and the arrows that are settled."""
        rows = min(max(self._rows * share, 2), _TELLING_ROWS)
        cost = bic(rows, _FEATURE_PENALTY)
        features = Score(covariance, self._blocks[:-1], rows, cost)
        parents = find_graph(features, self._before, rng)
        causes, _ = choose_parents(
            len(parents), range(len(parents)), self.score(covariance, share)
        )  # fmt: skip
        arrows = np.zeros((len(self._blocks),) * 2)
        arrows[:-1, :-1] = settled_arrows(parents, self._before)
        arrows[list(causes), -1] = 1
        return [*parents, causes], arrows


def _choose_columns(train: Dataset, frame: pl.DataFrame, notes: list[str]) -> list[str]:
    names = [name for name in train.features if not name.endswith(MISSING_SUFFIX)]
    names = [name for name in names if not frame[name].dtype.is_nested()]
    if len(names) > _MOST_FEATURES:
        ranked = [] if train.strongest is None else train.strongest["column"].to_list()
        chosen = [*ranked, *(name for name in names if name not in ranked)][:_MOST_FEATURES]
        notes.append(
            f"Looked at the {_MOST_FEATURES} features that predict the target best alone, of "
            f"{len(names)}."
        )
        names = [name for name in names if name in chosen]
    time = train.roles.time
    names = ([] if time is None else [time]) + names
    names = [name for name in names if frame[name].n_unique() > 1]
    if not names:
        raise ValueError("There are no features that vary.")
    return names


def _units(frame: pl.DataFrame, group: str | None) -> np.ndarray:
    """Number the customers, or the rows if there are none. A row without one is its own."""
    rows = pl.int_range(frame.height, eager=True)
    if group is None:
        return rows.to_numpy()
    keys = pl.DataFrame({"key": frame[group], "row": rows}).select(
        pl.struct("key", pl.when(pl.col("key").is_null()).then("row")).rank("dense") - 1
    )
    return keys.to_series().cast(pl.Int64).to_numpy()


def _find_derived(
    frame: pl.DataFrame,
    names: list[str],
    covariance: np.ndarray,
    blocks: list[slice],
    notes: list[str],
) -> dict[str, str]:
    """Columns that another one determines, such as an age band. Their effects are inseparable."""
    sample = frame.sample(min(frame.height, _PAIR_SAMPLE), seed=0)
    score = Score(covariance, blocks, frame.height, bic(frame.height, 1))
    derived: dict[str, str] = {}
    for source, child in permutations(range(len(names)), 2):
        a, b = names[source], names[child]
        if a in derived or b in derived:
            continue
        if score.explained(child, frozenset(), source) < _WORTH_CHECKING:
            continue
        views = TargetViews(_values(sample[b]), None)
        if (strength(sample[a], views, np.random.default_rng(0))[0] or 0) >= _SAME:
            derived[b] = a
            notes.append(f"{b} is left out, because {a} already says what it is.")
    return derived


def _values(column: pl.Series) -> np.ndarray:
    if column.dtype.is_numeric():
        return column.cast(pl.Float64).fill_null(column.median()).to_numpy().reshape(-1, 1)
    return encode_feature(column)


def is_fixed(name: str) -> bool:
    """Whether a name is that of something that no other column could change, such as a sex."""
    plain = normalise(name)
    return bool(_FIXED.search(plain) or _AGE.search(plain) and _PERSON.search(plain))


def _check_order(steps: list[list[str]], known: list[str | None]) -> None:
    listed = [name for step in steps for name in step]
    unknown = [name for name in listed if name not in known]
    if unknown:
        hint = did_you_mean(unknown, [name for name in known if name is not None])
        raise ValueError(f"order names columns that are not features: {', '.join(unknown)}.{hint}")
    if len(set(listed)) < len(listed):
        raise ValueError("order names a column more than once.")


def _known_order(
    names: list[str], time: str | None, fixed: list[str], steps: list[list[str]]
) -> np.ndarray:
    """``result[a, b]`` says that ``a`` comes before ``b``: time, then fixed, then the steps."""
    place = {name: i for i, step in enumerate(steps) for name in step}

    def earlier(a: str, b: str) -> bool:
        if time in (a, b) or (a in fixed) != (b in fixed):
            return a == time or (a in fixed and b != time)
        return a in place and b in place and place[a] < place[b]

    return np.array([[a != b and earlier(a, b) for b in names] for a in names])


# --- Describing the result ----------------------------------------------------------------------


def _describe_links(
    names: list[str],
    parents: list[frozenset[int]],
    linked: np.ndarray,
    arrows: np.ndarray,
    before: np.ndarray,
    score: Score,
) -> pl.DataFrame:
    rows = []
    for child, chosen in enumerate(parents):
        for parent in chosen:
            strength_here = score.explained(child, chosen - {parent}, parent)
            stability = float(arrows[parent, child])
            direction = "strong" if stability >= STRONG else "likely"
            if before[parent, child]:
                direction = "assumed"
            elif stability < LIKELY:
                direction = "unsettled"
            rows.append({
                "cause": names[parent], "effect": names[child],
                "link_stability": float(linked[parent, child]), "arrow_stability": stability,
                "direction": direction, "strength": strength_here,
            })  # fmt: skip
    schema = {
        "cause": pl.String, "effect": pl.String, "link_stability": pl.Float64,
        "arrow_stability": pl.Float64, "direction": pl.String, "strength": pl.Float64,
    }  # fmt: skip
    table = pl.DataFrame(rows, schema=schema)
    is_target = pl.col("effect") == names[-1]
    return table.sort(is_target, "strength", descending=[True, True])


def _describe_drivers(
    names: list[str],
    causes: frozenset[int],
    links: pl.DataFrame,
    stability: np.ndarray,
    score: Score,
) -> list[dict[str, Any]]:
    direct = {names[i] for i in causes}
    pointed = [
        (row["cause"], row["effect"])
        for row in links.iter_rows(named=True)
        if row["direction"] != "unsettled"
    ]
    upstream = set(direct)
    while more := {cause for cause, effect in pointed if effect in upstream} - upstream:
        upstream |= more
    neighbours = {name: set() for name in names}
    for cause, effect in links.select("cause", "effect").iter_rows():
        if effect in neighbours:
            neighbours[cause].add(effect)
            neighbours[effect].add(cause)
    last = len(names)
    rows = []
    for i, name in enumerate(names):
        role = "none"
        if name in direct:
            role = "direct"
        elif name in upstream:
            role = "indirect"
        elif score.gains(last, frozenset())[i] > 0:
            role = "related"
        rows.append({
            "column": name, "role": role, "stability": float(stability[i]),
            "strength": score.explained(last, causes - {i}, i),
            "strength_alone": score.explained(last, frozenset(), i),
            "through": sorted(neighbours[name] & direct) if role in ("indirect", "related") else [],
        })  # fmt: skip
    rank = [*_ROLES, "none"]
    return sorted(rows, key=lambda row: (rank.index(row["role"]), -row["strength"]))
