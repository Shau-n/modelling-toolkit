"""What ``+ tails`` does: corrections where data is thin and the largest losses are, for any engine.

An engine learns mostly from typical rows, so its errors are largest at the extremes. There are
three kinds of correction.

**The ends of a feature**, such as the largest sums insured. The engine predicts rows it was not
fitted on. At each end of each number, what is left is learned as a spline or, where there is less
data, as one factor for the whole tail. Neither assumes a distribution. Both start from nothing, so
prices do not jump, and are flat past the last point. Where groups behave differently at that end,
each can have its own correction, pulled towards the others if it has little data (credibility).

**The largest losses.** A few of them decide the average of whichever group they fell in. The engine
is fitted to losses capped at an amount, and the rest is added back as a loading. How often a loss
goes past the cap may differ by group. How far past it goes is taken to be the same for all, because
there are too few to say.

**The distribution.** ``models/distribution.py`` corrects how likely extreme results are, which does
not change what is expected.

The other corrections are effects on the scale of the link, so for counts and amounts they are
multipliers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import csr_matrix, hstack

from modelling_toolkit.core.checks import did_you_mean
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Task
from modelling_toolkit.models.feature_search import predict_unseen
from modelling_toolkit.models.interactions import (
    MISSING,
    Axis,
    label,
    make_axes,
    place_knots,
    working,
)
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.models.ridge import dispersion, nearest, one_blas_thread
from modelling_toolkit.models.spatial import match_total, predict_with_surface, surface_effect

LOW, HIGH = "low", "high"
SPLINE, FACTOR = "spline", "factor"
METHODS = (SPLINE, FACTOR)
AMOUNTS = ("gamma", "tweedie")  # the only targets whose largest values can be capped
SHARE = 0.05  # of exposure, at each end of a feature
BENDS = (0.5, 0.2, 0.1)  # where the curve bends, as the share of the tail that is further out
LEAST_ROWS = 20  # beyond every point of a curve
LARGE_SHARE, LEAST_LARGE = 0.01, 30  # of losses, and how many at least
# The priors: how far a curve moves from one point to the next, and how far a group is from it
CURVE_SD, GROUP_SD, LARGE_SD = 0.5, 0.3, 0.5
GROUP_QUANTILES = (0.1, 0.5, 0.9)  # where a number is divided when it defines groups
MOST_KEPT = 6  # of each kind
_CHANCE = 0.05  # of any false correction of each kind
_FITS, _FOLDS = 4, 5
_MOST_STEPS, _LONGEST_STEP, _CLOSE = 25, 2.0, 1e-6
_PARTS = ("features", "losses", "distribution")
_OPTIONS = (*_PARTS, "method", "share", "large_from")


@dataclass(frozen=True)
class Options:
    """What to look for. ``features`` is None for every number, and ``large_from`` to choose it."""

    features: list[str] | None = None
    losses: bool = True
    distribution: bool = True
    methods: tuple[str, ...] = METHODS
    share: float = SHARE
    large_from: float | None = None

    @classmethod
    def read(cls, wanted: Any, objective: Objective, numeric: Iterable[str]) -> Options:
        if wanted in ("auto", True):
            wanted = {}
        elif wanted in _PARTS:
            wanted = {name: name == wanted for name in _PARTS}
        elif wanted in METHODS:
            wanted = {"method": wanted}
        if not isinstance(wanted, dict):
            raise ValueError(
                "tails must be 'auto', 'features', 'losses', 'distribution', 'spline', 'factor' "
                f"or a dictionary, not {wanted!r}."
            )
        if unknown := [name for name in wanted if name not in _OPTIONS]:
            raise ValueError(
                f"tails has no option {unknown[0]!r}.{did_you_mean(unknown, _OPTIONS)} "
                f"Available: {', '.join(_OPTIONS)}."
            )
        features, share = wanted.get("features", True), wanted.get("share", SHARE)
        large_from, method = wanted.get("large_from"), wanted.get("method", "auto")
        if method not in ("auto", *METHODS):
            raise ValueError(f"method must be 'auto', 'spline' or 'factor', not {method!r}.")
        if isinstance(features, str):
            features = [features]
        numeric = list(numeric)
        for name in features if isinstance(features, (list, tuple)) else []:
            if name not in numeric:
                raise ValueError(
                    f"{name!r} is not a number that the model uses, so it has no tails."
                    f"{did_you_mean(name, numeric)}"
                )
        if not (isinstance(share, (int, float)) and 0 < share <= 0.25):
            raise ValueError(f"share must be above 0 and at most 0.25, not {share!r}.")
        possible = objective.name in AMOUNTS
        if not possible and (large_from is not None or wanted.get("losses")):
            raise ValueError(
                f"Only amounts have large losses to cap, and this model is {objective.name}. "
                "Use tails='features'."
            )
        if large_from is not None and (not large_from > 0 or wanted.get("losses") is False):
            raise ValueError("large_from is an amount above 0, and needs losses to be corrected.")
        if objective.name == "binary" and wanted.get("distribution"):
            raise ValueError(
                "A yes or no target has only one possible distribution, so there is nothing to "
                "correct. Use tails='features'."
            )
        found = None if features is True else list(features or [])
        return cls(
            found, possible and bool(wanted.get("losses", True)),
            objective.name != "binary" and bool(wanted.get("distribution", True)),
            METHODS if method == "auto" else (method,), share, large_from,
        )  # fmt: skip


# --- The largest losses, before the engine is fitted ----------------------------------------------


@dataclass(frozen=True)
class Cap:
    """Where losses are capped, in units of the target, and the capped target of each row."""

    amount: float
    target: np.ndarray
    over: np.ndarray  # whether each row's loss is larger
    load: float  # what was cut off, as a share of the rest


def cap_losses(
    options: Options,
    engine: Engine,
    task: Task,
    total: np.ndarray,
    make_folds: Callable[[int], np.ndarray],
) -> tuple[Cap | None, str]:
    """The cap to fit the engine under, if that predicts unseen rows better, and a note.

    ``total`` is each row's loss, not per unit of exposure. A cap you name is always used.
    """
    losses = np.sort(total[total > 0])[::-1]
    amount = options.large_from
    if amount is None:
        count = max(round(LARGE_SHARE * len(losses)), LEAST_LARGE)
        if len(losses) < 2 * count:
            return None, f"Losses are not capped: there are only {len(losses):,}."
        amount = float(losses[count])
    over = total > amount
    if over.sum() < LEAST_LARGE:
        if options.large_from is None:  # many losses are exactly the same
            return None, "Losses are not capped: too few are above any amount."
        raise ValueError(
            f"Only {over.sum()} losses are above {amount:,.0f}, and {LEAST_LARGE} are needed. "
            "Lower large_from."
        )
    share = np.divide(np.minimum(total, amount), total, out=np.ones(len(total)), where=total > 0)
    target = task.target * share
    load = float(task.target @ task.weight / (target @ task.weight)) - 1
    cap = Cap(amount, target, over, load)
    named = f"Losses are capped at {amount:,.0f}, which {over.sum():,} are above"
    if options.large_from is not None:
        return cap, f"{named}."

    rows = _some_rows(engine, task)
    part, capped = task.take(rows), replace(task, target=cap.target).take(rows)
    folds = make_folds(_FITS)[rows]
    plain = predict_unseen(engine, part, folds, interactions=True)
    under = predict_unseen(engine, capped, folds, interactions=True)
    for fold in np.unique(folds):
        # ``predict_unseen`` matches each fold's own total, which nobody knows beforehand. Use the
        # average loss of the other folds, which also adds back what was capped.
        held = folds == fold
        average = np.average(part.target[~held], weights=part.weight[~held])
        for expected in (plain, under):
            expected[held] *= (
                average * part.weight[held].sum() / (expected[held] @ part.weight[held])
            )
    gains = _losses(part, plain) - _losses(part, under)
    baseline = _losses(part, np.full(len(gains), _average(part))).sum()
    gain, error = gains.sum() / baseline, np.sqrt(gains @ gains) / baseline
    low, high = (100 * (gain + side * 1.96 * error) for side in (-1, 1))
    text = f"{100 * gain:+.2f}% of deviance on rows left out ({low:.2f} to {high:.2f})"
    if gain <= 0:
        return None, f"Losses are not capped, because that changes what is explained by {text}."
    return cap, f"{named}. The rest is a loading. This adds {text}."


# --- Learning the corrections, after it is --------------------------------------------------------


@dataclass(frozen=True)
class Tail:
    """One end of a feature. ``knots`` go outwards from where it starts.

    A spline has a straight stretch between each two. A single factor has only the first stretch,
    over which it is phased in.
    """

    feature: str
    side: str
    knots: list[float]

    @property
    def name(self) -> str:
        return f"{self.feature} {'above' if self.side == HIGH else 'below'} {self.knots[0]:g}"

    def place(self, inputs: Inputs) -> tuple[np.ndarray, np.ndarray]:
        """The rows in the tail and, for each, how much of each stretch is behind it."""
        values, knots = inputs.numeric[self.feature], np.array(self.knots)
        if self.side == LOW:
            values, knots = -values, -knots
        rows = np.flatnonzero(values > knots[0])  # not the missing ones
        position = np.interp(values[rows], knots, np.arange(len(knots)))
        return rows, np.clip(position[:, None] - np.arange(len(knots) - 1), 0, 1)


def find_end(
    feature: str, side: str, values: np.ndarray, weight: np.ndarray, share: float
) -> Tail | None:
    """The points of a tail, by the exposure beyond them. None if too few rows are out there."""
    known = ~np.isnan(values)
    values, weight = values[known] * (1 if side == HIGH else -1), weight[known]
    order = np.argsort(-values, kind="stable")
    values, beyond = values[order], np.cumsum(weight[order])
    knots = []
    for part in (1.0, *BENDS):
        place = int(np.searchsorted(beyond, share * part * beyond[-1])) if len(values) else 0
        if place >= LEAST_ROWS and place < len(values):
            knots.append(float(values[place]))
    knots = sorted(set(knots))
    if not knots or (values > knots[0]).sum() < LEAST_ROWS or knots[0] <= values[-1]:
        return None
    if len(knots) == 1:  # many rows share one value, and the next is all there is beyond it
        knots.append(float(values[values > knots[0]].min()))
    return Tail(feature, side, [k if side == HIGH else -k for k in knots])


@one_blas_thread()
def learn_tails(
    options: Options,
    engine: Engine,
    task: Task,
    surface: dict[str, Any] | None,
    whole: Inputs,
    cap: Cap | None,
    make_folds: Callable[[int], np.ndarray],
    cluster: np.ndarray | None = None,
) -> tuple[dict[str, Any] | None, np.ndarray, np.ndarray, list[str]]:
    """What to save with the model, before ``settle``. Also what rows left out are expected to have,
    which rows those are, and notes.

    ``task`` is what the engine was fitted to: capped losses, and no coordinates if there is a
    ``surface``. ``whole`` has every feature. ``cluster`` has a number for each row's customer, if
    some have several rows.
    """
    rows = _some_rows(engine, task)
    cluster = None if cluster is None else cluster[rows]
    part, inputs = task.take(rows), whole.take(rows)
    unseen = predict_unseen(engine, part, make_folds(_FITS)[rows], interactions=True)
    eta = task.objective.link_of(unseen)
    if surface:
        eta = eta + surface_effect(surface, inputs.numeric) + surface["level"]
    folds, notes = make_folds(_FOLDS)[rows], []

    ends = []
    if options.features != []:
        ends, eta = _correct_ends(options, part, eta, folds, cluster)
        names = ", ".join(_name_end(item) for item in ends)
        notes.append(f"Tails corrected: {names}." if ends else "No feature needed a correction.")
        if missed := set(options.features or []) - {item["feature"] for item in ends}:
            notes.append(f"No clear miss at either end of {', '.join(sorted(missed))}.")
    large = None
    if cap:
        large = _load_large(part, eta, folds, cap, rows, cluster)
        by = ", ".join(item["axis"][0] for item in large["groups"])
        notes.append(
            f"The loading for larger losses {f'differs by {by}' if by else 'is the same for all'}."
        )
        relative = np.exp(sum(_group_effects(large["groups"], inputs), np.zeros(len(eta))))
        eta = eta + np.log1p(cap.load * relative)
    expected = task.objective.inverse_link(eta)
    if not ends and not large:
        return None, expected, rows, notes
    return {"ends": ends, "large": large, "level": 0.0}, expected, rows, notes


def _correct_ends(
    options: Options, task: Task, eta: np.ndarray, folds: np.ndarray, cluster: np.ndarray | None
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """The strongest correction is added first, and the rest are tested on what is left."""
    numeric, tails = task.inputs.numeric, []
    for name in numeric if options.features is None else options.features:
        if name in numeric:
            for side in (LOW, HIGH):
                tail = find_end(name, side, numeric[name], task.weight, options.share)
                if tail is not None:
                    factor = replace(tail, knots=tail.knots[:2])
                    wanted = {SPLINE: tail, FACTOR: factor}
                    for method in options.methods:
                        if wanted[method] not in tails:  # with one stretch, they are the same
                            tails.append(wanted[method])
    axes = _group_axes(task)
    search = _Search(task, eta, folds, cluster)
    alone = [(tail, None) for tail in tails]
    grouped = [(tail, name) for tail in tails for name in axes if name != tail.feature]
    limits = {None: _limit(len(alone) * 2)} | dict.fromkeys(axes, _limit(len(grouped) * 2))
    left, found = alone + grouped, []
    while left and len(found) < MOST_KEPT:
        results = []
        for tail, by in left:
            rows, columns, sd = _tail_columns(tail, task.inputs, axes.get(by))
            rules = _one_way(tail, len(sd), task.monotone)
            tested = search.test(rows, columns, sd, rules)
            if tested.gain > 0 and tested.z > limits[by]:
                results.append((tested, tail, by, rows, columns, sd))
        if not results:
            break
        results.sort(key=lambda result: -result[0].gain)
        tested, tail, by, rows, columns, sd = results[0]
        effects = search.add(tested, rows, columns, sd, _one_way(tail, len(sd), task.monotone))
        size = len(tail.knots) - 1
        found.append({
            "feature": tail.feature, "side": tail.side, "knots": tail.knots,
            "steps": effects[:size].tolist(),
            "axis": None if by is None else _axis_to_list(axes[by]),
            "effects": effects[size:].tolist(),
            "gain": tested.gain, "z": tested.z,
        })  # fmt: skip
        # Those that helped are tried again, and so is every tail by itself: a correction for a
        # group can move the total of another tail that it overlaps.
        passed = [(result[1], result[2]) for result in results[1:] if result[2] is not None]
        left = [option for option in alone if option != (tail, by)] + passed
    return found, search.eta


def _load_large(
    task: Task,
    eta: np.ndarray,
    folds: np.ndarray,
    cap: Cap,
    rows: np.ndarray,
    cluster: np.ndarray | None,
) -> dict[str, Any]:
    """How often losses go past the cap in each group, against what capped losses suggest."""
    over = cap.over[rows].astype(float)
    expected = task.objective.inverse_link(eta) * task.weight
    expected = np.maximum(expected * over.sum() / expected.sum(), 1e-12)
    counts = replace(
        task, objective=Objective.named("poisson"), target=over / expected, weight=expected
    )
    axes = _group_axes(task)
    search = _Search(counts, np.zeros(len(over)), folds, cluster, spread=1.0)
    left, found, limit = list(axes), [], _limit(len(axes))
    all_rows = np.arange(len(over))
    while left and len(found) < MOST_KEPT:
        results = []
        for name in left:
            columns = _group_columns(axes[name], task.inputs)
            sd = np.full(columns.shape[1], LARGE_SD)
            tested = search.test(all_rows, columns, sd)
            if tested.gain > 0 and tested.z > limit:
                results.append((tested, name, columns, sd))
        if not results:
            break
        results.sort(key=lambda result: -result[0].gain)
        tested, name, columns, sd = results[0]
        effects = search.add(tested, all_rows, columns, sd)
        found.append({"axis": _axis_to_list(axes[name]), "effects": effects.tolist()})
        left = [result[1] for result in results[1:]]
    return {"from": cap.amount, "groups": found, "rows": int(cap.over.sum())}


def settle(
    saved: dict[str, Any], task: Task, before: np.ndarray, whole: Inputs, full: np.ndarray
) -> dict[str, Any]:
    """Set the size of the loading, and leave the total of all other predictions as it was.

    ``task`` has the capped target, ``full`` the target with nothing capped, and ``before`` what the
    model expects for each row without corrections.
    """
    objective, weight = task.objective, task.weight
    eta, large = objective.link_of(before), saved["large"]
    if large:
        load = float(full @ weight / (task.target @ weight)) - 1
        after = np.exp(eta + sum(tail_parts({**saved, "large": None}, whole).values(), 0.0))
        relative = np.exp(sum(_group_effects(large["groups"], whole), np.zeros(len(after))))
        size = load * (after @ weight) / ((after * relative) @ weight)
        saved = {**saved, "large": {**large, "size": size, "load": load}}
        before = before * (1 + load)
    eta = eta + sum(tail_parts(saved, whole).values(), 0.0)
    if objective.link == "log":
        level = float(np.log(before @ weight / (np.exp(eta) @ weight)))
        return {**saved, "level": level}
    return match_total(saved, replace(task, target=before), objective.inverse_link(eta))


# --- Using them -----------------------------------------------------------------------------------


def predict_corrected(
    tails: dict[str, Any] | None,
    surface: dict[str, Any] | None,
    engine: Engine,
    state: bytes,
    inputs: Inputs,
    encoding: Encoding,
    objective: Objective,
) -> np.ndarray:
    """``engine.predict``, with what ``+ spatial`` and ``+ tails`` add."""
    expected = predict_with_surface(surface, engine, state, inputs, encoding, objective)
    if not tails:
        return expected
    eta = objective.link_of(expected) + sum(tail_parts(tails, inputs).values(), 0.0)
    return objective.inverse_link(eta + tails["level"])


def tail_parts(saved: dict[str, Any], inputs: Inputs) -> dict[str, np.ndarray]:
    """What each correction adds to every row, on the scale of the link."""
    parts = {}
    for item in saved["ends"]:
        tail, axis = Tail(item["feature"], item["side"], item["knots"]), item["axis"]
        rows, columns, _ = _tail_columns(tail, inputs, axis and Axis(*axis))
        effect = np.zeros(inputs.n_rows)
        effect[rows] = columns @ np.array([*item["steps"], *item["effects"]])
        name = _name_end(item)
        parts[name] = parts.get(name, 0.0) + effect
    if large := saved["large"]:
        groups = sum(_group_effects(large["groups"], inputs), np.zeros(inputs.n_rows))
        parts[_name_large(large)] = np.log1p(large["size"] * np.exp(groups))
    return parts


def tail_segments(
    saved: dict[str, Any], inputs: Inputs
) -> list[tuple[str, np.ndarray, list[str], np.ndarray]]:
    """Where each correction acts: its name, its effect on every row, segments, and each row's.

    A row that it does not touch has segment -1. A correction for a whole tail has a segment for
    each of its points. The part of a loading that is the same for every row is left out.
    """
    effects, found = tail_parts(saved, inputs), {}
    for item in saved["ends"]:
        tail, axis = Tail(item["feature"], item["side"], item["knots"]), item["axis"]
        rows, stretches = tail.place(inputs)
        place = np.full(inputs.n_rows, -1)
        if axis:
            names, nearest = axis[1], Axis(*axis).nearest(inputs)[rows]
            names = names if axis[2] is None else [_near(name) for name in names]
            place[rows] = np.where(nearest < len(names), nearest, -1)
        else:
            names = [_near(f"{knot:g}") for knot in tail.knots]
            place[rows] = np.rint(stretches.sum(1)).astype(int)
        found[_name_end(item)] = (names, place)  # one found twice has the same segments
    parts = [(name, effects[name], *segments) for name, segments in found.items()]
    if (large := saved["large"]) and large["groups"]:
        name = _name_large(large)
        effect = effects[name] - np.log1p(large["load"])
        for group in large["groups"]:
            axis = Axis(*group["axis"])
            names = axis.labels if axis.knots is None else [_near(n) for n in axis.labels]
            place = axis.nearest(inputs)
            place = np.where(place < axis.size, place, -1)
            parts.append((label(name, axis.feature), effect, names, place))
    return parts


def _near(point: str) -> str:
    return point if point == MISSING else f"about {point}"


def _group_effects(groups: list[dict[str, Any]], inputs: Inputs) -> list[np.ndarray]:
    return [_group_columns(Axis(*g["axis"]), inputs) @ np.array(g["effects"]) for g in groups]


def _name_end(item: dict[str, Any]) -> str:
    name = Tail(item["feature"], item["side"], item["knots"]).name
    return name if item["axis"] is None else label(name, item["axis"][0])


def _name_large(large: dict[str, Any]) -> str:
    return f"Losses above {large['from']:,.0f}"


# --- The parts ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tested:
    """``gain`` is the share of deviance removed on rows left out, and ``eta`` what they become.

    ``z`` tests if the errors of rows left out go the way that the other rows predicted. One
    customer's rows count as one, because their errors go together.
    """

    gain: float
    z: float
    eta: np.ndarray


class _Search:
    """Tests columns as a correction to a linear predictor, and adds those worth having."""

    def __init__(
        self,
        task: Task,
        eta: np.ndarray,
        folds: np.ndarray,
        cluster: np.ndarray | None,
        spread: float | None = None,
    ) -> None:
        self.task, self.eta, self.folds, self.cluster = task, eta.copy(), folds, cluster
        self._dispersion = dispersion(task) if spread is None else spread
        self._baseline = _losses(task, np.full(len(eta), _average(task))).sum()

    def test(
        self,
        rows: np.ndarray,
        columns: csr_matrix,
        sd: np.ndarray,
        rules: np.ndarray | None = None,
    ) -> _Tested:
        """``columns`` has a line for each of ``rows``. Nothing changes elsewhere.

        Every row of ``rules`` times the effects must be at least 0.
        """
        task, before, folds = _pick(self.task, rows), self.eta[rows], self.folds[rows]
        after = before.copy()
        for fold in np.unique(folds):
            held = np.flatnonzero(folds == fold)
            others = np.flatnonzero(folds != fold)
            if len(others):
                learned = self._solve(
                    _pick(task, others), before[others], columns[others], sd, rules
                )
                after[held] += columns[held] @ learned
        back = task.objective.inverse_link
        gain = (_losses(task, back(before)) - _losses(task, back(after))).sum()
        pull = (after - before) * working(task, before)[0]
        if self.cluster is not None:
            pull = np.bincount(self.cluster[rows], pull)
        spread = np.sqrt(pull @ pull)
        z = float(pull.sum() / spread) if spread > 0 else 0.0
        return _Tested(float(gain / self._baseline), z, after)

    def add(
        self,
        tested: _Tested,
        rows: np.ndarray,
        columns: csr_matrix,
        sd: np.ndarray,
        rules: np.ndarray | None = None,
    ) -> np.ndarray:
        """Learn from every row. What is tested next starts from the versions for rows left out."""
        effects = self._solve(_pick(self.task, rows), self.eta[rows], columns, sd, rules)
        self.eta[rows] = tested.eta
        return effects

    def _solve(
        self,
        task: Task,
        eta: np.ndarray,
        columns: csr_matrix,
        sd: np.ndarray,
        rules: np.ndarray | None,
    ) -> np.ndarray:
        """A penalised regression by Newton's method."""
        penalty = self._dispersion / sd**2
        found = np.zeros(columns.shape[1])
        for _ in range(_MOST_STEPS):
            slope, information = working(task, eta + columns @ found)
            weighted = columns.multiply(information[:, None]).tocsr()
            curve = (columns.T @ weighted).toarray() + np.diag(penalty)
            step = np.linalg.solve(curve, columns.T @ slope - penalty * found)
            if rules is not None:
                step = _within(rules, curve, found, step)
            largest = np.abs(step).max()
            found = found + step * min(1.0, _LONGEST_STEP / max(largest, _CLOSE))
            if largest < _CLOSE:
                break
        # Where the rules allow no correction, only rounding error is left. It often all goes one
        # way, so it would look like evidence, however small it is.
        return found if np.abs(found).max() >= _CLOSE else np.zeros(len(found))


def _one_way(tail: Tail, size: int, directions: dict[str, int]) -> np.ndarray | None:
    """The rules for a correction at the end of a held feature: it may only add to its direction.

    Each stretch must go that way, and so must the first with any group's own effect on top.
    """
    way = directions.get(tail.feature)
    if way is None:
        return None
    rules = np.eye(size)
    rules[len(tail.knots) - 1 :, 0] = 1.0
    return rules * (way if tail.side == HIGH else -way)  # stretches go outwards


def _within(
    rules: np.ndarray, curve: np.ndarray, found: np.ndarray, step: np.ndarray
) -> np.ndarray:
    """The best step that keeps to ``rules``, where ``step`` is the best without them."""
    root = cholesky(curve, lower=True)
    directions = solve_triangular(root, rules.T, lower=True).T
    return step + solve_triangular(root.T, nearest(directions, -rules @ (found + step)))


def _pick(task: Task, rows: np.ndarray) -> Task:
    """Some rows of a task by number, for a regression that needs no features."""
    return replace(task, target=task.target[rows], weight=task.weight[rows])


def _losses(task: Task, expected: np.ndarray) -> np.ndarray:
    return task.weight * task.objective.unit_deviance(task.target, expected)


def _average(task: Task) -> float:
    return float(np.average(task.target, weights=task.weight))


def _limit(tests: int) -> float:
    """How many standard errors to ask for, so that noise seldom passes any of the tests."""
    return NormalDist().inv_cdf(1 - _CHANCE / max(tests, 1))


def _some_rows(engine: Engine, task: Task) -> np.ndarray:
    """Every row, or a sample of them for an engine that is slow to score."""
    count, most = len(task.target), engine.checked_rows
    rows = np.ones(count, dtype=bool)
    if most is not None and count > most:
        rows[:] = False
        rows[np.random.default_rng(task.seed).choice(count, most, replace=False)] = True
    return rows


def _group_axes(task: Task) -> dict[str, Axis]:
    """What can divide a tail or the largest losses into groups.

    Not a feature that is held to one direction: groups of it could go either way.
    """
    numbers = task.inputs.numeric.items()
    axes = make_axes(task.encoding, {n: place_knots(v, GROUP_QUANTILES) for n, v in numbers})
    return {name: axis for name, axis in axes.items() if name not in task.monotone}


def _axis_to_list(axis: Axis) -> list[Any]:
    return [axis.feature, axis.labels, axis.knots]


def _group_columns(axis: Axis, inputs: Inputs, size: np.ndarray | None = None) -> csr_matrix:
    """A column for each group. A group not seen in training gets nothing."""
    lower, upper, share = axis.place(inputs)
    size = np.ones(len(lower)) if size is None else size
    values = np.concatenate([size * (1 - share), size * share])
    places = np.concatenate([lower, upper])
    values = np.where(places < axis.size, values, 0.0)
    rows = np.tile(np.arange(len(lower)), 2)
    places = np.minimum(places, axis.size - 1)
    return csr_matrix((values, (rows, places)), shape=(len(lower), axis.size))


def _tail_columns(
    tail: Tail, inputs: Inputs, axis: Axis | None
) -> tuple[np.ndarray, csr_matrix, np.ndarray]:
    """The rows in a tail, their columns, and the prior for each column.

    A group's correction grows over the first stretch, so that it too starts from nothing.
    """
    rows, stretches = tail.place(inputs)
    columns, sd = csr_matrix(stretches), np.full(stretches.shape[1], CURVE_SD)
    if axis is None:
        return rows, columns, sd
    values = {"numeric": inputs.numeric, "codes": inputs.codes}
    values = {k: {n: v[rows] for n, v in part.items() if n == axis.feature}
              for k, part in values.items()}  # fmt: skip
    groups = _group_columns(axis, Inputs(**values, n_rows=len(rows)), stretches[:, 0])
    sd = np.concatenate([sd, np.full(axis.size, GROUP_SD)])
    return rows, hstack([columns, groups]).tocsr(), sd


def describe_tails(
    saved: dict[str, Any], inputs: Inputs, weight: np.ndarray, multiplies: bool
) -> pl.DataFrame:
    """Rows for the ``terms`` of a model: every effect, and the share of exposure nearest to it.

    The rest of the data is a level too, with no effect.
    """
    tables, whole = [], weight.sum()

    def add(feature: str, levels: list[str], effects: Any, shares: np.ndarray) -> None:
        tables.append(pl.DataFrame({
            "feature": feature, "level": levels, "exposure_share": shares,
            "coefficient": np.asarray(effects, dtype=float),
        }))  # fmt: skip

    for item in saved["ends"]:
        tail, axis = Tail(item["feature"], item["side"], item["knots"]), item["axis"]
        rows, stretches = tail.place(inputs)
        nearest = np.rint(stretches.sum(1)).astype(int)
        shares = np.bincount(nearest, weight[rows], len(tail.knots)) / whole
        shares[0] = 1 - shares[1:].sum()
        levels = [f"{knot:g}" for knot in tail.knots]
        add(tail.name, levels, np.cumsum([0.0, *item["steps"]]), shares)
        if axis:
            place = Axis(*axis).nearest(inputs)[rows]
            shares = np.bincount(place, weight[rows], len(axis[1]) + 1)[:-1] / whole
            levels = [*axis[1], "(not in this tail)"]
            shares = np.append(shares, 1 - shares.sum())
            add(label(tail.name, axis[0]), levels, [*item["effects"], 0.0], shares)
    if large := saved["large"]:
        average = np.log1p(large["load"])
        add(_name_large(large), ["Average loading"], [average], np.ones(1))
        for group in large["groups"]:
            axis = Axis(*group["axis"])
            place = np.bincount(axis.nearest(inputs), weight, axis.size + 1)[:-1] / whole
            loading = np.log1p(large["size"] * np.exp(group["effects"])) - average
            add(label(_name_large(large), axis.feature), axis.labels, loading, place)
    terms = pl.concat(tables)
    return terms.with_columns(relativity=pl.col("coefficient").exp()) if multiplies else terms
