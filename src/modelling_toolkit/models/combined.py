"""Several engines as one: "glm then xgboost" to correct a model, "glm and xgboost" to average.

A combination is an ``Engine``, so the rest of the toolkit treats it as any other.

- **then:** each model is fitted to what the ones before it miss. For counts and amounts that is
  actual / expected, with weights that make its gradients those of a fit that starts from their
  prediction. ``limit`` holds the final prediction close to the first model's.
- **and:** the prediction is a weighted average. The weights are learned on rows that the models
  were not fitted on, and are equal unless others are clearly better.

``find_engine`` sends any name with "then" or "and" in it to ``read``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import fingerprint
from modelling_toolkit.core.checks import expect_columns
from modelling_toolkit.models.boosting import join_states, missed, separate_states
from modelling_toolkit.models.corrections import WithInteractions
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import (
    COLUMN_CHOICES,
    Engine,
    Fitted,
    Range,
    Task,
    find_engine,
)
from modelling_toolkit.models.interactions import divide
from modelling_toolkit.models.objectives import Objective

THEN, AND = "then", "and"
LIMIT, WEIGHTS = "limit", "weights"
INSIDE = ("interactions",)  # what "+" can add to one part. The rest apply to the whole model.
LEAST_T = 1.0  # learned weights must beat equal ones by this many standard errors
_FOLDS = 5
_FURTHEST = 8.0  # on the link scale, for the shift that keeps the total right
_TOKEN = re.compile(r"[()+]|[^\s()+]+")


@dataclass(frozen=True)
class Part:
    """One engine of a combination, or a combination inside it."""

    name: str
    engine: Engine
    extras: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        words = " + ".join([self.name, *self.extras])
        return f"({words})" if self.extras or isinstance(self.engine, Combination) else words


def read(text: str) -> tuple[Combination, list[str]]:
    """The combination that ``text`` describes, and what is added to all of it with "+"."""
    tokens = _TOKEN.findall(text)

    def fail(why: str) -> ValueError:
        return ValueError(
            f"Cannot read {text!r}: {why} Write it like 'glm then xgboost', 'glm and xgboost' or "
            "'(glm then xgboost) and catboost'."
        )

    def expression() -> tuple[list[Part], str, list[str]]:
        """The parts, the word between them, and what is added after the last one."""
        parts, words = [], []
        while True:
            part, extras = operand()
            if tokens and tokens[0] in (THEN, AND):
                parts.append(_add(part, extras))
                words.append(tokens.pop(0))
                continue
            if len(set(words)) > 1:
                raise fail("brackets are needed to mix 'then' and 'and'.")
            return [*parts, part], words[0] if words else "", extras

    def operand() -> tuple[Part, list[str]]:
        if not tokens or tokens[0] in (")", "+", THEN, AND):
            raise fail("the name of an engine is missing.")
        token = tokens.pop(0)
        if token == "(":
            parts, word, extras = expression()
            if not tokens or tokens.pop(0) != ")":
                raise fail("a bracket is not closed.")
            parts[-1] = _add(parts[-1], extras)
            part = _combine(parts, word) if word else parts[0]
        else:
            part = Part(token, find_engine(token))
        extras = []
        while tokens and tokens[0] == "+":
            tokens.pop(0)
            if not tokens:
                raise fail("nothing follows the last '+'.")
            extras.append(tokens.pop(0))
        return part, extras

    parts, word, extras = expression()
    if tokens:
        raise fail(f"{tokens[0]!r} is not expected there.")
    # "(glm then xgboost)" is the same as "glm then xgboost"
    whole = _combine(parts, word) if word else parts[0]
    return whole.engine, extras


def _add(part: Part, extras: list[str]) -> Part:
    for extra in extras:
        if extra not in INSIDE or isinstance(part.engine, Combination):
            raise ValueError(
                f"Cannot add {extra!r} to {part.name} alone. Only {' and '.join(INSIDE)} can be "
                "added to one engine of several. Put the rest at the end, outside any brackets, "
                "where they apply to the whole model."
            )
    return replace(part, extras=(*part.extras, *extras))


def _combine(parts: list[Part], word: str) -> Part:
    engine = (Chain if word == THEN else Average)(parts)
    return Part(engine.name, engine)


class Combination(Engine):
    """What chains and averages share. ``params`` name a part's settings, as "xgboost.max_depth"."""

    word = ""
    option = ""  # the setting that belongs to the combination itself
    # Every part is given the directions. Adding corrections, averaging with weights above 0 and
    # staying near the first model all keep them.
    keeps_directions = True

    def __init__(self, parts: list[Part]) -> None:
        self.parts = parts
        engines = [part.engine for part in parts]
        self.name = f" {self.word} ".join(part.text for part in parts)
        names = [part.name for part in parts]
        # The second "xgboost" of "xgboost then xgboost" is "xgboost 2"
        counts = [names[: i + 1].count(name) for i, name in enumerate(names)]
        self.labels = [n if c == 1 else f"{n} {c}" for n, c in zip(names, counts, strict=True)]
        self.libraries = tuple(dict.fromkeys(name for e in engines for name in e.libraries))
        self.checked_rows = min((e.checked_rows for e in engines if e.checked_rows), default=None)
        self.trees = any(engine.trees for engine in engines)
        sources = [engine.source for engine in engines if engine.source]
        self.source = fingerprint(sources) if sources else ""
        self.quick: dict[str, Any] = {}
        self.tunable: dict[str, Range] = {}
        for part in parts:
            self.quick |= _named(part, part.engine.quick)
            self.tunable |= _named(part, part.engine.tunable)

    # --- Settings ---

    def settings(self) -> set[str]:
        known = {self.option}
        for part in self.parts:
            theirs = {*(part.engine.settings() or ()), *part.engine.tunable, *part.engine.quick}
            theirs |= _shared(part)
            known |= set(_named(part, dict.fromkeys(theirs)))
        return known

    def unknown_settings(self, params: dict[str, Any]) -> list[str]:
        self.read_option(params)  # stop before anything is fitted if it is not possible
        unknown = {name for name in params if name != self.option}
        for part in self.parts:
            given = _params_of(part, params)
            shared = _shared(part)
            asked = {name: value for name, value in given.items() if name not in shared}
            strange = set(part.engine.unknown_settings(asked)) if asked else set()
            unknown -= set(_named(part, dict.fromkeys(set(given) - strange)))
        return [name for name in params if name in unknown]

    def read_option(self, params: dict[str, Any]) -> Any:
        raise NotImplementedError

    def owns(self, name: str) -> bool:
        """Whether a setting is for this combination or something in it."""
        return name == self.option or any(_is_for(part, name) for part in self.parts)

    # --- Parts ---

    def views(self, task: Task) -> list[tuple[Part, dict[str, Any], list[str]]]:
        """Each part with its settings and the columns it sees."""
        found = []
        for part in self.parts:
            params = {**dict.fromkeys(part.extras, "auto"), **_params_of(part, task.params)}
            only, without = (_listed(params.pop(name, None)) for name in COLUMN_CHOICES)
            names = task.encoding.features
            expect_columns([*(only or []), *(without or [])], names)
            if only is not None and without is not None:
                raise ValueError(f"Pass {part.name}.only or {part.name}.without, not both.")
            chosen = names if only is None else [name for name in names if name in only]
            chosen = [name for name in chosen if name not in (without or [])]
            if not chosen:
                raise ValueError(f"No columns are left for {part.name}.")
            found.append((part, params, chosen))
        return found

    def pack(
        self, fits: list[_Fit], sizes: list[float], header: dict[str, Any], info: dict[str, Any]
    ) -> Fitted:
        """One result from those of every part. ``sizes`` say how much each one matters."""
        columns = [fit.columns for fit in fits]
        header = {**header, "levels": [fit.level for fit in fits], "columns": columns}
        state = json.dumps(header).encode() + b"\n" + join_states([f.fitted.state for f in fits])
        described = [
            {"engine": fit.part.name, "info": fit.fitted.info, "size": size}
            for fit, size in zip(fits, sizes, strict=True)
        ]
        labelled = list(zip(self.labels, fits, strict=True))
        terms = [_label_terms(fit.fitted.terms, label) for label, fit in labelled]
        notes = [f"{label}: {note}" for label, fit in labelled for note in fit.fitted.notes]
        return Fitted(
            state, pl.concat(terms, how="diagonal_relaxed"), {**info, "parts": described}, notes
        )

    def unpack(self, state: bytes) -> tuple[dict[str, Any], list[bytes]]:
        header, states = state.split(b"\n", 1)
        return json.loads(header), separate_states(states)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        *_, last = self.stages(state, inputs, encoding, objective)
        return last

    def stages(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> Iterator[np.ndarray]:
        """The predictions behind the final one, which comes last."""
        raise NotImplementedError


class _Chain(Combination):
    """Each part corrects the ones before it."""

    word, option = THEN, LIMIT

    def read_option(self, params: dict[str, Any]) -> tuple[float, float] | None:
        """How far below and above the first model's prediction the final one may go."""
        given = params.get(LIMIT)
        if given is None:
            return None
        ends = (-given, given) if _is_number(given) else given
        if (
            not isinstance(ends, Sequence)
            or len(ends) != 2
            or not all(map(_is_number, ends))
            or not -1 < ends[0] <= 0 <= ends[1]
            or ends[0] == ends[1]
        ):
            raise ValueError(
                "limit must be a share between 0 and 1, such as 0.1 to stay within 10% of the "
                f"first model, or a pair such as (-0.05, 0.1), not {given!r}."
            )
        return float(ends[0]), float(ends[1])

    def fit(self, task: Task) -> Fitted:
        limit = self.read_option(task.params)
        fits, first, expected, moves, sizes = [], None, None, [], []
        total = float(task.target @ task.weight)
        for part, params, columns in self.views(task):
            seen = task if expected is None else missed(task, expected, part.engine.can_start)
            fitted = part.engine.fit(_view(replace(seen, params=params), columns))
            rows = _sample(part.engine.checked_rows, task)
            if rows is not None:
                task = task.take(rows)
                if expected is None:
                    total = float(task.target @ task.weight)
                else:
                    first, expected = first[rows], expected[rows]
                    total = float(expected @ task.weight)  # steadier than the actual of a sample
            fit = _Fit(part, fitted, columns)
            change = fit.link(task.inputs, task.encoding, task.objective)
            if expected is None:
                if task.objective.link == "log":
                    fit.level = _shift(task, change, total)
                eta = change - np.average(change, weights=task.weight)
                first = expected = task.objective.inverse_link(change + fit.level)
            else:
                before = task.objective.link_of(expected)
                if task.objective.link == "log" or limit is not None:
                    fit.level = _shift(task, before + change, total, first, limit)
                after = _hold(task.objective, before + change + fit.level, first, limit)
                moves.append(_typical_move(task, expected, after))
                eta, expected = task.objective.link_of(after) - before, after
            sizes.append(float(np.average(np.abs(eta), weights=task.weight)))
            fits.append(fit)
        info, note = {}, self._describe(moves, task.objective)
        if limit is not None:
            low, high = _ends(first, limit)
            held = np.isclose(expected, low, rtol=1e-9) | np.isclose(expected, high, rtol=1e-9)
            info["held_back"] = share = float(np.average(held, weights=task.weight))
            note += (
                f" The limit of {limit[0]:+.0%} to {limit[1]:+.0%} from {self.labels[0]} holds "
                f"back {share:.0%} of predictions."
            )
        found = self.pack(fits, sizes, {"limit": limit}, info)
        return replace(found, notes=[note, *found.notes])

    def _describe(self, moves: list[float], objective: Objective) -> str:
        adds = objective.link == "identity"
        words = [
            f"{label} moves a typical prediction by "
            + (f"{move:.2g} standard deviations of the target" if adds else f"{move:.1%}")
            for label, move in zip(self.labels[1:], moves, strict=True)
        ]
        return f"{', and '.join(words)}."

    def stages(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> Iterator[np.ndarray]:
        header, states = self.unpack(state)
        first = expected = None
        for fit in saved_fits(self, header, states):
            change = fit.link(inputs, encoding, objective) + fit.level
            if expected is None:
                first = expected = objective.inverse_link(change)
            else:
                eta = objective.link_of(expected) + change
                expected = _hold(objective, eta, first, header["limit"])
            yield expected


class _Average(Combination):
    """A weighted average of the parts."""

    word, option = AND, WEIGHTS

    def read_option(self, params: dict[str, Any]) -> str | list[float]:
        given = params.get(WEIGHTS, "auto")
        if given in ("auto", "equal") and isinstance(given, str):
            return given
        count = len(self.parts)
        if (
            isinstance(given, str)
            or not isinstance(given, Sequence)
            or len(given) != count
            or not all(_is_number(weight) and weight >= 0 for weight in given)
            or not sum(given) > 0
        ):
            raise ValueError(
                f"weights must be 'auto', 'equal', or {count} positive numbers in the order of "
                f"{self.name!r}, not {given!r}."
            )
        return [float(weight) / sum(given) for weight in given]

    def fit(self, task: Task) -> Fitted:
        wanted, views = self.read_option(task.params), self.views(task)
        count = len(views)
        weights, note = [1 / count] * count, "Equal weights, as asked."
        if wanted == "auto":
            weights, note = self._learn(task, views)
        elif wanted != "equal":
            weights, note = wanted, "Weights as given."
        fits = []
        for part, params, columns in views:
            fitted = part.engine.fit(_view(replace(task, params=params), columns))
            fit = _Fit(part, fitted, columns)
            if task.objective.link == "log":
                rows = _sample(part.engine.checked_rows, task)
                some = task if rows is None else task.take(rows)
                eta = fit.link(some.inputs, some.encoding, some.objective)
                fit.level = _shift(some, eta, some.target @ some.weight)
            fits.append(fit)
        found = self.pack(fits, weights, {"weights": weights}, {"weights": weights})
        listed = ", ".join(f"{n} {w:.0%}" for n, w in zip(self.labels, weights, strict=True))
        return replace(found, notes=[f"{note} {listed}.", *found.notes])

    def _learn(
        self, task: Task, views: list[tuple[Part, dict[str, Any], list[str]]]
    ) -> tuple[list[float], str]:
        """The weights with the lowest deviance on rows that the parts were not fitted on.

        With dates, those are the latest rows. Otherwise every row is left out once.
        """
        count = len(views)
        equal = np.full(count, 1 / count)
        folds, judges = divide(task)
        by_time = len(judges) == 1
        # Some folds have no rows when this fit is itself one of a search that leaves rows out
        judges = [fold for fold in judges if (folds == fold).any()]
        chosen = _sample(self.checked_rows, task)
        judged = np.isin(folds, judges) & (True if chosen is None else chosen)
        expected = np.zeros((len(folds), count))
        for fold in judges:
            held = folds == fold
            rows = held & judged
            alone = not by_time and len(judges) < 3  # one to leave out, one to stop on, one to fit
            if alone or held.all() or not rows.any() or np.ptp(task.target[~held]) == 0:
                return equal.tolist(), "Equal weights, because there are too few rows to learn any."
            rest = _without(task, folds, fold, by_time=by_time)
            unseen = task.take(rows).inputs
            for i, (part, params, columns) in enumerate(views):
                params = {**params, **part.engine.quick}
                fitted = part.engine.fit(_view(replace(rest, params=params), columns))
                fit = _Fit(part, fitted, columns)
                eta = fit.link(unseen, task.encoding, task.objective)
                if task.objective.link == "log":
                    seen = _sample(part.engine.checked_rows, rest)
                    some = rest if seen is None else rest.take(seen)
                    known = fit.link(some.inputs, some.encoding, some.objective)
                    eta = eta + _shift(some, known, some.target @ some.weight)
                expected[rows, i] = task.objective.inverse_link(eta)
        task, expected = task.take(judged), expected[judged]
        weights = _best_weights(task, expected)

        def losses(weights: np.ndarray) -> np.ndarray:
            return task.weight * task.objective.unit_deviance(task.target, expected @ weights)

        gain = losses(equal) - losses(weights)
        if not gain.sum() > LEAST_T * gain.std() * math.sqrt(len(gain)):
            return equal.tolist(), "Equal weights, because no others were clearly better."
        return weights.tolist(), "Weights learned on rows that the models were not fitted on."

    def stages(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> Iterator[np.ndarray]:
        header, states = self.unpack(state)
        total = np.zeros(inputs.n_rows)
        for fit, weight in zip(saved_fits(self, header, states), header["weights"], strict=True):
            expected = objective.inverse_link(fit.link(inputs, encoding, objective) + fit.level)
            total += weight * expected
            yield expected
        yield total


class Chain(WithInteractions, _Chain):
    """A chain that ``+ interactions`` can correct as a whole."""


class Average(WithInteractions, _Average):
    """An average that ``+ interactions`` can correct as a whole."""


@dataclass
class _Fit:
    """A part that has been fitted. ``level`` is added on the link scale, to match the total."""

    part: Part
    fitted: Fitted
    columns: list[str]
    level: float = field(default=0.0)

    def link(self, inputs: Inputs, encoding: Encoding, objective: Objective) -> np.ndarray:
        """Its prediction before the inverse link: for a later step of a chain, its correction."""
        inputs, encoding = keep(self.columns, inputs, encoding)
        return objective.link_of(
            self.part.engine.predict(self.fitted.state, inputs, encoding, objective)
        )


def saved_fits(engine: Combination, header: dict[str, Any], states: list[bytes]) -> Iterator[_Fit]:
    saved = zip(engine.parts, states, header["columns"], header["levels"], strict=True)
    for part, state, columns, level in saved:
        yield _Fit(part, Fitted(state, pl.DataFrame()), columns, level)


# --- Chains ---------------------------------------------------------------------------------------


def _shift(
    task: Task,
    eta: np.ndarray,
    total: float,
    first: np.ndarray | None = None,
    limit: tuple[float, float] | None = None,
) -> float:
    """What to add to every row, on the link scale, for total expected to equal ``total``."""

    def excess(shift: float) -> float:
        return float(_hold(task.objective, eta + shift, first, limit) @ task.weight - total)

    if task.objective.link == "log" and limit is None:
        return float(np.log(total / (np.exp(eta) @ task.weight)))
    from scipy.optimize import brentq

    if not excess(-_FURTHEST) < 0 < excess(_FURTHEST):
        return 0.0  # the limit does not reach that far
    return float(brentq(excess, -_FURTHEST, _FURTHEST, xtol=1e-12))


def _hold(
    objective: Objective,
    eta: np.ndarray,
    first: np.ndarray | None,
    limit: tuple[float, float] | None,
) -> np.ndarray:
    """The prediction, no further from the first model's than the limit."""
    expected = objective.inverse_link(eta)
    return expected if limit is None else np.clip(expected, *_ends(first, limit))


def _ends(first: np.ndarray, limit: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    size = np.abs(first)  # an amount can be negative
    return first + limit[0] * size, first + limit[1] * size


def _typical_move(task: Task, before: np.ndarray, after: np.ndarray) -> float:
    """The average change, as a share of the prediction unless effects add up."""
    change = np.abs(after - before)
    if task.objective.link != "identity":
        change = change / np.maximum(before, 1e-300)
    return float(np.average(change, weights=task.weight))


# --- Averages -------------------------------------------------------------------------------------


def _best_weights(task: Task, expected: np.ndarray) -> np.ndarray:
    """The weights, adding to 1 with none below 0, that give the lowest deviance."""
    from scipy.optimize import minimize

    count, size = expected.shape[1], task.weight.sum()

    def loss(weights: np.ndarray) -> tuple[float, np.ndarray]:
        mean = expected @ weights
        variance = np.maximum(task.objective.variance(mean), 1e-12)
        steep = -2 * task.weight * (task.target - mean) / variance
        value = task.weight @ task.objective.unit_deviance(task.target, mean)
        return value / size, steep @ expected / size

    found = minimize(
        loss, np.full(count, 1 / count), jac=True, method="SLSQP", bounds=[(0, 1)] * count,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": np.ones_like},
        options={"ftol": 1e-10},
    ).x  # fmt: skip
    # Two decimals are as much as the data can tell, and drop a model that adds nothing.
    found = np.round(np.clip(np.nan_to_num(found, nan=1 / count), 0, 1), 2)
    return found / found.sum()


def _without(task: Task, folds: np.ndarray, fold: int, *, by_time: bool) -> Task:
    """The rows outside a fold, with other ones among them to stop the fits early."""
    held = folds == fold
    if by_time:
        parts = np.random.default_rng(task.seed).integers(_FOLDS, size=len(folds))
        rest = replace(task, validation=lambda number=0: parts == number % _FOLDS)
    else:
        others = [other for other in np.unique(folds) if other != fold]
        others = [*(o for o in others if o > fold), *(o for o in others if o < fold)]
        rest = replace(task, validation=lambda number=0: folds == others[number % len(others)])
    return rest.take(~held)


# --- Rows, columns and names ----------------------------------------------------------------------


def _sample(most: int | None, task: Task) -> np.ndarray | None:
    """Up to ``most`` rows for an engine that is slow to score, or None to use them all."""
    count = task.inputs.n_rows
    if most is None or count <= most:
        return None
    rows = np.zeros(count, dtype=bool)
    rows[np.random.default_rng(task.seed).choice(count, most, replace=False)] = True
    return rows


def _view(task: Task, columns: list[str]) -> Task:
    inputs, encoding = keep(columns, task.inputs, task.encoding)
    return replace(task, inputs=inputs, encoding=encoding)


def keep(columns: list[str], inputs: Inputs, encoding: Encoding) -> tuple[Inputs, Encoding]:
    if len(columns) == len(encoding.features):
        return inputs, encoding
    kept = Encoding(
        {name: item for name, item in encoding.numeric.items() if name in columns},
        {name: item for name, item in encoding.categorical.items() if name in columns},
    )
    numeric = {name: inputs.numeric[name] for name in kept.numeric}
    codes = {name: inputs.codes[name] for name in kept.categorical}
    return Inputs(numeric, codes, inputs.n_rows), kept


def _shared(part: Part) -> set[str]:
    """What any engine takes, inside a combination."""
    return set() if isinstance(part.engine, Combination) else {*INSIDE, *COLUMN_CHOICES}


def _named(part: Part, settings: dict[str, Any]) -> dict[str, Any]:
    """Settings of a part, by the names they have in ``params``."""
    if isinstance(part.engine, Combination):
        return dict(settings)
    return {f"{part.name}.{name}": value for name, value in settings.items()}


def _is_for(part: Part, name: str) -> bool:
    if isinstance(part.engine, Combination):
        return part.engine.owns(name)
    return name.startswith(f"{part.name}.")


def _params_of(part: Part, params: dict[str, Any]) -> dict[str, Any]:
    """The settings that are for a part, by the names it knows them by."""
    given = {name: value for name, value in params.items() if _is_for(part, name)}
    if isinstance(part.engine, Combination):
        return given
    return {name.removeprefix(f"{part.name}."): value for name, value in given.items()}


def _label_terms(terms: pl.DataFrame, label: str) -> pl.DataFrame:
    """``terms`` with the part they belong to first. A part inside a part has both names."""
    name = pl.lit(label)
    if "model" in terms.columns:
        name = pl.when(pl.col("model").is_null()).then(name).otherwise(
            pl.format("{}: {}", name, "model")
        )  # fmt: skip
    return terms.select(name.alias("model"), pl.exclude("model"))


def _listed(names: Any) -> list[str] | None:
    return names if names is None else [names] if isinstance(names, str) else list(names)


def _is_number(value: Any) -> bool:
    real = isinstance(value, (int, float)) and not isinstance(value, bool)
    return real and math.isfinite(value)
