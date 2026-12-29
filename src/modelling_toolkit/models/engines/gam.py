"""Generalised additive models: a GLM where the data decides how much each curve bends, and how far
each level is trusted.

Each number gets a cubic spline, and each category an effect for every level. Penalties limit these
effects: one on how much a curve bends, one on its slope, and one on how far levels spread. Their
strengths are estimated by restricted maximum likelihood (REML), so nothing is chosen by hand or by
cross-validation. A curve that the data does not support becomes a straight line, and then flat.

For categories, this is credibility in the sense of Bühlmann and Straub: thin levels move towards
the average, by an amount that depends on how much the levels truly differ.

The penalties are normal priors, so the fit also gives a standard error for every effect.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task, engine
from modelling_toolkit.models.interactions import MISSING
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.models.ridge import Fitting, Rules, glum_settings, one_blas_thread

# Evenly spaced, with two more so that thin ends, such as the youngest drivers, are followed
# closely. More are slower and hardly help, because the penalties decide how much a curve bends.
KNOT_QUANTILES = (0, 0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97, 1)
LONG_TAIL = 1.5  # a feature more skewed than this is curved on a log scale, if that is less skewed
# The most that effects may spread, on the link scale. Without a limit, events that the features
# separate perfectly would have endless effects.
MAX_SD = 3.0
MAX_STEPS = 50
SETTLED = 0.05  # stop when no penalty changes its degrees of freedom by more than this


@dataclass
class _Term:
    """One feature's columns, and what turns their coefficients into its effects."""

    feature: str
    levels: list[str]
    share: np.ndarray  # of the weight, at each level
    block: Any
    effects: np.ndarray  # one row for each level, one column for each coefficient
    groups: list[int]  # how many coefficients share each penalty, in order
    curve: _Curve | None = None

    def rules(self, way: int) -> tuple[np.ndarray, np.ndarray]:
        """What keeps the curve to a direction, and coefficients that do so by 1 or more.

        The slope of a cubic is a parabola between knots. In Bernstein's form, it cannot be negative
        if three numbers are not: the slope at each end, and three times the average less both.
        """
        slopes, average, size = self.curve.slopes(self.effects[: len(self.curve.knots)])
        rules = size * way * np.concatenate([slopes, 3 * average - slopes[:-1] - slopes[1:]])
        inward = np.zeros(self.effects.shape[1])
        inward[0] = 1 / rules[0, 0]  # the first column is a straight line
        return rules, inward


@dataclass
class _Curve:
    """Where a natural cubic spline is pinned, and the scale it is drawn on."""

    knots: list[float]
    log: list[float] | None  # the lowest and a typical distance above it, or None if not logged

    def __call__(self, effects: np.ndarray, values: np.ndarray) -> np.ndarray:
        """The spline through these effects at the knots, level beyond the outer ones."""
        if len(self.knots) == 1:
            return np.repeat(effects, len(values), axis=0)
        inside = np.clip(values, self.knots[0], self.knots[-1])
        return self._spline(effects)(self._scaled(inside))

    def bend(self) -> np.ndarray:
        """The matrix that turns effects at the knots into the total squared second derivative.

        That derivative is a straight line between knots, so its square has an exact integral.
        """
        bends = self._spline(np.eye(len(self.knots)))(self._scaled(self.knots), 2)
        gaps = np.diff(self._scaled(self.knots))[:, None]
        left, right = bends[:-1], bends[1:]
        middle = left + right
        return ((gaps * left).T @ left + (gaps * right).T @ right + (gaps * middle).T @ middle) / 6

    def slopes(self, effects: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """The slope at each knot, the average between them, and the distance between the ends."""
        at = self._scaled(self.knots)
        average = np.diff(effects, axis=0) / np.diff(at)[:, None]
        return self._spline(effects)(at, 1), average, float(at[-1] - at[0])

    def _spline(self, effects: np.ndarray):
        from scipy.interpolate import CubicSpline

        return CubicSpline(self._scaled(self.knots), effects, bc_type="natural")

    def _scaled(self, values: Any) -> np.ndarray:
        values = np.asarray(values)
        return values if self.log is None else np.log1p((values - self.log[0]) / self.log[1])


@engine("gam")
class Gam(Engine):
    suits = "A GLM with smoother curves"
    readable = True
    keeps_directions = True
    libraries = ("glum", "scipy")

    def settings(self) -> set[str]:
        return {"knot_quantiles", *glum_settings()}

    @one_blas_thread()
    def fit(self, task: Task) -> Fitted:
        params = dict(task.params)
        quantiles = params.pop("knot_quantiles", KNOT_QUANTILES)
        terms = [_numeric(name, task, quantiles) for name in task.inputs.numeric]
        terms += [_categorical(name, task) for name in task.inputs.codes]
        fit = _estimate(terms, task, params)

        state: dict[str, Any] = {"intercept": fit.intercept, "numeric": {}, "categorical": {}}
        tables, end = [], 0
        for term in terms:
            own = slice(end, end := end + term.effects.shape[1])
            effects = term.effects @ fit.coefficients[own]
            variance = ((term.effects @ fit.covariance[own, own]) * term.effects).sum(axis=1)
            if term.curve is None:
                average = term.share @ fit.coefficients[own]
                state["intercept"] += float(average)  # taken out of the effects, so added here
                # A level never seen has no effect of its own, before the average is taken out
                missing = task.encoding.categorical[term.feature]["missing"]
                unknown = effects[-1] if missing else -average
                state["categorical"][term.feature] = [*effects.tolist(), float(unknown)]
            else:
                size = len(term.curve.knots)
                state["numeric"][term.feature] = {
                    "knots": term.curve.knots,
                    "log": term.curve.log,
                    "effects": effects[:size].tolist(),
                    "unknown": float(effects[size:].sum()),  # 0 if none were missing
                }
            columns = {
                "feature": [term.feature] * len(effects),
                "level": term.levels,
                "exposure_share": term.share,
                "coefficient": effects,
                "std_error": np.sqrt(variance),
                "degrees_of_freedom": [float(fit.freedom[own].sum())] * len(effects),
            }
            tables.append(pl.DataFrame(columns))
        table = pl.concat(tables)
        strength = pl.col("exposure_share") * pl.col("coefficient").abs()
        total = table.select(strength.sum()).item() or 1.0
        table = table.with_columns(importance=strength / total)
        if task.objective.link != "identity":
            effect, margin = pl.col("coefficient"), 1.96 * pl.col("std_error")
            table = table.with_columns(
                relativity=effect.exp(),
                relativity_low=(effect - margin).exp(),
                relativity_high=(effect + margin).exp(),
            )
        info = {
            "degrees_of_freedom": 1 + float(fit.freedom.sum()),
            "dispersion": fit.dispersion,
            "steps": fit.steps,
            "params": task.params,
        }
        return Fitted(json.dumps(state).encode(), table, info)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        saved = json.loads(state)
        eta = np.full(inputs.n_rows, saved["intercept"])
        for name, term in saved["numeric"].items():
            values = inputs.numeric[name]
            known = ~np.isnan(values)
            curve = _Curve(term["knots"], term["log"])
            eta[known] += curve(np.array(term["effects"]), values[known])
            eta[~known] += term["unknown"]
        for name, effects in saved["categorical"].items():
            eta += np.array(effects)[inputs.codes[name]]  # -1 picks the last, "unknown"
        return objective.inverse_link(eta)


# --- Columns --------------------------------------------------------------------------------------


def _numeric(name: str, task: Task, quantiles: tuple[float, ...]) -> _Term:
    """A curve in columns whose penalties are separate: first its slope, then its bends.

    Each column averages 0, so effects are relative to the average. The first is a straight line,
    and the rest run from gentle bends to sharp ones, scaled so that sharp ones are held back more.
    """
    import tabmat
    from scipy.linalg import eigh, null_space

    learned, values = task.encoding.numeric[name], task.inputs.numeric[name]
    known = ~np.isnan(values)
    seen, weight = values[known], task.weight[known]
    total = task.weight.sum()
    curve = _place(seen, quantiles) if len(seen) else _Curve([learned["median"]], None)
    size = len(curve.knots)

    effects, columns = np.zeros((size, 0)), np.zeros((len(seen), 0))
    if size > 1:
        basis = curve(np.eye(size), seen)
        centred = null_space((weight @ basis)[None])
        spread = (basis * weight[:, None]).T @ basis / total
        bend, turn = eigh(centred.T @ curve.bend() @ centred, centred.T @ spread @ centred)
        scale = np.append(1.0, bend[1:2] / bend[1:])
        effects = centred @ turn * np.sqrt(scale)
        columns = basis @ effects
    nearest = np.abs(seen[:, None] - curve.knots).argmin(axis=1)
    share = np.bincount(nearest, weight, size) / total
    levels = [f"{knot:g}" for knot in curve.knots]
    groups = [part for part in (min(size - 1, 1), size - 2) if part > 0]

    block = np.zeros((len(values), size - 1 + learned["missing"]), order="F")
    block[known, : size - 1] = columns
    if learned["missing"]:
        gaps = 1 - share.sum()
        block[:, -1] = ~known - gaps
        effects = np.pad(effects, (0, 1))
        effects[-1, -1] = 1
        effects[:, -1] -= gaps
        share, levels, groups = np.append(share, gaps), [*levels, MISSING], [*groups, 1]
    return _Term(name, levels, share, tabmat.DenseMatrix(block), effects, groups, curve)


def _place(values: np.ndarray, quantiles: tuple[float, ...]) -> _Curve:
    """Knots at quantiles, and a log scale if the feature has a long tail."""
    knots = np.unique(np.quantile(values, quantiles, method="nearest")).tolist()
    curve = _Curve(knots, None)
    if len(knots) > 2 and _skew(values) > LONG_TAIL:
        logged = _Curve(knots, [knots[0], float(values.mean()) - knots[0]])
        if abs(_skew(logged._scaled(values))) < _skew(values):
            return logged
    return curve


def _skew(values: np.ndarray) -> float:
    from scipy.stats import skew

    return float(skew(values))


def _categorical(name: str, task: Task) -> _Term:
    import tabmat

    learned, codes = task.encoding.categorical[name], task.inputs.codes[name]
    levels = [*learned["levels"], *([MISSING] if learned["missing"] else [])]
    index = np.where(codes < 0, len(levels) - 1, codes)
    share = np.bincount(index, task.weight, len(levels)) / task.weight.sum()
    block = tabmat.CategoricalMatrix(index, categories=np.arange(len(levels)))
    return _Term(name, levels, share, block, np.eye(len(levels)) - share, [len(levels)])


# --- Fitting --------------------------------------------------------------------------------------


@dataclass
class _Estimate:
    intercept: float
    coefficients: np.ndarray
    covariance: np.ndarray
    freedom: np.ndarray
    dispersion: float
    steps: int


def _estimate(terms: list[_Term], task: Task, params: dict[str, Any]) -> _Estimate:
    """Alternate between the effects and the strength of each penalty until both settle.

    The strengths follow the update of Fellner and Schall, which climbs to the REML estimate
    (Wood and Fasiolo, 2017): dispersion x degrees of freedom / sum of squared coefficients.
    """
    import tabmat
    from scipy.linalg import cho_factor, cho_solve

    blocks = [term.block for term in terms]
    x = tabmat.SplitMatrix(blocks)
    sizes = [size for term in terms for size in term.groups]
    group = np.repeat(np.arange(len(sizes)), sizes)
    total = task.weight.sum()
    fitting = Fitting(task, 1.0, {"alpha": 1.0, "gradient_tol": 1e-6, **params})
    spread = fitting.dispersion
    strength = np.full(len(sizes), spread)
    start, before = None, np.full(len(sizes), np.inf)
    for step in itertools.count(1):
        penalty = strength[group]
        model = fitting.fit(blocks, start=start, penalty=penalty / total)
        start = np.append(model.intercept_, model.coef_)
        eta = model.intercept_ + x.matvec(model.coef_)
        mean = task.objective.inverse_link(eta)
        slope = {"identity": np.ones_like(mean), "log": mean, "logit": mean * (1 - mean)}[
            task.objective.link
        ]
        variance = np.maximum(task.objective.variance(mean), 1e-12)
        information = task.weight * slope**2 / variance
        # The intercept has no penalty, so it is taken out of the other columns
        middle = x.transpose_matvec(information)
        inner = np.asarray(x.sandwich(information)) - np.outer(middle, middle) / information.sum()
        inner[np.diag_indices_from(inner)] += penalty
        inverse = cho_solve(cho_factor(inner), np.eye(len(inner)))
        freedom = 1 - penalty * np.diag(inverse)
        by_group = np.maximum(np.bincount(group, freedom), 1e-10)
        spread = _dispersion(task, mean, 1 + freedom.sum())
        if np.abs(by_group - before).max() < SETTLED or step == MAX_STEPS:
            if rules := _rules(terms, task):
                # The penalties and standard errors are those of curves that are free
                model = fitting.fit(blocks, start=start, penalty=penalty / total, rules=rules)
            return _Estimate(
                float(model.intercept_), model.coef_, spread * inverse, freedom, spread, step
            )
        before = by_group
        squares = np.bincount(group, model.coef_**2)
        wanted = spread * by_group / np.maximum(squares, 1e-300)
        # At the upper end, an effect is already as good as removed
        strength = np.clip(wanted, spread / MAX_SD**2, 1e3 * total)


def _rules(terms: list[_Term], task: Task) -> Rules | None:
    """What keeps every held feature to its direction, for the coefficients of all terms."""
    ends = np.cumsum([term.effects.shape[1] for term in terms])
    rows, inward = [], np.zeros(ends[-1])
    for term, end in zip(terms, ends, strict=True):
        way = task.monotone.get(term.feature)
        if way is None or term.curve is None or len(term.curve.knots) < 2:
            continue
        own = slice(end - term.effects.shape[1], end)
        rules, inward[own] = term.rules(way)
        wide = np.zeros((len(rules), ends[-1]))
        wide[:, own] = rules
        rows.append(wide)
    return Rules(np.concatenate(rows), inward) if rows else None


def _dispersion(task: Task, mean: np.ndarray, freedom: float) -> float:
    """Variance relative to what the distribution assumes, by Fletcher's (2012) estimator.

    Pearson's alone is unreliable for rare claims: one on a policy of a few days dominates it.
    """
    objective = task.objective
    if objective.power is None:
        return 1.0
    error, variance = task.target - mean, objective.variance(mean)
    pearson = (task.weight * error**2 / variance).sum() / max(len(mean) - freedom, 1)
    skew = np.mean(objective.power * error / mean) if objective.power else 0.0
    return float(pearson / (1 + max(skew, -0.9)))
