"""CompareModels: which model predicts unseen rows best, and whether the difference is real."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.charts.options import ChartOptions
from modelling_toolkit.core.cache import read_frame, run_stage, this_system
from modelling_toolkit.core.checks import did_you_mean, expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.evaluation.bins import equal_bins
from modelling_toolkit.evaluation.differences import count_differences, rate_range, short_ranges
from modelling_toolkit.models.crossfit import Folds, make_folds, predict_unseen
from modelling_toolkit.models.engines import find_engine, libraries_for, read_specification
from modelling_toolkit.models.fit import FitModel, choose_columns, resolve_objective, usable_rows
from modelling_toolkit.models.metrics import summarise
from modelling_toolkit.models.model import CODE, Model
from modelling_toolkit.models.monotone import check_directions, share_directions
from modelling_toolkit.models.objectives import Objective, as_numbers

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart

BASELINE = "mean"
_Z = 1.96
_MOST_FOLDS = 20

Specification = str | tuple[str, dict[str, Any]]


def CompareModels(
    train: Dataset,
    models: Sequence[str] | Mapping[str, Specification] = ("glm", "xgboost"),
    *,
    folds: int = 5,
    method: str = "auto",
    objective: str = "auto",
    tweedie_power: float = 1.5,
    monotone: Mapping[str, str] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> Comparison:
    """Compare models by cross-validation on the training set, or reload the results.

    Every model is fitted on the same folds and judged by the deviance of the same objective, on
    rows it was not fitted on. A model with no factors is always included. Each model is cached by
    itself, so adding one only fits that one.

    Args:
        train: the training set from ``SplitData``. The test and holdout sets are not needed.
        models: engine names, or a dictionary of your own names, each with an engine or an
            ``(engine, params)`` pair, such as ``{"deep": ("xgboost", {"max_depth": 8})}``.
            Add " + features" to an engine, as in "glm + features", to find features for it, and
            " + interactions" to find pairs of features that matter together, and " + spatial" to
            add a smooth effect of latitude and longitude. " + tails" corrects the ends of features
            and the largest losses. " + tuning" searches for better settings.
            Join engines with "then" or "and", as in "glm then xgboost" (docs/combining.md).
            To see what a column adds, compare an engine with and without it:
            ``{"all": "glm", "no region": ("glm", {"without": "Region"})}``.
        folds: how many times each model is fitted.
        method: "auto", "time", "group" or "random", as in ``SplitData``.
        objective: shared by all models. The default is inferred from the target.
        tweedie_power: the variance power of a tweedie objective.
        monotone: features that may only move predictions one way, such as ``{"BonusMalus":
            "increasing"}``, in every model that uses them. A model's own ``"monotone"`` in its
            params replaces this, and ``False`` there leaves that model free.
        seed: the default is ``settings.seed``.
        force: ignore the cache.
    """
    expect_dataset(train, "CompareModels")
    specifications = read_models(models)
    if train.roles.target is None:
        raise ValueError("The data has no target. Pass target= to LoadData.")
    if train.stage in ("test", "holdout"):
        raise ValueError(f"This is the {train.stage} set. Compare models on the training set.")
    for name, (engine, params) in specifications.items():  # stop now if a name is misspelt
        used = choose_columns(train, params)
        if name != BASELINE:
            params = share_directions(monotone, params, train.features, used)
        check_directions(params, train.columns, used)
        specifications[name] = engine, params
    if not 2 <= folds <= _MOST_FOLDS:
        raise ValueError(f"folds must be between 2 and {_MOST_FOLDS}.")
    seed = settings.seed if seed is None else seed
    shared = [train.fingerprint, folds, method, objective, tweedie_power, seed]
    prepared = _Prepared(train, folds, method, objective, tweedie_power, seed)

    # What describes the folds is in this folder, unlike the code behind the predictions.
    code = (*CODE, "evaluation")
    base = run_stage("folds", shared, prepared.describe, code=code, force=force)
    predictions = {}
    for name, (engine, params) in specifications.items():
        wrapper = find_engine(engine)

        def compute(engine=engine, params=params) -> tuple[pl.DataFrame, dict[str, Any]]:
            expected = predict_unseen(
                prepared.frame, train, prepared.folds, engine, prepared.objective, params, seed
            )
            return pl.DataFrame({"expected": expected}), {}

        started = time.perf_counter()
        artefact = run_stage(
            "crossfit", [*shared, engine, params, wrapper.source], compute, code=CODE,
            libraries=libraries_for(engine, params),
            per_system=True, force=force,
        )  # fmt: skip
        verb = "Reloaded from cache" if artefact.hit else "Cross-validated"
        took = time.perf_counter() - started
        spent = f", {took:,.0f} s" if took >= 1 and not artefact.hit else ""
        announce(f"{verb}: {name}, {base.meta['folds']} folds{spent}")
        predictions[name] = _frame_of(artefact)["expected"]

    frame = _frame_of(base).with_columns(**{_column(n): v for n, v in predictions.items()})
    meta = {**base.meta, "system": this_system()}
    fitter = partial(FitModel, train, objective=objective, tweedie_power=tweedie_power, seed=seed)
    comparison = Comparison(frame.filter(pl.col("fold") > 0), specifications, meta, fitter)
    announce(repr(comparison))
    return comparison


class Comparison:
    """Predictions by several models for the same unseen rows, and ways to compare them.

    ``frame`` has one row per scored row: ``row`` (its position in the training rows that have a
    target), ``fold``, ``seen``, ``group``, ``actual``, ``weight`` and ``expected: <model>`` for
    each model.
    """

    def __init__(
        self,
        frame: pl.DataFrame,
        specifications: dict[str, tuple[str, dict[str, Any]]],
        meta: dict[str, Any],
        fitter: Callable[..., Model],
    ) -> None:
        self._fitter = fitter
        self.frame = frame
        self.specifications = specifications  # the engine and params behind each name
        self.models: list[str] = list(specifications)
        self.meta = meta
        self.objective = Objective(meta["objective"], meta["power"])

    @cached_property
    def table(self) -> pl.DataFrame:
        """One row per model, best first.

        ``explained`` is the share of the no-factor model's deviance that is removed. ``behind`` is
        how much less a model explains than the best one, with an approximate 95% range. The
        range treats all rows of a customer as one observation.
        """
        return self._summarise(self.frame)

    @cached_property
    def best(self) -> str:
        """The model with the lowest deviance, which may not be clearly better than the next."""
        return self.table["model"][0]

    def fit(self, name: str | None = None, *, force: bool = False) -> Model:
        """Fit one of these models on all the training data. The default is the best.

        It has the same settings, objective and seed as in the comparison.
        """
        name = self.best if name is None else self._known(name)
        engine, params = self.specifications[name]
        return self._fitter(engine, params=params, force=force)

    def by_seen(self) -> pl.DataFrame:
        """``table`` for customers in the training data, and for customers new to the model.

        A model can do well on known customers by recognising them, which is no help in pricing
        new ones. Folds by customer or at random have no known customers.
        """
        return self._by("seen")

    def by_fold(self) -> pl.DataFrame:
        """``table`` for each fold. When folds go by time, later folds are later periods."""
        return self._by("fold")

    def compare_folds(self, first: str | None = None, second: str | None = None) -> pl.DataFrame:
        """How much more the first model explains than the second, in each fold and in all of them.

        ``gap`` is a share of the no-factor model's deviance, with an approximate 95% range. The
        default is the best two models. ``period`` is what each fold covers, if folds go by time.
        """
        first, second = self._pair(first, second)
        numbers = self.frame["fold"].unique().sort().to_list()
        periods = self.meta["periods"] or [None] * len(numbers)
        parts = [(str(n), period, self.frame.filter(pl.col("fold") == n))
                 for n, period in zip(numbers, periods, strict=True)]  # fmt: skip
        rows = []
        for name, period, part in [*parts, ("all", None, self.frame)]:
            baseline, one, two = (self._losses(part, model) for model in (BASELINE, first, second))
            total, excess = float(baseline.sum()), two - one
            known = total > 0
            gap = float(excess.sum()) / total if known else None
            margin = _Z * _spread(excess, part["weight"].to_numpy(), part["group"])
            rows.append({
                "fold": name, "period": period, "rows": part.height,
                f"{first}_explained": 1 - float(one.sum()) / total if known else None,
                f"{second}_explained": 1 - float(two.sum()) / total if known else None,
                "gap": gap,
                "gap_low": gap - margin / total if known else None,
                "gap_high": gap + margin / total if known else None,
            })  # fmt: skip
        words = {"fold": pl.String, "period": pl.String, "rows": pl.Int64}
        return pl.DataFrame(rows, {name: words.get(name, pl.Float64) for name in rows[0]})

    def double_lift(
        self, first: str | None = None, second: str | None = None, bins: int = 10
    ) -> pl.DataFrame:
        """Actual rates where two models disagree, in bins of equal exposure.

        Rows are sorted by the first model's prediction relative to the second's. The better model
        is the one that stays closer to actual in the end bins. The default is the best two models.
        ``actual_low`` and ``actual_high`` are an approximate 95% range for the actual rate,
        which treats all rows of a customer as one observation.
        """
        first, second = self._pair(first, second)
        weight = self.frame["weight"]
        one, two = self.frame[_column(first)], self.frame[_column(second)]
        is_ratio = self.objective.link == "log"
        disagreement = one / two if is_ratio else (one - two) / weight
        table = pl.DataFrame({
            "order": equal_bins(disagreement, weight, bins), "value": disagreement,
            "weight": weight, "actual": self.frame["actual"], "one": one, "two": two,
            "group": self.frame["group"],
        })  # fmt: skip
        rows, ends = [], []
        for part in table.sort("order", maintain_order=True).partition_by("order"):
            exposure = part["weight"].sum()
            error = _spread(part["actual"].to_numpy(), part["weight"].to_numpy(), part["group"])
            rate = part["actual"].sum() / exposure
            low, high = rate_range(self.objective, rate, error / exposure, exposure)
            ends.append((part["value"].min(), part["value"].max()))
            rows.append({
                "rows": part.height, "exposure": exposure, "actual_rate": rate,
                "actual_low": low, "actual_high": high,
                f"{first}_rate": part["one"].sum() / exposure,
                f"{second}_rate": part["two"].sum() / exposure,
            })  # fmt: skip
        places = {name: pl.Float64 for name in rows[0]} | {"rows": pl.Int64}
        names = pl.Series("ratio" if is_ratio else "difference", short_ranges(ends), pl.String)
        numbers = pl.Series("bin", [str(i + 1) for i in range(len(rows))])
        return pl.DataFrame([numbers, names]).hstack(pl.DataFrame(rows, places))

    def differences(
        self, first: str | None = None, second: str | None = None, beyond: float = 0.1
    ) -> pl.DataFrame:
        """How many rows get a different prediction from two models, and by how much.

        ``change`` is the first model's prediction relative to the second's, so 0.1 is 10% higher.
        No bin crosses ``beyond`` in either direction, so shares can be added up. The first and last
        bins also hold anything further out. The default is the best two models.
        """
        first, second = self._pair(first, second)
        one, two = self.frame[_column(first)].to_numpy(), self.frame[_column(second)].to_numpy()
        if not ((one > 0).all() and (two > 0).all()):
            raise ValueError(
                "Differences are ratios of two predictions, and some of these are zero or "
                "negative. Use double_lift(), which can subtract them."
            )
        return count_differences(one / two, self.frame["weight"].to_numpy(), beyond)

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """Chart ``table``: how much each model explains, and whether the best is clearly best.

        ``options`` are the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.compare_plots import plot_ranking

        return plot_ranking(self.table, BASELINE, source=self._source(), options=options)

    def plot_folds(
        self, first: str | None = None, second: str | None = None, **options: Unpack[ChartOptions]
    ) -> Chart:
        """Chart ``compare_folds``: whether one model wins in every fold, or only in some.

        ``options`` are the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.compare_plots import plot_folds

        first, second = self._pair(first, second)
        table = self.compare_folds(first, second)
        return plot_folds(table, first, second, source=self._source(), options=options)

    def plot_double_lift(
        self,
        first: str | None = None,
        second: str | None = None,
        bins: int = 10,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """Chart ``double_lift``. ``options`` are the same for every chart. See docs/charts.md."""
        from modelling_toolkit.evaluation.compare_plots import plot_double_lift

        first, second = self._pair(first, second)
        return plot_double_lift(
            self.double_lift(first, second, bins), first, second, target=self.meta["target"],
            exposure=self.meta["exposure"], source=self._source(), options=options,
        )  # fmt: skip

    def plot_differences(
        self,
        first: str | None = None,
        second: str | None = None,
        beyond: float = 0.1,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """Chart ``differences``: how many rows would get a different prediction.

        ``options`` are the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.compare_plots import plot_differences

        first, second = self._pair(first, second)
        overall = self.frame[_column(first)].sum() / self.frame[_column(second)].sum() - 1
        return plot_differences(
            self.differences(first, second, beyond), first, second, beyond=beyond,
            overall=overall, source=self._source(), options=options,
        )  # fmt: skip

    @property
    def _size(self) -> str:
        return self.meta.get("size") or f"{self.frame.height:,} rows"

    def _source(self) -> str:
        return f"Data: {self.meta['name']}, {self._size} not used in fitting"

    def _pair(self, first: str | None, second: str | None) -> tuple[str, str]:
        ranked = self.table["model"].to_list()
        first = first or next(n for n in ranked if n != second)
        second = second or next(n for n in ranked if n != first)
        for name in (first, second):
            self._known(name)
        if first == second:
            raise ValueError("Choose two different models.")
        return first, second

    def _known(self, name: str) -> str:
        if name not in self.models:
            hint = did_you_mean(name, self.models)
            raise ValueError(
                f"No model called {name!r}.{hint} Available: {', '.join(self.models)}."
            )
        return name

    def _by(self, column: str) -> pl.DataFrame:
        parts = self.frame.partition_by(column, maintain_order=True)
        parts.sort(key=lambda part: part[column][0], reverse=column == "seen")
        return pl.concat(
            self._summarise(part).select(
                pl.lit(part[column][0]).alias(column), pl.lit(part.height).alias("rows"), pl.all()
            )
            for part in parts
        )

    def _losses(self, frame: pl.DataFrame, model: str) -> np.ndarray:
        """The deviance of each row, times its weight."""
        weight, actual, expected = (
            frame[name].to_numpy() for name in ("weight", "actual", _column(model))
        )
        return self.objective.unit_deviance(actual / weight, expected / weight) * weight

    def _summarise(self, frame: pl.DataFrame) -> pl.DataFrame:
        weight = frame["weight"].to_numpy()
        actual = frame["actual"].to_numpy() / weight
        rates = {name: frame[_column(name)].to_numpy() / weight for name in self.models}
        losses = {name: self._losses(frame, name) for name in self.models}
        totals = {name: float(loss.sum()) for name, loss in losses.items()}
        # Ties go to the model with no factors, then to the order given.
        ranked = sorted(self.models, key=lambda name: (totals[name], name != BASELINE))
        baseline, best = totals[BASELINE], losses[ranked[0]]
        rows = []
        for name in ranked:
            metrics = summarise(self.objective, actual, rates[name], weight, 1.0)
            excess = losses[name] - best
            behind = float(excess.sum()) / baseline if baseline else 0.0
            margin = _Z * _spread(excess, weight, frame["group"]) / baseline if baseline else 0.0
            is_best = name == ranked[0]
            rows.append({
                "model": name,
                "deviance": metrics["deviance"],
                "explained": 1 - totals[name] / baseline if baseline else None,
                "actual_vs_expected": metrics["actual_vs_expected"],
                "gini_normalised": metrics["gini_normalised"],
                "behind": 0.0 if is_best else behind,
                "behind_low": None if is_best else behind - margin,
                "behind_high": None if is_best else behind + margin,
                "verdict": "best" if is_best
                else "clearly worse" if behind - margin > 0 else "no clear difference",
            })  # fmt: skip
        schema = {"model": pl.String, "verdict": pl.String}
        order = list(rows[0])
        return pl.DataFrame(rows, {name: schema.get(name, pl.Float64) for name in order})

    def __repr__(self) -> str:
        meta = self.meta
        source = f" by {meta['column']}" if meta["column"] else " at random"
        lines = [
            f"Comparison on {meta['name']!r}: {self.objective.name} deviance, "
            f"{self._size}, {meta['folds']} folds{source}, "
            f"fitted on {meta['system']}"
        ]
        lines += [_line(row) for row in self.table.iter_rows(named=True)]
        lines.append(f"  {self._conclusion(self.table)}")
        if self.frame["seen"].any():
            lines += self._seen_lines()
        lines += [f"  note: {note}" for note in meta["notes"]]
        return "\n".join([*lines, *(f"  {question}" for question in meta["open_decisions"])])

    def _seen_lines(self) -> list[str]:
        table = self.by_seen()
        lines = []
        for seen, label in ((True, "in training"), (False, "not in training")):
            part = table.filter(pl.col("seen") == seen)
            if part.height:
                shares = ", ".join(
                    f"{row['model']} {_percent(row['explained'])}"
                    for row in part.iter_rows(named=True)
                    if row["model"] != BASELINE
                )
                lines.append(f"  {self.meta['group']} {label}: {shares} explained")
        new = table.filter(~pl.col("seen"))
        if new.height and new["model"][0] != self.best:
            lines.append(
                f"  {self.best} is best overall, but not for a {self.meta['group']} that is not in "
                f"training. There, {new['model'][0]} is best. See by_seen()."
            )
        return lines

    def _conclusion(self, table: pl.DataFrame) -> str:
        best = table["model"][0]
        level = table.filter(pl.col("verdict") == "no clear difference")["model"].to_list()
        if best == BASELINE or BASELINE in level:
            return "No model is clearly better than using no factors."
        if level:
            return f"No clear difference between {best} and {', '.join(level)}."
        return f"{best} is clearly the best of these."


class _Prepared:
    """The rows, folds and objective, worked out only if something is not in the cache."""

    def __init__(
        self, data: Dataset, count: int, method: str, chosen: str, power: float, seed: int
    ) -> None:
        self._data, self._count, self._method = data, count, method
        self._chosen, self._power, self._seed = chosen, power, seed

    @cached_property
    def _resolved(self) -> tuple[pl.DataFrame, Objective, list[str]]:
        roles = self._data.roles
        frame = usable_rows(self._data)
        objective, positive, notes = resolve_objective(
            frame[roles.target], roles.exposure is not None, self._chosen, self._power
        )
        # Classes become 0 and 1 here, because one fold might not contain both.
        if objective.name == "binary":
            frame = frame.with_columns(as_numbers(frame[roles.target], positive))
        return frame, objective, notes

    @property
    def frame(self) -> pl.DataFrame:
        return self._resolved[0]

    @property
    def objective(self) -> Objective:
        return self._resolved[1]

    @cached_property
    def folds(self) -> Folds:
        return make_folds(self.frame, self._data, self._count, self._method, self._seed)

    def describe(self) -> tuple[pl.DataFrame, dict[str, Any]]:
        roles, frame, folds = self._data.roles, self.frame, self.folds
        notes = list(self._resolved[2])
        if folds.count < self._count:
            notes.append(f"Only {folds.count} of the {self._count} folds could be filled.")
        exposure = roles.exposure if self.objective.per_unit else None
        customers = pl.lit(None, pl.String) if roles.group is None else pl.col(roles.group)
        table = frame.select(
            row=pl.int_range(pl.len()),
            fold=pl.Series(folds.scored + 1),
            seen=pl.Series(folds.seen),
            group=customers.cast(pl.String),
            actual=pl.col(roles.target).cast(pl.Float64),
            weight=pl.lit(1.0) if exposure is None else pl.col(exposure).cast(pl.Float64),
        )
        meta = {
            "name": self._data.name, "target": roles.target, "exposure": exposure,
            "group": roles.group, "method": folds.method, "column": folds.column,
            "folds": folds.count, "periods": _periods(frame, folds),
            "objective": self.objective.name, "power": self.objective.power, "notes": notes,
            "open_decisions": self._data.open_decisions,
        }  # fmt: skip
        return table, meta


def read_models(
    models: Sequence[str] | Mapping[str, Specification], read: Callable = read_specification
) -> dict[str, tuple[str, dict]]:
    """The engine and params behind each name, checked by ``read``, with the baseline first."""
    if isinstance(models, str):
        models = [models]
    if not isinstance(models, Mapping):
        models = {name: name for name in models}
    chosen = {
        name: read(*((item, None) if isinstance(item, str) else item))
        for name, item in models.items()
    }
    if chosen.get(BASELINE, (BASELINE, {})) != (BASELINE, {}):
        raise ValueError(f"The name {BASELINE!r} is kept for the model with no factors.")
    return {BASELINE: (BASELINE, {}), **chosen}


def _periods(frame: pl.DataFrame, folds: Folds) -> list[str] | None:
    """What each fold covers, such as "2023-01-01 to 2023-03-31", if folds go by time."""
    if folds.method != "time":
        return None
    times = frame[folds.column]
    if times.dtype.is_temporal():
        times = times.cast(pl.Date)
    names = []
    for fold in range(folds.count):
        scored = times.filter(pl.Series(folds.scored == fold))
        ends = [str(scored.min()), str(scored.max())]
        names.append(" to ".join(dict.fromkeys(ends)))
    return names


def _spread(excess: np.ndarray, weight: np.ndarray, groups: pl.Series) -> float:
    """Standard error of the total of ``excess``, treating each customer as one observation.

    The average is a ratio of two totals, so each row counts by its distance from that average.
    """
    residual = excess - weight * excess.sum() / weight.sum()
    if groups.null_count() < len(groups):
        table = pl.DataFrame({"group": groups, "residual": residual})
        alone = table.filter(pl.col("group").is_null())["residual"]
        together = table.drop_nulls("group").group_by("group").agg(pl.col("residual").sum())
        residual = np.concatenate([alone.to_numpy(), together["residual"].to_numpy()])
    count = len(residual)
    if count < 2:
        return float("inf")
    return float(np.sqrt(count / (count - 1) * np.sum(residual**2)))


def _frame_of(artefact) -> pl.DataFrame:
    return artefact.frame if artefact.frame is not None else read_frame(artefact.path)


def _column(model: str) -> str:
    return f"expected: {model}"


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _line(row: dict[str, Any]) -> str:
    text = f"  {row['model']}: explains {_percent(row['explained'])}"
    if row["actual_vs_expected"] is not None:
        text += f", A/E {row['actual_vs_expected']:.3f}"
    if row["behind_low"] is not None:
        low, high = 100 * row["behind_low"], 100 * row["behind_high"]
        text += f", {100 * row['behind']:.1f} points behind ({low:.1f} to {high:.1f})"
    return text
