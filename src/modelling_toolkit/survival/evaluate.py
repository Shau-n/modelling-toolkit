"""EvaluateSurvival: whether things end when, and for whom, the model says they will."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.charts.options import ChartOptions, Options
from modelling_toolkit.core.checks import expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.evaluation.bins import equal_bins
from modelling_toolkit.evaluation.evaluate import (
    _INSIDE,
    Evaluation,
    check_holdout,
    seen_in_fitting,
)
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.survival.curves import estimate
from modelling_toolkit.survival.lives import Lives, cut_evenly, cut_lives, find_cause, read_lives
from modelling_toolkit.survival.model import SurvivalModel, share_out

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart

ENDED = "ended"  # what charts call the target if any ending counts
PLAIN = "expected_without_factors"
_BANDS = 10  # of time
_FEWEST = 10  # rows left, for a curve to go on
_GRID = 60  # times along each curve
_MOST_ENDINGS = 2_000  # to rank by. More changes the third decimal place at most.
_AT_ONCE = 5_000_000
_TIE = 1e-9
_LEAST_WATCHED = 0.05  # caps the weight of any one ending


def EvaluateSurvival(
    model: SurvivalModel, data: Dataset, cause: str | None = None, *, final: bool = False
) -> SurvivalEvaluation:
    """Measure a survival model on a dataset, normally the test set.

    Rows still going are used too. The model gives the number of endings expected in the time that
    each row was watched. The test compares the total with how many ended.

    Args:
        model: the result of ``FitSurvival``.
        data: the test set.
        cause: test one kind of ending. The default is all of them together.
        final: confirm that you mean to use the holdout set, as in ``EvaluateModel``.
    """
    if not isinstance(model, SurvivalModel):
        raise TypeError(
            f"EvaluateSurvival takes a model from FitSurvival, not a {type(model).__name__}."
        )
    expect_dataset(data, "EvaluateSurvival")
    check_holdout(model, data, final)
    evaluation = SurvivalEvaluation(model, data, cause)
    announce("\n  ".join([repr(evaluation), *seen_in_fitting(model, data)]))
    return evaluation


@dataclass(frozen=True)
class _Counts:
    """A survival model in the form that ``Evaluation`` reads: endings against those expected.

    Each row's weight is what a model without factors expects. A rate is then a risk relative to
    the average, which does not depend on how long the row was watched.
    """

    engine: str
    fingerprint: str
    features: list[str]
    meta: dict[str, Any]
    target: str
    exposure: str
    expected: np.ndarray
    objective: Objective = Objective("poisson", 1)

    @property
    def tuned(self) -> dict[str, Any]:
        return {}

    def actual(self, frame: pl.DataFrame) -> pl.Series:
        return frame[self.target]

    def predict(self, data: Dataset) -> pl.Series:
        return pl.Series(self.expected)


class SurvivalEvaluation(Evaluation):
    """Actual and expected endings, with every comparison of ``Evaluation`` and some of its own.

    An expected number of endings allows for how long each row was watched. Rates are relative to
    a model without factors, so 2 is twice the average risk.

    ``metrics`` adds ``concordance``: how often, of two rows still going, the model picks the one
    that ends first. Chance alone gives 0.5. It also adds ``slope``, which is 1 if risks are as far
    apart as the model says. Below 1, high risks are overstated and low ones understated, as in a
    model that fits chance patterns.
    """

    def __init__(self, model: SurvivalModel, data: Dataset, cause: str | None = None) -> None:
        lives, frame = read_lives(data, "EvaluateSurvival", model.causes)
        chosen = find_cause(cause, model.causes)
        self.survival = model
        self.cause = cause
        self._chosen = [chosen] if chosen else list(range(1, len(model.causes) + 1))
        self._lives, self._rows = lives, frame
        ended = np.isin(lives.cause, self._chosen)
        if not ended.any():
            raise ValueError("Nothing has ended in this data, so there is nothing to compare with.")
        cuts = cut_evenly(lives.stop[ended], _BANDS)
        self._edges = np.concatenate([[0.0], cuts, [lives.stop.max()]])
        expected = np.diff(self._totals(self._edges, self._chosen), axis=1)
        plain = np.diff(self._totals(self._edges, self._chosen, plain=True), axis=1)

        roles = data.roles
        self._time_name = roles.exposure
        target = roles.target if len(model.causes) == 1 else cause or ENDED
        counts = _Counts(
            model.engine, model.fingerprint, model.features,
            {**model.meta, "mean": 1.0}, target, PLAIN, expected.sum(axis=1),
        )  # fmt: skip
        dropped = {roles.target, roles.exposure, target, PLAIN} & set(frame.columns)
        own = frame.drop(dropped).with_columns(
            pl.Series(target, ended.astype(float)), pl.Series(PLAIN, plain.sum(axis=1))
        )
        super().__init__(counts, _with_frame(data, own))
        # The same, for each row in each band of time, to see effects that change as time passes.
        pieces = cut_lives(lives, cuts)
        kept = {roles.group: own[roles.group][pieces.row]} if roles.group in own.columns else {}
        cut = pl.DataFrame({
            "band": pieces.band, PLAIN: plain[pieces.row, pieces.band],
            target: np.isin(pieces.cause, self._chosen).astype(float), **kept,
        })  # fmt: skip
        counts = replace(counts, expected=expected[pieces.row, pieces.band])
        self._pieces = Evaluation(counts, _with_frame(data, cut))
        for name in ("deviance", "deviance_explained"):
            self.metrics[name] = self._pieces.metrics[name]
        self.metrics["slope"] = _slope(
            self._pieces.frame["actual"].to_numpy(), self._pieces.frame["expected"].to_numpy(),
            self._pieces.frame["weight"].to_numpy(),
        )  # fmt: skip
        self.metrics["concordance"] = self._concordance(ended)

    def ae_by_time(self) -> pl.DataFrame:
        """Actual vs expected by time since the start, in bands with about as many endings each.

        A trend here means that the model has the wrong shape over time.
        """
        return self._ae_by_time().drop(_INSIDE)

    def curves(self, groups: int = 4) -> pl.DataFrame:
        """The share still going over time, actual and expected, for groups of predicted risk.

        Group 1 has the lowest risk. With ``cause``, it is the chance of having ended in that way.
        ``actual`` is the Kaplan-Meier estimate with its 95% range, and ``expected`` averages the
        model over those still being watched at each time, so both allow in the same way for rows
        that are no longer watched. A curve stops when fewer than ten rows are left.
        """
        if not 1 <= groups <= 8:
            raise ValueError("groups must be between 1 and 8.")
        lives, every = self._lives, len(self.survival.causes)
        ended = np.isin(lives.cause, self._chosen)
        steps = np.arange(1, _GRID + 1) / _GRID
        grid = np.unique(np.quantile(lives.stop[ended], steps, method="nearest"))
        times = np.concatenate([[0.0], grid])
        causes = [self._chosen] if len(self._chosen) == every else [[k + 1] for k in range(every)]
        reach = self._reach(times)
        totals = [
            np.diff(self.survival.total_hazard(self._rows, reach, part, counting=False), axis=1)
            for part in causes
        ]
        watched = np.diff(reach, axis=1)
        risk = self.survival.total_hazard(
            self._rows, np.full((len(lives.stop), 1), self._edges[-2]), self._chosen
        )[:, 0]
        ones = pl.repeat(1.0, len(risk), eager=True)
        order = equal_bins(pl.Series(risk), ones, groups).rank("dense").to_numpy().astype(int)
        parts = []
        for number in range(1, order.max() + 1):
            rows = order == number
            exposure = watched[rows].sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                rises = [t[rows].sum(axis=0) / exposure * np.diff(times) for t in totals]
            built = [np.cumsum(rise)[None, :] for rise in rises]
            if self.cause is None or every == 1:
                expected = np.exp(-built[0][0])
                column, wanted = "going", None
            else:
                column, wanted = "chance", self._chosen[0]
                expected = share_out(built, wanted)[0]
            own = lives.take(rows)
            left = ((own.entry[:, None] < grid) & (own.stop[:, None] >= grid)).sum(axis=0)
            seen = estimate(own, every).at(grid, wanted)
            parts.append(seen.select(
                pl.lit(number).alias("group"), pl.lit(int(rows.sum())).alias("rows"), "time",
                pl.col(column).alias("actual"), "low", "high",
                pl.Series("expected", expected).fill_nan(None), pl.Series("at_risk", left),
            ))  # fmt: skip
        # The end of a curve based on a few rows tells little, but readers notice it first.
        return pl.concat(parts).filter(
            pl.col("actual").is_not_null(), pl.col("expected").is_not_null(),
            pl.col("at_risk") >= _FEWEST,
        )  # fmt: skip

    # --- Charts. The options are the same for every chart. See docs/charts.md ---

    def plot(self, groups: int = 4, **options: Unpack[ChartOptions]) -> Chart:
        """Chart ``curves``: whether each group of predicted risk lasts as long as expected."""
        from modelling_toolkit.survival.plot import plot_tested_curves

        about = self._about(options)
        return plot_tested_curves(
            self.curves(groups), self._edges[-2], self.cause, self._time_name, about,
            options=options,
        )  # fmt: skip

    def plot_ae_by_time(self, **options: Unpack[ChartOptions]) -> Chart:
        """Chart ``ae_by_time``, to see whether the model has the right shape over time."""
        from modelling_toolkit.evaluation.plots import plot_actual_expected

        table = self._ae_by_time().drop("total_variance")
        return plot_actual_expected(
            table, self._time_name, about=self._about(options), options=options
        )

    def plot_residuals(self, **options: Unpack[ChartOptions]) -> Chart:
        """Not for survival, where a row ends once at most. Use ``plot`` or ``plot_ae_by_time``."""
        raise ValueError(
            "A row ends once at most, so this check does not apply. Use plot() or "
            "plot_ae_by_time()."
        )

    def _ae_by_time(self) -> pl.DataFrame:
        names = [f"{low:.4g} to {high:.4g}" for low, high in
                 zip(self._edges[:-1], self._edges[1:], strict=True)]  # fmt: skip
        band = self._pieces.frame["band"]
        labels = band.replace_strict(list(range(len(names))), names, return_dtype=pl.String)
        return self._pieces._tabulate({self._time_name: (band.cast(pl.Float64), labels)})

    def _reach(self, times: np.ndarray) -> np.ndarray:
        """How far each row had been watched by each time."""
        lives = self._lives
        return np.clip(times[None, :], lives.entry[:, None], lives.stop[:, None])

    def _totals(self, times: np.ndarray, causes: Sequence[int], plain: bool = False) -> np.ndarray:
        reach = self._reach(times)
        if not plain:
            return self.survival.total_hazard(self._rows, reach, causes)
        hazards = [self.survival.baseline[cause - 1] for cause in causes]
        rows = self._rows.select(pl.first())
        return sum(h.cumulative(h.score(rows), reach, counting=True) for h in hazards)

    def _concordance(self, ended: np.ndarray) -> float | None:
        """Of pairs where one row ended while the other was still going, the share ranked right.

        The rank is by the hazard so far at the time of the ending (Antolini and others, 2005).
        Late endings are seen less often, because fewer rows are still watched, so they get more
        weight (Uno and others, 2011). The last tenth are left out, where a few would get most of
        it. Ties count as half.
        """
        lives = self._lives
        watched = _still_watched(lives)
        ends = np.flatnonzero(ended & (lives.stop <= self._edges[-2]))
        if len(ends) > _MOST_ENDINGS:
            ends = np.sort(np.random.default_rng(0).choice(ends, _MOST_ENDINGS, replace=False))
        right = pairs = 0.0
        step = max(1, _AT_ONCE // len(ended))
        for low in range(0, len(ends), step):
            part = ends[low : low + step]
            times = lives.stop[part]
            spread = np.broadcast_to(times, (len(ended), len(part)))
            total = self.survival.total_hazard(self._rows, spread, self._chosen)
            mine = total[part, np.arange(len(part))]
            others = (lives.entry[:, None] < times) & (
                (lives.stop[:, None] > times) | ((lives.stop[:, None] == times) & ~ended[:, None])
            )
            close = np.abs(total - mine) <= _TIE * mine
            won = (others & (total < mine) & ~close).sum(axis=0)
            weight = 1 / np.maximum(watched(times), _LEAST_WATCHED) ** 2
            right += float(weight @ (won + (others & close).sum(axis=0) / 2))
            pairs += float(weight @ others.sum(axis=0))
        return right / pairs if pairs else None

    def _about(self, options: ChartOptions):
        from modelling_toolkit.survival.plot import AboutRisk

        names = Options.read(options)
        what = "" if self.cause is None else f": {names.name(self.cause)}"
        return AboutRisk(
            target=f"endings{what}",
            rate=f"rate of ending{what}",
            weight="Expected without factors",
            model=names.name(self.model.engine),
            source=f"Data: {self.name}, {self.frame.height:,} rows",
        )

    def __repr__(self) -> str:
        shown = {
            "explains {:.1%}": self.metrics["deviance_explained"],
            "A/E {:.3f}": self.metrics["actual_vs_expected"],
            "slope {:.2f}": self.metrics["slope"],
            "concordance {:.3f}": self.metrics["concordance"],
        }
        what = "" if self.cause is None else f" for {self.cause}"
        summary = f"Tested {self.model.engine}{what} on {self.name}: " + ", ".join(
            text.format(value) for text, value in shown.items() if value is not None
        )
        return "\n  ".join([summary, *self.model.meta.get("open_decisions", [])])


def _slope(actual: np.ndarray, expected: np.ndarray, plain: np.ndarray) -> float | None:
    """The power of the predicted relative risk that fits best, by a Poisson regression."""
    known = (expected > 0) & (plain > 0)
    actual, plain = actual[known], plain[known]
    risk = np.log(expected[known] / plain)
    if np.ptp(risk) < _TIE:
        return None
    x = np.column_stack([np.ones(len(risk)), risk])
    effects = np.array([0.0, 1.0])
    for _ in range(50):
        mean = plain * np.exp(np.clip(x @ effects, -50, 50))
        change = np.linalg.lstsq((x * mean[:, None]).T @ x, x.T @ (actual - mean), rcond=None)[0]
        effects = effects + np.clip(change, -1, 1)
        if np.abs(change).max() < 1e-8:
            break
    return float(effects[1])


def _still_watched(lives: Lives) -> Callable[[np.ndarray], np.ndarray]:
    """The share who would still be watched just before each time, if nothing ever ended."""
    left = replace(lives, cause=(lives.cause == 0).astype(int), causes=["left"])
    steps = estimate(left, 1)
    share = np.concatenate([[1.0], steps.going])
    return lambda times: share[np.searchsorted(steps.times, times, side="left")]


def _with_frame(data: Dataset, frame: pl.DataFrame) -> Dataset:
    return Dataset(
        name=data.name, stage=data.stage, fingerprint="", roles=data.roles, n_rows=frame.height,
        columns=frame.columns, frame=frame,
    )  # fmt: skip
