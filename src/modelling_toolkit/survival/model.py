"""The fitted SurvivalModel: chances and times for any rows, and what each feature does."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.charts.options import ChartOptions
from modelling_toolkit.core.checks import as_frame, expect_columns
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.models.model import Model
from modelling_toolkit.survival.accelerated import CURVES
from modelling_toolkit.survival.hazards import Hazard, read_hazard
from modelling_toolkit.survival.lives import cause_or_only, find_cause

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart

_STEPS = 200  # times to work out chances of several endings, and averages, from
_AT_ONCE = 5_000_000


class SurvivalModel:
    """How fast each row is expected to end, and in which way.

    ``terms`` has what the model learned. For "cox" it gives hazard ratios against each feature's
    most common level: 1.2 means ending 20% faster. For the curves it gives time ratios, where 1.2
    means lasting 20% longer. Ranges are 95%.
    """

    def __init__(
        self, key: str, meta: dict[str, Any], terms: pl.DataFrame, state: bytes, train: Dataset
    ) -> None:
        self.fingerprint = key
        self.meta = meta
        self.terms = terms.drop("cause") if len(meta["causes"]) == 1 else terms
        self.engine: str = meta["engine"]
        self.causes: list[str] = meta["causes"]
        self._state = state
        self._train = train

    @cached_property
    def hazards(self) -> list[Hazard]:
        """One for each ending."""
        return [read_hazard(saved) for saved in json.loads(self._state)]

    @property
    def features(self) -> list[str]:
        return self.meta["features"]

    @property
    def last(self) -> float:
        """The last time that can be predicted: that of the data, unless the model is a curve."""
        return np.inf if self.engine in CURVES else self.meta["last"]

    def predict(
        self,
        data: Dataset | pl.DataFrame | Any,
        at: float | Sequence[float],
        *,
        cause: str | None = None,
        passed: str | float | None = None,
    ) -> pl.DataFrame:
        """The chance that each row is still going after each time, with a column for each.

        Args:
            data: rows to score, as a Dataset or a raw frame.
            at: one time or several, from the start, or from now with ``passed``.
            cause: an ending, to give the chance that the row has ended in that way instead.
            passed: how long each row has already lasted, as a column or one number. The chances
                are then for rows known to be still going.
        """
        chosen = find_cause(cause, self.causes)
        times = np.atleast_1d(np.asarray(at, dtype=float))
        if not (times > 0).all():
            raise ValueError("Each time in at= must be above zero.")
        frame = data.frame if isinstance(data, Dataset) else as_frame(data)
        already = self._passed(frame, passed)
        self._check_reach(times, already)
        # In order, and put back afterwards.
        order = np.argsort(times)
        found = np.concatenate([
            self._chances(part, times[order], start, chosen) for part, start in
            self._parts(frame, already, len(times) if chosen is None else _STEPS)
        ])  # fmt: skip
        table = pl.DataFrame(
            found[:, np.argsort(order)], schema=[f"{t:g}" for t in times], orient="row"
        )
        return table.fill_nan(None)

    def expected_time(
        self,
        data: Dataset | pl.DataFrame | Any,
        within: float | None = None,
        *,
        passed: str | float | None = None,
    ) -> pl.DataFrame:
        """How long each row is expected to last from now, counting at most ``within``.

        ``mean`` is the average time, and ``half_by`` the time by which there is an even chance of
        having ended, which is empty if that is later than ``within``. By default ``within`` is
        the last time in the training data.
        """
        frame = data.frame if isinstance(data, Dataset) else as_frame(data)
        already = self._passed(frame, passed)
        if within is None:
            within = self.meta["last"] - (0 if self.engine in CURVES else float(already.max()))
        if not within > 0:
            raise ValueError("within must be above zero, and before the last time in the data.")
        times = np.linspace(0, within, _STEPS + 1)
        self._check_reach(times, already)
        means, halves = [], []
        for part, start in self._parts(frame, already, _STEPS):
            chance = np.column_stack(
                [np.ones(part.height), self._chances(part, times[1:], start, None)]
            )
            means.append(((chance[:, 1:] + chance[:, :-1]) / 2 * np.diff(times)).sum(axis=1))
            below = chance <= 0.5
            reached = below.any(axis=1)
            place = np.maximum(below.argmax(axis=1), 1)
            rows = np.arange(part.height)
            high, low = chance[rows, place - 1], chance[rows, place]
            share = (high - 0.5) / np.maximum(high - low, 1e-300)
            halves.append(np.where(reached, times[place - 1] + share * times[1], np.nan))
        return pl.DataFrame(
            {"mean": np.concatenate(means), "half_by": np.concatenate(halves)}
        ).with_columns(pl.col("half_by").fill_nan(None))

    def expected_endings(
        self, frame: pl.DataFrame, start: np.ndarray, stop: np.ndarray, cause: int
    ) -> np.ndarray:
        """How many times each row would be expected to end between two times, if it could repeat.

        This is the cumulative hazard. Its total matches the actual number of endings if the model
        is right, whatever is still going, which is what makes actual vs expected work.
        """
        hazard = self.hazards[cause - 1]
        between = np.column_stack([start, stop])
        parts = []
        step = max(1, _AT_ONCE // 50)
        for low in range(0, max(frame.height, 1), step):
            scored = hazard.score(frame[low : low + step])
            total = hazard.cumulative(scored, between[low : low + step])
            parts.append(total[:, 1] - total[:, 0])
        return np.concatenate(parts)

    def rate_model(self, cause: str | None = None) -> Model:
        """The engine's own model of the rate of ending, for its importance and effects.

        Only for engines of ``FitModel``. Its ``time_passed`` feature is the time since the start.
        """
        hazard = self.hazards[cause_or_only(cause, self.causes) - 1]
        engine = getattr(hazard, "engine", None)
        if engine is None:
            raise ValueError(f"{self.engine} explains itself in terms, plot() and plot_effect().")
        terms = self.terms
        if "cause" in terms.columns:
            terms = terms.filter(pl.col("cause") == cause).drop("cause")
        return Model(self.fingerprint, engine[0], terms, engine[1])

    def changes(self, cause: str | None = None) -> pl.DataFrame:
        """Whether each feature's effect changes over time, which a hazard ratio cannot show.

        ``p_value`` is how often a feature with a steady effect would look this unsteady. "all"
        tests every feature together. Only for "cox" without ``varies``.
        """
        number = cause_or_only(cause, self.causes)
        rows = self.meta["details"][self.causes[number - 1]].get("changes")
        if rows is None:
            raise ValueError('Only a "cox" model without varies= has this test.')
        return pl.DataFrame(rows).with_columns(pl.col("feature").replace("", "all"))

    def effect_over_time(
        self, feature: str, cause: str | None = None, periods: int = 4
    ) -> pl.DataFrame:
        """A feature's hazard ratio in each period of time, with the other effects held.

        A number is compared at its 90th percentile against its 10th. A category has its three
        most common levels against the usual one. Only for "cox".
        """
        from modelling_toolkit.survival.changes import effect_over_time

        number = cause_or_only(cause, self.causes)
        self._check_cox(feature)
        return effect_over_time(self, self._train, feature, number, periods)

    # --- Charts. The options are those of every chart: see docs/charts.md ---

    def plot(self, cause: str | None = None, **options: Unpack[ChartOptions]) -> Chart:
        """What each feature does, with a range for each level. Only for "cox" and the curves."""
        from modelling_toolkit.survival.plot import plot_terms

        number = cause_or_only(cause, self.causes)
        return plot_terms(self, self._own_terms(number), self.causes[number - 1], options=options)

    def plot_effect(
        self, feature: str, cause: str | None = None, **options: Unpack[ChartOptions]
    ) -> Chart:
        """What one feature does, level by level. Only for "cox" and the curves."""
        from modelling_toolkit.survival.plot import plot_effect

        number = cause_or_only(cause, self.causes)
        terms = self._own_terms(number)
        expect_columns([feature], terms["feature"].unique().to_list())
        terms = terms.filter(pl.col("feature") == feature)
        return plot_effect(self, terms, feature, self.causes[number - 1], options=options)

    def plot_over_time(
        self, feature: str, cause: str | None = None, periods: int = 4,
        **options: Unpack[ChartOptions],
    ) -> Chart:  # fmt: skip
        """Whether a feature's effect holds as time passes: ``effect_over_time``."""
        from modelling_toolkit.survival.plot import plot_over_time

        table = self.effect_over_time(feature, cause, periods)
        ending = self.causes[(find_cause(cause, self.causes) or 1) - 1]
        test = None
        if (rows := self.meta["details"][ending].get("changes")) is not None:
            test = next((row["p_value"] for row in rows if row["feature"] == feature), None)
        return plot_over_time(self, table, feature, ending, test, options=options)

    def plot_rows(
        self,
        rows: pl.DataFrame | Dataset | Any,
        names: Sequence[str] | None = None,
        *,
        cause: str | None = None,
        until: float | None = None,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """The chance that each of up to six rows is still going, or has ended in one way."""
        from modelling_toolkit.survival.plot import plot_rows

        frame = rows.frame if isinstance(rows, Dataset) else as_frame(rows)
        if not 1 <= frame.height <= 6:
            raise ValueError(f"This draws 1 to 6 rows, not {frame.height}.")
        names = [f"Row {i + 1}" for i in range(frame.height)] if names is None else list(names)
        if len(names) != frame.height or len(set(names)) < len(names):
            raise ValueError("names needs a different name for each row.")
        until = self.meta["last"] if until is None else until
        times = np.linspace(0, until, _STEPS + 1)
        chances = self.predict(frame, times[1:], cause=cause)
        start = 1.0 if cause is None else 0.0
        table = pl.DataFrame({"time": times}).with_columns(
            pl.Series(name, [start, *chances.row(i)], pl.Float64) for i, name in enumerate(names)
        )
        return plot_rows(self, table, names, cause, options=options)

    # --- Inside ---

    def _own_terms(self, cause: int) -> pl.DataFrame:
        if "std_error" not in self.terms.columns:
            raise ValueError(
                f"{self.engine} has no ratio for each level. Use rate_model(), whose plot() and "
                "plot_effect(feature, data) show what it learned."
            )
        if "cause" not in self.terms.columns:
            return self.terms
        return self.terms.filter(pl.col("cause") == self.causes[cause - 1]).drop("cause")

    def _check_cox(self, feature: str) -> None:
        if self.engine != "cox" or self.meta["params"].get("varies"):
            raise ValueError('This is only for a "cox" model without varies=.')
        expect_columns([feature], self.terms["feature"].unique().to_list())

    def _passed(self, frame: pl.DataFrame, passed: str | float | None) -> np.ndarray:
        if isinstance(passed, str):
            expect_columns([passed], frame.columns)
            already = frame[passed].cast(pl.Float64).fill_null(0.0).to_numpy()
        else:
            already = np.full(frame.height, float(passed or 0))
        if len(already) and already.min() < 0:
            raise ValueError(
                "passed is the time that has already gone by, so it cannot be negative."
            )
        return already

    def _check_reach(self, times: np.ndarray, already: np.ndarray) -> None:
        furthest = times.max() + already.max(initial=0)
        if furthest > self.last * (1 + 1e-9):
            announce(
                f"Scoring: the training data stops at {self.last:.4g}, so chances beyond that are "
                f"empty. Use a curve, such as {next(iter(CURVES))!r}, to go further."
            )

    def _parts(self, frame: pl.DataFrame, already: np.ndarray, columns: int):
        step = max(1, _AT_ONCE // max(columns, 1) // max(len(self.causes), 1))
        for low in range(0, max(frame.height, 1), step):
            yield frame[low : low + step], already[low : low + step]

    def _chances(
        self, frame: pl.DataFrame, times: np.ndarray, already: np.ndarray, cause: int | None
    ) -> np.ndarray:
        """Rows by times, which are in order. ``cause`` is None for the chance of still going."""
        grid = times
        if cause is not None and len(self.causes) > 1:
            grid = np.unique(np.concatenate([np.linspace(0, times[-1], _STEPS + 1)[1:], times]))
        whole = already[:, None] + np.concatenate([[0.0], grid])
        totals = []
        for hazard in self.hazards:
            scored = hazard.score(frame)
            for note in scored.notes:
                announce(f"Scoring: {note}")
            total = hazard.cumulative(scored, whole)
            totals.append(total[:, 1:] - total[:, :1])
        if cause is None:
            found = np.exp(-sum(totals))
        elif len(self.causes) == 1:
            found = -np.expm1(-totals[0])
        else:
            found = _share_out(totals, cause)[:, np.searchsorted(grid, times)]
        return np.where(already[:, None] + times > self.last * (1 + 1e-9), np.nan, found)

    def __repr__(self) -> str:
        meta = self.meta
        ends = ", ".join(
            f"{n:,} {name}" for name, n in zip(self.causes, meta["counts"], strict=True)
        )
        lines = [
            f"Survival model {self.engine}: {ends}, {len(self.features)} features, "
            f"{meta['n_rows']:,} rows watched for {meta['watched']:,.0f} in all"
        ]
        for name in self.causes:
            told = _describe(meta["details"][name], self.engine)
            if told:
                lines.append(f"  {told}" if len(self.causes) == 1 else f"  {name}: {told}")
        if (strongest := self._strongest()) is not None:
            lines.append(f"  strongest: {strongest}")
        return "\n".join([*lines, *(f"  note: {note}" for note in meta["notes"])])

    def _strongest(self) -> str | None:
        """The levels furthest from their usual one, by how sure that is."""
        terms = self.terms
        if "std_error" not in terms.columns:
            return None
        ratio = "hazard_ratio" if "hazard_ratio" in terms.columns else "time_ratio"
        sure = terms.filter(pl.col("std_error") > 0).with_columns(
            z=(pl.col("coefficient") / pl.col("std_error")).abs()
        )
        best = sure.sort("z", descending=True).unique("feature", keep="first", maintain_order=True)
        return ", ".join(
            f"{row['feature']} {row['level']} {row[ratio]:.2f} ({row['low']:.2f} to {row['high']:.2f})"
            for row in best.head(3).iter_rows(named=True)
        ) or None  # fmt: skip


def _describe(details: dict[str, Any], engine: str) -> str:
    if engine == "cox":
        gain = details["log_likelihood"] - details["without_factors"]
        told = f"log likelihood {details['log_likelihood']:,.1f}, {gain:,.1f} above no factors"
        if (shared := details.get("frailty")) and shared["variance"]:
            told += (
                f". Risk varies between {shared['groups']:,} values of {shared['column']} with a "
                f"variance of {shared['variance']:.2f}"
            )
        return told
    if engine in CURVES:
        return f"log likelihood {details['log_likelihood']:,.1f}, AIC {details['aic']:,.1f}"
    if "bands" in details:
        return f"fitted to {details['rows']:,} pieces of time in {details['bands']} bands"
    return ""


def _share_out(totals: list[np.ndarray], cause: int) -> np.ndarray:
    """The chance of one ending by each time, when the others can come first."""
    everything = sum(totals)
    going = np.exp(-everything)
    before = np.column_stack([np.ones(len(going)), going[:, :-1]])
    rises = [np.diff(total, axis=1, prepend=0) for total in totals]
    all_rises = sum(rises)
    share = np.divide(rises[cause - 1], all_rises, out=np.zeros_like(going), where=all_rises > 0)
    return np.cumsum((before - going) * share, axis=1)
