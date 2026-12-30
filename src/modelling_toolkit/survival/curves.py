"""EstimateSurvival: how many are still going after each time, straight from the data."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl
from scipy.stats import chi2, norm

from modelling_toolkit.charts.options import ChartOptions
from modelling_toolkit.core.checks import expect_columns
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.evaluation.bins import equal_bins, range_label
from modelling_toolkit.survival.lives import Lives, find_cause, read_lives

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart

LEVEL = 0.95
ALL = "all"
MISSING = "(missing)"
_Z = float(norm.ppf(0.5 + LEVEL / 2))
_MOST_GROUPS = 12  # of a column of numbers, before it is cut into bands
_BANDS = 4
_THIN = 10  # fewer at risk than this, early on, can swing the whole curve


def EstimateSurvival(data: Dataset, by: str | None = None) -> SurvivalCurve:
    """Estimate how many are still going after each time, allowing for those not yet ended.

    This is the Kaplan-Meier estimate. With several kinds of ending, the chance of each one allows
    for the others (Aalen and Johansen). Rows that were first seen late only count from then.

    Args:
        data: the result of ``MakeLifetimes``, or any dataset whose target says how each row ended
            and whose exposure is its time.
        by: a column, to have a curve for each of its values. Numbers are cut into four bands.
    """
    lives, frame = read_lives(data, "EstimateSurvival")
    if by is not None:
        expect_columns([by], frame.columns)
    names = _groups(frame, by)
    curve = SurvivalCurve(lives, names, by, _describe(data, lives))
    announce(repr(curve))
    return curve


def _describe(data: Dataset, lives: Lives) -> dict[str, Any]:
    roles = data.roles
    return {
        "name": data.name,
        "target": roles.target,
        "time": roles.exposure,
        "rows": len(lives.stop),
    }


def _groups(frame: pl.DataFrame, by: str | None) -> pl.Series:
    if by is None:
        return pl.Series([ALL] * frame.height)
    values = frame[by]
    if values.dtype.is_numeric() and values.n_unique() > _MOST_GROUPS:
        bins = equal_bins(values, pl.repeat(1.0, frame.height, eager=True), _BANDS)
        table = pl.DataFrame({"bin": bins, "value": values})
        ends = table.select(
            pl.struct(low=pl.col("value").min().over("bin"), high=pl.col("value").max().over("bin"))
        ).to_series()
        return ends.map_elements(range_label, pl.String)
    return values.cast(pl.String).fill_null(MISSING)


class SurvivalCurve:
    """The share still going after each time, by group, and the chance of each kind of ending.

    ``table`` has a row for each time that something ended: ``at_risk`` is how many were still
    being watched just before it. ``going`` is the share still going after it. Ranges are 95%.
    """

    def __init__(
        self, lives: Lives, names: pl.Series, by: str | None, meta: dict[str, Any]
    ) -> None:
        self.meta = meta
        self.by = by
        self.causes: list[str] = lives.causes
        self._lives = lives
        self._names = names
        order = names.value_counts().sort(["count", names.name], descending=[True, False])
        self.groups: list[str] = order[names.name].to_list()
        if by is not None:
            self.groups = _in_order(self.groups)
        self._members = {name: (names == name).to_numpy() for name in self.groups}
        self._steps = {
            name: estimate(lives.take(rows), len(lives.causes))
            for name, rows in self._members.items()
        }

    @property
    def table(self) -> pl.DataFrame:
        """One row for each time that something ended, in each group."""
        parts = [self._labelled(name, steps.table(None)) for name, steps in self._steps.items()]
        return pl.concat(parts)

    def chances(self, cause: str | None = None) -> pl.DataFrame:
        """The chance of having ended in each way by each time. ``cause`` keeps only one."""
        chosen = find_cause(cause, self.causes)
        parts = [
            self._labelled(name, steps.table(k)).with_columns(cause=pl.lit(self.causes[k - 1]))
            for name, steps in self._steps.items()
            for k in ([chosen] if chosen else range(1, len(self.causes) + 1))
        ]
        return pl.concat(parts)

    def at(self, times: float | Sequence[float], cause: str | None = None) -> pl.DataFrame:
        """The share still going after each time, or with ``cause``, the chance of that ending.

        It is empty beyond the last time that anyone in the group was watched.
        """
        times = np.atleast_1d(np.asarray(times, dtype=float))
        chosen = find_cause(cause, self.causes)
        parts = [self._labelled(name, s.at(times, chosen)) for name, s in self._steps.items()]
        return pl.concat(parts)

    def quantiles(self, shares: float | Sequence[float] = 0.5) -> pl.DataFrame:
        """The time by which each share has ended, such as 0.5 for the median, with its range.

        It is empty if fewer than that have ended by the last time watched.
        """
        shares = np.atleast_1d(np.asarray(shares, dtype=float))
        if not ((shares > 0) & (shares < 1)).all():
            raise ValueError("Each share must be between 0 and 1, such as 0.5 for the median.")
        parts = [self._labelled(name, s.quantiles(shares)) for name, s in self._steps.items()]
        return pl.concat(parts)

    def mean_time(self, within: float | None = None) -> pl.DataFrame:
        """How long each group lasts on average, counting at most ``within``, with its range.

        This is the area under the curve. Groups can be compared by it whatever the shape of their
        curves, unlike with a hazard ratio. The default is the last time that every group was
        watched.
        """
        reach = min(steps.last for steps in self._steps.values())
        within = reach if within is None else float(within)
        if not 0 < within <= reach:
            raise ValueError(
                f"within must be above zero, and at most {reach:.4g}, where a group ends."
            )
        parts = [self._labelled(name, s.mean_time(within)) for name, s in self._steps.items()]
        return pl.concat(parts)

    def compare(self, cause: str | None = None) -> pl.DataFrame:
        """Whether groups end at different rates: actual endings against those if all were alike.

        ``p_value`` is from the log-rank test for all groups together, so it is the same on each
        row. With ``cause``, only that ending counts. The default is all of them.
        """
        if self.by is None or len(self.groups) < 2:
            raise ValueError("Comparing needs two groups or more. Pass by= to EstimateSurvival.")
        chosen = find_cause(cause, self.causes)
        group = np.zeros(len(self._names), dtype=int)
        for i, name in enumerate(self.groups):
            group[self._members[name]] = i
        lives = self._lives
        ended = lives.ended if chosen is None else lives.cause == chosen
        actual, expected, statistic, freedom = log_rank(lives, ended, group, len(self.groups))
        return pl.DataFrame({
            self.by: self.groups, "rows": [int(m.sum()) for m in self._members.values()],
            "actual": actual, "expected": expected,
            "ratio": np.divide(actual, expected, out=np.full(len(actual), np.nan),
                               where=expected > 0),
        }).with_columns(
            p_value=pl.lit(float(chi2.sf(statistic, freedom)) if freedom else None, pl.Float64)
        )  # fmt: skip

    # --- Charts. The options are the same for every chart. See docs/charts.md ---

    def plot(self, cause: str | None = None, **options: Unpack[ChartOptions]) -> Chart:
        """The share still going over time, or with ``cause``, the chance of that ending."""
        from modelling_toolkit.survival.plot import plot_curve

        return plot_curve(self, cause, options=options)

    def plot_causes(self, group: str | None = None, **options: Unpack[ChartOptions]) -> Chart:
        """How many have ended in each way by each time, stacked up to everyone."""
        from modelling_toolkit.survival.plot import plot_causes

        if group is None and len(self.groups) > 1:
            group = self.groups[0]
        if group is not None:
            expect_columns([group], self.groups)
        return plot_causes(self, group or self.groups[0], options=options)

    def _labelled(self, name: str, table: pl.DataFrame) -> pl.DataFrame:
        if self.by is None:
            return table
        return table.select(pl.lit(name).alias(self.by), pl.all())

    def __repr__(self) -> str:
        lives, meta = self._lives, self.meta
        counts = [int((lives.cause == k + 1).sum()) for k in range(len(self.causes))]
        ends = ", ".join(f"{n:,} {name}" for name, n in zip(self.causes, counts, strict=True))
        lines = [
            f"Survival of {meta['name']!r}, {meta['rows']:,} rows: {ends}, "
            f"{int((lives.cause == 0).sum()):,} still going"
        ]
        shown = self.groups[:6]
        middle = self.quantiles(0.5)
        for name in shown:
            row = (middle if self.by is None else middle.filter(pl.col(self.by) == name)).row(
                0, named=True
            )
            label = "" if self.by is None else f"{name}: "
            steps = self._steps[name]
            if row["time"] is not None:
                ends = " to ".join("beyond the data" if v is None else f"{v:.4g}"
                                   for v in (row["low"], row["high"]))  # fmt: skip
                lines.append(f"  {label}half have ended by {row['time']:.4g} ({ends})")
            else:
                left = steps.going[-1] if len(steps.going) else 1.0
                lines.append(
                    f"  {label}{left:.1%} are still going at {steps.last:.4g}, the last time"
                )
        if len(self.groups) > len(shown):
            lines.append(f"  and {len(self.groups) - len(shown)} more groups")
        if self.by is not None and len(self.groups) > 1 and lives.ended.any():
            p = self.compare()["p_value"][0]
            lines.append(
                f"  Groups that were alike would differ this much {_chance(p)} (log-rank test)"
            )
        if thin := [name for name in self.groups if self._steps[name].thin]:
            where = "" if self.by is None else f" for {', '.join(thin[:3])}"
            lines.append(
                f"  note: fewer than {_THIN} rows are at risk at some early times{where}, because "
                "rows were first seen late. One ending there moves the whole curve."
            )
        return "\n".join(lines)


def _chance(p: float) -> str:
    return "less than 1 time in 1,000" if p < 0.001 else f"{p:.1%} of the time"


def _in_order(groups: list[str]) -> list[str]:
    """Numbers and bands from low to high, and names with the largest group first."""

    def first(name: str) -> float:
        return float(name.split(" to ")[0])

    named = [g for g in groups if g != MISSING]
    with suppress(ValueError):
        named = sorted(named, key=first)
    return [*named, *(g for g in groups if g == MISSING)]


# --- The estimates --------------------------------------------------------------------------------


class Steps:
    """The estimate for one group. Every array has a value for each time that something ended."""

    def __init__(
        self, times: np.ndarray, at_risk: np.ndarray, ended: np.ndarray, last: float
    ) -> None:
        """``ended`` has a row for each kind of ending."""
        self.times, self.at_risk, self.ended, self.last = times, at_risk, ended, last
        total = ended.sum(axis=0)
        kept = 1 - total / at_risk
        self.going = np.cumprod(kept)
        self.before = np.concatenate([[1.0], self.going[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            # Everyone left has ended, so there is nothing more to be unsure of.
            self._rise = np.where(total < at_risk, total / (at_risk * (at_risk - total)), 0.0)
        self._greenwood = np.cumsum(self._rise)

    @property
    def thin(self) -> bool:
        """Whether few were at risk at a time before the largest number were."""
        if not len(self.at_risk):
            return False
        return bool((self.at_risk[: int(np.argmax(self.at_risk))] < _THIN).any())

    def chance(self, cause: int) -> np.ndarray:
        return np.cumsum(self.before * self.ended[cause - 1] / self.at_risk)

    def _error(self, cause: int) -> np.ndarray:
        """The standard error of the chance of one kind of ending (Marubini and Valsecchi, 1995)."""
        chance, ended, at_risk = self.chance(cause), self.ended[cause - 1], self.at_risk
        rise = self._rise
        first = (
            chance**2 * np.cumsum(rise) - 2 * chance * np.cumsum(chance * rise)
            + np.cumsum(chance**2 * rise)
        )  # fmt: skip
        second = np.cumsum(self.before**2 * (at_risk - ended) * ended / at_risk**3)
        shared = self.before * ended / at_risk**2
        third = chance * np.cumsum(shared) - np.cumsum(chance * shared)
        return np.sqrt(np.maximum(first + second - 2 * third, 0))

    def ranges(self, cause: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The estimate and its range, on the log(-log) scale so that it stays between 0 and 1."""
        if cause is None:
            value, error = self.going, self.going * np.sqrt(self._greenwood)
        else:
            value, error = self.chance(cause), self._error(cause)
        low, high = value.copy(), value.copy()
        inside = (value > 0) & (value < 1)
        kept = value[inside]
        spread = np.exp(_Z * error[inside] / np.abs(kept * np.log(kept)))
        low[inside], high[inside] = kept**spread, kept ** (1 / spread)
        return value, low, high

    def table(self, cause: int | None) -> pl.DataFrame:
        value, low, high = self.ranges(cause)
        ended = self.ended.sum(axis=0) if cause is None else self.ended[cause - 1]
        name = "going" if cause is None else "chance"
        table = pl.DataFrame({
            "time": self.times, "at_risk": self.at_risk.astype(int), "ended": ended.astype(int),
            name: value, "low": low, "high": high,
        })  # fmt: skip
        return table if cause is None else table.filter(pl.col("ended") > 0)

    def at(self, times: np.ndarray, cause: int | None) -> pl.DataFrame:
        start = 1.0 if cause is None else 0.0
        columns = [np.concatenate([[start], part]) for part in self.ranges(cause)]
        place = np.searchsorted(self.times, times, side="right")
        known = times <= self.last
        value, low, high = (np.where(known, part[place], np.nan) for part in columns)
        name = "going" if cause is None else "chance"
        return pl.DataFrame({"time": times, name: value, "low": low, "high": high}).with_columns(
            pl.exclude("time").fill_nan(None)
        )

    def mean_time(self, within: float) -> pl.DataFrame:
        inside = self.times < within
        edges = np.concatenate([[0.0], self.times[inside], [within]])
        levels = np.concatenate([[1.0], self.going[inside]])
        areas = levels * np.diff(edges)
        mean = float(areas.sum())
        ahead = np.cumsum(areas[::-1])[::-1][1:]  # the area after each time
        margin = _Z * float(np.sqrt((ahead**2 * self._rise[inside]).sum()))
        return pl.DataFrame({"within": [within], "mean": [mean], "low": [max(mean - margin, 0.0)],
                             "high": [min(mean + margin, within)]})  # fmt: skip

    def quantiles(self, shares: np.ndarray) -> pl.DataFrame:
        value, low, high = self.ranges(None)

        def first(line: np.ndarray, share: float) -> float | None:
            found = np.flatnonzero(line <= 1 - share + 1e-12)
            return float(self.times[found[0]]) if len(found) else None

        rows = [(s, first(value, s), first(low, s), first(high, s)) for s in shares]
        schema = dict.fromkeys(("share", "time", "low", "high"), pl.Float64)
        return pl.DataFrame(rows, schema, orient="row")


def estimate(lives: Lives, causes: int) -> Steps:
    times, place = np.unique(lives.stop[lives.ended], return_inverse=True)
    ended = np.zeros((causes, len(times)))
    np.add.at(ended, (lives.cause[lives.ended] - 1, place), 1.0)
    # At risk just before each time: seen by then, and not yet stopped.
    seen = np.searchsorted(np.sort(lives.entry), times, side="left")
    gone = np.searchsorted(np.sort(lives.stop), times, side="left")
    return Steps(times, (seen - gone).astype(float), ended, float(lives.stop.max()))


def log_rank(
    lives: Lives, ended: np.ndarray, group: np.ndarray, groups: int
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Actual and expected endings by group, with the test statistic and its degrees of freedom."""
    times = np.unique(lives.stop[ended])
    at_risk, actual = np.zeros((groups, len(times))), np.zeros((groups, len(times)))
    for g in range(groups):
        rows = group == g
        seen = np.searchsorted(np.sort(lives.entry[rows]), times, side="left")
        gone = np.searchsorted(np.sort(lives.stop[rows]), times, side="left")
        at_risk[g] = seen - gone
        actual[g] = np.bincount(np.searchsorted(times, lives.stop[rows & ended]),
                                minlength=len(times))  # fmt: skip
    total, all_ended = at_risk.sum(axis=0), actual.sum(axis=0)
    share = at_risk / total
    expected = (share * all_ended).sum(axis=1)
    scale = all_ended * (total - all_ended) / np.maximum(total - 1, 1)
    covariance = np.diag((share * scale).sum(axis=1)) - (share * scale) @ share.T
    gap = actual.sum(axis=1) - expected
    values, vectors = np.linalg.eigh(covariance)
    kept = values > 1e-9 * max(values.max(initial=0), 1e-300)
    along = vectors[:, kept].T @ gap
    return actual.sum(axis=1), expected, float((along**2 / values[kept]).sum()), int(kept.sum())
