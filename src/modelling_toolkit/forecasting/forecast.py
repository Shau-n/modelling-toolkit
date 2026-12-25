"""ForecastSeries: what a total or a rate will be in the next periods."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import LIBRARIES, read_frame, run_stage
from modelling_toolkit.core.checks import expect_columns, expect_dataset, expect_one_of
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.forecasting import methods as library
from modelling_toolkit.forecasting.series import NAMES, PERIODS, Period, prepare

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

CODE = ("core", "forecasting")
DEFAULT = ("ets", "arima", "theta")
COMBINED, REPEAT = "combined", "repeat"

_TESTS = 3
_MOST_PERIODS = 400
_LEAST_HISTORY = 8  # periods to fit on in a test
_LISTED = 5


def ForecastSeries(
    data: Dataset,
    horizon: int | None = None,
    *,
    by: str | Sequence[str] = (),
    every: str | None = None,
    methods: str | Sequence[str] = DEFAULT,
    level: float = 0.9,
    combine: str = "sum",
    gaps: str | None = None,
    drop_partial: bool = True,
    force: bool = False,
) -> Forecast:
    """Forecast the target over time, and test the same methods on the latest periods.

    Rows are added up in each period. If the data has an exposure, the forecast is the target per
    unit of exposure.

    Args:
        data: from ``LoadData``, with a target and a time column.
        horizon: how many periods to forecast. The default is about a year, or 4 weeks of days.
        by: columns that separate one series from another, such as "State".
        every: the length of a period: "day", "week", "month", "quarter" or "year", or "1d", "1w",
            "1mo", "1q" or "1y". Inferred by default.
        methods: any of "ets", "arima", "theta" and "chronos". With several, the forecast is
            their median.
        level: how often the actual value should fall in the range.
        combine: "sum" to add up the rows in a period, or "mean" to average them.
        gaps: "zero" or "interpolate", for periods without rows. By default they are zero if rows
            are being added up or other series have that period, and otherwise lie between their
            neighbours.
        drop_partial: leave out a first or last period that the data only partly covers.
        force: ignore the cache.
    """
    expect_dataset(data, "ForecastSeries")
    by = [by] if isinstance(by, str) else list(by)
    methods = [methods] if isinstance(methods, str) else list(methods)
    every = NAMES.get(every, every)
    _check(data, horizon, by, every, methods, level, combine, gaps)
    libraries = [*LIBRARIES]
    if set(methods) - {"chronos"}:
        libraries += library.CLASSICAL
    for name in methods:
        libraries += library.LIBRARIES.get(name, ())

    def compute() -> tuple[pl.DataFrame, dict[str, Any]]:
        series, period, notes = prepare(
            data.frame, data.roles, by, every, combine, gaps, drop_partial
        )
        return _forecast(series, period, notes, horizon or period.horizon, by, methods, level)

    inputs = [data.fingerprint, data.roles.target, data.roles.time, data.roles.exposure]
    inputs += [horizon, by, every, methods, level, combine, gaps, drop_partial]
    artefact = run_stage(
        "forecast", inputs, compute, code=CODE, libraries=tuple(libraries), force=force
    )
    unit = f" per {data.roles.exposure}" if data.roles.exposure and combine == "sum" else ""
    frame = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
    forecast = Forecast(
        frame, {**artefact.meta, "name": data.name, "label": f"{data.roles.target}{unit}"}
    )
    announce(f"{'Reloaded from cache' if artefact.hit else 'Forecast'}: {forecast!r}")
    return forecast


class Forecast:
    """A forecast for each series, and how the same methods did on past periods.

    ``table`` has the ``forecast`` for each period, which is named by its first day, and the
    ``low`` and ``high`` ends of its range. ``history`` has the values it was made from.
    """

    def __init__(self, frame: pl.DataFrame, meta: dict[str, Any]) -> None:
        self.meta = meta
        future = pl.col("actual").is_null()
        self.table = frame.filter(future).drop("actual")
        self.history = frame.filter(~future).drop("forecast", "low", "high")

    @property
    def scores(self) -> pl.DataFrame:
        """How each method did in the tests on past periods, best first.

        ``error`` is the average miss as a share of the average actual value. ``inside`` is the
        share of actual values within the range. "repeat" is the last season over again.
        """
        schema = {"method": pl.String, "error": pl.Float64, "inside": pl.Float64}
        return pl.DataFrame(self.meta["scores"], schema=schema).sort("error")

    def plot(self, *series: Any, **options: Unpack[ChartOptions]) -> Chart:
        """Draw the history, forecast and range.

        With several series, name one by its value in each ``by`` column: ``plot("NSW")``.
        ``options`` are those of every chart: see docs/charts.md.
        """
        from modelling_toolkit.forecasting.plot import plot_forecast

        return plot_forecast(self, series, options=options)

    def __repr__(self) -> str:
        meta, by = self.meta, self.meta["by"]
        period = PERIODS[meta["every"]]
        count = f", {meta['n_series']:,} series by {' and '.join(by)}" if by else ""
        ahead = _count(meta["horizon"], period.name)
        lines = [f"{meta['label']} in {meta['name']!r}, next {ahead}{count}"]
        level = f"{meta['level']:.0%}"
        if not by:
            for row in self.table.head(_LISTED).iter_rows(named=True):
                low, high = _number(row["low"]), _number(row["high"])
                value = _number(row["forecast"])
                lines.append(f"  {row['period']}: {value} ({level} range {low} to {high})")
            if self.table.height > _LISTED:
                lines.append(f"  and {self.table.height - _LISTED} more in table")
        lines += [f"  {line}" for line in self._verdict(period, level)]
        lines += [f"  note: {note}" for note in meta["notes"]]
        return "\n".join(lines)

    def _verdict(self, period: Period, level: str) -> list[str]:
        if not self.meta["scores"]:
            return ["There is too little history to test this forecast on past periods."]
        scores = {row["method"]: row for row in self.meta["scores"]}
        mine, naive = scores[COMBINED], scores[REPEAT]
        if mine["error"] is None:
            return ["Every value in the tests on past periods was zero, so they say nothing."]
        last = "value" if period.season == 1 else period.season_name
        most = _count(self.meta["tests"], "past test")
        lines = [
            f"In {'up to ' if self.meta['by'] else ''}{most} of {self.meta['horizon']} "
            f"{period.name}s each, it missed by {mine['error']:.1%} on average, and repeating the "
            f"last {last} by {naive['error']:.1%}. {mine['inside']:.0%} of values were in the "
            f"{level} range."
        ]
        if mine["error"] >= naive["error"]:
            lines.append(f"It did no better than repeating the last {last}, so do not rely on it.")
        return lines


def _check(data, horizon, by, every, methods, level, combine, gaps) -> None:
    roles = data.roles
    if data.stage in ("test", "holdout"):
        raise ValueError(f"This is the {data.stage} set. Forecast from all the data up to now.")
    if roles.target is None:
        raise ValueError("The data has no target. Pass target= to LoadData.")
    if roles.time is None:
        raise ValueError("The data has no time column. Pass time= to LoadData.")
    expect_columns(by, data.columns)
    if taken := {*by} & {roles.target, roles.time, roles.exposure, *_RESERVED}:
        raise ValueError(f"by cannot use {', '.join(sorted(taken))}.")
    if not methods or (unknown := [name for name in methods if name not in library.METHODS]):
        named = f"No method called {unknown[0]!r}" if methods else "Name at least one method"
        raise ValueError(f"{named}. Available: {', '.join(library.METHODS)}.")
    for name, value, allowed in (
        ("every", every, (None, *PERIODS)),
        ("combine", combine, ("sum", "mean")),
        ("gaps", gaps, (None, "zero", "interpolate")),
    ):
        if value not in allowed:
            options = NAMES if name == "every" else [option for option in allowed if option]
            expect_one_of(name, value, options)
    if horizon is not None and horizon < 1:
        raise ValueError("horizon must be at least 1.")
    if not 0.5 <= level <= 0.99:
        raise ValueError("level must be between 0.5 and 0.99.")


_RESERVED = ("period", "actual", "forecast", "low", "high", "date", "value", "weight")


# --- The stage ----------------------------------------------------------------------------------


def _forecast(
    series: pl.DataFrame,
    period: Period,
    notes: list[str],
    horizon: int,
    by: list[str],
    methods: list[str],
    level: float,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    floor = 0.0 if series["actual"].min() >= 0 else -np.inf
    parts, tally = [], _Tally(methods)
    failed: dict[str, int] = {}
    tests, count, shortened = 0, 0, False
    groups = series.partition_by(by, maintain_order=True) if by else [series]
    for history in groups:
        count += 1
        values = history["actual"].to_numpy()
        shortened |= len(values) > _MOST_PERIODS

        ends = [len(values) - horizon * back for back in range(1, _TESTS + 1)]
        ends = [end for end in ends if end >= max(_LEAST_HISTORY, 2 * period.season)]
        for end in ends:
            found = _run(values[:end], horizon, period.season, methods, level, floor, {})
            found[REPEAT] = library.repeat(values[:end], horizon, period.season)[None]
            tally.add(values[end : end + horizon], found)
        tests = max(tests, len(ends))

        best = _run(values, horizon, period.season, methods, level, floor, failed)[COMBINED]
        start = history["period"][-1]
        ahead = pl.select(
            period=pl.date_ranges(
                pl.lit(start).dt.offset_by(period.every),
                pl.lit(start).dt.offset_by(f"{horizon}{period.every[1:]}"),
                interval=period.every,
            ).explode()
        ).to_series()
        future = pl.DataFrame({"period": ahead, "forecast": best[0], "low": best[1],
                               "high": best[2]})  # fmt: skip
        key = [pl.lit(history[name][0], dtype=history[name].dtype).alias(name) for name in by]
        parts += [history, future.select(*key, pl.all())]

    if shortened:
        notes.append(f"Only the latest {_MOST_PERIODS} {period.name}s of each series were used.")
    for name, times in failed.items():
        where = f" for {times:,} series" if by else ""
        notes.append(f"{name} could not be fitted{where}, so it was left out there.")
    empty = {name: pl.Float64 for name in ("forecast", "low", "high")}
    columns = [*by, "period", "actual", *empty]
    frame = pl.concat(parts, how="diagonal").select(columns)
    meta = {
        "every": period.every, "horizon": horizon, "level": level, "by": by, "n_series": count,
        "tests": tests, "scores": tally.scores(), "notes": notes,
    }  # fmt: skip
    return frame, meta


def _run(
    values: np.ndarray,
    horizon: int,
    season: int,
    methods: list[str],
    level: float,
    floor: float,
    failed: dict[str, int],
) -> dict[str, np.ndarray]:
    """What each method forecasts, and their median. Too short a history has no season."""
    values = values[-_MOST_PERIODS:]
    season = season if len(values) >= 2 * season else 1
    found = {}
    for name in methods:
        try:
            result = library.METHODS[name](values, horizon, season, level)
        except ImportError:
            raise
        except Exception:  # the libraries raise many kinds for a series that is short or flat
            result = np.full((3, horizon), np.nan)
        if np.isfinite(result).all():
            found[name] = np.maximum(result, floor)
        else:
            failed[name] = failed.get(name, 0) + 1
    if not found:
        raise ValueError(
            f"None of {', '.join(methods)} could be fitted to {len(values)} periods of history."
        )
    return {**found, COMBINED: library.combine(list(found.values()))}


class _Tally:
    """The total miss of each method, over every series, test and period."""

    def __init__(self, methods: list[str]) -> None:
        self._methods = [COMBINED, *methods, REPEAT]
        self._misses = {name: [] for name in self._methods}
        self._inside = {name: [] for name in self._methods}
        self._size = {name: [] for name in self._methods}

    def add(self, actual: np.ndarray, found: dict[str, np.ndarray]) -> None:
        for name, result in found.items():
            self._misses[name].append(np.abs(actual - result[0]).sum())
            self._size[name].append(np.abs(actual).sum())
            if len(result) == 3:
                self._inside[name].append(np.mean((actual >= result[1]) & (actual <= result[2])))

    def scores(self) -> list[dict[str, Any]]:
        return [
            {
                "method": name,
                "error": float(sum(self._misses[name]) / size) if size else None,
                "inside": float(np.mean(self._inside[name])) if self._inside[name] else None,
            }
            for name in self._methods
            if self._misses[name]
            for size in [sum(self._size[name])]
        ]


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _number(value: float) -> str:
    """Whole numbers with commas from 1,000 up, and otherwise four significant figures."""
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
