"""Turn dated rows into one value for each period, with no gaps."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from modelling_toolkit.core.dataset import Roles

SHORTEST = 6  # fewer periods than this cannot be forecast
_USUAL_YEARS = pl.Series([1900, 2100])


@dataclass(frozen=True)
class Period:
    """How long one period is, and how many make up a repeating season."""

    every: str  # as polars writes it
    name: str
    season: int
    season_name: str
    horizon: int  # how many to forecast by default
    days: tuple[int, int]  # the usual gap between two dates


PERIODS = {
    period.every: period
    for period in (
        Period("1d", "day", 7, "week", 28, (1, 1)),
        Period("1w", "week", 52, "year", 13, (7, 7)),
        Period("1mo", "month", 12, "year", 12, (28, 31)),
        Period("1q", "quarter", 4, "year", 4, (89, 92)),
        Period("1y", "year", 1, "year", 3, (365, 366)),
    )
}
NAMES = {period.name: every for every, period in PERIODS.items()}  # "month" for "1mo"


def prepare(
    frame: pl.DataFrame,
    roles: Roles,
    by: list[str],
    every: str | None,
    combine: str,
    gaps: str | None,
    drop_partial: bool,
) -> tuple[pl.DataFrame, Period, list[str]]:
    """One row for each series and period: the ``by`` columns, ``period`` and ``actual``."""
    notes: list[str] = []
    rows = _read(frame, roles, by, notes)
    single = not rows.select(*by, "date").is_duplicated().any()
    period = PERIODS[every] if every else _infer_period(rows["date"], single, notes)

    rows = rows.with_columns(period=pl.col("date").dt.truncate(period.every))
    if drop_partial:
        rows = _drop_partial(rows, period, notes)
    total = pl.col("value").sum()
    if combine == "mean":
        total = pl.col("value").mean()
    elif roles.exposure:
        total = total / pl.when(pl.col("weight").sum() > 0).then(pl.col("weight").sum())
    series = rows.group_by(*by, "period").agg(actual=total)
    if series.height < rows.height:
        verb = "averaged" if combine == "mean" else "added up"
        notes.append(f"{rows.height:,} rows were {verb} by {period.name}.")

    # A month without claims has no rows. A month that is absent from a table of months is unknown,
    # unless other series have it.
    seen = series["period"].unique().sort()
    unbroken = len(seen) == len(pl.date_range(seen[0], seen[-1], period.every, eager=True))
    adds_up = combine == "sum" and roles.exposure is None and (not single or (by and unbroken))
    fill = gaps or ("zero" if adds_up else "interpolate")
    series = _fill_gaps(series, by, period, fill, notes)
    lengths = series.group_by(by).len() if by else pl.DataFrame({"len": [series.height]})
    if (short := lengths.filter(pl.col("len") < SHORTEST)).height:
        named = f" for {short.row(0)[0]}" if by else ""
        raise ValueError(
            f"There are only {short['len'][0]} {period.name}s{named}. A forecast needs at least "
            f"{SHORTEST}, and preferably {max(3 * period.season, 10)}."
        )
    return series, period, notes


def _read(frame: pl.DataFrame, roles: Roles, by: list[str], notes: list[str]) -> pl.DataFrame:
    if not (frame[roles.target].dtype.is_numeric() or frame[roles.target].dtype == pl.Boolean):
        raise ValueError(f"{roles.target} is not a number, so it cannot be forecast.")
    weight = pl.lit(1.0) if roles.exposure is None else pl.col(roles.exposure).cast(pl.Float64)
    rows = frame.select(
        *by,
        date=_as_dates(frame[roles.time]),
        value=pl.col(roles.target).cast(pl.Float64).fill_nan(None),
        weight=weight,
    )
    complete = rows.drop_nulls(["date", "value", "weight"])
    if complete.is_empty():
        raise ValueError("No row has both a date and a value.")
    if missing := rows.height - complete.height:
        notes.append(f"{missing:,} rows without a date or a value were left out.")
    return complete


def _as_dates(column: pl.Series) -> pl.Series:
    """Dates from dates, from years such as 2024, or from months such as 202403."""
    if column.dtype == pl.Date or isinstance(column.dtype, pl.Datetime):
        return column.cast(pl.Date)
    if column.dtype.is_integer():
        years = column.cast(pl.Int64)
        if years.is_between(*_USUAL_YEARS).all():
            return _first_days(years, pl.repeat(1, len(years), dtype=pl.Int64, eager=True))
        if (years // 100).is_between(*_USUAL_YEARS).all() and (years % 100).is_between(1, 12).all():
            return _first_days(years // 100, years % 100)
    raise ValueError(
        f"{column.name} does not hold dates, years such as 2024 or months such as 202403. "
        "Convert it to dates, or name another column with time= in LoadData."
    )


def _first_days(years: pl.Series, months: pl.Series) -> pl.Series:
    return pl.select(pl.date(years, months, 1)).to_series()


def _infer_period(dates: pl.Series, single: bool, notes: list[str]) -> Period:
    """The usual gap between dates, or months for records of single events."""
    days = dates.unique().sort()
    gap = days.diff().dt.total_days().median() if len(days) > 1 else None
    for period in PERIODS.values():
        regular = gap is not None and period.days[0] <= gap <= period.days[1]
        if regular and (single or period.every != "1d"):
            return period
    if (days[-1] - days[0]).days >= 2 * 365:
        notes.append('Forecast by month. Pass every= to change this, such as every="1w".')
        return PERIODS["1mo"]
    raise ValueError(f"Say how long a period is, with every= one of {', '.join(PERIODS)}.")


def _drop_partial(rows: pl.DataFrame, period: Period, notes: list[str]) -> pl.DataFrame:
    """Leave out a first or last period that the data only partly covers.

    It is judged by how close the dates come to the edges of the other periods, and only where
    periods hold several dates each.
    """
    spans = rows.group_by("period").agg(
        first=pl.col("date").min(), last=pl.col("date").max(), dates=pl.col("date").n_unique()
    ).sort("period")  # fmt: skip
    if spans.height < 3 or spans["dates"].median() < 2:
        return rows
    spans = spans.with_columns(
        early=(pl.col("first") - pl.col("period")).dt.total_days(),
        late=(pl.col("period").dt.offset_by(period.every) - pl.col("last")).dt.total_days(),
    )
    inside, partial = spans[1:-1], []
    if spans["early"][0] > inside["early"].max():
        partial.append(spans["period"][0])
    if spans["late"][-1] > inside["late"].max():
        partial.append(spans["period"][-1])
    if not partial:
        return rows
    listed = " and ".join(str(start) for start in partial)
    notes.append(
        f"The {period.name} starting {listed} looks incomplete, so it was left out. "
        "Pass drop_partial=False to use it."
    )
    return rows.filter(~pl.col("period").is_in(partial))


def _fill_gaps(
    series: pl.DataFrame, by: list[str], period: Period, fill: str, notes: list[str]
) -> pl.DataFrame:
    """Every period from each series' first to its last, or to the end of the data for zeros."""
    last = pl.lit(series["period"].max()) if fill == "zero" else pl.col("period").max()
    whole = pl.date_ranges(pl.col("period").min(), last, interval=period.every)
    if by:
        calendar = series.group_by(by).agg(period=whole.first()).explode("period")
    else:
        calendar = series.select(period=whole.first()).explode("period")
    found = calendar.join(series, on=[*by, "period"], how="left", nulls_equal=True)
    found = found.sort(*by, "period")
    if gaps := found["actual"].null_count():
        plural = f"{period.name}s" if gaps > 1 else period.name
        values = "zero" if fill == "zero" else "a value between their neighbours"
        notes.append(f"{gaps:,} {plural} without data were given {values}. See gaps=.")
        filled = pl.col("actual").fill_null(0)
        if fill == "interpolate":
            filled = pl.col("actual").interpolate()
            filled = filled.over(by) if by else filled
        found = found.with_columns(filled).drop_nulls("actual")
    return found
