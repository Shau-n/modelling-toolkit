"""MakeTriangles: put claims data into development triangles, whatever layout it arrives in."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.data.parse import NULL_TOKENS, parse_text_columns
from modelling_toolkit.data.readers import find_reader

MEASURES = ("paid", "incurred", "count")
MONTHS = {"year": 12, "half": 6, "quarter": 3, "month": 1}
PLURAL = {"year": "years", "half": "half-years", "quarter": "quarters", "month": "months"}

# A running total can fall when an estimate is released, but it seldom falls by a fifth in one step.
_HOLDS = 0.8
_SURELY_RUNNING, _SURELY_SEPARATE = 0.95, 0.75

Source = str | Path | pl.DataFrame | Dataset | Any
ByOrigin = Mapping[Any, float] | Sequence[float]


def MakeTriangles(
    source: Source | Mapping[str, Source],
    *,
    origin: str,
    valued: str | None = None,
    age: str | None = None,
    paid: str | None = None,
    incurred: str | None = None,
    count: str | None = None,
    claim: str | None = None,
    reported: str | None = None,
    exposure: str | ByOrigin | None = None,
    period: str = "year",
    cumulative: bool | None = None,
    as_at: date | int | str | None = None,
    day_first: bool = True,
    name: str | None = None,
) -> Triangles:
    """Turn claims data into triangles of paid cost, incurred cost and number of claims.

    It takes three layouts:

    * transactions, with an accident date and a transaction date on each row. Name ``valued``.
    * a table with a row for each origin and development period. Name ``valued`` or ``age``.
    * finished triangles, one row per origin and one column per age. Pass one for each measure:
      ``MakeTriangles({"paid": "paid.csv", "count": "counts.csv"}, origin="Year")``.

    Args:
        source: a file, a frame or a ``Dataset``, or finished triangles by measure.
        origin: the column with the accident (or underwriting) date or period.
        valued: the column with the date or period of each payment or valuation.
        age: the column with the development age, instead of ``valued``. Any even steps will do.
        paid, incurred, count: the columns to add up. Incurred is payments plus case estimates.
        claim: the claim number. Claims are counted from it if ``count`` is not given.
        reported: the date each claim was reported, to count it from then. The default is the date
            of its first row.
        exposure: premium, policy years or similar for each origin period: a column in a table, a
            dictionary such as ``{2024: 1_000_000}``, or a list in order.
        period: "year", "half", "quarter" or "month", for both origin and development.
        cumulative: whether amounts are running totals. Tables are judged by their shape, and
            transactions are taken as separate amounts.
        as_at: the valuation date. Anything later is left out. Dated periods are counted back from
            it, so that the last one is complete. The default is the end of the latest month.
        day_first: read 01/02/2024 as 1 February when a column's values allow both readings.
        name: a label for messages. The default is the file name.
    """
    if period not in MONTHS:
        raise ValueError(f"period must be one of {', '.join(MONTHS)}, not {period!r}.")
    if valued is not None and age is not None:
        raise ValueError("Pass valued= or age=, not both.")
    notes: list[str] = []
    if isinstance(source, Mapping):
        if given := [n for n in (valued, age, paid, incurred, count, claim, reported) if n]:
            raise ValueError(f"Finished triangles need only origin and exposure, not {given}.")
        frame, label = _from_wide(source, origin, exposure, day_first, notes), "triangles"
        age, measures = "age", {measure: measure for measure in source}
    else:
        frame, label = _read(source, day_first, notes)
        if valued is None and age is None:
            raise ValueError(
                "Name the column with the transaction date (valued=) or the development age "
                '(age=). For a finished triangle, pass {"paid": source}.'
            )
        measures = {"paid": paid, "incurred": incurred, "count": count}
        measures = {measure: column for measure, column in measures.items() if column}
    if not measures and claim is None:
        raise ValueError("Name at least one of paid, incurred, count or claim.")
    column = exposure if isinstance(exposure, str) else None
    needed = [origin, valued, age, *measures.values(), claim, reported, column]
    if unknown := [n for n in needed if n is not None and n not in frame.columns]:
        raise ValueError(f"Not in the data: {unknown}. Columns: {frame.columns}")
    if missing := int(frame[origin].is_null().sum()):
        notes.append(f"{missing:,} rows with no {origin} were left out.")
        frame = frame.filter(pl.col(origin).is_not_null())
    if frame.is_empty():
        raise ValueError("The data has no rows with an origin.")
    for measure, value in measures.items():
        if not frame[value].dtype.is_numeric():
            raise ValueError(
                f"{value} should hold numbers for {measure}, not {frame[value].dtype}."
            )

    dated = valued is not None and (_is_date(frame[origin]) or _is_date(frame[valued]))
    if dated:
        if column is not None:
            raise ValueError(
                "With dates, pass exposure as a dictionary or a list, with one value per period."
            )
        labels, cells = _from_dates(
            frame, origin, valued, measures, claim, reported, period, cumulative, as_at, notes
        )
    else:
        if claim is not None or reported is not None:
            raise ValueError("Counting claims needs dates. For a table, name a count column.")
        labels, cells, period = _from_table(
            frame, origin, valued, age, measures, period, cumulative, as_at, notes
        )  # fmt: skip
    if column is not None:
        exposure = _exposure_column(frame, origin, column)
    triangles = Triangles(
        name=name or label, origins=labels, values=cells, period=period,
        exposure=None if exposure is None else align(exposure, labels, "exposure"),
        notes=notes,
    )  # fmt: skip
    announce(repr(triangles))
    return triangles


@dataclass(frozen=True, repr=False)
class Triangles:
    """Running totals by origin period (rows) and development period (columns).

    ``values`` holds one array for each measure, with NaN for the future.
    """

    name: str
    origins: list[str]
    values: dict[str, np.ndarray]
    period: str = "year"
    exposure: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def paid(self) -> pl.DataFrame:
        return self.table("paid")

    @property
    def incurred(self) -> pl.DataFrame:
        return self.table("incurred")

    @property
    def count(self) -> pl.DataFrame:
        return self.table("count")

    def table(self, measure: str, show: str = "cumulative") -> pl.DataFrame:
        """One triangle as a table. ``show`` is "cumulative", "incremental" or "factors"."""
        if measure not in self.values:
            raise ValueError(
                f"There is no {measure} triangle. These have {', '.join(self.values)}."
            )
        values = self.values[measure]
        ages = [str(age + 1) for age in range(values.shape[1])]
        if show == "incremental":
            values = increments(values)
        elif show == "factors":
            values = _ratio(values[:, 1:], values[:, :-1])
            ages = [f"{a}-{b}" for a, b in zip(ages[:-1], ages[1:], strict=True)]
        elif show != "cumulative":
            raise ValueError(
                f'show must be "cumulative", "incremental" or "factors", not {show!r}.'
            )
        columns = {"origin": self.origins, **dict(zip(ages, values.T, strict=True))}
        return pl.DataFrame(columns).with_columns(pl.col(pl.Float64).fill_nan(None))

    def before(self, periods: int) -> Triangles:
        """The triangles as they stood this many periods ago."""
        shape = next(iter(self.values.values())).shape
        rows = shape[0] - periods
        if rows < 1:
            raise ValueError(f"The triangles do not go back {periods} periods.")
        latest = shape[0] - 1 - periods
        future = np.add.outer(np.arange(rows), np.arange(shape[1])) > latest
        columns = ~future.all(axis=0)
        values = {
            measure: np.where(future, np.nan, value[:rows])[:, columns]
            for measure, value in self.values.items()
        }
        exposure = None if self.exposure is None else self.exposure[:rows]
        return replace(self, origins=self.origins[:rows], values=values, exposure=exposure)

    def __repr__(self) -> str:
        rows, columns = next(iter(self.values.values())).shape
        lines = [
            f"{self.name!r}: {' and '.join(self.values)} triangles, {rows} origin "
            f"{PLURAL[self.period]} ({self.origins[0]} to {self.origins[-1]}) by {columns} of "
            "development"
        ]
        for measure, value in self.values.items():
            lines.append(f"  {measure} to date: {latest_values(value).sum():,.0f}")
        lines += [f"  note: {note}" for note in self.notes]
        return "\n".join(lines)


def increments(values: np.ndarray) -> np.ndarray:
    return np.diff(values, axis=-1, prepend=0)


def latest_values(values: np.ndarray) -> np.ndarray:
    """The last known running total of each origin period."""
    last = (~np.isnan(values)).sum(axis=1) - 1
    return values[np.arange(len(values)), last]


def latest_diagonal(values: np.ndarray) -> int:
    """The latest period with data, counted from the first origin."""
    return int(((~np.isnan(values)).sum(axis=1) + np.arange(len(values))).max()) - 1


def align(given: ByOrigin, origins: list[str], what: str) -> np.ndarray:
    """Put values given by origin period, or in order, into an array."""
    if isinstance(given, Mapping):
        known = {str(key): value for key, value in given.items()}
        if absent := [name for name in origins if known.get(name) is None]:
            raise ValueError(f"{what} has no value for {', '.join(absent[:5])}.")
        given = [known[name] for name in origins]
    values = np.asarray(given, dtype=float)
    if values.shape != (len(origins),):
        raise ValueError(
            f"{what} needs {len(origins)} values, for {origins[0]} to {origins[-1]}, "
            f"not {values.size}."
        )
    if not (np.isfinite(values).all() and (values >= 0).all() and values.sum() > 0):
        raise ValueError(f"{what} needs positive numbers.")
    return values


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.divide(top, bottom, out=np.full(top.shape, np.nan), where=bottom != 0)


# --- Reading each layout ------------------------------------------------------------------------


def _read(source: Source, day_first: bool, notes: list[str]) -> tuple[pl.DataFrame, str]:
    if isinstance(source, Dataset):
        return source.frame, source.name
    if not isinstance(source, (str, Path)):
        return (source if isinstance(source, pl.DataFrame) else pl.from_pandas(source)), "claims"
    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"No file at {path.absolute()}")
    reader = find_reader(path)
    frame = reader.read(path, None)
    frame = frame.rename({column: column.strip() for column in frame.columns})
    if not reader.typed:
        frame, extra = parse_text_columns(frame, null_tokens=NULL_TOKENS, day_first=day_first)
        notes += extra
    return frame, path.name.split(".")[0]


def _from_wide(
    sources: Mapping[str, Source],
    origin: str,
    exposure: str | ByOrigin | None,
    day_first: bool,
    notes: list[str],
) -> pl.DataFrame:
    if unknown := [measure for measure in sources if measure not in MEASURES]:
        raise ValueError(f"Triangles can be {', '.join(MEASURES)}, not {unknown}.")
    parts = []
    for measure, source in sources.items():
        frame, _ = _read(source, day_first, notes)
        if origin not in frame.columns:
            raise ValueError(f"The {measure} triangle has no column {origin!r}.")
        index = [n for n in (origin, exposure) if isinstance(n, str) and n in frame.columns]
        ages, ignored = {}, []
        for column in frame.columns:
            found = re.findall(r"\d+", column)
            if column in index:
                continue
            if found and frame[column].dtype.is_numeric() | (frame[column].dtype == pl.Null):
                ages[column] = int(found[-1])
            else:
                ignored.append(column)
        if ignored:
            notes.append(f"{', '.join(ignored)} in the {measure} triangle: not an age, so ignored.")
        if not ages or max(ages.values()) > 1900 or len(set(ages.values())) < len(ages):
            raise ValueError(
                f"The {measure} triangle needs one column for each development age, such as 1, 2, "
                f"3 or 12, 24, 36. It has {frame.columns}."
            )
        long = frame.unpivot(list(ages), index=index, variable_name="age", value_name=measure)
        parts.append(long.with_columns(
            pl.col("age").replace_strict(ages, return_dtype=pl.Int64),
            pl.col(measure).cast(pl.Float64),
        ))  # fmt: skip
    return pl.concat(parts, how="diagonal_relaxed")


def _is_date(column: pl.Series) -> bool:
    return column.dtype in (pl.Date, pl.Datetime)


def _from_dates(
    frame: pl.DataFrame,
    origin: str,
    valued: str,
    measures: dict[str, str],
    claim: str | None,
    reported: str | None,
    period: str,
    cumulative: bool | None,
    as_at: date | int | str | None,
    notes: list[str],
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Transactions. Periods end on the valuation date, so none is part-complete."""
    calendar = not (_is_date(frame[origin]) and _is_date(frame[valued]))
    if calendar and period != "year":
        raise ValueError(f"{origin} and {valued} must both be dates for a period of a {period}.")
    if undated := int(frame[valued].is_null().sum()):
        notes.append(f"{undated:,} rows with no {valued} were left out of the amounts.")
    names = [measures[measure] for measure in measures]
    work = frame.select(
        _as_date(frame[origin], first=True).alias("_origin"),
        _as_date(frame[valued], first=False).alias("_valued"),
        *(pl.col(name).cast(pl.Float64).alias(f"_{m}") for m, name in measures.items()),
        *([] if claim is None else [pl.col(claim).alias("_claim")]),
        *([] if reported is None else [_as_date(frame[reported], first=False).alias("_reported")]),
    )
    end = _valuation_month(work["_valued"], as_at, calendar, notes)
    span = MONTHS[period]
    if not calendar and period != "month" and end % span != span - 1:
        notes.append(
            f"{PLURAL[period].capitalize()} end with {_month_name(end)}, the valuation month, so "
            "that each is complete. Pass as_at= to choose another."
        )

    def place(name: str) -> pl.Expr:  # 0 for the latest period, -1 for the one before
        return -((end - _month(pl.col(name))) // span)

    late = (_month(work["_origin"]) > end) | (_month(work["_valued"]) > end).fill_null(False)
    if late.any():
        notes.append(f"{int(late.sum()):,} rows dated after {_month_name(end)} were left out.")

    pieces = []
    if names:
        amounts = work.filter(~late & work["_valued"].is_not_null())
        if cumulative:
            key = "_claim" if claim is not None else "_origin"
            # The order of two valuations on one day is the order of the rows. An empty running
            # total is not a fall to zero, so it keeps the one before.
            for m, column in measures.items():
                if empty := amounts[f"_{m}"].null_count():
                    notes.append(f"{empty:,} rows with no {column} kept the running total before.")
            amounts = (
                amounts.sort(key, "_valued", maintain_order=True)
                .with_columns(pl.col(f"_{m}").forward_fill().over(key) for m in measures)
                .with_columns(pl.col(f"_{m}").fill_null(0) for m in measures)
                .with_columns(
                    pl.col(f"_{m}") - pl.col(f"_{m}").shift(1).over(key).fill_null(0)
                    for m in measures
                )
            )
            notes.append("Amounts were read as running totals, as cumulative=True says.")
        else:
            notes.append(
                "Amounts were read as separate transactions. If they are running totals, pass "
                "cumulative=True."
            )
        pieces.append(amounts.select(
            place("_origin").alias("row"), place("_valued").alias("diagonal"),
            *(pl.col(f"_{m}").alias(m) for m in measures),
        ))  # fmt: skip
    if claim is not None and "count" not in measures:
        first = "_valued" if reported is None else "_reported"
        claims = work.filter(pl.col("_claim").is_not_null()).group_by("_claim").agg(
            pl.col("_origin", first).min()
        ).filter(_month(pl.col(first)) <= end, _month(pl.col("_origin")) <= end)  # fmt: skip
        since = "first row" if reported is None else reported
        notes.append(f"{claims.height:,} claims were counted, each from its {since}.")
        pieces.append(claims.select(
            place("_origin").alias("row"), place(first).alias("diagonal"), count=pl.lit(1.0)
        ))  # fmt: skip
    cells = pl.concat(pieces, how="diagonal")
    if cells.is_empty():
        raise ValueError("Nothing is left at the valuation date.")
    start = int(cells["row"].min())
    seen = int(cells["diagonal"].min())
    labels = [_label(end + span * place, period, calendar) for place in range(start, 1)]
    if seen > start:
        notes.append(
            f"Decision needed: the first transaction is in {labels[seen - start]}, but claims go "
            f"back to {labels[0]}. If earlier payments are missing from the data, leave out rows "
            f"with an {origin} before {labels[seen - start]}, because they look too slow."
        )
    if early := cells.filter(pl.col("diagonal") < pl.col("row")).height:
        notes.append(
            f"{early:,} rows are dated before their {origin}, and count as the first period."
        )
    cells = cells.with_columns(
        row=pl.col("row") - start,
        column=(pl.col("diagonal") - pl.col("row")).clip(lower_bound=0),
    )
    size = len(labels)
    future = np.add.outer(np.arange(size), np.arange(size)) > size - 1
    found = [*measures, *(["count"] if claim is not None and "count" not in measures else [])]
    return labels, {
        m: np.where(future, np.nan, np.nan_to_num(_grid(cells, m, (size, size))).cumsum(axis=1))
        for m in found
    }


def _as_date(column: pl.Series, first: bool) -> pl.Series:
    if _is_date(column):
        return column.cast(pl.Date)
    if not column.dtype.is_integer():
        raise ValueError(f"{column.name} should hold dates or years, not {column.dtype}.")
    month, day = (1, 1) if first else (12, 31)
    return pl.select(pl.date(column, month, day)).to_series()


def _month(of: Any) -> Any:
    """Months since year 0, so that December is 11 more than a multiple of 12."""
    return of.dt.year().cast(pl.Int64) * 12 + of.dt.month().cast(pl.Int64) - 1


def _valuation_month(
    valued: pl.Series, as_at: date | int | str | None, calendar: bool, notes: list[str]
) -> int:
    if as_at is None:
        latest = valued.max()
        if latest is None:
            raise ValueError("There are no transaction dates.")
        notes.append(f"Valued at the end of {latest:%B %Y}, the month of the last transaction.")
    elif isinstance(as_at, int):
        latest = date(as_at, 12, 31)
    else:
        latest = date.fromisoformat(as_at) if isinstance(as_at, str) else as_at
        following = date(latest.year + latest.month // 12, latest.month % 12 + 1, 1)
        if (following - date(latest.year, latest.month, latest.day)).days != 1:
            raise ValueError("as_at must be the last day of a month.")
    if calendar and latest.month != 12:
        raise ValueError(
            f"{latest.year} is part-complete at {latest:%B %Y}, and only the year of one of the "
            f"columns is known. Pass as_at={latest.year - 1} to use complete years."
        )
    return latest.year * 12 + latest.month - 1


def _month_name(month: int) -> str:
    return f"{date(month // 12, month % 12 + 1, 1):%B %Y}"


def _label(end: int, period: str, calendar: bool) -> str:
    year, month = end // 12, end % 12 + 1
    if calendar or (period == "year" and month == 12):
        return str(year)
    if period == "quarter" and month % 3 == 0:
        return f"{year}Q{month // 3}"
    return f"{year}-{month:02}"


def _from_table(
    frame: pl.DataFrame,
    origin: str,
    valued: str | None,
    age: str | None,
    measures: dict[str, str],
    period: str,
    cumulative: bool | None,
    as_at: date | int | str | None,
    notes: list[str],
) -> tuple[list[str], dict[str, np.ndarray], str]:
    """A table that is already added up by origin and development period."""
    labels, rows, found = _number_periods(frame[origin], None if valued is None else frame[valued])
    if found and found != period:
        notes.append(f"{origin} holds {PLURAL[found]}, so period={found!r} was used.")
        period = found
    if valued is not None:
        places = {label: i for i, label in enumerate(labels)}
        diagonal = _plain(frame[valued]).replace_strict(places, return_dtype=pl.Int64)
        columns = diagonal - rows
    else:
        ages = frame[age]
        if not ages.dtype.is_numeric() or ages.null_count():
            raise ValueError(f"{age} should hold a number on every row.")
        distinct = np.unique(ages.to_numpy())
        steps = np.diff(distinct)
        step = steps.min() if steps.size else 1
        place = (ages - distinct[0]) / step
        if (place - place.round()).abs().max() > 1e-6:
            raise ValueError(f"The ages in {age} are not evenly spaced: {distinct[:8].tolist()}.")
        columns = place.round().cast(pl.Int64)
    if (columns < 0).any():
        raise ValueError(f"Some rows have a {valued} before their {origin}.")
    cells = frame.select(pl.col(name).alias(m) for m, name in measures.items()).with_columns(
        row=rows, column=columns
    )
    known = cells.filter(pl.any_horizontal(pl.col(list(measures)).is_not_null()))
    if known.is_empty():
        raise ValueError("The table has no amounts.")
    if valued is None and as_at is None:
        known = _drop_future_zeros(known, list(measures), labels, notes)
    last = int((known["row"] + known["column"]).max())
    if as_at is not None:
        wanted = str(as_at)
        if wanted not in labels:
            raise ValueError(f"as_at must be one of the periods in {origin}, such as {labels[-1]}.")
        last = min(last, labels.index(wanted))
        known = known.filter(pl.col("row") + pl.col("column") <= last)
    labels = labels[: int(known["row"].max()) + 1]
    size = (len(labels), int(known["column"].max()) + 1)
    if last > size[0] - 1:
        notes.append(
            f"The table goes on after {labels[-1]}, the last origin period, so some of these are "
            "complete. Pass as_at= to see it as it stood earlier."
        )
    if absent := [labels[i] for i in range(size[0]) if i not in set(known["row"])]:
        notes.append(f"No rows for {', '.join(absent[:5])}, which were taken as having no claims.")
    if measures and known.height > known.select("row", "column").n_unique() * len(measures):
        notes.append("Rows for the same origin and age were added together.")
    future = np.add.outer(np.arange(size[0]), np.arange(size[1])) > last
    values = {}
    for measure in measures:
        grid = _grid(known, measure, size)
        running = _is_running(grid, measure, notes) if cumulative is None else cumulative
        _ask_about_latest(grid, measure, running, labels, last, notes)
        if running:
            grid = np.stack([_carry_forward(row) for row in grid])
        else:
            grid = np.nan_to_num(grid).cumsum(axis=1)
        values[measure] = np.where(future, np.nan, grid)
    return labels, values, period


def _drop_future_zeros(
    known: pl.DataFrame, measures: list[str], labels: list[str], notes: list[str]
) -> pl.DataFrame:
    """Leave out zeros that fill the part of a triangle that has not happened yet.

    That is after the latest origin period, and only if every amount there is zero although amounts
    were still arriving just before. Otherwise the table may be of claims that are all settled.
    """
    diagonal = known["row"] + known["column"]
    now = known["row"].max()
    empty = pl.all_horizontal(pl.col(measures).fill_null(0) == 0)
    is_zero = known.select(empty).to_series()
    if not (diagonal > now).any() or not is_zero.filter(diagonal > now).all():
        return known
    if is_zero.filter(diagonal == now).all():
        return known
    notes.append(
        f"Zeros after {labels[now]}, the last origin period, were read as blanks, because every "
        "amount there is zero. If they are real, and nothing more was paid, there is no reserve "
        "to estimate."
    )
    return known.filter(diagonal <= now)


def _ask_about_latest(
    grid: np.ndarray, measure: str, running: bool, labels: list[str], last: int, notes: list[str]
) -> None:
    """Point out origins with no amount at the latest valuation, which look as if nothing happened.

    A separate amount may be absent because nothing was paid, unless none has one.
    """
    rows = np.arange(len(labels))
    absent = np.isnan(grid[rows, np.minimum(last - rows, grid.shape[1] - 1)])
    some = ~np.isnan(grid).all(axis=1)  # an origin with nothing at all has a note of its own
    rows, absent = rows[some], absent[some]
    if not absent.any() or not (running or absent.all()):
        return
    if absent.all():
        where = "at the latest valuation"
    else:
        names = [labels[i] for i in rows[absent]]
        where = f"at the latest valuation of {', '.join(names[:5])}"
        where += f" and {len(names) - 5} more" if len(names) > 5 else ""
    notes.append(
        f"Decision needed: there is no {measure} {where}, so it was taken as unchanged "
        "since the one before. If it is only missing, the reserve is too low. Add it, or pass "
        "as_at= for an earlier valuation."
    )


def _plain(column: pl.Series) -> pl.Series:
    if column.dtype.is_float() and (column.drop_nulls() % 1 == 0).all():
        column = column.cast(pl.Int64)
    return column.cast(pl.Date).cast(pl.String) if _is_date(column) else column.cast(pl.String)


def _number_periods(
    origin: pl.Series, valued: pl.Series | None
) -> tuple[list[str], pl.Series, str | None]:
    """Put period names in order, and say how long a period is if the names show it.

    Gaps are filled between years, half-years, quarters and months, but not between other names.
    """
    together = _plain(origin) if valued is None else pl.concat([_plain(origin), _plain(valued)])
    if together.null_count():
        raise ValueError("Every row needs its valuation period.")
    names, found = together.unique().to_list(), None
    if all(re.fullmatch(r"\d{4}", name) for name in names):
        years = [int(name) for name in names]
        labels = [str(year) for year in range(min(years), max(years) + 1)]
    elif calendar := _fill_calendar(names):
        labels, found = calendar
    elif all(name.isdigit() for name in names):
        labels = sorted(names, key=int)
    else:
        labels = sorted(names)
    places = {label: i for i, label in enumerate(labels)}
    return labels, _plain(origin).replace_strict(places, return_dtype=pl.Int64), found


def _month_end(month: int) -> str:
    return str(date((month + 1) // 12, (month + 1) % 12 + 1, 1) - timedelta(days=1))


# How a period is written: its pattern, the months in it (None if the name does not say), and how to
# write it from the months since year 0.
_NAMES: tuple[tuple[str, int | None, Callable[[int], str]], ...] = (
    (r"(\d{4})Q([1-4])", 3, lambda m: f"{m // 12}Q{m % 12 // 3 + 1}"),
    (r"(\d{4})-Q([1-4])", 3, lambda m: f"{m // 12}-Q{m % 12 // 3 + 1}"),
    (r"(\d{4}) Q([1-4])", 3, lambda m: f"{m // 12} Q{m % 12 // 3 + 1}"),
    (r"(\d{4})H([12])", 6, lambda m: f"{m // 12}H{m % 12 // 6 + 1}"),
    (r"(\d{4})-(0[1-9]|1[0-2])", None, lambda m: f"{m // 12}-{m % 12 + 1:02}"),
    (r"((?:19|20)\d{2})(0[1-9]|1[0-2])", None, lambda m: f"{m // 12}{m % 12 + 1:02}"),
    (r"(\d{4})-(0[1-9]|1[0-2])-01", None, lambda m: f"{m // 12}-{m % 12 + 1:02}-01"),
    (r"(\d{4})-(0[1-9]|1[0-2])-\d{2}", None, _month_end),
)


def _fill_calendar(names: list[str]) -> tuple[list[str], str | None] | None:
    """Every period from the first to the last, and its length. None if the names are not dates."""
    for pattern, length, write in _NAMES:
        found = [re.fullmatch(pattern, name) for name in names]
        if not all(found):
            continue
        months = sorted(int(m[1]) * 12 + (int(m[2]) - 1) * (length or 1) for m in found)
        if [write(month) for month in months] != sorted(names):
            return None  # such as two dates in one month, or dates in the middle of one
        if len(months) == 1:
            return names, None
        step = length or int(np.gcd.reduce(np.diff(months)))
        labels = [write(month) for month in range(months[0], months[-1] + 1, step)]
        return labels, next((name for name, size in MONTHS.items() if size == step), None)
    return None


def _grid(cells: pl.DataFrame, measure: str, size: tuple[int, int]) -> np.ndarray:
    grid = np.full(size, np.nan)
    totals = (
        cells.filter(pl.col(measure).is_not_null())
        .group_by("row", "column").agg(pl.col(measure).cast(pl.Float64).sum())
    )  # fmt: skip
    grid[totals["row"].to_numpy(), totals["column"].to_numpy()] = totals[measure].to_numpy()
    return grid


def _carry_forward(row: np.ndarray) -> np.ndarray:
    known = np.maximum.accumulate(np.where(np.isnan(row), -1, np.arange(row.size)))
    return np.where(known < 0, 0, row[known])


def _is_running(grid: np.ndarray, measure: str, notes: list[str]) -> bool:
    """Whether amounts are running totals, from how often one falls well below the one before."""
    before, after = grid[:, :-1], grid[:, 1:]
    usable = (before > 0) & ~np.isnan(after)
    share = float((after >= _HOLDS * before)[usable].mean()) if usable.any() else 0.0
    running = share >= (_SURELY_RUNNING + _SURELY_SEPARATE) / 2
    kind, other = ("running totals", False) if running else ("separate amounts", True)
    if _SURELY_SEPARATE < share < _SURELY_RUNNING:
        notes.append(
            f"Decision needed on {measure}: it was read as {kind}, but its shape does not settle "
            f"it. Pass cumulative={not other} if that is right, or cumulative={other}."
        )
    else:
        notes.append(f"{measure} was read as {kind}. Pass cumulative={other} if that is wrong.")
    return running


def _exposure_column(frame: pl.DataFrame, origin: str, column: str) -> dict[str, float]:
    by_origin = (
        frame.select(origin=_plain(frame[origin]), exposure=pl.col(column))
        .drop_nulls().unique()
    )  # fmt: skip
    if by_origin["origin"].n_unique() < by_origin.height:
        raise ValueError(
            f"{column} differs between rows of the same {origin}. Pass exposure as a dictionary "
            "with one value for each period."
        )
    return dict(by_origin.iter_rows())
