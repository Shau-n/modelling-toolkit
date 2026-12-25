"""The tables behind the charts of a dataset. Nothing here draws, or changes the data.

Text that is blank and numbers that are not finite count as missing, as they do in ``CleanData``, so
a chart is the same before and after cleaning.
"""

from __future__ import annotations

import datetime as dt
import difflib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.sparse import csr_array
from scipy.spatial.distance import squareform
from scipy.stats import chi2, norm
from scipy.stats import t as student

from modelling_toolkit.charts.words import MISSING, number, shorten
from modelling_toolkit.data.association import events
from modelling_toolkit.data.clean import MISSING_SUFFIX, tidy_values

if TYPE_CHECKING:
    from modelling_toolkit.core.dataset import Dataset

LEVEL = 0.95
_Z = float(norm.ppf(0.5 + LEVEL / 2))
_EXACT = 20  # numbers with no more distinct values than this have a band for each
_FEWEST_PERIODS, _MOST_PERIODS = 3, 24
_BARS = (10, 50)  # the fewest and most bars in a histogram
_SMALL_BARS = 24
_SKEWED = 8  # the 99th percentile over the median, above which a log scale shows more
_TAIL, _REACH = 0.005, 0.5  # a tail is cut if it is longer than this share of all the rest
_BLOCKS = 24
_TOGETHER, _FEWEST_TOGETHER = 0.3, 5  # correlation between gaps, and rows in common
_RELATED_SAMPLE = 50_000
_LEVELS = 20
_FEW_STEPS = 20  # whole numbers in each bar, up to which the bars are filled exactly
_OWN_SPREAD = 30  # events that a band needs before its own spread is trusted alone


# --- Columns --------------------------------------------------------------------------------------


def real_columns(data: Dataset) -> list[str]:
    """Every column except the flags that ``CleanData`` adds."""
    names = set(data.columns)
    return [
        name for name in data.columns
        if not (name.endswith(MISSING_SUFFIX) and name.removesuffix(MISSING_SUFFIX) in names)
    ]  # fmt: skip


def check_columns(data: Dataset, columns: Sequence[str]) -> list[str]:
    columns = [columns] if isinstance(columns, str) else list(columns)
    known = data.columns
    for name in columns:
        if name not in known:
            close = difflib.get_close_matches(name, known, 1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise ValueError(f"There is no column {name!r}.{hint} Columns: {', '.join(known)}")
    if data.n_rows == 0:
        raise ValueError(f"{data.name!r} has no rows.")
    return columns


def check_target(data: Dataset, column: str, bins: int) -> None:
    """Refuse what would be meaningless, or would let the test set guide a choice of features."""
    check_columns(data, [column])
    roles = data.roles
    if roles.target is None:
        raise ValueError("The data has no target. Pass target= to LoadData.")
    if data.stage in ("test", "holdout"):
        raise ValueError(
            f"This is the {data.stage} set. Look for patterns in the training set, so that this "
            "one stays a fair test."
        )
    if column in (roles.target, roles.exposure):
        raise ValueError(f"{column} is the target or the exposure. Choose another column.")
    if data.frame.schema[column].is_nested():
        raise ValueError(f"{column} holds lists, which cannot be put into bands.")
    if bins < 2:
        raise ValueError("bins must be at least 2.")


def read_columns(data: Dataset, columns: Sequence[str]) -> pl.DataFrame:
    """Columns in one of four types: Float64 or whole numbers, dates, Boolean, and text."""
    frame = data.frame.select(list(dict.fromkeys(columns)))
    return tidy_values(
        frame.select(_plain_type(name, frame.schema[name]) for name in frame.columns)
    )


def _plain_type(name: str, dtype: pl.DataType) -> pl.Expr:
    column = pl.col(name)
    if dtype.is_decimal():
        return column.cast(pl.Float64)
    if dtype == pl.Duration:
        return column.dt.total_seconds() / 86_400
    if dtype == pl.Time:
        return column.to_physical() / 3.6e12
    if dtype.is_numeric() or dtype.is_temporal() or dtype.is_nested() or dtype == pl.Boolean:
        return column
    return column.cast(pl.String, strict=False)


def unit_of(dtype: pl.DataType) -> str:
    return " (days)" if dtype == pl.Duration else " (hours)" if dtype == pl.Time else ""


def is_ordered(dtype: pl.DataType) -> bool:
    return dtype.is_numeric() or dtype.is_temporal()


def writer(values: pl.Series) -> Callable[[float], str]:
    """How to write the numbers of a column. Years have no comma."""
    known = values.drop_nulls()
    if known.dtype.is_integer() or (len(known) and (known % 1 == 0).all()):
        low, high = known.min(), known.max()
        if low is not None and low >= 1900 and high <= 2100:
            return lambda value, digits=3: f"{value:.0f}"
    return number


# --- Bands ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bands:
    """Which band each row is in, numbered from 0, and the bands' names.

    ``ordered`` is False for groups, which go from the largest to the smallest.
    """

    codes: np.ndarray
    names: list[str]
    ordered: bool

    def total(self, values: Any) -> np.ndarray:
        return np.bincount(self.codes, np.asarray(values, dtype=float), len(self.names))

    @property
    def rows(self) -> np.ndarray:
        return np.bincount(self.codes, minlength=len(self.names))


def cut(values: pl.Series, weight: np.ndarray, bins: int) -> Bands:
    """Bands of about equal weight for numbers, calendar periods for dates, or the groups.

    Missing values are a band of their own, which is always last.
    """
    if not is_ordered(values.dtype):
        return _groups(values.cast(pl.String), weight)
    if values.dtype.is_temporal():
        order, _, label = periods(values)
    elif values.drop_nulls().n_unique() <= _EXACT:
        order, label = values, writer(values)
    else:
        return _equal_bins(values, weight, bins)
    levels = order.drop_nulls().unique().sort()
    codes = order.rank("dense") - 1
    names = _distinct(
        [label(level) for level in levels], lambda i, digits: label(levels[i], digits)
    )
    return _with_missing(codes, names)


def _groups(values: pl.Series, weight: np.ndarray) -> Bands:
    table = pl.DataFrame({"name": values, "weight": weight})
    sizes = table.drop_nulls("name").group_by("name").agg(pl.col("weight").sum())
    sizes = sizes.sort(["weight", "name"], descending=[True, False]).with_row_index("code")
    codes = table.join(sizes, on="name", how="left", maintain_order="left")["code"]
    return replace(_with_missing(codes, sizes["name"].to_list()), ordered=False)


def _equal_bins(values: pl.Series, weight: np.ndarray, bins: int) -> Bands:
    """As in ``evaluation/bins.py``: equal values stay together."""
    table = pl.DataFrame({"value": values, "weight": weight})
    sizes = table.drop_nulls("value").group_by("value").agg(pl.col("weight").sum()).sort("value")
    total = sizes["weight"].sum() or 1
    middle = pl.col("weight").cum_sum() - pl.col("weight") / 2
    sizes = sizes.with_columns(bin=(middle / total * bins).floor().rank("dense") - 1)
    ends = sizes.group_by("bin").agg(low=pl.col("value").min(), high=pl.col("value").max())
    ends = ends.sort("bin")
    codes = table.join(sizes, on="value", how="left", maintain_order="left")["bin"]
    write = writer(values)

    def label(i: int, digits: int) -> str:
        low, high = (write(ends[side][i], digits) for side in ("low", "high"))
        return low if low == high else f"{low} to {high}"

    return _with_missing(codes, _distinct([label(i, 3) for i in range(ends.height)], label))


def _distinct(names: list[str], again: Callable[[int, int], str]) -> list[str]:
    """Write names with more digits until no two are the same."""
    for digits in range(4, 12):
        if len(set(names)) == len(names):
            break
        names = [again(i, digits) for i in range(len(names))]
    return names


def _with_missing(codes: pl.Series, names: list[str]) -> Bands:
    if codes.null_count():
        codes, names = codes.fill_null(len(names)), [*names, MISSING]
    return Bands(codes.cast(pl.Int64).to_numpy(), names, True)


_PERIODS: tuple[tuple[str, Callable[[Any], str]], ...] = (
    ("1h", lambda t: f"{t:%H:%M} {t.day} {t:%b}"),
    ("1d", lambda t: f"{t.day} {t:%b %Y}"),
    ("1mo", lambda t: f"{t:%b %Y}"),
    ("1q", lambda t: f"{t.year} Q{(t.month + 2) // 3}"),
    ("1y", lambda t: f"{t.year}"),
    ("5y", lambda t: f"{t.year} to {t.year + 4}"),
    ("10y", lambda t: f"{t.year}s"),
    ("100y", lambda t: f"{t.year} to {t.year + 99}"),
)


def periods(
    values: pl.Series, most: int = _MOST_PERIODS
) -> tuple[pl.Series, str, Callable[..., str]]:
    """The start of the calendar period that each date is in, its length, and how to name one.

    The periods are the shortest that give no more than ``most``, counting those with no rows.
    """
    choices = _PERIODS[1:] if values.dtype == pl.Date else _PERIODS
    low, high = values.min(), values.max()
    for every, name in choices:  # noqa: B007
        starts = values.dt.truncate(every)
        if low is None:
            break
        span = pl.Series([low, high]).dt.truncate(every)
        if len(_every_start(span[0], span[1], every)) <= most:
            break
    return starts, every, lambda start, digits=3: name(start)


def _every_start(first: Any, last: Any, every: str) -> pl.Series:
    if isinstance(first, dt.datetime):
        return pl.datetime_range(first, last, every, eager=True)
    return pl.date_range(first, last, every, eager=True)


# --- One column -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Spread:
    """How one column is spread.

    kind: "numbers" or "dates" for a histogram, "values" for a bar for each number, or "groups".
    table: the bars, with ``rows`` and their ``share`` of all rows.
    edges: of the bars in a histogram.
    left_out: what the bars do not include, in words.
    """

    kind: str
    table: pl.DataFrame
    edges: list[Any]
    log: bool
    missing: float
    left_out: list[str]
    distinct: int


def spread(values: pl.Series, *, log: bool | None = None, small: bool = False) -> Spread:
    """Count a column. ``log=None`` uses a log scale if a long tail would flatten the rest.

    ``small`` is for a histogram too small to read values from.
    """
    known = values.drop_nulls()
    rows = max(len(values), 1)
    missing = values.null_count() / rows
    distinct = known.n_unique()

    def made(kind: str, table: pl.DataFrame, **more: Any) -> Spread:
        table = table.with_columns(share=pl.col("rows") / rows)
        return Spread(kind, table, **{"edges": [], "log": False, "left_out": [], **more},
                      missing=missing, distinct=distinct)  # fmt: skip

    if not is_ordered(values.dtype) or not len(known):
        found = _groups(values.cast(pl.String), np.ones(len(values)))
        return made("groups", pl.DataFrame({values.name: found.names, "rows": found.rows}))
    if values.dtype.is_temporal():
        starts, every, _ = periods(known, _SMALL_BARS if small else _BARS[1])
        end = pl.Series([starts.max()]).dt.offset_by(every)[0]
        edges = _every_start(starts.min(), end, every).to_list()
        counts = starts.value_counts().sort(values.name)
        places = pl.DataFrame({"from": edges[:-1]}, schema={"from": counts[values.name].dtype})
        table = places.join(counts, left_on="from", right_on=values.name, how="left",
                           maintain_order="left").fill_null(0)  # fmt: skip
        return made("dates", table.rename({"count": "rows"}), edges=edges)

    if log and not (known > 0).any():
        raise ValueError(f"A log scale needs values above zero, and {values.name} has none.")
    if log and (known < 0).any():
        raise ValueError(f"A log scale cannot show {values.name}, which has values below zero.")
    if not log and distinct <= _EXACT and not small:
        return made("values", _count_values(known))
    log = _is_skewed(known, distinct) if log is None else log
    edges, left_out = _edges(known, log, small)
    counts = np.histogram(known.to_numpy().astype(float), edges)[0]
    table = pl.DataFrame({"from": edges[:-1], "to": edges[1:], "rows": counts})
    return made("numbers", table, edges=edges.tolist(), log=log, left_out=left_out)


def _count_values(known: pl.Series) -> pl.DataFrame:
    """Rows with each number, including whole numbers in between that no row has."""
    counts = known.value_counts().sort(known.name)
    low, high = known.min(), known.max()
    if (known % 1 == 0).all() and high - low < 2 * _EXACT:
        every = pl.Series(known.name, range(int(low), int(high) + 1)).cast(known.dtype).to_frame()
        counts = every.join(counts, on=known.name, how="left", maintain_order="left").fill_null(0)
    write = writer(known)
    names = [write(value) for value in counts[known.name]]
    names = _distinct(names, lambda i, digits: write(counts[known.name][i], digits))
    return pl.DataFrame({known.name: names, "rows": counts["count"]})


def _is_skewed(known: pl.Series, distinct: int) -> bool:
    if distinct <= _EXACT or known.min() < 0:
        return False
    above = known.filter(known > 0)
    return above.quantile(0.99) > _SKEWED * above.quantile(0.5)


def _edges(known: pl.Series, log: bool, small: bool) -> tuple[np.ndarray, list[str]]:
    """Edges at round numbers, and what lies outside them."""
    left_out, write = [], writer(known)
    if log:
        if (known == 0).any():
            left_out.append("Zeros are not drawn")
        known = known.filter(known > 0)
    values = known.cast(pl.Float64)
    low, high = values.min(), values.max()
    whole = bool((values % 1 == 0).all())
    if low == high:
        half = 0.5 if whole or low == 0 else abs(low) / 2
        return np.array([low - half, high + half]) if not log else low * np.array([0.7, 1.4]), []
    count = _SMALL_BARS if small else _bar_count(np.log(values) if log else values)
    if log:
        edges = np.geomspace(low, high * (1 + 1e-9), count + 1)
        if whole:  # so that no bar falls between two whole numbers
            edges = np.unique(np.floor(np.append(edges[:-1], high + 1))) - 0.5
        return edges, left_out
    start, end = values.quantile(_TAIL), values.quantile(1 - _TAIL)
    reach = _REACH * (end - start)
    if reach > 0:
        if low < start - reach:
            left_out.append(_undrawn(values < start, f"below {write(start)}"))
            low = start
        if high > end + reach:
            left_out.append(_undrawn(values > end, f"above {write(end)}"))
            high = end
    if small and not (whole and high - low < count):  # nobody reads its edges
        return np.linspace(low, high, count + 1), left_out
    if whole and high - low < _FEW_STEPS * count:
        step = _full_step(int(high - low) + 1, (high - low) / count)
        return np.arange(low, high + step + 1, step)[
            : -(-int(high - low + 1) // step) + 1
        ] - 0.5, left_out
    step = _round_step((high - low) / count)
    edges = np.arange(np.floor(low / step), np.floor(high / step) + 2) * step
    if not whole and len(edges) > 2 and np.isclose(edges[-2], high):
        edges = edges[:-1]  # the last bar of a histogram includes its end
    return edges - (0.5 if whole else 0), left_out


def _undrawn(outside: pl.Series, where: str) -> str:
    count = int(outside.sum())
    return (
        f"The {count:,} rows {where} are not drawn" if count > 1 else f"1 row {where} is not drawn"
    )


def _bar_count(values: Any) -> int:
    """The Freedman-Diaconis rule, within reason."""
    values = np.asarray(values, dtype=float)
    low, first, third, high = np.quantile(values, [_TAIL, 0.25, 0.75, 1 - _TAIL])
    width = 2 * (third - first) / len(values) ** (1 / 3)
    return int(np.clip((high - low) / width if width > 0 else 0, *_BARS))


def _full_step(values: int, step: float) -> int:
    """How many whole numbers to put in each bar, so that the last bar is as full as the others."""
    near = range(max(1, round(0.7 * step)), max(1, round(1.4 * step)) + 1)
    return min(near, key=lambda n: (-values % n / n, abs(np.log(n / max(step, 1)))))


def _round_step(step: float) -> float:
    """The nearest of 1, 2, 5, 10, 20 and so on."""
    size = 10.0 ** np.floor(np.log10(step))
    return float(min((s * size for s in (1, 2, 5, 10)), key=lambda near: abs(np.log(near / step))))


def share_text(share: float) -> str:
    """A percentage that is never rounded to none or to all."""
    if 0 < share < 0.005:
        return "<1%"
    if 0.995 < share < 1:
        return ">99%"
    return f"{share:.0%}"


# --- Every column ---------------------------------------------------------------------------------


def overview(data: Dataset, columns: Sequence[str]) -> pl.DataFrame:
    """One row for each column. ``shape`` is the percentage of rows in each bar of its histogram."""
    frame = read_columns(data, columns)
    types = data.frame.schema
    rows = []
    for name in columns:
        values = frame[name]
        row = {"column": name, "role": data._role_of(name), "type": _type_word(types[name])}
        if values.dtype.is_nested():
            rows.append({**row, "missing": values.null_count() / len(values)})
            continue
        found = spread(values, small=True)
        known = values.drop_nulls()
        shape = (100 * found.table["share"]).round(1).to_list()
        if found.kind == "groups":
            shape = [s for s, n in zip(shape, found.table[name], strict=True) if n != MISSING]
        rows.append({
            **row, "missing": found.missing, "distinct": found.distinct,
            "typical": _typical(found, known), "log": found.log, "cut": bool(found.left_out),
            "shape": shape[:_SMALL_BARS],
        })  # fmt: skip
    schema = {"column": pl.String, "role": pl.String, "type": pl.String, "missing": pl.Float64,
              "distinct": pl.Int64, "typical": pl.String, "log": pl.Boolean, "cut": pl.Boolean,
              "shape": pl.List(pl.Float64)}  # fmt: skip
    return pl.DataFrame(rows, schema=schema)


def _type_word(dtype: pl.DataType) -> str:
    if dtype.is_numeric():
        return "number"
    if dtype.is_temporal():
        return "date" if dtype in (pl.Date, pl.Datetime) else "time"
    return "list" if dtype.is_nested() else "group"


def _typical(found: Spread, known: pl.Series) -> str:
    if not len(known):
        return "all missing"
    if found.kind == "groups":
        top = found.table.row(0, named=True)
        return f"{top[known.name]} ({share_text(top['rows'] / len(known))})"
    if found.kind == "dates":
        low, high = (f"{day.day} {day:%b %Y}" for day in (known.min(), known.max()))
    else:
        low, high = map(writer(known), (known.min(), known.max()))
    return low if low == high else f"{low} to {high}"


# --- The target by one factor ---------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """The target as numbers to average.

    kind: "share" of rows with an event, "count", "amount" that is never negative, or "any" number.
    """

    values: np.ndarray
    weight: np.ndarray
    kind: str
    event: str | None  # the class whose share is shown, unless it is simply "yes"


def outcome(target: pl.Series, exposure: pl.Series | None) -> Outcome:
    """Raises an error for more than two classes, which have no single average."""
    ones = np.ones(len(target))
    weight = ones if exposure is None else exposure.cast(pl.Float64).to_numpy()
    distinct = target.n_unique()
    if not target.dtype.is_numeric() or (distinct == 2 and exposure is None):
        event = events(target) if distinct <= 2 and not target.dtype.is_temporal() else None
        if event is None:
            raise ValueError(
                f"{target.name} has {distinct} classes, which have no average. To chart one of "
                "them, add a column that is True for it, and make that the target."
            )
        shown = target.filter(event).cast(pl.String).unique().to_list()
        plain = not shown or shown[0] in ("true", "1", "1.0")
        return Outcome(event.cast(pl.Float64).to_numpy(), ones, "share",
                       None if plain else shown[0])  # fmt: skip
    values = target.cast(pl.Float64).to_numpy()
    if values.min() < 0:
        return Outcome(values, weight, "any", None)
    whole = bool((values % 1 == 0).all())
    return Outcome(values, weight, "count" if whole else "amount", None)


@dataclass(frozen=True)
class TargetTable:
    table: pl.DataFrame
    average: float
    ordered: bool
    outcome: Outcome


def target_by(data: Dataset, column: str, bins: int) -> TargetTable:
    """The average target in each band, with an approximate 95% range."""
    roles = data.roles
    names = [column, roles.target, *([roles.exposure] if roles.exposure else [])]
    frame = read_columns(data, names)
    usable = pl.col(roles.target).is_not_null()
    if roles.exposure:
        usable &= pl.col(roles.exposure) > 0
    frame = frame.filter(usable)
    if frame.is_empty():
        raise ValueError("There are no rows with a target (and a positive exposure).")
    found = outcome(frame[roles.target], frame[roles.exposure] if roles.exposure else None)
    bands = cut(frame[column], found.weight, bins)
    total, weight, rows = bands.total(found.values), bands.total(found.weight), bands.rows
    rate = total / weight
    squares = bands.total((found.values - rate[bands.codes] * found.weight) ** 2)
    low, high = _ranges(found.kind, total, weight, rows, squares, bands.total(found.values != 0))
    table = pl.DataFrame({
        column: bands.names, "rows": rows, "exposure": weight, "total": total, "rate": rate,
        "low": low, "high": high,
    }).with_columns(pl.col("low", "high").fill_nan(None))  # fmt: skip
    return TargetTable(table, float(total.sum() / weight.sum()), bands.ordered, found)


def _ranges(
    kind: str, total: np.ndarray, weight: np.ndarray, rows: np.ndarray, squares: np.ndarray,
    nonzero: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    rate = total / weight
    if kind == "share":  # Wilson, which stays between 0 and 1
        middle = (total + _Z**2 / 2) / (rows + _Z**2)
        half = _Z / (rows + _Z**2) * np.sqrt(total * (1 - rate) + _Z**2 / 4)
        return np.maximum(middle - half, 0), np.minimum(middle + half, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "any":
            error = np.sqrt(squares * rows / (rows - 1)) / weight
            half = student.ppf(0.5 + LEVEL / 2, np.maximum(rows - 1, 1)) * error
            half = np.where(rows > 1, half, np.nan)
            return rate - half, rate + half
        # The exact Poisson range, for as many events as would vary as much as these totals do.
        pooled = squares.sum() / total.sum() if total.sum() > 0 else np.nan
        own = squares / total
        size = np.where(nonzero >= _OWN_SPREAD, own, np.fmax(own, pooled))
        if kind == "count":
            size = np.fmax(size, 1)
        size = np.where(size > 0, size, np.nan)
        count = total / size
        low = np.where(count > 0, chi2.ppf(0.5 - LEVEL / 2, 2 * count) / 2, 0) * size / weight
        high = chi2.ppf(0.5 + LEVEL / 2, 2 * count + 2) / 2 * size / weight
    return np.where(np.isnan(high), np.nan, low), high


# --- Missing values -------------------------------------------------------------------------------


@dataclass(frozen=True)
class MissingTable:
    """``shares`` has a row for each column of data and a column for each block of rows."""

    table: pl.DataFrame
    shares: np.ndarray
    blocks: list[str]
    along: str | None  # the time column, or None for the order of the file


def missing_blocks(data: Dataset) -> MissingTable:
    names = real_columns(data)
    time = data.roles.time
    frame = read_columns(data, names)
    empty = np.column_stack([frame[name].is_null().to_numpy() for name in names])
    if time is not None and frame[time].drop_nulls().n_unique() >= _FEWEST_PERIODS:
        bands = cut(frame[time], np.ones(frame.height), _BLOCKS)
    else:
        time, count = None, min(_BLOCKS, frame.height)
        codes = np.arange(frame.height) * count // frame.height
        starts = np.flatnonzero(np.diff(codes, prepend=-1)) + 1
        firsts = [number(start) for start in starts]
        firsts = _distinct(firsts, lambda i, digits: number(starts[i], digits))
        bands = Bands(codes, firsts, True)
    shares = np.column_stack([bands.total(column) for column in empty.T]).T / bands.rows
    total = empty.sum(axis=0)
    both = empty.T.astype(float) @ empty.astype(float)
    order = np.argsort(-total, kind="stable")
    rows = []
    for i in order:
        with_name, with_share = _companion(i, both[i], total, frame.height, names)
        rows.append({"column": names[i], "missing": total[i] / frame.height,
                     "rows": int(total[i]), "also_missing": with_name,
                     "also_share": with_share})  # fmt: skip
    schema = {"column": pl.String, "missing": pl.Float64, "rows": pl.Int64,
              "also_missing": pl.String, "also_share": pl.Float64}  # fmt: skip
    return MissingTable(pl.DataFrame(rows, schema=schema), shares[order], bands.names, time)


def _companion(
    i: int, both: np.ndarray, total: np.ndarray, rows: int, names: list[str]
) -> tuple[str | None, float | None]:
    """The column whose gaps go most closely with this one's, and the share in common.

    There is none if the two sets of gaps are hardly correlated, or share too few rows to say.
    """
    one, every = total[i] / rows, total / rows
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = (both / rows - one * every) / np.sqrt(one * (1 - one) * every * (1 - every))
    correlation = np.where((both >= _FEWEST_TOGETHER) & np.isfinite(correlation), correlation, -1)
    correlation[i] = -1
    best = int(correlation.argmax())
    if correlation[best] < _TOGETHER:
        return None, None
    return names[best], float(both[best] / total[i])


# --- Related columns ------------------------------------------------------------------------------


@dataclass(frozen=True)
class RelatedTable:
    names: list[str]
    strength: np.ndarray
    sampled: int | None


def related(data: Dataset) -> RelatedTable:
    """How well one column of each pair predicts the other, from 0 to 1 like a correlation.

    It is the largest of the Pearson correlation, the Spearman correlation, and how well the
    groups or bands of either one predict the other, leaving out the row being predicted. The last
    finds curves, and works for text. It is the measure that ``strongest`` uses for the target.
    """
    flags = set(data.columns) - set(real_columns(data))
    schema = data.frame.schema
    names = [n for n in data.features if n not in flags and not schema[n].is_nested()]
    if data.roles.time is not None:
        names.append(data.roles.time)
    frame = read_columns(data, names)
    sampled = None
    if frame.height > _RELATED_SAMPLE:
        frame, sampled = frame.sample(_RELATED_SAMPLE, seed=0), _RELATED_SAMPLE
    names = [name for name in names if frame[name].n_unique() > 1]
    if len(names) < 2:
        raise ValueError("This needs at least two features that vary.")
    strength = np.zeros((len(names), len(names)))
    numbers = [i for i, name in enumerate(names) if is_ordered(frame[name].dtype)]
    ranks = {i: _standard(frame[names[i]].rank("average")) for i in numbers}
    raw = {i: _standard(frame[names[i]].to_physical()) for i in numbers}
    for scored in (raw, ranks):
        if scored:
            table = np.column_stack([scored[i] for i in numbers])
            strength[np.ix_(numbers, numbers)] = np.maximum(
                strength[np.ix_(numbers, numbers)], np.abs(table.T @ table) / frame.height
            )
    views = [ranks[i][:, None] if i in ranks else _classes(frame[name])
             for i, name in enumerate(names)]  # fmt: skip
    ends = np.cumsum([0, *(view.shape[1] for view in views)])
    side_by_side = np.column_stack(views)
    for i, name in enumerate(names):
        fits = _group_fit(_codes(frame[name]), side_by_side, ends)
        strength[i] = np.maximum(strength[i], fits)
        strength[:, i] = np.maximum(strength[:, i], fits)
    np.fill_diagonal(strength, 1)
    return RelatedTable(names, np.clip(strength, 0, 1), sampled)


def _standard(values: pl.Series) -> np.ndarray:
    """With a mean of 0 and a spread of 1, and missing values at the mean."""
    values = values.cast(pl.Float64).to_numpy()
    spread_out = np.nanstd(values)
    if not np.isfinite(spread_out) or spread_out == 0:
        return np.zeros(len(values))
    filled = np.nan_to_num((values - np.nanmean(values)) / spread_out)
    return filled / max(filled.std(), 1e-12)


def _classes(values: pl.Series) -> np.ndarray:
    text = values.cast(pl.String).fill_null(MISSING)
    common = text.alias("value").value_counts(sort=True)["value"].head(_LEVELS)
    table = np.column_stack([(text == level).to_numpy() for level in common]).astype(float)
    return table - table.mean(axis=0)


def _codes(values: pl.Series) -> np.ndarray:
    if is_ordered(values.dtype) and values.n_unique() > 50:
        values = (values.rank("average") / len(values) * 50).floor()
    return values.rank("dense").fill_null(0).to_numpy().astype(np.int64)


def _group_fit(codes: np.ndarray, targets: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """The square root of the leave-one-out R² of each target, as in ``association.py``."""
    rows = len(codes)
    groups = csr_array((np.ones(rows), (codes, np.arange(rows))), (codes.max() + 1, rows))
    sizes = np.maximum(np.bincount(codes), 1)[:, None]
    squares, sums = groups @ targets**2, groups @ targets
    within = np.maximum(squares - sums**2 / sizes, 0) * (sizes / np.maximum(sizes - 1, 1)) ** 2
    lost = np.where(sizes > 1, within, squares).sum(axis=0)
    total = (targets**2).sum(axis=0)
    lost, total = (np.add.reduceat(each, ends[:-1]) for each in (lost, total))
    return np.sqrt(np.maximum(0, 1 - lost / np.maximum(total, 1e-300)))


def similar_together(strength: np.ndarray) -> np.ndarray:
    """An order that puts related columns side by side."""
    if len(strength) < 3:
        return np.arange(len(strength))
    apart = squareform(1 - strength, checks=False)
    return leaves_list(optimal_leaf_ordering(linkage(apart, "average"), apart))


# --- A changed mix --------------------------------------------------------------------------------


@dataclass(frozen=True)
class MixTable:
    """Shares of each level in two sets, the largest change first."""

    table: pl.DataFrame
    names: tuple[str, str]
    when: str  # what earlier and later mean, if the sets are periods
    source: str
    weight: str | None


def mix(data: Dataset, other: Dataset | None, columns: Sequence[str] | None, bins: int) -> MixTable:
    exposure = data.roles.exposure
    if columns is None:
        flags = set(data.columns) - set(real_columns(data))
        columns = [n for n in data.features if n not in flags]
        if other is not None:
            columns = [n for n in columns if n in other.columns]
    schema = data.frame.schema
    columns = [n for n in columns if not schema[n].is_nested()]
    if not columns:
        raise ValueError("There are no features to compare.")
    if other is None:
        names = ("Earlier", "Later")
        frame, late, when, source = _halves(data, columns, exposure)
    else:
        if exposure is not None and exposure not in other.columns:
            raise ValueError(f"{other.name!r} has no {exposure} column.")
        wanted = [*columns, *([exposure] if exposure else [])]
        parts = [read_columns(each, wanted) for each in (data, other)]
        frame = pl.concat(parts, how="vertical_relaxed")
        late = np.arange(frame.height) >= parts[0].height
        names, when = _set_names(data, other), ""
        source = " and ".join(f"{each.name} ({each.stage}), {each.n_rows:,} rows"
                              for each in (data, other))  # fmt: skip
    weight = np.ones(frame.height)
    if exposure is not None:
        weight = np.maximum(frame[exposure].cast(pl.Float64).fill_null(0).to_numpy(), 0)
    if min(weight[late].sum(), weight[~late].sum()) <= 0:
        raise ValueError("One of the two sets is empty.")
    rows = []
    for name in dict.fromkeys(columns):
        rows += _shifts(name, cut(frame[name], weight, bins), late, weight)
    schema = {"column": pl.String, "level": pl.String, "rows": pl.Int64, "before": pl.Float64,
              "after": pl.Float64, "change": pl.Float64, "low": pl.Float64,
              "high": pl.Float64}  # fmt: skip
    table = pl.DataFrame(rows, schema=schema)
    table = table.sort(pl.col("change").abs(), descending=True, maintain_order=True)
    return MixTable(table, names, when, source, exposure)


def _shifts(name: str, bands: Bands, late: np.ndarray, weight: np.ndarray) -> list[dict]:
    shares, errors = [], []
    for part in (~late, late):
        own = replace(bands, codes=bands.codes[part])
        each = weight[part]
        share = own.total(each) / each.sum()
        squares = own.total(each**2)
        # Rows in the level are 1 - share from the average, and the rest are share from it.
        spread_out = squares * (1 - share) ** 2 + ((each**2).sum() - squares) * share**2
        shares.append(share)
        errors.append(spread_out / each.sum() ** 2)
    change = shares[1] - shares[0]
    half = _Z * np.sqrt(errors[0] + errors[1])
    rows = [
        {"column": name, "level": level, "rows": int(count), "before": before, "after": after,
         "change": gap, "low": gap - margin, "high": gap + margin}
        for level, count, before, after, gap, margin in zip(
            bands.names, bands.rows, *shares, change, half, strict=True)
    ]  # fmt: skip
    # With two levels, one falls by what the other gains, so one says it all.
    return [max(rows, key=lambda row: row["change"])] if len(rows) == 2 else rows


def _halves(
    data: Dataset, columns: list[str], exposure: str | None
) -> tuple[pl.DataFrame, np.ndarray, str, str]:
    time = data.roles.time
    if time is None:
        raise ValueError(
            "There is no time column to compare earlier rows with later ones. Pass time= to "
            "LoadData, or another set, as in train.plot_mix(test)."
        )
    frame = read_columns(data, [*columns, time, *([exposure] if exposure else [])])
    frame = frame.filter(pl.col(time).is_not_null())
    counts = frame[time].value_counts().sort(time)
    if counts.height < 2:
        raise ValueError(f"{time} has a single value, so there is no earlier and later.")
    share = (counts["count"].cum_sum() / frame.height).to_numpy()
    last = min(int(np.abs(share - 0.5).argmin()), counts.height - 2)
    times = counts[time]
    late = (frame[time] > times[last]).to_numpy()
    ends = [_between(times[a], times[b]) for a, b in ((0, last), (last + 1, counts.height - 1))]
    return (
        frame,
        late,
        f"Earlier is {ends[0]}, and later is {ends[1]}",
        f"{data.name} ({data.stage}), {data.n_rows:,} rows",
    )


def _between(first: Any, last: Any) -> str:
    if isinstance(first, dt.date):
        first, last = (f"{day.day} {day:%b %Y}" for day in (first, last))
    elif isinstance(first, float):
        first, last = f"{first:g}", f"{last:g}"
    return f"{first}" if first == last else f"{first} to {last}"


def _set_names(data: Dataset, other: Dataset) -> tuple[str, str]:
    words = {"train": "Training", "test": "Test", "holdout": "Holdout"}
    names = [words.get(each.stage, each.name) for each in (data, other)]
    if names[0] == names[1]:
        names = [shorten(each.name, 20) for each in (data, other)]
    return ("First", "Second") if names[0] == names[1] else tuple(names)
