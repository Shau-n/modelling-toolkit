"""MeasureChange: how much a change, such as a new price or rule, moved the target."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.causal.effect import METHODS, Estimate, NotEnoughData, Panel
from modelling_toolkit.core.cache import read_frame, run_stage
from modelling_toolkit.core.checks import (
    did_you_mean,
    expect_columns,
    expect_dataset,
    expect_one_of,
    read_date,
)
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.data.split import by_group
from modelling_toolkit.models.fit import resolve_objective, usable_rows
from modelling_toolkit.models.model import CODE as MODEL_CODE
from modelling_toolkit.models.objectives import Objective, as_numbers

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

CODE = (*MODEL_CODE, "causal")
PERIODS = {"day": "1d", "week": "1w", "month": "1mo", "quarter": "1q", "year": "1y"}

_LEAST_GROUPS = 3
_POOLS = 50
_LEAST_POOLS = 10
_DAYS_IN_YEAR = 365.25

Value = str | float | bool


def MeasureChange(
    data: Dataset,
    since: date | str | float,
    affected: dict[str, Value | Sequence[Value]] | None = None,
    *,
    method: str = "auto",
    unit: str | None = None,
    period: str = "month",
    objective: str = "auto",
    seed: int | None = None,
    force: bool = False,
) -> ChangeEffect:
    """Measure how much a change moved the target, against what would have happened without it.

    Args:
        data: the result of ``LoadData`` or ``CleanData``, with a time column. Do not split it: the
            periods before and after the change are both needed.
        since: when the change began, such as ``"2024-07-01"``, or a value of a time column of
            numbers. Rows from then on count as after it.
        affected: who it affected, such as ``{"State": "QLD"}`` or ``{"State": ["QLD", "NSW"]}``.
            Everyone else is the comparison. Leave it out if the change affected everyone.
        method: "difference_in_differences" compares the movement of the affected group with
            that of the others, and is the default with ``affected``. "synthetic_control" compares
            it with the mix of others that moved most like it before. "interrupted_time_series"
            continues its own trend and season, and is the only choice without ``affected``.
        unit: the column whose values each move on their own, such as a broker or a region. By
            default it is the column in ``affected`` if that has enough values, or else the
            customer.
        period: "day", "week", "month", "quarter" or "year". Not used if the time column holds
            numbers.
        objective: what kind of number the target is, as in ``FitModel``. The effect is a percentage
            for "poisson", "gamma" and "tweedie", and a difference for "gaussian" and "binary".
        seed: the default is ``settings.seed``.
        force: ignore the cache.
    """
    expect_dataset(data, "MeasureChange")
    roles = data.roles
    if roles.target is None:
        raise ValueError("The data has no target. Pass target= to LoadData.")
    if roles.time is None:
        raise ValueError("The data has no time column. Pass time= to LoadData.")
    expect_one_of("period", period, PERIODS)
    expect_one_of("method", method, ("auto", *METHODS))
    column, values = _who(affected)
    expect_columns([name for name in (column, unit) if name is not None], data.columns)
    if column is None and method not in ("auto", "interrupted_time_series"):
        raise ValueError(f"{method} needs a comparison group. Say who changed with affected=.")
    if method == "auto":
        method = "interrupted_time_series" if column is None else "difference_in_differences"
    seed = settings.seed if seed is None else seed

    def compute() -> tuple[pl.DataFrame, dict[str, Any]]:
        return _measure(data, since, column, values, method, unit, period, objective, seed)

    inputs = [data.fingerprint, since, column, values, method, unit, period, objective, seed]
    artefact = run_stage(
        "change", inputs, compute, code=CODE, libraries=("polars", "numpy", "scipy"), force=force
    )
    periods = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
    effect = ChangeEffect(periods, artefact.meta)
    announce(f"{'Reloaded from cache' if artefact.hit else 'Measured'}: {effect!r}")
    return effect


class ChangeEffect:
    """The effect of a change on the affected group, with a 95% interval from ``low`` to ``high``.

    ``effect`` is a share, so -0.1 is 10% lower, if ``is_ratio`` is true. Otherwise it is a
    difference in the average of the target.

    ``periods`` has the actual and expected rate of the affected group in each period. Since the
    change, ``expected_low`` and ``expected_high`` are the 95% range of what one period would have
    been without it, and ``so_far_low`` and ``so_far_high`` that of the effect up to that period.
    """

    def __init__(self, periods: pl.DataFrame, meta: dict[str, Any]) -> None:
        self.periods = periods
        self.meta = meta
        self.effect: float = meta["effect"]
        self.low: float = meta["low"]
        self.high: float = meta["high"]
        self.is_ratio: bool = meta["ratio"]

    @property
    def total(self) -> float:
        """Actual less expected since the change, in units of the target, such as claims."""
        after = self.periods.filter(pl.col("after"))
        gap = (after["actual_rate"] - after["expected_rate"]) * after["weight"]
        return float(gap.sum())

    @property
    def comparison(self) -> pl.DataFrame | None:
        """How much each comparison group counts for in a synthetic control, largest first."""
        shares = self.meta["shares"]
        if shares is None:
            return None
        table = pl.DataFrame({"group": list(shares), "share": list(shares.values())})
        return table.sort("share", descending=True)

    @property
    def build_up(self) -> pl.DataFrame:
        """The gap between actual and expected in each period, and the gap so far since the change.

        Gaps are in units of the target, such as claims, so they add up. If the target is an
        average, ``gap`` is a difference in it, and ``so_far`` is the average difference. The
        ranges are 95%. That of the gap so far is empty until there is something to count.
        """
        rate, usual = pl.col("actual_rate"), pl.col("expected_rate")
        times = pl.col("weight") if self.meta["counted"] else pl.lit(1.0)
        weight = pl.col("weight").cum_sum()
        base = (usual * pl.col("weight")).cum_sum() if self.is_ratio else weight
        base = base if self.meta["counted"] else base / weight
        gap = (rate - usual) * times
        so_far = ((rate - usual) * pl.col("weight")).cum_sum()
        so_far = so_far if self.meta["counted"] else so_far / weight
        since = self.periods.filter("after").select(
            "period", so_far=so_far, so_far_low=pl.col("so_far_low") * base,
            so_far_high=pl.col("so_far_high") * base,
        )  # fmt: skip
        return self.periods.select(
            "period", "after", gap=gap, gap_low=(rate - pl.col("expected_high")) * times,
            gap_high=(rate - pl.col("expected_low")) * times,
        ).join(since, on="period", how="left", maintain_order="left")  # fmt: skip

    @property
    def is_clear(self) -> bool:
        """Whether the 95% interval leaves out no effect."""
        return self.low > 0 or self.high < 0

    @property
    def check_failed(self) -> bool:
        """Whether the check found an effect before the change, where there cannot be one."""
        check = self.meta["check"]
        return check is not None and not check["low"] <= 0 <= check["high"]

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """Draw actual against expected over time. ``options`` are those of every chart."""
        from modelling_toolkit.causal.plot import plot_change

        return plot_change(self, options=options)

    def plot_build_up(self, **options: Unpack[ChartOptions]) -> Chart:
        """Draw the gap in each period, and how it added up since the change."""
        from modelling_toolkit.causal.plot import plot_build_up

        return plot_build_up(self, options=options)

    def plot_check(self, **options: Unpack[ChartOptions]) -> Chart:
        """Draw the effect beside the check, which looks for one before there was any change."""
        from modelling_toolkit.causal.plot import plot_check

        return plot_check(self, options=options)

    def plot_comparison(self, **options: Unpack[ChartOptions]) -> Chart:
        """Draw how much each group counts for in a synthetic control."""
        from modelling_toolkit.causal.plot import plot_comparison

        return plot_comparison(self, options=options)

    def describe(self, numbers: dict[str, float] | None = None) -> str:
        """An effect and its interval in words. The default is the effect of the change."""
        numbers = numbers or self.meta
        show = _percent if self.is_ratio else (_points if self.meta["binary"] else _signed)
        return f"{show(numbers['effect'])} ({show(numbers['low'])} to {show(numbers['high'])})"

    def __repr__(self) -> str:
        meta = self.meta
        clear = "" if self.is_clear else ", which could be chance"
        lines = [
            f"Effect of the change in {meta['name']!r} from {meta['since']} on {meta['target']}: "
            f"{self.describe()}{clear}",
            f"  {meta['basis']}",
        ]
        if meta["counted"]:
            lines.append(f"  total since then: {_signed(self.total)} against expected")
        if check := meta["check"]:
            verdict = "an effect that cannot be real" if self.check_failed else "no clear effect"
            lines.append(
                f"  check: pretending that it began at {check['since']} finds {verdict}: "
                f"{self.describe(check)}"
            )
        lines += [f"  note: {note}" for note in meta["notes"]]
        lines.append(f"  {_ASSUMES[meta['method']]}")
        return "\n".join(lines)


_ASSUMES = {
    "difference_in_differences": "This assumes that both groups would have moved alike, and that "
    "nothing else changed for only one of them.",
    "synthetic_control": "This assumes that the mix would have kept moving like the affected "
    "group, and that nothing else changed for only one of them.",
    "interrupted_time_series": "This assumes that the trend would have continued, and that nothing "
    "else changed at the same time.",
}


def _percent(value: float) -> str:
    return f"{value:+.1%}"


def _points(value: float) -> str:
    return f"{100 * value:+.2f} points"


def _signed(value: float) -> str:
    return f"{value:+,.0f}" if abs(value) >= 1000 else f"{value:+.3g}"


# --- The stage ----------------------------------------------------------------------------------


def _measure(
    data: Dataset,
    since: date | str | float,
    column: str | None,
    values: list[Value],
    method: str,
    unit: str | None,
    period: str,
    chosen: str,
    seed: int,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    roles, notes = data.roles, []
    frame = usable_rows(data)
    wanted = [name for name in (roles.time, column, unit) if name is not None]
    known = frame.drop_nulls(wanted)
    if known.height < frame.height:
        lost = frame.height - known.height
        notes.append(f"{lost:,} rows with no {' or '.join(dict.fromkeys(wanted))} are left out.")
    frame = known
    if roles.exposure is None and frame[roles.target].n_unique() == 1:
        raise ValueError(
            f"{roles.target} is the same on every row, so its average cannot move. To measure how "
            f"many rows there are, count them first: one row for each {period} and group, with 0 "
            "where there were none, and no period that is only partly covered."
        )

    objective, positive, _ = resolve_objective(
        frame[roles.target], roles.exposure is not None, chosen, 1.5
    )
    target = as_numbers(frame[roles.target], positive)
    objective.check(target.to_numpy())
    ratio = objective.link == "log"
    if objective.name == "gaussian" and chosen == "auto" and target.min() >= 0:
        notes.append("For a percentage effect, pass objective='tweedie'.")
    weight = pl.Series(np.ones(frame.height))
    if roles.exposure is not None and objective.per_unit:
        weight = frame[roles.exposure].cast(pl.Float64)

    times, start = _periods(frame[roles.time], since, period)
    changed = _match(frame, column, values)
    cells = pl.DataFrame({"time": times, "affected": changed, "total": target, "weight": weight})
    names, alone = _units(frame, cells, column, unit, roles.group, seed, notes, method)
    cells = cells.with_columns(unit=names)
    if not (times.filter(changed) < start).any():
        raise ValueError(
            f"There are no affected rows before {start}. The column in affected= must mark the "
            "same group before and after the change."
        )
    if not (times.filter(changed) >= start).any():
        raise ValueError(f"There are no affected rows from {start} on.")
    panel, labels, units = _panel(cells, start, objective, notes)

    found = METHODS[method](panel)
    actual, size = panel.total[panel.affected].sum(0), panel.weight[panel.affected].sum(0)
    periods = pl.DataFrame({
        "period": labels, "after": np.arange(len(labels)) >= panel.start,
        "actual_rate": actual / size, "expected_rate": found.expected / size, "weight": size,
        **_ranges(panel, found, actual, size),
    })  # fmt: skip
    if method == "interrupted_time_series" and not found.seasonal:
        notes.append(
            "No season is allowed for, so one could look like an effect. Allowing for it needs "
            "dates, and two years before the change."
        )
    check = _check(panel, method, labels)
    if check and not check["low"] <= 0 <= check["high"]:
        advice = {
            "difference_in_differences": " The groups were already moving apart. Try "
            "method='synthetic_control'.",
            "interrupted_time_series": " A comparison group (affected=) is more reliable.",
        }
        notes.append(f"The check failed, so do not rely on this result.{advice.get(method, '')}")
    shares = None
    if found.shares is not None:
        shares = {units[i]: float(share) for i, share in enumerate(found.shares) if share > 1e-4}
    meta = {
        "name": data.name, "target": roles.target, "since": str(start), "method": method,
        "ratio": ratio, "binary": objective.name == "binary",
        "counted": objective.name != "gaussian", "exposure": roles.exposure,
        **_numbers(found), "check": check, "shares": shares, "notes": notes,
        "basis": _basis(method, column, values, panel, alone),
    }  # fmt: skip
    return periods, meta


def _check(panel: Panel, method: str, labels: pl.Series) -> dict[str, Any] | None:
    """The same method on the periods before the change, where it should find nothing."""
    pretend = panel.before_only()
    if pretend is None:
        return None
    try:
        return {"since": str(labels[pretend.start]), **_numbers(METHODS[method](pretend))}
    except NotEnoughData:
        return None


def _ranges(
    panel: Panel, found: Estimate, actual: np.ndarray, size: np.ndarray
) -> dict[str, pl.Series]:
    """95% ranges since the change: of each expected rate, and of the effect so far.

    The effect so far is in the same units as the effect, and its last value is the effect.
    """
    count, start = len(size), panel.start
    each, so_far = np.full(count, np.nan), np.full(count, np.nan)
    for i in range(start, count):
        for table, first in ((each, i), (so_far, start)):
            with suppress(NotEnoughData):
                table[i] = found.reach(slice(first, i + 1))
    expected, rate = found.expected, found.expected / size
    after = np.arange(count) >= start
    gone, base = np.cumsum(actual * after), np.cumsum((expected if panel.ratio else size) * after)
    if panel.ratio:
        # Without events there is no ratio to put a range around.
        ratio = np.divide(gone, base, out=np.full(count, np.nan), where=(gone > 0) & (base > 0))
        near, far = np.exp(np.minimum(each, 700)), np.exp(np.minimum(so_far, 700))
        ends = rate / near, rate * near, ratio / far - 1, ratio * far - 1
    else:
        gap = np.divide(np.cumsum((actual - expected) * after), base,
                        out=np.full(count, np.nan), where=after)  # fmt: skip
        ends = rate - each, rate + each, gap - so_far, gap + so_far
    names = ("expected_low", "expected_high", "so_far_low", "so_far_high")
    return {name: pl.Series(end).fill_nan(None) for name, end in zip(names, ends, strict=True)}


def _numbers(found: Estimate) -> dict[str, float]:
    return {name: float(getattr(found, name)) for name in ("effect", "low", "high")}


def _who(affected: dict[str, Value | Sequence[Value]] | None) -> tuple[str | None, list[Value]]:
    if affected is None:
        return None, []
    if len(affected) != 1:
        raise ValueError(
            "affected must name one column, such as {'State': 'QLD'}. For anything else, add a "
            "column that says who was affected, with with_frame."
        )
    column, values = next(iter(affected.items()))
    many = isinstance(values, Sequence) and not isinstance(values, str)
    return column, list(values) if many else [values]


def _match(frame: pl.DataFrame, column: str | None, values: list[Value]) -> pl.Series:
    if column is None:
        return pl.Series(np.ones(frame.height, dtype=bool))
    levels = frame[column].unique().to_list()
    if unknown := [value for value in values if value not in levels]:
        hint = did_you_mean(map(str, unknown), [str(level) for level in levels])
        raise ValueError(f"{column} has no value {', '.join(map(repr, unknown))}.{hint}")
    matching = pl.Series([level for level in levels if level in values], dtype=frame[column].dtype)
    changed = frame[column].is_in(matching.implode())
    if changed.all():
        raise ValueError("Every row is affected, so there is no comparison. Leave out affected=.")
    return changed


def _periods(
    times: pl.Series, since: date | str | float, period: str
) -> tuple[pl.Series, date | float]:
    """The period of each row, named by its first day. One begins on the day of the change."""
    if times.dtype.is_numeric():
        if isinstance(since, (str, date)):
            raise ValueError(f"{times.name} is a number, so since= must be one too.")
        return times, since
    if times.dtype not in (pl.Date, pl.Datetime):
        raise ValueError(f"{times.name} must hold dates or numbers, not {times.dtype}.")
    if isinstance(since, str):
        since = read_date("since", since)
    if not isinstance(since, date):
        raise ValueError(f"{times.name} holds dates, so since= must be one, such as '2024-07-01'.")
    since = since.date() if isinstance(since, datetime) else since
    every = PERIODS[period]
    late = (since - pl.Series([since]).dt.truncate(every)[0]).days
    days = times.dt.replace_time_zone(None) if isinstance(times.dtype, pl.Datetime) else times
    days = days.cast(pl.Date)
    return days.dt.offset_by(f"-{late}d").dt.truncate(every).dt.offset_by(f"{late}d"), since


def _units(
    frame: pl.DataFrame,
    cells: pl.DataFrame,
    column: str | None,
    unit: str | None,
    group: str | None,
    seed: int,
    notes: list[str],
    method: str,
) -> tuple[pl.Series, str | None]:
    """What each row belongs to, and the name of the column that says so (None for single rows).

    Many small units are pooled at random, so that each pool has enough data for a rate. With few
    rows in each period, they are not single results but totals, so each side is one unit.
    """
    if method == "interrupted_time_series":
        return pl.Series(["all"] * frame.height), None
    alone, changed = unit, cells["affected"]
    if unit is None:
        enough = frame[column].filter(~changed).n_unique() >= _LEAST_GROUPS
        alone = column if enough else group
        if not enough and method == "synthetic_control":
            raise NotEnoughData(
                f"Synthetic control needs several comparison groups, and {column} has too few. "
                "Name a column with more in unit=."
            )
        rows = cells.group_by("time", "affected").len()
        rows = int(rows["len"].median())
        if alone is None and rows < _LEAST_POOLS:
            notes.append(
                "There are few rows for each period, so the interval comes from how far the two "
                "sides drifted apart from period to period before the change."
            )
            return pl.Series(["all"] * frame.height), None
        if not enough:
            notes.append(
                f"There are too few comparison groups in {column} to see how far apart they drift "
                "by chance, so the interval only covers differences between "
                f"{'rows' if alone is None else f'values of {alone}'}. That is enough if they were "
                "chosen at random. Otherwise, name a column in unit=, such as a broker or region."
            )
    if alone is None:
        rng = np.random.default_rng(seed)
        pools = rng.integers(0, min(_POOLS, rows), frame.height)
        return pl.Series(pools[_places(cells)]).cast(pl.String), None
    names = frame[alone].cast(pl.String)
    sizes = pl.DataFrame({"name": names, "changed": changed}).group_by("changed")
    if method == "synthetic_control" or sizes.agg(pl.col("name").n_unique())["name"].max() <= 100:
        return names, alone
    cuts = tuple(np.arange(1, _POOLS) / _POOLS)
    if names.null_count():  # rows without one are separate units
        rows = pl.Series([f"\x00row {place}" for place in _places(cells)])
        names = names.to_frame("name").select(pl.coalesce("name", rows)).to_series()
    return pl.Series(by_group(names, cuts, seed)).cast(pl.String), alone


def _places(cells: pl.DataFrame) -> np.ndarray:
    """Each row's place once sorted, so that random pools do not depend on the order of the data.

    Rows that tie are the same in every column that matters here, so either order gives one answer.
    """
    order = cells.with_row_index("row").sort(cells.columns)["row"].to_numpy()
    places = np.empty(len(order), dtype=np.int64)
    places[order] = np.arange(len(order))
    return places


def _panel(
    cells: pl.DataFrame, start: date | float, objective: Objective, notes: list[str]
) -> tuple[Panel, pl.Series, list[str]]:
    keys = ["affected", "unit"]
    y, w = pl.col("total"), pl.col("weight")
    rate = y.sum() / w.sum()
    noise = ((y - rate * w) ** 2).sum()  # the variance of the total, from single rows
    if objective.name == "poisson":  # also right when each row is already a total
        noise = pl.max_horizontal(noise, y.sum())
    cells = cells.group_by(*keys, "time").agg(y.sum(), w.sum(), noise.alias("noise"))
    sides = cells["affected"].n_unique()
    both = cells.group_by("time").agg(pl.col("affected").n_unique() == sides)
    shared = both.filter("affected")["time"].sort()
    if len(shared) < both.height:
        notes.append(
            f"{both.height - len(shared)} periods without data for both groups are left out."
        )
        cells = cells.filter(pl.col("time").is_in(shared.implode()))
    if not (shared < start).any() or not (shared >= start).any():
        raise ValueError("The two groups need a period in common before the change, and one after.")
    units = cells.select(keys).unique().sort(keys, descending=[True, False])
    row = cells.join(units.with_row_index("row"), on=keys, how="left", maintain_order="left")["row"]
    place = shared.search_sorted(cells["time"]).to_numpy()
    tables = np.zeros((3, units.height, len(shared)))
    for table, name in zip(tables, ("total", "weight", "noise"), strict=True):
        table[row.to_numpy(), place] = cells[name].to_numpy()
    total, weight, noise = tables
    position, years = shared.cast(pl.Float64).to_numpy(), None
    if not shared.dtype.is_numeric():
        position = shared.to_physical().cast(pl.Float64).to_numpy()
        years = position / _DAYS_IN_YEAR
    panel = Panel(
        total, weight, units["affected"].to_numpy(), int((shared < start).sum()),
        objective.link == "log", position, noise, years,
    )  # fmt: skip
    return panel, shared, units["unit"].to_list()


def _basis(
    method: str, column: str | None, values: list[Value], panel: Panel, alone: str | None
) -> str:
    before, after = panel.start, panel.total.shape[1] - panel.start
    length = f"{before} periods before and {after} after"
    if method == "interrupted_time_series":
        return f"interrupted time series: its own trend continued, {length}"
    who = f"{column} {', '.join(map(str, values))}"
    others = int((~panel.affected).sum())
    if alone == column:
        against = f"{others} other groups"
    else:
        against = "the rest" if alone is None else f"the rest, by {alone}"
    return f"{method.replace('_', ' ')}: {who} against {against}, {length}"
