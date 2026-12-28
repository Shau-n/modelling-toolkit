"""FitCopula: how columns move together, whatever each one looks like alone."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from itertools import combinations
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl
from scipy.stats import kendalltau

from modelling_toolkit.core.cache import read_frame, run_stage
from modelling_toolkit.core.checks import expect_columns, expect_dataset, expect_one_of
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.dependence.margins import Ranks, as_margin, rank
from modelling_toolkit.dependence.pairs import SUITS, Seen, written
from modelling_toolkit.dependence.tails import compare_tails
from modelling_toolkit.dependence.vine import Vine, fit_vine, line_up

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

CODE = ("core", "dependence")
LIBRARIES = ("polars", "numpy", "scipy")
MOST_COLUMNS = 8
_FEWEST = 50
_GROUPS = 20  # parts of the rows to leave out in turn, for the ranges
_HALF_95 = 2.09  # standard errors. A little more than 1.96, as they come from 20 groups
_VERSIONS = 40  # of the copula, to measure how much each answer could vary
_ROWS_FOR_RANGES = 2000
_DRAWN_ROWS = 20_000  # to work out what the copula says about two columns that are not neighbours
_MISFIT = 0.01  # samples from the copula that stray as far as the data does
_CLEAR = 2.0  # how far ahead a copula must be, by AIC, to be called better


def FitCopula(
    data: Dataset,
    columns: Sequence[str],
    *,
    family: str = "auto",
    limits: Mapping[str, str | float] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> Copula:
    """Fit how columns move together, apart from how each one is spread.

    Each value is replaced by its place in its own column, as a share from 0 to 1. A copula is a
    distribution of those shares. It says whether large values come together more often than
    correlation alone would suggest, which matters for reinsurance, capital and expenses.

    Args:
        data: the result of ``LoadData``, or a training set, with one row for each claim, policy or
            period.
        columns: two to eight columns of numbers. Zeros and counts are allowed.
        family: for two columns, "gaussian", "student t", "frank", "clayton", "turned clayton",
            "gumbel" or "turned gumbel". For more, "gaussian", "student t" or "vine", which chooses
            for each pair. By default, the best by AIC.
        limits: for columns that were cut off at a limit, the most that could be recorded, as a
            column or one number, such as ``{"Loss": "PolicyLimit"}``.
        seed: the default is ``settings.seed``. It only affects the ranges.
        force: ignore the cache.
    """
    expect_dataset(data, "FitCopula")
    if data.stage in ("test", "holdout"):
        raise ValueError(f"This is the {data.stage} set. Fit a copula on the training set.")
    if isinstance(columns, str) or len(set(columns)) < 2:
        raise ValueError("Name two or more columns, such as ['Loss', 'Expenses'].")
    columns, limits = list(dict.fromkeys(columns)), dict(limits or {})
    if len(columns) > MOST_COLUMNS:
        raise ValueError(f"A copula takes up to {MOST_COLUMNS} columns, not {len(columns)}.")
    named = [value for value in limits.values() if isinstance(value, str)]
    expect_columns([*columns, *named], data.columns)
    if wrong := [name for name in limits if name not in columns]:
        raise ValueError(f"limits names {', '.join(wrong)}, which is not one of the columns.")
    expect_one_of("family", family, ["auto", *families_for(len(columns))])
    seed = settings.seed if seed is None else seed

    def compute() -> tuple[pl.DataFrame, dict[str, Any], bytes]:
        return _fit(data, columns, family, limits, seed)

    inputs = [data.fingerprint, columns, family, limits, seed]
    artefact = run_stage("copula", inputs, compute, code=CODE, libraries=LIBRARIES, force=force)
    seen = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
    copula = Copula(seen, artefact.meta, artefact.blob)
    announce(f"{'Reloaded from cache' if artefact.hit else 'Fitted'}: {copula!r}")
    return copula


def families_for(count: int) -> list[str]:
    """What ``family`` can be for this many columns."""
    return [*SUITS] if count == 2 else ["gaussian", "student t", "vine"]


class Copula:
    """How columns move together.

    * ``families``: the copulas tried, best first, and how far behind each is by AIC
    * ``pairs``: for every two columns, how strongly they move together, and how often one is
      extreme when the other is
    * ``large_together()``: the chance that both are large, against what chance alone would give
    * ``simulate()``: new rows with the same dependence, from any distribution for each column
    * ``compare_tails()``: whether the copula fits at both ends

    ``plot()``, ``plot_spaces()`` and ``plot_tails()`` draw it.

    Ranges are approximate 95% ranges for the fit. They treat rows as independent of each other.
    """

    def __init__(self, seen: pl.DataFrame, meta: dict[str, Any], draws: bytes) -> None:
        self.seen, self.meta = seen, meta
        self.columns: list[str] = meta["columns"]
        self.family: str = meta["family"]
        self.vine = Vine.from_dict(meta["vine"])
        self._near = Vine.from_dict(meta["near"])  # differs only if the columns are independent
        self._moves = np.frombuffer(draws, dtype=float).reshape(-1, len(self._near.place()))
        self._ranks = {
            name: Ranks(np.array(saved["values"]), np.array(saved["share"]))
            for name, saved in zip(self.columns, meta["ranks"], strict=True)
        }

    @property
    def families(self) -> pl.DataFrame:
        """The copulas tried. ``aic_gap`` is how far each is behind the best. Under 2 is a tie."""
        return pl.DataFrame(self.meta["families"])

    @cached_property
    def pairs(self) -> pl.DataFrame:
        """How every two columns move together.

        ``tau`` is Kendall's: 0 for unrelated, and 1 or -1 for always in the same order. ``actual``
        is from the data. ``small_together`` and ``large_together`` are how often one is among its
        smallest or largest 5% when the other is. Unrelated columns would give 5%.
        """
        rows = []
        best, draws = self._drawn(self.vine), [self._drawn(vine) for vine in self._some()]
        for i, j in combinations(range(len(self.columns)), 2):
            found = np.array([_summary(drawn[:, i], drawn[:, j]) for drawn in (best, *draws)])
            away = _HALF_95 * found[1:, 0].std()
            first, second = self.columns[i], self.columns[j]
            rows.append({
                "first": first, "second": second,
                "actual": self.meta["tau"][i][j], "tau": found[0, 0],
                "low": max(found[0, 0] - away, -1.0), "high": min(found[0, 0] + away, 1.0),
                "small_together": found[0, 1], "large_together": found[0, 2],
            })  # fmt: skip
        return pl.DataFrame(rows)

    def large_together(
        self, one_in: Sequence[float] = (10, 20, 100, 200), columns: Sequence[str] | None = None,
    ) -> pl.DataFrame:  # fmt: skip
        """The chance that columns are all beyond a level, which each passes 1 time in ``one_in``.

        ``unrelated`` is the chance if they had nothing to do with each other, and ``times`` how
        much more likely the copula makes it. ``rows`` is how many rows of the data did so. With
        fewer than about 10, the answer rests on the family of copula more than on the data.
        """
        if min(one_in) <= 1:
            raise ValueError("one_in must be more than 1.")
        names = list(columns or self.columns)
        expect_columns(names, self.columns)
        place = [self.columns.index(name) for name in names]
        levels = 1 - 1 / np.asarray(one_in, dtype=float)

        def chance(vine: Vine, rows: int) -> np.ndarray:
            least = self._drawn(vine, rows)[:, place].min(axis=1)
            return np.array([(least > level).mean() for level in levels])

        best = chance(self.vine, 400_000)
        found = np.array([chance(vine, 40_000) for vine in self._some()])
        # On a log scale, because the chance cannot be below 0. Half a row stands in for none.
        times = np.exp(_HALF_95 * np.log(np.maximum(found, 0.5 / 40_000)).std(axis=0))
        actual = self.seen.select(
            least=pl.min_horizontal(f"{name}|middle" for name in names)
        )["least"].to_numpy()  # fmt: skip
        alone = (1 - levels) ** len(names)
        return pl.DataFrame({
            "one_in": pl.Series(one_in, dtype=pl.Float64), "chance": best,
            "low": best / times, "high": np.minimum(best * times, 1 - levels), "unrelated": alone,
            "times": best / alone, "rows": [int((actual > level).sum()) for level in levels],
        })  # fmt: skip

    def simulate(
        self, rows: int = 10_000, margins: Mapping[str, Any] | None = None, seed: int | None = None
    ) -> pl.DataFrame:
        """New rows that move together as the data does.

        Args:
            rows: how many.
            margins: how each column is spread. By default, its own values are used, so nothing is
                larger than the largest seen. For more, pass the result of ``FitSeverity`` or
                ``EstimateReserves``, simulated amounts, ``{"mean": 100, "cv": 0.12}``, or a
                distribution from scipy, such as ``{"Loss": severity}``.
            seed: the default is ``settings.seed``.
        """
        margins = dict(margins or {})
        expect_columns(margins, self.columns)
        shares = self.shares(rows, seed)
        return pl.DataFrame({
            name: (as_margin(name, margins[name]) if name in margins
                   else self._ranks[name].quantile)(shares[:, i])
            for i, name in enumerate(self.columns)
        })  # fmt: skip

    def shares(self, rows: int, seed: int | None = None) -> np.ndarray:
        """New rows as shares from 0 to 1, not amounts, with a column for each of ``columns``."""
        if rows < 1:
            raise ValueError("rows must be 1 or more.")
        rng = np.random.default_rng(settings.seed if seed is None else seed)
        return self.vine.draw(rng.random((rows, len(self.columns))))

    def compare_tails(self, first: str | None = None, second: str | None = None) -> pl.DataFrame:
        """How often two columns are both small, or both large, at each level.

        Below 0.5, ``actual`` is the share of rows with the first at or below ``level`` whose second
        is too. Above 0.5, it is the share beyond ``level``. ``expected`` is what the copula gives,
        and 95% of samples like this one would be from ``low`` to ``high``. The default is the pair
        that fits worst.
        """
        if (first is None) != (second is None):
            raise ValueError("Name two columns, or neither.")
        if first is not None:
            expect_columns([first, second], self.columns)
            if first == second:
                raise ValueError("Name two different columns.")
            return self._tails(first, second)
        return min(self._all_tails.values(), key=lambda table: table["chance"][0])

    @cached_property
    def _all_tails(self) -> dict[tuple[str, str], pl.DataFrame]:
        drawn: dict[int, np.ndarray] = {}  # one set of rows serves every pair

        def draw(rows: int) -> np.ndarray:
            if rows not in drawn:
                drawn[rows] = self._drawn(self.vine, rows)
            return drawn[rows]

        return {pair: self._tails(*pair, draw) for pair in combinations(self.columns, 2)}

    def _tails(
        self, first: str, second: str, draw: Callable[[int], np.ndarray] | None = None
    ) -> pl.DataFrame:
        draw = draw or (lambda rows: self._drawn(self.vine, rows))
        i, j = self.columns.index(first), self.columns.index(second)
        actual = self.seen.select(f"{first}|middle", f"{second}|middle").to_numpy()
        cut = self.seen.select(f"{first}|cut", f"{second}|cut").to_numpy()
        steps = [self._ranks[name].steps for name in (first, second)]
        table = compare_tails(actual, cut, steps, lambda n: draw(n)[:, [i, j]])
        names = pl.lit(first).alias("first"), pl.lit(second).alias("second")
        return table.select(*names, pl.all())

    # --- Charts. The options are the same for every chart. See docs/charts.md ---

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """How the columns move together: the data on a normal scale, and the copula's contours."""
        from modelling_toolkit.dependence.plot import plot_grid, plot_pair

        return (plot_pair if len(self.columns) == 2 else plot_grid)(self, options=options)

    def plot_spaces(
        self, first: str | None = None, second: str | None = None, **options: Unpack[ChartOptions]
    ) -> Chart:
        """The same rows as amounts, shares and normal scores. The default is the first two."""
        from modelling_toolkit.dependence.plot import plot_spaces

        names = self._two(first, second)
        return plot_spaces(self, *names, options=options)

    def plot_tails(
        self, first: str | None = None, second: str | None = None, **options: Unpack[ChartOptions]
    ) -> Chart:
        """Whether the copula is right about small and large values: ``compare_tails``."""
        from modelling_toolkit.dependence.plot import plot_tails

        return plot_tails(self, self.compare_tails(first, second), options=options)

    # --- Inside ---

    def _two(self, first: str | None, second: str | None) -> tuple[str, str]:
        if first is None and second is None:
            return self.columns[0], self.columns[1]
        if first is None or second is None or first == second:
            raise ValueError("Name two different columns, or neither.")
        expect_columns([first, second], self.columns)
        return first, second

    def _some(self) -> list[Vine]:
        """Versions of the copula that the data could also have come from."""
        return [self._near.moved(change) for change in self._moves]

    def _drawn(self, vine: Vine, rows: int = _DRAWN_ROWS) -> np.ndarray:
        """Rows from the same random numbers every time, so that only the copula differs."""
        return vine.draw(np.random.default_rng(0).random((rows, len(self.columns))))

    def __repr__(self) -> str:
        meta = self.meta
        lines = [
            f"Copula of {', '.join(self.columns)} in {meta['name']!r}, {meta['n_rows']:,} rows",
            f"  {self.describe()}",
        ]
        for row in self.pairs.iter_rows(named=True):
            tau, low, high = (round(row[name], 2) + 0.0 for name in ("tau", "low", "high"))
            lines.append(
                f"  {row['first']} and {row['second']}: tau {tau:.2f} ({low:.2f} to "
                f"{high:.2f}). Both in their largest 5%: {row['large_together']:.0%} of the "
                "time that one is"
            )
        worst = self.compare_tails().row(0, named=True)
        if worst["chance"] < _MISFIT:
            lines.append(
                f"  Does not fit {worst['first']} and {worst['second']} at the ends, so do not "
                "rely on how often they are extreme together. See plot_tails()"
            )
        return "\n".join([*lines, *(f"  note: {note}" for note in meta["notes"])])

    def describe(self) -> str:
        """The copula in words, and whether it is clearly better than the others."""
        words = SUITS.get(self.family, "A copula for each pair")
        if self.vine.pairs[1, 0].falling and len(self.columns) == 2:
            words = "One is large when the other is small"
        text = f"{written(self.family)}: {words[0].lower()}{words[1:]}"
        others = self.families.filter(pl.col("family") != self.family)
        if others.is_empty():
            return text
        tied = others.filter(pl.col("aic_gap") < _CLEAR)["family"].to_list()
        if tied:
            return f"{text}. No clearer than {' or '.join(map(written, tied))}"
        return f"{text}. Clearly better than {written(others['family'][0])}, the next best"


def _summary(first: np.ndarray, second: np.ndarray) -> tuple[float, float, float]:
    small = ((first <= 0.05) & (second <= 0.05)).mean() / 0.05
    large = ((first > 0.95) & (second > 0.95)).mean() / 0.05
    return float(kendalltau(first, second).statistic), float(small), float(large)


# --- The stage ------------------------------------------------------------------------------------


def _fit(
    data: Dataset, columns: list[str], family: str, limits: dict[str, str | float], seed: int
) -> tuple[pl.DataFrame, dict[str, Any], bytes]:
    values, cut_off, notes = _read(data, columns, limits)
    count = len(values)
    ranked = [rank(values[:, i], cut_off[:, i]) for i in range(len(columns))]
    seen = [place for _, place in ranked]
    for name, (ranks, _) in zip(columns, ranked, strict=True):
        steps = [step for step in ranks.steps if step[2] - step[1] >= 0.05]
        if steps:
            value, low, high = max(steps, key=lambda step: step[2] - step[1])
            notes.append(
                f"{high - low:.0%} of {name} is {value:g}. Those rows count as somewhere in that "
                "range, and are not put in an order that the data does not have."
            )

    tau = np.eye(len(columns))
    for i, j in combinations(range(len(columns)), 2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tau[i, j] = tau[j, i] = kendalltau(values[:, i], values[:, j]).statistic
    order = line_up(np.abs(tau))
    names = ["independent", *families_for(len(columns))] if family == "auto" else [family]
    fits = {name: fit_vine(seen, order, name) for name in names}
    aic = {name: 2 * vine.count - 2 * total for name, (vine, total) in fits.items()}
    chosen = min(aic, key=aic.get)
    vine = fits[chosen][0]
    # Independence has no parameter to vary, so use the uncertainty of the simplest copula that has
    # one
    doubted = "gaussian" if chosen == "independent" else chosen
    near = fits[doubted][0]
    moves = _draw_moves(seen, near, doubted, count, np.random.default_rng(seed))
    listed = sorted(aic, key=aic.get)
    meta = {
        "name": data.name, "columns": columns, "n_rows": count, "family": chosen,
        "vine": vine.to_dict(), "near": near.to_dict(), "tau": tau.tolist(), "notes": notes,
        "families": [
            {"family": name, "aic_gap": aic[name] - aic[chosen], "parameters": fits[name][0].count}
            for name in listed
        ],
        "ranks": [
            {"values": ranks.values.tolist(), "share": ranks.share.tolist()} for ranks, _ in ranked
        ],
    }  # fmt: skip
    frame = pl.DataFrame({
        column: part
        for i, name in enumerate(columns)
        for column, part in (
            (name, values[:, i]), (f"{name}|low", seen[i].low), (f"{name}|high", seen[i].high),
            (f"{name}|middle", np.where(cut_off[:, i], seen[i].low, seen[i].middle)),
            (f"{name}|cut", cut_off[:, i]),
        )
    })  # fmt: skip
    return frame, meta, np.ascontiguousarray(moves).tobytes()


def _draw_moves(
    seen: list[Seen], vine: Vine, family: str, count: int, rng: np.random.Generator
) -> np.ndarray:
    """How far the parameters could be from their best values, as random moves.

    Rows are left out one twentieth at a time (the grouped jackknife), and the columns are ranked
    again each time. A random mix of the changes then has the right spread and correlation.
    """
    rows = rng.permutation(count)[: min(count, _ROWS_FOR_RANGES)]
    part = [column.take(rows) for column in seen]
    groups = rng.permutation(len(rows)) % _GROUPS
    found = []
    for group in range(_GROUPS):
        kept = [_rank_again(column.take(groups != group)) for column in part]
        found.append(fit_vine(kept, vine.order, family, near=vine)[0].place())
    away = np.array(found) - np.mean(found, axis=0)
    away *= np.sqrt((_GROUPS - 1) / _GROUPS * len(rows) / count)
    return rng.standard_normal((_VERSIONS, _GROUPS)) @ away


def _rank_again(column: Seen) -> Seen:
    """The rank of each value among the rows that are left.

    Values between two that were kept are spaced in proportion.
    """
    ends = np.concatenate([column.low, column.high])
    middle = np.sort(column.middle)
    share = (np.arange(len(middle)) + 0.5) / len(middle)
    at, first = np.unique(middle, return_index=True)
    count = np.diff(np.append(first, len(middle)))
    moved = np.interp(
        ends,
        np.concatenate([[0], at, [1]]),
        np.concatenate([[0], share[first] + (count - 1) / 2 / len(middle), [1]]),
    )
    low, high = np.split(moved, 2)
    return Seen(
        np.where(column.is_range, column.low, low), np.where(column.is_range, column.high, high)
    )


def _read(
    data: Dataset, columns: list[str], limits: dict[str, str | float]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The values, whether each was cut off at its limit, and anything worth saying."""
    frame = data.frame
    for name in columns:
        if not frame[name].dtype.is_numeric():
            raise ValueError(f"{name} is not a number, so it has no order to follow.")
    amounts = frame.select(pl.col(columns).cast(pl.Float64).fill_nan(None))
    known = amounts.select(pl.all_horizontal(pl.all().is_not_null() & pl.all().is_finite()))
    kept = known.to_series().fill_null(False)
    notes = []
    if left_out := int((~kept).sum()):
        notes.append(f"{left_out:,} rows without all {len(columns)} values are left out.")
    if int(kept.sum()) < _FEWEST:
        raise ValueError(
            f"Only {kept.sum():,} rows have every value. At least {_FEWEST} are needed."
        )
    amounts, rows = amounts.filter(kept), frame.filter(kept)
    cut_off = np.zeros((amounts.height, len(columns)), dtype=bool)
    for i, name in enumerate(columns):
        if amounts[name].n_unique() == 1:
            raise ValueError(f"{name} is the same on every row, so nothing can move with it.")
        if name not in limits:
            continue
        given = limits[name]
        limit = rows[given].cast(pl.Float64) if isinstance(given, str) else pl.lit(float(given))
        limit = rows.select(limit=limit)["limit"].fill_nan(None).fill_null(np.inf)
        if len(limit) == 1:
            limit = limit.new_from_index(0, rows.height)
        over = int((amounts[name] > limit).sum())
        if over:
            raise ValueError(
                f"{over:,} values of {name} are above their limit. The limit must be the most that "
                "could be recorded."
            )
        cut_off[:, i] = (amounts[name] >= limit).to_numpy()
        if cut_off[:, i].all():
            raise ValueError(f"Every {name} is at its limit, so none has a known size.")
        if cut_off[:, i].any():
            notes.append(
                f"{cut_off[:, i].sum():,} of {name} reached their limit, so could be more."
            )
    if data.roles.group is not None:
        notes.append(
            f"Rows of one {data.roles.group} count as independent, so the ranges may be too narrow."
        )
    return amounts.to_numpy(), cut_off, notes
