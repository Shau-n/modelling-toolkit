"""CombineRisks: the total of several risks, and how much of it depends on them moving together."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl
from scipy import stats
from scipy.special import ndtr, ndtri

from modelling_toolkit.core.checks import expect_columns, expect_one_of
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.dependence.fit import Copula
from modelling_toolkit.dependence.margins import as_margin, average_of
from modelling_toolkit.dependence.pairs import written

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

LEVELS = (0.5, 0.75, 0.9, 0.95, 0.99, 0.995)
_FEWEST = 1000
_HALF_95 = 1.96


def CombineRisks(
    parts: Mapping[str, Any],
    together: Copula | float | str | Sequence[Sequence[float]] | np.ndarray = "independent",
    *,
    degrees: float | None = None,
    draws: int = 100_000,
    seed: int | None = None,
) -> Combined:
    """Add risks up, allowing for how far they move together.

    Args:
        parts: a name and a distribution for each risk, as costs, so that large is bad. Each can be
            the result of ``FitSeverity`` or ``EstimateReserves``, simulated amounts,
            ``{"mean": 100, "cv": 0.12}`` for a lognormal, or a distribution from scipy.
        together: "independent", one correlation for every two risks, a table of correlations in the
            order of ``parts``, or the result of ``FitCopula`` on columns with the same names.
            Correlations are those of the normal scores, not of the amounts.
        degrees: with correlations, use a Student t copula with this many degrees of freedom. Fewer
            make the largest losses come together more. Without it, the copula is Gaussian, whose
            largest losses are close to unrelated.
        draws: how many totals to simulate.
        seed: the default is ``settings.seed``.
    """
    if not isinstance(parts, Mapping) or len(parts) < 2:
        raise ValueError('Name two or more risks, such as {"Motor": motor, "Property": property}.')
    if draws < _FEWEST:
        raise ValueError(f"draws must be at least {_FEWEST:,}, not {draws:,}.")
    names, seed = list(parts), settings.seed if seed is None else seed
    shares, words = _shares(names, together, degrees, draws, seed)
    # Every risk takes the same amounts whatever the dependence, so that only their order differs.
    places = (np.arange(draws) + 0.5) / draws
    amounts = np.column_stack([np.sort(as_margin(n, parts[n])(places)) for n in names])
    endless = [name for name in names if np.isinf(average_of(parts[name]))]
    if not np.isfinite(amounts).all():
        raise ValueError("One of the risks has infinite or missing amounts.")
    order = np.argsort(np.argsort(shares, axis=0), axis=0)
    drawn = np.take_along_axis(amounts, order, axis=0)
    rng = np.random.default_rng([seed, 1])
    alone = np.column_stack([rng.permutation(column) for column in amounts.T])
    found = Combined(names, drawn, alone.sum(axis=1), amounts, words, endless)
    announce(repr(found))
    return found


class Combined:
    """The total of several risks.

    * ``table``: the total at each percentile, against independent risks and risks that all move
      together
    * ``percentile()`` and ``tail_mean()``: the total at one level, and the average beyond it
    * ``allocate()``: how much of the worst totals each risk brings
    * ``price()``: the average after giving more weight to bad outcomes
    * ``simulated``: every simulated amount

    ``plot()`` and ``plot_diversification()`` draw it.
    """

    def __init__(
        self, names: list[str], drawn: np.ndarray, unrelated: np.ndarray, ordered: np.ndarray,
        words: str, endless: Sequence[str] = (),
    ) -> None:  # fmt: skip
        self.names, self.words, self._endless = names, words, list(endless)
        self._drawn, self._ordered = drawn, ordered
        self._totals = {
            "assumed": np.sort(drawn.sum(axis=1)),
            "independent": np.sort(unrelated),
            "together": ordered.sum(axis=1),
        }

    @cached_property
    def simulated(self) -> pl.DataFrame:
        """A row for each simulation, with each risk and their ``total``."""
        frame = pl.DataFrame(self._drawn, schema=self.names, orient="row")
        return frame.with_columns(total=pl.Series(self._drawn.sum(axis=1)))

    @property
    def mean(self) -> float:
        """The average total, which does not depend on how the risks move together."""
        return float(self._ordered.mean(axis=0).sum())

    @property
    def table(self) -> pl.DataFrame:
        """The total at each percentile. See ``compare``."""
        return self.compare(LEVELS)

    def compare(self, levels: Sequence[float]) -> pl.DataFrame:
        """The total at each level, such as 0.75 or 0.995.

        ``low`` and ``high`` are a 95% range for the simulation alone. ``independent`` and
        ``together`` are the totals if the risks were unrelated, and if all were bad at once, which
        is the sum of each risk's own percentile. ``saved`` is the diversification benefit: the
        share of that sum's margin above the mean that is not needed.
        """
        rows = []
        for level in levels:
            _check(level)
            total, low, high = _percentile(self._totals["assumed"], level)
            together = _percentile(self._totals["together"], level)[0]
            margin = together - self.mean > 1e-9 * abs(self.mean)
            rows.append({
                "level": float(level), "total": total, "low": low, "high": high,
                "independent": _percentile(self._totals["independent"], level)[0],
                "together": together,
                "saved": (together - total) / (together - self.mean) if margin else None,
            })  # fmt: skip
        return pl.DataFrame(rows)

    def percentile(self, level: float) -> float:
        """The amount that the total stays at or below with this chance.

        For example, 0.995 gives the amount that is passed in 1 year in 200.
        """
        _check(level)
        return _percentile(self._totals["assumed"], level)[0]

    def tail_mean(self, level: float) -> float:
        """The average of the totals beyond a level: the tail value at risk."""
        _check(level)
        return float(self._totals["assumed"][self._first_beyond(level) :].mean())

    def allocate(self, level: float = 0.99) -> pl.DataFrame:
        """Share the average of the worst totals between the risks that cause them.

        ``alone`` is each risk's own average beyond the level. ``within`` is its average in the
        simulations where the total is beyond it, and these add up to ``tail_mean``. ``share`` is
        its part of the whole. ``low`` and ``high`` are a 95% range for the simulation alone.
        """
        _check(level)
        start = self._first_beyond(level)
        worst = self._drawn[np.argsort(self._drawn.sum(axis=1), kind="stable")[start:]]
        within = worst.mean(axis=0)
        error = _HALF_95 * worst.std(axis=0) / np.sqrt(len(worst))
        return pl.DataFrame({
            "risk": self.names, "mean": self._ordered.mean(axis=0),
            "alone": self._ordered[start:].mean(axis=0), "within": within,
            "low": within - error, "high": within + error, "share": within / within.sum(),
        })  # fmt: skip

    def price(self, load: float, way: str = "wang") -> float:
        """The average total after a transform that makes bad outcomes more likely.

        Args:
            load: 0 or more, where 0 gives ``mean``. For "wang", how many standard deviations the
                normal score of each outcome is moved by. For "proportional hazard", the chance of
                passing each amount is raised to the power 1 / (1 + load).
            way: "wang" or "proportional hazard".
        """
        expect_one_of("way", way, ["wang", "proportional hazard"])
        if load < 0:
            raise ValueError("load must be 0 or more. Below 0, bad outcomes would count for less.")
        total = self._totals["assumed"]
        above = 1 - np.arange(len(total) + 1) / len(total)
        with np.errstate(divide="ignore"):
            moved = ndtr(ndtri(above) + load) if way == "wang" else above ** (1 / (1 + load))
        return float((moved[:-1] - moved[1:]) @ total)

    # --- Charts. The options are the same for every chart. See docs/charts.md ---

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """The chance that the total passes each amount, against the two extremes of dependence."""
        from modelling_toolkit.dependence.plot import plot_total

        return plot_total(self, options=options)

    def plot_diversification(
        self, level: float = 0.995, **options: Unpack[ChartOptions]
    ) -> Chart:  # fmt: skip
        """From each risk's own percentile to the total's, and what is saved in between."""
        from modelling_toolkit.dependence.plot import plot_diversification

        _check(level)
        return plot_diversification(self, level, options=options)

    # --- Inside ---

    def _first_beyond(self, level: float) -> int:
        count = len(self._drawn)
        return min(int(np.ceil(level * count)), count - 1)

    def __repr__(self) -> str:
        lines = [
            f"Total of {', '.join(self.names)}, {self.words}",
            f"  mean {_amount(self.mean)}, from {len(self._drawn):,} simulations",
        ]
        for row in self.compare((0.75, 0.995)).iter_rows(named=True):
            line = f"  {100 * row['level']:g}th percentile {_amount(row['total'])}"
            if row["saved"] is not None:
                line += f". Diversification takes {row['saved']:.0%} off the margin above the mean"
            lines.append(line)
        if self._endless:
            lines.append(
                f"  note: The average of {' and '.join(self._endless)} is infinite, so the mean, "
                "tail averages, prices and what diversification saves only reflect how many "
                "totals were simulated. Percentiles are not affected. To use the others, cap the "
                "amounts."
            )
        return "\n".join(lines)


def _amount(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:,.4g}"


def _percentile(ordered: np.ndarray, level: float) -> tuple[float, float, float]:
    """A percentile with its 95% range, from the ranks that it could have had."""
    count = len(ordered)
    away = _HALF_95 * np.sqrt(count * level * (1 - level))
    ranks = np.array([level * count, level * count - away, level * count + away]) - 0.5
    return tuple(np.interp(ranks, np.arange(count), ordered).tolist())


def _check(level: float) -> None:
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, such as 0.995, not {level}.")


# --- How the risks move together ------------------------------------------------------------------


def _shares(
    names: list[str], together: Any, degrees: float | None, draws: int, seed: int
) -> tuple[np.ndarray, str]:
    """A share from 0 to 1 for each risk in each simulation, and a description of the dependence."""
    if isinstance(together, Copula):
        if degrees is not None:
            raise ValueError("degrees is for correlations. This copula has its own.")
        expect_columns(names, together.columns)
        place = [together.columns.index(name) for name in names]
        return together.shares(draws, seed)[
            :, place
        ], f"with the {written(together.family)} copula fitted"
    rng = np.random.default_rng(seed)
    count = len(names)
    if isinstance(together, str):
        expect_one_of("together", together, ["independent"])
        if degrees is not None:
            raise ValueError("degrees needs correlations. Use together=0 for none.")
        return rng.random((draws, count)), "independent of each other"
    if np.ndim(together) == 0:
        table = np.full((count, count), float(together))
        np.fill_diagonal(table, 1)
        words = f"with a correlation of {float(together):g}"
    else:
        rows = together.to_numpy() if isinstance(together, pl.DataFrame) else together
        table, words = np.asarray(rows, dtype=float), "with the correlations given"
    normal = rng.standard_normal((draws, count)) @ _root(table, count).T
    if degrees is None:
        return normal, f"{words} and a Gaussian copula"
    if not degrees > 0:
        raise ValueError(f"degrees must be above 0, not {degrees}.")
    shocks = np.sqrt(stats.chi2(degrees).ppf(rng.random((draws, 1))) / degrees)
    return normal / shocks, f"{words} and a Student t copula with {degrees:g} degrees of freedom"


def _root(table: np.ndarray, count: int) -> np.ndarray:
    if table.shape != (count, count):
        raise ValueError(f"The correlations must be {count} rows by {count}, like the risks.")
    if not np.allclose(table, table.T) or not np.allclose(np.diag(table), 1):
        raise ValueError("Correlations need 1 down the diagonal, and the same above it as below.")
    if np.abs(table - np.eye(count)).max() >= 1:
        raise ValueError("Correlations must be between -1 and 1. Use 0.999 for nearly the same.")
    if np.linalg.eigvalsh(table)[0] < 1e-10:
        close = "\n".join("  " + "  ".join(f"{v:5.2f}" for v in row) for row in _nearest(table))
        raise ValueError(
            "No risks can have these correlations with each other. For example, two that both move "
            f"with a third cannot move against each other. Close ones that work are:\n{close}"
        )
    return np.linalg.cholesky(table)


def _nearest(table: np.ndarray) -> np.ndarray:
    """A valid table near this one, from Higham's alternating projections (2002)."""
    found, change = table.copy(), np.zeros_like(table)
    for _ in range(200):
        before = found - change
        values, vectors = np.linalg.eigh(before)
        valid = (vectors * np.maximum(values, 1e-3)) @ vectors.T
        change = valid - before
        found = valid.copy()
        np.fill_diagonal(found, 1)
    return found
