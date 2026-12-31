"""EstimateRuin: the chance that a book of claims uses up its capital, and how much is needed."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import read_frame, run_stage
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.ruin.methods import (
    Book,
    adjustment,
    capital_for,
    ruin_chance,
    surplus_paths,
)
from modelling_toolkit.severity.checks import RANGE
from modelling_toolkit.severity.fit import Severity

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

CODE = ("core", "severity", "ruin")
LIBRARIES = ("polars", "numpy", "scipy")

CHANCE = 0.005  # 1 in 200, which regulators often ask for over one year
_DRAWS = 100  # versions of the claim size curve behind each range
_MOST_VARIATION = 1.5
_FEW_CLAIMS = 10
_STEPS = 240  # points along each imagined future


def EstimateRuin(
    severity: Severity,
    claims_per_year: float,
    *,
    loading: float | None = None,
    premium: float | None = None,
    years: float | None | Sequence[float | None] = (1, 5),
    variation: float = 0.0,
    limit: float | None = None,
    retention: float | None = None,
    reinsurance_loading: float | None = None,
    check: str = "always",
) -> Ruin:
    """Work out the chance that claims use up the premiums and the capital.

    Pass ``loading`` or ``premium``. Either is after expenses, because only what is left can pay
    claims. With a retention, the cost of reinsurance is then taken off.

    Args:
        severity: the result of ``FitSeverity``, in today's money.
        claims_per_year: how many are expected, counting any below a deductible, as the claim size
            curve does.
        loading: the premium above the expected cost of claims, such as 0.1 for 10%.
        premium: the premium for a year, instead of a loading.
        years: how far to look ahead, as one number or several. None means for ever.
        variation: how much the claim rate goes up and down from year to year, as its standard
            deviation over its average, such as 0.1. It makes a bad year hit every policy at once.
        limit: the most that one claim can cost, such as the largest sum insured.
        retention: the most that is kept of one claim, with the rest passed to a reinsurer.
        reinsurance_loading: what the reinsurer charges above the expected cost of its part.
        check: "always" counts ruin at any moment, and "yearly" only at the end of a year.
    """
    if not isinstance(severity, Severity):
        raise TypeError(
            f"EstimateRuin needs the result of FitSeverity, not {type(severity).__name__}."
        )
    if (loading is None) == (premium is None):
        raise ValueError(
            "Pass loading= or premium=, and not both. A loading of 0.1 is a premium 10% above the "
            "expected cost of claims, after expenses."
        )
    if check not in ("always", "yearly"):
        raise ValueError(f'check must be "always" or "yearly", not {check!r}.')
    for name, value in (("claims_per_year", claims_per_year), ("limit", limit),
                        ("retention", retention), ("premium", premium)):  # fmt: skip
        if value is not None and not 0 < value < np.inf:
            raise ValueError(f"{name} must be above 0, not {value}.")
    if loading is not None and not -1 < loading < np.inf:
        raise ValueError(f"loading must be above -1, not {loading}.")
    if loading is not None and loading >= 2:
        raise ValueError(f"A loading of {loading} is {loading:.0%}. For {loading}%, pass "
                         f"{loading / 100:g}.")  # fmt: skip
    if not 0 <= variation <= _MOST_VARIATION:
        raise ValueError(f"variation must be from 0 to {_MOST_VARIATION}, such as 0.1 for 10%.")
    if retention is not None and reinsurance_loading is None:
        raise ValueError(
            "A retention needs reinsurance_loading=, such as 0.3 if the reinsurer charges 30% "
            "above the expected cost of its part. Reinsurance looks free without it."
        )
    ruin = Ruin(
        severity, float(claims_per_year), loading, premium,
        _horizons(years, variation, check), float(variation), limit, retention,
        reinsurance_loading, check,
    )  # fmt: skip
    announce(f"Estimated: {ruin!r}")
    return ruin


class Ruin:
    """How a book of claims could use up its capital. See ``chance`` and ``capital``.

    Ranges are approximate 95% ranges for the claim size curve. ``allowing_for_fit`` is the average
    over many curves that could also fit the claims. It is usually above ``chance``. Use it to set
    capital. Neither allows for a wrong claim rate, premium or yearly variation.
    """

    def __init__(
        self, severity: Severity, claims_per_year: float, loading: float | None,
        premium: float | None, years: tuple[float | None, ...], variation: float,
        limit: float | None, retention: float | None, reinsurance_loading: float | None,
        check: str,
    ) -> None:  # fmt: skip
        self.severity = severity
        self.claims_per_year = claims_per_year
        self.years = years
        self.variation = variation
        self.limit = limit
        self.retention = retention
        self.reinsurance_loading = reinsurance_loading
        self.check = check
        most = np.inf if limit is None else limit
        gross = claims_per_year * self._limited(severity._curve, [most])[0, 0]
        if np.isinf(gross):
            raise ValueError(
                "The average claim is infinite, so no premium is enough. Pass limit=, the most "
                "that one claim can cost."
            )
        if premium is None:
            premium = gross * (1 + loading)
        kept = most if retention is None else min(retention, most)
        self.claims_cost: float = claims_per_year * self._limited(severity._curve, [kept])[0, 0]
        self.reinsurance_cost: float = (gross - self.claims_cost) * (1 + (reinsurance_loading or 0))
        self.gross_premium: float = float(premium)
        self.premium: float = self.gross_premium - self.reinsurance_cost
        self._kept = kept
        if self.premium <= 0:
            raise ValueError(
                f"Reinsurance above {retention:,.0f} costs {self.reinsurance_cost:,.0f} a year, "
                f"which is all of the premium of {premium:,.0f}. Raise the retention."
            )

    @property
    def loading(self) -> float:
        """The premium kept above the expected cost of the claims kept, as a share of that cost."""
        return self.premium / self.claims_cost - 1

    @property
    def expected_profit(self) -> float:
        """What is left of a year's premium on average, before investment income."""
        return self.premium - self.claims_cost

    # --- Answers ---

    def chance(
        self, capital: float | Sequence[float], years: float | None | str = "all"
    ) -> pl.DataFrame:
        """The chance of ruin for each capital, within each number of years."""
        amounts = np.atleast_1d(np.asarray(capital, dtype=float))
        if len(amounts) == 0 or not np.isfinite(amounts).all() or amounts.min() < 0:
            raise ValueError("Capital must be 0 or more.")
        horizons = self._chosen(years)
        return self._reuse(
            "ruin_chance", [amounts.tolist(), horizons],
            lambda: pl.concat([self._chances(amounts, horizon) for horizon in horizons]),
        )  # fmt: skip

    def capital(
        self, chance: float | Sequence[float] = CHANCE, years: float | None | str = "all"
    ) -> pl.DataFrame:
        """The capital that keeps the chance of ruin down to ``chance``, such as 0.005."""
        horizons = self._chosen(years)
        targets = np.atleast_1d(np.asarray(chance, dtype=float)).tolist()
        for target in targets:
            if not 0 < target < 1:
                hint = f" For {target:g}%, pass {target / 100:g}." if 1 <= target < 100 else ""
                raise ValueError(f"chance must be between 0 and 1, such as 0.005.{hint}")

        def compute() -> pl.DataFrame:
            names = ("years", "chance", "capital", "low", "high", "allowing_for_fit")
            rows = [
                {"years": horizon, "chance": target} | self._needed(target, horizon)
                for horizon in horizons for target in targets
            ]  # fmt: skip
            return pl.DataFrame(rows, schema=dict.fromkeys(names, pl.Float64))

        return self._reuse("ruin_capital", [targets, horizons], compute)

    def compare_retentions(
        self,
        retentions: Sequence[float | None],
        *,
        reinsurance_loading: float | None = None,
        chance: float = CHANCE,
        years: float | None | str = "first",
    ) -> pl.DataFrame:
        """The capital needed and the profit left for each retention. None means no reinsurance.

        ``capital`` is empty where reinsurance would take the whole premium.
        """
        loading = self.reinsurance_loading if reinsurance_loading is None else reinsurance_loading
        if loading is None:
            raise ValueError(
                "Pass reinsurance_loading=, such as 0.3 if the reinsurer charges 30% above the "
                "expected cost of its part."
            )
        horizon = self.years[0] if years == "first" else self._chosen(years)[0]
        rows = []
        for retention in retentions:
            if retention is not None and not 0 < retention < np.inf:
                raise ValueError(f"A retention must be above 0, or None, not {retention}.")
            row: dict[str, Any] = {"retention": retention}
            try:
                other = Ruin(
                    self.severity, self.claims_per_year, None, self.gross_premium, (horizon,),
                    self.variation, self.limit, retention, loading, self.check,
                )  # fmt: skip
            except ValueError:  # reinsurance would take the whole premium
                rows.append(row)
                continue
            needed = other.capital(chance).drop("years", "chance").row(0, named=True)
            rows.append(row | {
                "reinsurance_cost": other.reinsurance_cost,
                "expected_profit": other.expected_profit, **needed,
            })  # fmt: skip
        names = ("retention", "reinsurance_cost", "expected_profit", "capital", "low", "high",
                 "allowing_for_fit")  # fmt: skip
        return pl.DataFrame(rows, schema=dict.fromkeys(names, pl.Float64))

    def adjustment_coefficient(self) -> float:
        """Lundberg's coefficient R. The chance of ruin is always below ``exp(-R * capital)``.

        It needs a retention or a limit, because most claim size curves allow such large claims that
        no coefficient exists. ``chance`` is more exact, so use this only to compare with other
        work.
        """
        if np.isinf(self._kept):
            raise ValueError(
                "There is no adjustment coefficient when a claim has no limit and a heavy tail. "
                "Pass retention= or limit=, or use chance(), which does not need one."
            )
        if self.variation:
            raise ValueError(
                "The adjustment coefficient assumes a steady claim rate. Use variation=0."
            )
        return adjustment(self._book)

    # --- Charts. The options are the same for every chart. See docs/charts.md ---

    def plot(self, up_to: float | None = None, **options: Unpack[ChartOptions]) -> Chart:
        """The chance of ruin for each amount of capital, with a line for each horizon."""
        from modelling_toolkit.ruin.plot import plot_ruin

        if up_to is None:
            up_to = max(1.25 * self._shown_capital, 1e-9)
        elif not 0 < up_to < np.inf:
            raise ValueError(f"up_to must be above 0, not {up_to}.")
        return plot_ruin(self, self.chance(np.linspace(0, up_to, 61)), options=options)

    def plot_paths(
        self,
        capital: float | None = None,
        years: float | str = "last",
        paths: int = 100,
        seed: int | None = None,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """Draw simulated futures, with those that end in ruin highlighted.

        The default capital is what a 1 in 200 chance needs. The title gives the exact chance, as
        100 futures are too few to show a small one.
        """
        from modelling_toolkit.ruin.plot import plot_paths

        finite = [horizon for horizon in self.years if horizon is not None]
        horizon = finite[-1] if years == "last" and finite else years
        if not isinstance(horizon, (int, float)) or horizon <= 0:
            raise ValueError("Pass years=, such as 5.")
        horizon = _horizons(horizon, self.variation, self.check)[0]
        if not 2 <= paths <= 1000:
            raise ValueError(f"paths must be from 2 to 1000, not {paths}.")
        if capital is None:
            capital, exact = capital_for(self._book, CHANCE, horizon, self._yearly)[1], CHANCE
        elif not 0 <= capital < np.inf:
            raise ValueError(f"Capital must be 0 or more, not {capital}.")
        else:
            exact = ruin_chance(self._book, np.array([capital]), horizon, self._yearly)[0, 0]
        rng = np.random.default_rng(settings.seed if seed is None else seed)
        steps = round(horizon) if self._yearly else _STEPS
        times, surplus = surplus_paths(self._book, capital, horizon, paths, steps, rng)
        return plot_paths(self, times * horizon, surplus, float(exact), options=options)

    def plot_retentions(
        self,
        retentions: Sequence[float | None],
        *,
        reinsurance_loading: float | None = None,
        chance: float = CHANCE,
        years: float | None | str = "first",
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """What each retention saves in capital and costs in profit: ``compare_retentions``."""
        from modelling_toolkit.ruin.plot import plot_retentions

        table = self.compare_retentions(
            retentions, reinsurance_loading=reinsurance_loading, chance=chance, years=years
        )
        horizon = self.years[0] if years == "first" else self._chosen(years)[0]
        return plot_retentions(self, table, chance, horizon, options=options)

    # --- Behind the answers ---

    def _limited(self, curve: Any, amounts: Any) -> np.ndarray:
        size = self.severity._size
        return curve.limited_mean(np.asarray(amounts, dtype=float) / size) * size

    def _book_of(self, curves: Sequence[Any]) -> Book:
        size = self.severity._size

        def share_above(amounts: np.ndarray) -> np.ndarray:
            return np.vstack([curve.share_above(amounts / size) for curve in curves])

        mean = np.concatenate([self._limited(curve, [self._kept])[:, 0] for curve in curves])
        return Book(
            share_above, mean, self._kept, self.claims_per_year, self.premium, self.variation
        )

    @cached_property
    def _book(self) -> Book:
        return self._book_of([self.severity._curve])

    @cached_property
    def _versions(self) -> Book:
        """The best curve, then draws of what it could have been."""
        draws = self.severity._draws
        some = type(draws)(draws.curve, draws.start, draws.values[:: len(draws.values) // _DRAWS])
        return self._book_of([self.severity._curve, some])

    @property
    def _yearly(self) -> bool:
        return self.check == "yearly"

    def _chosen(self, years: float | None | str) -> tuple[float | None, ...]:
        return self.years if years == "all" else _horizons(years, self.variation, self.check)

    def _reuse(
        self, stage: str, asked: list[Any], compute: Callable[[], pl.DataFrame]
    ) -> pl.DataFrame:
        """A table from the cache, or worked out and kept."""
        inputs = [
            *self.severity._starts[0], self.claims_per_year, self.premium, self.variation,
            self._kept, self.check, *asked,
        ]  # fmt: skip
        artefact = run_stage(stage, inputs, lambda: (compute(), {}), code=CODE, libraries=LIBRARIES)
        return artefact.frame if artefact.frame is not None else read_frame(artefact.path)

    def _chances(self, amounts: np.ndarray, years: float | None) -> pl.DataFrame:
        best = ruin_chance(self._book, amounts, years, self._yearly)[0]
        rough = ruin_chance(self._versions, amounts, years, self._yearly, fine=False)
        # The versions are worked out on a coarse grid, so they only say how far off best is.
        spread = np.minimum(best * rough / rough[0], 1)
        low, high = np.quantile(spread, RANGE, axis=0)
        return pl.DataFrame({
            "years": pl.Series([years] * len(amounts), dtype=pl.Float64), "capital": amounts,
            "chance": best, "low": np.minimum(low, best), "high": np.maximum(high, best),
            "allowing_for_fit": spread[1:].mean(axis=0),
        })  # fmt: skip

    def _needed(self, chance: float, years: float | None) -> dict[str, float]:
        best = capital_for(self._book, chance, years, self._yearly)[1]
        rough, average = capital_for(self._versions, chance, years, self._yearly, near=best)
        scale = best / rough[0] if 0 < rough[0] < np.inf else 1.0
        low, high = np.quantile(rough, RANGE, method="nearest") * scale
        return {
            "capital": best, "low": min(low, best), "high": max(high, best),
            "allowing_for_fit": average * scale,
        }  # fmt: skip

    @cached_property
    def _main(self) -> list[dict[str, float | None]]:
        """The capital for 1 in 200 within each horizon."""
        return self.capital().rows(named=True)

    @property
    def _shown_capital(self) -> float:
        """The largest of those that can be reached, for the charts."""
        found = [row["capital"] for row in self._main if np.isfinite(row["capital"])]
        return max(found, default=self.premium)

    def _notes(self) -> list[str]:
        notes = []
        if self.premium <= self.claims_cost:
            notes.append("The premium is not above the expected claims, so ruin is only a matter "
                         "of time.")  # fmt: skip
        if self.variation == 0:
            notes.append(
                "Claims are taken as independent. If a bad year hits many policies at once, pass "
                "variation=, such as 0.1."
            )
        row = self._main[0]
        capital, horizon = row["capital"], row["years"]
        if horizon is not None and 0 < capital < self._kept:
            above = self.severity.share_above(capital)
            seen = self.severity._claims_above(capital)
            each_year = self.claims_per_year * above
            if each_year * horizon > CHANCE / 2:
                notes.append(
                    f"One claim could use up all of the capital {_within(horizon)}. Claims above "
                    f"{_money(capital)} should come once in {_money(1 / each_year)} years, and "
                    f"{seen:,} in the data {'was' if seen == 1 else 'were'} that large."
                    + (
                        " The answer depends mostly on the shape of the tail."
                        if seen < _FEW_CLAIMS
                        else ""
                    )
                )
        return notes

    def __repr__(self) -> str:
        meta = self.severity.meta
        lines = [
            f"Ruin from {meta['target']} in {meta['name']!r}, {self.claims_per_year:,.4g} claims a "
            "year",
            f"  a year: premium {_money(self.premium)}, claims {_money(self.claims_cost)}, so a "
            f"loading of {self.loading:.1%}",
        ]
        if self.retention is not None:
            lines.append(
                f"  reinsurance above {_money(self.retention)} costs "
                f"{_money(self.reinsurance_cost)} a year"
            )
        lines.append(
            f"  capital for a 1 in {1 / CHANCE:.0f} chance of ruin"
            f"{', checked at the end of each year' if self._yearly else ''}:"
        )
        for row in self._main:
            lines.append(
                f"    {_within(row['years'])}: {_money(row['capital'])} ({_money(row['low'])} to "
                f"{_money(row['high'])}), or {_money(row['allowing_for_fit'])} allowing for doubt "
                "about the claim sizes"
            )
        lines += [f"  note: {note}" for note in self._notes()]
        return "\n".join(lines)


def _horizons(years: Any, variation: float, check: str) -> tuple[float | None, ...]:
    listed = years if isinstance(years, (list, tuple, np.ndarray)) else [years]
    found = tuple(None if year is None else float(year) for year in listed)
    if not found:
        raise ValueError("years needs at least one number, or None for ever.")
    split = variation > 0 or check == "yearly"
    for year in found:
        if year is None and split:
            raise ValueError(
                "Ruin for ever is only worked out for a steady claim rate that is checked "
                "always. Pass a number of years, such as years=10."
            )
        if year is not None and not 0 < year <= 100:
            raise ValueError(f"years must be above 0 and at most 100, not {year:g}.")
        if year is not None and split and year != round(year):
            raise ValueError(
                f"With variation= or yearly checks, years must be whole numbers, not {year:g}."
            )
    return found


def _within(years: float | None) -> str:
    if years is None:
        return "ever"
    return f"within {years:g} year{'' if years == 1 else 's'}"


def _money(amount: float) -> str:
    if np.isinf(amount):
        return "no amount is enough"
    return f"{amount:,.0f}" if amount >= 100 or amount == 0 else f"{amount:,.3g}"
