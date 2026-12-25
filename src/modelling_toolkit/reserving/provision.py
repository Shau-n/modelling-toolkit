"""From a reserve to a provision: discounting, expenses and a margin, and how sensitive it is."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from modelling_toolkit.core.settings import announce
from modelling_toolkit.reserving.triangles import MONTHS, increments, latest_diagonal, latest_values

if TYPE_CHECKING:
    from modelling_toolkit.reserving.estimate import Reserves

# Beyond these, a percentage was probably typed as 4 and not 0.04.
_MOST_YIELD, _MOST_EXPENSES, _MOST_VARIATION = 0.3, 1, 3
_LEAST_SPREAD = 0.5  # standard deviations above the mean, the floor in APRA's GPS 340
_TAIL_CHANGE, _COST_CHANGE, _RATE_CHANGE = 0.01, 0.05, 0.01
_RECENT = 3


def payments_ahead(reserves: Reserves, method: str) -> np.ndarray:
    """What is still to be paid, by origin (rows) and periods from now (columns).

    The tail is put in the period after the oldest age.
    """
    values = reserves.triangles.values[reserves.basis]
    return lay_out_payments(
        values, reserves.projected[method], reserves.by_origin[method].to_numpy()
    )


def lay_out_payments(values: np.ndarray, complete: np.ndarray, owed: np.ndarray) -> np.ndarray:
    """As ``payments_ahead``, from a triangle, the same one completed, and the reserve."""
    known = ~np.isnan(values)
    rows, columns = np.indices(values.shape)
    latest = latest_diagonal(values)
    later = np.where(known, 0, increments(complete))
    ahead = np.zeros((len(values), int((rows + columns).max() - latest) + 2))
    np.add.at(ahead, (rows[~known], (rows + columns - latest - 1)[~known]), later[~known])
    tail = owed - later.sum(axis=1)
    place = np.maximum(np.arange(len(values)) + values.shape[1] - latest - 1, 0)
    np.add.at(ahead, (np.arange(len(values)), place), tail)
    return ahead


def years_ahead(reserves: Reserves, periods: int) -> np.ndarray:
    """Years from now to the middle of each period."""
    return (np.arange(periods) + 0.5) * MONTHS[reserves.triangles.period] / 12


def make_provision(
    reserves: Reserves,
    yields: float | Sequence[float] | None,
    expenses: float,
    level: float,
    variation: float | None,
) -> pl.DataFrame:
    if not 50 <= level < 100:
        raise ValueError("level is a percentage from 50 to under 100, such as 75.")
    if not 0 <= expenses < _MOST_EXPENSES:
        raise ValueError("expenses is a share of claims, such as 0.05 for 5%.")
    if variation is not None and not 0 < variation <= _MOST_VARIATION:
        raise ValueError("variation is a share of the reserve, such as 0.12 for 12%.")
    _check_basis(reserves, yields)
    if variation is None and not reserves.simulated:
        raise ValueError(
            "Nothing was simulated to take a margin from. Pass variation=, your own standard "
            "deviation as a share of the reserve, such as 0.12."
        )
    rows, notes = [], []
    for method in reserves.summary["method"]:
        nominal = reserves.by_origin[method].to_numpy()
        present = nominal
        if yields is not None:
            ahead = payments_ahead(reserves, method)
            present = ahead @ discount(yields, years_ahead(reserves, ahead.shape[1]))
        central = float(present.sum()) * (1 + expenses)
        share = _margin_share(reserves, nominal, present, level, variation)
        rows.append({
            "method": method, "reserve": float(nominal.sum()),
            "discount": float((present - nominal).sum()),
            "expenses": float(present.sum()) * expenses, "central_estimate": central,
            "margin": max(central, 0) * share, "provision": central + max(central, 0) * share,
            "margin_share": share,
        })  # fmt: skip
    if yields is None:
        notes.append("Not discounted. Pass yields= to discount.")
    if not expenses:
        notes.append("Claims handling expenses are left out. Pass expenses=, such as 0.05.")
    if variation is None:
        notes.append(
            "The margin comes from this triangle alone, so it leaves out what the data has not "
            "seen, and the risk that the model is wrong. Pass variation= to use your own view."
        )
    lines = [f"Provision for {reserves.triangles.name!r}, with a margin for {level:g}%"]
    lines += [
        f"  {row['method']}: central estimate {row['central_estimate']:,.0f}, margin "
        f"{row['margin']:,.0f} ({row['margin_share']:.1%}), provision {row['provision']:,.0f}"
        for row in rows
    ]
    announce("\n".join([*lines, *(f"  note: {note}" for note in notes)]))
    return pl.DataFrame(rows)


def _check_basis(reserves: Reserves, yields: float | Sequence[float] | None) -> None:
    if yields is not None and reserves.basis != "paid":
        raise ValueError(
            "Discounting needs to know when claims are paid, so use a paid triangle: "
            'EstimateReserves(..., basis="paid").'
        )


def discount(yields: float | Sequence[float], years: np.ndarray) -> np.ndarray:
    """The value now of 1 paid at each time, from one yield or one for each year ahead."""
    curve = np.atleast_1d(np.asarray(yields, dtype=float))
    if curve.ndim != 1 or not curve.size or not (np.abs(curve) < _MOST_YIELD).all():
        raise ValueError(
            "yields must be a rate such as 0.04 for 4%, or a list with one for each year."
        )
    return (1 + curve[np.minimum(years.astype(int), curve.size - 1)]) ** -years


def _margin_share(
    reserves: Reserves,
    nominal: np.ndarray,
    present: np.ndarray,
    level: float,
    variation: float | None,
) -> float:
    """The margin as a share of the central estimate: enough for the level, or half a deviation."""
    if variation is not None:  # lognormal, as is usual
        spread = math.sqrt(math.log(1 + variation**2))
        enough = math.exp(NormalDist().inv_cdf(level / 100) * spread - spread**2 / 2) - 1
        return max(enough, _LEAST_SPREAD * variation)
    from modelling_toolkit.reserving.estimate import _best_range

    # Each origin's simulations are discounted by as much as its average payment is.
    value = np.divide(present, nominal, out=np.ones_like(present), where=nominal != 0)
    totals = reserves.simulated[_best_range(reserves.simulated)] @ value
    mean = totals.mean()
    if mean <= 0:
        raise ValueError("The simulated reserve is not positive. Pass variation= for a margin.")
    return float(max(np.percentile(totals, level) / mean - 1, _LEAST_SPREAD * totals.std() / mean))


def find_sensitivity(
    reserves: Reserves, yields: float | Sequence[float] | None = None
) -> pl.DataFrame:
    """Each method's reserve after one change at a time."""
    from modelling_toolkit.reserving.estimate import _fit

    _check_basis(reserves, yields)
    options, triangles = reserves.options, reserves.triangles
    values = triangles.values[options.basis]
    settled = latest_values(triangles.values.get("paid", values))
    quick = tuple(method for method in options.methods if method != "bayesian")
    rows = []

    def worth(ahead: np.ndarray, more: float = 0, growth: float = 0) -> float:
        """The value now, with yields higher by ``more`` and payments growing by ``growth``."""
        years = years_ahead(reserves, ahead.shape[1])
        curve = 0 if yields is None else np.asarray(yields, dtype=float) + more
        return float(ahead.sum(axis=0) @ (discount(curve, years) * (1 + growth) ** years))

    def total(complete: np.ndarray, owed: np.ndarray) -> float:
        if yields is None:
            return float(owed.sum())
        return worth(lay_out_payments(values, complete, owed))

    base = {
        method: total(reserves.projected[method], reserves.by_origin[method].to_numpy())
        for method in options.methods
    }

    def add(change: str, method: str, reserve: float) -> None:
        moved = reserve - base[method]
        share = moved / base[method] if base[method] else None
        rows.append({
            "change": change, "method": method, "reserve": reserve, "difference": moved,
            "share": share,
        })  # fmt: skip

    def refit(change: str, methods: Sequence[str], **changes) -> None:
        if not methods:
            return
        fitted = _fit(triangles, replace(options, methods=tuple(methods), **changes))
        for method, projection in fitted.projections.items():
            add(change, method, total(projection.values, projection.ultimate - settled))

    if options.basis == "paid":
        for rate in (_RATE_CHANGE, -_RATE_CHANGE):
            for method in options.methods:
                ahead = payments_ahead(reserves, method)
                way = "faster" if rate > 0 else "slower"
                add(f"future payments grow {abs(rate):.0%} a year {way}", method,
                    worth(ahead, growth=rate))  # fmt: skip
                if yields is not None:
                    way = "higher" if rate > 0 else "lower"
                    add(f"yields {abs(rate):.0%} {way}", method, worth(ahead, more=rate))
    for tail in (options.tail + _TAIL_CHANGE, options.tail - _TAIL_CHANGE):
        if tail <= 0:
            continue
        change = f"tail of {tail:g}, not {options.tail:g}"
        refit(change, quick, tail=tail)
        if "bayesian" in options.methods:  # the tail only scales it, so there is no need to refit
            final = reserves.by_origin["bayesian"].to_numpy() + settled
            owed = final * tail / options.tail - settled
            add(change, "bayesian", total(reserves.projected["bayesian"], owed))
    if options.recent is not None:
        refit(f"all periods, not the latest {options.recent}", quick, recent=None)
    elif len(values) > _RECENT + 1:
        refit(f"only the latest {_RECENT} periods", quick, recent=_RECENT)
    if "bornhuetter_ferguson" in options.methods:
        for change in (_COST_CHANGE, -_COST_CHANGE):
            refit(f"expected cost {change:+.0%}", ["bornhuetter_ferguson"],
                  expected=reserves.expected * (1 + change))  # fmt: skip
    text = "These changes are examples. They are not the most or least that could happen."
    if yields is None:
        text += " Pass yields= to see the effect of the discount rate."
    announce(text)
    return pl.DataFrame(rows)
