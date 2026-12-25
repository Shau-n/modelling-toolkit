"""From a reserve to a provision: discounting, expenses and a margin, and how sensitive it is."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from modelling_toolkit.core.settings import announce
from modelling_toolkit.reserving.triangles import MONTHS, increments, latest_diagonal, latest_values

if TYPE_CHECKING:
    from modelling_toolkit.reserving.estimate import Reserves

_LEAST_SPREAD = 0.5  # standard deviations above the mean, the floor in APRA's GPS 340
_TAIL_CHANGE, _COST_CHANGE, _INFLATION_CHANGE = 0.01, 0.05, 0.01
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
    if not 0 < level < 100:
        raise ValueError("level must be between 0 and 100, such as 75.")
    if expenses < 0 or (variation is not None and variation <= 0):
        raise ValueError("expenses cannot be negative, and variation must be positive.")
    if yields is not None and reserves.basis != "paid":
        raise ValueError(
            "Discounting needs to know when claims are paid, so use a paid triangle: "
            'EstimateReserves(..., basis="paid").'
        )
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


def discount(yields: float | Sequence[float], years: np.ndarray) -> np.ndarray:
    """The value now of 1 paid at each time, from one yield or one for each year ahead."""
    curve = np.atleast_1d(np.asarray(yields, dtype=float))
    if curve.ndim != 1 or not curve.size or not (np.isfinite(curve) & (curve > -1)).all():
        raise ValueError("yields must be a rate such as 0.04, or a list with one for each year.")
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


def find_sensitivity(reserves: Reserves) -> pl.DataFrame:
    """Each method's reserve after one change at a time."""
    from modelling_toolkit.reserving.estimate import _fit

    options, triangles = reserves.options, reserves.triangles
    values = triangles.values[options.basis]
    settled = latest_values(triangles.values.get("paid", values))
    quick = tuple(method for method in options.methods if method != "bayesian")
    base = {method: float(reserves.by_origin[method].sum()) for method in options.methods}
    rows = []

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
            add(change, method, float((projection.ultimate - settled).sum()))

    def inflate(rate: float) -> Callable[[str], float]:
        def reserve(method: str) -> float:
            ahead = payments_ahead(reserves, method)
            return float((ahead @ (1 + rate) ** years_ahead(reserves, ahead.shape[1])).sum())

        return reserve

    if options.basis == "paid":
        for rate in (_INFLATION_CHANGE, -_INFLATION_CHANGE):
            way = "faster" if rate > 0 else "slower"
            for method in options.methods:
                add(f"future payments grow {abs(rate):.0%} a year {way}", method,
                    inflate(rate)(method))  # fmt: skip
    for tail in (options.tail + _TAIL_CHANGE, options.tail - _TAIL_CHANGE):
        if tail <= 0:
            continue
        refit(f"tail of {tail:g}, not {options.tail:g}", quick, tail=tail)
        if "bayesian" in options.methods:  # the tail only scales it, so there is no need to refit
            final = reserves.by_origin["bayesian"].to_numpy() + settled
            scaled = final * tail / options.tail - settled
            add(f"tail of {tail:g}, not {options.tail:g}", "bayesian", float(scaled.sum()))
    if options.recent is not None:
        refit(f"all periods, not the latest {options.recent}", quick, recent=None)
    elif len(values) > _RECENT + 1:
        refit(f"only the latest {_RECENT} periods", quick, recent=_RECENT)
    if "bornhuetter_ferguson" in options.methods:
        for change in (_COST_CHANGE, -_COST_CHANGE):
            refit(f"expected cost {change:+.0%}", ["bornhuetter_ferguson"],
                  expected=reserves.expected * (1 + change))  # fmt: skip
    announce("These changes are examples. They are not the most or least that could happen.")
    return pl.DataFrame(rows)
