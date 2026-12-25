"""Why a reserve moved since the last valuation, one cause at a time."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from modelling_toolkit.core.settings import announce
from modelling_toolkit.reserving.methods import (
    Development,
    Projection,
    bornhuetter_ferguson,
    chain_ladder,
    develop,
    fill_later,
)
from modelling_toolkit.reserving.provision import (
    discount,
    lay_out_payments,
    payments_ahead,
    years_ahead,
)
from modelling_toolkit.reserving.triangles import MONTHS, latest_diagonal, latest_values

if TYPE_CHECKING:
    from modelling_toolkit.reserving.estimate import Reserves

Yields = float | Sequence[float] | None
_SAME = 1e-6


def reconcile_reserves(
    reserves: Reserves, previous: Reserves, yields: Yields, previous_yields: Yields
) -> pl.DataFrame:
    periods = _check_pair(reserves, previous)
    if (yields is None) != (previous_yields is None):
        raise ValueError("Pass both yields= and previous_yields=, or neither. Use 0 for none.")
    old = len(previous.triangles.origins)
    values, before = (r.triangles.values["paid"] for r in (reserves, previous))
    paid = latest_values(values)[:old].sum() - latest_values(before).sum()
    methods = [m for m in reserves.summary["method"] if m in set(previous.summary["method"])]
    if not methods:
        raise ValueError("The two valuations have no method in common.")

    def value(ahead: np.ndarray, rates: Yields) -> float:
        by_period = ahead.sum(axis=0)
        years = years_ahead(reserves, by_period.size)
        return float(by_period @ discount(0 if rates is None else rates, years))

    rows = []
    for method in methods:
        planned = payments_ahead(previous, method)
        expected, left = float(planned[:, :periods].sum()), planned[:, periods:]
        was, rolled = value(planned, previous_yields), value(left, previous_yields)
        now = payments_ahead(reserves, method)
        ours = value(now[:old], previous_yields)
        experience, basis, both = None, None, ours - rolled
        if method != "bayesian":
            projection = _project_as_before(reserves, previous, method)
            owed = projection.ultimate - latest_values(values)[:old]
            same = value(lay_out_payments(values[:old], projection.values, owed), previous_yields)
            experience, basis, both = same - rolled, ours - same, None
        current = value(now, yields)
        repriced = value(now[:old], yields)
        interest = rolled + expected - was
        rows.append({
            "method": method, "previous": was, "interest": interest,
            "expected_payments": -expected, "experience": experience, "basis": basis,
            "experience_and_basis": both, "discount_rates": repriced - ours,
            "new_periods": current - repriced, "current": current, "actual_payments": paid,
            "shortfall": paid + repriced - was - interest,
        })  # fmt: skip
    schema = {name: pl.String if name == "method" else pl.Float64 for name in rows[0]}
    table = pl.DataFrame(rows, schema=schema)
    announce(_describe(reserves, previous, table, values, before))
    return table


def _check_pair(reserves: Reserves, previous: Reserves) -> int:
    """The number of periods between the two valuations."""
    ours, theirs = reserves.triangles, previous.triangles
    if reserves.basis != "paid" or previous.basis != "paid":
        raise ValueError(
            'Reconciling needs to know when claims are paid, so both must use basis="paid".'
        )
    if ours.period != theirs.period or ours.origins[: len(theirs.origins)] != theirs.origins:
        raise ValueError(
            "Both valuations must start with the same origin periods. These have "
            f"{theirs.origins[0]} to {theirs.origins[-1]}, then {ours.origins[0]} to "
            f"{ours.origins[-1]}. MakeTriangles with as_at=, or triangles.before(1), gives the "
            "earlier triangles from the same data."
        )
    if ours.values["paid"].shape[1] < theirs.values["paid"].shape[1]:
        raise ValueError("The later triangle has fewer ages than the earlier one.")
    periods = latest_diagonal(ours.values["paid"]) - latest_diagonal(theirs.values["paid"])
    if periods < 1:
        raise ValueError("Pass the earlier valuation as previous. It is not earlier than this one.")
    return periods


def _project_as_before(reserves: Reserves, previous: Reserves, method: str) -> Projection:
    """The earlier origins, from what is known now and the assumptions of the last valuation."""
    old = len(previous.triangles.origins)
    values = reserves.triangles.values["paid"][:old]
    more = values.shape[1] - previous.triangles.values["paid"].shape[1]
    if method == "chain_ladder":
        return chain_ladder(values, _lengthen(previous.development, more))
    if method == "bornhuetter_ferguson":
        development = _lengthen(previous.development, more)
        exposure = previous.triangles.exposure
        return bornhuetter_ferguson(values, development, exposure, previous.expected)
    options = previous.options
    growth = (1 + options.inflation) ** (MONTHS[previous.triangles.period] / 12)
    count = develop(previous.triangles.values["count"], options.recent)
    claims = chain_ladder(reserves.triangles.values["count"][:old], _lengthen(count, more)).ultimate
    rows, columns = np.indices(values.shape)
    latest = latest_diagonal(previous.triangles.values["paid"])
    averages = np.append(previous.average_costs, np.zeros(more))
    later = claims[:, None] * averages * growth ** (rows + columns - latest).astype(float)
    ages = values.shape[1] - more
    complete = fill_later(values, later)
    if not more:
        return Projection(complete, complete[:, -1] * options.tail)
    # What was the tail is now the first new age, for the origins that have not reached it.
    later[:, ages] = complete[:, ages - 1] * (options.tail - 1)
    complete = fill_later(values, later)
    return Projection(complete, complete[:, -1])


def _lengthen(development: Development, more: int) -> Development:
    """The same assumptions for a triangle with more ages, the first of which was the tail."""
    if not more:
        return development
    factors = np.concatenate([development.factors, [development.tail], np.ones(more - 1)])
    nothing = np.zeros(more)
    return Development(
        factors,
        np.append(development.variances, nothing),
        np.append(development.weights, nothing),
        1.0,
    )


def _describe(
    reserves: Reserves, previous: Reserves, table: pl.DataFrame, now: np.ndarray, before: np.ndarray
) -> str:
    lines = [
        f"Reserves for {reserves.triangles.name!r}, {reserves.triangles.origins[-1]} against "
        f"{previous.triangles.origins[-1]}"
    ]
    for row in table.iter_rows(named=True):
        gap = row["shortfall"]
        way = "too low" if gap > 0 else "too high"
        lines.append(
            f"  {row['method']}: {row['previous']:,.0f} became {row['current']:,.0f}. The last "
            f"estimate now looks {way} by {abs(gap):,.0f}"
        )
    both = now[: before.shape[0], : before.shape[1]]
    known = ~np.isnan(before)
    if not np.allclose(both[known], before[known], rtol=_SAME, atol=_SAME):
        lines.append(
            "  note: Some past payments have changed since the last valuation. The difference "
            "counts as experience."
        )
    if "bayesian" in table["method"]:
        lines.append(
            "  note: The Bayesian model learns everything again, so its experience and basis "
            "cannot be told apart."
        )
    return "\n".join(lines)
