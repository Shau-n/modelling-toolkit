"""EstimateReserves: several reserving methods side by side, and how far the answer could move."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.reserving.bootstrap import simulate_reserves
from modelling_toolkit.reserving.methods import (
    Development,
    Projection,
    average_cost,
    bornhuetter_ferguson,
    chain_ladder,
    develop,
    expected_cost,
    mack_errors,
)
from modelling_toolkit.reserving.triangles import (
    MONTHS,
    PLURAL,
    ByOrigin,
    Triangles,
    align,
    increments,
    latest_values,
)

METHODS = ("chain_ladder", "average_cost", "bornhuetter_ferguson")
_LOOK_BACK = 3
_FEWEST = 3  # origin periods


def EstimateReserves(
    triangles: Triangles,
    *,
    basis: str | None = None,
    methods: Sequence[str] | None = None,
    expected: float | ByOrigin | None = None,
    inflation: float = 0.0,
    recent: int | None = None,
    tail: float = 1.0,
    simulations: int = 10_000,
    seed: int | None = None,
) -> Reserves:
    """Estimate what is still to be paid on claims that have already happened.

    Args:
        triangles: from ``MakeTriangles``.
        basis: project "paid" or "incurred" cost. The default is paid if there is a triangle.
        methods: any of these. The default is all that the data allows:

            * "chain_ladder": the past pattern of development continues.
            * "average_cost": the number of claims times their average cost, also known as payments
              per claim incurred. It needs claim numbers.
            * "bornhuetter_ferguson": later development follows the expected cost, not what has
              been paid so far. It needs exposure.
        expected: for Bornhuetter-Ferguson, the expected cost per unit of exposure, such as a loss
            ratio of 0.65, as one number or by origin period. The default is the data's own average
            (the Cape Cod method).
        inflation: for the average cost, the yearly rate of past and future claims inflation.
        recent: average only this many of the latest periods. The default is all of them.
        tail: growth in cost after the oldest age in the triangle, as 1.02 for 2%.
        simulations: how many outcomes to simulate around the chain ladder. Use 0 for none.
        seed: the default is ``settings.seed``.
    """
    basis = basis or next((b for b in ("paid", "incurred") if b in triangles.values), None)
    if basis not in ("paid", "incurred") or basis not in triangles.values:
        raise ValueError(f"There is no {basis or 'paid or incurred'} triangle to project.")
    values = triangles.values[basis]
    if len(values) < _FEWEST or values.shape[1] < 2:
        raise ValueError(f"Reserving needs at least {_FEWEST} origin periods and 2 ages.")
    if recent is not None and recent < 1:
        raise ValueError("recent must be at least 1.")
    if tail <= 0 or inflation <= -1:
        raise ValueError("tail must be positive, and inflation more than -1.")
    methods = _choose_methods(methods, triangles)
    notes = [note for note in triangles.notes if note.startswith("Decision needed")]
    if expected is not None:
        if "bornhuetter_ferguson" not in methods:
            raise ValueError("expected is only used by bornhuetter_ferguson, which needs exposure.")
        given = [expected] * len(values) if isinstance(expected, (int, float)) else expected
        expected = align(given, triangles.origins, "expected")

    options = _Options(basis, methods, expected, inflation, recent, tail)
    fitted = _fit(triangles, options)
    development, to_date = fitted.development, latest_values(values)
    # What is owed is always counted from what has been paid, if that is known.
    settled = latest_values(triangles.values["paid"]) if "paid" in triangles.values else to_date
    owed = {method: p.ultimate - settled for method, p in fitted.projections.items()}

    if "paid" not in triangles.values:
        notes.append(
            "These are on top of case estimates (IBNR), because there is no paid triangle."
        )

    errors, total_error, simulated = None, None, None
    if "chain_ladder" in methods:
        errors, total_error = mack_errors(values, development, fitted.projections["chain_ladder"])
        if nothing := [o for o, v in zip(triangles.origins, to_date, strict=True) if v <= 0]:
            notes.append(
                f"Nothing is {basis} yet for {', '.join(nothing[:5])}, so the chain ladder gives "
                "no reserve there. Use another method for these."
            )
        if simulations:
            rng = np.random.default_rng(settings.seed if seed is None else seed)
            simulated = simulate_reserves(values, development, recent, simulations, rng)
            simulated += to_date - settled
            if (development.factors < 1).any():
                notes.append(
                    "Cost falls at some ages. The simulation is rougher there, because it assumes "
                    "that variation is in proportion to the amount."
                )
    if "bornhuetter_ferguson" in methods and expected is None:
        notes.append(
            f"Expected cost is {fitted.prior[0]:,.4g} per unit of exposure, the average in this "
            "data. Pass expected= to use your own, such as a planned loss ratio."
        )
    last = development.factors[-1]
    if tail == 1 and abs(last - 1) >= 0.005:
        notes.append(
            f"Decision needed: {basis} cost still moves by {last - 1:+.1%} at the oldest age, and "
            "nothing is assumed after it. Pass tail=, such as 1.01, if it goes on."
        )
    elif tail != 1:
        notes.append(f"The standard error and simulation take the tail of {tail:g} as certain.")

    check = _check(triangles, options)
    reserves = Reserves(
        triangles=triangles,
        basis=basis,
        summary=_summarise(check, owed, total_error),
        by_origin=_by_origin(triangles, fitted, to_date, settled, owed, errors, simulated),
        check=check,
        simulated=simulated,
        development=development,
        average_costs=fitted.averages,
        notes=notes,
    )
    announce(repr(reserves))
    return reserves


@dataclass(frozen=True, repr=False)
class Reserves:
    """Reserves by method. They are not discounted, and hold no margin or claims expenses.

    * ``summary``: one row for each method
    * ``by_origin``: one row for each origin period, with frequency and average cost if known
    * ``check``: what each method would have expected in the latest periods, against what happened
    * ``simulated``: simulated chain ladder reserves, by simulation and origin period
    """

    triangles: Triangles
    basis: str
    summary: pl.DataFrame
    by_origin: pl.DataFrame
    check: pl.DataFrame
    simulated: np.ndarray | None
    development: Development
    average_costs: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def factors(self) -> pl.DataFrame:
        """The development factor from each age to the next, and the share developed by each age."""
        development = self.development
        ages = len(development.developed)
        table = pl.DataFrame({
            "age": range(1, ages + 1), "factor": np.append(development.factors, development.tail),
            "developed": development.developed,
        })  # fmt: skip
        if self.average_costs is not None:
            table = table.with_columns(average_cost=pl.Series(self.average_costs))
        return table

    def percentile(self, level: float) -> float:
        """The total that is enough in this share of simulations, such as 75 for 75%."""
        if self.simulated is None:
            raise ValueError("Nothing was simulated. It needs the chain ladder and simulations.")
        return float(np.percentile(self.simulated.sum(axis=1), level))

    def plot(self):
        """Reserves by origin period and the simulated total. Returns the matplotlib figure."""
        from modelling_toolkit.reserving.plot import plot_reserves

        return plot_reserves(self)

    def __repr__(self) -> str:
        rows, origins = self.summary.to_dicts(), self.triangles.origins
        lines = [
            f"Reserves for {self.triangles.name!r}, {origins[0]} to {origins[-1]}, from "
            f"{self.basis} cost"
        ]
        back = self.check["period"].n_unique()
        for row in rows:
            text = f"  {row['method']}: {row['reserve']:,.0f}"
            if row["standard_error"] is not None and row["reserve"]:
                share = row["standard_error"] / abs(row["reserve"])
                text += f", standard error {row['standard_error']:,.0f} ({share:.0%})"
            if row["ae"] is not None:
                text += (
                    f", A/E {row['ae']:.2f} over the last {back} {PLURAL[self.triangles.period]}"
                )
            lines.append(text)
        if self.simulated is not None:
            lines.append(
                f"  Simulated chain ladder: {self.percentile(75):,.0f} is enough 75% of the time, "
                f"and {self.percentile(95):,.0f} is enough 95%"
            )
        lines += [f"  note: {note}" for note in self.notes]
        return "\n".join(lines)


@dataclass(frozen=True)
class _Options:
    basis: str
    methods: tuple[str, ...]
    expected: np.ndarray | None
    inflation: float
    recent: int | None
    tail: float


@dataclass(frozen=True)
class _Fitted:
    development: Development
    projections: dict[str, Projection]
    prior: np.ndarray | None
    claims: np.ndarray | None
    averages: np.ndarray | None


def _choose_methods(methods: Sequence[str] | None, triangles: Triangles) -> tuple[str, ...]:
    lacking = {}
    if "count" not in triangles.values:
        lacking["average_cost"] = "claim numbers: pass count= or claim= to MakeTriangles"
    if triangles.exposure is None:
        lacking["bornhuetter_ferguson"] = "exposure: pass exposure= to MakeTriangles"
    if methods is None:
        return tuple(method for method in METHODS if method not in lacking)
    methods = (methods,) if isinstance(methods, str) else tuple(dict.fromkeys(methods))
    if unknown := [method for method in methods if method not in METHODS]:
        raise ValueError(f"Unknown methods {unknown}. Choose from {', '.join(METHODS)}.")
    for method in methods:
        if method in lacking:
            raise ValueError(f"{method} needs {lacking[method]}.")
    if not methods:
        raise ValueError(f"Choose at least one of {', '.join(METHODS)}.")
    return methods


def _fit(triangles: Triangles, options: _Options) -> _Fitted:
    values = triangles.values[options.basis]
    development = develop(values, options.recent, options.tail)
    projections, prior, claims, averages = {}, None, None, None
    for method in options.methods:
        if method == "chain_ladder":
            projections[method] = chain_ladder(values, development)
        elif method == "average_cost":
            growth = (1 + options.inflation) ** (MONTHS[triangles.period] / 12)
            projections[method], claims, averages = average_cost(
                values, triangles.values["count"], options.recent, options.tail, growth
            )
        else:
            exposure = triangles.exposure
            given = None if options.expected is None else options.expected[: len(values)]
            prior = expected_cost(values, development, exposure, given)
            projections[method] = bornhuetter_ferguson(values, development, exposure, prior)
    if claims is None and "count" in triangles.values:
        count = triangles.values["count"]
        claims = chain_ladder(count, develop(count, options.recent)).ultimate
    return _Fitted(development, projections, prior, claims, averages)


def _by_origin(
    triangles: Triangles,
    fitted: _Fitted,
    to_date: np.ndarray,
    settled: np.ndarray,
    owed: dict[str, np.ndarray],
    errors: np.ndarray | None,
    simulated: np.ndarray | None,
) -> pl.DataFrame:
    values = next(iter(fitted.projections.values())).values
    ages = (~np.isnan(triangles.values[next(iter(triangles.values))])).sum(axis=1)
    columns: dict[str, Any] = {"origin": triangles.origins, "to_date": to_date}
    if settled is not to_date and not np.array_equal(settled, to_date):
        columns["paid"] = settled
    columns["developed"] = fitted.development.developed[np.minimum(ages, values.shape[1]) - 1]
    columns |= owed
    if errors is not None:
        columns["standard_error"] = errors
    if simulated is not None:
        columns["enough_75"] = np.percentile(simulated, 75, axis=0)
    if fitted.claims is not None:
        columns["claims"] = fitted.claims
        if triangles.exposure is not None:
            columns["frequency"] = _divide(fitted.claims, triangles.exposure)
        for method, projection in fitted.projections.items():
            columns[f"cost_per_claim_{method}"] = _divide(projection.ultimate, fitted.claims)
    return pl.DataFrame(columns)


def _divide(top: np.ndarray, bottom: np.ndarray) -> pl.Series:
    ratio = np.divide(top, bottom, out=np.full(top.shape, np.nan), where=bottom > 0)
    return pl.Series(ratio).fill_nan(None)


def _check(triangles: Triangles, options: _Options) -> pl.DataFrame:
    """Fit each method to the data as it stood 1, 2 and 3 periods ago, and compare one period on."""
    rows = []
    actual = increments(triangles.values[options.basis])
    for back in range(1, _LOOK_BACK + 1):
        if len(triangles.origins) - back < _FEWEST:
            break
        past = triangles.before(back)
        if past.values[options.basis].shape[1] < 2 or latest_values(
            past.values[options.basis]
        ).sum() <= 0:  # fmt: skip
            break
        for method, projection in _fit(past, options).projections.items():
            shape = projection.values.shape
            places, ages = np.indices(shape)
            following = places + ages == len(triangles.origins) - back
            rows.append({
                "period": triangles.origins[-back], "method": method,
                "actual": actual[: shape[0], : shape[1]][following].sum(),
                "expected": increments(projection.values)[following].sum(),
            })  # fmt: skip
    schema = {
        "period": pl.String, "method": pl.String, "actual": pl.Float64, "expected": pl.Float64
    }  # fmt: skip
    table = pl.DataFrame(rows, schema=schema)
    return table.with_columns(ae=_safe_ratio()).sort("period", maintain_order=True)


def _safe_ratio() -> pl.Expr:
    return pl.when(pl.col("expected") != 0).then(pl.col("actual") / pl.col("expected"))


def _summarise(
    check: pl.DataFrame, owed: dict[str, np.ndarray], total_error: float | None
) -> pl.DataFrame:
    totals = pl.DataFrame({
        "method": list(owed), "reserve": [float(value.sum()) for value in owed.values()],
        "standard_error": pl.Series(
            [total_error if method == "chain_ladder" else None for method in owed], dtype=pl.Float64
        ),
    })  # fmt: skip
    checked = (
        check.group_by("method").agg(pl.col("actual", "expected").sum())
        .select("method", ae=_safe_ratio())
    )  # fmt: skip
    return totals.join(checked, on="method", how="left", maintain_order="left")
