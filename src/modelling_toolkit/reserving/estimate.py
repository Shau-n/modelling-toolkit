"""EstimateReserves: several reserving methods side by side, and how uncertain each answer is."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.core.checks import did_you_mean
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.reserving.bayes import MOST_PERIODS, Posterior, fit_bayesian
from modelling_toolkit.reserving.bootstrap import simulate_reserves
from modelling_toolkit.reserving.methods import (
    Decay,
    Development,
    Projection,
    average_cost,
    bornhuetter_ferguson,
    chain_ladder,
    develop,
    expected_cost,
    fit_decay,
    mack_errors,
    next_period_range,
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

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

METHODS = ("chain_ladder", "average_cost", "bornhuetter_ferguson", "bayesian")
_LOOK_BACK = 3
_FEWEST = 3  # origin periods
_FEWEST_BAYESIAN = 9  # with fewer, a few extreme simulations pull its average up
_SETTLED = 1.1  # the usual limit for R-hat
DECAY = "exponential decay"
_LARGE_TAIL = 1.1  # growth after the oldest age that needs a second look
_SURE = 0.9  # of a change in speed, to mention it


def EstimateReserves(
    triangles: Triangles,
    *,
    basis: str | None = None,
    methods: Sequence[str] | None = None,
    expected: float | ByOrigin | None = None,
    inflation: float = 0.0,
    recent: int | None = None,
    tail: float | str = 1.0,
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
            * "bayesian": like the chain ladder, but claims may settle faster or slower over time,
              and neighbouring periods may be high or low together. **Use it for the range.** It
              needs 9 to 15 periods, and takes a few seconds.
        expected: for Bornhuetter-Ferguson, the expected cost per unit of exposure, such as a loss
            ratio of 0.65, as one number or by origin period. The default is the data's own average
            (the Cape Cod method).
        inflation: for the average cost, the yearly rate of past and future claims inflation.
        recent: average only this many of the latest periods. The default is all of them. The
            Bayesian model always uses them all.
        tail: growth in cost after the oldest age in the triangle, as 1.02 for 2%. Use
            "exponential decay" to continue the pattern of growth in the triangle until it fades to
            nothing, which suits paid cost.
        simulations: how many outcomes to simulate, for the chain ladder and the Bayesian model. Use
            0 for none, which leaves out the Bayesian model.
        seed: the default is ``settings.seed``.
    """
    if not isinstance(triangles, Triangles):
        raise TypeError(
            f"EstimateReserves takes the result of MakeTriangles, not {type(triangles).__name__}."
        )
    basis = basis or next((b for b in ("paid", "incurred") if b in triangles.values), None)
    if basis not in ("paid", "incurred") or basis not in triangles.values:
        raise ValueError(f"There is no {basis or 'paid or incurred'} triangle to project.")
    values = triangles.values[basis]
    if len(values) < _FEWEST or values.shape[1] < 2:
        raise ValueError(f"Reserving needs at least {_FEWEST} origin periods and 2 ages.")
    if recent is not None and recent < 1:
        raise ValueError("recent must be at least 1.")
    if isinstance(tail, str) and tail != DECAY:
        hint = did_you_mean(tail, [DECAY])
        raise ValueError(f'tail is a number, such as 1.02, or "{DECAY}".{hint}')
    if inflation <= -1 or (not isinstance(tail, str) and tail <= 0):
        raise ValueError("tail must be positive, and inflation more than -1.")
    methods = _choose_methods(methods, triangles, basis, simulations)
    notes = [note for note in triangles.notes if note.startswith("Decision needed")]
    if expected is not None:
        if "bornhuetter_ferguson" not in methods:
            raise ValueError("expected is only used by bornhuetter_ferguson, which needs exposure.")
        given = [expected] * len(values) if isinstance(expected, (int, float)) else expected
        expected = align(given, triangles.origins, "expected")

    decay = None
    if tail == DECAY:
        decay = fit_decay(develop(values, recent).factors)
        if decay is None:
            raise ValueError(
                "Growth does not fade with age in this triangle, so there is no pattern to "
                "continue. Pass tail= as a number, such as 1.02."
            )
        tail = decay.tail
        notes.append(_describe_decay(decay, basis))

    seed = settings.seed if seed is None else seed
    options = _Options(basis, methods, expected, inflation, recent, tail, simulations, seed)
    fitted = _fit(triangles, options)
    development, to_date = fitted.development, latest_values(values)
    # What is owed is always counted from what has been paid, if that is known.
    settled = latest_values(triangles.values["paid"]) if "paid" in triangles.values else to_date
    owed = {method: p.ultimate - settled for method, p in fitted.projections.items()}

    if "paid" not in triangles.values:
        notes.append(
            "These are on top of case estimates (IBNR), because there is no paid triangle."
        )

    errors, total_error, simulated = None, None, {}
    if "chain_ladder" in methods:
        errors, total_error = mack_errors(values, development, fitted.projections["chain_ladder"])
        if nothing := [o for o, v in zip(triangles.origins, to_date, strict=True) if v <= 0]:
            notes.append(
                f"Nothing is {basis} yet for {', '.join(nothing[:5])}, so the chain ladder gives "
                "no reserve there. Use another method for these."
            )
        if simulations:
            rng = np.random.default_rng(seed)
            found = simulate_reserves(values, development, recent, simulations, rng)
            simulated["chain_ladder"] = found + to_date - settled
            if (development.factors < 1).any():
                notes.append(
                    "Cost falls at some ages. The simulation is less accurate there, because it "
                    "assumes that variation is in proportion to the amount."
                )
    if fitted.posterior is not None:
        if recent is not None:
            notes.append(
                f"recent={recent} does not change the Bayesian model, which always uses every "
                "period."
            )
        simulated["bayesian"] = fitted.posterior.ultimate * tail - settled
        if fitted.posterior.mixing > _SETTLED:
            notes.append(
                "The separate runs of the Bayesian simulation do not fully agree (R-hat "
                f"{fitted.posterior.mixing:.2f}), so its range is approximate. Pass "
                "another seed= to see how much it changes."
            )
        if finding := _describe_speed(fitted.posterior):
            notes.append(finding)
    if "bornhuetter_ferguson" in methods and expected is None:
        notes.append(
            f"Expected cost is {fitted.prior[0]:,.4g} per unit of exposure, the average in this "
            "data. Pass expected= to use your own, such as a planned loss ratio."
        )
    if "average_cost" in methods and not inflation:
        notes.append(
            "The average cost allows for no claims inflation. Pass inflation=, such as 0.04, if "
            "costs rise."
        )
    last = development.factors[-1]
    if tail == 1 and abs(last - 1) >= 0.005:
        notes.append(
            f"Decision needed: {basis} cost still moves by {last - 1:+.1%} at the oldest age, and "
            f'nothing is assumed after it. If it goes on, pass tail= as a number, or "{DECAY}".'
        )
    elif tail != 1:
        notes.append(f"The standard error and simulations take the tail of {tail:g} as certain.")

    check = _check(triangles, options)
    reserves = Reserves(
        triangles=triangles,
        basis=basis,
        summary=_summarise(check, owed, total_error, simulated),
        by_origin=_by_origin(triangles, fitted, to_date, settled, owed, errors, simulated),
        check=check,
        simulated=simulated,
        development=development,
        projected={method: p.values for method, p in fitted.projections.items()},
        posterior=fitted.posterior,
        average_costs=fitted.averages,
        notes=notes,
        options=options,
        expected=fitted.prior,
        decay=decay,
    )
    announce(repr(reserves))
    return reserves


@dataclass(frozen=True, repr=False)
class Reserves:
    """Reserves by method. They are not discounted, and hold no margin or claims expenses.

    * ``summary``: one row for each method. ``plot_differences()`` shows where they differ
    * ``by_origin``: one row for each origin period, with frequency and average cost if known.
      ``standard_error`` is Mack's, for the chain ladder. ``enough_75`` is from the Bayesian model,
      or the chain ladder without it
    * ``check``: what each method would have expected in the latest periods, against what happened.
      ``low_95`` to ``high_95`` is where actual cost would be 95% of the time if the chain ladder is
      right. ``plot_past()`` draws it
    * ``simulated``: for "chain_ladder" and "bayesian", reserves by simulation and origin period.
      ``plot_outcomes()`` draws their totals
    * ``factors``: average growth at each age. ``plot_factors()``, ``plot_growth()``,
      ``plot_residuals()`` and ``plot_tail()`` test these

    ``explain()`` puts the results into words, and ``plot()`` and ``plot_development()`` draw them.
    ``provision()`` adds discounting, expenses and a margin, and ``sensitivity()`` changes one
    assumption at a time. ``reconcile()`` says why the reserve moved since the last valuation,
    and ``plot_reconciliation()`` draws it.
    """

    triangles: Triangles
    basis: str
    summary: pl.DataFrame
    by_origin: pl.DataFrame
    check: pl.DataFrame
    simulated: dict[str, np.ndarray]
    development: Development
    projected: dict[str, np.ndarray]  # each completed triangle, before the tail
    average_costs: np.ndarray | None = None
    posterior: Posterior | None = None
    notes: list[str] = field(default_factory=list)
    options: _Options | None = None
    expected: np.ndarray | None = None  # cost per unit of exposure, for Bornhuetter-Ferguson
    decay: Decay | None = None  # the pattern that the tail continues, if it was fitted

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

    def percentile(self, level: float, method: str | None = None) -> float:
        """The total that is enough in this share of simulations, such as 75 for 75%.

        Pass a percentage, not a share. 0.75 is refused, because it would mean 0.75%. ``method`` is
        "bayesian" or "chain_ladder". The default is the Bayesian model if it was fitted.
        """
        if not self.simulated:
            raise ValueError(
                "Nothing was simulated. It needs the chain ladder or the Bayesian model."
            )
        if not 1 <= level <= 99.99:
            hint = f" For {level:.0%}, pass {100 * level:g}." if 0 < level < 1 else ""
            raise ValueError(f"level is a percentage from 1 to 99.99, such as 75.{hint}")
        method = method or _best_range(self.simulated)
        if method not in self.simulated:
            raise ValueError(f"There are no simulations for {method}, only {list(self.simulated)}.")
        return float(np.percentile(self.simulated[method].sum(axis=1), level))

    def provision(
        self,
        *,
        yields: float | Sequence[float] | None = None,
        expenses: float = 0.0,
        level: float = 75,
        variation: float | None = None,
    ) -> pl.DataFrame:
        """Each method's reserve, discounted, with claims handling expenses and a risk margin.

        The margin is the larger of what is enough at ``level`` and half a standard deviation, which
        is the minimum in APRA's GPS 340. It is for one class of business, before reinsurance and
        any diversification benefit (the saving because classes are not all bad at once).

        Args:
            yields: risk-free yields a year, as one rate or a list of zero-coupon rates with one
                for each year ahead. Payments are taken as made in the middle of each period, and
                the tail in the period after the oldest age. The default is not to discount.
            expenses: claims handling expenses as a share of claims, such as 0.05.
            level: how often the provision should be enough, in percent.
            variation: your own standard deviation as a share of the reserve, such as 0.12, to
                allow for risks that the triangle does not show. The total is then taken as
                lognormal. The default is the simulations, as in ``percentile``.
        """
        from modelling_toolkit.reserving.provision import make_provision

        return make_provision(self, yields, expenses, level, variation)

    def sensitivity(self, *, yields: float | Sequence[float] | None = None) -> pl.DataFrame:
        """How each reserve moves when one assumption changes: inflation, tail, average or cost.

        With ``yields``, as in ``provision``, reserves are discounted and yields change too.

        The changes are examples, not limits on what could happen. The Bayesian model is not
        fitted again, so it has no row for a different average.
        """
        from modelling_toolkit.reserving.provision import find_sensitivity

        return find_sensitivity(self, yields)

    def reconcile(
        self,
        previous: Reserves,
        *,
        yields: float | Sequence[float] | None = None,
        previous_yields: float | Sequence[float] | None = None,
    ) -> pl.DataFrame:
        """Why each method's reserve moved since the last valuation. Both must use paid cost.

        ``previous`` plus these columns is ``current``. Expenses and margins are left out.

        * ``interest``: the growth in the discounted reserve because payments are now closer
        * ``expected_payments``: what the last valuation expected to be paid by now
        * ``experience``: the last valuation's assumptions, applied to what is known now
        * ``basis``: this valuation's assumptions instead of those. ``experience_and_basis`` has
          both for the Bayesian model, which cannot separate them
        * ``discount_rates``: the new yields instead of the old
        * ``new_periods``: origin periods that the last valuation did not have

        ``shortfall`` is how far the last estimate now looks too low, or too high if negative. It
        is ``actual_payments`` over those expected, plus experience, basis and discount rates.

        Args:
            previous: the last valuation's reserves. ``EstimateReserves(triangles.before(1))``
                makes them again from today's data, with the options you used then.
            yields, previous_yields: as in ``provision``, for each valuation. The default is not
                to discount. The old yields are taken to apply from the new date.
        """
        from modelling_toolkit.reserving.reconcile import reconcile_reserves

        return reconcile_reserves(self, previous, yields, previous_yields)

    def plot_reconciliation(
        self,
        previous: Reserves,
        method: str | None = None,
        *,
        yields: float | Sequence[float] | None = None,
        previous_yields: float | Sequence[float] | None = None,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """Why one method's reserve moved since the last valuation, step by step.

        The arguments are those of ``reconcile``. The default method is the first in both.
        """
        from modelling_toolkit.reserving.plot import plot_reconciliation

        table = self.reconcile(previous, yields=yields, previous_yields=previous_yields)
        method = method or table["method"][0]
        if method not in table["method"]:
            raise ValueError(
                f"{method} is not in both valuations. Choose from {', '.join(table['method'])}."
            )
        row = table.row(by_predicate=pl.col("method") == method, named=True)
        return plot_reconciliation(self, previous, row, options=options)

    def explain(self) -> str:
        """What each method did, why they differ and what the range means, in words."""
        from modelling_toolkit.reserving.explain import explain_reserves

        return explain_reserves(self)

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """The total reserve with its range, and reserves by origin period.

        ``options`` are the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.reserving.plot import plot_reserves

        return plot_reserves(self, options=options)

    def plot_development(self, method: str | None = None, **options: Unpack[ChartOptions]) -> Chart:
        """Each origin period's cost by age, and how a method completes it.

        Periods whose growth differs from the others by more than chance are highlighted.
        """
        from modelling_toolkit.reserving.plot import plot_development

        method = method or self.summary["method"][0]
        if method not in self.projected:
            raise ValueError(f"{method} was not fitted. Choose from {', '.join(self.projected)}.")
        return plot_development(self, method, options=options)

    def plot_differences(self, method: str | None = None, **options: Unpack[ChartOptions]) -> Chart:
        """How far each method is from ``method``, by origin period.

        The default is the one that ``percentile()`` uses, or the first without simulations.
        """
        from modelling_toolkit.reserving.plot import plot_differences

        if self.summary.height < 2:
            raise ValueError("Only one method was fitted, so there is nothing to compare.")
        method = method or (_best_range(self.simulated) if self.simulated else None)
        method = method or self.summary["method"][0]
        if method not in self.projected:
            raise ValueError(f"{method} was not fitted. Choose from {', '.join(self.projected)}.")
        return plot_differences(self, method, options=options)

    def plot_outcomes(
        self,
        level: float = 75,
        *,
        amount: float | None = None,
        method: str | None = None,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """How likely the reserve is to be enough. Each dot is an equally likely outcome.

        Args:
            level: mark what is enough in this share of simulations, such as 75 for 75%.
            amount: mark this total instead, to see how often it is enough.
            method: as in ``percentile``.
        """
        from modelling_toolkit.reserving.plot import plot_outcomes

        if not 0 < level < 100:
            raise ValueError("level must be between 0 and 100, such as 75.")
        enough = self.percentile(level, method)  # which also checks the method
        method = method or _best_range(self.simulated)
        return plot_outcomes(self, method, enough if amount is None else amount, options=options)

    def plot_growth(self, **options: Unpack[ChartOptions]) -> Chart:
        """The triangle of growth against the average at each age, to find calendar effects."""
        from modelling_toolkit.reserving.plot import plot_growth

        return plot_growth(self, options=options)

    def plot_residuals(self, **options: Unpack[ChartOptions]) -> Chart:
        """Whether growth strays from its average by age, origin, calendar period or size."""
        from modelling_toolkit.reserving.plot import plot_residuals

        return plot_residuals(self, options=options)

    def plot_factors(self, **options: Unpack[ChartOptions]) -> Chart:
        """How much each growth factor varies, and how far the reserve moves with it."""
        from modelling_toolkit.reserving.plot import plot_factors

        return plot_factors(self, options=options)

    def plot_tail(self, **options: Unpack[ChartOptions]) -> Chart:
        """Growth at each age, and what is assumed after the oldest: ``tail="exponential decay"``.

        With another tail, it shows the pattern that this one would continue.
        """
        from modelling_toolkit.reserving.plot import plot_tail

        return plot_tail(self, options=options)

    def plot_past(self, **options: Unpack[ChartOptions]) -> Chart:
        """What each method would have expected in the latest periods, and what happened."""
        from modelling_toolkit.reserving.plot import plot_past

        if self.check.is_empty():
            raise ValueError("There are too few periods to look back on.")
        return plot_past(self, options=options)

    def __repr__(self) -> str:
        rows, origins = self.summary.to_dicts(), self.triangles.origins
        lines = [
            f"Reserves for {self.triangles.name!r}, {origins[0]} to {origins[-1]}, from "
            f"{self.basis} cost"
        ]
        looks = dict(self.check.group_by("method").len().iter_rows())
        for row in rows:
            text = f"  {row['method']}: {row['reserve']:,.0f}"
            if row["standard_error"] is not None and row["reserve"]:
                share = row["standard_error"] / abs(row["reserve"])
                text += f", standard error {row['standard_error']:,.0f} ({share:.0%})"
            if row["ae"] is not None:
                back, period = looks[row["method"]], self.triangles.period
                span = period if back == 1 else f"{back} {PLURAL[period]}"
                text += f", A/E {row['ae']:.2f} over the last {span}"
            lines.append(text)
        if self.simulated:
            source = _best_range(self.simulated)
            lines.append(
                f"  Range ({source}): {self.percentile(75):,.0f} is enough 75% of the time, "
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
    simulations: int
    seed: int


@dataclass(frozen=True)
class _Fitted:
    development: Development
    projections: dict[str, Projection]
    prior: np.ndarray | None
    claims: np.ndarray | None
    averages: np.ndarray | None
    posterior: Posterior | None


def _choose_methods(
    methods: Sequence[str] | None, triangles: Triangles, basis: str, simulations: int
) -> tuple[str, ...]:
    lacking = {}
    if "count" not in triangles.values:
        lacking["average_cost"] = "claim numbers: pass count= or claim= to MakeTriangles"
    if triangles.exposure is None:
        lacking["bornhuetter_ferguson"] = "exposure: pass exposure= to MakeTriangles"
    if (why := _why_not_bayesian(triangles.values[basis])) or not simulations:
        lacking["bayesian"] = why or "simulations, not 0"
    if methods is None:
        return tuple(method for method in METHODS if method not in lacking)
    methods = (methods,) if isinstance(methods, str) else tuple(dict.fromkeys(methods))
    if unknown := [method for method in methods if method not in METHODS]:
        hint = did_you_mean(unknown, METHODS)
        raise ValueError(f"Unknown methods {unknown}.{hint} Choose from {', '.join(METHODS)}.")
    for method in methods:
        if method in lacking:
            raise ValueError(f"{method} needs {lacking[method]}.")
    if not methods:
        raise ValueError(f"Choose at least one of {', '.join(METHODS)}.")
    return methods


def _why_not_bayesian(values: np.ndarray) -> str | None:
    if min(values.shape) < _FEWEST_BAYESIAN or max(values.shape) > MOST_PERIODS:
        return f"{_FEWEST_BAYESIAN} to {MOST_PERIODS} periods, of both origin and development"
    if not (values[~np.isnan(values)] > 0).all():
        return "running totals that are all above 0"
    return None


def _fit(triangles: Triangles, options: _Options) -> _Fitted:
    values = triangles.values[options.basis]
    development = develop(values, options.recent, options.tail)
    projections, prior, claims, averages, posterior = {}, None, None, None, None
    for method in options.methods:
        if method == "chain_ladder":
            projections[method] = chain_ladder(values, development)
        elif method == "average_cost":
            growth = (1 + options.inflation) ** (MONTHS[triangles.period] / 12)
            projections[method], claims, averages = average_cost(
                values, triangles.values["count"], options.recent, options.tail, growth
            )
        elif method == "bayesian":
            if _why_not_bayesian(values):  # when looking back, too little may be left
                continue
            rng = np.random.default_rng(options.seed)
            posterior = fit_bayesian(values, options.simulations, rng)
            ultimate = posterior.average[:, -1] * options.tail
            projections[method] = Projection(posterior.average, ultimate)
        else:
            exposure = triangles.exposure
            given = None if options.expected is None else options.expected[: len(values)]
            prior = expected_cost(values, development, exposure, given)
            projections[method] = bornhuetter_ferguson(values, development, exposure, prior)
    if claims is None and "count" in triangles.values:
        count = triangles.values["count"]
        claims = chain_ladder(count, develop(count, options.recent)).ultimate
    return _Fitted(development, projections, prior, claims, averages, posterior)


def _describe_decay(decay: Decay, basis: str) -> str:
    size = f"{decay.tail - 1:.1%} after the oldest age, from growth that fades by "
    text = f"The tail adds {size}{1 - np.exp(-decay.speed):.0%} with each age."
    if decay.tail > _LARGE_TAIL:
        text = f"Decision needed: {text} That is large. Check it with plot_tail()."
    if basis == "incurred":
        text += " On incurred cost, assuming no tail was closer in tests."
    return text


def _describe_speed(posterior: Posterior) -> str | None:
    faster = float((posterior.speed > 0).mean())
    if max(faster, 1 - faster) < _SURE:
        return None
    way, off = ("faster", "high") if faster > 0.5 else ("slower", "low")
    return (
        f"Cost seems to be developing {way} for recent periods "
        f"({max(faster, 1 - faster):.0%} likely). "
        f"The other methods ignore that, so they may be too {off}."
    )


def _by_origin(
    triangles: Triangles,
    fitted: _Fitted,
    to_date: np.ndarray,
    settled: np.ndarray,
    owed: dict[str, np.ndarray],
    errors: np.ndarray | None,
    simulated: dict[str, np.ndarray],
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
    if simulated:
        columns["enough_75"] = np.percentile(simulated[_best_range(simulated)], 75, axis=0)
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
        fitted = _fit(past, options)
        for method, projection in fitted.projections.items():
            shape = projection.values.shape
            places, ages = np.indices(shape)
            following = places + ages == len(triangles.origins) - back
            reach = None
            if method == "chain_ladder":
                row, age = np.nonzero(following[:, 1:])
                reach = next_period_range(projection.values[row, age], age, fitted.development)
            expected = increments(projection.values)[following].sum()
            rows.append({
                "period": triangles.origins[-back], "method": method,
                "actual": actual[: shape[0], : shape[1]][following].sum(), "expected": expected,
                "low_95": None if reach is None else expected - reach,
                "high_95": None if reach is None else expected + reach,
            })  # fmt: skip
    schema = {
        "period": pl.String, "method": pl.String, "actual": pl.Float64, "expected": pl.Float64,
        "low_95": pl.Float64, "high_95": pl.Float64,
    }  # fmt: skip
    table = pl.DataFrame(rows, schema=schema)
    return table.with_columns(ae=_safe_ratio()).sort("period", maintain_order=True)


def _safe_ratio() -> pl.Expr:
    return pl.when(pl.col("expected") != 0).then(pl.col("actual") / pl.col("expected"))


def _best_range(simulated: dict[str, np.ndarray]) -> str:
    return "bayesian" if "bayesian" in simulated else "chain_ladder"


def _summarise(
    check: pl.DataFrame,
    owed: dict[str, np.ndarray],
    total_error: float | None,
    simulated: dict[str, np.ndarray],
) -> pl.DataFrame:
    totals = {method: draws.sum(axis=1) for method, draws in simulated.items()}
    errors = {method: float(total.std()) for method, total in totals.items()}
    if total_error is not None:
        errors["chain_ladder"] = total_error

    def enough(level: float) -> pl.Series:
        return pl.Series(
            [float(np.percentile(totals[m], level)) if m in totals else None for m in owed],
            dtype=pl.Float64,
        )

    table = pl.DataFrame({
        "method": list(owed), "reserve": [float(value.sum()) for value in owed.values()],
        "standard_error": pl.Series([errors.get(m) for m in owed], dtype=pl.Float64),
        "enough_75": enough(75), "enough_95": enough(95),
    })  # fmt: skip
    checked = (
        check.group_by("method").agg(pl.col("actual", "expected").sum())
        .select("method", ae=_safe_ratio())
    )  # fmt: skip
    return table.join(checked, on="method", how="left", maintain_order="left")
