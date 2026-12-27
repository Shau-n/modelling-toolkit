"""FitSeverity: how large claims are and could be, and what limits and deductibles do."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.core.cache import read_frame, run_stage
from modelling_toolkit.core.checks import did_you_mean, expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.severity.checks import RANGE, compare_amounts, compare_starts
from modelling_toolkit.severity.curves import CURVES, SeverityCurve
from modelling_toolkit.severity.estimate import (
    FEWEST_FOR_TAIL,
    FEWEST_IN_TAIL,
    Claims,
    draw_body,
    draw_tail,
    fit_body,
    fit_tail,
    tail_start,
)

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

CODE = ("core", "severity")
LIBRARIES = ("polars", "numpy", "scipy")

_DRAWS = 1000
_FEWEST_AT_RISK = 30
_MANY_AT_TOP = 5  # claims at the very largest amount, which seldom repeats without a limit


def FitSeverity(
    claims: Dataset,
    *,
    limit: str | float | None = None,
    deductible: str | float | None = None,
    curve: str = "auto",
    large_from: float | str | None = "auto",
    seed: int | None = None,
    force: bool = False,
) -> Severity:
    """Fit a curve to claim sizes, with a separate tail for large claims.

    Each row must be one claim, and the target its full loss, before the deductible is taken off.

    Args:
        claims: the result of ``LoadData``, or a training set, with the claim amount as target.
        limit: the most that could be recorded for a claim, as a column or one number. A claim at
            its limit is taken to be at least that large. Leave it empty for a claim with no limit.
        deductible: a column or one number. Losses below it are taken to be missing from the data.
        curve: "lognormal", "gamma", "weibull", "pareto" or "burr". By default, the best by AIC.
        large_from: where the tail starts. By default, it holds the largest 5% of claims, but at
            least 30. Use None for one curve throughout.
        seed: the default is ``settings.seed``. It only affects the ranges.
        force: ignore the cache.
    """
    expect_dataset(claims, "FitSeverity")
    if claims.roles.target is None:
        raise ValueError("The data has no target. Pass target= to LoadData.")
    if claims.stage in ("test", "holdout"):
        raise ValueError(f"This is the {claims.stage} set. Fit claim sizes on the training set.")
    if curve != "auto" and curve not in CURVES:
        hint = did_you_mean(curve, CURVES)
        raise ValueError(f"There is no {curve!r} curve.{hint} Choose from: {', '.join(CURVES)}.")
    if isinstance(large_from, str) and large_from != "auto":
        raise ValueError('large_from is an amount, "auto", or None for one curve throughout.')
    for name, value in (("limit", limit), ("deductible", deductible)):
        if isinstance(value, str) and value not in claims.columns:
            hint = did_you_mean(value, claims.columns)
            raise ValueError(f"The data has no {value!r} column to use as the {name}.{hint}")
    seed = settings.seed if seed is None else seed

    def compute() -> tuple[pl.DataFrame, dict[str, Any], bytes]:
        return _fit(claims, limit, deductible, curve, large_from, seed)

    inputs = [claims.fingerprint, limit, deductible, curve, large_from, seed]
    artefact = run_stage("severity", inputs, compute, code=CODE, libraries=LIBRARIES, force=force)
    observed = artefact.frame if artefact.frame is not None else read_frame(artefact.path)

    def compare() -> tuple[pl.DataFrame, dict[str, Any]]:
        return _compare_starts(claims, limit, deductible, artefact.meta, seed), {}

    severity = Severity(observed, artefact.meta, artefact.blob, (inputs, compare))
    announce(f"{'Reloaded from cache' if artefact.hit else 'Fitted'}: {severity!r}")
    return severity


class Severity:
    """The size of a claim: a curve for ordinary claims, and a generalised Pareto for large ones.

    ``curves`` compares the curves that were tried. ``observed`` has the claims themselves: the
    share larger than each amount, allowing for limits and deductibles, and the number.
    ``claims_behind`` is how many claims of known size would give a share as sure as this one.

    Ranges are approximate 95% ranges for the fit. They do not cover a change in future claims, such
    as inflation, or a kind of large claim that has not happened yet.
    """

    def __init__(
        self, observed: pl.DataFrame, meta: dict[str, Any], draws: bytes,
        starts: tuple[list[Any], Callable[[], tuple[pl.DataFrame, dict[str, Any]]]],
    ) -> None:  # fmt: skip
        self.observed = observed
        self.meta = meta
        self._starts = starts
        self._size = meta["size"]
        start = np.inf if meta["large_from"] is None else meta["large_from"] / self._size
        best = np.array([meta["best"]])
        self._curve = SeverityCurve(meta["curve"], start, best)
        values = np.frombuffer(draws, dtype=float).reshape(-1, best.shape[1])
        self._draws = SeverityCurve(meta["curve"], start, values)

    @property
    def curves(self) -> pl.DataFrame:
        """The curves tried for ordinary claims, best first, and how far behind each is."""
        return pl.DataFrame(self.meta["curves"], schema={"curve": pl.String, "aic_gap": pl.Float64})

    def share_above(self, amount: float) -> float:
        """The share of claims larger than an amount."""
        return float(self._curve.share_above([amount / self._size])[0, 0])

    def quantile(self, level: float) -> float:
        """The amount that a share ``level`` of claims are below, such as 0.995."""
        if not 0 < level < 1:
            hint = f" For {level:g}%, pass {level / 100:g}." if 1 < level < 100 else ""
            raise ValueError(f"level must be between 0 and 1.{hint}")
        return float(self._curve.quantile([level])[0, 0] * self._size)

    def quantiles(self, levels: Sequence[float] | np.ndarray) -> np.ndarray:
        """``quantile`` for many levels at once, such as random numbers to simulate claims from."""
        return self._curve.quantile(np.asarray(levels, dtype=float))[0] * self._size

    def limited_mean(self, limit: float | None = None) -> float:
        """The average claim when each is cut off at ``limit``, or without a limit."""
        amount = np.inf if limit is None else limit / self._size
        return float(self._curve.limited_mean([amount])[0, 0] * self._size)

    def large_claims(self, one_in: Sequence[float] = (20, 100, 200, 1000, 10_000)) -> pl.DataFrame:
        """The amount that one claim in 20, 100 and so on is larger than, with its range.

        ``claims_above`` is how many claims in the data are larger. With fewer than about 10, the
        amount rests on the shape of the tail more than on claims of that size.
        """
        if min(one_in) <= 1:
            raise ValueError("one_in must be more than 1.")
        levels = 1 - 1 / np.array(one_in, dtype=float)
        amounts = self._curve.quantile(levels)[0] * self._size
        low, high = np.quantile(self._draws.quantile(levels), RANGE, axis=0) * self._size
        return pl.DataFrame({
            "one_in": pl.Series(one_in, dtype=pl.Float64), "amount": amounts, "low": low,
            "high": high, "claims_above": [self._claims_above(amount) for amount in amounts],
        })  # fmt: skip

    def factors(
        self,
        limits: Sequence[float | None],
        deductibles: Sequence[float] = (0,),
        *,
        base_limit: float | None | str = "first",
        base_deductible: float | str = "first",
    ) -> pl.DataFrame:
        """Rating factors for each limit and deductible, against a base of the first of each.

        The insurer pays the part of a loss above the deductible, up to the limit. ``mean_payment``
        is the average over all losses, including those too small to be paid, so apply a factor to
        the cost and not to a claim frequency that has already fallen. None means unlimited.

        ``claims_above`` counts claims in the data above the deductible plus the limit.
        """
        base = (
            deductibles[0] if base_deductible == "first" else base_deductible,
            limits[0] if base_limit == "first" else base_limit,
        )
        pairs = [(deductible, limit) for deductible in deductibles for limit in limits]
        if any(d < 0 or (top is not None and top <= 0) for d, top in [*pairs, base]):
            raise ValueError("Limits must be above 0, and deductibles 0 or more.")
        tops = [np.inf if limit is None else d + limit for d, limit in [*pairs, base]]
        bottoms = [d for d, _ in [*pairs, base]]

        def payments(curve: SeverityCurve) -> np.ndarray:
            area = curve.limited_mean(np.array([*tops, *bottoms]) / self._size) * self._size
            return area[:, : len(tops)] - area[:, len(tops) :]

        best, draws = payments(self._curve), payments(self._draws)
        if np.isinf(best[0, -1]):
            raise ValueError("The average claim is infinite, so the base needs a limit.")
        with np.errstate(invalid="ignore"):
            factor = (best / best[:, [-1]])[0, :-1]
            spread = (draws / draws[:, [-1]])[:, :-1]
        # With an infinite mean, unlimited cover has no finite price, whatever it is compared with.
        low, high = np.quantile(np.nan_to_num(spread, nan=np.inf), RANGE, axis=0, method="nearest")
        return pl.DataFrame(
            {
                "deductible": [float(d) for d, _ in pairs], "limit": [limit for _, limit in pairs],
                "mean_payment": best[0, :-1], "factor": factor, "low": low, "high": high,
                "claims_above": [self._claims_above(top) for top in tops[:-1]],
            },
            schema_overrides={"limit": pl.Float64},
        )  # fmt: skip

    def compare_amounts(self, points: int = 60) -> pl.DataFrame:
        """Claims beside the amount that the curve gives for the same share of claims.

        ``low`` and ``high`` are where the actual amount would fall 95% of the time if the curve
        was right. The smallest 1% of claims are left out.
        """
        if points < 2:
            raise ValueError("points must be 2 or more.")
        first = self.meta["share_at_first"]
        return compare_amounts(self.observed, first, self._curve, self._size, points)

    def compare_large_from(self) -> pl.DataFrame:
        """The shape of the tail for each amount that ``large_from`` could be, with its range.

        ``chosen`` marks the one in use. For higher ones, ``change`` is how much the shape differs
        from it, with a range that allows for the claims they share. It is worked out from the
        claims alone, without the lean towards a typical shape that every fit here has.
        """
        inputs, compute = self._starts
        artefact = run_stage("severity_starts", inputs, compute, code=CODE, libraries=LIBRARIES)
        table = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
        if not self._curve.has_tail:
            return table
        # The range of the tail in use is the one that this result reports everywhere else.
        low, high = np.quantile(self._draws.values[:, -2], RANGE)
        return table.with_columns(
            pl.when("chosen").then(value).otherwise(name).alias(name)
            for name, value in (("low", low), ("high", high))
        )

    # --- Charts. The options are those of every chart: see docs/charts.md ---

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """How often a claim is above each amount, fitted and observed."""
        from modelling_toolkit.severity.plot import plot_severity

        return plot_severity(self, options=options)

    def plot_fit(self, **options: Unpack[ChartOptions]) -> Chart:
        """Whether the curve fits: ``compare_amounts``, with the range to expect."""
        from modelling_toolkit.severity.plot import plot_fit

        return plot_fit(self.compare_amounts(), self.meta, options=options)

    def plot_factors(
        self,
        limits: Sequence[float | None],
        deductibles: Sequence[float] = (0,),
        *,
        base_limit: float | None | str = "first",
        base_deductible: float | str = "first",
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """What a higher limit costs: ``factors``, with a line for each deductible."""
        from modelling_toolkit.severity.plot import plot_factors

        table = self.factors(
            limits, deductibles, base_limit=base_limit, base_deductible=base_deductible
        )
        base = (
            float(deductibles[0] if base_deductible == "first" else base_deductible),
            limits[0] if base_limit == "first" else base_limit,
        )
        return plot_factors(table, self.meta, base, options=options)

    def plot_large_from(self, **options: Unpack[ChartOptions]) -> Chart:
        """Where large claims should start: ``compare_large_from``. It fits about 15 tails."""
        from modelling_toolkit.severity.plot import plot_large_from

        return plot_large_from(self.compare_large_from(), self.meta, options=options)

    def range_above(self, amounts: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """The range for ``share_above`` at each amount, as low and high."""
        found = self._draws.share_above(np.array(amounts) / self._size)
        low, high = np.quantile(found, RANGE, axis=0)
        return low, high

    def _claims_above(self, amount: float) -> int:
        larger = self.observed.filter(pl.col("amount") <= amount)
        return int(larger["claims_above"][-1]) if larger.height else self.meta["n_claims"]

    @cached_property
    def _worst_gap(self) -> tuple[float, float, float]:
        """Where the curve is furthest from the claims: the amount, and the two shares above it."""
        seen = self.observed.drop_nulls("share_above")
        fitted = self._curve.share_above(seen["amount"].to_numpy() / self._size)[0]
        actual = seen["share_above"].to_numpy()
        worst = int(np.argmax(np.abs(fitted - actual)))
        return seen["amount"][worst], float(actual[worst]), float(fitted[worst])

    def __repr__(self) -> str:
        meta = self.meta
        lines = [f"Claim size {meta['target']} in {meta['name']!r}, {meta['n_claims']:,} claims"]
        if self._curve.has_tail:
            shape = meta["best"][-2]
            low, high = np.quantile(self._draws.values[:, -2], RANGE)
            lines += [
                f"  ordinary claims: {meta['curve']}",
                f"  large claims: the {meta['n_large']:,} above {_money(meta['large_from'])}, "
                f"tail shape {shape:.2f} ({low:.2f} to {high:.2f})",
            ]
        else:
            lines.append(f"  one curve throughout: {meta['curve']}")
        for row in self.large_claims((100, 1000)).iter_rows(named=True):
            backing = row["claims_above"]
            lines.append(
                f"  1 claim in {row['one_in']:,.0f} is above {_money(row['amount'])} "
                f"({_money(row['low'])} to {_money(row['high'])}), {backing:,} in the data"
            )
        amount, actual, fitted = self._worst_gap
        lines.append(
            f"  worst fit: {actual:.1%} of claims are above {_money(amount)}, "
            f"and the curve says {fitted:.1%}"
        )
        lines += [f"  note: {note}" for note in meta["notes"]]
        return "\n".join(lines)


# --- The stage ----------------------------------------------------------------------------------


def _fit(
    data: Dataset,
    limit: str | float | None,
    deductible: str | float | None,
    curve: str,
    large_from: float | str | None,
    seed: int,
) -> tuple[pl.DataFrame, dict[str, Any], bytes]:
    amount, deductibles, censored, notes = _read_claims(data, limit, deductible)
    size = float(np.median(amount))
    claims = Claims.of(amount, deductibles, censored)
    scaled = claims.scaled(size)

    if large_from is None:
        start = np.inf
    elif large_from == "auto":
        start = tail_start(scaled)
        if np.isinf(start):
            notes.append(
                f"With fewer than {FEWEST_FOR_TAIL} claims of known size, one curve is used for "
                "all of them. Do not rely on it for large claims."
            )
    else:
        start = large_from / size
    known_large = scaled.count[~scaled.censored & (scaled.amount > start)].sum()
    if np.isfinite(start) and known_large < FEWEST_IN_TAIL:
        raise ValueError(
            f"Only {known_large:.0f} claims of known size are above {_money(start * size)}. A tail "
            f"needs {FEWEST_IN_TAIL}. Lower large_from, or use large_from=None for one curve."
        )

    names = list(CURVES) if curve == "auto" else [curve]
    fits = {name: fit for name in names if (fit := fit_body(scaled, name, start)) is not None}
    if not fits:
        raise ValueError(f"No curve could be fitted. Tried: {', '.join(names)}.")
    aic = {name: 2 * len(fit.best) - 2 * fit.log_likelihood for name, fit in fits.items()}
    chosen = min(aic, key=aic.get)
    rng = np.random.default_rng(seed)
    best, draws = fits[chosen].best, draw_body(fits[chosen], _DRAWS, rng)

    n_large = 0
    if np.isfinite(start):
        tail = fit_tail(scaled, start)
        if tail is None:
            raise ValueError(
                "The tail could not be fitted. Try another large_from, or None for one curve."
            )
        large = scaled.amount > start
        n_large = int(scaled.count[large].sum())
        best = np.concatenate([best, tail.best])
        draws = np.hstack([draws, draw_tail(tail, int(large.sum()), _DRAWS, rng)])
        if tail.best[0] >= 1:
            notes.append(
                "The tail is so heavy that the average claim is infinite. Only use results that "
                "have a limit."
            )

    meta = {
        "name": data.name, "target": data.roles.target, "n_claims": len(amount),
        "curve": chosen, "best": best.tolist(), "size": size,
        "large_from": start * size if np.isfinite(start) else None, "n_large": n_large,
        "curves": [
            {"curve": name, "aic_gap": aic[name] - aic[chosen]} for name in sorted(aic, key=aic.get)
        ],
        "notes": notes,
    }  # fmt: skip
    fitted = SeverityCurve(chosen, start, best[None, :])
    observed, meta["share_at_first"] = _observed(claims, fitted, size)
    return observed, meta, np.ascontiguousarray(draws).tobytes()


def _compare_starts(
    data: Dataset, limit: str | float | None, deductible: str | float | None,
    meta: dict[str, Any], seed: int,
) -> pl.DataFrame:  # fmt: skip
    amount, deductibles, censored, _ = _read_claims(data, limit, deductible)
    size, start = meta["size"], meta["large_from"]
    claims = Claims.of(amount, deductibles, censored).scaled(size)
    return compare_starts(claims, np.inf if start is None else start / size, size, seed)


def _read_claims(
    data: Dataset, limit: str | float | None, deductible: str | float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Amounts, deductibles and whether each claim reached its limit, with anything worth saying."""

    def terms(value: str | float | None, default: float) -> pl.Expr:
        column = pl.col(value) if isinstance(value, str) else pl.lit(value)
        return column.cast(pl.Float64).fill_nan(None).fill_null(default)

    frame = data.frame.select(
        amount=pl.col(data.roles.target).cast(pl.Float64).fill_nan(None),
        limit=terms(limit, np.inf),
        deductible=terms(deductible, 0.0),
    )
    kept = frame.filter(pl.col("amount") > 0)
    notes = []
    if dropped := frame.height - kept.height:
        notes.append(f"{dropped:,} rows with no amount, or one of zero or less, are left out.")
    if (exposure := data.roles.exposure) is not None:
        notes.append(
            f"{exposure} is not used. Each row must be one claim, not an average of several."
        )
    over = kept.filter(pl.col("amount") > pl.col("limit")).height
    if over:
        raise ValueError(
            f"{over:,} claims are above their limit. The limit must be the most that could be "
            "recorded for the full loss. If it applies after the deductible, add the two together."
        )
    under = kept.filter(pl.col("amount") < pl.col("deductible")).height
    if under:
        raise ValueError(
            f"{under:,} claims are below their deductible. The target must be the full loss, so if "
            "the deductible has been taken off, add it back."
        )
    amount, limits, deductibles = (kept[n].to_numpy() for n in ("amount", "limit", "deductible"))
    censored = amount >= limits
    if (~censored).sum() < FEWEST_IN_TAIL:
        raise ValueError(
            f"Only {(~censored).sum():,} claims have a known size. At least {FEWEST_IN_TAIL} are "
            "needed."
        )
    if censored.any():
        notes.append(f"{censored.sum():,} claims reached their limit, so could have been larger.")
    if (at_top := int((amount == amount[~censored].max()).sum())) >= _MANY_AT_TOP:
        largest = _money(amount[~censored].max())
        notes.append(
            f"Decision needed: {at_top:,} claims are exactly {largest}, the largest known amount. "
            "If that is a limit, large claims will look too small. Pass it as limit=."
        )
    if (lowest := deductibles.min()) > 0:
        notes.append(
            f"No loss below {_money(lowest)} can be in the data. Results that depend on smaller "
            "losses, such as the effect of a lower deductible, only follow the shape of the curve."
        )
    return amount, deductibles, censored, notes


def _observed(claims: Claims, fitted: SeverityCurve, size: float) -> tuple[pl.DataFrame, float]:
    """The share of losses above each amount in the data, allowing for limits and deductibles.

    This is the product-limit estimate: at each amount, the share of claims that got no further,
    among those that could have been seen there. It starts where there are enough claims to compare,
    at the share that the curve gives, which is returned too.
    """
    amounts, place = np.unique(claims.amount, return_inverse=True)
    ended = np.bincount(place, claims.count * ~claims.censored)
    total = np.bincount(place, claims.count)
    order = np.argsort(claims.deductible)
    entered = np.concatenate([[0], np.cumsum(claims.count[order])])
    # A claim exactly at its deductible was seen there, so it counts as present.
    present = entered[np.searchsorted(claims.deductible[order], amounts, side="right")]
    at_risk = present - np.concatenate([[0], np.cumsum(total)[:-1]])
    share = np.full(len(amounts), np.nan)
    first = int(np.argmax(at_risk >= min(_FEWEST_AT_RISK, at_risk.max())))
    entry = max(claims.deductible.min(), amounts[first - 1] if first else 0)
    level = fitted.share_above([entry / size])[0, 0]
    kept = np.cumprod(1 - ended[first:] / at_risk[first:])
    share[first:] = level * kept
    above = total.sum() - np.cumsum(total)
    behind = np.full(len(amounts), np.nan)
    behind[first:] = _claims_behind(ended[first:], at_risk[first:], kept)
    observed = pl.DataFrame({
        "amount": amounts, "share_above": share, "claims_above": above.astype(np.int64),
        "claims_behind": behind,
    })  # fmt: skip
    observed = observed.with_columns(pl.col("share_above", "claims_behind").fill_nan(None))
    return observed, float(level)


def _claims_behind(ended: np.ndarray, at_risk: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """How many claims of known size would give each share as surely, from Greenwood's variance."""
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = np.cumsum(ended / (at_risk * (at_risk - ended)))
        behind = pl.Series((1 - kept) / (kept * variance)).fill_nan(None)
    behind = behind.set(behind.is_infinite() | (behind <= 0), None)
    # The last share is 0, and the first may be 1. Neither has a variance of its own.
    return behind.forward_fill().backward_fill().fill_null(float(at_risk.max())).to_numpy()


def _money(amount: float) -> str:
    return f"{amount:,.0f}" if amount >= 100 else f"{amount:,.3g}"
