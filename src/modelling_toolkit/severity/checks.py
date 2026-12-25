"""Checks of a fitted severity curve: against the claims, and with the tail starting elsewhere."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy import stats

from modelling_toolkit.severity.curves import SeverityCurve
from modelling_toolkit.severity.estimate import (
    FEWEST_IN_TAIL,
    Claims,
    Peak,
    draw_tail,
    find_curvature,
    fit_tail,
)

RANGE = (0.025, 0.975)
_LOWEST = 0.01  # leave out the smallest 1% of claims, which say little about cost
_WIDEST_TAIL = 0.25  # share of claims in the largest tail to try
_STARTS = 15
_LIKE_THE_CHOSEN = 0.4  # steps between two starts, below which only the chosen one is kept


def compare_amounts(
    observed: pl.DataFrame, first: float, curve: SeverityCurve, size: float, points: int
) -> pl.DataFrame:
    """Claims beside what the curve gives for the same share, spread evenly on a log scale.

    Each claim stands in the middle of the step that it makes in the share above. If the curve is
    right, the share above the claim in place k from the top follows a beta distribution, which
    gives the range. ``first`` is the share above the amount where the data starts.
    """
    after = observed["share_above"].to_numpy()
    seen = np.flatnonzero(np.isfinite(after))
    after = after[seen]
    amounts = observed["amount"].to_numpy()[seen]
    claims = observed["claims_behind"].to_numpy()[seen]
    before = np.concatenate([[first], after[:-1]])
    share = (before + after) / 2
    # A claim that reached its limit makes no step, and its own size is not known.
    usable = np.flatnonzero((before > after) & (share <= 1 - _LOWEST))
    wanted = np.geomspace(amounts[usable[0]], amounts[usable[-1]], points)
    picked = usable[np.unique(np.searchsorted(amounts[usable], wanted * (1 - 1e-9)))]
    share, claims, kept = share[picked], claims[picked], share[picked] / first

    above, below = claims * kept + 0.5, claims * (1 - kept) + 0.5
    ends = [first * stats.beta.ppf(end, above, below) for end in RANGE[::-1]]
    fitted, low, high = (curve.quantile(1 - s)[0] * size for s in (share, *ends))
    return pl.DataFrame({
        "share_above": share, "actual": amounts[picked], "fitted": fitted, "low": low, "high": high,
    })  # fmt: skip


def compare_starts(claims: Claims, chosen: float, size: float, seed: int) -> pl.DataFrame:
    """The tail's shape for each place it could start, with a range.

    ``claims`` and ``chosen`` are in units of ``size``. ``change`` is how much the shape differs
    from that of the chosen start, for higher ones, with a range that allows for the claims they
    share and leaves out the lean towards a typical shape.
    """
    known = claims.where(~claims.censored)
    order = np.argsort(-known.amount)
    ranked, above = known.amount[order], np.cumsum(known.count[order])
    highest = np.searchsorted(above, FEWEST_IN_TAIL) + 1
    lowest = np.searchsorted(above, _WIDEST_TAIL * above[-1])
    if lowest <= highest:
        raise ValueError(
            f"There are too few claims to compare where the tail starts. It needs over "
            f"{FEWEST_IN_TAIL / _WIDEST_TAIL:.0f} of known and different sizes."
        )
    starts = np.geomspace(ranked[lowest], ranked[highest], _STARTS)
    if np.isfinite(chosen):
        step = np.log(starts[1] / starts[0])
        apart = np.abs(np.log(starts / chosen)) > _LIKE_THE_CHOSEN * step
        starts = np.sort(np.append(starts[apart], chosen))

    rng = np.random.default_rng(seed)
    rows, used = [], []
    for start in starts:
        peak = fit_tail(claims, start)
        if peak is None:
            continue
        large = claims.amount > start
        shapes = draw_tail(peak, int(large.sum()), 1000, rng)[:, 0]
        low, high = np.quantile(shapes, RANGE)
        used.append(start)
        rows.append({
            "large_from": start * size, "claims_above": int(claims.count[large].sum()),
            "shape": peak.best[0], "low": low, "high": high, "chosen": bool(start == chosen),
        })  # fmt: skip
    if not rows:
        raise ValueError("The tail could not be fitted from any start.")
    base = fit_tail(claims, chosen, lean=False) if np.isfinite(chosen) else None
    changes = [
        [None] * 3 if base is None or start <= chosen else _change(claims, base, chosen, start)
        for start in used
    ]
    names = ("change", "change_low", "change_high")
    return pl.DataFrame(rows).with_columns(
        pl.Series(name, values, dtype=pl.Float64)
        for name, values in zip(names, zip(*changes, strict=True), strict=True)
    )


def _change(claims: Claims, base: Peak, chosen: float, start: float) -> list[float | None]:
    """How much the shape differs with a higher start, and its range.

    The claims above the higher start are part of those above the lower one, so the variance of the
    difference is the difference of the variances (Hausman, 1978). That of the higher start is
    worked out as if nothing had changed: a Pareto tail keeps its shape above any higher amount,
    and its scale grows in proportion. The lean towards a typical shape is left out. It pulls harder
    when there are fewer claims, which would look like a change.
    """
    other = fit_tail(claims, start, lean=False)
    shape, scale = base.best[0], np.exp(base.best[1])
    scale += shape * (start - chosen)
    if other is None or scale <= 0:
        return [None] * 3
    curvature = find_curvature(other.cost, np.array([shape, np.log(scale)]))
    determinant = np.linalg.det(curvature)
    variance = curvature[1, 1] / determinant if determinant > 0 else np.nan
    extra = variance - base.covariance[0, 0]
    if not (curvature[1, 1] > 0 and 0 < extra < np.inf):
        return [None] * 3
    change, margin = other.best[0] - shape, stats.norm.ppf(RANGE[1]) * np.sqrt(extra)
    return [change, change - margin, change + margin]
