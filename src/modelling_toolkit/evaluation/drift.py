"""``Evaluation.check_drift``: whether a model still works on a new period, and what to do if not.

Three questions, from the cheapest to correct to the most expensive: is the level right, are
differences between rows still as large as predicted, and has any group moved
differently from the others?
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy.stats import norm

from modelling_toolkit.evaluation.ranges import LEVEL, typical_gap

if TYPE_CHECKING:
    from modelling_toolkit.evaluation.evaluate import Evaluation

CHANCE = 1 - LEVEL
BY_PREDICTION = "(prediction)"  # bands of the prediction itself
_STEPS = 25
_MARGIN = float(norm.isf(CHANCE / 2))


@dataclass(frozen=True)
class Drift:
    """What has changed since an earlier test. ``advice`` is "keep", "rescale" or "refit".

    Attributes:
        level: actual against expected in the new period, with a 95% range, and before.
        spread: how large differences between rows are, as a share of those predicted, in each
            period. Below 1, the best rows are worse than predicted and the worst are better.
        groups: each feature, the band that moved furthest compared with the rest, and ``chance``,
            how often chance alone would move the feature this much. It allows for how many
            there are.
    """

    advice: str
    level: dict[str, Any]
    spread: dict[str, Any]
    groups: pl.DataFrame
    text: str

    def __repr__(self) -> str:
        return self.text


def check_drift(later: Evaluation, earlier: Evaluation, bins: int) -> Drift:
    if later.model.fingerprint != earlier.model.fingerprint:
        raise ValueError(
            "The two results are of different models. Pass the earlier results of this model, "
            "such as build.results."
        )
    signed = later._signed or earlier._signed
    level = _level(later, earlier, signed)
    spread = _spread(later, earlier)
    groups = _groups(later, earlier, bins, signed)
    moved = groups.filter(pl.col("chance") < CHANCE)
    if spread["changed"] or moved.height:
        advice = "refit"
    else:
        advice = "rescale" if level["changed"] else "keep"
    text = _describe(later, earlier, level, spread, groups, advice, signed)
    return Drift(advice, level, spread, groups, text)


def _level(later: Evaluation, earlier: Evaluation, signed: bool) -> dict[str, Any]:
    """Judged against the earlier period, because the model's own level was only an estimate."""
    name = "difference" if signed else "ae"
    now, before = later.overall(), earlier.overall()
    low, high = now[f"{name}_low"], now[f"{name}_high"]
    rose = now[name] > before[name]
    near, far = (low, before[f"{name}_high"]) if rose else (high, before[f"{name}_low"])
    margin = float(np.hypot(now[name] - near, before[name] - far))
    return {"measure": name, "before": before[name], "now": now[name], "low": low, "high": high,
            "changed": abs(now[name] - before[name]) > margin}  # fmt: skip


def _spread(later: Evaluation, earlier: Evaluation) -> dict[str, Any]:
    (now, error), (before, error_before) = _slope(later), _slope(earlier)
    margin = _MARGIN * float(np.hypot(error, error_before))
    return {"before": before, "now": now, "low": now - margin, "high": now + margin,
            "changed": abs(now - before) > margin}  # fmt: skip


def _slope(evaluation: Evaluation) -> tuple[float, float]:
    """The slope of actual on predicted on the scale of the link, and its standard error.

    1 is right. Rows of one customer count as one. This is Cox's calibration slope (1958).
    """
    objective = evaluation.model.objective.with_link(None)
    actual, expected, weight = (
        evaluation.frame[name].to_numpy() for name in ("actual", "expected", "weight")
    )
    rate, x = actual / weight, objective.link_of(expected / weight)
    if np.ptp(x) < 1e-9:  # everyone has the same prediction
        return 1.0, 0.0
    centre = np.average(x, weights=weight)
    columns = np.column_stack([np.ones(len(x)), x - centre])
    start = float(np.average(rate, weights=weight))
    beta = np.array([objective.link_of(np.array([start]))[0], 1.0])
    for _ in range(_STEPS):
        eta = columns @ beta
        mean = objective.inverse_link(eta)
        steep = _steepness(objective.link, mean)
        information = weight * steep**2 / np.maximum(objective.variance(mean), 1e-300)
        score = information * (rate - mean) / steep
        inverse = np.linalg.inv(columns.T @ (information[:, None] * columns))
        step = np.clip(inverse @ (columns.T @ score), -1 if objective.link != "identity" else None,
                       1 if objective.link != "identity" else None)  # fmt: skip
        beta = beta + step
        if np.abs(step).max() < 1e-8 * max(1, np.abs(beta).max()):
            break
    parts = columns * score[:, None]
    if evaluation._customers is not None:
        alone = "row " + pl.int_range(pl.len()).cast(pl.String)
        rows = pl.DataFrame({"customer": evaluation._customers.cast(pl.String),
                             "a": parts[:, 0], "b": parts[:, 1]})  # fmt: skip
        rows = rows.with_columns(pl.coalesce("customer", alone).alias("customer"))
        parts = rows.group_by("customer").agg(pl.col("a", "b").sum()).select("a", "b").to_numpy()
    spread = inverse @ (parts.T @ parts) @ inverse
    return float(beta[1]), float(np.sqrt(spread[1, 1]))


def _steepness(link: Any, mean: np.ndarray) -> np.ndarray:
    """How fast the mean moves with the linear predictor."""
    if link == "log":
        return np.maximum(mean, 1e-300)
    return np.maximum(mean * (1 - mean), 1e-300) if link == "logit" else np.ones(len(mean))


def _groups(later: Evaluation, earlier: Evaluation, bins: int, signed: bool) -> pl.DataFrame:
    """How far the bands of each feature moved compared with the rest, once both totals match."""
    names = [name for name in later.model.features
             if name in later._features and name in earlier._features]  # fmt: skip
    rate = pl.col("expected") / pl.col("weight")
    both = copy.copy(later)
    parts = [one.frame.select(*names, "actual", "expected", "weight") for one in (earlier, later)]
    both.frame = pl.concat(parts, how="vertical_relaxed")
    bands = {BY_PREDICTION: both._cut(both.frame.select(rate).to_series(), bins)}
    bands |= {name: both._bands(name, bins) for name in names}
    first = earlier.frame.height
    rows = []
    for name, (order, labels) in bands.items():
        before = earlier._tabulate({"band": (order[:first], labels[:first])})
        now = later._tabulate({"band": (order[first:], labels[first:])})
        if (row := _furthest(before, now, signed)) is not None:
            rows.append({"feature": name, **row})
    schema = {"feature": pl.String, "band": pl.String, "before": pl.Float64, "now": pl.Float64,
              "chance": pl.Float64}  # fmt: skip
    table = pl.DataFrame(rows, schema, orient="row")
    return table.with_columns((pl.col("chance") * len(rows)).clip(0, 1)).sort("chance")


def _furthest(before: pl.DataFrame, now: pl.DataFrame, signed: bool) -> dict[str, Any] | None:
    """The band that moved most for its size, and the chance of this much from the whole feature."""
    both = before.join(now, on="band", suffix="_now", maintain_order="left")
    sides = []
    for end in ("", "_now"):
        actual, expected, weight, variance = (
            both[f"{name}{end}"].to_numpy()
            for name in ("actual", "expected", "exposure", "total_variance")
        )
        size = weight if signed else expected
        if signed:
            value = (actual - expected) / weight - (actual - expected).sum() / weight.sum()
        else:
            usable = expected > 0
            overall = max(actual.sum() / expected.sum(), 1e-12)
            size = np.where(usable, expected * overall, 1e-300)
            value = np.where(usable, actual / size, 1.0)
        sides.append((value, variance / size**2, size))
    (old, noise, size), (new, noise_now, size_now) = sides
    gaps, noise = new - old, noise + noise_now
    # Little is known of a band that is small in either period
    weight = size * size_now / (size + size_now)
    if len(gaps) < 2 or (found := typical_gap(gaps, noise, weight)) is None:
        return None
    middle = weight @ gaps / weight.sum()
    worst = int(np.argmax(np.abs(gaps - middle) / np.sqrt(np.maximum(noise, 1e-300))))
    return {"band": both["band"][worst], "before": float(old[worst]), "now": float(new[worst]),
            "chance": found.chance}  # fmt: skip


def _describe(
    later: Evaluation, earlier: Evaluation, level: dict[str, Any], spread: dict[str, Any],
    groups: pl.DataFrame, advice: str, signed: bool,
) -> str:  # fmt: skip
    def verdict(changed: bool) -> str:
        return "Clearly changed." if changed else "No clear change."

    what = "actual minus expected" if signed else "A/E"
    form = "{:,.4g}" if signed else "{:.3f}"
    now, low, high, before = (form.format(level[n]) for n in ("now", "low", "high", "before"))
    lines = [
        f"{later.model.engine} on {later.name}, since {earlier.name}:",
        f"level: {what} {now} ({low} to {high}), and {before} before. " + verdict(level["changed"]),
        f"spread: differences between rows are {spread['now']:.0%} of those predicted "
        f"({spread['low']:.0%} to {spread['high']:.0%}), and {spread['before']:.0%} before. "
        + verdict(spread["changed"]),
    ]
    clear = groups.filter(pl.col("chance") < CHANCE)
    if clear.height:
        for row in clear.head(3).iter_rows(named=True):
            before, now = (form.format(row[n]) for n in ("before", "now"))
            lines.append(
                f"groups: {row['feature']} moved more than chance would. Furthest is "
                f"{row['band']}, from {before} to {now} once the totals match."
            )
    else:
        line = "groups: none moved against the others by more than chance would."
        if groups.height:
            row = groups.row(0, named=True)
            before, now = (form.format(row[n]) for n in ("before", "now"))
            line += (
                f" The nearest to it is {row['feature']} {row['band']}, from {before} to {now}, "
                f"which luck would give {row['chance']:.0%} of the time."
            )
        lines.append(line)
    lines.append(_advise(level, advice, signed))
    return "\n  ".join(lines)


def _advise(level: dict[str, Any], advice: str, signed: bool) -> str:
    if advice == "keep":
        return "Keep the model as it is. The ranges say how much could have changed unseen."
    if advice == "rescale":
        by = level["now"]
        how = f"Add {by:,.4g} to predictions" if signed else f"Multiply predictions by {by:.3f}"
        return f"Rescale: only the level is off. {how}, if this period is a fair guide to the next."
    return "Refit on recent data: more than the level has changed, so a rescale would not fix it."
