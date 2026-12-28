"""Approved results for small models that use every default, so that a change cannot go unnoticed.

The data is simulated, so nothing is downloaded. ``test_reference_models.py`` compares each fit with
``reference_models.json``. To approve a deliberate change, run this file with ``--update``. It
rewrites the results and prints a summary for the pull request.

XGBoost shuffles with the C++ standard library, so the same seed samples differently on Windows and
Linux, and results differ far beyond rounding. The approved ones come from Linux. Elsewhere, only
the GLM is compared in full. Other engines are compared on their data, features and settings.

EBM adds numbers in a different order on processors with AVX-512 instructions. The rounding then
differs, which can change a close choice between two splits. All fits here use AVX2 instead.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from interpret import develop
from interpret.utils._native import Native

from engine_examples import EXAMPLES
from modelling_toolkit import (
    CleanData,
    EvaluateModel,
    FitModel,
    LoadData,
    SplitData,
    settings,
)
from modelling_toolkit.models.engines import ENGINES

APPROVED = Path(__file__).with_suffix(".json")
UPDATE = "uv run python tests/reference_models.py --update"
# Relative differences to ignore. Rounding differs a little between machines.
TOLERANCES = {"glm": 1e-6}
DEFAULT_TOLERANCE = 1e-4
SAME_EVERYWHERE = {"glm"}
ON_LINUX = sys.platform == "linux"
_DIGITS = 8
_ROWS_SHOWN = 8


def policies() -> pl.DataFrame:
    """Insurance policies with claims, costs and lapses.

    Only uniform numbers are drawn, because numpy may change how it draws other distributions.
    """
    rng = np.random.default_rng(2026)
    n = 5000
    age = 18 + np.floor(62 * rng.random(n))
    vehicle = np.array(["hatch", "sedan", "ute", "sports"])[
        np.searchsorted([0.45, 0.8, 0.95], rng.random(n))
    ]
    value = np.round(np.exp(9.5 + rng.random(n) + rng.random(n)), -2)
    exposure = np.round(0.1 + 0.9 * rng.random(n), 3)
    sports = vehicle == "sports"
    rate = 0.25 * np.exp(0.9 * (age < 25) + 0.5 * sports + 0.01 * np.maximum(age - 60, 0))
    claims = _poisson(rate * exposure, rng.random(n))
    typical = 0.08 * value * (1 + 0.5 * sports)
    # An average of k exponentials, for k claims
    draws = -np.log(1 - rng.random((n, claims.max())))
    sizes = np.where(np.arange(claims.max()) < claims[:, None], draws, 0).sum(axis=1)
    chance = 1 / (1 + np.exp(1.5 + 0.03 * (age - 45) - 0.6 * (claims > 0)))
    return pl.DataFrame(
        {
            "policy_id": np.arange(n) + 10_000,
            "age": age.astype(int),
            "vehicle": vehicle,
            "value": pl.Series(np.where(rng.random(n) < 0.05, np.nan, value)).fill_nan(None),
            "exposure": exposure,
            "claims": claims,
            "cost": np.round(typical * sizes, 2),
            "lapsed": np.where(rng.random(n) < chance, "yes", "no"),
        }
    )


def sales() -> pl.DataFrame:
    """Daily profit by store, with a trend and a price effect."""
    rng = np.random.default_rng(2027)
    days, stores = 400, np.array(["city", "coast", "outlet"])
    day = np.repeat(np.arange(days), len(stores))
    store = np.tile(stores, days)
    price = np.round(8 + 4 * rng.random(len(day)), 2)
    base = np.tile([300, 200, 50], days)
    noise = 60 * (rng.random((len(day), 4)).sum(axis=1) - 2)
    return pl.DataFrame({"day": day, "store": store, "price": price}).with_columns(
        date=pl.date(2024, 1, 1) + pl.duration(days=pl.col("day")),
        weekend=pl.Series(day % 7 >= 5),
        profit=pl.Series(np.round(base + 0.2 * day - 15 * (price - 10) ** 2 + noise, 2)),
    ).drop("day")  # fmt: skip


def _poisson(mean: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """Counts with this mean, by finding where each uniform number falls in the distribution."""
    count, k = np.zeros(len(mean), dtype=int), 0
    chance = total = np.exp(-mean)
    while (above := uniform > total).any():
        count, k = count + above, k + 1
        chance = chance * mean / k
        total = total + chance
    return count


# Each case is the data and what ``LoadData`` is told about it. Everything else is a default.
CASES = {
    "claim frequency": lambda: LoadData(
        policies(), "claims", exposure="exposure", exclude=["cost", "lapsed"]
    ),
    "claim severity": lambda: LoadData(
        policies().filter(pl.col("claims") > 0).drop("exposure", "lapsed"),
        "cost",
        exposure="claims",
    ),
    "claim cost": lambda: LoadData(
        policies(), "cost", exposure="exposure", exclude=["claims", "lapsed"]
    ),
    "lapse": lambda: LoadData(policies(), "lapsed"),
    "profit": lambda: LoadData(sales(), "profit"),
}
# Neural networks are left out, because their rounding differs between processors and grows as they
# train. So is the mean model, which has nothing to go wrong.
MODELS = [f"{case}, {name}" for case in CASES for name in ENGINES if EXAMPLES[name].repeatable]


def fit(name: str) -> dict[str, Any]:
    """The results of one model, from raw data to its evaluation on the test set."""
    case, engine = name.split(", ")
    train, test, _ = SplitData(CleanData(CASES[case]()))
    usual = develop.get_option("acceleration")
    develop.set_option("acceleration", Native.AccelerationFlags_AVX2)
    try:
        model = FitModel(train, engine)
    finally:
        develop.set_option("acceleration", usual)
    evaluation = EvaluateModel(model, test)
    rates = model.predict(test, per_unit=True)
    return {
        "data": {
            "training rows": train.frame.height,
            "test rows": test.frame.height,
            "objective": model.objective.name,
            "exposure": model.exposure,
            "time": train.roles.time,
            "features": ", ".join(model.features),
        },
        "settings": _rounded(model.meta["info"]),
        "training": _rounded(model.metrics),
        "test": _rounded(evaluation.metrics),
        "actual vs expected": {
            feature: _rounded(dict(evaluation.ae_by(feature, bins=5).select(feature, "ae").rows()))
            for feature in model.features
        },
        "predictions": _rounded(rates.gather_every(rates.len() // _ROWS_SHOWN).to_list()),
    }


def _rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _rounded(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(child) for child in value]
    return float(f"{value:.{_DIGITS}g}") if isinstance(value, float) else value


def differences(name: str, approved: Any, found: Any) -> list[str]:
    """What moved by more than rounding, one line each."""
    engine = name.split(", ")[1]
    tolerance = TOLERANCES.get(engine, DEFAULT_TOLERANCE)
    if not ON_LINUX and engine not in SAME_EVERYWHERE:
        approved, found = _chosen(approved), _chosen(found)
    before, after = _flat(approved), _flat(found)
    return [
        f"{key}: {before.get(key, 'absent')} → {after.get(key, 'absent')}"
        for key in dict.fromkeys([*before, *after])
        if key not in before or key not in after or not _close(before[key], after[key], tolerance)
    ]


def _chosen(result: dict[str, Any]) -> dict[str, Any]:
    """The part of a result that is decided before fitting."""
    params = result.get("settings", {}).get("params")
    return {"data": result.get("data"), "settings": {"params": params}}


def _flat(value: Any, path: str = "") -> dict[str, Any]:
    if isinstance(value, list):
        value = dict(enumerate(value))
    if not isinstance(value, dict):
        return {path: value}
    return {
        key: leaf
        for name, child in value.items()
        for key, leaf in _flat(child, f"{path} / {name}" if path else str(name)).items()
    }


def _close(before: Any, after: Any, tolerance: float) -> bool:
    if isinstance(before, float) and isinstance(after, (int, float)):
        return math.isclose(before, after, rel_tol=tolerance, abs_tol=tolerance / 100)
    return before == after


def summary(approved: dict[str, Any], found: dict[str, Any]) -> str:
    """Old and new results side by side, in Markdown, for the pull request."""
    rows, details, unchanged = [], [], 0
    for name in dict.fromkeys([*approved, *found]):
        before, after = approved.get(name), found.get(name)
        moved = differences(name, before, after) if before and after else []
        if before and after and not moved:
            unchanged += 1
            continue
        scores = [
            " → ".join(f"{run['test'][key]:.4f}" for run in (before, after) if run)
            for key in ("deviance_explained", "actual_vs_expected")
        ]
        largest = "removed" if before else "new"
        if before and after:
            pairs = zip(before["predictions"], after["predictions"], strict=False)
            largest = f"{max(abs(new / old - 1) for old, new in pairs):.2%}"
        rows.append(f"| {name} | {scores[0]} | {scores[1]} | {largest} |")
        inputs = [line.split(" / ")[-1] for line in moved if line.startswith(("data", "settings"))]
        if inputs:
            details.append(f"- {name}: {', '.join(inputs)}")
    if not rows:
        return "No reference model changed."
    if details:
        details = ["", "Data and settings that changed:", "", *details]
    return "\n".join(
        [
            "| Reference model | Test deviance explained | Test A/E | Largest prediction move |",
            "| --- | --- | --- | --- |",
            *rows,
            "",
            f"Models unchanged: {unchanged}.",
            *details,
        ]
    )


def read_approved() -> dict[str, Any]:
    return json.loads(APPROVED.read_text(encoding="utf-8")) if APPROVED.exists() else {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="approve the current results")
    options = parser.parse_args()
    if options.update and not ON_LINUX:
        parser.error("Approved results come from Linux. Run this there, or in WSL.")
    settings.verbose = False
    with tempfile.TemporaryDirectory() as folder:
        settings.cache_dir = Path(folder)
        found = {name: fit(name) for name in MODELS}
    approved = read_approved()
    print(summary(approved, found))
    if options.update:
        # Keep the approved figure where the difference is only rounding.
        kept = {
            name: approved[name]
            if name in approved and not differences(name, approved[name], result)
            else result
            for name, result in found.items()
        }
        text = json.dumps(kept, indent=1, ensure_ascii=False) + "\n"
        APPROVED.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
