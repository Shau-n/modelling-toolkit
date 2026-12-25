"""The charts of the toolkit's own results, on small made-up results, for the image tests.

Results are written out or simulated here where possible, so that a better model does not change the
pictures.
"""

import datetime as dt

import numpy as np
import polars as pl

from modelling_toolkit import EstimateReserves, FitSeverity, LoadData, MakeTriangles
from modelling_toolkit.causal.change import ChangeEffect
from modelling_toolkit.causal.suggest import Causes
from modelling_toolkit.evaluation.compare_plots import plot_double_lift
from modelling_toolkit.evaluation.plots import (
    About,
    plot_actual_expected,
    plot_actual_expected_groups,
    plot_lift,
)
from modelling_toolkit.forecasting.forecast import Forecast

WORDS = {"rate": "ClaimNb per Exposure", "source": "Data: made up for tests, 40,000 rows",
         "subtitle": "ClaimNb per Exposure, by the glm model"}  # fmt: skip
ABOUT = About(target="ClaimNb", rate="ClaimNb per Exposure", weight="Exposure", model="glm",
              source=WORDS["source"])  # fmt: skip


def rates(names, column, seed=1, scale=0.08) -> pl.DataFrame:
    """What ``Evaluation.ae_by`` returns, with the columns that charts add."""
    rng = np.random.default_rng(seed)
    count = len(names)
    exposure = np.sort(rng.uniform(200, 9000, count))[::-1]
    expected = scale * exposure * np.exp(rng.normal(0, 0.2, count))
    actual = expected * np.exp(rng.normal(0, 0.1, count))
    margin = 1.96 / np.sqrt(np.maximum(np.abs(expected), 1))
    ratio = actual / expected
    return pl.DataFrame({
        column: names, "rows": (exposure * 2).astype(int), "exposure": exposure, "actual": actual,
        "expected": expected, "actual_rate": actual / exposure,
        "expected_rate": expected / exposure, "ae": ratio, "ae_low": ratio - margin,
        "ae_high": ratio + margin, "actual_rate_low": (ratio - margin) * expected / exposure,
        "actual_rate_high": (ratio + margin) * expected / exposure,
    })  # fmt: skip


AGES = ["18 to 29", "30 to 33", "34 to 37", "38 to 42", "43 to 46", "47 to 50", "51 to 54",
        "55 to 59", "60 to 67", "68 to 99", "(missing)"]  # fmt: skip


def ae_bands(names=AGES, **options):
    return plot_actual_expected(rates(names, "DrivAge"), "DrivAge", about=ABOUT, options=options)


def ae_groups(names=("Diesel", "Regular", "Electric", "Liquefied petroleum gas", "(missing)"),
              **options):  # fmt: skip
    table = rates(list(names), "VehGas")
    return plot_actual_expected_groups(table, "VehGas", about=ABOUT, options=options)


def lift(**options):
    table = rates([str(i) for i in range(1, 11)], "bin").sort("expected_rate")
    table = table.with_columns(bin=pl.int_range(1, 11).cast(pl.String))
    return plot_lift(table, about=ABOUT, options=options)


def double_lift(**options):
    edges = np.linspace(0.05, 1.9, 11)
    x = np.linspace(-1, 1, 10)
    actual = 0.1 + 0.02 * x
    table = pl.DataFrame({
        "bin": [str(i) for i in range(1, 11)],
        "ratio": [f"{a:.2f} to {b:.2f}" for a, b in zip(edges[:-1], edges[1:], strict=True)],
        "rows": [900] * 10, "exposure": [500.0] * 10, "actual_rate": actual,
        "actual_low": actual - 0.009, "actual_high": actual + 0.01,
        "xgboost_rate": 0.1 + 0.025 * x + 0.002, "glm_rate": 0.1 - 0.01 * x,
    })  # fmt: skip
    return plot_double_lift(table, "xgboost", "glm", target="ClaimNb", exposure="Exposure",
                            source=WORDS["source"], options=options)  # fmt: skip


def forecast(**options):
    months = [dt.date(2018 + i // 12, i % 12 + 1, 1) for i in range(84)]
    t = np.arange(84)
    value = 900 + 2 * t + 80 * np.sin(t * np.pi / 6)
    ahead = np.where(t >= 72, 1.0, np.nan)
    frame = pl.DataFrame({
        "period": months, "actual": np.where(t < 72, value, np.nan), "forecast": value * ahead,
        "low": (value - 60) * ahead, "high": (value + 60) * ahead,
        "method": None, "known_to": None,
    }, schema_overrides={"method": pl.String, "known_to": pl.Date}).fill_nan(None)  # fmt: skip
    tests = frame[60:72].with_columns(
        forecast=1.05 * pl.col("actual"), low=0.95 * pl.col("actual"), high=1.2 * pl.col("actual"),
        method=pl.lit("combined"), known_to=pl.lit(months[59]),
    )  # fmt: skip
    again = tests.with_columns(forecast=0.9 * pl.col("actual"), method=pl.lit("repeat"))
    meta = {"by": [], "every": "1mo", "horizon": 12, "level": 0.8, "label": "Crashes",
            "name": "crashes", "n_series": 1}  # fmt: skip
    return Forecast(pl.concat([frame, tests, again]), meta).plot(**options)


def change(**options):
    t = np.arange(24)
    months = [dt.date(2022 + i // 12, i % 12 + 1, 1) for i in range(24)]
    expected = 0.12 + 0.01 * np.sin(t * np.pi / 6)
    periods = pl.DataFrame({"period": months, "after": t >= 14, "weight": 1000.0,
                            "actual_rate": expected * np.where(t >= 14, 0.8, 1.01),
                            "expected_rate": expected,
                            "expected_low": np.where(t >= 14, expected / 1.12, np.nan),
                            "expected_high": np.where(t >= 14, expected * 1.12, np.nan),
                            }).fill_nan(None)  # fmt: skip
    meta = {"effect": -0.2, "low": -0.26, "high": -0.13, "ratio": True, "target": "Claims",
            "exposure": "Exposure", "name": "Queensland", "since": "2023-03-01", "binary": False,
            "check": None, "method": "difference_in_differences"}  # fmt: skip
    return ChangeEffect(periods, meta).plot(**options)


def causes(**options):
    links = [("DrivAge", "BonusMalus", "likely", 0.4), ("Area", "Density", "strong", 0.8),
             ("Density", "Region", "unsettled", 0.2), ("VehBrand", "VehPower", "likely", 0.1),
             ("Region", "A long name for a column", "strong", 0.3),
             ("VehPower", "VehGas", "unsettled", 0.05), ("DrivAge", "VehAge", "likely", 0.02),
             ("BonusMalus", "ClaimNb", "assumed", 0.1)]  # fmt: skip
    names = ["DrivAge", "BonusMalus", "Area", "Density", "Region", "A long name for a column",
             "VehBrand", "VehPower", "VehGas", "VehAge"]  # fmt: skip
    table = pl.DataFrame(links, schema=["cause", "effect", "direction", "strength"], orient="row")
    drivers = [{"column": name, "role": "direct" if i < 3 else "related", "stability": 0.9,
                "strength": 0.1, "strength_alone": 0.1, "through": []}
               for i, name in enumerate(names)]  # fmt: skip
    meta = {"target": "ClaimNb", "drivers": drivers, "name": "motor", "n_rows": 40_000}
    return Causes(table, meta).plot(**options)


def _reserves():
    paid = np.array([[100, 180, 220, 240, 250], [110, 200, 240, 262, 0], [120, 210, 262, 0, 0],
                     [150, 270, 0, 0, 0], [140, 0, 0, 0, 0]]) * 1e4  # fmt: skip
    rows = [(2018 + i, j + 1, paid[i, j]) for i in range(5) for j in range(5 - i)]
    table = pl.DataFrame(rows, schema=["year", "age", "paid"], orient="row")
    triangles = MakeTriangles(table, origin="year", age="age", paid="paid", exposure=[1e4] * 5)
    methods = ["chain_ladder", "bornhuetter_ferguson"]
    return EstimateReserves(triangles, methods=methods, seed=1)


def reserves(**options):
    return _reserves().plot(**options)


def development(**options):
    return _reserves().plot_development(**options)


def severity(**options):
    amounts = np.random.default_rng(1).lognormal(8, 1.2, 3000)
    data = LoadData(pl.DataFrame({"Amount": amounts}), "Amount", name="claims")
    return FitSeverity(data).plot(**options)


RESULTS = {
    function.__name__: function
    for function in (ae_bands, ae_groups, lift, double_lift, forecast, change, causes, reserves,
                     development, severity)
}  # fmt: skip
