"""Price French motor insurance: claim frequency times average claim cost.

    uv run python examples/motor_pricing.py

Results are printed, and charts go to examples/output/. The second run reloads from the cache.
"""

# %% Setup
import polars as pl
from example_data import OUTPUT, french_motor, save_chart

from modelling_toolkit import (
    CleanData,
    CompareModels,
    EvaluateModel,
    FitModel,
    LoadData,
    SplitData,
)

LARGE_CLAIM = 100_000  # the part above this is a flat loading, because it is too rare to model

# %% One row for each policy, with its number of claims and their capped cost
policies, claims = french_motor()
capped = pl.col("ClaimAmount").clip(upper_bound=LARGE_CLAIM)
costs = claims.group_by("IDpol").agg(
    pl.len().cast(pl.Int64).alias("Claims"), capped.sum().alias("Cost")
)
motor = policies.join(costs, on="IDpol", how="left", maintain_order="left").with_columns(
    pl.col("Claims", "Cost").fill_null(0)
)

# %% Frequency: claims for each year of exposure, which the toolkit finds by name
# Cost is only known after a claim, so it must not be used to predict one.
data = CleanData(LoadData(motor, "Claims", exclude="Cost", name="frequency"))
train, test, holdout = SplitData(data)

comparison = CompareModels(train, ["glm", "xgboost"])
save_chart(comparison.plot_double_lift(), "motor_double_lift")
frequency = FitModel(train, comparison.best)

results = EvaluateModel(frequency, test)
print(results.ae_by("DrivAge"))
save_chart(results.plot_ae("DrivAge"), "motor_frequency_by_age")
save_chart(results.plot_lift(), "motor_frequency_lift")

# %% Severity: average cost, weighted by the number of claims
# Use only policies from the frequency training set, so that the test set stays unseen.
with_claims = train.frame.filter(pl.col("Claims") > 0)
severity_data = LoadData(
    with_claims, "Cost", exposure="Claims", exclude="Exposure", name="severity"
)
trained_on = claims.join(with_claims, on="IDpol", how="semi")
large_loading = trained_on["ClaimAmount"].sum() / with_claims["Cost"].sum()

# Look at the verdict. If nothing clearly beats "mean", an average cost is a reasonable choice.
severity_comparison = CompareModels(severity_data, ["glm", "xgboost"])
severity = FitModel(severity_data, severity_comparison.best)

# %% Price: the two together, checked on policies that neither model has seen
priced = test.frame.with_columns(
    frequency.predict(test).alias("expected_claims"),
    severity.predict(test, per_unit=True).alias("average_cost"),
).with_columns(price=pl.col("expected_claims") * pl.col("average_cost"))

rate = pl.col("price") / pl.col("Exposure")
by_price = (
    priced.with_columns(band=(rate.rank("ordinal") * 10 / pl.len()).ceil().cast(pl.Int32))
    .group_by("band")
    .agg(
        pl.col("Exposure").sum(),
        price=pl.col("price").sum() / pl.col("Exposure").sum(),
        cost=pl.col("Cost").sum() / pl.col("Exposure").sum(),
        actual_vs_expected=pl.col("Cost").sum() / pl.col("price").sum(),
    )
    .sort("band")
)
print("Policies in ten bands, from the lowest price to the highest, before the large loading:")
print(by_price)
print(f"Overall actual vs expected: {priced['Cost'].sum() / priced['price'].sum():.3f}")
print(f"Multiply prices by {large_loading:.3f} to cover the part of claims above {LARGE_CLAIM:,}.")

# %% Keep the results: one file for each model, and what each column was used for
frequency.save(OUTPUT / "motor_frequency.model")
severity.save(OUTPUT / "motor_severity.model")
data.save_decisions(OUTPUT / "motor.toml")

# When you have finished choosing, check the final model once on the holdout:
# EvaluateModel(frequency, holdout, final=True)
