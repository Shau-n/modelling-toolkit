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
    LoadData,
    MultiplyModels,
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
frequency = comparison.fit()

results = EvaluateModel(frequency, test)
print(results.ae_by("DrivAge"))
save_chart(results.plot_ae("DrivAge"), "motor_frequency_by_age")
save_chart(results.plot_lift(), "motor_frequency_lift")

# %% Severity: average cost, weighted by the number of claims
# Each claim goes where its policy went, so that the test set stays unseen.
with_claims = motor.filter(pl.col("Claims") > 0)
severity_data = LoadData(
    with_claims, "Cost", exposure="Claims", exclude="Exposure", name="severity"
)
severity_train, _, _ = SplitData(CleanData(severity_data), like=train)
trained_on = claims.join(severity_train.frame, on="IDpol", how="semi")
large_loading = trained_on["ClaimAmount"].sum() / severity_train.frame["Cost"].sum()

# Look at the verdict. If nothing clearly beats "mean", an average cost is a reasonable choice.
severity_comparison = CompareModels(severity_train, ["glm", "xgboost"])
severity = severity_comparison.fit()

# %% Price: the two together, checked on policies that neither model has seen
price = MultiplyModels(frequency, severity)
cost_data = LoadData(motor, "Cost", exposure="Exposure", exclude="Claims", name="cost")
_, cost_test, cost_holdout = SplitData(CleanData(cost_data), like=train)
priced = EvaluateModel(price, cost_test)
print("Policies in ten bands, from the lowest price to the highest, before the large loading:")
print(priced.lift())
save_chart(priced.plot_lift(), "motor_price_lift")
print(f"Overall actual vs expected: {priced.overall()['ae']:.3f}")
print(f"Multiply prices by {large_loading:.3f} to cover the part of claims above {LARGE_CLAIM:,}.")

# %% Keep the results: one file for the price, and what each column was used for
price.save(OUTPUT / "motor_price.model")
data.save_decisions(OUTPUT / "motor.toml")

# When you have finished choosing, check the final model once on the holdout:
# EvaluateModel(price, cost_holdout, final=True)
