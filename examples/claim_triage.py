"""Three questions about a new claim: what will it cost, how bad could it be, and what is extreme?

    uv run python examples/claim_triage.py

Each needs a different method. They share one split, so the answers can be compared. On the way,
the output points to a problem that made the first answer 17% too low.
Data: 100,000 workers' compensation claims.
"""

# %% Setup
import polars as pl
from example_data import workers_compensation

from modelling_toolkit import BuildModel, EvaluateModel, FitQuantiles, FitSeverity, show

claims = workers_compensation()

# %% A first look. The toolkit finds the accident date, and tests on the latest claims
first = BuildModel(claims, "Cost", name="first look")

# %% Two lines of that need an answer. The total is 17% too low, and DateReported is a second date.
# The delay before a claim is reported says the same thing in a way that new claims can use.
delay = (pl.col("DateReported") - pl.col("DateOfAccident")).dt.total_days()
claims = claims.with_columns(ReportDelay=delay).drop("DateReported")

# %% 1. The average cost, for pricing and total reserves
build = BuildModel(claims, "Cost", name="injuries")
show(build.results.ae_by("DateOfAccident"))
# The total is now right, but A/E climbs from 0.8 to 1.2 over the test period, because costs still
# rise faster than the model expects. For next year's claims, add a trend or refit on recent years.

# %% 2. The range for one claim, for triage: half of claims are below q50, and 9 in 10 below q90
quantiles = FitQuantiles(build.train, [0.5, 0.9])
coverage = EvaluateModel(quantiles, build.test)
show(coverage.coverage_by("Gender"))

# %% 3. The extremes, for limits and reinsurance. This is about all claims, not each one
# These are in the money of 1988 to 1999. Adjust the claims for inflation first in real use.
severity = FitSeverity(build.train)
show(severity.large_claims())

# %% Side by side for five new claims
new = build.test.frame.head(5)
expected = pl.Series("average", build.model.predict(new))
known = new.select("Age", "WeeklyPay", "ReportDelay", "FirstEstimate", "Cost")
show(pl.concat([known.with_columns(expected), quantiles.predict(new)], how="horizontal"))
