"""Start here: a first model in one call, what it tells you, and three things to do with it.

    uv run python examples/first_model.py

Data: 67,856 Australian motor policies. It takes about 10 seconds.
"""

# %% Setup
import polars as pl
from example_data import OUTPUT, australian_motor, save_chart

from modelling_toolkit import BuildModel, LoadModel, show

policies = australian_motor()

# %% One call. Name the target, and leave out anything that is only known after a claim
build = BuildModel(policies, "claims", exclude=["has_claim", "cost"], name="first model")

# %% The summary says that the GLM did best. Read it as a rating table
model = build.model  # any other: build.comparison.fit("xgboost")
show(model.terms)  # a relativity of 1.2 means 20% more claims than the base level

# %% 1. Check it on policies that it has not seen
save_chart(build.results.plot_lift(), "first_model_lift")
show(build.results.ae_by_feature().filter("stands_out"))  # no rows: nothing looks wrong

# %% 2. Share it
OUTPUT.mkdir(exist_ok=True)
build.save_tables(OUTPUT / "first_model.xlsx")

# %% 3. Use it on new policies, now or on another machine
model.save(OUTPUT / "first_model.model")
new = policies.drop("claims", "cost", "has_claim").head(5)
expected = LoadModel(OUTPUT / "first_model.model").predict(new, per_unit=True)
show(new.with_columns(pl.Series("claims_per_year", expected)))
