"""Choose rating factors that you can defend: which add something, which stand in, which to drop.

    uv run python examples/choosing_factors.py

Three methods answer this in different ways. Where they agree, the choice is easy.
Data: 678,013 French motor policies.
"""

# %% Setup
import polars as pl
from example_data import french_motor, save_chart

from modelling_toolkit import (
    CleanData,
    CompareModels,
    EvaluateModel,
    LoadData,
    SplitData,
    SuggestCauses,
    show,
)

policies, claims = french_motor()
counts = claims.group_by("IDpol").agg(pl.len().cast(pl.Int64).alias("Claims"))
motor = policies.join(counts, on="IDpol", how="left", maintain_order="left").with_columns(
    pl.col("Claims").fill_null(0)
)
data = LoadData(motor, "Claims", name="factors")
train, test, holdout = SplitData(CleanData(data))

# %% 1. Which columns add information, and which only move with the others?
causes = SuggestCauses(train)
show(causes.drivers)
save_chart(causes.plot(), "motor_causes")

# %% 2. What does the model lose without each one? A clear loss is a reason to keep it
versions = {"all": "glm"}
versions |= {f"no {name}": ("glm", {"without": name}) for name in train.features}
comparison = CompareModels(train, versions)
show(
    comparison.table.select("model", "explained", "behind", "behind_low", "behind_high", "verdict")
)

# %% 3. Area and Density are each spare, but only because the other covers for it. Dropping both
# costs something. Step 1 said so too: "Area is left out, because Density already says what it is".
final = CompareModels(
    train,
    {
        "all": "glm",
        "no Area": ("glm", {"without": "Area"}),
        "no Area or Density": ("glm", {"without": ["Area", "Density"]}),
    },
)
show(final.table.select("model", "explained", "behind", "behind_low", "behind_high", "verdict"))

# %% So drop Area alone, and check that Density covers for it. It does, except in F, the densest and
# smallest, where claims are above what the model expects. That is worth a look before you file it.
results = EvaluateModel(final.fit("no Area"), test)
show(results.ae_by("Area"))
save_chart(results.plot_ae("Area"), "motor_without_area")
