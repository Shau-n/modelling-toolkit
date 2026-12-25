"""See whether extra effort beats the defaults, by adding one thing at a time.

    uv run python examples/defaults_or_more.py

Every option of the toolkit costs time or makes a model harder to explain. This finds out which are
worth it, on 62,474 Swedish motorcycle policies.
"""

# %% Setup
from example_data import swedish_motorcycles

from modelling_toolkit import CleanData, CompareModels, EvaluateModel, LoadData, SplitData, show

policies = swedish_motorcycles()
data = LoadData(policies, "claims", exposure="years", exclude="cost", name="motorcycles")
train, test, holdout = SplitData(CleanData(data))

# %% The defaults, then each extra on its own
comparison = CompareModels(
    train,
    {
        "glm": "glm",
        "glm with its own features": "glm + features",
        "glm with pairs": "glm + interactions",
        "glm, tuned": "glm + tuning",
        "gam": "gam",
        "xgboost": "xgboost",
        "xgboost, shallow": ("xgboost", {"max_depth": 2}),
        "glm without sex": ("glm", {"without": "sex"}),
        "glm on age alone": ("glm", {"only": "rider_age"}),
    },
)
show(
    comparison.table.select("model", "explained", "behind", "behind_low", "behind_high", "verdict")
)

# %% None of the extras helps here, so the default GLM is the one to use. There are only about 430
# claims to learn from. Leaving out sex costs nothing, which matters where the law forbids it.
# On larger data the extras can pay: XGBoost beats the GLM clearly in motor_pricing.py.
results = EvaluateModel(comparison.fit("glm"), test)
show(results.ae_by("rider_age"))
