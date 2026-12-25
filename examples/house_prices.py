"""Add location to a model you can explain, and see how close it gets to one you cannot.

    uv run python examples/house_prices.py

Data: 13,932 houses sold in Miami in 2016. Nothing here is specific to insurance.
"""

# %% Setup
from example_data import miami_houses

from modelling_toolkit import CleanData, CompareModels, EvaluateModel, LoadData, SplitData, show

houses = LoadData(miami_houses(), "sale_prc", name="houses")
train, test, holdout = SplitData(CleanData(houses))

# %% The coordinates are found by name. "+ spatial" turns them into a smooth surface
comparison = CompareModels(
    train,
    {
        "no location": ("glm", {"without": ["latitude", "longitude"]}),
        "glm": "glm",
        "glm + spatial": "glm + spatial",
        "xgboost": "xgboost",
    },
)

# %% XGBoost is still ahead, but the surface closes much of the gap and the GLM stays readable.
# A relativity for each place, which can be mapped or turned into zones
model = comparison.fit("glm + spatial")
results = EvaluateModel(model, test)
places = test.frame.select("latitude", "longitude").head(5)
show(places.with_columns(model.place_effect(places)))

# %% Is any kind of house priced wrongly? Groups that stand out are where to look next
show(results.ae_by_feature().filter("stands_out"))
