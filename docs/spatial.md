# Location

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Risk often changes from place to place. Add `+ spatial` to any engine (type of model), and it learns a smooth pattern over
latitude and longitude:

```python
comparison = CompareModels(train, ["glm", "glm + spatial", "xgboost"])
model = FitModel(train, "glm + spatial")

postcodes = policies.unique("postcode").select("postcode", "lat", "long")
postcodes.with_columns(model.place_effect(postcodes))  # a relativity for each postcode
```

A relativity is a multiplier: 1.2 means 20% more than the average.

Each row needs a latitude and a longitude in degrees. The centre of its postcode is enough. The columns are found by name,
such as `lat` and `long`. If yours have other names, pass them:

```python
FitModel(train, "glm", params={"spatial": {"columns": ["y_coord", "x_coord"], "method": "kriging"}})
```

**A full analysis:** [`house_prices.py`](../examples/house_prices.py).

## What it does

1. It fits the engine without the coordinates.
2. It fits a surface to what the engine misses at each place. A surface gives a value for every point on the map. For counts
   and amounts, that value is a multiplier.

| `method` | The surface | Suits |
| --- | --- | --- |
| `"thin plate"` | The smoothest surface that follows the data | Gradual change over a region |
| `"kriging"` | Treats nearby places as alike, up to a distance learned from the data | Local differences, such as towns |

By default both are tried. The method, and how smooth the surface is, are chosen by predicting whole places that were left
out of the fit. If neither method helps there, no surface is added, and the engine gets the coordinates back. If you name a
method, it is always added.

## Reading the maps

```python
model.plot_places(train, by="postcode").save("places.html")  # where risk is higher. Search and zoom
results = EvaluateModel(model, test)
results.plot_places()  # where the model still misses
```

The numbers are in `results.ae_by_place()`, and in `.table` of either chart.

**`results.plot_places()`** compares actual with expected on a map:

- **It works for any model** if the data has a latitude and a longitude. Use it on a generalised linear model (GLM) without
  location to see whether it needs one.
- **It divides the map into parts with equal exposure,** because one postcode rarely has enough claims to judge. Exposure is
  how much each row counts for, such as years insured. The number of parts suits the data, up to 40. Change it with
  `parts=20`.
- **Pale places could be chance.** Their 95% range includes no difference. A title names a miss only if it is too large to
  be chance, allowing for how many parts there are.
- **To use your own places,** name the column: `results.plot_places("region")` draws one dot for each.

**`model.plot_places()`** shows the surface. Without data, it shows the places that the surface was built on, up to 200. The
multiplier for one place has no range. The subtitle says how well the whole surface did on places left out.

**To shade areas in either chart,** you need the shapes, which the toolkit does not include. Pass a GeoJSON file or a
geopandas table, in degrees. `by` is then the property in that file that names each area:

```python
results.plot_places(areas="postcodes.geojson", by="POA_CODE")
```

Your data needs no matching column, because each row goes to the area that contains its location. Areas with no data are
hatched.

## When it helps

**Use it mainly with a GLM,** which cannot otherwise follow a pattern on a map. The table shows the share of deviance
explained on 163,000 Belgian motor policies, over five folds. This is the share of prediction error that a model removes,
compared with predicting the average for every row:

| Model | Postcodes not in training | Random folds |
| --- | --- | --- |
| `glm` without location | 3.0% | 3.0% |
| `glm` with latitude and longitude | 3.2% | 3.3% |
| `glm + spatial` | 3.5% | 3.6% |
| `xgboost` with latitude and longitude | 3.5% | 3.7% |

This is one portfolio. The gain of `glm + spatial` over the GLM without location is 0.5 points (0.3 to 0.7). XGBoost gained
nothing clear from a surface.

## What to know

- **Leave the postcode itself out,** with `exclude="postcode"`. When it was a factor beside the surface, it took the place
  of the pattern. The GLM then explained only 3.1% on random folds.
- **It shows where claims differ, not why.** A surface can stand in for income or traffic, so check that you are allowed to
  set prices with it.
- **Outside the training area,** a place is treated like the nearest point on the edge of a box drawn around that area. A
  row with no location gets the average.
- **The map is treated as flat,** which distorts distances over a whole continent.
- **Detail is limited.** The surface is built from at most 200 places. If the data covers a country, differences within a
  city are blurred.
- **It takes longer,** because the engine is fitted four more times.

The reasons for these choices are in the [design notes](design/spatial.md).
