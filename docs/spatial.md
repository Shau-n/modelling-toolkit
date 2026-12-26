# Location

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Add `+ spatial` to any engine, and it smooths over latitude and longitude:

```python
comparison = CompareModels(train, ["glm", "glm + spatial", "xgboost"])
model = FitModel(train, "glm + spatial")

postcodes = policies.unique("postcode").select("postcode", "lat", "long")
postcodes.with_columns(model.place_effect(postcodes))  # a relativity for each postcode
```

Each row needs a latitude and a longitude in degrees. The centre of its postcode is enough. The columns
are found by name, such as `lat` and `long`. If yours are called something else:

```python
FitModel(train, "glm", params={"spatial": {"columns": ["y_coord", "x_coord"], "method": "kriging"}})
```

**A full analysis:** [`house_prices.py`](../examples/house_prices.py).

## What it does

The engine is fitted without the coordinates, and a surface explains what is left at each place. For
counts and amounts, the surface is a multiplier. There are two kinds:

| `method` | The surface | Suits |
| --- | --- | --- |
| `"thin plate"` | The smoothest one that follows the data | Gradual change over a region |
| `"kriging"` | Places are alike up to a distance learned from the data | Local pockets, such as towns |

By default both are tried. The kind, and how smooth it is, are chosen by predicting whole places that were
left out. If neither helps there, no surface is added and the engine gets the coordinates back. Naming
a method always adds it.

## On a map

```python
model.plot_places(train, by="postcode").save("places.html")  # where risk is higher. Search and zoom
results = EvaluateModel(model, test)
results.plot_places()  # where the model still misses
```

| Question | Chart | Numbers |
| --- | --- | --- |
| Where is risk higher? | `model.plot_places(data)` | `.table` of the chart |
| Is there a pattern the model leaves out? | `results.plot_places()` | `results.ae_by_place()` |

- **`results.plot_places()` works for any model,** with or without `+ spatial`, if the data has a latitude and a
  longitude. Use it on a GLM without location to see whether it needs one.
- **It cuts the map into parts with equal exposure,** because one postcode rarely has enough claims to say
  anything. The number of parts suits the data, up to 40. Change it with `parts=20`.
- **Pale places could be chance.** Their 95% range includes no difference. A title names a miss only if it is too
  large to be chance, allowing for how many parts there are.
- **One dot for each place of your own:** `results.plot_places("region")`.
- **Shaded areas** need shapes, which the toolkit does not include. Give either chart a GeoJSON file or a
  geopandas table, in degrees. `by` is then their property that names each area:

  ```python
  results.plot_places(areas="postcodes.geojson", by="POA_CODE")
  ```

  The data needs no matching column, because each row goes to the area that its location is in. Areas with no
  data are hatched.
- **`model.plot_places()` without data** shows the places that the surface was built on, up to 200. One place's
  multiplier has no range. The subtitle says how well the whole surface did on places left out.

## When it helps

Mainly with a GLM, which cannot otherwise follow a pattern on a map. Share of deviance explained on
163,000 Belgian motor policies, over five folds:

| Model | Postcodes not in training | Random folds |
| --- | --- | --- |
| `glm` without location | 3.0% | 3.0% |
| `glm` with latitude and longitude | 3.2% | 3.3% |
| `glm + spatial` | 3.5% | 3.6% |
| `xgboost` with latitude and longitude | 3.5% | 3.7% |

This is one portfolio. The gain of `glm + spatial` over the GLM without location is 0.5 points, with an
approximate 95% interval of 0.3 to 0.7. XGBoost gained nothing clear from a surface, and its two fits
averaged here are fewer than the default.

- **Leave the postcode itself out,** with `exclude="postcode"`. As a factor beside the surface, it took
  the place of the pattern, and the GLM explained only 3.1% on random folds.
- **It shows where claims differ, not why.** A surface can stand in for income or traffic, so check
  that you may rate on it.
- **Outside the training area,** a place is treated like the nearest point on the edge of the box around
  it. A row with no location gets the average.
- **The map is flat,** which distorts distances over a whole continent. At most 200 places anchor the surface, so
  differences within a city are blurred when the data covers a country.
- **It takes longer,** because the engine is fitted four more times. A GLM on 600,000 simulated policies
  took 27 seconds, against 3.
