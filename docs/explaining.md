# Explaining a model

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

See what each feature does to the prediction, and which matter most.

```python
model.plot()  # which features matter most
model.plot_effect("DrivAge")  # a relativity curve, or dots for groups, above the exposure
model.plot_effect("DrivAge", train)  # the same for any engine, worked out from its predictions
model.plot_interaction()  # the strongest pair, or name one or both of its features
model.plot_prediction(test.frame[0])  # why one row got its prediction, step by step
show(model.terms)  # the numbers
```

| Engine | What works |
| --- | --- |
| `glm`, `gam`, `ebm`, `iblm` | Everything, because they state their own effects. `terms` lists them |
| The rest, except `mean` | `plot`, and `plot_effect` if you pass data. `terms` lists importance |
| [`glm then xgboost`](combining.md) and other combinations | The same as the rest. `model.parts` gives each part, with all that it offers alone |
| Any with [`+ interactions`](interactions.md), and `ebm` | `plot_interaction` |

- **Pass data to compare engines,** so that a GLM and XGBoost are measured in the same way. The method is accumulated
  local effects, which only ask about small moves from where each row already is. So it never needs the price of an
  18-year-old with 20 years of driving, as partial dependence does.
- **Effects in `terms`** are relativities for counts and skewed amounts, and odds ratios for yes or no targets. For a
  `gaussian` target they add up instead, so `coefficient` is an amount in units of the target.
- **Only the GAM has a range for its effects.** Charts of the rest say that they have none.
- **An effect is not a cause.** See [Possible causes](causes.md).
- **Importance is a share of the model, not of the truth,** and each kind of engine measures it differently. Compare
  the order of features between engines, not the percentages.
- **A curve can run off the chart** at an end with under 0.25% of the exposure. The numbers are in `chart.table`.

## GAM: how sure is each effect?

```python
model = FitModel(train, "gam")
model.terms.filter(pl.col("feature") == "DrivAge")
```

| Column of `terms` | Meaning |
| --- | --- |
| `relativity` | Effect relative to the average, at a few points on each curve and for each level |
| `relativity_low`, `relativity_high` | An approximate 95% interval |
| `degrees_of_freedom` | How much the feature is used: about 0 is not at all, 1 is a straight line, and more is a bend |
| `importance` | Share of the model's total effect. Add it up by feature |

The intervals are for one feature, given the others in the model. They ignore repeated customers and the choice of
features, so they are too narrow when either matters. Outside the training range, curves stay level.

## IBLM: what does the GLM miss?

`iblm` shows each GLM relativity before and after XGBoost's correction, which is divided among the features with SHAP
values. `plot_corrections` draws it:

```python
model = FitModel(train, "iblm")
model.plot_corrections("VehAge")  # without a name, the feature that the GLM misses most
model.terms.filter(pl.col("feature") == "VehAge")
```

| Column of `terms` | Meaning |
| --- | --- |
| `glm_relativity` | The GLM's own, the same as `FitModel(train, "glm")` gives |
| `relativity` | After the average correction for that level |
| `varies_from`, `varies_to` | The middle 80% of rows at that level, after each one's own correction |
| `importance` | Share of the whole correction. Add it up by feature to see where the GLM misses most |

- **Look for a wide range.** It means that the level's effect depends on other features, or on where a value falls
  between knots. On French motor claims, new cars have a relativity of 2.8, but it runs from 2.0 to 4.6. So a new
  car needs an [interaction](interactions.md), not a different factor. It is not a confidence interval.
- **Do not file the `relativity` column as a rating table.** It leaves out what differs between rows, which is where the
  gain is. On French test data the whole model explained 8.6%, those relativities alone 5.1%, and the GLM 5.3%.
