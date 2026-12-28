# Explaining a model

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Use these methods to see which features matter most, and what each one does to the prediction:

```python
model.plot()  # which features matter most
model.plot_effect("DrivAge")  # the effect of one feature, above the exposure
model.plot_effect("DrivAge", train)  # the same for any engine, worked out from its predictions
model.plot_interaction()  # the strongest pair, or name one or both of its features
model.plot_prediction(test.frame[0])  # why one row got its prediction, step by step
show(model.terms)  # the numbers
```

`plot_effect` draws a curve for numbers, and dots for groups. The effect is usually a relativity, which is a multiplier: 1.2
means 20% more. In a generalised linear model (GLM), that is compared with the feature's most common level. Exposure is how
much each row counts for, such as years insured.

**An effect is not a cause.** See [Possible causes](causes.md).

## What works with each engine

An engine is a type of model.

| Engine | What works |
| --- | --- |
| `glm`, `gam`, `ebm`, `iblm` | Everything, because these models are made of separate effects. `terms` lists the effects |
| The rest, except `mean` | `plot`, and `plot_effect` if you pass data. `terms` lists importance |
| [`glm then xgboost`](combining.md) and other combinations | The same as the rest. `model.parts` gives each part, with everything that it offers alone |
| Any with [`+ interactions`](interactions.md), and `ebm` | `plot_interaction` |

## Reading the results

- **To compare engines, pass data to `plot_effect`.** A GLM and XGBoost are then measured in the
  same way. The method is called accumulated local effects. It looks only at small moves from where each row already is. So
  it never needs the price of an 18-year-old with 20 years of driving, as the common alternative, partial dependence, does.
- **Effects in `terms` depend on the target.** For counts and skewed amounts, they are relativities. For yes or no targets,
  they are odds ratios. For a `gaussian` target, they add up instead, so `coefficient` is an amount in units of the target.
- **Only the generalised additive model (GAM) has a range for its effects.** Charts of the other engines say that they have
  none.
- **Importance is a share of what this model does,** not of what drives the target in reality. Each kind of engine measures
  it differently. So compare the order of features between engines, not the percentages.
- **A curve can run off the chart** at an end with under 0.25% of the exposure. The numbers are in `chart.table`.

## GAM: how sure is each effect?

```python
model = FitModel(train, "gam")
model.terms.filter(pl.col("feature") == "DrivAge")
```

| Column of `terms` | Meaning |
| --- | --- |
| `relativity` | Effect relative to the average, at a few points on each curve and for each level |
| `relativity_low`, `relativity_high` | An approximate 95% range |
| `degrees_of_freedom` | How much the feature is used. About 0 is not at all, 1 is a straight line, and more is a curve |
| `importance` | Share of the model's total effect. Add it up by feature |

Each range is for one feature, given the others in the model. It ignores customers with several rows, and the choice of
features, so it is too narrow when either matters. Outside the training range, curves stay level.

## IBLM: what does the GLM miss?

`iblm` (interpretable boosted linear model) fits a GLM, then uses XGBoost to correct it. It shows each GLM relativity before
and after the correction. The correction is divided among the features with SHAP values, a method that shares out a
prediction between the features behind it. `plot_corrections` draws the result:

```python
model = FitModel(train, "iblm")
model.plot_corrections("VehAge")  # without a name, the feature that the GLM misses most
model.terms.filter(pl.col("feature") == "VehAge")
```

| Column of `terms` | Meaning |
| --- | --- |
| `glm_relativity` | The GLM's own relativity, the same as `FitModel(train, "glm")` gives |
| `relativity` | The relativity after the average correction for that level |
| `varies_from`, `varies_to` | The middle 80% of rows at that level, after each row's own correction |
| `importance` | Share of the whole correction. Add it up by feature to see where the GLM misses most |

- **Look for a wide gap between `varies_from` and `varies_to`.** It means that the level's effect depends on other features,
  or on where a value falls between two points of the GLM's curve. For example, new cars in French motor claims have a
  relativity of 2.8, but it runs from 2.0 to 4.6. So a new car needs an [interaction](interactions.md), not a different
  factor. This gap is not a confidence interval.
- **Do not use the `relativity` column as a rating table.** It leaves out what differs between rows, and that is where most
  of the improvement is. On French test data, the whole model explained 8.6% of deviance (prediction error). Those
  relativities alone explained 5.1%, and the GLM 5.3%.

The reasons for these choices are in the design notes on [charts of effects](design/effects.md), the [GAM](design/gam.md)
and [IBLM](design/iblm.md).
