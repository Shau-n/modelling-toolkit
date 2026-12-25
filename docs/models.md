# Models

## Which engine

| Engine | Use it for | Deviance explained | Time for 5 folds |
| --- | --- | --- | --- |
| `glm` | A model you can explain, with a relativity for each level | 5.3% | 8 s |
| `xgboost` | The default when accuracy matters most | 8.3% | 84 s |
| `lightgbm` | Larger data | 8.5% | 110 s |
| `catboost` | Smaller data, or categories with many levels | 8.2% | 15 min |
| `mean` | No factors. Added to every comparison as the score to beat | 0% | |

Measured on 406,808 French motor policies with the defaults. The boosting engines are usually close,
and their order changes with the data, so start with `glm` and `xgboost`.

- **The GLM** fits curves to numbers, and pulls thin levels towards the average, as credibility does.
  It has no standard errors or p-values, because that pull makes the usual ones invalid. Judge
  factors by actual vs expected on the test set. Add [`+ interactions`](interactions.md) to let the effect
  of one feature depend on another, or [`+ features`](features.md) to look for ratios and group comparisons.
- **The boosting engines** average five fits, so that the result depends less on the random seed.
  Each fit finds its own number of trees.

## Reading a comparison

```
xgboost: explains 8.3%, A/E 0.999
glm: explains 5.3%, A/E 1.000, 3.1 points behind (2.9 to 3.3)
mean: explains 0.0%, A/E 1.000, 8.3 points behind (8.0 to 8.7)
xgboost is clearly the best of these.
```

- **"Explains"** is the share of the `mean` model's deviance that is removed, on rows the model was
  not fitted on. A few percent is normal for claim frequency.
- **The range** is an approximate 95% interval for the gap to the best. If it includes zero, there is
  no clear difference, and the simpler model is a reasonable choice. It does not cover the variation
  from refitting on other data, so treat a narrow win with caution.
- **If there are dates,** each fold trains on the past and scores the next period.

To look closer:

| Use | To see |
| --- | --- |
| `comparison.plot_double_lift()` | Which of two models is right where they disagree |
| `comparison.by_fold()` | Whether a win is consistent |
| `comparison.by_seen()` | Whether a model only wins on customers it already knows |

## Changing settings

Name each version. Each is cached by itself, so adding one only fits that one.

```python
comparison = CompareModels(
    train,
    {
        "shallow": ("xgboost", {"max_depth": 3}),
        "deep": ("xgboost", {"max_depth": 8}),
        "quick": ("xgboost", {"fits": 1}),  # 2 to 5 times faster, but depends more on the seed
    },
)
engine, params = comparison.specifications[comparison.best]
model = FitModel(train, engine, params=params)
```

`BuildModel(..., models={...})` takes the same dictionary and fits the winner for you.

`params` takes any of the library's own settings. The GLM takes `prior_sd`, where a smaller value pulls
levels closer to the average, and `knot_quantiles`, which places the bends in its curves.

**The distribution** is inferred from the target. Set it with `objective`, which can be `poisson`,
`gamma`, `tweedie`, `gaussian` or `binary`. A target with a few whole numbers, such as 1 to 5, stops
and asks for it, because it could be classes, ratings or counts.

## Testing

`EvaluateModel(model, test)` returns `metrics`, `ae_by(column)`, `lift()`, `plot_ae(column)` and
`plot_lift()`. The intervals for A/E are approximate, and unreliable for groups with few claims.

Use the test set to check the model you chose. The holdout is for one last check, so it needs
`final=True`, and each use is logged in the cache folder.

## Scoring new data

`model.predict(frame)` returns the expected total for each row, or the rate with `per_unit=True`. It
accepts raw data, and warns about absent columns, new categories and values outside the training range,
which are treated like the nearest one in training.

`model.save("motor.model")` writes one file, and `LoadModel("motor.model")` reads it on Windows or
Linux with the same predictions. It contains no pickled code, so loading one does not run anything.
