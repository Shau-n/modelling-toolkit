# Models

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

## Which engine

| Engine | Use it for | Deviance explained | Time for 5 folds |
| --- | --- | --- | --- |
| `glm` | A model you can explain, with a relativity for each level | 5.3% | 8 s |
| `gam` | The same, with smoother curves and an interval for every effect | 5.4% | 75 s |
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
  If categories have many detailed levels, such as occupation or injury, try [`+ tuning`](tuning.md). On workers'
  compensation claims, a stronger pull towards the average raised the GLM from 44.6% to 53.2%.
  With latitude and longitude, add [`+ spatial`](spatial.md).
- **The GAM** is a GLM that sets its own smoothness and credibility. See [below](#the-gam).
- **The boosting engines** average five fits, so that the result depends less on the random seed.
  Each fit finds its own number of trees on part of the data, then is repeated on all of it if there are
  under 50,000 rows or the data has dates.

`list_engines()` shows all of them, with what each is for and whether it is installed.

## More engines

Most of these need an extra install. Without it, the toolkit is as small and quick as before. `--inexact`
keeps the extras that you already have, which `uv` would otherwise remove.

| Engine | Use it for | Install |
| --- | --- | --- |
| `iblm` | Seeing what your GLM misses, and where. A GLM that XGBoost corrects | nothing |
| `ebm` | Accuracy close to boosting, from curves you can read and file | `uv sync --inexact --extra boosting` |
| `kumo` | The best accuracy on small data, or a quick test of how much signal there is | `uv sync --inexact --extra neural` |
| `tabm`, `neural_network` | A second opinion that is not made of trees | `uv sync --inexact --extra neural` |
| `bayesian_network` | Seeing how features depend on one another, not accuracy | nothing |

```python
CompareModels(train, ["glm", "xgboost", "ebm", "kumo"])
```

On the same 406,808 French motor policies, cross-validated with the defaults. "Published" is the claim
count in the public file. "Cleaner" leaves out claims with no recorded cost, which seem to create false
patterns, so trust that column more.

| Engine | Cleaner | Published | Time for 5 folds |
| --- | --- | --- | --- |
| `lightgbm` | 6.7% | 8.5% | 2 min |
| `xgboost` | 6.5% | 8.3% | 1.5 min |
| `iblm` | 6.5% | 8.3% | 3 min |
| `ebm` | 6.1% | 7.5% | 6 min |
| `kumo` | 6.1% | 7.2% | 8 to 11 min |
| `neural_network` | 5.8% | 7.4% with one fit | 7 min |
| `gam` | 5.0% | 5.4% | 75 s |
| `glm` | 4.9% | 5.3% | 8 s |
| `bayesian_network` | 3.6% | 4.6% | under 20 s |

`tabm` had not finished after 20 minutes with one fit, so keep it for smaller data. On 19 public datasets
with 310 to 6,532 training rows, `kumo` beat `xgboost` on 17, `tabm` on 13, and `ebm` and
`neural_network` on 12 each.

All of them take exposure, and all five distributions. None needs a graphics card.

- **IBLM** fits the GLM, then lets XGBoost correct it. See [below](#what-the-glm-misses).
- **EBM** adds up one curve for each feature, and a surface for the strongest pairs. `model.terms` lists
  the curves as relativities to the average. `params={"interactions": 0}` leaves the pairs out.
- **Kumo Tabular** is NVIDIA's pretrained network. It is not fitted. It keeps up to 10,000 training
  rows (`rows`) and reads them beside each new row. So:
  - A saved model contains those rows. Treat the file as you would the data.
  - It needs the internet once, to download about 110 MB from Hugging Face. It is large and hard to
    explain, so use it as a benchmark for a filed price rather than the price itself.
  - Its training figures flatter it, because it remembers its rows. Judge it on unseen data only.
- **TabM** trains 16 networks at once that share most of their weights. `neural_network` is one plain
  network. Both average five fits. `{"fits": 1}` is about 5 times faster.
- **The Bayesian network** finds which feature each one depends on, and drops those that add nothing.
  `params={"edges": [("DrivAge", "BonusMalus"), ("BonusMalus", "Claims")]}` uses your own network,
  and `{"edges": SuggestCauses(train).edges}` the one [suggested from the data](causes.md).

**Licences.** All allow commercial use: InterpretML (EBM) is MIT, TabM and the Kumo code are Apache 2.0,
and the Kumo weights are OpenMDW 1.1.

## The GAM

A generalised additive model is a price made of one factor for each feature, as in a GLM. The data
decides how much each curve bends and how far thin levels move towards the average.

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

- **Prefer it to the GLM** when a target is noisy. On 14,968 French claims, the GLM predicted cost worse
  than a flat average (-2.0%), and the GAM matched it. On small yes or no data, compare both, because either
  can win.
- **The intervals** are for one feature, given the others in the model. They ignore repeated customers and
  the choice of features, so they are too narrow when either matters.
- **Outside the training range,** curves stay level.
- **It is still additive.** Use `gam + interactions` to let one feature's effect depend on another.
- `params={"knot_quantiles": [...]}` changes where curves can bend. There is rarely a need.

## What the GLM misses

`iblm` is an interpretable boosted linear model. Its `terms` show each GLM relativity before and after
XGBoost's correction, which is divided among the features with SHAP values:

```python
model = FitModel(train, "iblm")
model.terms.filter(pl.col("feature") == "VehAge")
```

| Column of `terms` | Meaning |
| --- | --- |
| `glm_relativity` | The GLM's own, the same as `FitModel(train, "glm")` gives |
| `relativity` | After the average correction for that level |
| `varies_from`, `varies_to` | The middle 80% of rows at that level, after each one's own correction |
| `importance` | Share of the whole correction. Add it up by feature to see where the GLM misses most |

- **A wide range is the thing to look for.** It means that the level's effect depends on other features, or
  on where a value falls between knots. On French motor claims, new cars have a relativity of 2.8, but
  it runs from 2.0 to 4.6. So a new car needs an interaction, not a different factor.
- **Do not file the `relativity` column as a rating table.** It leaves out what differs between rows, which is
  where the gain is. On French test data the whole model explained 8.6%, those relativities alone 5.1%, and
  the GLM 5.3%. To put the gain into a table, try [`glm + interactions`](interactions.md).
- **The range is not a confidence interval.** It shows how rows differ, not how sure the model is.
- `params` takes the settings of both models, such as `{"prior_sd": 0.5, "max_depth": 3}`.
- **Large yes or no data is slow,** because XGBoost has no quick way to start from a GLM there.

## Seeing what a model does

```python
model.plot()  # which features matter most
model.plot_effect("DrivAge")  # a relativity curve, or dots for groups, above the exposure
model.plot_interaction()  # the strongest pair, or name one or both of its features
model.plot_corrections("VehAge")  # iblm: the GLM's effect, and the corrected one
model.plot_prediction(test.frame[0])  # why one row got its prediction, step by step
```

| Chart | Works for |
| --- | --- |
| `plot`, which is `plot_importance` | Every engine but `mean` |
| `plot_effect(feature)` | `glm`, `gam`, `ebm` and `iblm`, which state their own effects |
| `plot_effect(feature, train)` | Every engine. The effect is worked out from predictions |
| `plot_interaction` | `ebm`, and any model with [`+ interactions`](interactions.md) |
| `plot_prediction` | `glm`, `gam`, `ebm` and `iblm` |

- **Pass data to compare engines.** `plot_effect("DrivAge", train)` measures the GLM and XGBoost in the same
  way. It uses accumulated local effects, which only ask about small moves from where each row already is.
  So it never needs the price of an 18-year-old with 20 years of driving, as partial dependence does.
- **Only the GAM has a range.** The title names an effect only if its range is clear of chance. The rest have
  no range, and say so. The shading in `plot_corrections` is how rows differ, not how sure the model is.
- **An effect is not a cause,** and one with a strong pair varies. The subtitle names the other feature.
- **A curve can run off the chart** at an end with under 0.25% of the exposure. Its range is often so wide that
  it would flatten the rest. The numbers are in `chart.table`.
- **Importance is a share of the model, not of the truth,** and is measured differently by each kind of engine.
  The subtitle says how. Compare the order of features between engines, not the percentages.

They take the [same options as every chart](charts.md#options). Why they are drawn this way is in
[design/effects.md](design/effects.md).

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

`comparison.by_seen()` shows whether a model only wins on customers it already knows.

### Charts of a comparison

```python
comparison.plot()
comparison.plot_double_lift("xgboost", "glm")  # without names, the best two models
```

| Chart | Question it answers | Its table |
| --- | --- | --- |
| `plot()` | Which model is best, and is it clear? | `table` |
| `plot_folds()` | Is the win consistent, or does it come from one period? | `compare_folds()` |
| `plot_double_lift()` | Which of two models is right where they disagree? | `double_lift()` |
| `plot_differences()` | How many rows would get a different price, and by how much? | `differences()` |

- **Titles name a winner only if it is clear.** Otherwise they say that there is no clear difference, or just
  what is shown.
- **In `plot()`**, a bar that reaches the dashed line means that the model may be as good as the best. `mean`
  is left out when every model clearly beats it, and scores 0% by definition.
- **In a double lift**, look at the two ends, where the models disagree most. The better one is closer to actual.
  A model outside the bar at an end is unlikely to be right there.
- **`plot_differences()` says how much changes, not which model is right.** Use `beyond=0.05` to count changes of
  more than 5% instead of 10%. It counts rows, so a policy of one month counts as much as one of a year.

They take the [same options as every chart](charts.md).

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
model = comparison.fit()  # the best, or name another: comparison.fit("quick")
```

`comparison.fit` uses the settings, distribution and seed of the comparison, so the model is the one that
was compared.

`BuildModel(..., models={...})` takes the same dictionary and fits the winner for you.

`params` takes any of the library's own settings, and stops if a name is misspelt. The GLM takes `prior_sd`, where a smaller value pulls
levels closer to the average, and `knot_quantiles`, which places the bends in its curves. To search for good
values, add [`+ tuning`](tuning.md).

**Effects in `terms`** are relativities for counts and skewed amounts, and odds ratios for yes or no targets. For a `gaussian` target
they add up instead, so `coefficient` is an amount in units of the target.

**To choose columns** for one model, use `only` or `without`. This shows what a column adds:

```python
CompareModels(train, {"all": "glm", "no region": ("glm", {"without": "Region"})})
```

To leave a column out of everything, use `exclude` in `LoadData`.

**The distribution** is inferred from the target. Set it with `objective`, which can be `poisson`,
`gamma`, `tweedie`, `gaussian` or `binary`. A target with a few whole numbers, such as 1 to 5, stops
and asks for it, because it could be classes, ratings or counts.

## Testing

```python
results = EvaluateModel(model, test)
results.plot()  # which features fit worst
results.plot_ae("DrivAge").save("age.png")  # then look at one
```

| Question | Chart | Numbers |
| --- | --- | --- |
| Which features fit worst? | `plot()`, the same as `plot_ae_by_feature()` | `.table` of the chart |
| Does the model fit across a feature? | `plot_ae(column)` | `ae_by(column)` |
| Do two features miss together? | `plot_ae_pair(first, second)` | `.table` |
| Does it still hold? | `plot_over_time()` | `.table` |
| Does it rank risks well? | `plot_lift()` | `lift()` |
| Is it right at every level? | `plot_calibration()` | `.table` |
| How much does it separate risks? | `plot_gini()` | `metrics["gini"]` |
| Is the distribution right? | `plot_residuals()` | `.table` |

- **A/E** is actual divided by expected, so 1.1 means 10% more than the model expected. If the target can be
  negative, charts show actual minus expected instead.
- **The 95% range** is where the true A/E could be, given how much results vary by chance. A faded range
  includes 1. If customers have several rows and the data names them, the range allows for it.
- **Titles only name a miss that chance does not explain.** With 20 bands, about one falls outside its range by
  luck, so a dark range alone proves little.
- **`plot()`** compares the typical gap in each feature with what chance gives. Name other columns to see what the
  model should have used, as in `plot_ae_by_feature(["Broker", "State"])`.
  A ring marks a gap that is less than chance gives. That is no miss, and about one feature in 40 does it by luck.
- **`plot_over_time()`** needs a time column. It uses months, or longer periods if there are over 24. Change
  that with `every="1q"`.
- **`plot_calibration()`** draws the best curve that never falls, so it needs no bins. If it leaves the band, the
  model is too high or too low there.
- **`plot_gini()`** can only be compared between models on the same data. Even a perfect model has a Gini
  below 1.
- **`plot_residuals()`** checks more than the average. For claim counts, points above the line at the right mean
  that repeat claims are more common than Poisson gives. Predictions can still be right on average, but simulated
  totals would vary too little. It does not apply to yes or no targets.

To choose a feature from a list on one web page, worst first:

```python
from modelling_toolkit.charts.html import write_page

worst = results.plot().table["feature"]
write_page("fit.html", {name: results.plot_ae(name) for name in worst}, title="Fit", choose=True)
```

**To see every feature at once,** use `ae_by_feature()`. `stands_out` marks the groups that are further
from what was expected than chance would explain. It allows for how many groups there are, so a model that
is right has about a 5% chance of any.

Use the test set to check the model you chose. The holdout is for one last check, so it needs
`final=True`, and each use is logged in the cache folder.

`results.save_record("motor_record.md")` writes the data, settings, versions and results to one file, with
headings for the purpose, limits and sign-off. See [Australian guidance](professional_guidance.md).

## Scoring new data

`model.predict(frame)` returns the expected total for each row, or the rate with `per_unit=True`. It
accepts raw data, and warns about absent columns, new categories and values outside the training range,
which are treated like the nearest one in training. Numbers closer to zero than 1e-100, which are
almost always corrupt, are read as zero in training and scoring.

`model.save("motor.model")` writes one file, and `LoadModel("motor.model")` reads it on Windows or
Linux with the same predictions. It contains no pickled code, so loading one does not run anything.
