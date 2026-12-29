# Models

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

An engine is a type of model, such as a GLM or XGBoost. This guide shows how to choose an engine, compare it with
others, change its settings and score new data. To check the model you chose, see [Testing](testing.md). To see what it
does, see [Explaining](explaining.md).

## Which engine

**Start with `glm` and `xgboost`.** The first is a rating table you can explain. The second is usually about as
accurate as anything else.

| Engine | Use it for | Explains | Time | Install |
| --- | --- | --- | --- | --- |
| `glm` | A relativity for each level | 4.9% | 8 s | |
| `gam` | The same, with smoother curves and a 95% range for every effect | 5.0% | 75 s | |
| `xgboost` | Accuracy on most data | 6.5% | 1.5 min | |
| `iblm` | Seeing what your GLM misses. A GLM that XGBoost corrects | 6.5% | 3 min | |
| `lightgbm` | Accuracy on larger data | 6.7% | 2 min | `boosting` |
| `catboost` | Smaller data, or categories with many levels | | 15 min | `boosting` |
| `ebm` | Accuracy close to boosting, from curves you can read | 6.1% | 6 min | `boosting` |
| `kumo` | The best accuracy on small data, or a quick test of how much the features can explain | 6.1% | 8 to 11 min | `neural` |
| `tabicl` | A second opinion to `kumo`, from another pretrained network | | | `neural` |
| `tabfm` | **Research only.** Its licence forbids commercial use | | | `neural` |
| `neural_network`, `tabm` | A second opinion that is not made of trees | 5.8% | 7 min | `neural` |
| `bayesian_network` | Seeing how features depend on one another, not accuracy | 3.6% | under 20 s | |
| `mean` | No factors. Added to every comparison, to show what a model with factors adds | 0% | | |

"Explains" is the share of prediction error (deviance) removed. "Time" is for five folds, which are five fits that each
leave out a different part of the data. Both are measured on 406,808 French motor policies with the
defaults. Claims with no recorded cost are left out, because they seem to create false patterns. With them, as
in some other guides, every engine explains more: 5.3% for the GLM and 8.3% for XGBoost. CatBoost was
only measured that way (8.2%). The 5.8% is for `neural_network`. `tabm` had not finished after 20 minutes with one fit,
so keep it for smaller data.

Where an extra is named, install it with, for example, `uv sync --inexact --extra neural`. `--inexact` keeps the extras
you already have. `list_engines()` shows every engine and whether it is installed. All of them take exposure and
all five distributions, and only `tabfm` is likely to need a graphics card.

**What to know about each:**

- **GLM** (generalised linear model). It fits curves to numbers, and pulls levels with little data towards the average,
  as credibility does. That pull makes the usual standard errors and p-values invalid, so it has none. Judge factors by
  actual vs expected on the test set.
- **GAM** (generalised additive model). A GLM that chooses its own smoothness and credibility. Prefer it when a target
  varies a lot by chance: on 14,968 French claims, the GLM predicted cost worse than a flat average (-2.0%), and the GAM
  matched it. On small yes or no data, compare both.
- **Boosting engines and networks** average five fits, so that the result depends less on the random seed.
  `params={"fits": 1}` is 2 to 5 times faster.
- **IBLM** (interpretable boosted linear model) is slow on large yes or no data, because XGBoost has no quick way to
  start from a GLM there.
- **EBM** (explainable boosting machine) adds up one curve for each feature, and a surface for the strongest pairs.
  `{"interactions": 0}` leaves the pairs out.
- **`kumo`, `tabicl` and `tabfm`** are pretrained networks. See [below](#pretrained-networks).
- **The Bayesian network** finds which feature each one depends on. To use the network [suggested from the
  data](causes.md), pass `{"edges": SuggestCauses(train).edges}`, or list your own pairs.

All of their licences allow commercial use, except that of `tabfm`.

## Pretrained networks

`kumo`, `tabicl` and `tabfm` were each trained once, on millions of invented tables. They are not fitted to your data.
They read up to 10,000 of your training rows beside each new one, and predict it from them.

| Engine | Made by | Download | Commercial use |
| --- | --- | --- | --- |
| `kumo` | NVIDIA | 110 MB | Yes |
| `tabicl` | Inria (TabICLv2) | 110 MB | Yes |
| `tabfm` | Google | 6.6 GB | **No** |

**Of these, try `kumo` first, especially with fewer than about 10,000 rows.** Points of deviance explained on unseen
rows, against `xgboost` with its defaults:

| Training rows | Datasets | `kumo` better | Clearly better | Clearly worse | Average gain |
| --- | --- | --- | --- | --- | --- |
| Up to 5,000 | 20 | 18 | 16 | 0 | 4.6 |
| Up to 30,000 | 10 | 9 | 6 | 0 | 0.9 |

- **Combine `kumo` with `xgboost` only on larger data.** With up to 5,000 rows, their average did a point worse than
  `kumo` alone. With 30,000 it was about level with `kumo`, and clearly better than `xgboost` on 8 of 10.
- **With more than 10,000 rows of amounts or yes or no answers, try `{"rows": 30000}`.** It gained up to 2.4 points on
  four datasets, and took about five times as long. It did not help claim counts, whose sample already holds the claims.
- **`tabicl` never clearly beat `kumo`,** alone or averaged with it. Use it to see whether two networks agree.
- **`tabfm` is for research and internal tests.** Its licence does not allow its results to be used in commercial
  decisions or work for clients. It stops until you pass `params={"accept_license": True}`, or
  `"tabfm.accept_license"` in a combination. We have not run its real weights, so its accuracy here is unknown.
- **A saved model contains the training rows it reads.** Treat the file as you would the data.
- **They are hard to explain,** so use them as a benchmark for a filed price. Their results on the training rows look
  better than they are.
- **The network's weights are not in a saved model.** Another computer downloads them when it first scores.
- **If a download hangs on a company network,** set the environment variable `HF_HUB_DISABLE_XET=1`, which uses
  Hugging Face's ordinary address. `HF_HUB_OFFLINE=1` uses only what is already downloaded.
- **They can predict quantiles too.** See [Quantiles](quantiles.md#choosing-an-engine).

## Add to an engine

Each of these works with any engine, as in `"glm + interactions"`, and they can be combined. Compare the engine
with and without it, and keep the plain one unless the gap is clear.

| Add | What it does | Try it with |
| --- | --- | --- |
| [`+ interactions`](interactions.md) | Finds up to five pairs of features that matter together | A GLM |
| [`+ features`](features.md) | Finds ratios, group comparisons and target averages | A GLM, on data other than motor |
| [`+ spatial`](spatial.md) | Adds a smooth effect of latitude and longitude | A GLM |
| [`+ tails`](tails.md) | Corrects the ends of features, the largest losses and the chance of extreme results | A GLM |
| [`+ tuning`](tuning.md) | Searches for better settings | The engine you have chosen, or a GLM on categories with many detailed levels |

## Combine engines

`"glm then xgboost"` corrects one model with another, and `"glm and xgboost"` averages them. Everything else in the
toolkit treats the result as one model. See [Combining models](combining.md).

## Reading a comparison

```python
comparison = CompareModels(train, ["glm", "xgboost"])
comparison.plot()
model = comparison.fit()  # the best, or name another: comparison.fit("glm")
```

```
xgboost: explains 8.3%, A/E 0.999
glm: explains 5.3%, A/E 1.000, 3.1 points behind (2.9 to 3.3)
mean: explains 0.0%, A/E 1.000, 8.3 points behind (8.0 to 8.7)
xgboost is clearly the best of these.
```

- **"Explains"** is the share of the `mean` model's deviance that is removed, on rows the model was not fitted
  on. A few percent is normal for claim frequency.
- **The range** is an approximate 95% range for the gap to the best. If it includes zero, there is no clear
  difference, and the simpler model is a reasonable choice. It does not cover the variation from refitting on
  other data, so treat a small lead with caution.
- **If there are dates,** each fold trains on the past and scores the next period.
- **`comparison.by_seen()`** shows whether a model is only better on customers whose other rows it was fitted on.

[Four charts](charts.md#comparing-models) show which model is best, whether it is better in every fold, which model is
right where two disagree, and how many prices would change. To read them:

- **In `plot()`,** a bar that reaches the dashed line means that the model may be as good as the best. `mean` is
  left out when every model clearly beats it.
- **In `plot_double_lift("xgboost", "glm")`,** look at the two ends, where the models disagree most. The better one is
  closer to actual. A model outside the bar at an end is unlikely to be right there.
- **`plot_differences()` says how much changes, not which model is right.** It counts rows, so a policy of one month
  counts as much as one of a year. Use `beyond=0.05` to count changes of more than 5% instead of 10%.

## Using the model you tested

The training set is 60% of the data. When testing is finished, fit the same model on all of it:

```python
final = build.model.refit(build.data)  # or model.refit(data), with the data before it was split
final.save("motor.model")
```

It keeps the engine, settings and seed, and any features, pairs and tuning that were found. It tells you how far
predictions moved. On 36 public datasets, a third more training data cut the deviance of unseen rows by about 2% for the
GLM and 5% for XGBoost, and by more on small data.

- **Report the test results of the model that you tested,** not of the new one. No rows are left to test the new one,
  and `EvaluateModel` warns you.
- **Do it last.** If you go on to compare models, compare the ones fitted on the training set.
- **For a new period,** pass the newer data to `refit`. [Check first](testing.md#checking-a-new-period) whether the
  model needs it.

## Changing settings

Name each version. Each is cached by itself, so adding one only fits that one.

```python
comparison = CompareModels(
    train,
    {
        "shallow": ("xgboost", {"max_depth": 3}),
        "deep": ("xgboost", {"max_depth": 8}),
        "no region": ("glm", {"without": "Region"}),  # what does a column add?
    },
)
```

`BuildModel(..., models={...})` takes the same dictionary and fits the winner for you. `comparison.fit` keeps the
settings, distribution and seed that were compared.

- **Settings** can be any of the library's own. A misspelt name stops the fit. The GLM takes `prior_sd`, where a
  smaller value pulls levels closer to the average, and `knot_quantiles`, which sets where its curves can
  bend. It also takes a [`link`](transforms.md#links). `iblm` takes the settings of both of its models.
- **In a combination,** put the engine first, as in `{"xgboost.max_depth": 3}`.
- **Columns** for one model are chosen with `only` or `without`. To leave a column out of everything, use `exclude` in
  `LoadData`.
- **Directions** are set with `monotone`, as in `{"BonusMalus": "increasing"}`, so that raising a feature never lowers
  the prediction. See [One-way effects](monotone.md).
- **The distribution** is inferred from the target. Set it with `objective`: `poisson`, `gamma`, `tweedie`,
  `gaussian` or `binary`. A target with a few whole numbers, such as 1 to 5, stops and asks for it, because
  it could be classes, ratings or counts.

## Scoring new data

```python
model.predict(new_policies)  # the expected total for each row, or per_unit=True for the rate
model.save("motor.model")
model = LoadModel("motor.model")
```

- **Raw data is fine.** You are warned about absent columns, new categories and values outside the training range,
  which are treated like the nearest one in training. Numbers closer to zero than 1e-100, which are almost
  always corrupt, are read as zero in training and scoring.
- **A saved model is one file** that gives the same predictions on Windows and Linux. It contains no pickled code,
  so loading one does not run anything.
