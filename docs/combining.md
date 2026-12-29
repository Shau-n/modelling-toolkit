# Combining models

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

You can join two or more engines (types of model, such as `"glm"`) into one model. There are two ways:

- **`then` makes a chain.** Each model corrects the errors of the one before it.
- **`and` makes an average** of the models' predictions.

```python
model = FitModel(train, "glm then xgboost", params={"limit": 0.1})  # stay within 10% of the GLM

comparison = CompareModels(
    train, ["glm", "xgboost", "glm then xgboost", "glm and xgboost and lightgbm"]
)
```

To multiply a model of claim numbers by a model of claim cost, use
[`MultiplyModels`](preparing.md#one-price-from-two-models) instead.

The result is one model. You can predict with it, save it, compare it, tune it and draw its charts, as for any other
model.

## Which to use

| You want | Use |
| --- | --- |
| A price you can explain, with most of its errors corrected | `glm then xgboost`, with a `limit` |
| The same, with the corrections written as relativities (factors such as 1.2 for 20% more) | [`iblm`](explaining.md#iblm-what-does-the-glm-miss) |
| The best accuracy, if you can wait for it | `glm and xgboost and lightgbm` |
| To know if a generalised linear model (GLM) misses anything | `CompareModels(train, ["glm", "glm then xgboost"])` |

**Use a chain to stay close to a GLM, not to get the lowest error.** On 39 public datasets:

- `glm then xgboost` beat the GLM on 26 and lost on 1.
- Against `xgboost` alone, that chain was about level on counts and amounts. It was worse on 11 of 13 yes or no targets.
- The average of `glm`, `xgboost` and `lightgbm` beat `xgboost` alone on 29 and lost on 2.

An average does not always help. On the French motor policies, the best one only matched `lightgbm` alone.

## Correct one model with another

`"glm then xgboost"` fits the GLM, then fits XGBoost to what the GLM misses. For counts and amounts, the correction
multiplies the GLM's prediction. To add more steps, add another `then`.

### Limit the corrections

**`limit` keeps the final prediction near the first model's,** however many steps follow:

| `limit` | The final prediction is |
| --- | --- |
| Left out | Not limited |
| `0.1` | Within 10% of the first model's |
| `(-0.05, 0.1)` | From 5% below the first model's to 10% above it |
| A function | Wherever your function puts it. See [below](#a-limit-of-your-own) |

After the limit is applied, predictions are scaled so that total expected still equals total actual on the training data.
`model.meta["notes"]` says how far the corrections move a typical prediction, and how many predictions the limit holds
back.

**A limit makes the model less accurate.** The table shows deviance explained on 406,808 French motor policies. Deviance
explained is the share of prediction error that a model removes, compared with predicting the average for every row. The
GLM alone explained 4.9%.

| Within 5% | Within 10% | Within 20% | Within 50% | No limit |
| --- | --- | --- | --- | --- |
| 5.2% | 5.4% | 5.7% | 6.1% | 6.3% |

Compare these figures only with each other. A later run gave 6.4% with no limit, and other guides use other runs.

`"glm + interactions then xgboost"` with a limit of 10% explained as much as `"glm then xgboost"` with a limit of 20%.

### A limit of your own

You can pass a function. Its input is the corrected prediction divided by the first model's, so 1.2 means 20% above the
first model. It returns the ratio to use instead:

```python
import math


def ease(ratio):  # gets close to 10% smoothly, and never passes it
    return 1.1 ** math.tanh(math.log(ratio) / math.log(1.1))


model = FitModel(train, "glm then xgboost", params={"limit": ease})
```

| Function | Effect |
| --- | --- |
| `lambda r: min(max(r, 0.9), 1.1)` | The same as `0.1` |
| `ease`, above | Allows nearly all of a small correction, and never more than 10% |
| `lambda r: r**0.5` | Allows about half of every correction, with no maximum |

- **The function must return 1 for a ratio of 1,** and must return ratios above 0. Otherwise the fit stops.
- **It should not fall as the ratio rises.** For example, a function that ignores large corrections can put two similar
  rows in the opposite order.
- **It is stored as numbers, not code.** The function is measured at 2,001 ratios, so the saved model does not need it.

## Average several models

`"glm and xgboost"` predicts a weighted average. By default, the weights are learned on unseen rows, which are rows that
the models were not fitted on. If there are dates, they are learned on the latest rows. The weights stay equal unless
other weights are clearly better.

| `weights` | Effect |
| --- | --- |
| Left out | Learned. This takes about six times as long as fitting each model once |
| `"equal"` | The same weight for each model |
| `[0.7, 0.3]` | Your own weights, in the order of the names |

Averages gain most from models that work differently. Two tree models together gain less than two tree models and a GLM.

## Settings for each part

Put the name of the engine before the setting:

```python
params = {"xgboost.max_depth": 3, "glm.without": "Region", "limit": 0.1}
model = FitModel(train, "glm then xgboost", params=params)
```

`only` and `without` choose the columns that one part uses. If an engine appears twice, its settings go to both.

## Add extras to one part, or to all

- **At the end, `+` applies to the whole model.** For example, `"glm then xgboost + tuning"` tunes both parts together.
- **To add interactions to the last part only, use brackets:** `"glm then (gam + interactions)"`.
- **Only `+ interactions` can go on one part,** as in `"glm + interactions then xgboost"`. The part you can explain then
  does more, and XGBoost has less to correct.
- **Extras at the end come after the limit.** So `+ interactions`, `+ spatial` or `+ tails` can move a price beyond it.

To use both words, add brackets: `"(glm then xgboost) and catboost"`.

## Look inside

```python
model.predict_parts(test)  # each model's prediction, or the price after each step
glm, correction = model.parts  # each part is a model, with its own terms and charts
glm.plot_effect("DrivAge")
correction.plot()  # the features where the GLM needed the most correction
```

- **The first part of a chain is the same model that you would get alone.** For counts and amounts, the parts multiply to
  give the final prediction, before any limit.
- **Only the last column of `predict_parts` includes the limit and any extras at the end.** It is named `expected`.
- **`model.plot()` weights each part.** It uses the part's weight in an average, or how far the part moves predictions in a
  chain.
- **`plot_effect` needs data,** because a combined model has no single table of relativities.

## Before you rely on one

- **Compare it with its parts.** More models are slower, and harder to explain, document and monitor.
- **Try a few limits** as named versions in `CompareModels`. A limit gives up accuracy for stability.
- **Your own engines can be parts too.** Use the [name you gave them](engines.md).

The evidence is in the [design notes](design/combining.md).
