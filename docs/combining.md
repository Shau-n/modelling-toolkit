# Combining models

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Join two or more engines into one model. Use `then` for models that correct each other in turn, and `and` for an
average of them.

```python
model = FitModel(train, "glm then xgboost", params={"limit": 0.1})  # stay within 10% of the GLM

comparison = CompareModels(
    train, ["glm", "xgboost", "glm then xgboost", "glm and xgboost and lightgbm"]
)
```

To multiply a model of claim numbers by a model of claim cost, use
[`MultiplyModels`](preparing.md#one-price-from-two-models) instead.

The result is one model. It predicts, saves, compares, tunes and draws charts as any other does.

## Which to use

| You want | Use |
| --- | --- |
| A price you can explain, with most of its errors corrected | `glm then xgboost`, with a `limit` |
| The same, with the corrections written as relativities | [`iblm`](explaining.md#iblm-what-does-the-glm-miss) |
| The best accuracy, and you can wait for it | `glm and xgboost and lightgbm` |
| To know whether a GLM misses anything | `CompareModels(train, ["glm", "glm then xgboost"])` |

On 39 public datasets, the average of all three beat `xgboost` alone on 29 and lost on 2. `glm then xgboost` beat the
GLM on 26 and lost on 1. Against `xgboost` alone it was about level on counts and amounts, and worse on 11 of 13 yes or
no targets. So choose the chain to stay close to a GLM, not for the lowest error. An average does not always help either: on
the French policies, the best one only matched `lightgbm` alone.

## Correct one model with another

`"glm then xgboost"` fits the GLM, then fits XGBoost to what the GLM misses. For counts and amounts the correction
multiplies the GLM's prediction. Add more steps with another `then`.

**`limit` holds the final prediction near the first model's,** however many steps follow.

| `limit` | The final prediction is |
| --- | --- |
| Left out | Wherever the corrections take it |
| `0.1` | Within 10% of the first model's |
| `(-0.05, 0.1)` | From 5% below to 10% above |
| A function | Wherever your function puts it. See [below](#a-limit-of-your-own) |

The corrections are rebalanced inside the limit, so total expected still equals total actual on the training data.
`model.meta["notes"]` says how far the corrections move a typical prediction, and how many the limit holds back.

A limit gives up accuracy. On 406,808 French motor policies, the GLM explained 4.9% of deviance, and the chain as below. A later run
gave 6.4% with no limit, so compare these with each other and not with other guides:

| Within 5% | Within 10% | Within 20% | Within 50% | No limit |
| --- | --- | --- | --- | --- |
| 5.2% | 5.4% | 5.7% | 6.1% | 6.3% |

With `"glm + interactions then xgboost"`, a limit of 10% explained as much as 20% did without them.

### A limit of your own

Pass a function of the ratio of the corrected prediction to the first model's, so 1.2 is 20% above it. It gives back
the ratio to use:

```python
import math


def ease(ratio):  # nears 10% smoothly, and never passes it
    return 1.1 ** math.tanh(math.log(ratio) / math.log(1.1))


model = FitModel(train, "glm then xgboost", params={"limit": ease})
```

| Function | Effect |
| --- | --- |
| `lambda r: min(max(r, 0.9), 1.1)` | The same as `0.1` |
| `ease`, above | Nearly all of a small correction, and never more than 10% |
| `lambda r: r**0.5` | About half of every correction, with no end |

- **It must leave 1 as it is** and give ratios above 0, or the fit stops.
- **It is stored as numbers, not code,** measured at 2,001 ratios. So the model still loads anywhere.
- **It should not fall as the ratio rises.** A function that ignores large corrections can put two similar rows in the
  opposite order.

## Average several models

`"glm and xgboost"` predicts a weighted average. By default the weights are learned on rows that the models were not
fitted on, or on the latest ones if there are dates. They stay equal unless others are clearly better.

| `weights` | Effect |
| --- | --- |
| Left out | Learned. Takes about six times as long as fitting each model once |
| `"equal"` | The same for each |
| `[0.7, 0.3]` | Yours, in the order of the name |

Models that differ in kind add the most. A tree model with another tree model gains less than one with a GLM as well.

## Settings for each part

Put the name of the engine first:

```python
params = {"xgboost.max_depth": 3, "glm.without": "Region", "limit": 0.1}
model = FitModel(train, "glm then xgboost", params=params)
```

`only` and `without` choose the columns that one part sees. Settings for an engine that appears twice go to both.

## Add to one part, or to all

- **At the end, `+` applies to the whole model.** `"glm then xgboost + tuning"` tunes both together. The last
  part is no exception, so give it interactions with brackets: `"glm then (gam + interactions)"`.
- **Only `+ interactions` can go on one part,** as in `"glm + interactions then xgboost"`. This leaves less for
  XGBoost to correct, and more in the part you can explain.
- **Whatever is added at the end comes after the limit,** so `+ interactions`, `+ spatial` or `+ tails` can
  move a price beyond it.

Use brackets to mix the two words: `"(glm then xgboost) and catboost"`.

## Look inside

```python
model.predict_parts(test)  # each model's prediction, or the price after each step
glm, correction = model.parts  # each is a model, with its own terms and charts
glm.plot_effect("DrivAge")
correction.plot()  # where the GLM needed the most correction
```

- **The first part of a chain is the model you would get alone.** The parts multiply to the final prediction for counts
  and amounts, before any limit.
- **What is added at the end is only in the last column** of `predict_parts`, named `expected`, as is any limit.
- **`model.plot()` weighs each part** by its weight in the average, or by how far it moves predictions in a chain.
- **`plot_effect` needs data,** because a combination has no single table of relativities.

## Before you rely on one

- **Compare it with its parts.** More models are slower, and harder to explain, file and monitor.
- **A limit trades accuracy for stability.** Try a few values as named versions in `CompareModels`.
- **[Your own engines](engines.md) can be parts too,** by name.

The evidence is in the [design notes](design/combining.md).
