# One-way effects

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

You can hold a feature to one direction. Raising it then never lowers the prediction, or never raises it. This is also
called a monotone constraint. For example, a worse claims record should never lower a price:

```python
one_way = {"BonusMalus": "increasing", "VehPower": "increasing"}
model = FitModel(train, "xgboost", monotone=one_way)
comparison = CompareModels(train, ["glm", "xgboost"], monotone=one_way)

model.monotone  # the directions the model was held to
```

No feature is held unless you name it. `BuildModel` and `FitQuantiles` take `monotone=` too. It works with every engine
(type of model), including [your own](engines.md), and with extras such as `+ tails`.

<img src="images/one_way.png" width="700" alt="The effect of bonus-malus in XGBoost, free and held to increase">

**It holds for every row,** not only on average. Whatever the row's other features are, moving a held feature the way you
named never moves the prediction the other way.

## When to use it

- **When customers or others will see the effect.** A customer whose record improves should not pay more for it.
- **When you know the direction and have little data.** In simulations of 800 rows where the direction was right, the
  prediction errors of XGBoost and LightGBM about halved. Those of the generalised linear model (GLM) fell by a quarter.
  With plenty of data, the model finds the direction by itself, so there is little to gain.

**Do not use it to hide a pattern you do not like.** If the data disagrees with your direction, the effect goes flat
there, and predictions on both sides are wrong. Compare the held model with a free one (a model with no direction set)
first:

```python
CompareModels(
    train,
    {"free": "xgboost", "held": ("xgboost", {"monotone": {"BonusMalus": "increasing"}})},
).plot()
```

If one model in a comparison has its own `monotone`, that replaces the shared one. `{"monotone": False}` frees the model.

## What it costs

The table shows deviance explained, free and then held. Deviance explained is the share of prediction error that the model
removes, compared with predicting the average for every row. The figures are for unseen rows (rows the model was not fitted
on), over three folds with one fit each.

| Data, and the features held | `glm` | `xgboost` | `lightgbm` | `iblm` |
| --- | --- | --- | --- | --- |
| Motor claims, 200,000 policies: bonus-malus, density, vehicle power | 4.8% to 4.7% | 5.8% to 5.4% | 5.7% to 5.3% | 5.6% to 4.8% |
| Miami house prices: living area, land, quality, age | 90.6% to 90.6% | 94.7% to 93.9% | 94.6% to 93.8% | 95.0% to 94.3% |
| Workers' compensation, 20,000 claims: first estimate, wages | 34.4% to 34.6% | 35.5% to 37.2% | 32.9% to 32.1% | |

- **The cost depends on the feature.** On motor claims, all of XGBoost's loss comes from bonus-malus. Holding vehicle power
  cost nothing. So hold one feature at a time, and keep those that cost little or that you need.
- **Workers' compensation claims vary a lot by chance.** Only XGBoost's gain there is larger than chance.
- **Fitting takes about as long as before** for these engines.

## How each engine does it

| Engine | How |
| --- | --- |
| `glm`, `gam` | Finds the best curves that go one way. If the free curves already do, they do not change |
| `xgboost`, `lightgbm`, `catboost` | The library refuses any split that would break the direction |
| `iblm` | Both the GLM and its correction go one way. This is stricter than necessary, so it costs the most |
| `ebm` | Corrects the curve after fitting, and leaves held features out of pairs |
| `neural_network`, `tabm` | A held feature adds steps that cannot be negative. The other features set the size of the steps |
| `kumo`, `tabicl`, `tabfm`, `bayesian_network`, your own | Corrected each time the model predicts, for up to three held features |
| [Combined engines](combining.md) | Every part keeps the direction, so the whole model does too, including within a plain `limit` |

- **Engines that are corrected each time they predict are slower to predict.** Each row is predicted at 15 values of one
  held feature, or at 49 or 64 combinations of two or three.
- **Every finished model is checked.** Each held feature is moved through its range on up to 200 training rows. If a
  direction is broken, the fit stops with an error.
- **A note tells you if a held feature has almost no effect left.** This often means that the data points the other way.

## Limits

**What cannot be held:**

- **Categories.** If the levels have an order, add a column with their position as a number, and hold that.
- **Missing values.** The engine is free to predict anything for a row with no value.
- **Features that move together.** The direction holds only if every other feature stays the same. Suppose that you hold
  age but not years of driving. Both rise together in practice, so years of driving can still move the prediction the
  other way.
- **Chances.** Only predictions are held. `chance_above` can still move the other way, because how far results stray from
  the average also depends on the prediction.

**How it affects other options:**

- **`+ features`** (features made from others) skips any that use a held column. If you name one yourself, such as a ratio,
  hold the ratio and not its parts.
- **`+ spatial`** refuses to hold a coordinate.
- **`+ tails`** corrects less. At the end of a held feature, it can only add to the direction. A held feature does not
  divide other tails into groups.
- **`+ interactions`** may find less, because a pair with a held feature must keep the direction too. In engines other than
  the GLM and GAM (generalised additive model), the pair has to keep it by itself.
- **[A limit function of your own](combining.md#a-limit-of-your-own)** is refused before the fit if it could reverse a
  direction. An example is a function that ignores large corrections. A plain `limit` is allowed, unless it more than
  doubles amounts that can be negative.
- **The GAM's ranges** are only approximate, because they do not allow for the direction.

The reasons for these choices are in the [design notes](design/monotone.md).
