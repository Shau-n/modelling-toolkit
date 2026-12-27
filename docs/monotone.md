# One-way effects

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Hold a feature to one direction, so that raising it never lowers the prediction, or never raises it:

```python
one_way = {"BonusMalus": "increasing", "VehPower": "increasing"}
model = FitModel(train, "xgboost", monotone=one_way)
comparison = CompareModels(train, ["glm", "xgboost"], monotone=one_way)

model.monotone  # what it was held to
```

It is off unless you ask, and only the features you name are held. `BuildModel` and `FitQuantiles` take it too.
It works with every engine, including [your own](engines.md), and with what `+` adds.

<img src="images/one_way.png" width="700" alt="The effect of bonus-malus in XGBoost, free and held to increase">

**The promise is for every row,** not only on average: whatever its other features, moving a held feature the way
you named never moves the prediction the other way.

## When to use it

- **When people will see the effect.** A customer whose record improves should not pay more for it.
- **When you know the direction, and the data is thin.** In simulations of 800 rows where the direction was right, the
  error in the predictions of XGBoost and LightGBM about halved, and the GLM's fell by a quarter. With plenty of data,
  the model finds the direction by itself, and there is little to gain.

**Do not use it to hide a pattern you do not like.** If the data disagrees, the curve goes flat there, and predictions
on both sides are wrong. Compare the model with a free one first:

```python
CompareModels(
    train,
    {"free": "xgboost", "held": ("xgboost", {"monotone": {"BonusMalus": "increasing"}})},
).plot()
```

A model's own `monotone` replaces the shared one, and `{"monotone": False}` frees it.

## What it costs

Deviance explained, over three folds with one fit each:

| Data, and what was held | `glm` | `xgboost` | `lightgbm` | `iblm` |
| --- | --- | --- | --- | --- |
| Motor claims, 200,000 policies: bonus-malus, density, vehicle power | 4.8% to 4.7% | 5.8% to 5.4% | 5.7% to 5.3% | 5.6% to 4.8% |
| Miami house prices: living area, land, quality, age | 90.6% to 90.6% | 94.7% to 93.9% | 94.6% to 93.8% | 95.0% to 94.3% |
| Workers' compensation, 20,000 claims: first estimate, wages | 34.4% to 34.6% | 35.5% to 37.2% | 32.9% to 32.1% | |

- **The cost depends on the feature.** All of XGBoost's loss on motor claims comes from bonus-malus. Holding vehicle
  power cost nothing. So hold features one at a time, and keep those that are cheap or that you need.
- **Workers' compensation is noisy,** so only XGBoost's gain there is larger than chance.
- **Fitting takes about as long as before** for these engines.

## How each engine keeps it

| Engine | How |
| --- | --- |
| `glm`, `gam` | Finds the best curves that go one way. If the free curves already do, they do not change |
| `xgboost`, `lightgbm`, `catboost` | The library refuses any split that would break it |
| `iblm` | Both the GLM and its correction go one way. This is stricter than it needs to be, so it costs the most |
| `ebm` | The curve is corrected after fitting, and held features are left out of pairs |
| `neural_network`, `tabm` | A held feature adds steps that cannot be negative, and their size depends on the others |
| `kumo`, `tabicl`, `tabfm`, `bayesian_network`, your own | Corrected when it predicts, at up to three features |
| [Joined engines](combining.md) | Every part keeps it, so the whole does, within a plain `limit` too |

- **Those corrected when they predict are slower to score,** because each row is predicted at 15 values of one held
  feature, or at 49 or 64 combinations of two or three.
- **Every finished model is tried.** Each held feature is moved through its range on up to 200 training rows, and the
  fit stops if a direction is broken. A note says if a held feature has almost no effect left, which often means that
  the data points the other way.

## What it does not do

- **Categories cannot be held.** If the levels have an order, add a column with their position as a number.
- **Missing values are free.** A row with no value is predicted as the engine sees fit.
- **"All else equal" is the promise.** If two columns move together in practice, such as age and years of driving, one
  that is free can still move the prediction the other way.
- **Features made from others.** `+ features` skips any that use a held column, and `+ spatial` refuses to hold a
  coordinate. If you name a feature yourself, such as a ratio, hold the ratio and not its parts.
- **A limit of your own.** A [function](combining.md#a-limit-of-your-own) that could turn a direction round is refused
  before the fit, such as one that ignores large corrections. A plain limit is not, unless it more than doubles
  amounts that can be negative.
- **Only predictions are held.** `chance_above` can still move the other way, because how far results stray also depends on
  the prediction.
- **`+ tails` corrects less.** At the end of a held feature it may only add to the direction, and a held feature does
  not divide other tails into groups.
- **`+ interactions` may find less,** because a pair with a held feature must keep the direction too. In engines other
  than the GLM and GAM, the pair has to keep it by itself.
- **The GAM's intervals are only approximate,** because they do not allow for the direction.

[Why it works this way](design/monotone.md).
