# Features

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Add `+ features` to any engine, and it looks for features that improve it:

```python
comparison = CompareModels(train, ["glm", "glm + features", "xgboost"])
model = FitModel(train, "glm + features")
model.added_features  # ['longitude * latitude', 'totalRooms / population', ...]
```

`BuildModel(..., models=["glm", "glm + features", "xgboost"])` works too. Compare both versions, and keep
the plain one if there is no clear difference. `glm + features + interactions` adds features first, then
[interactions](interactions.md), which can use them.

## What it can add

| Written as | Meaning | Example |
| --- | --- | --- |
| `a / b`, `a - b`, `a + b`, `a * b` | Arithmetic on two numbers | `power / weight` |
| `a relative to b` | A number against its average in each group of `b` | `VehAge relative to VehBrand` |
| `average target by a and b` | The average target of each combination, credibility weighted | `average target by hour and season` |

At most 10 are added, one for each pair of columns. Boosting engines do not try target averages, because
trees group categories for themselves and did worse with them.

## Choosing them yourself

List the ones you want, or start from what was found and edit it:

```python
model = FitModel(train, "glm", params={"features": ["power / weight", "bmi relative to sex"]})
```

`average target by a` works with any number of columns. Only columns that the model may use are
accepted, so an excluded column cannot come back this way. For anything else, such as `log(a)` or a
flag, [add the column yourself](data.md#adding-your-own-features).

## When it helps

Try it with the GLM on general data. For XGBoost it usually changes nothing, so it is rarely worth the
extra time. The other engines can use it too, but how much it helps them has not been measured.

Each of 46 general datasets was split five ways, with up to 6,000 training rows. This compares the
deviance on unseen rows, averaged over the five, with the same engine without added features:

| Engine | Over 1% better | About the same | Over 1% worse | Average deviance |
| --- | --- | --- | --- | --- |
| GLM | 17 | 25 | 4 | 8.7% lower |
| GLM with [interactions](interactions.md) | 14 | 29 | 3 | 6.0% lower |
| XGBoost | 5 | 41 | 0 | 2.2% lower, but 0.1% without the best three datasets |

On 9 insurance sets of 18,000 to 413,000 rows, added features changed no set's average
deviance by as much as 0.1%. The GLM was tested on five splits, and the other two on one.

The settings were chosen on 68 other datasets, but an earlier run on these 46 exposed a flaw that is now
fixed, so the figures are slightly flattering.

French motor claims show why the target matters. The share of deviance the GLM explains, averaged over
three splits:

| Target | GLM | + features | + interactions | Both |
| --- | --- | --- | --- | --- |
| `ClaimNb` as published | 5.3% | 6.4% | 6.9% | 7.2% |
| Only claims with a recorded cost | 4.8% | 5.1% | 5.3% | 5.3% |

Most of the gain on the published column comes from claims with no recorded cost, so it is a quirk of
the data and not risk.

The GLM usually takes 6 to 15 times as long to fit, and XGBoost about twice as long.

- **Look at what was added.** A feature can help and still make no sense, such as a postcode multiplied
  by a room count. Drop it from the list and refit.
- **A leaked column makes leaked features.** Settle any "Decision needed" lines first.
- **Relativities get harder to explain.** `average target by a and b` is a rating factor in its own right.

## How it avoids fooling itself

- **It looks for what the engine misses.** The engine first predicts rows it has not seen. A feature is
  kept only if it explains the errors that remain, on other unseen rows, by more than chance would.
- **No row sees its own target.** Averages of the target come from other rows while fitting.
- **`CompareModels` repeats the whole search in every fold,** so its scores include the cost of
  choosing badly.
- **Features are saved with the model,** and rebuilt from raw data when you call `predict`.
