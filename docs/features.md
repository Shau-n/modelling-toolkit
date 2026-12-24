# Features

Add `+ features` to an engine, and it looks for features that improve it:

```python
comparison = CompareModels(train, ["glm", "glm + features", "xgboost"])
model = FitModel(train, "glm + features")
model.added_features  # ['longitude * latitude', 'totalRooms / population', ...]
```

`BuildModel(..., models=["glm", "glm + features", "xgboost"])` works too. Compare both versions, and keep
the plain one if there is no clear difference.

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

Mostly for the GLM. Tested on data that was not used to choose the settings, although an
earlier run on it exposed a flaw that is now fixed:

| Data | GLM | XGBoost |
| --- | --- | --- |
| 46 general datasets, up to 6,000 rows each | Better on 23, worse on 2 | Better on 8, worse on 3 |
| Average change in deviance | 9% lower | 2% lower |
| 9 insurance sets, 18,000 to 413,000 rows | Better on 2, no features found on 7 | No features found on any |

On French motor claims, which did guide the settings, the GLM went from explaining 5.3% to 6.4% of the
deviance on unseen policies.

For the GLM, fitting usually takes 5 to 7 times as long, which is still seconds on most
data. XGBoost takes about twice as long.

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
