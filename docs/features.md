# Features

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Add `+ features` to any engine (type of model). It then looks for new features, made from your columns, that improve the
predictions:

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
| `average target by a and b` | The average target of each combination, pulled towards the overall average where there is little data (credibility) | `average target by hour and season` |
| `words of a` | What the common words in free text say about the target | `words of claim_notes` |

At most 10 are added, one for each pair of columns. Boosting engines do not try target averages, because
their decision trees already group categories, and they did worse with target averages.

## Choosing them yourself

List the ones you want, or start from what was found and edit it:

```python
model = FitModel(train, "glm", params={"features": ["power / weight", "bmi relative to sex"]})
```

`average target by a` works with any number of columns. Only columns that the model may use are
accepted, so an excluded column cannot be used this way. The one exception is free text, below. `log of a` and other
[transforms](transforms.md#transforms-as-features) work too. For anything else, such as a flag, [add the column
yourself](data.md#adding-your-own-features).

## Words in free text

Text that rarely repeats, such as claim notes, cannot be a rating factor, so it is left out of models. `+ features` tries
its words with every engine. To add them without a search:

```python
model = FitModel(train, "xgboost", params={"features": ["words of claim_notes"]})
model.words  # each word and its effect, largest first
```

Each common word gets an effect. The effect stays close to zero unless the data is clear. The feature is their sum for
the words in a row. On datasets with useful text it can matter more than any other choice of model:

| Share of deviance explained, unseen rows | GLM | GLM with words | XGBoost | XGBoost with words |
| --- | --- | --- | --- | --- |
| Workers' compensation claim costs | 17% | 20% | 16% | 21% |
| Prices of second-hand goods | 37% | 44% | 38% | 45% |
| Fraudulent job adverts | 5% | 32% | 7% | 33% |
| Shares of news articles | 1.1% | 1.1% | 1.2% | 1.2% |

- **Check when the text was written.** Notes that are added to after the event give away the result, and no test here can
  tell. Read the top of `model.words` for words such as "settled" or "surgery".
- **Leave out names and addresses.** Their words can reveal sex, race or area. Pass `exclude=["insured_name"]` to
  `LoadData`.
- **What is saved:** only words in 20 or more training rows. The model file has those words, but no text.
- **It does not read meaning.** "No fracture" counts as "fracture". Order, spelling mistakes and rare words are ignored.

## When it helps

Try it with the GLM on general data. For XGBoost it usually changes nothing, so it is rarely worth the
extra time. The other engines can use it too, but how much it helps them has not been measured.

Deviance on unseen rows of 46 general datasets with up to 6,000 training rows, against the same engine without
added features:

| Engine | Over 1% better | About the same | Over 1% worse | Average deviance |
| --- | --- | --- | --- | --- |
| GLM | 17 | 25 | 4 | 8.7% lower |
| GLM with [interactions](interactions.md) | 14 | 29 | 3 | 6.0% lower |
| XGBoost | 5 | 41 | 0 | 2.2% lower, but 0.1% without the best three datasets |

On 9 insurance sets of 18,000 to 413,000 rows, no average moved by as much as 0.1%.

- **It takes time.** The GLM usually takes 6 to 15 times as long to fit, and XGBoost about twice as long.
- **A gain can come from the data and not the risk.** On French motor claims as published, the GLM rose from 5.3% to 6.4%.
  Without the claims that have no recorded cost, it rose only from 4.8% to 5.1%.
- **Look at what was added.** A feature can help and still make no sense, such as a postcode multiplied
  by a room count. Remove it from the list and refit.
- **A leaked column makes leaked features.** Settle any "Decision needed" lines first.
- **Relativities get harder to explain.** `average target by a and b` is a rating factor in its own right.

## How it avoids false findings

- **It looks for what the engine misses.** The engine first predicts rows it has not seen. A feature is
  kept only if it explains the errors that remain, on other unseen rows, by more than chance would.
- **No row sees its own target.** Averages of the target come from other rows while fitting.
- **`CompareModels` repeats the whole search in every fold,** so its scores allow for the chance of
  choosing poor features.
- **Features are saved with the model,** and rebuilt from raw data when you call `predict`.
