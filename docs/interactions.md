# Interactions

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Two features interact when the effect of one depends on the other. For example, age may matter more for some vehicles than
for others. Add `+ interactions` to any engine (type of model). It looks for such pairs, and adds up to five:

```python
comparison = CompareModels(train, ["glm", "glm + interactions", "xgboost"])
model = FitModel(train, "glm + interactions")

model.interactions  # the pairs, and how much each one helps
model.terms  # their relativities, listed as "DrivAge × BonusMalus"
```

`BuildModel(..., models=["glm", "glm + interactions", "xgboost"])` works too.

You can also name the pairs yourself. Each one is scored, but always kept:

```python
FitModel(train, "glm", params={"interactions": [("DrivAge", "BonusMalus")]})
```

## When it helps

**Use it for the generalised linear model (GLM).** The table shows the share of deviance explained on 406,808 French motor
policies, using cross-validation. This is the share of prediction error that a model removes, compared with predicting the
average for every row:

| Target | `glm` | `glm + interactions` | `xgboost` |
| --- | --- | --- | --- |
| Only claims with a recorded cost | 4.9% | 5.3% | 6.5% |
| `ClaimNb` as published | 5.3% | 6.7% | 8.3% |

Five folds take 39 seconds, against 8 without. On 67 public datasets, it improved the GLM on 41 and made it slightly worse
on 3.

**It rarely helps the other engines:**

- **Boosting** (such as XGBoost and LightGBM) finds interactions by itself. On 64 public datasets of up to 6,000 rows, each
  of the two added a pair on only one. Fitting took about twice as long.
- **EBM** (explainable boosting machine) always looks for pairs in its own way, so `+ interactions` changes nothing.

It can still be a quick test of whether an engine is missing something.

## Reading the result

For claims with a recorded cost, the GLM finds three pairs:

| Pair | Deviance explained on unseen rows (95% range) |
| --- | --- |
| DrivAge × BonusMalus | +0.21% (0.15% to 0.27%) |
| BonusMalus × Region | +0.17% (0.11% to 0.23%) |
| BonusMalus × VehBrand | +0.05% (0.02% to 0.09%) |

- **A pair's relativity is an extra multiplier.** 1.4 for a combination means 40% more than the model would otherwise
  predict. In the GLM, the relativities of the two features themselves hold their average effects.
- **An interaction can come from how the data was recorded, not from the risk.** The published `ClaimNb` includes claims
  that have no recorded cost. With it, the search finds four pairs with `VehAge`. All of them disappear once those claims
  are removed. So check that a pair makes sense.
- **`model.plot_interaction("DrivAge", "BonusMalus")` draws a pair** as a heatmap. Without names, it draws the strongest.
  Pale cells have too little data to trust.
- **The gains listed are slightly too high,** because they were also used to pick the best pairs. `CompareModels` gives a
  fair test, because it searches again inside each fold.
- **Small data rarely shows any pairs.** With 1,000 rows, real interactions are usually missed.

## How a pair is checked

1. Each pair is learned on some training rows, and scored on others. If there are dates, the others are the latest rows.
2. To be added, a pair must reduce the deviance there by at least two standard errors. It must also reduce it by at least
   0.02% of the deviance of a model with no factors. Engines other than the GLM have a stricter limit.
3. After each addition, the remaining pairs are scored again. This stops two pairs that carry the same information from both
   being added.

With more than 40 features, only the 40 that predict best alone are searched.

The reasons for these choices are in the [design notes](design/interactions.md).
