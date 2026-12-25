# Interactions

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Two features interact when the effect of one depends on the other, such as age mattering more for
some vehicles. Add `+ interactions` to any engine, and it looks for such pairs and adds up to five:

```python
comparison = CompareModels(train, ["glm", "glm + interactions", "xgboost"])
model = FitModel(train, "glm + interactions")

model.interactions  # the pairs, and how much each one helps
model.terms  # their relativities, listed as "DrivAge × BonusMalus"
```

`BuildModel(..., models=["glm", "glm + interactions", "xgboost"])` works too. To name the pairs yourself, which
are then scored but always kept:

```python
FitModel(train, "glm", params={"interactions": [("DrivAge", "BonusMalus")]})
```

## When it helps

**Use it for the GLM.** The share of deviance explained on 406,808 French motor policies, cross-validated:

| Target | `glm` | `glm + interactions` | `xgboost` |
| --- | --- | --- | --- |
| Only claims with a recorded cost | 4.9% | 5.3% | 6.5% |
| `ClaimNb` as published | 5.3% | 6.7% | 8.3% |

Five folds take 39 seconds, against 8 without. On 67 public datasets, it improved the GLM on 41 and made it
slightly worse on 3.

**It is rarely worth it for boosting,** which finds interactions by itself. On 64 public datasets of up to
6,000 rows, XGBoost and LightGBM each took a pair on only one, where it cut the deviance by 3 to 4%.
Elsewhere nothing changed, but fitting took about twice as long. CatBoost was not measured. It is still a
quick test of whether an engine is missing something.

**The newer engines** seldom need it either. EBM always looks for pairs in its own way, so `+ interactions`
changes nothing there, and you can name pairs for it as above. `kumo` and `tabm` took two to three times
as long to fit with it in a small simulated test.

## Reading the result

With costs recorded, the GLM finds three pairs:

| Pair | Deviance explained on unseen rows (95% interval) |
| --- | --- |
| DrivAge × BonusMalus | +0.21% (0.15% to 0.27%) |
| BonusMalus × Region | +0.17% (0.11% to 0.23%) |
| BonusMalus × VehBrand | +0.05% (0.02% to 0.09%) |

- **A pair's relativity is an extra multiplier.** 1.4 for a combination means 40% more than the model
  would otherwise predict. In the GLM, the two features' own relativities hold their average effects.
- **An interaction can come from the data and not the risk.** The published `ClaimNb` includes claims that
  have no recorded cost. Using it, the search finds four pairs with `VehAge`, all of which disappear
  once those claims are removed. Check that a pair makes sense.
- **`model.plot_interaction("DrivAge", "BonusMalus")` draws a pair** as a heatmap. Without names it draws the
  strongest. Pale cells have too little data to trust.
- **The gains listed are slightly flattering,** because the best pairs were picked by them.
  `CompareModels` is the fair test, because it searches again inside each fold.
- **Small data rarely shows any.** With 1,000 rows, real interactions are usually missed.

## How a pair is checked

Each pair is learned on some training rows and scored on others. It must reduce the deviance there by
at least two standard errors, and by at least 0.02% of the deviance of a model with no factors. After
each addition, the rest are scored again, so that two pairs telling the same story do not both get
in. If there are dates, the latest rows do the scoring. With more than 40 features, only the 40 that
predict best alone are searched.

For engines other than the GLM, the search starts from what the engine gets wrong on rows it was not
fitted on. Pairs must clear a higher bar when more are searched, and are checked once more together.
