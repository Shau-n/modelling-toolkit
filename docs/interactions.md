# Interactions

Two features interact when the effect of one depends on the other, such as age mattering more for
some vehicles. The boosting engines find these by themselves. The GLM looks for them each time it is
fitted, and adds up to five:

```python
model = FitModel(train, "glm")

model.interactions  # the pairs, and how much each one helps
model.terms  # relativities, where a pair is listed as "DrivAge × BonusMalus"
```

On 406,808 French motor policies it finds three:

| Pair | Deviance explained on unseen rows (95% interval) |
| --- | --- |
| DrivAge × BonusMalus | +0.21% (0.15% to 0.27%) |
| BonusMalus × Region | +0.17% (0.11% to 0.23%) |
| BonusMalus × VehBrand | +0.05% (0.02% to 0.09%) |

**Read a pair's relativity as an extra multiplier.** The two features' own relativities hold their
average effects, so 1.4 for a combination means 40% more than they suggest together.

## To choose them yourself

| To | Use |
| --- | --- |
| Name the pairs, which are scored but always kept | `params={"interactions": [("DrivAge", "VehPower")]}` |
| Have none, which is about four times faster | `params={"interactions": False}` |

To see whether they are worth having, compare both versions:

```python
CompareModels(train, {"glm": "glm", "plain": ("glm", {"interactions": False})})
```

## How a pair is checked

Each pair is learned on some training rows and scored on others. It must reduce the deviance there by
at least two standard errors, and by at least 0.02% of the deviance of a model with no factors. After
each addition, the rest are scored again, so that two pairs telling the same story do not both get
in. If there are dates, the latest rows do the scoring.

- **The gains listed are slightly flattering,** because the best pairs were picked by them.
  `CompareModels` is the fair test, because it searches again inside each fold.
- **An interaction can come from the data and not the risk.** The `ClaimNb` column published with the
  French motor policies includes claims that have no recorded cost. Using it, the search finds four
  pairs with `VehAge`, all of which disappear once those claims are removed. Check that a pair makes
  sense.
- **Small data rarely shows any.** With 1,000 rows, real interactions are usually missed.
- **With more than 40 features,** only the 40 with the largest effects are searched.
