# Tails

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

A tail is the group of rows at one extreme, such as the largest sums insured, the youngest drivers or the largest
losses. Models learn mostly from typical rows, so they are most often wrong in the tails. Add `+ tails` to any engine
(a type of model, such as `"glm"`) to find and correct bias there:

```python
comparison = CompareModels(train, ["glm", "glm + tails", "xgboost"])

before = EvaluateModel(FitModel(train, "glm"), test)
after = EvaluateModel(FitModel(train, "glm + tails"), test)
after.plot_tails(before=before)  # every feature
after.plot_tails("BonusMalus", "VehBrand", before=before)  # one feature, by group
```

![Before and after, by brand, for drivers with a poor claims history](images/tails.png)

The chart shows French motor claims for policies with a bonus-malus above 90. Bonus-malus is a score that rises with
each past claim. For cars of brand B12, the generalised linear model (GLM) expected 123 claims in the test set, and
there were 67. With `+ tails`, it expected 77.

**Use it on a GLM when you have plenty of data.** It gave little or nothing on small datasets or on XGBoost. See
[Does it help?](#does-it-help)

## What it corrects

`+ tails` looks for three kinds of miss. It keeps a correction only if that correction helps on unseen rows, which are
rows that the model was not fitted on. You can [switch off](#change-the-settings) any of the three.

### 1. The ends of each numeric feature

It takes the outer 5% of exposure at each end of a feature. Exposure is how much each row counts for, such as years
insured. It then compares actual claims there with what the engine predicts for unseen rows.

A correction starts at nothing where the tail starts, so prices do not jump. Beyond the last point it stays level. There
are two methods, and neither assumes a distribution:

| `method` | The correction | Suits |
| --- | --- | --- |
| `"spline"` | Straight lines between up to four points | Much data |
| `"factor"` | One factor for the whole tail, phased in | Little data |

By default it tries both. It keeps a method only if the gain on unseen rows is more than chance would give.

If groups differ within a tail, each group can have its own correction. A group with little data gets a correction closer
to that of the other groups. Actuaries call this credibility.

### 2. The largest losses

This applies only to targets that are amounts:

1. It caps losses at the level that the largest 1% exceed. At least 30 losses must be above the cap.
2. It fits the engine to the capped losses.
3. It adds the amount above the cap back as a loading, which raises the predictions to cover it.

The loading differs by group only if large losses are clearly more common in some groups. The cap is used only if it
helps on unseen rows.

### 3. The chance of each result

See [The distribution](#the-distribution).

### What to know first

- **The total does not change.** The total predicted for the training data stays the same.
- **Every correction is listed** in `model.terms`. The model's notes say what was tried.
- **If customers have several rows, name the customer column** in `LoadData(group=...)`. The rows of one customer then
  count as one result. Otherwise, one unlucky customer with many rows can look like a tail that needs correcting.
- **With [combined engines](combining.md),** `"glm then xgboost + tails"` corrects the whole model. It does this after any
  `limit`, so it can move a price beyond that limit.
- **With [one-way effects](monotone.md),** no correction goes against the direction you set.

## The distribution

A model predicts an average. Its objective, such as Poisson, also says how far results should stray from that average.
Real results often stray further. The highest points then leave the line on the right of `plot_residuals()`. Results can
also stray less, and then the lowest points sit above the line. `+ tails` corrects both, and the chart then shows before
and after:

![Before, very high results are 3.9 times as common as they should be. After, 1.2 times](../tests/images/evaluation_residuals_corrected.png)

It corrects two things, in this order:

1. **The average used to work out the chances.** It checks this where the lowest or the highest results are expected.
   For example, claims often do not grow in proportion to exposure, so policies with a few weeks of exposure have more
   claims than expected. If this were not corrected first, it would look like extra spread.
2. **The spread.** Each policy gets a hidden multiplier for whatever its features do not explain. The multipliers average
   1. Their distribution is learned from the data with no assumed shape, and can differ between small and large
   predictions. For results that stray less than the objective says, the multipliers go around a narrower distribution.

**Predictions do not change. Only the chance of each result does:**

```python
model.chance_above(test, 1)  # the chance that each policy has more than 1 claim
```

Each correction is kept only if it fits unseen rows better than chance would. It works for every objective except
`binary` (yes or no). On French motor test policies, very high results went from 2.0 times as common as they should be to
1.0 times:

| Policies with | Actual | Expected by Poisson | Expected after correction |
| --- | --- | --- | --- |
| Any claim | 4,987 | 5,078 | 5,006 |
| 2 or more | 274 | 186 | 272 |
| 3 or more | 15 | 8 | 17 |

**Know its limits:**

- **With few claims, the low end tells you little.** If most policies have no claims, then no claims is a normal result.
  The lowest points follow the line whatever the model does. To see if the model overstates low risks, use `plot_tails()`
  and `plot_calibration()`.
- **Read any note about averages.** The notes may say that results average several times what is expected where the least
  is expected. The chances then allow for this, but the predictions do not. On French motor claims, the cause is exposure.
  Policies with under a month had about 3 times the claims expected, and full years had 0.8 times. Predicted rates were
  right at both ends. Check how exposure is recorded before you set prices for short policies.
- **It is less exact for amounts.** A smooth distribution cannot produce many claims of exactly the same size, such as
  fixed payments. On French claim sizes, 53 test claims were above 16,375. A gamma distribution expects 104, and the
  corrected one expects 53. Nearer the middle, the corrected one is up to 23% out.
- **Nothing else uses it.** Other ranges, such as those on charts, do not include this correction.

## Check each correction

`results.plot_tail_corrections()` shows a dot for each group that was corrected. The horizontal position is the correction
applied. The vertical position is the correction that the test results called for.

| Position of the dot | Meaning |
| --- | --- |
| On the line | The correction was right |
| Near "No correction needed" | The correction was not needed |
| Past "No correction needed", on the side away from the line | The correction went the wrong way |

If a correction went the wrong way and its bar is solid, consider leaving that feature out of
[`features`](#change-the-settings).

## Does it help?

The table shows the share of deviance explained on unseen rows, in five folds. Deviance measures prediction error. A share
of 5% means that the model removes 5% of the error left by predicting the average for every row. Small shares are normal
for insurance claims, because most of the variation is chance.

| Data | GLM | With `+ tails` | Gain in points (95% range) |
| --- | --- | --- | --- |
| French motor, claim frequency | 4.9% | 5.1% | 0.18 (0.14 to 0.22) |
| Miami house prices | 90.6% | 91.2% | 0.59 (0.46 to 0.71) |
| Australian motor, claim size | 0.5% | 0.6% | 0.08 (-0.22 to 0.38) |
| French motor, claim size | 5.6% | 5.6% | Nothing added |
| Swedish motorcycles, cost | 27.6% | 27.6% | -0.03 (-0.71 to 0.64) |

- **It gave a clear gain on both large datasets,** and little or nothing on the small ones.
- **It did not help XGBoost,** which already fits the extremes and finds groups by itself.
- **It overlaps with `+ interactions`.** With both, the French gain fell to 0.02 points. `+ tails` is easier to explain,
  because it changes only the extremes.
- **Capping losses gave no clear gain on these datasets.** Their results vary too much to show one. It was also tested on
  simulated losses, where the right answer is known. When very large losses were common (a Pareto tail), it cut the
  squared error of a GLM by a quarter to three quarters. When they were not, it did no harm.
- **A single correction can still be wrong.** On 40 random splits of French motor claims, 150 of 156 corrections helped on
  unseen policies. Look at `plot_tail_corrections()` before you base a price on one.

## Change the settings

```python
FitModel(
    train, "glm", params={"tails": {"features": ["SumInsured"], "method": "factor", "share": 0.1}}
)
FitModel(train, "glm", params={"tails": {"features": False, "large_from": 100_000}})
```

To correct only one of the three, set `tails` to `"features"`, `"losses"` or `"distribution"`. Otherwise, pass any of
these options:

| Option | What it does |
| --- | --- |
| `features` | Names the numeric features to correct. `False` corrects none |
| `distribution` | `False` leaves the distribution as it is |
| `method` | Always uses `"spline"` or `"factor"` |
| `share` | Takes more or less than 5% of exposure at each end |
| `large_from` | Caps losses at your own amount, whether or not it helps |

## Find a miss in any model

`results.plot_tails()` and `results.ae_by_tail()` work for any model, with or without `+ tails`. A tail can be right in
total while the groups within it are far out. So name both a feature and a group, as in the first example.

Two other guides cover extremes in a different way. [Claim size curves](claim_sizes.md) fit large claims separately, and
[quantiles](quantiles.md) predict the extremes of a loss directly.

The reasons for these choices are in the [design notes](design/tails.md).
