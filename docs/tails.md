# Tails

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Models follow the bulk of the data, so they are most often wrong at the extremes: the largest sums insured, the
youngest drivers, the biggest losses. Add `+ tails` to any engine to find and correct bias there:

```python
comparison = CompareModels(train, ["glm", "glm + tails", "xgboost"])

before = EvaluateModel(FitModel(train, "glm"), test)
after = EvaluateModel(FitModel(train, "glm + tails"), test)
after.plot_tails(before=before)  # every feature
after.plot_tails("BonusMalus", "VehBrand", before=before)  # one, by group
```

![Before and after, by brand, for drivers with a poor claims history](images/tails.png)

This is French motor claim frequency, for policies with a bonus-malus above 90. For brand B12, the GLM expected 123 claims
in the test set and there were 67. With `+ tails` it expected 77.

## What it does

**At each end of each number,** it takes the outer 5% of exposure and compares claims with what the engine predicts for rows
it was not fitted on. Any correction starts from nothing where the tail starts, so prices do not jump, and stays level past the
last point.

| `method` | The correction | Suits |
| --- | --- | --- |
| `"spline"` | Straight lines between up to four points | Much data |
| `"factor"` | One factor for the whole tail, phased in | Little data |

Neither assumes a distribution. Where segments differ in a tail, each can have its own correction, shrunk towards the
others by credibility. By default both methods are tried, and one is kept only if it helps on rows left out by more than chance would.

**For the largest losses,** it caps losses at the top 1% (at least 30), fits the engine to what is left, and adds the rest
back as a loading. The loading differs by group only if large losses are clearly more common there. This applies to amounts,
and only if it helps on rows left out.

The total predicted for the training data does not change. `model.terms` lists every correction, and the notes say
what was tried.

**With [joined engines](combining.md),** `"glm then xgboost + tails"` corrects the whole model, after any limit, so it can move
a price beyond the limit. **With [one-way effects](monotone.md),** no correction goes against a direction.

## The distribution

An objective such as Poisson also says how far results stray from the average. Real ones often stray further, so points leave
the line at the right of `plot_residuals()`. Others stray less, so the lowest results sit above the line. `+ tails` corrects both, and then the chart shows before and after:

![Before, very high results are 3.9 times as common as they should be. After, 1.0 times](../tests/images/evaluation_residuals_corrected.png)

Each policy gets a hidden multiplier, for whatever the features do not say about it. How those are spread is learned
from the data, with no assumed shape, and may differ between small and large predictions. For
results that stray less, they go around a narrower distribution. They average 1, so **predictions do
not change, only the chance of results far from them**:

```python
model.chance_above(test, 1)  # the chance that each policy has more than 1 claim
```

It is kept only if it suits rows left out better than chance would. It works for every objective but binary. On French motor
claims, 274 test policies had two or more claims. Poisson gives 183 and the correction gives 273.

**Low claim counts say little at the low end.** If most policies have no claims, no claims is a normal result, so the points
there follow the line whatever the model. To see if low risks are overstated, use `plot_tails()` and `plot_calibration()`.

**It cannot fix a wrong average.** On the same data, very high results were still 1.4 times as common as they should be (1.9
before). Policies with the smallest predictions had twice the claims expected. If points stay off the line, look at
`plot_calibration()`.

Other ranges, such as those on charts, do not use this correction.

## Is each correction right?

`results.plot_tail_corrections()` has a dot for each segment that was corrected. It works like `plot_residuals()`: across is
the correction applied, and up is what the test results called for.

- **On the line,** the correction was right.
- **Near "No correction needed",** the correction was not called for.
- **On the other side of that from the line,** it went the wrong way. If the bar is solid too, consider leaving that feature out of
  `features`.

## Does it help?

Share of deviance explained on rows left out, in five folds:

| Data | GLM | With `+ tails` | Gain in points (95% range) |
| --- | --- | --- | --- |
| French motor, claim frequency | 4.9% | 5.1% | 0.18 (0.14 to 0.22) |
| Miami house prices | 90.6% | 91.2% | 0.59 (0.46 to 0.71) |
| Australian motor, claim size | 0.5% | 0.6% | 0.08 (-0.22 to 0.38) |
| French motor, claim size | 5.6% | 5.6% | Nothing added |
| Swedish motorcycles, cost | 27.6% | 27.6% | -0.03 (-0.71 to 0.64) |

- **Try it on a GLM with plenty of data.** It gave a clear gain on both large datasets, and little or nothing on the small ones.
- **It did not help XGBoost,** which already bends at the ends and finds segments for itself.
- **It overlaps with `+ interactions`.** With both, the French gain fell to 0.02 points. `+ tails` is easier to explain, as it only
  touches the extremes.
- **Capping losses steadies a model more than it improves it.** It never gave a clear gain for a GLM.

## Changing it

```python
FitModel(
    train, "glm", params={"tails": {"features": ["SumInsured"], "method": "factor", "share": 0.1}}
)
FitModel(train, "glm", params={"tails": {"features": False, "large_from": 100_000}})
```

| Option | Use it to |
| --- | --- |
| `"features"`, `"losses"` or `"distribution"` | Correct only one of the three |
| `features` | Name the numbers to correct, or `False` for none |
| `distribution` | `False` leaves the distribution alone |
| `method` | Always use `"spline"` or `"factor"` |
| `share` | Take more or less than 5% of exposure at each end |
| `large_from` | Cap losses at your own amount, whether or not it helps |

## Finding a miss

`results.plot_tails()` and `results.ae_by_tail()` work for any model, with or without `+ tails`. A tail can look right in
total while the segments in it are far off, so name a feature and a group as well.

Other tails have their own tools: [claim size curves](claim_sizes.md) fit large claims separately, and
[quantiles](quantiles.md) predict the extremes of a loss directly.
