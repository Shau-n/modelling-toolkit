# Quantiles

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Predict how large an amount could be, and not only its average. For each claim, the 90th percentile is
the amount that 90% of claims like it should fall below. Use it for triage, reserving ranges and
choosing limits.

```python
from modelling_toolkit import CleanData, EvaluateModel, FitQuantiles, LoadData, SplitData

train, test, holdout = SplitData(CleanData(LoadData("claims.csv", target="ClaimCost")))
quantiles = FitQuantiles(train, [0.5, 0.9, 0.99])

quantiles.predict(new_claims)  # a table with columns q50, q90 and q99
quantiles.terms  # how much each feature matters to each quantile
quantiles.save("claims.model")  # LoadModel reads it

results = EvaluateModel(quantiles, test)
results.coverage_by("InjuryType")
```

**With other methods:** [`claim_triage.py`](../examples/claim_triage.py).

## Checking it

On 22,036 Australian injury claims, tested on the 4,406 in the test set:

```
q50: 50.2% of rows are at or below it (48.7% to 51.7%), explains 21.5%
q90: 89.6% of rows are at or below it (88.7% to 90.5%), explains 40.4%
q99: 98.9% of rows are at or below it (98.6% to 99.2%), explains 42.9%
```

- **The share of rows at or below** a quantile should match its level. The range is a 95%
  interval. If many amounts are zero, the share can rightly be higher.
- **"Explains"** is the share of the pinball loss removed, compared with giving every row the same
  quantile. That loss is lowest at the true quantile. Close to zero means that the features say little
  about it, which is common for motor claims.
- **`coverage_by(column)`** shows the shares for each group. A share well below its level means that the
  quantile is too low there. `coverage_ranges(column)` adds a 95% interval for each.

### Reading the charts

`results.plot()` shows whether the quantiles hold, and `results.plot_coverage_by("InjuryType")` whether they hold in each
group ([pictures](charts.md#quantiles)).

- **Dots left of the line** mean that a quantile is too low, so more amounts are above it than it promises.
- **Each panel has its own scale** when there are groups, because a gap of one point matters far more at 99% than
  at 50%.
- **Amounts equal to a quantile,** such as zeros, may count on either side of it. The chart uses the side that suits
  the quantile, and says so.

## Choosing an engine

By default each quantile is its own XGBoost model. `kumo` and `tabicl` are [pretrained
networks](models.md#pretrained-networks) that predict all of them at once, without fitting:

```python
quantiles = FitQuantiles(train, [0.5, 0.9, 0.99], engine="kumo")
```

**Use `kumo` where the features say a lot about the amount.** Share of the pinball loss removed on unseen rows, from up to
5,000 training rows:

| Data | Engine | q50 | q90 | q95 | q99 |
| --- | --- | --- | --- | --- | --- |
| 9 sets with much to find, such as injury claims and prices | `xgboost` | 52% | 64% | 66% | 65% |
| | `kumo` | **55%** | **69%** | **72%** | **73%** |
| 5 sets of motor claims, with little to find | `xgboost` | 0.8% | **0.9%** | **0.4%** | **1.4%** |
| | `kumo` | **0.9%** | 0.5% | 0.0% | -1.0% |

- **Fit both,** and compare "explains" from `EvaluateModel` on the test set, at the level you care about. On noisy
  claims, `kumo` can be worse than one quantile for everybody.
- `tabicl` works in the same way, but its quantiles were only tested on simulated data.
- Neither can be held to one direction, and both predict from 0.1% to 99.9%.

## What to know

- **Far tails need data.** A note says when fewer than 50 training rows lie beyond a level. The model cannot
  predict much beyond the largest amounts it has seen, so do not use it for a 1 in 200 loss from a few
  hundred claims.
- **Quantiles do not add up.** The sum of the 90th percentiles of many claims is far above the 90th
  percentile of their total.
- **Exposure is a feature here,** not a divisor, because a quantile does not double when exposure does.
  Predictions are for the row's own total.
- **Time.** Five quantiles took 16 seconds on 13,000 claims and just over 3 minutes on 62,000 with 19
  features. `params={"fits": 1}` is about 5 times faster.
- **[One-way effects](monotone.md)** work with XGBoost, as in `FitQuantiles(train, monotone={"Age": "increasing"})`.
- **Not included:** `CompareModels`, `+ features`, `+ interactions`, `+ spatial`, `+ tails` and `+ tuning` do not
  work with quantiles yet.
