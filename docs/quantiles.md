# Quantiles

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Use this guide to predict how large an amount could be, and not only its average. A quantile is the amount that a given
share of rows should fall at or below. For example, 90% of similar claims should cost no more than the 90% quantile (also
called the 90th percentile). Use quantiles to decide which claims need attention first, to give ranges for reserves, and to
choose limits.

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

**An example that also uses other methods:** [`claim_triage.py`](../examples/claim_triage.py).

## Checking it

This is the result for 22,036 Australian injury claims, tested on the 4,406 in the test set:

```
q50: 50.2% of rows are at or below it (48.7% to 51.7%), explains 21.5%
q90: 89.6% of rows are at or below it (88.7% to 90.5%), explains 40.4%
q99: 98.9% of rows are at or below it (98.6% to 99.2%), explains 42.9%
```

- **The share of rows at or below** a quantile should match its level, such as 90% for q90. The figures in brackets are a
  95% range. If many amounts are zero, the share can rightly be higher.
- **"Explains"** is the share of the prediction error that the features remove, compared with giving every row the same
  quantile. The error is measured by the pinball loss, which is lowest at the true quantile. Close to zero means that the
  features tell you little about that quantile. This is common for motor claims.
- **`coverage_by(column)`** shows the shares for each group. A share well below its level means that the quantile is too low
  for that group. `coverage_ranges(column)` adds a 95% range for each.

### Reading the charts

`results.plot()` shows whether the quantiles hold overall. `results.plot_coverage_by("InjuryType")` shows whether they hold
in each group. See the [pictures](charts.md#quantiles).

- **Dots left of the line** mean that a quantile is too low, so more amounts are above it than there should be.
- **With groups, each panel has its own scale.** A gap of one point matters far more at 99% than at 50%.
- **Amounts equal to a quantile,** such as zeros, may count on either side of it. The chart uses the side that favours the
  quantile, and says so.

## Choosing an engine

By default, each quantile has its own XGBoost model. `kumo` and `tabicl` are [pretrained
networks](models.md#pretrained-networks). They were trained in advance on other data, so they predict all the quantiles at
once without fitting:

```python
quantiles = FitQuantiles(train, [0.5, 0.9, 0.99], engine="kumo")
```

**Use `kumo` where the features tell you a lot about the amount.** The table shows the share of pinball loss removed on
unseen rows (rows not used for fitting), from up to 5,000 training rows. Bold is the better engine:

| Data | Engine | q50 | q90 | q95 | q99 |
| --- | --- | --- | --- | --- | --- |
| 9 datasets where features matter a lot, such as injury claims and prices | `xgboost` | 52% | 64% | 66% | 65% |
| | `kumo` | **55%** | **69%** | **72%** | **73%** |
| 5 sets of motor claims, where features matter little | `xgboost` | 0.8% | **0.9%** | **0.4%** | **1.4%** |
| | `kumo` | **0.9%** | 0.5% | 0.0% | -1.0% |

- **Fit both,** and compare "explains" from `EvaluateModel` on the test set, at the level that matters to you. Where chance
  explains most of the variation in claims, `kumo` can be worse than one quantile for everybody.
- **`tabicl` works in the same way,** but its quantiles were tested only on simulated data.
- **Both have limits.** Neither can be held to [one direction](monotone.md), and both predict only from 0.1% to 99.9%.

## What to know

- **Extreme quantiles need a lot of data.** A note says when fewer than 50 training rows lie beyond a level. The model
  cannot predict much beyond the largest amounts it has seen. So do not use it for a 1 in 200 loss from a few hundred
  claims.
- **Quantiles do not add up.** The sum of the 90% quantiles of many claims is far above the 90% quantile of their total.
- **Exposure (such as years insured) is a feature here,** not a divisor, because a quantile does not double when exposure
  does. Predictions are for the row's own total.
- **Time.** Five quantiles took 16 seconds on 13,000 claims. They took just over 3 minutes on 62,000 claims with 19
  features. `params={"fits": 1}` is about 5 times faster.
- **[One-way effects](monotone.md)** work with XGBoost, as in `FitQuantiles(train, monotone={"Age": "increasing"})`.
- **Not included yet:** `CompareModels`, `+ features`, `+ interactions`, `+ spatial`, `+ tails` and `+ tuning` do not work
  with quantiles.

The reasons for these choices are in the [design notes](design/quantiles.md).
