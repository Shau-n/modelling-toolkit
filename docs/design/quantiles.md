# Quantiles: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../quantiles.md) explains the terms.

- **Quantiles come from one XGBoost model each,** fitted to logs. Nine methods were compared on 11 public sets of
  claim amounts, with up to 8,000 claims, 3 folds and levels from 50% to 99%. The table shows the share of pinball
  loss removed, averaged over the levels and sets. Pinball loss is the prediction error for a quantile:

  | Method | Loss removed |
  | --- | --- |
  | One XGBoost model for each quantile | 20.3% |
  | One small neural network for all quantiles | 20.5% |
  | A penalised linear model for each quantile | 18.5% |
  | XGBoost's mean times one quantile of actual / expected | 17.2% |
  | The GLM's mean times the same | 14.3% |

  The network's lead is too small to matter, and it needs PyTorch. One XGBoost model for all quantiles removed 19.2%,
  but was worse than no factors at 99% on 7 of the 11 sets. Fitting each quantile to the errors of a mean model
  removed 20.7%, which did not justify a second model. For higher levels, each leaf of a tree must hold more rows, so
  that about 10 are beyond the level.
- **`kumo` and `tabicl` can give their own quantiles,** because they were trained to predict 999 of them. On 14 sets
  with up to 5,000 training rows, 5 of them split twice, `kumo` against XGBoost:

  | Data | q50 | q90 | q95 | q99 |
  | --- | --- | --- | --- | --- |
  | 11 splits of 9 sets with much to find | 9 clearly better | 9 | 10 | 7 |
  | 8 splits of 5 sets of motor claims | No clear difference | 1 clearly worse | 1 | 3 |

  `kumo` was never clearly worse on the first kind, nor clearly better on the second. So it is an option, and XGBoost
  stays the default. `kumo` took 7 to 55 seconds for each set, against 2 to 80 for XGBoost.
- **`kumo` and `tabicl` cannot be held to one direction.** The correction that other engines use would have to score
  every row 15 times for each level.

## Charts

- **Ranges for shares are exact (Clopper and Pearson).** The usual approximation fails close to 100%: with 100 rows, 3
  or more above a right 99% quantile has a probability of 8%, and the usual approximation called that a miss.
- **Titles allow for how many ranges were looked at.** In simulations with 50 to 5,000 rows, a right set of quantiles
  was named 1% to 5% of the time, with 3 or 36 ranges.
- **`plot()` shows the gap to the target,** because on a scale from 0% to 100%, a quantile of 99% that should be 97%
  looks right.
- **Rows equal to a quantile count on the side that favours the quantile.** A quantile is right if its level lies
  between the share below it and the share at or below it. With 60% zeros, a median of zero is right.
