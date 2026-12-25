# Quantiles: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Quantiles come from one XGBoost model each,** fitted to logs. Nine methods were compared on 11 public sets
  of claim amounts, with up to 8,000 claims, 3 folds and levels from 50% to 99%. Loss removed, averaged
  over the levels and sets:

  | Method | Loss removed |
  | --- | --- |
  | One XGBoost model for each quantile | 20.3% |
  | One small neural network for all quantiles | 20.5% |
  | A penalised linear model for each quantile | 18.5% |
  | XGBoost's mean times one quantile of actual / expected | 17.2% |
  | The GLM's mean times the same | 14.3% |

  The network's lead is too small to matter, and it needs PyTorch. One XGBoost model for all quantiles
  removed 19.2%, but was worse than no factors at 99% on 7 of the 11 sets. Fitting each quantile to the
  errors of a mean model removed 20.7%, which did not justify a second model. Leaves grow with the
  level, to hold about 10 rows beyond it.
