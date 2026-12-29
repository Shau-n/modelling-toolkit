# Tuning: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../tuning.md) explains the terms.

- **Optuna searches for settings,** because a simpler search did not match it. On 26 public datasets and 34 splits, 25
  trials of its TPE sampler (tree-structured Parzen estimator) improved XGBoost by over 1% on 14 splits. Small random
  steps from the best settings so far did so on 10. Trials drawn at random did worse in an earlier run.
- **Tuned settings must beat the defaults twice.** On those 34 splits, tuning alone made 8 more than 1% worse.
  The second check, on new folds and with every fit, cut that to 2 and kept 13 of the 14 gains. Published
  tests also found that tuning ends up worse than the starting settings about 10% of the time
  (Schneider et al., 2025).
- **The defaults are scored like a trial, after the search.** The chart needs them on the same folds, with
  the same cheaper fits. Adding them to the search itself would change which settings it finds.
- **The second check's range counts a customer's rows as one.** The rule for keeping the defaults counts each row
  separately. So tuned settings can be used even when the chart says that the gain could be chance.
- **How often it helped.** Each public dataset was split twice at random (once for the last two engines), with up to
  6,000 training rows. None was used to design the search. "Better" and "worse" mean that the deviance on unseen rows
  moved by more than 1%. "About the same" includes the many splits where the defaults were kept.

  | Engine | Splits | Better | About the same | Worse |
  | --- | --- | --- | --- | --- |
  | `xgboost` | 56 | 18 | 36 | 2 |
  | `glm` | 54 | 8 | 45 | 1 |
  | `lightgbm` | 27 | 10 | 16 | 1 |
  | `bayesian_network` | 26 | 11 | 13 | 2 |
