# Tuning: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Optuna searches for settings,** because a simpler search did not match it. On 26 public datasets and 34
  splits, 25 trials of its TPE sampler improved XGBoost by over 1% on 14 splits, and small random steps from the
  best settings so far did on 10. Trials drawn at random did worse in an earlier run.
- **Tuned settings must beat the defaults twice.** On those 34 splits, tuning alone made 8 more than 1% worse.
  The second check, on new folds and with every fit, cut that to 2 and kept 13 of the 14 gains. Published
  tests also found that tuning ends up worse than the starting settings about 10% of the time
  (Schneider et al., 2025).
