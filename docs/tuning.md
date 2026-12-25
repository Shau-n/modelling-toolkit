# Tuning

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Add `+ tuning` to any engine, and it searches for better settings than the defaults:

```python
comparison = CompareModels(train, ["glm", "xgboost", "xgboost + tuning"])
model = FitModel(train, "xgboost + tuning")
model.tuned  # {'learning_rate': 0.0608, 'max_depth': 2, ...}, or {} if the defaults were kept

FitModel(train, "xgboost", params=model.tuned)  # the same model, without searching again
```

It needs one more package: `uv sync --extra boosting --extra tuning`.

## When it helps

Less often than you might expect, because the defaults are already good. Each dataset below was split twice at
random (once for the last two engines), with up to 6,000 training rows. None was used to design the search. "Better"
and "worse" mean that the deviance on unseen rows moved by more than 1%:

| Engine | Splits | Better | About the same | Worse |
| --- | --- | --- | --- | --- |
| `xgboost` | 56 | 18 | 36 | 2 |
| `glm` | 54 | 8 | 45 | 1 |
| `lightgbm` | 27 | 10 | 16 | 1 |
| `bayesian_network` | 26 | 11 | 13 | 2 |

"About the same" includes the many splits where the defaults were kept. The gain has not been measured for
IBLM, CatBoost, EBM or the networks.

- **On five sets of motor and injury claims,** the share of deviance that XGBoost explains rose by 0.4 points on
  average and never fell. Shallower trees usually won, with a `max_depth` of 2 to 4.
- **It is slow.** XGBoost took about 30 times as long to fit. `CompareModels` tunes again in every fold, so
  tune the engine you have settled on, not all of them.
- **Larger data has not been tested.** Expect the defaults to be further from ideal there, but each trial to
  take longer.

## What it does

1. [Optuna](https://optuna.org) tries 25 sets of values, learning from each. Each is scored by cross-validation on
   the training rows, by date or by customer if `SplitData` would split that way.
2. The best one then meets the defaults again on new folds. (If the data has dates, the folds are the same.) If it
   is not clearly better, the defaults stay. The best of 25 is partly luck, and this step removed most of the
   cases where tuning made a model worse.

Any [features](features.md), [interactions](interactions.md) and [location](spatial.md) you ask for are searched
for afterwards, with the settings that won.

## Did it help?

```python
model.plot_tuning()
```

Each dot is a trial, against the defaults on the same folds. Beside them is the second check, with a 95% range.
Trust that one, because the best trial is partly luck. The title claims a gain only if the range leaves out
zero. `.table` lists every trial with its settings.

## Choosing what to search

| `params` | Effect |
| --- | --- |
| `{"tuning": 50}` | 50 trials |
| `{"max_depth": 3, "tuning": "auto"}` | Keeps `max_depth` at 3 and searches the rest |
| `{"tuning": {"ranges": {"max_depth": (2, 6), "gamma": (0.0, 5.0)}}}` | Searches only these, between these limits |

Limits that are whole numbers give whole numbers. If the highest is at least 10 times the lowest, values are
spread evenly on a log scale.

| Engine | Searched by default |
| --- | --- |
| `xgboost` | `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_lambda` |
| `iblm` | The same, for its trees |
| `lightgbm` | `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_lambda` |
| `catboost` | `learning_rate`, `max_depth`, `reg_lambda`, `subsample` |
| `ebm` | `learning_rate`, `max_leaves`, `min_samples_leaf`, `smoothing_rounds` |
| `glm` | `prior_sd`, over 10 trials |
| `neural_network`, `tabm` | `n_blocks`, `d_block`, `dropout`, `learning_rate`, `weight_decay` |
| `bayesian_network` | `bins`, `prior_rows` |
| `gam`, `kumo`, `mean` | Nothing. The GAM sets its own penalties, and Kumo is not fitted |

For [your own engine](engines.md), give the class a dictionary called `tunable`, such as
`tunable = {"prior": (10.0, 1000.0)}`, or pass `ranges`.

`model.meta["tuning"]["trials"]` lists every trial and its deviance.
