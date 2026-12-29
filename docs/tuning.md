# Tuning

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Each engine (type of model) has settings, such as how deep its trees grow. Add `+ tuning` to search for better settings than
the defaults:

```python
comparison = CompareModels(train, ["glm", "xgboost", "xgboost + tuning"])
model = FitModel(train, "xgboost + tuning")
model.tuned  # {'learning_rate': 0.0608, 'max_depth': 2, ...}, or {} if the defaults were kept

FitModel(train, "xgboost", params=model.tuned)  # the same model, without searching again
```

It needs one more package: `uv sync --inexact --extra tuning`.

## When it helps

**Less often than you might expect,** because the defaults already work well. On public data with up to 6,000 training rows:

| Engine | Random splits | Over 1% better | Over 1% worse |
| --- | --- | --- | --- |
| XGBoost | 56 | 18 | 2 |
| Generalised linear model (GLM) | 54 | 8 | 1 |

- **On five sets of motor and injury claims,** the deviance that XGBoost explains rose by 0.4 points on average, and never
  fell. Deviance explained is the share of prediction error that a model removes, compared with predicting the average for
  every row. Shallower trees usually did best, with a `max_depth` of 2 to 4.
- **A GLM gains most on categories with many detailed levels,** such as occupation or injury. On workers' compensation
  claims, pulling small levels more strongly towards the average raised the deviance explained from 44.6% to 53.2%.
- **It is slow.** XGBoost took about 30 times as long to fit. `CompareModels` tunes again in every fold. So choose an engine
  first, then tune only that one.
- **Not tested:** larger data, and how much it helps IBLM, CatBoost, EBM or the networks.

## What it does

1. [Optuna](https://optuna.org) tries 25 sets of values, and uses each result to choose the next. Each set is scored by
   cross-validation on the training rows. This is split by date or by customer if `SplitData` would split that way.
2. The best set is compared with the defaults again. Unless the data has dates, this uses new folds. The defaults stay
   unless the best set is clearly better, because the best of 25 is partly luck.

If you also ask for [features](features.md), [interactions](interactions.md), [location](spatial.md) or [tails](tails.md),
they are searched for afterwards, with the settings that were chosen.

## Did it help?

```python
model.plot_tuning()
```

Each dot is a trial (one set of values), compared with the defaults on the same folds. Beside the dots is the second check,
with a 95% range. **Trust the second check,** because the best trial is partly luck. The title claims a gain only if the
range leaves out zero. `.table` lists every trial with its settings, and so does `model.meta["tuning"]["trials"]`.

## Choosing what to search

| `params` | Effect |
| --- | --- |
| `{"tuning": 50}` | Runs 50 trials |
| `{"max_depth": 3, "tuning": "auto"}` | Keeps `max_depth` at 3 and searches the rest |
| `{"tuning": {"ranges": {"max_depth": (2, 6), "gamma": (0.0, 5.0)}}}` | Searches only these settings, between these limits |

If both limits are whole numbers, only whole numbers are tried. If the highest limit is at least 10 times the lowest, values
are spread evenly on a log scale.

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
| [`glm then xgboost`](combining.md) and other combinations | What each part would search, together |
| `gam`, `kumo`, `tabicl`, `tabfm`, `mean` | Nothing. The GAM sets its own penalties, pretrained networks are not fitted, and `mean` has no settings |

For [your own engine](engines.md), give the class a dictionary called `tunable`, such as
`tunable = {"prior": (10.0, 1000.0)}`. Or pass `ranges`.

The reasons for these choices are in the [design notes](design/tuning.md).
