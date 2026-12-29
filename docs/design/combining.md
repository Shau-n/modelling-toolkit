# Combining models: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../combining.md) explains the terms.

The figures are from 39 public datasets (11 of insurance counts and amounts, 14 gaussian, 14 yes or no) of up to
40,000 rows, scored on three folds. A win or loss is a change of more than 0.25% in deviance (prediction error).
Choices were made on the same datasets that are quoted, so expect slightly less elsewhere.

## The interface

- **A combination is an engine, named by words.** So caching, comparison, tuning, charts, reports and saved models
  work without knowing about it. A class for ensembles or a list of fitted models would have needed its own version of
  each. Models that were already fitted would also bring rows from the scoring folds into cross-validation.
- **Two words, and brackets to mix them.** `then` and `and` say what happens to the prediction. `+` still means an
  addition to an engine.
- **Settings are named by part,** as `xgboost.max_depth`, because `learning_rate` alone could be for either of two.
- **IBLM (interpretable boosted linear model) stays,** as the same chain with its corrections written back into the
  GLM's relativities. Both now use the same code for what the GLM misses, and a test holds their predictions equal for
  counts and amounts.

## Chains

| `then` against | Counts and amounts | Gaussian | Yes or no |
| --- | --- | --- | --- |
| The GLM alone | 3 wins, 1 loss | 13, 0 | 9, 1 |
| XGBoost alone | 4, 3 | 9, 5 | 2, 11 |

The last column is for the exact start described below, on the 13 datasets where it was measured.

- **Each part sees the first model's errors on its own training rows.** Errors from held-out rows cost six times as
  much. After a GLM they helped 5 datasets and hurt 11, because a GLM hardly memorises. After a boosted
  model they were slightly better, which is the case to look at again.
- **Yes or no targets have no simple residual.** XGBoost starts from the odds of the earlier model, which is exact.
  Other engines get weights that make every row look like an even chance, so that they learn only the odds ratio. That
  was worse than an exact start on 7 of 8 datasets that differed.
- **The limit is measured from the first model, not from the step before.** Its purpose is to keep a price near one
  that has been approved. With a limit for each step, several small moves could add up to a large one.
- **It is applied once, after the last step.** Applying a function at each step would shrink the first corrections
  again and again.
- **A function is turned into numbers as soon as it is given.** Saving code in a model would mean running it when the
  model is loaded, and two lambdas cannot be compared for the cache. The function is measured at ratios from one in a
  million to a million, which are under 0.05% apart near 1.
- **To match the total, all corrections are shifted by the same amount, and the smallest shift that works is used.**
  With a function that ignores large corrections, a huge shift also gives the right total, by pushing every correction
  out of range.
- **Shapes compared** on the French policies, with the same largest change:

  | Largest change | Plain | Smooth |
  | --- | --- | --- |
  | 10% | 5.42% | 5.39% |
  | 20% | 5.72% | 5.67% |

  Halving every correction, with no largest change, explained 5.83%. The GLM alone explained 4.88%.
- **The limit is applied to the final prediction, not in training.** Then the total is matched again inside it, by
  moving every row that is not held. Clipping alone would leave the total wrong.
- **There is no default limit,** because any would cost accuracy that the user has not agreed to give up. The average
  fall in deviance, against the GLM alone:

  | Limit | Counts and amounts | Gaussian | Yes or no |
  | --- | --- | --- | --- |
  | 5% | 0.4% | 18% | 1.7% |
  | 10% | 0.6% | 24% | 3.1% |
  | 20% | 1.0% | 29% | 5.1% |
  | 30% | 1.2% | 31% | 6.6% |
  | None | 1.7% | 33% | 10.3% |

- **XGBoost first, then a GLM** also works. It helped on 9 of 14 gaussian datasets by a typical 0.35%, and made yes or
  no targets worse. But the first model is then no longer one you can explain, which is the purpose of a chain. So the
  guide does not suggest it.
- **On 406,808 French motor policies,** with five folds, the chain matched XGBoost and IBLM:

  | Model | Deviance explained |
  | --- | --- |
  | `glm` | 4.88% |
  | `glm + interactions` | 5.34% |
  | `glm then xgboost`, within 10% | 5.42% |
  | `glm + interactions then xgboost`, within 10% | 5.69% |
  | `glm + interactions then xgboost` | 6.19% |
  | `glm and xgboost` | 6.29% |
  | `iblm`, `xgboost`, `glm then xgboost` | 6.30% |
  | `lightgbm` | 6.39% |
  | `glm and xgboost and lightgbm`, `xgboost and lightgbm` | 6.40% |

  Compare these only with each other. Run again on 27 December 2026, `glm` explained 4.85%, `glm then xgboost` 6.45%,
  `iblm` 6.43%, `xgboost` 6.45% and `lightgbm` 6.65%, as in [Models](../models.md). The averages and limits were not
  run again, so whether an average still matches LightGBM is open.

  The gap between LightGBM and the averages could be chance. The averages took 131 to 287 seconds, against 42 for
  XGBoost.

## Averages

| `and` against XGBoost alone | Counts and amounts | Gaussian | Yes or no |
| --- | --- | --- | --- |
| GLM and XGBoost, equal | 5 wins, 2 losses | 3, 10 | 4, 8 |
| GLM and XGBoost, learned | 4, 1 | 5, 6 | 4, 2 |
| XGBoost and LightGBM, learned | 1, 1 | 11, 2 | 10, 2 |
| All three, learned | 5, 1 | 12, 0 | 12, 1 |

- **Weights are learned, from 0 to 1 and adding to 1.** That is the usual super learner, with the deviance in place
  of squared error. Equal weights let a poor model spoil a good one, which is why an equal blend lost
  [when it was first tried](engines.md).
- **They are learned on rows left out of each fit.** On training rows, the model that memorises most gets the most
  weight. That lost to the default on all 14 gaussian datasets.
- **They stay equal unless better by one standard error.** Averages with equal weights are hard to beat when there is
  little data. The rule changed 3 results in 36 by more than 0.25%, in both directions.
- **An average of the predictions, not of their logs.** The two gave the same accuracy, and this one keeps the total.
- **No model on top of the models.** A second-stage GLM or tree model can learn more than weights, but also overfits
  more, and its prices are harder to explain.

## Left out

- **Automatic choice of the parts.** `CompareModels` already does it, with a range for the gap.
- **Bagging of a whole combination.** The boosting engines already average five fits.
- **Models that are already fitted, as parts.** Cross-validation could not refit them. A price from outside can be a
  column instead.
