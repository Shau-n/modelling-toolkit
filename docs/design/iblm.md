# IBLM: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../explaining.md) explains the terms.

- **IBLM (interpretable boosted linear model) trains its trees on actual divided by the GLM's expected.** Its weights
  give the same gradients as starting from the GLM. Giving XGBoost the GLM as its starting point (`base_margin`) makes
  it score every earlier tree again in each round (version 3.5). One fit on 406,808 policies then took over 2 minutes,
  instead of 11 seconds.
- **IBLM's GLM is fitted to all training rows,** including those that decide when to stop adding trees. Fitting
  another GLM without those rows gave more trees. That helped where there was much to correct, and hurt where there
  was little. The chosen way is simpler and more cautious.
- **IBLM against the others** on 12 insurance datasets, with 5 folds and up to 40,000 rows: clearly better than the
  GLM on 4 and never clearly worse. It was clearly worse than XGBoost on 4 and never clearly better. Its
  adjusted relativities alone, without the trees, predicted French claims slightly worse than the GLM.
