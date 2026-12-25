# IBLM: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **IBLM trains on actual / expected,** with weights that give the same gradients as starting from the GLM.
  Giving XGBoost the GLM as its starting point (`base_margin`) makes it score every earlier tree again in
  each round (version 3.5). One fit on 406,808 policies then took over 2 minutes, not 11 seconds.
- **IBLM's GLM sees the rows that stop the trees.** Fitting another GLM without them gave more trees, which helped
  where there was much to correct and hurt where there was little. This way is simpler and more cautious.
- **IBLM against the others** on 12 insurance datasets, with 5 folds and up to 40,000 rows: clearly better than the
  GLM on 4 and never clearly worse. It was clearly worse than XGBoost on 4 and never clearly better. Its
  adjusted relativities alone, without the trees, predicted French claims slightly worse than the GLM.
