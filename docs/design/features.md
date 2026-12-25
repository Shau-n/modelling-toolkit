# Features: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Which features `+ features` tries.** Seven kinds from Kaggle solutions were tested on 68 public
  datasets. Arithmetic, comparisons with a group and target averages of pairs helped. How common a
  category is, target averages of one column and counts of gaps did not. Triples of columns gained the
  GLM a little and hurt XGBoost.
- **Target averages are searched in two halves.** Each half's averages come from the other, and a fold
  is only judged against its own half. With ordinary folds, 7 of 40 samples with nothing to find
  passed the test.
- **How the figures in the guide were measured.** Each of the 46 general datasets was split five ways. On the 9 insurance
  sets, the GLM was tested on five splits, and the other two on one. The settings were chosen on 68 other datasets,
  but an earlier run on these 46 exposed a flaw that is now fixed, so the figures are slightly flattering.
- **With interactions,** the share of French motor deviance that the GLM explains, averaged over three splits:

  | Target | GLM | + features | + interactions | Both |
  | --- | --- | --- | --- | --- |
  | `ClaimNb` as published | 5.3% | 6.4% | 6.9% | 7.2% |
  | Only claims with a recorded cost | 4.8% | 5.1% | 5.3% | 5.3% |
- **The search uses up to 500,000 rows.** With 50,000, it found nothing on French motor claims.
