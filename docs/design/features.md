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
- **The search uses up to 500,000 rows.** With 50,000, it found nothing on French motor claims.
