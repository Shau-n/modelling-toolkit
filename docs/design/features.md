# Features: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

For contributors. The [features guide](../features.md) explains how to use what is described here.

- **Which features `+ features` tries.** Seven kinds from Kaggle solutions were tested on 68 public
  datasets. Arithmetic, comparisons with a group and target averages of pairs helped. How common a
  category is, target averages of one column and counts of gaps did not. Triples of columns gained the
  GLM a little and hurt XGBoost.
- **Target averages are searched in two halves.** Each half's averages come from the other, and a fold
  is only judged against its own half. With ordinary folds, 7 of 40 samples with nothing to find
  wrongly passed the test.
- **How the figures in the guide were measured.** Each of the 46 general datasets was split five ways. On the 9 insurance
  sets, the GLM was tested on five splits, and the other two on one. The settings were chosen on 68 other datasets,
  but an earlier run on these 46 exposed a flaw that is now fixed, so the figures are slightly too good.
- **With interactions,** the share of French motor deviance that the GLM explains, averaged over three splits:

  | Target | GLM | + features | + interactions | Both |
  | --- | --- | --- | --- | --- |
  | `ClaimNb` as published | 5.3% | 6.4% | 6.9% | 7.2% |
  | Only claims with a recorded cost | 4.8% | 5.1% | 5.3% | 5.3% |
- **Words in free text.** Eight public datasets with text, up to 20,000 rows of each, were split once: 60% to fit and 40%
  to test. Share of deviance explained, without words and with them:

  | Data | GLM | + words | XGBoost | + words |
  | --- | --- | --- | --- | --- |
  | Workers' compensation claim costs | 16.8% | 19.9% | 16.3% | 21.2% |
  | Wine prices | 65.1% | 66.7% | 67.8% | 68.9% |
  | Department store prices | 64.7% | 82.7% | 68.2% | 82.4% |
  | Clothing reviews | 0.4% | 44.9% | 0.7% | 44.4% |
  | Fraudulent job adverts | 5.3% | 32.3% | 6.6% | 33.2% |
  | Second-hand prices | 37.4% | 43.5% | 38.0% | 45.1% |
  | Book prices | 23.2% | 27.9% | 26.8% | 31.9% |
  | Shares of news articles, from the title | 1.05% | 0.98% | 1.16% | 1.16% |

  On the news articles, `+ features` chose not to use them. The settings were chosen on the same eight datasets with
  another split, so the figures are slightly too good.
- **Words have effects, not a column each.** One number for each text works with every engine, and its words can be
  read. Compressing word counts to a few columns (singular value decomposition of TF-IDF, which gives rare words more
  weight) did worse. Embeddings from a language model may do better, but need a large download and cannot be explained
  word by word.
- **Not added: hundreds of combinations at once.** Kaggle winners make many features and let boosting choose between
  them. On 31 public datasets with XGBoost, the best 200 made deviance over 1% better on 15 and over 1% worse on 14.
  Month and weekday of a date also gave no reliable gain on workers' compensation claims.
- **The search uses up to 500,000 rows.** With 50,000, it found nothing on French motor claims.
