# Interactions: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../interactions.md) explains the terms.

- **Interactions are found inside each fit,** so every fold of a comparison searches again. The GLM fits its pairs
  together with its main effects. For other engines, a pair is a correction to the predictions, because that needs no
  support from the engine's own library, and works for engines added later.
- **The interaction search** was tested in two ways. On simulated data with no interactions, the GLM
  added a false pair in up to 7% of runs with 1,000 rows and 2% with 10,000. On 67 public datasets of up
  to 6,000 rows, it improved on 41 and got slightly worse on 3. A stricter limit of three
  standard errors gave no false pairs but missed more real ones. More than five pairs hardly helped.
- **What was not measured.** CatBoost was left out of the test of other engines on 64 datasets. Where XGBoost and
  LightGBM added a pair, it cut the deviance by 3 to 4%. `kumo` and `tabm` took two to three times as long to fit in a
  small simulated test.
- **Other engines have a stricter limit,** which rises with the number of pairs searched. With the GLM's limit, small
  datasets with many columns gave XGBoost and LightGBM false pairs that made them worse.
