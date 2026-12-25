# Comparing models: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Models are compared on identical rows.** One call makes the folds and fits every model on them,
  so data, target and folds cannot differ between models. The deviance decides, never Gini or total
  A/E, because a model can rank well and be badly calibrated, or the reverse.
- **Intervals for a comparison** come from the difference in deviance on each row, added up by
  customer. In a simulation with 1 to 8 rows for each customer, the 95% interval held the true
  value 94% of the time, against 86% when every row was treated as independent.
