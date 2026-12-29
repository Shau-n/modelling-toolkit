# Comparing models: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../models.md) explains the terms.

- **Models are compared on identical rows.** One call makes the folds and fits every model on them, so data, target
  and folds cannot differ between models. Deviance (prediction error) decides which is best. Gini (how well a model
  ranks risks) and total A/E (actual divided by expected) never do. A model can rank well and still give the wrong
  level, or the reverse.
- **Ranges for a comparison** come from the difference in deviance on each row, added up by customer. In a simulation
  with 1 to 8 rows for each customer, the 95% range contained the true value 94% of the time, against 86% when every
  row was treated as independent.

## Charts

- **The range in `plot()` is for the gap to the best model,** not for each score. Scores rise and fall together
  because the rows are the same, so ranges for each would overlap even when one model always wins.
- **"By a clear margin" needs no allowance for how many models there are.** The best has to beat every other
  one, so more models make it harder to say by chance, not easier.
- **All folds together lead the title of `plot_folds()`.** The title never names only one fold that differs from the
  rest, because with five folds, one does so by chance 23% of the time.
- **A double lift chart sorts rows by the ratio of two models' predictions. Its title names a model only if actual is
  clearly on that model's side of the middle,** halfway between the two predictions. Only the two ends are tested,
  with an allowance for looking at both. The ranges ignore that the predictions are estimates too.
- **Ranges for actual stay inside what is possible.** Rates that cannot be negative use the exact Poisson range
  for a count with the same relative error, and shares use Wilson's. With 100 to 1,000 rows of made-up counts,
  amounts, shares and normal values, 95% ranges held the true value 93% to 98% of the time. With 30 rows, it was
  92% to 99%.
- **Bins of `differences()` are equally wide on a log scale and never cross the limits,** so the colours add up to the
  shares in the key. The most extreme 0.5% of rows at each end share a bar, so that a few rows do not stretch the
  scale. The limits themselves are plain percentages, 0.9 and 1.1, because people describe prices that way.
- **Predictions that can be negative have no ratio,** so `plot_differences()` refuses them.
