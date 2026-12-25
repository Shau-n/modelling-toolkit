# Data and splits: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Invalidation by source hash.** Editing any file in `core/` or `data/` invalidates all data
  artefacts, and editing `models/` invalidates fitted models. This rebuilds more than strictly necessary, but there is no version number to forget.
- **Strong predictors are asked about, not dropped.** Strength cannot tell a leak from last year's
  premium. A cut-off of 0.98 on correlation removed the premium and missed a leaked score with an
  AUC of 0.994 on a rare target, which is why AUC is used for events.
- **Out-of-sample scores for categories.** Ordinary measures favour columns with many levels. Group
  means are scored leave-one-out, or on the other half of the rows for AUC, to remove that bias.
- **Splits store membership only,** one small integer per row, not three copies of the data.
- **Integers stop at 32 bits.** Smaller types save memory but overflow silently in feature
  arithmetic.
- **No pickles.** Engines store their state as JSON or the library's own model format, which is safe
  to load and survives Python upgrades.
- **The decisions file is only written when asked,** and `LoadData` never changes it. It holds roles
  and coarse types, not thresholds or fitted values.
- **Fold hashes differ from split hashes.** With the same seed, every training customer would fall
  in the same few folds.

## Charts

- **Calculations are in `data/summaries.py` and drawing in `data/plots.py`.** The cache ignores plot files, so
  a new colour does not rebuild anyone's data.
- **`plot_target` refuses test and holdout sets.** Picking bands or factors from them would make the
  final test too kind.
- **Ranges for the target** are Wilson intervals for events, exact Poisson intervals widened for
  over-dispersion for counts and amounts, and t intervals if the target can be negative. Those are wide
  enough with few claims, which a simple "plus or minus two standard errors" is not. A test simulates
  their coverage.
- **"No difference" is the overall average.** The title names a band only if it is clear after allowing for
  how many bands there are.
- **One measure for all pairs of columns.** It is the largest of Pearson, Spearman and how well the groups of
  one explain the other, scored leaving each row out so that many levels do not look like a link. It uses
  up to 50,000 rows and 20 columns. Only half of the square is drawn, as the other half repeats it.
- **A mix chart, not a stability index.** A PSI of 0.1 does not say what moved. This names the group and the
  change in percentage points, with a range.
- **Bars over whole numbers cover the same count of numbers each.** Otherwise the shape has false spikes.
- **Missing values are always shown,** in grey and last, and never joined by a line.
- **The `__missing` flags that `CleanData` adds are left out,** because the missing chart shows the same.
