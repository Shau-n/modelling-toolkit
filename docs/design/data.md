# Data and splits: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

For contributors. The [data guide](../data.md) explains how to use what is described here.

- **A change to the code refits saved results.** The cache key includes a hash (a short code) of the source. Editing any
  file in `core/` or `data/` makes all saved data out of date, and editing `models/` does the same to fitted models.
  This rebuilds more than strictly necessary, but there is no version number to forget.
- **Strong predictors are asked about, not dropped.** Strength cannot tell a leak from last year's
  premium. A cut-off of 0.98 on correlation removed the premium and missed a leaked score with an
  AUC of 0.994 on a rare target, which is why AUC is used for events.
- **Categories are scored on rows left out.** Ordinary measures favour columns with many levels. Group
  means are scored leave-one-out, or on the other half of the rows for AUC, to remove that bias.
- **Splits store membership only,** one small integer per row, not three copies of the data.
- **Integers stop at 32 bits.** Smaller types save memory but overflow silently in feature
  arithmetic.
- **No pickles** (Python's own format for saved objects, which can run code when loaded). Engines store their state as
  JSON or the library's own model format, which is safe to load and survives Python upgrades.
- **The decisions file is only written when asked,** and `LoadData` never changes it. It holds roles
  and coarse types, not thresholds or fitted values.
- **Fold hashes differ from split hashes.** With the same seed, every training customer would fall
  in the same few folds.
- **Rows with the same features stay together,** in splits, folds and early stopping. On French motor claims, 38% of
  policies have the same nine rating factors as another. With LightGBM and five folds, twice:

  | Deviance explained | Folds at random | Repeats kept together |
  | --- | --- | --- |
  | Policies like another | 3.4%, 3.5% | 2.8%, 2.7% |
  | The other policies | 7.8%, 7.8% | 7.8%, 7.8% |

  So a fifth of what it seemed to explain on repeated policies came from having seen them, and
  [another study](https://github.com/oladri-renuka/claims-glm-vs-nets) of this data found the lead over a GLM a third
  too large. Other public sets were worse: on repeated rows, the share explained fell from 74% to 35% for white
  wine and from 69% to 63% for proteins. Rows without a repeat scored the same either way.
- **It is only done where a repeat is likely to be the same risk:** at least half of all combinations are
  distinct, and none holds over 5% of rows. If the likeness is chance after all, nothing is lost. In 60 splits of
  simulated policies, a GLM explained 2.0% either way. With under 1% of rows repeated, nothing changes.
- **Figures measured before 28 December 2026** in these guides split repeated policies at random. On French
  motor claims, they make boosting look better by 0.1 to 0.2 points of deviance explained.

## Charts

- **Calculations are in `data/summaries.py` and drawing in `data/plots.py`.** The cache ignores plot files, so
  a new colour does not rebuild anyone's data.
- **`plot_target` refuses test and holdout sets.** Picking bands or factors from them would make the
  final test results too good.
- **Ranges for the target** are Wilson intervals for events. For counts and amounts they are exact Poisson intervals,
  widened where results vary more than Poisson (over-dispersion). They are t intervals if the target can be negative.
  Those are wide enough with few claims, which a simple "plus or minus two standard errors" is not. A test simulates
  their coverage.
- **"No difference" is the overall average.** The title names a band only if it is clear after allowing for
  how many bands there are.
- **One measure for all pairs of columns.** It is the largest of Pearson, Spearman and how well the groups of
  one explain the other, scored leaving each row out so that many levels do not look like a link. It uses
  up to 50,000 rows and 20 columns. Only half of the square is drawn, as the other half repeats it.
- **A mix chart, not a population stability index (PSI).** A PSI of 0.1 does not say what moved. This names the group
  and the change in percentage points, with a range.
- **Bars over whole numbers cover the same count of numbers each.** Otherwise the shape has false spikes.
- **Missing values are always shown,** in grey and last, and never joined by a line.
- **The `__missing` flags that `CleanData` adds are left out,** because the missing chart shows the same.
