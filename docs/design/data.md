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
