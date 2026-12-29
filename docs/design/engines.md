# Engines: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../models.md) explains the terms.

- **The cache treats a folder of private engines as one unit.** An edit to any file fits them all again. Following
  each engine's imports would refit fewer, but could miss one. The folder is only read again at the start of a fit or
  comparison, so an edit during a long run cannot mix two versions in one result.
- **CatBoost has no gamma loss,** so a Tweedie distribution with a power of 1.99, which is close to a gamma, is used
  instead. CatBoost also starts from the average, which is stored with the model.
- **CatBoost and LightGBM are optional,** because CatBoost brings pandas and plotly with it.
- **Five fits are averaged.** One boosted fit depends on which rows decide when it stops, and which rows each tree
  samples. On French motor data, a new seed moved the typical price by 5 to 6% for a single fit and by 2% for an
  average of five. The settings were chosen on 68 public datasets and then checked on 54 others. On 45 general ones,
  XGBoost improved on 30 and got worse on 10. On 9 sets of motor claims, the scores hardly changed.
- **From 50,000 rows, trees are not fitted again** once their number is known. The five fits leave out
  different rows, so together they use all the data. Results on 406,808 French policies, averaged over two splits:

  | Engine | Seconds, fitted twice | Once | Deviance explained, fitted twice | Once |
  | --- | --- | --- | --- | --- |
  | XGBoost | 18 | 12 | 6.47% | 6.49% |
  | LightGBM | 20 | 13 | 6.63% | 6.59% |
  | IBLM | 27 | 21 | 6.48% | 6.49% |
  | CatBoost | 195 | 103 | 6.32% | 6.31% |

  Smaller data keeps the second fit, because it is quick there and slightly better. On 12 public datasets of 10,000 to
  60,000 rows, CatBoost explained a typical 0.1 points less without it, and up to 0.9 less. On 45 of up to 10,000
  rows, IBLM got worse on 23 and better on 6. With dates, every fit would miss the latest rows, so the second fit is
  kept.
- **Tried and left out.** Deeper or shallower trees, and an equal blend of the GLM with XGBoost, lost
  on more of the 68 datasets than they won. The blend helped counts slightly and hurt the rest.
- **Why these newer models.** Chosen in December 2026:
  - *Kumo Tabular* led the TabArena and BeyondArena benchmarks, and is one of the few leaders whose
    weights allow commercial use. TabPFN 2.5 and later, TabFM, LimiX-2 and EXAONE do not without a
    paid licence. See [Pretrained networks](#pretrained-networks).
  - *TabM* is among the strongest networks trained from scratch, and such networks do better than pretrained ones on
    large data and on data split by time. It can be trained on any loss.
  - *EBM* came close to boosting on French motor claims in a 2026 study with 50 splits (Risks 14(12),
    291). In that study, the actuarial networks CANN and LocalGLMnet gained less than half as much.
- **Licences.** All but that of TabFM allow commercial use: InterpretML (EBM) is MIT, TabM and `structured-data-models`
  are Apache 2.0, the Kumo weights are OpenMDW 1.1 and TabICLv2 is BSD.
- **PyTorch for the CPU.** `uv` takes it from PyTorch's own index, because the build on PyPI for Linux
  brings 5 GB of graphics card libraries. With `pip` on Linux, add
  `--extra-index-url https://download.pytorch.org/whl/cpu`.
- **Matching the total.** Models with a log link are scaled so that total expected equals total actual on the training
  data. Boosting and non-canonical GLMs do not guarantee this by themselves.
- **Scaled targets.** Gamma, Tweedie and Gaussian targets are divided by a typical size before
  fitting, so defaults such as XGBoost's `min_child_weight` do not depend on currency or units.
- **The GLM prior.** `alpha = dispersion / (prior_sd² × total weight)` makes the ridge penalty equal to a normal prior
  on each effect. As the data grows, the prior matters less.

## Pretrained networks

`kumo`, `tabicl` and `tabfm` differ in one file each. `models/pretrained.py` holds the rest. The library
`structured-data-models` runs all three.

**Accuracy.** Points of deviance explained on unseen rows, against `kumo` with its defaults, on public datasets with up
to 5,000 training rows. "Clearly" is by more than 1.96 standard errors of the difference:

| Model | Datasets | Clearly better | Clearly worse | Average difference |
| --- | --- | --- | --- | --- |
| `xgboost` | 20 | 0 | 16 | -4.6 |
| `tabicl` | 20 | 0 | 6 | -1.4 |
| `kumo` and `tabicl`, averaged | 20 | 0 | 1 | -0.3 |
| `kumo` with `{"size": "medium"}` | 20 | 2 | 0 | +0.2 |
| `tabm` | 16 | 0 | 11 | -5.0 |
| RealMLP | 9 | 0 | 8 | -8.7 |

Each dataset has one split, and XGBoost was not tuned, so read small differences with care.

- **`kumo` stays the first choice.** Its medium size took four times as long for the small gain above, so it is a
  setting and not the default.
- **`tabicl` is there as a second opinion** that shares neither its weights nor its training data with `kumo`, and is
  as free to use. Averaging the two did not help, so there is no built-in average.
- **`tabfm` must be asked for twice,** by name and by accepting its licence, because the licence does not allow a
  figure from it to be used for a price. The terms are in the notes of every model it makes. It is tested with a small
  random network of the same design, not with its real weights: only a person can accept the licence for their own
  use.
- **Averages with XGBoost** explained one point less than `kumo` alone with up to 5,000 rows. With 30,000 rows, of
  which `kumo` reads 10,000, the two were level on average: clearly better on 1 dataset of 10 and clearly worse on 1.
  `"kumo and xgboost"` learns its weights, so it needs no engine of its own.
- **Left out:** RealMLP, which lost to `tabm` as well, and needs a library that fails with current PyTorch. TabPFN 2.5
  and later, LimiX-2 and EXAONE do not allow commercial use without a paid licence. Logs of claim sizes, which changed
  little (better on 1 of 8, worse on 1).

**Claims and exposure.** These networks have no weights and no claims distribution, and other tests of pretrained
models on claims did poorly for that reason. Instead, up to half the sample is drawn in proportion to claims, and the
rest in proportion to exposure. The odds of a new row belonging to the first group, scaled for the size of each, are
its claim rate relative to the average. On 60,002 French policies this explained 4.8% of deviance from 3,000 rows,
against 2.7% when it predicted the claim rate directly.

- **The total is matched on rows drawn from all of the training data.** It used to be only those outside the sample.
  Those rows are not typical, because rows with claims or long exposure are the most likely to be in the sample. On
  unseen Swedish motor data, actual claims were then 25% above expected. They are now 3.5% above, against 6.6% for
  XGBoost. Keeping rows aside for this did slightly better, but would lose their claims from the sample.
- **For a rare yes or no, up to half the sample has the rare answer,** and the odds are corrected for it. This applies
  when under 20% of rows have it and there are more rows than the sample holds. Deviance explained from 30,000 rows,
  averaged over two splits:

  | Data | Rare answer | Drawn evenly | Up to half rare | XGBoost |
  | --- | --- | --- | --- | --- |
  | Bank marketing | 11.7% | 48.3% | **49.5%** | 46.1% |
  | Belgian motor | 11.2% | 2.4% | 2.5% | 2.6% |
  | Australian motor | 6.8% | 3.3% | 3.5% | 3.3% |
  | French motor | 5.0% | 6.1% | 6.7% | 6.2% |
  | Norwegian motor | 4.6% | 5.1% | **5.4%** | 5.2% |
  | Swedish motor | 1.1% | 9.5% | 9.6% | 9.7% |

  Bold is clearly better than drawing evenly.
- **It reads 10,000 rows unless told otherwise.** With 30,000 rows it took five times as long. It explained 2.3 points
  more on bank marketing, 1.3 on incomes, 2.4 on workers' compensation (which could be chance) and 0.1 on video times.
  On French claim counts it explained 0.7 points less (which could be chance). There, the total was 17% out, because
  no rows were left outside the sample to match it on. Averaging four samples of 10,000 gained less than one of 30,000
  and took longer, so there is no setting for it.

**Use of the library.**

- **Classes are read by name.** The library shuffles them, in an order set by the seed. When they were read by
  position, the odds were reversed for 55 of 100 seeds. The default seed was not affected with up to 40 features.
- **Numbers outside the training range are clipped to it,** as in other engines. Without this, Kumo's predictions
  changed direction beyond the last training value.
- **Quantiles are its own.** It gives 999 for each row, so nothing is fitted for each level. They are summarised 4,096
  rows at a time, because all of them would fill the memory.
- **The weights are not used in tests.** They are too large to download each time, so a small substitute with the same
  interface is used, and it shuffles its classes too. To test the real networks, run
  `REAL_NETWORKS=1 uv run pytest -k "kumo or tabicl"` on Linux. Do this before a release and when the library is
  upgraded.
