# Engines: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Private engines are hashed as a folder.** Following each engine's imports would refit less, but could
  miss one. The folder is only read again at the start of a fit or comparison, so an edit during a long
  run cannot mix two versions in one result.
- **CatBoost has no gamma loss,** so a tweedie with a power of 1.99 stands in. It also starts from the
  average, which is stored with the model.
- **CatBoost and LightGBM are optional,** because CatBoost brings pandas and plotly with it.
- **Five fits are averaged.** One boosted fit depends on which rows stop it and which each tree samples.
  On French motor data, a new seed moved the typical price by 5 to 6% for a single fit and by 2% for
  an average of five. The settings were chosen on 68 public datasets and then checked on 54 others.
  On 45 general ones, XGBoost improved on 30 and got worse on 10. On 9 sets of motor claims, the
  scores hardly changed.
- **From 50,000 rows, trees are not fitted again** once their number is known. The five fits leave out
  different rows, so together they use all the data. Results on 406,808 French policies, averaged over two splits:

  | Engine | Seconds, fitted twice | Once | Deviance explained, fitted twice | Once |
  | --- | --- | --- | --- | --- |
  | XGBoost | 18 | 12 | 6.47% | 6.49% |
  | LightGBM | 20 | 13 | 6.63% | 6.59% |
  | IBLM | 27 | 21 | 6.48% | 6.49% |
  | CatBoost | 195 | 103 | 6.32% | 6.31% |

  Smaller data keeps the second fit, because it is quick there and slightly better. On 12 public datasets of
  10,000 to 60,000 rows, CatBoost explained a typical 0.1 points less without it, and up to 0.9 less. On 45 of up
  to 10,000 rows, IBLM got worse on 23 and better on 6. With dates, every fit would miss the latest rows, so it is kept.
- **Tried and left out.** Deeper or shallower trees, and an equal blend of the GLM with XGBoost, lost
  on more of the 68 datasets than they won. The blend helped counts slightly and hurt the rest.
- **Why these newer models.** Chosen in December 2026:
  - *Kumo Tabular* led the TabArena and BeyondArena benchmarks, and is one of the few leaders whose
    weights allow commercial use. TabPFN 2.5 and later, TabFM, LimiX-2 and EXAONE do not without a
    paid licence. It beat TabICLv2, the main open alternative, on all 9 datasets we tried.
  - *TabM* is among the strongest networks trained from scratch, and those hold up better than
    pretrained ones on large data and data split by time. It can be trained on any loss.
  - *EBM* came close to boosting on French motor claims in a 2026 study with 50 splits (Risks 14(12),
    291). In that study, the actuarial networks CANN and LocalGLMnet gained less than half as much.
- **Licences.** All allow commercial use: InterpretML (EBM) is MIT, TabM and the Kumo code are Apache 2.0, and the Kumo
  weights are OpenMDW 1.1.
- **Claims and exposure in Kumo.** It has no weights and no claims distribution, and other tests of
  pretrained models on claims did poorly for that reason. Instead, up to half its sample is
  drawn in proportion to claims, and the rest in proportion to exposure. The odds of a new row
  belonging to the first group, scaled for the size of each, are its claim rate relative to the average. On 60,002 French policies this explained
  4.8% of deviance from 3,000 rows, against 2.7% when it predicted the claim rate directly.
- **Kumo's weights are not used in tests.** They are too large to download each time, so a small
  stand-in with the same interface takes their place. To test the real network, on Linux run
  `REAL_KUMO=1 uv run pytest -k kumo`. Do this before a release and when its library is upgraded.
- **PyTorch for the CPU.** `uv` takes it from PyTorch's own index, because the build on PyPI for Linux
  brings 5 GB of graphics card libraries. With `pip` on Linux, add
  `--extra-index-url https://download.pytorch.org/whl/cpu`.
- **Rebalancing.** Models with a log link are scaled so that total expected equals total actual on
  the training data. Boosting and non-canonical GLMs do not guarantee this by themselves.
- **Scaled targets.** Gamma, Tweedie and Gaussian targets are divided by a typical size before
  fitting, so defaults such as XGBoost's `min_child_weight` do not depend on currency or units.
- **The GLM prior.** `alpha = dispersion / (prior_sd² × total weight)` makes the ridge penalty a
  normal prior on each effect. Its strength relative to the data falls as the data grows.
