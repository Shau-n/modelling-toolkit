# Developing

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

## Commands

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
```

Every pull request runs these on Linux and Windows.

**If you change a default on purpose,** the reference tests fail until you approve the new results:

```bash
uv run python tests/reference_models.py --update
```

This needs Linux or WSL, because XGBoost gives different results on Windows from the same seed. It
prints a table of old and new results. Put it in the pull request with the reason for the change.

**The audit** runs the toolkit on 104 public datasets. See [audit/README.md](../audit/README.md).

## How it fits together

Each public function is a **stage**. A stage takes a `Dataset`, returns one or more, and stores its
result under a key made from everything that could change it.

```
file ──> LoadData ──> CleanData ──> SplitData ──> train ──> FitModel ──> Model
                                        │          │                       │
                                        │          └──> CompareModels      │
                                        └───────> test ──> EvaluateModel <─┘
```

`BuildModel` calls these in order and adds nothing of its own.

A `Dataset` is a polars table with two additions: **roles** (target, exposure, time, group,
excluded) and a **fingerprint**. A stage's fingerprint includes its input's fingerprint, so a
change anywhere flows through to everything after it.

## Modules

| Module | Responsibility |
| --- | --- |
| `core/cache.py` | Fingerprints, `run_stage`, storage and housekeeping |
| `core/dataset.py` | `Dataset`, `Roles` and `Exclusion` |
| `core/settings.py` | Cache folder, default seed and messages |
| `data/readers.py` | File formats |
| `data/parse.py` | Types for data that arrived as text |
| `data/roles.py` | Exposure, time, identifier and leakage rules, with their thresholds |
| `data/association.py` | Exact copies of the target, and how strongly a column alone predicts it |
| `data/load.py`, `clean.py`, `split.py` | The stages |
| `data/decisions.py` | The decisions file, and how new data differs from it |
| `data/derive.py` | `Dataset.with_frame` |
| `models/objectives.py` | Target distributions, their deviance, and how one is inferred |
| `models/encoding.py` | What is learned about features, and matching new data to it |
| `models/features.py` | Features made from other columns: their names, what they learn, and rebuilding them |
| `models/feature_search.py` | What `+ features` does: finding the ones an engine needs |
| `models/engines/` | `Engine`, the interface for modelling libraries, and every engine, one to a file |
| `models/private.py` | Engines kept outside the toolkit, and noticing when they are edited |
| `models/interactions.py` | What `+ interactions` does: the search for pairs, and their effects |
| `models/corrections.py` | Adds interactions to every engine that does not handle them itself |
| `models/spatial.py` | What `+ spatial` does: a surface over latitude and longitude, for any engine |
| `models/ridge.py` | The penalised regression that fits the GLM and interactions |
| `models/boosting.py` | What the boosting engines share, and averaging of fits |
| `models/fit.py`, `models/model.py` | `FitModel`, and the `Model` it returns |
| `models/quantiles.py` | `FitQuantiles`, and the `QuantileModel` it returns |
| `models/metrics.py` | Gini, deviance and other summary statistics |
| `models/crossfit.py` | Folds, and predictions for rows a model was not fitted on |
| `evaluation/compare.py` | `CompareModels`, its intervals and double lift |
| `evaluation/evaluate.py` | `EvaluateModel`, its tables and the holdout log |
| `evaluation/coverage.py` | What `EvaluateModel` returns for quantiles |
| `evaluation/bins.py`, `plots.py` | Bins of equal exposure, and charts |
| `causal/encode.py` | Columns as numbers, and how they vary together in each half of the data |
| `causal/graph.py` | The search for a graph, and which of its arrows are settled |
| `causal/suggest.py` | `SuggestCauses`, and the `Causes` it returns |
| `causal/effect.py` | What to expect without a change, by three methods, and their intervals |
| `causal/change.py` | `MeasureChange`, and the `ChangeEffect` it returns |
| `causal/plot.py` | Charts of causes and of a change |
| `forecasting/series.py` | One value for each period, from dated rows |
| `forecasting/methods.py` | The forecasting methods, and how they are combined |
| `forecasting/forecast.py`, `plot.py` | `ForecastSeries`, the `Forecast` it returns, and the chart |
| `reserving/triangles.py` | `MakeTriangles`: each layout of claims data, and the `Triangles` it returns |
| `reserving/methods.py`, `bootstrap.py` | The reserving methods, Mack's standard error and the simulation |
| `reserving/bayes.py` | The Bayesian reserving model and its sampler |
| `reserving/estimate.py` | `EstimateReserves`, and the `Reserves` it returns |
| `reserving/explain.py`, `plot.py` | Reserves in words, and the charts |
| `severity/curves.py` | The severity curves and their tail: shares above, quantiles and limited means |
| `severity/estimate.py` | Fitting them with limits and deductibles, and the draws behind each range |
| `severity/fit.py`, `plot.py` | `FitSeverity`, the `Severity` it returns, and the chart |
| `underwriting/familiar.py` | How many training rows are like a new case |
| `underwriting/recommend.py` | `RecommendTerms`, and the `Recommendations` it returns |
| `workflow.py` | `BuildModel` |

Imports go one way: `workflow` uses `evaluation`, which uses `models`, which uses `data`, which uses `core`. `causal` uses `models` and `data`. `forecasting` uses `core`, one helper from `models` and the chart styles in `evaluation`. `reserving` uses only `data` and `core`, and `severity` only `core`. `underwriting` uses `models`, `severity` and the bins in `evaluation`. `core` does not import from `data`, except inside three `Dataset` methods.

## Rules to keep

1. **Nothing is learned before the split.** Loading and cleaning may only apply fixed rules.
   Medians, encodings and scalings belong to model fitting. The strength
   ranking in `SplitData` sees training rows only. The one check on all rows is for exact copies of
   the target, which is a matter of fact and not an estimate.
2. **Every inference is announced and can be overridden.** When the data cannot settle a question,
   ask with a note that starts "Decision needed", and say which arguments answer it.
3. **Everything that affects a result is in its key.** Pass new options to `run_stage` as inputs.
   Source code and library versions are included through its `code` and `libraries` arguments. Pass
   `per_system=True` if a library's random numbers differ between Windows and Linux.
4. **Results are lazy.** A cache hit reads only a small JSON file. The table is read when
   `Dataset.frame` is first used.
5. **Damaged entries are rebuilt.** A hit checks the metadata and the size of the data file. Damage
   that keeps the size the same is only found on reading, which raises an error that says to use
   `force=True`.

## Extending it

**A file format:** add a function to `data/readers.py` and decorate it with `@reader(".ext")`.
Use `typed=False` if the format stores plain text, and `library=` if a package other than polars
does the parsing, so that upgrading it refreshes the cache.

**A naming convention** (say, your own name for exposure): edit the patterns at the top of
`data/roles.py`.

**A modelling library:** it takes one file in `src/`, and tests point out the steps you miss.

1. Put a new file in `models/engines/`, with a subclass of `Engine` that has `libraries`, `fit` and
   `predict` and is decorated with `@engine("name")`. It is found automatically. `xgb.py` is an example.
   Subclass `Boosting` instead to average several fits. Encoding, exposure, scaling, balancing, caching,
   saving and evaluation are done for you.
2. Add its packages to an extra in `pyproject.toml`, and run `uv lock`.
3. Add an entry to `tests/engine_examples.py`. Every shared test then covers it.
4. Name it in the docstring of `FitModel` and in `docs/models.md`.
5. Record its first results with `uv run python tests/reference_models.py --update`. On Linux,
   `uv run python tests/test_systems.py name` saves a small model for the check on Windows.

`+ features` and `+ interactions` work with it straight away, and the tests try both on every engine.
`Engine` lists the optional settings, such as cheaper extra fits for those searches (`quick`). An engine
can also stay [outside the toolkit](engines.md).

**A kind of feature:** give it a name format and its arithmetic in `models/features.py`, then add it to
`candidates` in `models/feature_search.py`. Whatever it learns must be JSON.

**A forecasting method:** add a function to `forecasting/methods.py` and decorate it with `@method("name")`.
If it needs another library, list that in `LIBRARIES`.

**A stage:** write a `compute` function that returns a frame and a metadata dictionary, then call
`run_stage`. `data/clean.py` is the shortest example.

**A guide:** each topic has one file in `docs/`, and one row in the README's table of guides. Copy the
warning at the top of this one, then lead with the shortest working example. Keep reasons and measurements in "Design choices" below.

## Design choices

- **Invalidation by source hash.** Editing any file in `core/` or `data/` invalidates all data
  artefacts, and editing `models/` invalidates fitted models. This rebuilds more than strictly necessary, but there is no version number to forget.
- **Private engines are hashed as a folder.** Following each engine's imports would refit less, but could
  miss one. The folder is only read again at the start of a fit or comparison, so an edit during a long
  run cannot mix two versions in one result.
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
- **CatBoost has no gamma loss,** so a tweedie with a power of 1.99 stands in. It also starts from the
  average, which is stored with the model.
- **CatBoost and LightGBM are optional,** because CatBoost brings pandas and plotly with it.
- **Five fits are averaged.** One boosted fit depends on which rows stop it and which each tree samples.
  On French motor data, a new seed moved the typical price by 5 to 6% for a single fit and by 2% for
  an average of five. The settings were chosen on 68 public datasets and then checked on 54 others.
  On 45 general ones, XGBoost improved on 30 and got worse on 10. On 9 sets of motor claims, the
  scores hardly changed.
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
- **Which features `+ features` tries.** Seven kinds from Kaggle solutions were tested on 68 public
  datasets. Arithmetic, comparisons with a group and target averages of pairs helped. How common a
  category is, target averages of one column and counts of gaps did not. Triples of columns gained the
  GLM a little and hurt XGBoost.
- **Target averages are searched in two halves.** Each half's averages come from the other, and a fold
  is only judged against its own half. With ordinary folds, 7 of 40 samples with nothing to find
  passed the test.
- **The search uses up to 500,000 rows.** With 50,000, it found nothing on French motor claims.
- **Rebalancing.** Models with a log link are scaled so that total expected equals total actual on
  the training data. Boosting and non-canonical GLMs do not guarantee this by themselves.
- **Scaled targets.** Gamma, Tweedie and Gaussian targets are divided by a typical size before
  fitting, so defaults such as XGBoost's `min_child_weight` do not depend on currency or units.
- **The GLM prior.** `alpha = dispersion / (prior_sd² × total weight)` makes the ridge penalty a
  normal prior on each effect. Its strength relative to the data falls as the data grows.
- **IBLM trains on actual / expected,** with weights that give the same gradients as starting from the GLM.
  Giving XGBoost the GLM as its starting point (`base_margin`) makes it score every earlier tree again in
  each round (version 3.5). One fit on 406,808 policies then took over 2 minutes, not 11 seconds.
- **IBLM's GLM sees the rows that stop the trees.** Fitting another GLM without them gave more trees, which helped
  where there was much to correct and hurt where there was little. This way is simpler and more cautious.
- **IBLM against the others** on 12 insurance datasets, with 5 folds and up to 40,000 rows: clearly better than the
  GLM on 4 and never clearly worse. It was clearly worse than XGBoost on 4 and never clearly better. Its
  adjusted relativities alone, without the trees, predicted French claims slightly worse than the GLM.
- **The GAM sets its penalties by REML,** with the update of Fellner and Schall (Wood and Fasiolo, 2017),
  on glum's fits. This needs no new package: pyGAM requires an older SciPy, and searches a grid instead.
  On equal groups it matches Bühlmann's credibility. In 60 simulated portfolios, its 95%
  intervals held the true curve 94% of the time.
- **The GAM's curves** have 13 knots, two of them near the ends for the youngest and oldest drivers. On
  French motor claims this explained more than 10 evenly spaced ones, and elsewhere it made no difference.
  Long-tailed features are curved on a log scale, or their few large values would decide how smooth the
  rest is. That helped 18 of 50 public datasets and hurt 5.
- **The GAM against the GLM:** on those 50 datasets, of 300 to 15,000 training rows, it explained more of the
  test set on 36 and less on 9, counting gaps of more than 0.2 points. Seven of the 9 were yes or no targets,
  mostly with under 1,000 rows.
- **Interactions are found inside each fit,** so every fold of a comparison searches again. The GLM fits
  its pairs together with its main effects. For other engines, a pair is a correction to the
  predictions, because that needs nothing from the library and works for engines added later.
- **The interaction search** was tested in two ways. On simulated data with no interactions, the GLM
  added a false pair in up to 7% of runs with 1,000 rows and 2% with 10,000. On 67 public datasets of up
  to 6,000 rows, it improved on 41 and got slightly worse on 3. A stricter limit of three
  standard errors gave no false pairs but missed more real ones. More than five pairs hardly helped.
- **Other engines are held to a stricter limit,** which rises with the number of pairs searched. With
  the GLM's limit, small datasets with many columns gave XGBoost and LightGBM false pairs that made
  them worse.
- **The surface replaces the coordinates.** With `+ spatial`, the engine does not see latitude and
  longitude. On 163,000 Belgian policies, a GLM that kept its curves of them explained 3.35% on unseen
  postcodes, against 3.50% without, because the curves left too little for a surface to pass in two of five folds.
- **A surface has to help in places left out,** by two standard errors, or it is not added. In 140
  simulated datasets with no pattern, none was. The engine's part comes from fits without each row, so a
  surface cannot learn from what a boosted model has memorised.
- **Both surfaces use at most 200 knots,** which makes them one small ridge regression that works with
  every distribution. With a knot at every place, they match the usual kriging formula and scipy's spline.
- **Inverse distance weighting was left out,** because it did not beat the GLM alone on random folds.
- **The decisions file is only written when asked,** and `LoadData` never changes it. It holds roles
  and coarse types, not thresholds or fitted values.
- **Models are compared on identical rows.** One call makes the folds and fits every model on them,
  so data, target and folds cannot differ between models. The deviance decides, never Gini or total
  A/E, because a model can rank well and be badly calibrated, or the reverse.
- **Intervals for a comparison** come from the difference in deviance on each row, added up by
  customer. In a simulation with 1 to 8 rows for each customer, the 95% interval held the true
  value 94% of the time, against 86% when every row was treated as independent.
- **Quantiles come from one XGBoost model each,** fitted to logs. Nine methods were compared on 11 public sets
  of claim amounts, with up to 8,000 claims, 3 folds and levels from 50% to 99%. Loss removed, averaged
  over the levels and sets:

  | Method | Loss removed |
  | --- | --- |
  | One XGBoost model for each quantile | 20.3% |
  | One small neural network for all quantiles | 20.5% |
  | A penalised linear model for each quantile | 18.5% |
  | XGBoost's mean times one quantile of actual / expected | 17.2% |
  | The GLM's mean times the same | 14.3% |

  The network's lead is too small to matter, and it needs PyTorch. One XGBoost model for all quantiles
  removed 19.2%, but was worse than no factors at 99% on 7 of the 11 sets. Fitting each quantile to the
  errors of a mean model removed 20.7%, which did not justify a second model. Leaves grow with the
  level, to hold about 10 rows beyond it.
- **Causes are searched for with one covariance matrix.** Numbers enter as three curves of their rank
  and categories as levels, so mixed and curved data work and rows cost little. The search is BOSS
  (Andrews et al., 2023) with basis functions (Ramsey et al., 2025). On purely categorical networks, a
  test on full contingency tables (PC) was slightly more precise, but it cannot use numbers.
- **Each link points the way that most halves of the data settled on.** `links`, `edges` and the chart
  share this one graph. The best graph on all the data picks a direction at random where either fits.
  In 150 datasets with known causes, it disagreed with the halves on about 5% of the links that they
  had settled, and the halves were right about four times in five.
- **Links between features count at most 10,000 rows as evidence.** In simulations of 100,000 rows,
  using them all lowered the share of correct links from 95% to 83%, because small misfits then look
  like links. The target uses every row, because the causes of rare events are weak.
- **A cause of the target has to pass a chi-squared threshold, not BIC.** With claims simulated on
  20,000 real motor policies, BIC found 76% of the causes and this found 95%, with no false ones. BIC
  asks too much of categories with many levels.
- **A change is measured without CausalPy,** which covers the same three designs. It needs PyMC below
  version 6, and has no exposure or claims distribution. On deaths in England and Wales from 2020, a time series gave
  4,448 extra a month here and 4,268 in CausalPy 0.9. For California's tobacco law, difference in
  differences gave the published -27.3 packs, and synthetic control gave -17.1. Published
  versions of the latter run from -11.1 to -19.6 (Arkhangelsky et al., 2021).
- **The spread between units sets the interval for a change,** not the number of rows. The variance of a
  unit has one part that falls with its size and one that does not (Ferman and Pinto, 2019), which also
  works for one affected unit. It is never narrower than chance in the affected group's own rows allows. In simulations with no effect, 95% intervals held the truth 90 to 98% of
  the time for difference in differences and 93 to 98% for synthetic control.
- **One change date at a time.** Comparing groups that changed at different dates in one regression can
  give the wrong sign.
- **The severity tail holds the largest 5% of claims,** with a normal prior on its shape (mean 0.3, standard
  deviation 0.25). On ten public sets of claims, a sample of 1,000 put the 99.9% claim within a root mean
  square error of 35% on the log scale, against 43% with no prior and 58% with the largest 10% and no
  prior. The prior matters little above a few hundred large claims.
- **Severity is fitted in two parts.** The curve for ordinary claims is fitted only to those below the
  tail, so large claims cannot bend it. The two parts need not meet smoothly. Limits and deductibles
  enter the likelihood of both, as in the R package actuarialfitdist.
- **Tried and left out for severity:** a tail of at most 250 claims. It was better at 99.98% with 20,000
  claims, but put the average claim 10% too low on Washington workers' compensation.
- **A case is referred when two kinds of model disagree.** Claims were simulated on four public portfolios from
  six kinds of model, with 15,000 training rows. "Badly wrong" is more than 1.5 times too high or too low.
  The first four rows each flag up to 5% of cases, for XGBoost:

  | Flagged by | Badly wrong if flagged | If not |
  | --- | --- | --- |
  | The GAM disagrees | 45% | 9% |
  | 8 refits on resampled rows differ | 20% | 9% |
  | The five averaged fits differ | 19% | 9% |
  | 8 GLMs on resampled rows differ | 15% | 10% |
  | Few training rows like it (6% of cases) | 24% | 9% |

  The result does not depend on what made the claims. Without the runs where that was XGBoost or a GAM,
  the first row is 43% against 10%. LightGBM was a poor second opinion, because it makes the same mistakes.
- **At most 5% of training rows count as disagreeing.** On 407,000 French motor policies, XGBoost and the GAM
  were over 1.5 times apart on 18%, mostly because the GAM misses interactions.
- **Limits need 10 claims above them.** In samples of 1,000 claims from six public sets, the cost of the layer
  from half a limit up to it was typically 15% out with 10 to 19 claims above the limit, 39% with 1 or 2, and
  51% with none.
- **Fold hashes differ from split hashes.** With the same seed, every training customer would fall
  in the same few folds.
- **Forecasts are a median of three methods.** Chosen on 1,020 series from the M4 competition. No single
  method was reliably better than the median, and adding a fourth (CES) did not help. ARIMA's approximate
  search takes a third of the time and scored the same.
- **Forecast ranges are the widest of the three.** The median of the ranges, meant to hold 90% of values, held
  73% for yearly series and 86% for monthly ones. The widest held 84% and 92%, with a better interval score.
- **Short histories have their season taken out first.** With 2 or 3 years of months, ETS and Theta often
  miss a clear season. A regression on a line and the season finds it, if its p-value is below 0.05.
  On 200 monthly M4 series cut to 2 years, this lowered the error by 14%. From 4 years, it did not help.
- **Weekly series** mix a yearly season in ETS and Theta with an ARIMA that has none. This was chosen on
  80 M4 series and checked on 117 others, where the miss was 63% lower than repeating the last year.
- **Forecasting needs pandas 2,** because `statsforecast` does not allow pandas 3. It is therefore optional,
  and the development environment uses pandas 2 as well. Nothing else in the toolkit needs pandas 2.
- **Reserving is not an engine and is not cached.** It works on triangles, not rows, and takes under
  five seconds. Its results match the published ones for the RAA and Taylor-Ashe triangles, and those of the
  `chainladder` package, which is not a dependency because it brings pandas and scikit-learn.
- **Dated periods count back from the valuation date,** so years end in June for data to June. Calendar
  years would leave the last one part-complete, which the chain ladder reads as low cost.
- **No reserving method is called the best.** On 173 US triangles, Bornhuetter-Ferguson with the data's
  own average was closer than the chain ladder half the time, on paid and on incurred cost.
- **The Bayesian reserving model joins two by Meyers** (CAS monographs 1 and 8): a change in settlement
  speed, and a link between neighbouring years. On older paid data, the link alone left 13% of
  outcomes below its 5% level, and the two together left 3%. It is sampled
  here in NumPy, with the linear terms integrated out, so it needs no PyMC or Stan. He developed his on data from 1988 to
  1997, and the results for 1998 to 2007 are from data he did not use.
- **It needs nine periods.** With seven or fewer, a few extreme simulations pulled its average to 1.3 times
  the outcome or more. With 20 it takes 20 seconds and had not settled.
- **Reserving ideas tried and left out,** in December 2026:
  - *Claim-by-claim reserving* (Richman and Wüthrich, 2026, arXiv 2603.11660). On 168,000 French fire and damage claims valued
    in 6 to 8 different years, linear models of each claim were hardly closer than the incurred chain ladder (1.4% average error against 1.5%), and
    XGBoost was worse (5.4%).
  - *Averaged factors on a log scale* and *blends of the chain ladder with Cape Cod* moved the typical error by at most 0.3
    points on 348 US triangles, in either direction.
  - *Neural networks* need many insurers' triangles to train on, and tuning mattered more than their design
    (Risks 14(7), 162).
