# Architecture

## The idea

Each public function is a **stage**. A stage takes a `Dataset`, returns one or more, and stores its
result under a key made from everything that could change it.

```
file ──> LoadData ──> CleanData ──> SplitData ──> train ──> FitModel ──> Model
                                        │                                  │
                                        └───────> test ──> EvaluateModel <─┘
```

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
| `data/association.py` | The statistic behind the leakage check |
| `data/load.py`, `clean.py`, `split.py` | The stages |
| `data/derive.py` | `Dataset.with_frame` |
| `models/objectives.py` | Target distributions, their deviance, and how one is inferred |
| `models/encoding.py` | What is learned about features, and matching new data to it |
| `models/engines.py` | The interface for modelling libraries |
| `models/glm.py`, `models/xgb.py` | The engines |
| `models/fit.py`, `models/model.py` | `FitModel`, and the `Model` it returns |
| `models/metrics.py` | Gini, deviance and other summary statistics |
| `evaluation/evaluate.py`, `plots.py` | `EvaluateModel`, tables, charts and the holdout log |

Imports go one way: `evaluation` uses `models`, which uses `data`, which uses `core`. `core` does not import from `data`, except inside two `Dataset` methods.

## Rules to keep

1. **Nothing is learned before the split.** Loading and cleaning may only apply fixed rules.
   Medians, encodings and scalings belong to model fitting. The one exception is the leakage
   check, which looks at all rows but can only remove columns.
2. **Every inference is announced and can be overridden.**
3. **Everything that affects a result is in its key.** Pass new options to `run_stage` as inputs.
   Source code and library versions are included through its `code` and `libraries` arguments.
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

**A modelling library:** write a class with `library`, `fit` and `predict`, decorate it with
`@engine("name")`, and import it at the bottom of `models/engines.py`. Encoding, exposure, scaling,
balancing, caching, saving and evaluation are done for you. `models/xgb.py` is an example.

**A stage:** write a `compute` function that returns a frame and a metadata dictionary, then call
`run_stage`. `data/clean.py` is the shortest example.

## Design choices

- **Invalidation by source hash.** Editing any file in `core/` or `data/` invalidates all data
  artefacts, and editing `models/` invalidates fitted models. This rebuilds more than strictly necessary, but there is no version number to forget.
- **Leave-one-out fit for leakage.** Ordinary measures of categorical association favour columns
  with many levels. Scoring each row without its own contribution removes that bias.
- **Splits store membership only,** one small integer per row, not three copies of the data.
- **Integers stop at 32 bits.** Smaller types save memory but overflow silently in feature
  arithmetic.
- **No pickles.** Engines store their state as JSON or the library's own model format, which is safe
  to load and survives Python upgrades.
- **Rebalancing.** Models with a log link are scaled so that total expected equals total actual on
  the training data. Boosting and non-canonical GLMs do not guarantee this by themselves.
- **Scaled targets.** Gamma, Tweedie and Gaussian targets are divided by a typical size before
  fitting, so defaults such as XGBoost's `min_child_weight` do not depend on currency or units.
- **The GLM prior.** `alpha = dispersion / (prior_sd² × total weight)` makes the ridge penalty a
  normal prior on each effect. Its strength relative to the data falls as the data grows.
