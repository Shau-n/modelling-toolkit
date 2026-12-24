# modelling-toolkit

Fast, cached statistical modelling in Python, with defaults that suit actuarial and business data.

**Status:** loading, cleaning, splitting, fitting, comparison and evaluation work, with GLM, XGBoost,
LightGBM and CatBoost models. See the [worked examples](#worked-examples) and the [roadmap](#roadmap).

## Quick start

Needs Python 3.12 or later.

```bash
git clone https://github.com/Shau-n/modelling-toolkit
cd modelling-toolkit
uv sync --extra boosting  # or: pip install -e ".[boosting]"
```

Leave out `boosting` if you do not need LightGBM or CatBoost.

```python
from modelling_toolkit import LoadData, CleanData, SplitData
from modelling_toolkit import CompareModels, FitModel, EvaluateModel

raw = LoadData("motor.csv", target="ClaimNb")
clean = CleanData(raw)
train, test, holdout = SplitData(clean)

comparison = CompareModels(train, ["glm", "xgboost"])  # cross-validated, on training rows only
comparison.plot_double_lift().savefig("double_lift.png")

model = FitModel(train, comparison.best)  # or name one: "glm", "xgboost", "lightgbm", "catboost"
results = EvaluateModel(model, test)

results.metrics  # A/E, deviance explained, Gini and more
results.ae_by("DrivAge")  # actual vs expected by any column, with intervals
results.lift()  # by predicted level
results.plot_ae("DrivAge").savefig("age.png")

model.predict(new_policies)  # raw data is fine, even with gaps or absent columns
model.terms  # GLM relativities, or XGBoost importance
```

`raw.profile` describes each column, `train.frame` is the data as a polars DataFrame, and
`train.features` lists what a model may use.

Run it again, in this session or another, and each step reloads from the cache unless its input,
options, or the code behind it changed. Pass `force=True` to any step to redo it.

## What each step decides for you

Every decision is printed, and every one can be overridden.

| Step | Default behaviour | Override |
| --- | --- | --- |
| `LoadData` | Reads CSV, TSV, Excel, Parquet, Feather, JSON, and SAS, SPSS or Stata (`pip install -e ".[legacy]"`). Finds the delimiter, encoding and types, and keeps leading zeros. | `sheet`, `null_values`, `day_first` |
| | Finds the exposure and time columns. | `exposure`, `time` |
| | Excludes identifiers, near-unique text, and exact copies of the target. | `keep`, `exclude`, `decisions` |
| `CleanData` | Drops rows with no target or no positive exposure, excludes constant columns, and flags missing values. | `flag_missing` |
| `SplitData` | 60/20/20. By time if there is a time column, otherwise by repeated identifier, otherwise at random and balanced on the target. | `test`, `holdout`, `method`, `seed` |
| `FitModel` | Infers the objective from the target: Poisson, gamma, Tweedie, Gaussian or binary. Models the rate per unit of exposure. | `objective`, `tweedie_power` |
| | GLM: curves through quantile knots for numbers, and a light ridge prior that acts as credibility for thin levels. | `prior_sd` and `knot_quantiles` in `params` |
| | XGBoost, LightGBM and CatBoost: average five fits. Each picks its number of trees by early stopping on a different fifth of the data (the latest rows if there are dates), then refits on all of it. | any of the library's settings in `params`, and `fits`: 1 is 2 to 5 times faster, for quick looks |
| `CompareModels` | Five folds, by time, customer or at random as in `SplitData`. Always adds a model with no factors, called `mean`. Ranks by the deviance of the objective. | `folds`, `method`, `objective` |

## Refreshing the data

Save what each column is for, so that the next extract is treated the same way:

```python
raw = LoadData("motor_2024.csv", target="ClaimNb")
raw.save_decisions("motor.toml")

raw = LoadData("motor_2025.csv", decisions="motor.toml")
```

The file is short and meant to be edited and kept with your code:

```toml
target = "ClaimNb"
exposure = "Exposure"

[columns]
IDpol = { use = "exclude", type = "number", why = "a different value on every row, so it is a key" }
DrivAge = { use = "feature", type = "number" }
broker_id = { use = "undecided", type = "number", why = "an identifier with only 200 values, which could be a factor" }
```

- **To settle a question, change the use to `keep` or `exclude`.** Columns marked `feature` are still
  asked about if they predict the target suspiciously well.
- **Only new columns are judged afresh.** New, missing and retyped columns are reported.
- **A feature that has become an exact copy of the target is left out,** and reported, unless it is
  marked `keep`.
- **`data.open_decisions` lists what you have not answered.** `CompareModels` and `EvaluateModel`
  repeat these beside their results.

## Choosing a model

`CompareModels` prints a verdict, such as this one for 406,808 French motor policies:

```
xgboost: explains 8.3%, A/E 0.999
glm: explains 5.3%, A/E 1.000, 3.1 points behind (2.9 to 3.3)
mean: explains 0.0%, A/E 1.000, 8.3 points behind (8.0 to 8.7)
xgboost is clearly the best of these.
```

- **"Explains" is the share of the no-factor model's deviance that is removed,** on rows the model
  was not fitted on.
- **The range is an approximate 95% interval for the gap to the best model.** If it includes zero,
  the verdict is "no clear difference", and the simpler model is a reasonable choice. It counts each
  customer once, however many rows they have. It does not cover the variation from refitting on
  different data, so treat a narrow win with caution.
- **If there are dates, each fold trains on the past and scores the next period.** If customers also
  repeat, each fold leaves some out of training, and `by_seen()` separates known customers from new
  ones. A model that only wins on known customers may be recognising them.
- **`by_fold()` shows whether a win is consistent,** and `double_lift()` shows which of two models is
  right where they disagree.
- **To compare settings,** name each version:
  `CompareModels(train, {"shallow": ("xgboost", {"max_depth": 3}), "deep": ("xgboost", {"max_depth": 8})})`.
  Each is cached by itself, so adding one only fits that one.
- **Use the test set to check the model you chose,** and the holdout for one last check.

**Which engine?** On 406,808 French motor policies, cross-validated with the defaults:

| Engine | Deviance explained | Time for 5 folds |
| --- | --- | --- |
| `lightgbm` | 8.5% | 110 s |
| `xgboost` | 8.3% | 84 s |
| `catboost` | 8.2% | 15 min |
| `glm` | 5.3% | 8 s |

The boosting engines are usually close, and the order changes with the data. Start with `glm` and
`xgboost`. Try `catboost` on smaller data or categories with many levels, and `lightgbm` on larger
data. For a quick look, `{"quick": ("catboost", {"fits": 1})}` fits once instead of five times, which
is 2 to 5 times faster but leaves predictions more dependent on the seed.

## Things worth knowing

- **Name the target.** It is not guessed, and without it there is no leakage check.
- **Excluded columns stay in the data.** They are only left out of `features`.
- **Some decisions are yours.** A line starting "Decision needed" names a column that the data
  cannot settle, and the arguments that settle it. Until you answer, these defaults apply:
  - A column that predicts the target very well alone (association or AUC of 0.90 or more) is
    **kept**. It may be a leak or an honest predictor, such as last year's premium. Only you know
    whether it was available in time.
  - An identifier with few values, such as `broker_id`, is **left out**, because it could be a real
    factor. If you keep it, it is used as a category and never as a number.
- **Only exact copies of the target are dropped automatically:** recodings, strictly monotone
  transforms, and columns that are empty or zero exactly when there was no event.
- **`train.strongest` ranks features by how well each predicts alone,** using training rows only.
  `SplitData` prints the top three. Weaker leaks can hide there, so read it.
- **Repeated identifiers decide the split.** All rows of a policy or customer stay in one set, unless
  a time column is used, in which case the same policy can be in both training and test.
- **`CleanData` does not impute.** Medians are learned from training data when a GLM is fitted, so
  that test and holdout rows cannot influence them. XGBoost handles missing values itself.
- **Two-valued targets are binary,** whatever the codes, and the higher or later one is predicted.
  A target with a few repeated whole numbers, such as 1 to 5, stops with a request for `objective=`,
  because it could be classes, ratings or counts.
- **Scoring warns about unfamiliar data:** absent columns, new categories, and more values outside the
  training range than chance would explain. Values outside are treated like the nearest one in
  training. A single unusual row may pass unnoticed if the model was trained on under 1,000 rows.
- **`CleanData` says what dropped rows were worth,** such as the share of all claims that sat on
  policies with no exposure.
- **For claim severity,** use the total cost as the target and the claim count as the exposure:
  `LoadData(claims, target="Cost", exposure="ClaimNb")`.
- **The holdout is guarded.** `EvaluateModel(model, holdout)` needs `final=True`, and each use is
  logged in the cache folder.
- **GLM output has no standard errors or p-values,** because the ridge prior makes the usual ones
  invalid. Judge factors by A/E on the test set.
- **A/E intervals are approximate** and unreliable for groups with only a few claims.
- **To add your own features,** use `clean = clean.with_frame(new_frame)`. It keeps the roles,
  checks the new columns and updates the fingerprint, so caching stays correct.

## Worked examples

Each downloads public data, prints its results and saves charts to `examples/output/`:

```bash
uv run python examples/motor_pricing.py
uv run python examples/bank_marketing.py
```

| Example | What it shows |
| --- | --- |
| [`motor_pricing.py`](examples/motor_pricing.py) | Claim frequency and severity models, combined into a price and checked on unseen policies |
| [`bank_marketing.py`](examples/bank_marketing.py) | A model that looks excellent until you name a leaked column and test on later data |

They also run as notebooks in VS Code, one `# %%` cell at a time.

## The cache

The cache is `.modelling_cache/` in the folder you start Python from. Set `settings.cache_dir` or the
`MODELLING_TOOLKIT_CACHE` environment variable to move it. It holds copies of your data, so it
ignores itself in git. `cache_info()` lists its contents and `clear_cache()` empties it. Nothing
is deleted automatically.

A file is only re-read if its size or modified time changed. An edit that preserves both needs
`force=True`.

**Windows and Linux:** boosting libraries choose random rows and columns differently on each system,
so the same seed gives a slightly different model. Fits and comparisons are therefore cached for each
system, and say which one they came from. Loaded, cleaned and split data is the same on both, so it is
shared.

## Models outside the cache

`model.save("motor.model")` writes one file, and `LoadModel("motor.model")` reads it on any machine.
It contains no pickled code, so loading one does not run anything.
It predicts the same on Windows and Linux.

## Finding your way around

| Path | Contents |
| --- | --- |
| `src/modelling_toolkit/core/` | Settings, the cache and the `Dataset` object |
| `src/modelling_toolkit/data/` | The load, clean and split stages, and what they infer |
| `src/modelling_toolkit/models/` | Objectives, feature encoding, the engines and the `Model` object |
| `src/modelling_toolkit/evaluation/` | Model comparison, actual vs expected, lift and plots |
| `examples/` | Worked examples on public data |
| `tests/` | One file per area |
| [`audit/`](audit/README.md) | A check on 104 public datasets, with its approved baseline |
| [`docs/architecture.md`](docs/architecture.md) | How it fits together, and how to extend it |

## Roadmap

1. **Data layer and cache** (done)
2. **`FitModel` for a GLM and XGBoost,** with saving, scoring and evaluation (done)
3. Model comparison, saved decisions, CatBoost and LightGBM (done)
4. Automatic checks on Windows and Linux and worked examples (done), then speed benchmarks and
   optional tuning

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
```

Ten small reference models are fitted with every default and compared with approved results. If you
change a default on purpose, those tests fail until you approve the new results:

```bash
uv run python tests/reference_models.py --update
```

This needs Linux or WSL, because XGBoost gives different results on Windows from the same seed. It
prints a table of old and new results. Put it in the pull request with the reason for the change.

Every pull request runs the same commands on Linux (Python 3.12 and 3.14) and Windows (3.14), using
the versions in `uv.lock`. The workflow is `.github/workflows/checks.yml`.
