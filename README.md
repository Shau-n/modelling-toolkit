# modelling-toolkit

Fast, cached statistical modelling in Python, with defaults that suit actuarial and business data.

**Status:** loading, cleaning, splitting, GLM and XGBoost fitting, and evaluation work. Model
comparison and more engines come next; see the [roadmap](#roadmap).

## Quick start

Needs Python 3.12 or later.

```bash
git clone https://github.com/Shau-n/modelling-toolkit
cd modelling-toolkit
uv sync            # or: pip install -e .
```

```python
from modelling_toolkit import LoadData, CleanData, SplitData, FitModel, EvaluateModel

raw = LoadData("motor.csv", target="ClaimNb")
clean = CleanData(raw)
train, test, holdout = SplitData(clean)

model = FitModel(train, "xgboost")  # or "glm"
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
| | Excludes identifiers, near-unique text, and exact copies of the target. | `keep`, `exclude` |
| `CleanData` | Drops rows with no target or no positive exposure, excludes constant columns, and flags missing values. | `flag_missing` |
| `SplitData` | 60/20/20. By time if there is a time column, otherwise by repeated identifier, otherwise at random and balanced on the target. | `test`, `holdout`, `method`, `seed` |
| `FitModel` | Infers the objective from the target: Poisson, gamma, Tweedie, Gaussian or binary. Models the rate per unit of exposure. | `objective`, `tweedie_power` |
| | GLM: curves through quantile knots for numbers, and a light ridge prior that acts as credibility for thin levels. | `prior_sd` and `knot_quantiles` in `params` |
| | XGBoost: picks the number of trees by early stopping, then refits on all the training data. | any XGBoost setting in `params` |

Things worth knowing:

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
  Weaker leaks can hide there, so read it.
- **Repeated identifiers decide the split.** All rows of a policy or customer stay in one set, unless
  a time column is used, in which case the same policy can be in both training and test.
- **`CleanData` does not impute.** Medians are learned from training data when a GLM is fitted, so
  that test and holdout rows cannot influence them. XGBoost handles missing values itself.
- **Two-valued targets are binary,** whatever the codes, and the higher or later one is predicted.
  A target with a few repeated whole numbers, such as 1 to 5, stops with a request for `objective=`,
  because it could be classes, ratings or counts.
- **For claim severity,** use the total cost as the target and the claim count as the exposure:
  `LoadData(claims, target="Cost", exposure="ClaimNb")`.
- **The holdout is guarded.** `EvaluateModel(model, holdout)` needs `final=True`, and each use is
  logged in the cache folder.
- **GLM output has no standard errors or p-values,** because the ridge prior makes the usual ones
  invalid. Judge factors by A/E on the test set.
- **A/E intervals are approximate** and unreliable for groups with only a few claims.
- **To add your own features,** use `clean = clean.with_frame(new_frame)`. It keeps the roles,
  checks the new columns and updates the fingerprint, so caching stays correct.

## The cache

The cache is `.modelling_cache/` in the folder you start Python from. Set `settings.cache_dir` or the
`MODELLING_TOOLKIT_CACHE` environment variable to move it. It holds copies of your data, so it
ignores itself in git. `cache_info()` lists its contents and `clear_cache()` empties it. Nothing
is deleted automatically.

A file is only re-read if its size or modified time changed. An edit that preserves both needs
`force=True`.

## Models outside the cache

`model.save("motor.model")` writes one file, and `LoadModel("motor.model")` reads it on any machine.
It contains no pickled code, so loading one does not run anything.

## Finding your way around

| Path | Contents |
| --- | --- |
| `src/modelling_toolkit/core/` | Settings, the cache and the `Dataset` object |
| `src/modelling_toolkit/data/` | The load, clean and split stages, and what they infer |
| `src/modelling_toolkit/models/` | Objectives, feature encoding, the engines and the `Model` object |
| `src/modelling_toolkit/evaluation/` | Actual vs expected, lift and plots |
| `tests/` | One file per area |
| [`audit/`](audit/README.md) | A weekly run on public datasets, with its approved baseline |
| [`docs/architecture.md`](docs/architecture.md) | How it fits together, and how to extend it |

## Roadmap

1. **Data layer and cache** (done)
2. **`FitModel` for a GLM and XGBoost,** with saving, scoring and evaluation (done)
3. Model comparison, LightGBM, CatBoost and tuning
4. Benchmarks, continuous integration on Windows and Linux, and a worked example

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
```

Every pull request runs the same commands on Linux (Python 3.12 and 3.14) and Windows (3.14), using
the versions in `uv.lock`. The workflow is `.github/workflows/checks.yml`.
