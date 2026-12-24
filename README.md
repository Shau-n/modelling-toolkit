# modelling-toolkit

Fast, cached statistical modelling in Python, with defaults that suit actuarial and business data.

**Status:** the data layer (load, clean, split) works. Model fitting comes next; see the
[roadmap](#roadmap).

## Quick start

Needs Python 3.12 or later.

```bash
git clone https://github.com/Shau-n/modelling-toolkit
cd modelling-toolkit
uv sync            # or: pip install -e .
```

```python
from modelling_toolkit import LoadData, CleanData, SplitData

raw = LoadData("motor.csv", target="ClaimNb")
clean = CleanData(raw)
train, test, holdout = SplitData(clean)

raw.profile  # type, missing share, range and role of each column
train.frame  # the data, as a polars DataFrame
train.features  # the columns a model may use
```

Run it again, in this session or another, and each step reloads from the cache unless its input,
options, or the code behind it changed. Pass `force=True` to any step to redo it.

## What each step decides for you

Every decision is printed, and every one can be overridden.

| Step | Default behaviour | Override |
| --- | --- | --- |
| `LoadData` | Reads CSV, TSV, Excel, Parquet, Feather, JSON, and SAS, SPSS or Stata (`pip install -e ".[legacy]"`). Finds the delimiter, encoding and types, and keeps leading zeros. | `sheet`, `null_values`, `day_first` |
| | Finds the exposure and time columns. | `exposure`, `time` |
| | Excludes keys, near-unique text, and columns that all but determine the target. | `keep`, `exclude` |
| `CleanData` | Drops rows with no target or no positive exposure, excludes constant columns, and flags missing values. | `flag_missing` |
| `SplitData` | 60/20/20. By time if there is a time column, otherwise by repeated identifier, otherwise at random and balanced on the target. | `test`, `holdout`, `method`, `seed` |

Things worth knowing:

- **Name the target.** It is not guessed, and without it there is no leakage check.
- **Excluded columns stay in the data.** They are only left out of `features`.
- **The leakage check works on association alone.** It cannot tell whether a weaker column was
  recorded after the outcome, so that remains your call. Columns with an association of 0.98 or
  more are excluded; those from 0.90 are kept and pointed out.
- **`CleanData` does not impute.** Medians will be learned from training data at fitting time, so
  that test and holdout rows cannot influence them.
- **To add your own features,** use `clean = clean.with_frame(new_frame)`. It keeps the roles,
  checks the new columns and updates the fingerprint, so caching stays correct.

## The cache

The cache is `.modelling_cache/` in the folder you start Python from. Set `settings.cache_dir` or the
`MODELLING_TOOLKIT_CACHE` environment variable to move it. It holds copies of your data, so it
ignores itself in git. `cache_info()` lists its contents and `clear_cache()` empties it. Nothing
is deleted automatically.

A file is only re-read if its size or modified time changed. An edit that preserves both needs
`force=True`.

## Finding your way around

| Path | Contents |
| --- | --- |
| `src/modelling_toolkit/core/` | Settings, the cache and the `Dataset` object |
| `src/modelling_toolkit/data/` | The load, clean and split stages, and what they infer |
| `tests/` | One file per area |
| [`docs/architecture.md`](docs/architecture.md) | How it fits together, and how to extend it |

## Roadmap

1. **Data layer and cache** (done)
2. `FitModel` for a GLM and XGBoost: saving, scoring, and actual vs expected diagnostics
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
