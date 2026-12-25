# Developing

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

## Commands

```bash
uv sync
uv run pytest -n auto  # or leave out -n for a few tests
uv run ruff check . && uv run ruff format .
```

Every pull request runs these on Linux and Windows. `-n auto` runs tests side by side, about twice as fast.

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

## Folders

The first line of each file in `src/modelling_toolkit/` says what it does. Imports go one way:

| Folder | Holds | Uses |
| --- | --- | --- |
| `core` | The cache, `Dataset` and settings | Nothing else, except `data` inside three `Dataset` methods |
| `data` | Loading, cleaning, splitting, and the rules for each column | `core` |
| `models` | Fitting, every engine, and what `+` adds to them | `data` |
| `evaluation` | Comparing and testing models, and their charts | `models` |
| `workflow.py` | `BuildModel` | `evaluation` |
| `causal` | Possible causes, and the effect of a change | `models`, `data` |
| `forecasting` | Forecasts of a series | `core`, one helper from `models`, and the chart styles in `evaluation` |
| `reserving` | Reserves from claims triangles | `data`, `core` |
| `severity` | Claim size curves | `core` |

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

**A guide:** each topic has one file in `docs/`, and one row in the README's tables of guides. Copy the
warning at the top of this one, then lead with the shortest working example. Keep reasons and
measurements in the file of the same name in `docs/design/`.

## Design choices

Why things are as they are, and what was tried and left out, is in [`design/`](design/), with one file for
each topic. Add to the file for your topic, or start one. Separate files let two changes be merged without
a conflict, which one long list did not.
