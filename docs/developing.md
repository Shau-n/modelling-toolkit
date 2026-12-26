# Developing

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

## Commands

```bash
uv sync
uv run pytest -n auto  # or leave out -n for a few tests
uv run ruff check . && uv run ruff format .
```

`-n auto` runs tests side by side, about twice as fast. To run only the tests that your changes can affect,
committed or not, add `--since main`.

**A pull request runs only the tests it can affect,** on Linux and Windows. A change to reserving runs the
reserving and chart tests, and a change to the guides runs a few quick ones. `tests/affected.py` works this
out from what each test imports, so there is no list to keep. A change to `core/`, the libraries or the
checks runs everything, and so does `main` after each merge. If a test fails there, fix it first.

**If you change a default on purpose,** the reference tests fail until you approve the new results:

```bash
uv run python tests/reference_models.py --update
```

This needs Linux or WSL, because XGBoost gives different results on Windows from the same seed. It
prints a table of old and new results. Put it in the pull request with the reason for the change.

**The audit** runs the toolkit on 104 public datasets. See [audit/README.md](../audit/README.md).

## How it fits together

Most public functions are a **stage**. A stage takes a `Dataset` and stores its result under a key made from everything
that could change it. These are the ones that `BuildModel` calls in order. It adds only a summary in words, from
`explain.py`, and a report, from `report.py`.

```
file ──> LoadData ──> CleanData ──> SplitData ──> train ──> FitModel ──> Model
                                        │          │                       │
                                        │          └──> CompareModels      │
                                        └───────> test ──> EvaluateModel <─┘
```

`EvaluateModel` and reserving are quick, so their results are not cached.

A `Dataset` is a polars table with two additions: **roles** (target, exposure, time, group,
excluded) and a **fingerprint**. A stage's fingerprint includes its input's fingerprint, so a
change anywhere flows through to everything after it.

## Where things are

Each public function has a file with a similar name, such as `FitModel` in `models/fit.py`. The first line of every
file says what it is for, and this lists them all:

```bash
git grep -m1 '"""' src
```

Imports go one way. The last column says which folders each one uses, besides `charts`, which they all may.

| Folder in `src/modelling_toolkit/` | What it does | Start with | Uses |
| --- | --- | --- | --- |
| `core/` | The cache, `Dataset`, settings, and messages for wrong inputs | `cache.py` | Only `data`, inside some `Dataset` methods |
| `data/` | Loading, cleaning and splitting, and the rules for each column | `load.py`, then `roles.py` for the rules | `core` |
| `models/` | Fitting, and one file for each thing that `+` adds | `fit.py` | `core`, `data` |
| `models/engines/` | `Engine`, and every engine, one to a file | `__init__.py`, then `xgb.py` | |
| `evaluation/` | Comparing and testing models | `compare.py`, `evaluate.py` | `core`, `data`, `models` |
| `causal/` | Possible causes, and the effect of a change | `suggest.py`, `change.py` | `core`, `data`, `models` |
| `forecasting/` | Forecasts of a series | `forecast.py` | `core`, and one helper from `models` |
| `reserving/` | Triangles, reserves and provisions | `triangles.py`, `estimate.py` | `core`, `data` |
| `severity/` | Claim size curves | `fit.py` | `core` |
| `charts/` | What every chart shares. See [its design](design/charts.md) | `chart.py` | `core` |
| `workflow.py`, `explain.py`, `report.py` | `BuildModel`, its result in words, and as a web page | `workflow.py` | All of the modelling folders |

In every folder, `plot.py`, `plots.py` and names ending `_plots.py` only draw. The tables behind them are made in
files such as `summaries.py` and `effects.py`. Keep them apart: the cache ignores files that only draw, so a calculation
there could leave an old result in it.

## Rules to keep

1. **Nothing is learned before the split.** Loading and cleaning may only apply fixed rules.
   Medians, encodings and scalings belong to model fitting. The strength
   ranking in `SplitData` sees training rows only. The one check on all rows is for exact copies of
   the target, which is a matter of fact and not an estimate.
2. **Every inference is announced and can be overridden.** When the data cannot settle a question,
   ask with a note that starts "Decision needed", and say which arguments answer it.
3. **A mistake stops at once, and the message says what to do.** Use `core/checks.py` for wrong inputs and
   names. An option that would be ignored is a mistake too.
4. **Everything that affects a result is in its key.** Pass new options to `run_stage` as inputs.
   Source code and library versions are included through its `code` and `libraries` arguments. Pass
   `per_system=True` if a library's random numbers differ between Windows and Linux.
5. **Results are lazy.** A cache hit reads only a small JSON file. The table is read when
   `Dataset.frame` is first used.
6. **Damaged entries are rebuilt.** A hit checks the metadata and the size of the data file. Damage
   that keeps the size the same is only found on reading, which raises an error that says to use
   `force=True`.

## Extending it

**A file format:** add a function to `data/readers.py` and decorate it with `@reader(".ext")`.
Use `typed=False` if the format stores plain text, and `library=` if a package other than polars
does the parsing, so that upgrading it refreshes the cache.

**A naming convention** (say, your own name for exposure): edit the patterns at the top of
`data/roles.py`.

**A modelling library:** it takes one file in `src/`, and tests point out the steps you miss.

1. Put a new file in `models/engines/`, with a subclass of `Engine` that has `libraries`, `settings`, `fit`
   and `predict` and is decorated with `@engine("name")`. It is found automatically. `xgb.py` is an example.
   Subclass `Boosting` instead to average several fits. Encoding, exposure, scaling, balancing, caching,
   saving and evaluation are done for you.
2. Say what it is for in `suits`, in 30 characters or fewer, and set `readable` if someone can check its
   terms by hand. `list_engines()` shows both.
3. Add its packages to an extra in `pyproject.toml`, name it in the engine's `extra`, and run `uv lock`.
4. Add an entry to `tests/engine_examples.py`. Every shared test then covers it.
5. Name it in the docstring of `FitModel` and in `docs/models.md`.
6. Record its first results with `uv run python tests/reference_models.py --update`. On Linux,
   `uv run python tests/test_systems.py name` saves a small model for the check on Windows.

`+ features` and `+ interactions` work with it straight away, and the tests try both on every engine. For
`+ tuning`, list what to search in `tunable`.
`Engine` lists the optional settings, such as cheaper extra fits for those searches (`quick`). An engine
can also stay [outside the toolkit](engines.md).

**A kind of feature:** give it a name format and its arithmetic in `models/features.py`, then add it to
`candidates` in `models/feature_search.py`. Whatever it learns must be JSON.

**A forecasting method:** add a function to `forecasting/methods.py` and decorate it with `@method("name")`.
If it needs another library, list that in `LIBRARIES`.

**A stage:** write a `compute` function that returns a frame and a metadata dictionary, then call
`run_stage`. `data/clean.py` is the shortest example.

**An example:** add a file to `examples/` and a row to its README. Take public data from `example_data.py`,
which checks that a download has not changed. All of them run once a week with the audit.

**A guide:** see [below](#writing-the-guides).

## Writing the guides

- **Say each thing once,** in the place a reader would look first, and link to it from anywhere else. A test checks
  the links, and that options and methods in the examples exist.
- **A guide is for using something.** Lead with the shortest working example. Give a figure only if it changes what the
  reader should do. How it was measured, and what else was tried, goes in the file for its
  topic in [`design/`](design/).
- **Charts are listed once,** in [the gallery](charts.md#every-chart-by-question). A guide only says how to read them.
- **Split a guide** when it answers two questions that people ask at different times. Most are under 1,000 words.
- **A new guide** needs one row in the README, and the warning at the top of this one.

## Design choices

Why things are as they are, and what was tried and left out, is in [`design/`](design/), with one file for each topic. Add
to the file for your topic, or start one. Separate files let two changes be merged without a conflict.
