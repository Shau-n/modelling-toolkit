# Developing

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

This guide is for people who change or extend the toolkit. To use it, start with the [README](../README.md).

## Commands

```bash
uv sync
uv run pytest -n auto  # or leave out -n for a few tests
uv run ruff check . && uv run ruff format .
```

`-n auto` runs several tests at the same time, about twice as fast. To run only the tests that your changes can affect,
committed or not, add `--since main`.

**A pull request runs only the tests it can affect,** on Linux and Windows. A change to reserving runs the
reserving and chart tests, and a change to the guides runs a few quick ones. `tests/affected.py` works this
out from what each test imports, so there is no list to keep. A change to `core/`, the libraries or the
checks runs everything, and so does `main` after each merge. If a test fails there, fix it first.

**Chart layouts have their own job,** on Linux: any test that calls `check_layout` runs there and not in the
other jobs. After each merge, `main` checks them on Windows too. The other jobs compare the charts with their
approved pictures. To leave the layout tests out yourself, add `-m "not layout"`.

**If you change a default on purpose,** the reference tests fail until you approve the new results:

```bash
uv run python tests/reference_models.py --update
```

This needs Linux or WSL, because XGBoost gives different results on Windows from the same seed. It
prints a table of old and new results. Put it in the pull request with the reason for the change.

**If you change a docstring, a type or an option,** `test_docs.py` fails until you copy the change into the
[reference guide](reference.md):

```bash
uv run python tests/reference_guide.py --update
```

**The audit** runs the toolkit on 104 public datasets. See [audit/README.md](../audit/README.md).

## How it fits together

Most public functions are a **stage**. A stage takes a `Dataset` and stores its result under a key made from everything
that could change it. These are the ones that `BuildModel` calls in order. `BuildModel` itself adds only a summary in
words, from `explain.py`, and a report, from `report.py`.

```
file ──> LoadData ──> CleanData ──> SplitData ──> train ──> FitModel ──> Model
                                        │          │                       │
                                        │          └──> CompareModels      │
                                        └───────> test ──> EvaluateModel <─┘
```

`EvaluateModel`, reserving and Markov chains are quick, so their results are not cached.

A `Dataset` is a polars table with two additions:

- **Roles** say what each column is for: target, exposure, time, group or excluded.
- **A fingerprint** is a short code worked out from everything that made the data (a hash). A stage's fingerprint includes
  its input's fingerprint, so a change at any step also changes every step after it.

## Folders and files

<!-- Keep this table, with a row for each file. Shaun asked for it. Do not shorten it to folders, generate it, or
     replace it with a command. Update it when a file is added, moved or removed: tests/test_docs.py checks that. -->

Imports go one way, so two folders never import each other, except where the table says so. The last column says which
folders each one uses, besides `charts`, which they all do.

| Folder or file | Responsibility | Uses |
| --- | --- | --- |
| **`core/`** | **The cache, `Dataset` and settings** | Nothing else, except `data` inside some `Dataset` methods |
| `core/cache.py` | Fingerprints, `run_stage`, storage and housekeeping | |
| `core/dataset.py` | `Dataset`, `Roles` and `Exclusion` | |
| `core/checks.py` | Messages for wrong inputs and misspelt names, with what was probably meant | |
| `core/settings.py` | Cache folder, default seed and messages, and `quiet` | |
| `core/show.py` | `show`, which prints a whole table or draws a chart | |
| **`charts/`** | **What every chart shares. See [its design](design/charts.md)** | `core` |
| `charts/chart.py`, `options.py` | `Chart`, saving and showing it, and the options that all charts take | |
| `charts/style.py`, `words.py` | Colours and fonts, number formats, and what a title may claim | |
| `charts/marks.py`, `axes.py`, `cells.py`, `maps.py`, `areas.py` | The parts that charts are drawn from | |
| `charts/html.py` | Web pages | |
| **`data/`** | **Loading, cleaning, splitting, and the rules for each column** | `core` |
| `data/readers.py` | File formats | |
| `data/parse.py` | Types for data that arrived as text | |
| `data/roles.py` | Exposure, time, identifier, leakage and protected attribute rules, with their thresholds | |
| `data/association.py` | Exact copies of the target, and how strongly a column alone predicts it | |
| `data/load.py`, `clean.py`, `split.py` | The stages | |
| `data/exposure.py` | `MakeExposure`: time covered and events by period, and claims not yet reported | |
| `data/adjust.py` | `AdjustAmounts`: inflation, and claims that are still growing | |
| `data/source.py` | A file or frame as a tidy table, for `MakeTriangles`, `MakeTransitions` and `MakeExposure` | |
| `data/decisions.py` | The decisions file, and how new data differs from it | |
| `data/derive.py` | `Dataset.with_frame` | |
| `data/profile.py` | Facts about each column, for the first look at a file | |
| `data/summaries.py`, `plots.py` | Charts of a dataset, and the tables behind them | |
| **`transforms/`** | **Moving values to another scale and back** | `core` |
| `transforms/ways.py` | Each transform: what it learns, how it changes values and how it changes them back | |
| `transforms/fit.py`, `plot.py` | `FitTransform`, the `Transform` it returns, and the charts | |
| **`models/`** | **Fitting, every engine, and what `+` adds to them** | `data`, `transforms` |
| `models/objectives.py` | Target distributions, their deviance, and how one is inferred | |
| `models/encoding.py` | What is learned about features, and matching new data to it | |
| `models/features.py` | Features made from other columns: their names, what they learn, and rebuilding them | |
| `models/words.py` | What each word of free text says about the target | |
| `models/feature_search.py` | What `+ features` does: finding the ones an engine needs | |
| `models/engines/` | `Engine`, the interface for modelling libraries, and every engine, one to a file | |
| `models/private.py` | Engines kept outside the toolkit, and noticing when they are edited | |
| `models/links.py`, `link_search.py`, `link_plots.py` | The links a GLM can use, `CompareLinks` and its charts | |
| `models/interactions.py` | What `+ interactions` does: the search for pairs, and their effects | |
| `models/corrections.py` | Adds interactions to every engine that does not handle them itself | |
| `models/monotone.py` | Keeping the effect of a feature in one direction: reading the option, and testing the finished model | |
| `models/projection.py` | Corrects engines that cannot keep a direction themselves | |
| `models/combined.py`, `limits.py`, `parts.py` | Engines combined with `then` and `and`, how far a correction may go, and looking inside the result | |
| `models/spatial.py` | What `+ spatial` does: a smooth effect of latitude and longitude, for any engine | |
| `models/tails.py` | What `+ tails` does: corrections at the ends of features, for the largest losses and to the distribution, for any engine | |
| `models/distribution.py` | How results are spread around a prediction, and the correction that `+ tails` learns | |
| `models/tuning.py` | What `+ tuning` does: the search for settings, for any engine | |
| `models/ridge.py` | The penalised regression that fits the GLM and interactions | |
| `models/boosting.py` | What the boosting engines share, and averaging of fits | |
| `models/pretrained.py` | What `kumo`, `tabicl` and `tabfm` share: the choice of rows they read, and scoring | |
| `models/fit.py`, `models/model.py` | `FitModel`, and the `Model` it returns | |
| `models/refit.py` | `Model.refit`: the tested model, fitted again on all the data | |
| `models/multiply.py` | `MultiplyModels`, and the `PriceModel` it returns | |
| `models/quantiles.py` | `FitQuantiles`, and the `QuantileModel` it returns | |
| `models/metrics.py` | Gini, deviance and other summary statistics | |
| `models/crossfit.py` | Folds, and predictions for rows a model was not fitted on | |
| `models/effects.py`, `places.py` | What each feature, or place, does to predictions | |
| `models/plots.py`, `place_plots.py`, `tuning_plots.py` | Charts of a model | |
| **`evaluation/`** | **Comparing and testing models, and their charts** | `models` |
| `evaluation/compare.py` | `CompareModels`, its ranges and double lift | |
| `evaluation/evaluate.py` | `EvaluateModel`, its tables and the holdout log | |
| `evaluation/drift.py` | `check_drift`: whether a model still works on a new period | |
| `evaluation/coverage.py` | What `EvaluateModel` returns for quantiles | |
| `evaluation/record.py` | The model record that `save_record` writes | |
| `evaluation/bins.py`, `places.py` | Bins of equal exposure, and parts of a map | |
| `evaluation/ranges.py`, `differences.py`, `curves.py` | What chance alone can do, how two models differ, and the numbers behind curves | |
| `evaluation/plots.py`, and names ending `_plots.py` | Charts of a test, a comparison, quantiles and places | |
| **`workflow.py`** | **`BuildModel`** | `evaluation` |
| `explain.py` | What `BuildModel` found in words, and its tables as a workbook | |
| `report.py` | What `BuildModel` found as one web page | |
| **`causal/`** | **Possible causes, and the effect of a change** | `models`, `data` |
| `causal/encode.py` | Columns as numbers, and how they vary together in each half of the data | |
| `causal/graph.py` | The search for a graph, and which of its arrows the data can decide | |
| `causal/suggest.py` | `SuggestCauses`, and the `Causes` it returns | |
| `causal/effect.py` | What to expect without a change, by three methods, and their ranges | |
| `causal/change.py` | `MeasureChange`, and the `ChangeEffect` it returns | |
| `causal/plot.py` | Charts of causes and of a change | |
| **`forecasting/`** | **Forecasts of a series** | `core`, and one helper from `models` |
| `forecasting/series.py` | One value for each period, from dated rows | |
| `forecasting/methods.py` | The forecasting methods, and how they are combined | |
| `forecasting/summaries.py` | Past forecasts and seasons, for the charts | |
| `forecasting/forecast.py`, `plot.py` | `ForecastSeries`, the `Forecast` it returns, and the charts | |
| **`reserving/`** | **Reserves from claims triangles** | `data`, `core` |
| `reserving/triangles.py` | `MakeTriangles`: each layout of claims data, and the `Triangles` it returns | |
| `reserving/methods.py`, `bootstrap.py` | The reserving methods, Mack's standard error and the simulation | |
| `reserving/bayes.py` | The Bayesian reserving model and its sampler | |
| `reserving/estimate.py` | `EstimateReserves`, and the `Reserves` it returns | |
| `reserving/provision.py` | Discounting, expenses, a margin and sensitivities | |
| `reserving/reconcile.py` | Why a reserve moved since the last valuation | |
| `reserving/checks.py` | Unusual years and past estimates, for the charts | |
| `reserving/explain.py`, `plot.py` | Reserves in words, and the charts | |
| **`markov/`** | **Moves between states** | `data`, `core`, and `reserving` for discounting |
| `markov/transitions.py` | `MakeTransitions`: each layout of data, and the `Transitions` it returns | |
| `markov/estimate.py` | Chances and rates from moves or visits, and the draws behind each range | |
| `markov/matrices.py` | What follows from a matrix: time in each state, endings and the long run | |
| `markov/fit.py` | `FitMarkov`, `MakeChain`, and the `MarkovChain` they return | |
| `markov/effects.py` | A model for each move, through `FitModel` | |
| `markov/forecast.py` | How many will be in each state, and the value of payments | |
| `markov/checks.py` | Whether the chances depend on the past, and how the chain compares with what happened | |
| `markov/explain.py`, `plot.py` | A chain in words, and the charts | |
| **`severity/`** | **Claim size curves** | `core` |
| `severity/curves.py` | The severity curves and their tail: shares above, quantiles and limited means | |
| `severity/estimate.py` | Fitting them with limits and deductibles, and the draws behind each range | |
| `severity/checks.py` | How well the curve fits, and where large claims start, for the charts | |
| `severity/fit.py`, `plot.py` | `FitSeverity`, the `Severity` it returns, and the charts | |
| **`dependence/`** | **Copulas, and totals of several risks** | `core` |
| `dependence/pairs.py` | The copulas for two columns, with ranges for zeros and limits | |
| `dependence/vine.py` | Copulas for any number of columns, built from pairs | |
| `dependence/margins.py` | Ranks, and changing shares back to amounts | |
| `dependence/tails.py` | How often two columns are extreme together, compared with chance | |
| `dependence/fit.py`, `combine.py`, `plot.py` | `FitCopula`, `CombineRisks`, what they return, and the charts | |
| **`ruin/`** | **Capital and the chance of ruin** | `core`, `severity` |
| `ruin/methods.py` | The calculation on a grid, by a date and for ever | |
| `ruin/estimate.py`, `plot.py` | `EstimateRuin`, the `Ruin` it returns, and the charts | |
| **`survival/`** | **How long things last** | `core`, `data`, `models`, `evaluation` |
| `survival/lifetimes.py` | `MakeLifetimes`: dates or lengths as a dataset | |
| `survival/lives.py` | When each row starts and stops, and how it ended, as every method needs them | |
| `survival/curves.py` | `EstimateSurvival`, and the `SurvivalCurve` it returns, with no model | |
| `survival/design.py` | Features as columns for the Cox and parametric models, and their effects as a table | |
| `survival/cox.py`, `accelerated.py` | Fitting the Cox model, and the Weibull, log-normal and log-logistic ones | |
| `survival/changes.py` | How an effect in a Cox model moves as time passes | |
| `survival/hazards.py` | The rate of ending for any row at any time, from any model | |
| `survival/fit.py`, `model.py` | `FitSurvival`, and the `SurvivalModel` it returns | |
| `survival/evaluate.py`, `compare.py` | `EvaluateSurvival` and `CompareSurvival` | |
| `survival/plot.py` | The charts | |

## Rules to keep

1. **Nothing is learned before the split.** Loading and cleaning may only apply fixed rules.
   Medians, encodings and scalings belong to model fitting. The strength
   ranking in `SplitData` sees training rows only. The one check on all rows is for exact copies of
   the target, which is a fact and not an estimate.
2. **Every inference is announced and can be overridden.** When the data cannot answer a question,
   ask with a note that starts "Decision needed", and say which arguments answer it.
3. **A mistake stops at once, and the message says what to do.** Use `core/checks.py` for wrong inputs and
   names. An option that would be ignored is a mistake too.
4. **Everything that affects a result is in its key.** Pass new options to `run_stage` as inputs.
   Source code and library versions are included through its `code` and `libraries` arguments. Pass
   `per_system=True` if a library's random numbers differ between Windows and Linux.
5. **Results are read only when needed.** Finding a saved result (a cache hit) reads only a small JSON file. The table
   is read when `Dataset.frame` is first used.
6. **Damaged saved results are rebuilt.** A cache hit checks the metadata and the size of the data file. Damage
   that keeps the size the same is only found on reading, which raises an error that says to use
   `force=True`.

## Extending it

**A file format:** add a function to `data/readers.py` and decorate it with `@reader(".ext")`.
Use `typed=False` if the format stores plain text, and `library=` if a package other than polars
does the parsing, so that upgrading it refreshes the cache.

**A naming convention,** such as your own name for exposure: edit the patterns at the top of
`data/roles.py`.

**A modelling library:** it takes one file in `src/`. Tests fail for most steps that you miss, and say which.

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

`+ features` and `+ interactions` work with it straight away, and the tests try both on every engine. For `+ tuning`,
list what to search in `tunable`. `Engine` lists the optional settings, such as cheaper extra fits for those searches
(`quick`). An engine can also stay [outside the toolkit](engines.md).

**A kind of feature:** give it a name format and its arithmetic in `models/features.py`, then add it to
`candidates` in `models/feature_search.py`. Whatever it learns must be JSON.

**A forecasting method:** add a function to `forecasting/methods.py` and decorate it with `@method("name")`.
If it needs another library, list that in `LIBRARIES`.

**A stage:** write a `compute` function that returns a frame and a metadata dictionary, then call
`run_stage`. `data/clean.py` is the shortest example.

**An example:** add a file to `examples/` and a row to its README. Take public data from `example_data.py`,
which checks that a download has not changed. All of them run once a week with the audit.

**The tour:** `examples/toolkit_tour.ipynb` uses every public function, engine and chart, and a test fails when a new
one is missing from it. Add it there, then run the whole notebook and save it with its results. Nothing runs it for you.
Then make the web page again from the saved notebook. A test fails if their code or charts differ:

```bash
uvx --from nbconvert --with ipython jupyter-nbconvert --to html --HTMLExporter.mathjax_url= --HTMLExporter.require_js_url= examples/toolkit_tour.ipynb
```

Without `mathjax_url=`, the text between two dollar amounts can be shown as a formula.

**A guide:** see [below](#writing-the-guides).

## Writing the guides

- **Say each thing once,** in the place a reader would look first, and link to it from anywhere else. A test checks
  the links, and that options and methods in the examples exist.
- **A guide is for using something.** Lead with the shortest working example. Give a number only if it changes what the
  reader should do. How it was measured, and what else was tried, goes in the file for its
  topic in [`design/`](design/).
- **Write in plain language.** Put the most important information first. Use short sentences, everyday words and one term
  for one idea, such as "range" and not sometimes "interval". Define a technical term where a reader first meets it.
- **Charts are listed once,** in [the gallery](charts.md#every-chart-by-question). A guide only says how to read them.
- **Split a guide** when it answers two questions that people ask at different times. Most are under 1,000 words.
- **Keep the table of [folders and files](#folders-and-files)** above, with a row for each file, and the README's four
  tables of guides by topic. Both are there on purpose. When you tidy the guides, update them but do not remove or
  shorten them.
- **The [reference guide](reference.md) copies the docstrings.** It is the one guide that repeats what is said elsewhere,
  and it stays in one file. To change a description there, change the docstring, then [copy it](#commands). By hand, edit
  only what is outside the blocks that start `<!-- entry`, `<!-- docstring`, `<!-- contents` and `<!-- index`. A new
  public function or class needs a docstring, and its name in the `entry` line of a chapter.
- **A new guide** needs a row in the README table for its topic, and the warning at the top of this one.

## Design choices

Why things are as they are, and what was tried and left out, is in [`design/`](design/), with one file for each topic. Add
to the file for your topic, or start one. Separate files let two changes be merged without a conflict.
