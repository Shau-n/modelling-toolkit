# Reference guide

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

This is every public function, class, method and option of the toolkit, on one page. The descriptions are the docstrings,
copied word for word from the code: the same text that `help(LoadData)` prints. They say what each part does, what it
assumes and where it stops. They do not say what to choose. For advice, measurements and worked examples, see the
[guides](../README.md#guides).

**To find something,** use the [contents](#contents), the [A to Z index](#index), or your browser's search.

## Contents

<!-- contents -->

| Chapter | What is in it |
| --- | --- |
| [How to read this guide](#how-to-read-this-guide) |  |
| [How the toolkit fits together](#how-the-toolkit-fits-together) | [How results are saved](#how-results-are-saved) |
| [The whole process in one call](#the-whole-process-in-one-call) | [`BuildModel`](#buildmodel) · [`Build`](#build) |
| [Loading and splitting data](#loading-and-splitting-data) | [`LoadData`](#loaddata) · [`CleanData`](#cleandata) · [`SplitData`](#splitdata) · [`Dataset`](#dataset) · [`Roles`](#roles) · [`Exclusion`](#exclusion) · [How columns are compared with the target](#how-columns-are-compared-with-the-target) · [How cleaning avoids learning from the data](#how-cleaning-avoids-learning-from-the-data) · [How decisions are saved](#how-decisions-are-saved) |
| [Preparing policies and claims](#preparing-policies-and-claims) | [`MakeExposure`](#makeexposure) · [`AdjustAmounts`](#adjustamounts) |
| [Fitting and comparing models](#fitting-and-comparing-models) | [`FitModel`](#fitmodel) · [`Model`](#model) · [`LoadModel`](#loadmodel) · [`CompareModels`](#comparemodels) · [`Comparison`](#comparison) · [`list_engines`](#list_engines) |
| [Frequency times severity](#frequency-times-severity) | [`MultiplyModels`](#multiplymodels) · [`PriceModel`](#pricemodel) |
| [Quantiles](#quantiles) | [`FitQuantiles`](#fitquantiles) · [`QuantileModel`](#quantilemodel) · [`QuantileEvaluation`](#quantileevaluation) · [How quantiles are fitted](#how-quantiles-are-fitted) |
| [Testing models](#testing-models) | [`EvaluateModel`](#evaluatemodel) · [`Evaluation`](#evaluation) · [`Drift`](#drift) · [How ranges for actual totals are found](#how-ranges-for-actual-totals-are-found) · [How a new period is checked](#how-a-new-period-is-checked) |
| [How each engine works](#how-each-engine-works) | [Targets](#targets) · [Features as inputs](#features-as-inputs) · [Engine: glm](#engine-glm) · [Engine: gam](#engine-gam) · [Engine: xgboost](#engine-xgboost) · [Engine: lightgbm](#engine-lightgbm) · [Engine: catboost](#engine-catboost) · [What the boosting engines share](#what-the-boosting-engines-share) · [Engine: ebm](#engine-ebm) · [Engine: iblm](#engine-iblm) · [Engines: neural_network and tabm](#engines-neural_network-and-tabm) · [Engine: kumo](#engine-kumo) · [Engine: tabicl](#engine-tabicl) · [Engine: tabfm](#engine-tabfm) · [What the pretrained engines share](#what-the-pretrained-engines-share) · [Engine: bayesian_network](#engine-bayesian_network) · [Engine: mean](#engine-mean) · [Joining engines with then and and](#joining-engines-with-then-and-and) · [Limits on a correction](#limits-on-a-correction) · [Adding features](#adding-features) · [Adding interactions](#adding-interactions) · [Adding location](#adding-location) · [Adding tail corrections](#adding-tail-corrections) · [Adding tuning](#adding-tuning) · [Keeping effects in one direction](#keeping-effects-in-one-direction) · [How effects are measured](#how-effects-are-measured) |
| [Transforms and links](#transforms-and-links) | [`FitTransform`](#fittransform) · [`Transform`](#transform) · [`CompareLinks`](#comparelinks) · [`LinkComparison`](#linkcomparison) · [How transforms are stored](#how-transforms-are-stored) · [How a link differs from a transform](#how-a-link-differs-from-a-transform) |
| [Claim sizes](#claim-sizes) | [`FitSeverity`](#fitseverity) · [`Severity`](#severity) · [How the curves are built](#how-the-curves-are-built) |
| [Risks that move together](#risks-that-move-together) | [`FitCopula`](#fitcopula) · [`Copula`](#copula) · [`CombineRisks`](#combinerisks) · [`Combined`](#combined) · [How a copula for two columns works](#how-a-copula-for-two-columns-works) · [How more than two columns are joined](#how-more-than-two-columns-are-joined) |
| [Capital and ruin](#capital-and-ruin) | [`EstimateRuin`](#estimateruin) · [`Ruin`](#ruin) · [How the chance of ruin is worked out](#how-the-chance-of-ruin-is-worked-out) |
| [Reserving](#reserving) | [`MakeTriangles`](#maketriangles) · [`Triangles`](#triangles) · [`EstimateReserves`](#estimatereserves) · [`Reserves`](#reserves) · [Method: chain_ladder](#method-chain_ladder) · [Method: average_cost](#method-average_cost) · [Method: bornhuetter_ferguson](#method-bornhuetter_ferguson) · [Method: bayesian](#method-bayesian) · [Growth after the oldest age](#growth-after-the-oldest-age) · [How the chain ladder's assumptions are checked](#how-the-chain-ladders-assumptions-are-checked) |
| [Moves between states](#moves-between-states) | [`MakeTransitions`](#maketransitions) · [`Transitions`](#transitions) · [`FitMarkov`](#fitmarkov) · [`MakeChain`](#makechain) · [`MarkovChain`](#markovchain) |
| [How long things last](#how-long-things-last) | [`MakeLifetimes`](#makelifetimes) · [`EstimateSurvival`](#estimatesurvival) · [`SurvivalCurve`](#survivalcurve) · [`FitSurvival`](#fitsurvival) · [`SurvivalModel`](#survivalmodel) · [`CompareSurvival`](#comparesurvival) · [`EvaluateSurvival`](#evaluatesurvival) · [`SurvivalEvaluation`](#survivalevaluation) · [Engine: cox](#engine-cox) · [Engines: weibull, lognormal and loglogistic](#engines-weibull-lognormal-and-loglogistic) · [How features enter these models](#how-features-enter-these-models) · [How the rate of ending is stored](#how-the-rate-of-ending-is-stored) |
| [Possible causes](#possible-causes) | [`SuggestCauses`](#suggestcauses) · [`Causes`](#causes) · [How the search works](#how-the-search-works) |
| [The effect of a change](#the-effect-of-a-change) | [`MeasureChange`](#measurechange) · [`ChangeEffect`](#changeeffect) · [What the methods share](#what-the-methods-share) · [Method: difference_in_differences](#method-difference_in_differences) · [Method: synthetic_control](#method-synthetic_control) · [Method: interrupted_time_series](#method-interrupted_time_series) |
| [Forecasting](#forecasting) | [`ForecastSeries`](#forecastseries) · [`Forecast`](#forecast) · [Method: ets](#method-ets) · [Method: arima](#method-arima) · [Method: theta](#method-theta) · [Method: chronos](#method-chronos) · [How forecasts are combined](#how-forecasts-are-combined) |
| [Charts](#charts) | [`Chart`](#chart) · [`ChartOptions`](#chartoptions) · [`write_page`](#write_page) |
| [Settings, messages and saved results](#settings-messages-and-saved-results) | [`settings`](#settings) · [`quiet`](#quiet) · [`show`](#show) · [`cache_info`](#cache_info) · [`clear_cache`](#clear_cache) |
| [Writing your own engine](#writing-your-own-engine) | [`engine`](#engine-decorator) · [`Engine`](#engine) · [`Task`](#task) · [`Fitted`](#fitted) · [`Boosting`](#boosting) · [How your engines are found](#how-your-engines-are-found) |

<!-- end -->

## How to read this guide

Each chapter starts with a short introduction and an example. Then each function or class has an entry:

- **The line under its name** links to its code. For a class, it also names what gives you one. You rarely make one
  yourself: `FitModel` returns a `Model`, for example.
- **The first block of code** shows how to call it, with the type and default of each option. Options after `*` must be
  named, as in `SplitData(data, test=0.3)`. `-> Model` is what it returns.
- **Values it holds** are read without brackets, as in `reserves.summary`. So is any member written as `name: type`,
  such as `model.features`.
- **Inherited** members work the same way as in the class that they link to.
- **How it works** sections, at the end of some chapters, have the docstrings of the methods behind the options, such as
  each engine.

These short names appear in the types:

| Type | Meaning |
| --- | --- |
| `pl.DataFrame`, `pl.Series` | A [polars](https://docs.pola.rs) table, or one column |
| `np.ndarray` | A numpy array |
| `Source` | A file path, a polars or pandas frame, or a [`Dataset`](#dataset) |
| `ByOrigin` | A value for each origin period: a dictionary such as `{2024: 1_000_000}`, or a list in order |
| `Specification` | An engine name, or an `(engine, params)` pair |
| `Unpack[ChartOptions]` | The [options that every chart takes](#chartoptions), such as `title=` |
| `Any` | Anything. The description says what is expected |
| `X \| None` | An `X`, or `None` |

## How the toolkit fits together

Most work follows the same steps. `BuildModel` runs them all, or you can call each one yourself:

| Step | Function | Gives |
| --- | --- | --- |
| 1. Read the data, and decide what each column is for | [`LoadData`](#loaddata) | A [`Dataset`](#dataset) |
| 2. Correct types and mark missing values | [`CleanData`](#cleandata) | A [`Dataset`](#dataset) |
| 3. Set rows aside for testing | [`SplitData`](#splitdata) | Three of them: training, test and holdout |
| 4. Compare types of model on the training rows | [`CompareModels`](#comparemodels) | A [`Comparison`](#comparison) |
| 5. Fit one | [`FitModel`](#fitmodel) | A [`Model`](#model) |
| 6. Test it on rows that it has not seen | [`EvaluateModel`](#evaluatemodel) | An [`Evaluation`](#evaluation) |

Reserving, survival analysis and the other methods have their own functions, but work alike: a function whose name starts
with a verb takes data and returns a result. The result prints a summary, holds tables, and draws its charts with `plot()`
and other methods that start with `plot_`.

**Terms used throughout:**

- **Target:** the column to predict.
- **Exposure:** how much risk a row covers, such as years insured.
- **Feature:** a column that a model may use to predict.
- **Engine:** a type of model, such as `"glm"` or `"xgboost"`.
- **Expected:** what a model predicts. **A/E** is actual divided by expected.
- **Deviance:** a measure of prediction error that suits the type of target.
- **Range:** where the true value could be, allowing for chance. It is 95% unless it says otherwise.
- **Link:** the scale on which a model adds up its effects. On a log link, effects multiply.
- **Relativity:** a multiplier. 1.2 means 20% more than the level it is compared with.

**Decisions.** The toolkit prints what it inferred at each step. A line that starts "Decision needed" is a question
that the data cannot answer. [`LoadData`](#loaddata) takes the answers as `exclude=` and `keep=`.

### How results are saved

<!-- docstring: core/cache.py -->

Saved results of each step, so that a step runs again only when something it uses has changed.

Every result is in `<cache_dir>/<stage>/<key>/`. The key is a hash: a short code worked out from
everything that can change the result. That is the input's fingerprint, the options, the source code
of the relevant subpackages and the versions of the libraries used. If any of them changes, so does
the key, and the step runs again. Old results therefore never need to be marked as out of date.

<!-- end -->

## The whole process in one call

`BuildModel` runs the six steps above with their defaults, and returns what each one gave. Guide:
[Build a model](../README.md#build-a-model).

```python
from modelling_toolkit import BuildModel

build = BuildModel("motor.csv", target="Claims", exclude="Cost")
print(build.explain())
build.report("motor.html")
build.model.predict(new_policies)
```

<!-- entry: BuildModel, Build -->

### `BuildModel`

Function · [`workflow.py`](../src/modelling_toolkit/workflow.py)

```python
def BuildModel(
    source: str | Path | pl.DataFrame | Dataset | Any,
    target: str | None = None,
    *,
    models: Sequence[str] | Mapping[str, Specification] = ("glm", "xgboost"),
    objective: str = "auto",
    tweedie_power: float = 1.5,
    monotone: Mapping[str, str] | None = None,
    method: str = "auto",
    test: float = 0.2,
    holdout: float = 0.2,
    folds: int = 5,
    seed: int | None = None,
    force: bool = False,
    **load_options: Any,
) -> Build: ...
```

Load, clean and split the data, compare models, then fit and test the best one.

This is the same as calling each step with its defaults, and shares their cache, so you can
start here and take over any step later. The holdout set is left alone for your final check.

**Arguments**

- **`source`**: a file or a frame, as in [`LoadData`](#loaddata), or the result of [`LoadData`](#loaddata) or
  [`CleanData`](#cleandata), such as one that you added features to.
- **`target`**: the column to predict. It can be left out if a `decisions` file names it.
- **`models`**: what to compare, as in [`CompareModels`](#comparemodels).
- **`objective, tweedie_power`**: the distribution of the target, as in [`FitModel`](#fitmodel). The default is
  inferred from the target.
- **`monotone`**: features that may only move predictions one way, as in [`CompareModels`](#comparemodels).
- **`method`**: how to split the data and to make folds: "auto", "time", "group" or "random".
- **`test, holdout`**: shares of rows. The rest is training data.
- **`folds`**: how many times each model is fitted in the comparison.
- **`seed`**: the default is `settings.seed`.
- **`force`**: ignore the cache in every step.
- **`load_options`**: anything else [`LoadData`](#loaddata) takes, such as `exposure`, `exclude`,
  `keep` or `decisions`.

### `Build`

Class · [`workflow.py`](../src/modelling_toolkit/workflow.py) · From [`BuildModel`](#buildmodel)

What each step of [`BuildModel`](#buildmodel) returned, so that you can inspect any step or continue from
it.

**Values it holds**

```python
data: Dataset  # as loaded
train: Dataset
test: Dataset
holdout: Dataset  # not used yet
comparison: Comparison
model: Model  # the best in the comparison
results: Evaluation  # on the test set
```

**Members:** [`explain`](#buildexplain) · [`save_tables`](#buildsave_tables) · [`report`](#buildreport)

#### `Build.explain`

```python
def explain() -> str: ...
```

The result in plain words: how good it is, where it is weak, and what to do next.

#### `Build.save_tables`

```python
def save_tables(path: str | Path) -> Path: ...
```

Write the summary and every table to an Excel workbook, one sheet for each.

#### `Build.report`

```python
def report(
    path: str | Path,
    *,
    title: str | None = None,
    labels: Mapping[str, str] | None = None,
) -> Path: ...
```

Write one .html page that says how good the model is, and charts why.

It opens in any browser without the internet, and holds totals, not rows of your data. Check
it before you share it, because a group of a few rows could still reveal someone.

**Arguments**

- **`path`**: a name that ends with .html.
- **`title`**: heads the page.
- **`labels`**: readable names, such as `{"DrivAge": "Driver age"}`.

<!-- end -->

## Loading and splitting data

These functions turn a file into a `Dataset`: a table that knows what each column is for. Guide: [Data](data.md).

```python
from modelling_toolkit import CleanData, LoadData, SplitData

data = LoadData("motor.csv", target="Claims", exclude="Cost")
train, test, holdout = SplitData(CleanData(data))
data.profile  # facts about each column
```

<!-- entry: LoadData, CleanData, SplitData, Dataset, Roles, Exclusion -->

### `LoadData`

Function · [`data/load.py`](../src/modelling_toolkit/data/load.py)

```python
def LoadData(
    source: str | Path | pl.DataFrame | Any,
    target: str | None = None,
    *,
    exposure: str | None = "auto",
    time: str | None = "auto",
    group: str | None = "auto",
    exclude: Sequence[str] = (),
    keep: Sequence[str] = (),
    decisions: str | Path | None = None,
    sheet: str | None = None,
    null_values: Sequence[str] = (),
    day_first: bool = True,
    name: str | None = None,
    force: bool = False,
) -> Dataset: ...
```

Load a data file (or a polars or pandas frame) and work out what its columns are for.

**Arguments**

- **`source`**: a path to a CSV, TSV, Excel, Parquet, Feather, JSON, SAS, SPSS or Stata file,
  or a polars or pandas frame.
- **`target`**: the column to predict. Always name it if you can: without it
  there is no leakage check. Exact copies of the target are excluded here, and
  [`SplitData`](#splitdata) asks about other suspiciously strong predictors.
- **`exposure, time, group`**: inferred by default. Pass a column name to choose one, or None
  to have none.
- **`exclude`**: columns that must not be used as features.
- **`keep`**: columns that must stay features, whatever the key and leakage checks say. A kept
  identifier is used as a category, never as a number.
- **`decisions`**: a file written by `save_decisions`. Its columns are used as it says, and only
  new columns are judged. Differences are reported. The arguments above override it.
- **`sheet`**: the Excel sheet to read. The default is the first.
- **`null_values`**: extra text values that mean missing, on top of blanks, NA, NULL and NaN.
- **`day_first`**: read 01/02/2024 as 1 February when a column's values allow both readings.
- **`name`**: a label for messages. The default is the file name.
- **`force`**: ignore the cache and read the source again.

### `CleanData`

Function · [`data/clean.py`](../src/modelling_toolkit/data/clean.py)

```python
def CleanData(
    data: Dataset,
    *,
    flag_missing: bool = True,
    force: bool = False,
) -> Dataset: ...
```

Clean a loaded dataset.

* Rows without a target (or with a missing or non-positive exposure) are dropped.
* Blank text and non-finite numbers become missing.
* Text features become categoricals, and 64-bit integers become 32-bit where they fit.
* Columns with a single value are excluded from the features.
* Each feature with missing values gains a `<name>__missing` indicator.

**Arguments**

- **`data`**: the result of [`LoadData`](#loaddata).
- **`flag_missing`**: add the missing-value indicators.
- **`force`**: ignore the cache.

### `SplitData`

Function · [`data/split.py`](../src/modelling_toolkit/data/split.py)

```python
def SplitData(
    data: Dataset,
    *,
    test: float = 0.2,
    holdout: float = 0.2,
    method: str = "auto",
    seed: int | None = None,
    like: Dataset | None = None,
    force: bool = False,
) -> tuple[Dataset, Dataset, Dataset]: ...
```

Split into training, test and holdout sets.

With `method="auto"` the split is:

* by time, if there is a time column: test is later than training, and holdout is latest.
  Rows sharing a time value stay together.
* otherwise by group, if an identifier repeats: all rows of a policy or customer stay
  together. Membership depends only on the identifier and the seed, so it does not change
  when rows are added.
* otherwise random, balanced on the target. Rows with the same value in every feature stay
  together, because they are often one risk recorded twice, and a model tested on a risk that
  it was fitted on looks better than it is. `method="random"` splits them too.

The training set also gets `strongest`, a ranking of how well each feature alone predicts
the target. Any that do so suspiciously well are printed as a decision for you.

Compare models on the test set. Keep the holdout for one final check.

**For two tables about the same policies,** such as policies and their claims, split the second
with `like=train`, where `train` is from the first. Each claim then goes where its policy
went. Otherwise a price made from both models is tested on claims that one was fitted on.

**Arguments**

- **`data`**: the result of [`CleanData`](#cleandata).
- **`test, holdout`**: shares of rows. The rest is training data.
- **`method`**: "auto", "time", "group" or "random".
- **`seed`**: the default is `settings.seed`. Not used when splitting by time.
- **`like`**: a part of an earlier split, to split this table in the same way. Rows are matched on
  an identifier that both tables have. Without one, the same dates are used.
- **`force`**: ignore the cache.

### `Dataset`

Class · [`core/dataset.py`](../src/modelling_toolkit/core/dataset.py) · From [`AdjustAmounts`](#adjustamounts), [`CleanData`](#cleandata), [`LoadData`](#loaddata), [`MakeExposure`](#makeexposure), [`MakeLifetimes`](#makelifetimes), [`SplitData`](#splitdata), [`Transitions.dataset`](#transitionsdataset), [`Transitions.lifetimes`](#transitionslifetimes)

A table plus the roles of its columns and a fingerprint of its contents.

The table is read from the cache only when [`frame`](#datasetframe) is first used, so stages that are
already cached cost almost nothing.

**Values it holds**

```python
name: str
stage: str
fingerprint: str
roles: Roles
n_rows: int
columns: list[str]
notes: list[str]
```

**Members:** [`frame`](#datasetframe) · [`features`](#datasetfeatures) · [`profile`](#datasetprofile) · [`strongest`](#datasetstrongest) · [`open_decisions`](#datasetopen_decisions) · [`save_decisions`](#datasetsave_decisions) · [`with_frame`](#datasetwith_frame) · [`describe`](#datasetdescribe)

**Charts:** [`plot`](#datasetplot) · [`plot_column`](#datasetplot_column) · [`plot_target`](#datasetplot_target) · [`plot_missing`](#datasetplot_missing) · [`plot_related`](#datasetplot_related) · [`plot_mix`](#datasetplot_mix)

#### `Dataset.frame`

```python
frame: pl.DataFrame
```

The table, as a cheap copy: changing it in place does not change this Dataset.

#### `Dataset.features`

```python
features: list[str]
```

Columns a model may use.

#### `Dataset.profile`

```python
profile: pl.DataFrame
```

One row per column: type, missing share, distinct values, range and role.

#### `Dataset.strongest`

```python
strongest: pl.DataFrame | None
```

How well each feature alone predicts the target, strongest first.

Only the training set has this, so that test and holdout rows cannot guide your choices.

#### `Dataset.open_decisions`

```python
open_decisions: list[str]
```

Questions that the data could not settle and you have not answered.

#### `Dataset.save_decisions`

```python
def save_decisions(path: str | Path) -> Path: ...
```

Write what each column is for to a readable file, replacing any that is there.

Edit it to change or settle a decision, and pass it to [`LoadData`](#loaddata) for the next extract.
Call this on the result of [`LoadData`](#loaddata), before adding columns of your own.

#### `Dataset.with_frame`

```python
def with_frame(frame: pl.DataFrame) -> Dataset: ...
```

Return a new Dataset after your own feature engineering.

Roles carry over, and columns you added or overwrote are checked for keys and
copies of the target.

#### `Dataset.plot`

```python
def plot(
    columns: Sequence[str] | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Every column at a glance: its shape, range, share missing and distinct values.

#### `Dataset.plot_column`

```python
def plot_column(
    column: str,
    *,
    log: bool | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

How one column is spread. `log=None` uses a log scale if there is a long tail.

#### `Dataset.plot_target`

```python
def plot_target(
    column: str,
    bins: int = 10,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

How the target moves with one factor, before any model. Not for test or holdout sets.

#### `Dataset.plot_missing`

```python
def plot_missing(**options: Unpack[ChartOptions]) -> Chart: ...
```

Where values are missing, along time or the file, and which columns share their gaps.

#### `Dataset.plot_related`

```python
def plot_related(**options: Unpack[ChartOptions]) -> Chart: ...
```

Which features carry the same information, from 0 for none to 1 for all.

#### `Dataset.plot_mix`

```python
def plot_mix(
    other: Dataset | None = None,
    columns: Sequence[str] | None = None,
    bins: int = 5,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

What has changed between this set and another, or between earlier and later rows.

#### `Dataset.describe`

```python
def describe(since: Dataset | None = None) -> str: ...
```

Summarise the dataset, leaving out roles, exclusions and notes already in `since`.

**Used inside the toolkit.** You should not need these members of `Dataset`.

#### `Dataset.from_artefact`

```python
@classmethod
def from_artefact(artefact: Artefact, *, name: str, stage: str) -> Dataset: ...
```

A dataset from the saved result of a step.

### `Roles`

Class · [`core/dataset.py`](../src/modelling_toolkit/core/dataset.py)

What each special column is for. Anything without a role is a feature.

**Values it holds**

```python
target: str | None = None
exposure: str | None = None
time: str | None = None
group: str | None = None  # a repeated identifier, kept on one side of a split
excluded: dict[str, Exclusion] = field(default_factory=dict)
keep: tuple[str, ...] = ()  # columns the user has said must stay features
```

**Used inside the toolkit.** You should not need these members of `Roles`.

#### `Roles.from_dict`

```python
@classmethod
def from_dict(data: dict[str, Any]) -> Roles: ...
```

Roles from the form that they are saved in.

#### `Roles.excluding`

```python
def excluding(extra: dict[str, Exclusion]) -> Roles: ...
```

Add exclusions, leaving existing ones and the columns in `keep` alone.

#### `Roles.limited_to`

```python
def limited_to(columns: Iterable[str]) -> Roles: ...
```

Forget roles whose column no longer exists.

### `Exclusion`

Class · [`core/dataset.py`](../src/modelling_toolkit/core/dataset.py)

Why a column is kept out of the model.

**Values it holds**

```python
kind: str  # "key", "text", "leakage", "constant", "undecided", "saved" or "user"
reason: str
```

<!-- end -->

### How columns are compared with the target

`Dataset.strongest`, and the checks for columns that give away the answer, use these measures:

<!-- docstring: data/association.py -->

How well one column alone predicts another.

`is_copy` finds columns that repeat the target exactly. `strength` scores everything else, in
one or two ways depending on the target:

* `association`, from 0 to 1 on the scale of a correlation, for amounts, counts and classes. It is
  the largest of the Pearson correlation, the Spearman correlation, and how well the average of each
  group predicts a row that was left out of that average. Leaving the row out stops columns with
  many distinct values from looking predictive by chance.
* `auc`, for yes or no targets and for whether a count or amount is above zero. AUC (area under
  the curve) is the chance that a row with an event ranks above a row without one. Correlations are
  small for rare events even when a column separates them almost perfectly. AUC is not.

<!-- end -->

### How cleaning avoids learning from the data

<!-- docstring: data/clean.py -->

CleanData: correct the types of columns and mark missing values, without learning from the data.

Medians and other fitted values are deliberately not applied here. They are learned from the
training split when a model is fitted, so that test and holdout rows cannot influence them.

<!-- end -->

### How decisions are saved

<!-- docstring: data/decisions.py -->

Decisions about columns, saved in a file that people can read and edit.

Without one, every refresh of the data is judged afresh, so a column near a threshold can quietly
change from a feature to an identifier. With one, only columns that are new are judged.

<!-- end -->

## Preparing policies and claims

These functions turn dated policies, loans and claims into rows that a model can use. Guide:
[Preparing policies and claims](preparing.md).

```python
from modelling_toolkit import AdjustAmounts, LoadData, MakeExposure

policies = MakeExposure(
    "policies.csv",
    start="Start",
    end="End",
    claims="claims.csv",
    event="AccidentDate",
    subject="PolicyNo",
    as_at="2026-06-30",
    every="quarter",
)
claims = LoadData("claims.csv", target="Cost", time="AccidentDate")
claims = AdjustAmounts(claims, inflation=0.04, to="2026-06-30")
```

To make lifetimes, moves between states or claims triangles, see [`MakeLifetimes`](#makelifetimes),
[`MakeTransitions`](#maketransitions) and [`MakeTriangles`](#maketriangles).

<!-- entry: MakeExposure, AdjustAmounts -->

### `MakeExposure`

Function · [`data/exposure.py`](../src/modelling_toolkit/data/exposure.py)

```python
def MakeExposure(
    source: Source,
    *,
    start: str,
    as_at: date | str,
    end: str | None = None,
    event: str | None = None,
    claims: Source | None = None,
    subject: str | None = None,
    reported: str | None = None,
    every: str | None = "quarter",
    elapsed: str | None = None,
    most_elapsed: int | None = None,
    by: Sequence[str] | None = None,
    observed_from: date | str | None = None,
    keep: Sequence[str] = (),
    day_first: bool = True,
    name: str | None = None,
) -> Dataset: ...
```

Cut each policy, loan or person into periods, to model how often something happens.

For example, `MakeExposure("policies.csv", start="Start", end="End", claims="claims.csv", event="AccidentDate", subject="PolicyNo", as_at="2026-06-30")`.

The result is a [`Dataset`](#dataset) with `period` (the first day of each), `exposure` in years, and
`events`, which is the target. [`CleanData`](#cleandata), [`SplitData`](#splitdata) and [`FitModel`](#fitmodel) work on it like
any other.

An event belongs to the period with its date. One on the last day of cover still counts.

**Arguments**

- **`source`**: one row for each policy: a file, a frame or a [`Dataset`](#dataset).
- **`start`**: the column with the first day of cover.
- **`as_at`**: the date that the data was taken. Cover and events after it are not counted.
- **`end`**: the column with the date that cover stopped. Leave it empty if it had not.
- **`event`**: the column with the date of the event. It is in `claims` if you pass that, or else
  in `source`.
- **`claims`**: a table with one row for each event, if a policy can have several.
- **`subject`**: the column that names each policy. `claims` needs it too.
- **`reported`**: the column with the date that each claim was reported. Recent claims are often
  not reported yet, so recent exposure is reduced to match.
- **`every`**: "month", "quarter", "half" or "year". None does not cut by date.
- **`elapsed`**: "month" or "year" also cuts each time that a whole one has passed since `start`,
  and adds the column `elapsed`: how many have passed.
- **`most_elapsed`**: put this many and above together.
- **`by`**: add up exposure and events for each combination of these columns. The default keeps a
  row for each policy and period, with every column.
- **`observed_from`**: the date that the records of events begin. Cover before it is not counted.
- **`keep`**: as in [`LoadData`](#loaddata). Columns in `by` are always kept.
- **`day_first`**: read 01/02/2024 as 1 February when a column's values allow both readings.
- **`name`**: a label for messages. The default is the file name.

### `AdjustAmounts`

Function · [`data/adjust.py`](../src/modelling_toolkit/data/adjust.py)

```python
def AdjustAmounts(
    data: Dataset,
    *,
    inflation: float | Mapping[Any, float] | pl.DataFrame | None = None,
    to: date | str | None = None,
    developed: Mapping[Any, float] | pl.DataFrame | None = None,
    columns: Sequence[str] | None = None,
    date: str | None = None,
) -> Dataset: ...
```

Make amounts from different years comparable, before a model is fitted to them.

Without this, a model learns the prices of the training years, and is too low for later ones.
Use it on the result of [`LoadData`](#loaddata), before [`CleanData`](#cleandata) and [`SplitData`](#splitdata):

```python
data = LoadData("claims.csv", target="Cost", time="AccidentDate")
data = AdjustAmounts(data, inflation=0.04, to="2026-06-30")
```

Nothing is estimated from your data: rising prices and a changing mix of claims look alike, so
you say how much is inflation. Predictions are then in the money of `to`. Give new data the
same options, with the same `to`, before you test the model on it.

**Arguments**

- **`data`**: the result of [`LoadData`](#loaddata).
- **`inflation`**: a rate for each year, such as 0.04, or an index: a dictionary from years or
  dates to its level, such as `{2023: 132.6, 2024: 138.0}`, or a table with those two
  columns. The level for a year is taken as that of the middle of the year.
- **`to`**: the date whose money to use. The default is the latest date in the data.
- **`developed`**: the share of its final cost that each period has reached so far, as a
  dictionary such as `{2024: 0.8, 2025: 0.5}`, or `reserves.by_origin`. The target is
  divided by it. Periods that are not in it are taken as final.
- **`columns`**: the amounts to put in the money of `to`. The default is the target. Name others
  too if they are money, such as `["Cost", "SumInsured"]`.
- **`date`**: the column with the date of each amount. The default is the time column.

<!-- end -->

## Fitting and comparing models

`FitModel` fits one model. `CompareModels` tests several on the training rows. Both name a model by its engine, with
anything to add after a `+`, or several engines joined by `then` or `and`. Guides: [Models](models.md),
[Explaining](explaining.md) and [Combining models](combining.md).

```python
from modelling_toolkit import CompareModels, FitModel, LoadModel

comparison = CompareModels(train, ["glm", "xgboost", "glm then xgboost"])
model = FitModel(train, "glm + interactions")
model.terms  # what the model learned
model.save("motor.model")
LoadModel("motor.model").predict(new_policies)
```

<!-- entry: FitModel, Model, LoadModel, CompareModels, Comparison, list_engines -->

### `FitModel`

Function · [`models/fit.py`](../src/modelling_toolkit/models/fit.py)

```python
def FitModel(
    train: Dataset,
    engine: str = "xgboost",
    *,
    objective: str = "auto",
    tweedie_power: float = 1.5,
    params: dict[str, Any] | None = None,
    monotone: Mapping[str, str] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> Model: ...
```

Fit a model, or reload it if nothing has changed.

With an exposure column, the model is for the target per unit of exposure, weighted by
exposure. For claim severity, load the data with the total cost as the target and
`exposure="<claim count column>"`.

**Arguments**

- **`train`**: the training set from [`SplitData`](#splitdata).
- **`engine`**: "xgboost", "lightgbm", "catboost", "glm", "gam", "iblm", "ebm", "kumo",
  "tabicl", "tabfm", "tabm", "neural_network", "bayesian_network", "mean" for a model with
  no factors, or one of your own ([docs/engines.md](engines.md)).
  Add " + features", as in "glm + features", to find features that improve it, and
  " + interactions" to find pairs of features that matter together, and " + spatial" to
  add a smooth effect of latitude and longitude. " + tails" corrects the ends of features
  and the largest losses. " + tuning" searches for better settings.
  Combine engines with "then", as in "glm then xgboost", for each to correct the ones
  before it, or with "and" to average them ([docs/combining.md](combining.md)).
- **`objective`**: "poisson", "gamma", "tweedie", "gaussian" or "binary". The default is
  inferred from the target.
- **`tweedie_power`**: the variance power of a tweedie objective.
- **`params`**: which columns to use, with `{"without": "Region"}` or `{"only": ["DrivAge"]}`,
  and settings passed to the library, over the defaults. "glm" takes `link`: "log",
  "identity", "root" or a power, or "logit", "probit" or "cloglog" for a yes or no
  ([docs/transforms.md](transforms.md)). "glm" and "iblm" also take `prior_sd`, and those and "gam" take
  `knot_quantiles`. Most others average `fits` models, 5 by default. For boosting,
  `n_estimators` turns off early stopping and averaging. All take
  `features`: "auto", or a list of features to add, such as `["income / debt"]`, and
  `interactions`: "auto", or a list of pairs of features. `spatial` is "auto",
  "thin plate", "kriging", or a dictionary ([docs/spatial.md](spatial.md)). `tails` is "auto",
  "features", "losses", "distribution", "spline", "factor", or a dictionary
  ([docs/tails.md](tails.md)). `tuning` is "auto", a number of trials, or a dictionary
  ([docs/tuning.md](tuning.md)). See [docs/models.md](models.md).
  For combined engines, name the engine first, as in `{"xgboost.max_depth": 3}`.
  "then" also takes `limit`: 0.1 keeps predictions within 10% of the first model's. Or
  pass a function of corrected / first prediction: `lambda r: min(max(r, 0.9), 1.1)`.
  "and" takes `weights`: "auto", "equal" or a list.
- **`monotone`**: features whose effect may only go one way, such as `{"BonusMalus": "increasing"}`. No row's prediction then falls when that feature rises and the others
  stay the same. "decreasing" is the opposite. It works with every engine
  ([docs/monotone.md](monotone.md)).
- **`seed`**: the default is `settings.seed`.
- **`force`**: ignore the cache.

### `Model`

Class · [`models/model.py`](../src/modelling_toolkit/models/model.py) · From [`Comparison.fit`](#comparisonfit), [`FitModel`](#fitmodel), [`LoadModel`](#loadmodel), [`PriceModel.parts`](#pricemodelparts), [`SurvivalModel.rate_model`](#survivalmodelrate_model)

A fitted model that carries everything it needs to score raw data.

**Values it holds**

```python
fingerprint: str
meta: dict[str, Any]
terms: pl.DataFrame
engine: str
target: str
exposure: str | None
objective
encoding
```

**Members:** [`features`](#modelfeatures) · [`added_features`](#modeladded_features) · [`words`](#modelwords) · [`parts`](#modelparts) · [`tuned`](#modeltuned) · [`monotone`](#modelmonotone) · [`metrics`](#modelmetrics) · [`interactions`](#modelinteractions) · [`predict`](#modelpredict) · [`refit`](#modelrefit) · [`predict_parts`](#modelpredict_parts) · [`chance_above`](#modelchance_above) · [`place_effect`](#modelplace_effect) · [`actual`](#modelactual) · [`save`](#modelsave)

**Charts:** [`plot_tuning`](#modelplot_tuning) · [`plot_places`](#modelplot_places) · [`plot`](#modelplot) · [`plot_importance`](#modelplot_importance) · [`plot_effect`](#modelplot_effect) · [`plot_interaction`](#modelplot_interaction) · [`plot_corrections`](#modelplot_corrections) · [`plot_prediction`](#modelplot_prediction)

#### `Model.features`

```python
features: list[str]
```

The columns that the model uses.

#### `Model.added_features`

```python
added_features: list[str]
```

Features made by `params={"features": ...}`, which also accepts this list.

#### `Model.words`

```python
words: pl.DataFrame
```

The effect of each word in features such as "words of notes", largest first.

Effects are before the link: with a log link, 0.1 adds about 10%. They were learned from the
text alone, so they do not allow for other features.

#### `Model.parts`

```python
parts: list[Model]
```

The models inside one such as "glm then xgboost", in order. Empty if it is one model.

Each has its own `terms` and charts. The first in a chain is a complete model. A later one
is a correction, so its predictions are multipliers for counts and amounts.

#### `Model.tuned`

```python
tuned: dict[str, Any]
```

Settings chosen by `+ tuning`, to pass back as `params`. Empty if none were.

#### `Model.monotone`

```python
monotone: dict[str, str]
```

The features held to one direction, to pass back as `monotone`.

#### `Model.plot_tuning`

```python
def plot_tuning(**options: Unpack[ChartOptions]) -> Chart: ...
```

Whether `+ tuning` helped: each trial beside the defaults, and the second check.

`options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Model.metrics`

```python
metrics: dict[str, float | None]
```

Statistics on the training data. Use [`EvaluateModel`](#evaluatemodel) for unseen data.

#### `Model.interactions`

```python
interactions: pl.DataFrame
```

The two-way interactions added to the model, in order.

`explained` is the share of deviance each one adds on rows it was not learned from, with
an approximate 95% range. `terms` has their relativities.
EBM finds pairs in its own way, and does not say how much each one explains.

#### `Model.predict`

```python
def predict(
    data: Dataset | pl.DataFrame | Any,
    *,
    per_unit: bool = False,
) -> pl.Series: ...
```

Expected target for each row.

The data can be a Dataset or a raw polars or pandas frame. Absent columns, missing values
and unseen categories are handled and announced.

**Arguments**

- **`data`**: rows to score.
- **`per_unit`**: return the rate per unit of exposure, not the expected total.

#### `Model.refit`

```python
def refit(data: Dataset, *, force: bool = False) -> Model: ...
```

This model fitted again on all of the data, for use once testing is finished.

It keeps the engine, settings and seed, and the features, pairs and tuning that were found,
so it is the model you tested, fitted on more data. Engines combined with "then" or "and"
search for pairs inside them again.

**Arguments**

- **`data`**: the data before it was split, such as `build.data`, or a newer extract.
- **`force`**: ignore the cache.

#### `Model.predict_parts`

```python
def predict_parts(
    data: Dataset | pl.DataFrame | Any,
    *,
    per_unit: bool = False,
) -> pl.DataFrame: ...
```

What each model inside this one expects, and the final prediction, for each row.

For a chain, a column such as "then xgboost" is the prediction after that correction, so the
correction is its ratio to the column before. Any limit shows only in `expected`.

**Arguments**

- **`data`**: rows to score.
- **`per_unit`**: return rates per unit of exposure, not expected totals.

#### `Model.chance_above`

```python
def chance_above(data: Dataset | pl.DataFrame | Any, amount: float) -> pl.Series: ...
```

The chance that each row's total is more than `amount`, such as more than 1 claim.

It needs a model with " + tails", which checks the distribution and corrects it if needed.
Rows with no exposure have no chance.

#### `Model.place_effect`

```python
def place_effect(frame: pl.DataFrame) -> pl.Series: ...
```

What `+ spatial` adds at each row's location, such as one row for each postcode.

It is a relativity to the average place, or an amount to add if the target can be negative.

#### `Model.plot_places`

```python
def plot_places(
    data: Dataset | pl.DataFrame | Any = None,
    *,
    by: str | None = None,
    areas: Any = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

A map of what `+ spatial` adds at each place. Save it as .html to search and zoom.

**Arguments**

- **`data`**: rows with a location, such as the training set or a list of postcodes. Without
  it, the map shows the places that the surface was built on, up to 200.
- **`by`**: the column that names each place, such as "postcode". With `areas`, it is their
  property that does.
- **`areas`**: shapes to shade instead of dots: the path of a GeoJSON file, its contents, or a
  geopandas table. Each takes the average of the places inside it.
- **`options`**: the same for every chart. See [docs/charts.md](charts.md).

#### `Model.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

The same as [`plot_importance`](#modelplot_importance).

#### `Model.plot_importance`

```python
def plot_importance(**options: Unpack[ChartOptions]) -> Chart: ...
```

Which features matter most, as ranked bars.

#### `Model.plot_effect`

```python
def plot_effect(
    feature: str,
    data: Dataset | pl.DataFrame | Any = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

What a feature does to the prediction, with other features equal.

Models made of factors ("glm", "gam", "ebm" and "iblm") draw their own relativities. For any
other engine, pass `data`, such as the training set. The effect is then worked out from
predictions on it (accumulated local effects), which also lets you compare engines.

#### `Model.plot_interaction`

```python
def plot_interaction(
    first: str | None = None,
    second: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

The extra effect of two features together, as a heatmap. The default is the strongest.

#### `Model.plot_corrections`

```python
def plot_corrections(
    feature: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

What the GLM inside an "iblm" model misses. The default is the feature it misses most.

#### `Model.plot_prediction`

```python
def plot_prediction(
    row: pl.DataFrame | dict[str, Any] | Any,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Why one row got its prediction, step by step from a typical row.

Works for models made of factors: "glm", "gam", "ebm" and "iblm". Pass one row, such as
`test.frame[0]`, or a dictionary of its values.

#### `Model.actual`

```python
def actual(frame: pl.DataFrame) -> pl.Series: ...
```

The target as numbers, with the class being predicted as 1.

#### `Model.save`

```python
def save(path: str | Path) -> Path: ...
```

Write the model to a single file that [`LoadModel`](#loadmodel) reads on any machine.

**Used inside the toolkit.** You should not need these members of `Model`.

#### `Model.from_artefact`

```python
@classmethod
def from_artefact(artefact: Artefact) -> Model: ...
```

A model from its saved result.

#### `Model.score`

```python
def score(frame: pl.DataFrame, per_unit: bool = False) -> tuple[pl.Series, list[str]]: ...
```

[`predict`](#modelpredict) for a table, without the cache. Returns the notes, not announcing them.

#### `Model.to_bytes`

```python
def to_bytes() -> bytes: ...
```

What [`save`](#modelsave) writes.

### `LoadModel`

Function · [`models/model.py`](../src/modelling_toolkit/models/model.py)

```python
def LoadModel(path: str | Path) -> Model: ...
```

Read a model written by `save`, such as one from [`FitModel`](#fitmodel) or [`MultiplyModels`](#multiplymodels).

### `CompareModels`

Function · [`evaluation/compare.py`](../src/modelling_toolkit/evaluation/compare.py)

```python
def CompareModels(
    train: Dataset,
    models: Sequence[str] | Mapping[str, Specification] = ("glm", "xgboost"),
    *,
    folds: int = 5,
    method: str = "auto",
    objective: str = "auto",
    tweedie_power: float = 1.5,
    monotone: Mapping[str, str] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> Comparison: ...
```

Compare models by cross-validation on the training set, or reload the results.

Every model is fitted on the same folds and judged by the deviance of the same objective, on
rows it was not fitted on. A model with no factors is always included. Each model is cached by
itself, so adding one only fits that one.

**Arguments**

- **`train`**: the training set from [`SplitData`](#splitdata). The test and holdout sets are not needed.
- **`models`**: engine names, or a dictionary of your own names, each with an engine or an
  `(engine, params)` pair, such as `{"deep": ("xgboost", {"max_depth": 8})}`.
  Add " + features" to an engine, as in "glm + features", to find features for it, and
  " + interactions" to find pairs of features that matter together, and " + spatial" to
  add a smooth effect of latitude and longitude. " + tails" corrects the ends of features
  and the largest losses. " + tuning" searches for better settings.
  Join engines with "then" or "and", as in "glm then xgboost" ([docs/combining.md](combining.md)).
  To see what a column adds, compare an engine with and without it:
  `{"all": "glm", "no region": ("glm", {"without": "Region"})}`.
- **`folds`**: how many times each model is fitted.
- **`method`**: "auto", "time", "group" or "random", as in [`SplitData`](#splitdata).
- **`objective`**: shared by all models. The default is inferred from the target.
- **`tweedie_power`**: the variance power of a tweedie objective.
- **`monotone`**: features that may only move predictions one way, such as `{"BonusMalus": "increasing"}`, in every model that uses them. A model's own `"monotone"` in its
  params replaces this, and `False` there leaves that model free.
- **`seed`**: the default is `settings.seed`.
- **`force`**: ignore the cache.

### `Comparison`

Class · [`evaluation/compare.py`](../src/modelling_toolkit/evaluation/compare.py) · From [`CompareModels`](#comparemodels), [`CompareSurvival`](#comparesurvival)

Predictions by several models for the same unseen rows, and ways to compare them.

`frame` has one row per scored row: `row` (its position in the training rows that have a
target), `fold`, `seen`, `group`, `actual`, `weight` and `expected: <model>` for
each model.

**Values it holds**

```python
frame: pl.DataFrame
specifications: dict[str, tuple[str, dict[str, Any]]]
models: list[str]
meta: dict[str, Any]
objective
```

**Members:** [`table`](#comparisontable) · [`best`](#comparisonbest) · [`fit`](#comparisonfit) · [`by_seen`](#comparisonby_seen) · [`by_fold`](#comparisonby_fold) · [`compare_folds`](#comparisoncompare_folds) · [`double_lift`](#comparisondouble_lift) · [`differences`](#comparisondifferences)

**Charts:** [`plot`](#comparisonplot) · [`plot_folds`](#comparisonplot_folds) · [`plot_double_lift`](#comparisonplot_double_lift) · [`plot_differences`](#comparisonplot_differences)

#### `Comparison.table`

```python
table: pl.DataFrame
```

One row per model, best first.

`explained` is the share of the no-factor model's deviance that is removed. `behind` is
how much less a model explains than the best one, with an approximate 95% range. The
range treats all rows of a customer as one observation.

#### `Comparison.best`

```python
best: str
```

The model with the lowest deviance, which may not be clearly better than the next.

#### `Comparison.fit`

```python
def fit(name: str | None = None, *, force: bool = False) -> Model: ...
```

Fit one of these models on all the training data. The default is the best.

It has the same settings, objective and seed as in the comparison.

#### `Comparison.by_seen`

```python
def by_seen() -> pl.DataFrame: ...
```

[`table`](#comparisontable) for customers in the training data, and for customers new to the model.

A model can do well on known customers by recognising them, which is no help in pricing
new ones. Folds by customer or at random have no known customers.

#### `Comparison.by_fold`

```python
def by_fold() -> pl.DataFrame: ...
```

[`table`](#comparisontable) for each fold. When folds go by time, later folds are later periods.

#### `Comparison.compare_folds`

```python
def compare_folds(
    first: str | None = None,
    second: str | None = None,
) -> pl.DataFrame: ...
```

How much more the first model explains than the second, in each fold and in all of them.

`gap` is a share of the no-factor model's deviance, with an approximate 95% range. The
default is the best two models. `period` is what each fold covers, if folds go by time.

#### `Comparison.double_lift`

```python
def double_lift(
    first: str | None = None,
    second: str | None = None,
    bins: int = 10,
) -> pl.DataFrame: ...
```

Actual rates where two models disagree, in bins of equal exposure.

Rows are sorted by the first model's prediction relative to the second's. The better model
is the one that stays closer to actual in the end bins. The default is the best two models.
`actual_low` and `actual_high` are an approximate 95% range for the actual rate,
which treats all rows of a customer as one observation.

#### `Comparison.differences`

```python
def differences(
    first: str | None = None,
    second: str | None = None,
    beyond: float = 0.1,
) -> pl.DataFrame: ...
```

How many rows get a different prediction from two models, and by how much.

`change` is the first model's prediction relative to the second's, so 0.1 is 10% higher.
No bin crosses `beyond` in either direction, so shares can be added up. The first and last
bins also hold anything further out. The default is the best two models.

#### `Comparison.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

Chart [`table`](#comparisontable): how much each model explains, and whether the best is clearly best.

`options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Comparison.plot_folds`

```python
def plot_folds(
    first: str | None = None,
    second: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Chart [`compare_folds`](#comparisoncompare_folds): whether one model wins in every fold, or only in some.

`options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Comparison.plot_double_lift`

```python
def plot_double_lift(
    first: str | None = None,
    second: str | None = None,
    bins: int = 10,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Chart [`double_lift`](#comparisondouble_lift). `options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Comparison.plot_differences`

```python
def plot_differences(
    first: str | None = None,
    second: str | None = None,
    beyond: float = 0.1,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Chart [`differences`](#comparisondifferences): how many rows would get a different prediction.

`options` are the same for every chart. See [docs/charts.md](charts.md).

### `list_engines`

Function · [`models/engines/__init__.py`](../src/modelling_toolkit/models/engines/__init__.py)

```python
def list_engines() -> pl.DataFrame: ...
```

Every engine, what it is good for, and how to install the ones that are not yet.

Any of them can be followed by " + features", " + interactions", " + spatial",
" + tails" or " + tuning".
Join several with "then", for each to correct the one before, or "and", to average them.

<!-- end -->

## Frequency times severity

`MultiplyModels` joins a model of how often claims happen with a model of what each one costs. Guide:
[One price from two models](preparing.md#one-price-from-two-models).

```python
from modelling_toolkit import FitModel, MultiplyModels

frequency = FitModel(train, "glm")  # the number of claims
severity = FitModel(claims_train, "glm")  # the cost of each claim
price = MultiplyModels(frequency, severity)
price.predict_parts(new_policies)
```

<!-- entry: MultiplyModels, PriceModel -->

### `MultiplyModels`

Function · [`models/multiply.py`](../src/modelling_toolkit/models/multiply.py)

```python
def MultiplyModels(frequency: Model, severity: Model) -> PriceModel: ...
```

Multiply a model of how often by a model of how much, and get one model of the cost.

[`EvaluateModel`](#evaluatemodel) then tests the price, with every chart. The test set needs the cost of every
policy, with 0 for those that had no claim:

```python
frequency = FitModel(train, "glm")  # the number of claims
severity = FitModel(claims_train, "glm")  # the cost of each claim
price = MultiplyModels(frequency, severity)
EvaluateModel(price, costs_test)
```

Split every table with [`SplitData(..., like=train)`](#splitdata). Otherwise the price is tested on some
claims that the severity model was fitted on.

**Arguments**

- **`frequency`**: a model of a number of claims, or of whether there was one.
- **`severity`**: a model of the cost, fitted only on rows with a claim. If its exposure is the
  number of claims, it gives the cost of each claim. With no exposure, it gives the cost
  of one row, such as one claim. If the frequency model has no exposure, this can have
  one of its own, such as the sum insured.

### `PriceModel`

Class · [`models/multiply.py`](../src/modelling_toolkit/models/multiply.py) · From [`MultiplyModels`](#multiplymodels)

A frequency model times a severity model. [`parts`](#pricemodelparts) has the two, with their own charts.

**Members:** [`parts`](#pricemodelparts) · [`predict`](#pricemodelpredict) · [`predict_parts`](#pricemodelpredict_parts)

**Charts:** [`plot_effect`](#pricemodelplot_effect)

**Inherited:** [`features`](#modelfeatures) · [`added_features`](#modeladded_features) · [`words`](#modelwords) · [`tuned`](#modeltuned) · [`monotone`](#modelmonotone) · [`metrics`](#modelmetrics) · [`interactions`](#modelinteractions) · [`plot`](#modelplot) · [`actual`](#modelactual) · [`save`](#modelsave)

#### `PriceModel.parts`

```python
parts: list[Model]
```

The frequency model and the severity model.

#### `PriceModel.predict`

```python
def predict(
    data: Dataset | pl.DataFrame | Any,
    *,
    per_unit: bool = False,
) -> pl.Series: ...
```

Expected cost for each row, or for each unit of its exposure with `per_unit`.

#### `PriceModel.predict_parts`

```python
def predict_parts(
    data: Dataset | pl.DataFrame | Any,
    *,
    per_unit: bool = False,
) -> pl.DataFrame: ...
```

The `frequency`, the `severity` and their product, `expected`, for each row.

#### `PriceModel.plot_effect`

```python
def plot_effect(
    feature: str,
    data: Dataset | pl.DataFrame | Any = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

What a feature does to the price, through both models. `data` is needed here.

**Not available:**

- `plot_importance`, `plot_interaction`, `plot_corrections`, `plot_prediction`, `plot_places`, `plot_tuning`, `place_effect`, `chance_above`: Not for a price. Use it on one of [`parts`](#pricemodelparts), the frequency or the severity model.
- `refit`: Not for a price. Refit the two models, and multiply them again.

**Used inside the toolkit.** You should not need these members of `PriceModel`.

#### `PriceModel.score`

```python
def score(frame: pl.DataFrame, per_unit: bool = False) -> tuple[pl.Series, list[str]]: ...
```

[`predict`](#pricemodelpredict) for a table. Returns the notes, not announcing them.

<!-- end -->

## Quantiles

A quantile is the amount that a given share of rows should be at or below, such as 90%. Guide: [Quantiles](quantiles.md).

```python
from modelling_toolkit import EvaluateModel, FitQuantiles

quantiles = FitQuantiles(train, [0.5, 0.9, 0.99])
quantiles.predict(new_claims)  # columns q50, q90 and q99
EvaluateModel(quantiles, test).coverage_by("Region")
```

<!-- entry: FitQuantiles, QuantileModel, QuantileEvaluation -->

### `FitQuantiles`

Function · [`models/quantiles.py`](../src/modelling_toolkit/models/quantiles.py)

```python
def FitQuantiles(
    train: Dataset,
    levels: float | Sequence[float] = (0.5, 0.75, 0.9, 0.95),
    *,
    engine: str = "xgboost",
    params: dict[str, Any] | None = None,
    monotone: Mapping[str, str] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> QuantileModel: ...
```

Fit a model for each quantile of an amount, or reload them if nothing has changed.

Check the result with [`EvaluateModel(quantiles, test)`](#evaluatemodel).

A quantile of a total does not grow in line with exposure, as a mean does. So if there is an
exposure column it is used as a feature, and predictions are for the row's own total.

**Arguments**

- **`train`**: the training set from [`SplitData`](#splitdata), usually with one row for each claim.
- **`levels`**: the quantiles, between 0 and 1. 0.9 is the amount that 90% of claims fall below.
- **`engine`**: "xgboost", "kumo" or "tabicl". "kumo" is often better when the features tell a lot
  about the amount ([docs/quantiles.md](quantiles.md)).
- **`params`**: the engine's settings, over the defaults. For XGBoost, `{"fits": 1}` is about 5
  times faster. It can also choose columns, with `only` or `without` as in
  [`FitModel`](#fitmodel).
- **`monotone`**: features that may only move every quantile one way, as in [`FitModel`](#fitmodel). Only for
  XGBoost.
- **`seed`**: the default is `settings.seed`.
- **`force`**: ignore the cache.

### `QuantileModel`

Class · [`models/quantiles.py`](../src/modelling_toolkit/models/quantiles.py) · From [`FitQuantiles`](#fitquantiles)

Fitted quantiles. `terms` has the importance of each feature to each quantile.

**Members:** [`levels`](#quantilemodellevels) · [`predict`](#quantilemodelpredict)

**Inherited:** [`features`](#modelfeatures) · [`added_features`](#modeladded_features) · [`words`](#modelwords) · [`parts`](#modelparts) · [`tuned`](#modeltuned) · [`monotone`](#modelmonotone) · [`plot_tuning`](#modelplot_tuning) · [`metrics`](#modelmetrics) · [`interactions`](#modelinteractions) · [`refit`](#modelrefit) · [`predict_parts`](#modelpredict_parts) · [`chance_above`](#modelchance_above) · [`place_effect`](#modelplace_effect) · [`plot_places`](#modelplot_places) · [`plot`](#modelplot) · [`plot_importance`](#modelplot_importance) · [`plot_effect`](#modelplot_effect) · [`plot_interaction`](#modelplot_interaction) · [`plot_corrections`](#modelplot_corrections) · [`plot_prediction`](#modelplot_prediction) · [`actual`](#modelactual) · [`save`](#modelsave)

#### `QuantileModel.levels`

```python
levels: dict[str, float]
```

The name of each column of predictions, such as "q90", and its level.

#### `QuantileModel.predict`

```python
def predict(data: Dataset | pl.DataFrame | Any) -> pl.DataFrame: ...
```

One column for each quantile and one row for each row of a Dataset or raw frame.

They never cross: a higher quantile is never below a lower one.

**Used inside the toolkit.** You should not need these members of `QuantileModel`.

#### `QuantileModel.score`

```python
def score(frame: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]: ...
```

[`predict`](#quantilemodelpredict) for a table. Returns the notes, not announcing them.

### `QuantileEvaluation`

Class · [`evaluation/coverage.py`](../src/modelling_toolkit/evaluation/coverage.py) · From [`EvaluateModel`](#evaluatemodel)

Actual amounts beside the predicted quantiles.

`frame` holds the data plus `actual` and a column for each quantile.
`table` has a row for each quantile: `share_below` is the share of actual amounts at or
below it, with a 95% range, and should be close to `level`. It is rightly higher where many
amounts equal the quantile, as when most are zero: `share_equal` is how many do. `explained`
is the share of the pinball loss removed, compared with one quantile for every row.

**Values it holds**

```python
model: QuantileModel
name: str
frame: pl.DataFrame
table: pl.DataFrame
```

**Members:** [`coverage_by`](#quantileevaluationcoverage_by) · [`coverage_ranges`](#quantileevaluationcoverage_ranges)

**Charts:** [`plot`](#quantileevaluationplot) · [`plot_coverage_by`](#quantileevaluationplot_coverage_by)

#### `QuantileEvaluation.coverage_by`

```python
def coverage_by(column: str, bins: int = 10) -> pl.DataFrame: ...
```

The share of actual amounts at or below each quantile, by the values of any column.

Numeric columns with many values are cut into bins with similar numbers of rows. A share
well below its level means that the quantile is too low for those rows.

#### `QuantileEvaluation.coverage_ranges`

```python
def coverage_ranges(column: str, bins: int = 10) -> pl.DataFrame: ...
```

[`coverage_by`](#quantileevaluationcoverage_by) with a row for each quantile and group, and a 95% range for each.

#### `QuantileEvaluation.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

Whether each quantile holds: how far the share of rows below it is from its level.

#### `QuantileEvaluation.plot_coverage_by`

```python
def plot_coverage_by(
    column: str,
    bins: int = 10,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Whether quantiles hold in each group: [`coverage_ranges`](#quantileevaluationcoverage_ranges), a panel for each quantile.

<!-- end -->

### How quantiles are fitted

<!-- docstring: models/quantiles.py -->

FitQuantiles: predict chosen quantiles of an amount, such as the 90th percentile of a claim.

By default, each quantile has its own XGBoost model of the pinball loss, which averages several fits
as usual. With "kumo" or "tabicl", one pretrained network gives them all.

Amounts are fitted as logs: a quantile of the logs is the log of the quantile, so nothing needs
correcting afterwards, and a few very large claims cannot dominate the fit.

<!-- end -->

## Testing models

`EvaluateModel` compares actual with expected on rows that the model has not seen. Guide: [Testing](testing.md).

```python
from modelling_toolkit import EvaluateModel

results = EvaluateModel(model, test)
results.metrics
results.ae_by("DrivAge")
results.plot_ae("DrivAge").save("age.png")
```

<!-- entry: EvaluateModel, Evaluation, Drift -->

### `EvaluateModel`

Function · [`evaluation/evaluate.py`](../src/modelling_toolkit/evaluation/evaluate.py)

```python
def EvaluateModel(
    model: Model,
    data: Dataset,
    *,
    final: bool = False,
) -> Evaluation | QuantileEvaluation: ...
```

Measure a model on a dataset, normally the test set.

**Arguments**

- **`model`**: the result of [`FitModel`](#fitmodel) or [`FitQuantiles`](#fitquantiles).
- **`data`**: the test set.
- **`final`**: confirm that you mean to use the holdout set. Each use is recorded, because a
  holdout that helps to choose a model no longer gives an unbiased answer.

### `Evaluation`

Class · [`evaluation/evaluate.py`](../src/modelling_toolkit/evaluation/evaluate.py) · From [`EvaluateModel`](#evaluatemodel)

Actual and expected values with ways to compare them.

`frame` holds the data plus `actual`, `expected` (both totals) and `weight`.

**Values it holds**

```python
model: Model
name: str
frame: pl.DataFrame
metrics: dict[str, float | None]
```

**Members:** [`overall`](#evaluationoverall) · [`check_drift`](#evaluationcheck_drift) · [`ae_by`](#evaluationae_by) · [`ae_by_feature`](#evaluationae_by_feature) · [`lift`](#evaluationlift) · [`ae_by_tail`](#evaluationae_by_tail) · [`ae_by_place`](#evaluationae_by_place) · [`save_record`](#evaluationsave_record)

**Charts:** [`plot`](#evaluationplot) · [`plot_ae_by_feature`](#evaluationplot_ae_by_feature) · [`plot_ae`](#evaluationplot_ae) · [`plot_ae_pair`](#evaluationplot_ae_pair) · [`plot_tails`](#evaluationplot_tails) · [`plot_tail_corrections`](#evaluationplot_tail_corrections) · [`plot_places`](#evaluationplot_places) · [`plot_over_time`](#evaluationplot_over_time) · [`plot_lift`](#evaluationplot_lift) · [`plot_calibration`](#evaluationplot_calibration) · [`plot_gini`](#evaluationplot_gini) · [`plot_residuals`](#evaluationplot_residuals)

#### `Evaluation.overall`

```python
def overall() -> dict[str, Any]: ...
```

Actual vs expected for all rows together, with 95% ranges for A/E and the difference.

#### `Evaluation.check_drift`

```python
def check_drift(earlier: Evaluation, bins: int = 10) -> Drift: ...
```

Whether the model still works on this newer data, and whether to keep, rescale or refit.

For example, [`EvaluateModel(build.model, new_period).check_drift(build.results)`](#evaluatemodel).

**Arguments**

- **`earlier`**: results of the same model on data it was not fitted on, such as the test set.
- **`bins`**: how many bands to cut each number into.

#### `Evaluation.ae_by`

```python
def ae_by(column: str, bins: int = 10) -> pl.DataFrame: ...
```

Actual vs expected by the values of any column, whether or not the model used it.

Numeric columns with many values are cut into bins of equal exposure, and dates are
grouped by month, quarter or year. `ae_low` and `ae_high` are a 95% range for A/E: what
the true ratio could be, given how much results vary by chance.

#### `Evaluation.ae_by_feature`

```python
def ae_by_feature(bins: int = 10) -> pl.DataFrame: ...
```

[`ae_by`](#evaluationae_by) for every feature of the model in one table, with their names in `feature`.

`stands_out` marks a group that is further from what was expected than chance would
explain, given how many groups there are.

#### `Evaluation.lift`

```python
def lift(bins: int = 10) -> pl.DataFrame: ...
```

Actual and expected rates in bins of equal exposure, from lowest to highest prediction.

Rising actual rates show that the model ranks well. Actual close to expected in every
bin shows that it is calibrated. `lift` is the actual rate over the average, and
`ae_low` to `ae_high` is a 95% range for A/E.

#### `Evaluation.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

Chart which features fit worst, as [`plot_ae_by_feature`](#evaluationplot_ae_by_feature) does.

#### `Evaluation.plot_ae_by_feature`

```python
def plot_ae_by_feature(
    columns: Sequence[str] | None = None,
    bins: int = 10,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Rank features by how far actual is from expected, beside what chance would give.

Start here, then look at the worst ones with [`plot_ae`](#evaluationplot_ae). `columns` defaults to the
features of the model. Name others to see whether it should have used them. `options`
are the same for every chart. See [docs/charts.md](charts.md).

#### `Evaluation.plot_ae`

```python
def plot_ae(column: str, bins: int = 10, **options: Unpack[ChartOptions]) -> Chart: ...
```

Chart [`ae_by`](#evaluationae_by), with exposure.

Numbers and dates go from left to right. Groups have a row each, largest first. `options`
are the same for every chart. See [docs/charts.md](charts.md).

#### `Evaluation.plot_ae_pair`

```python
def plot_ae_pair(
    first: str,
    second: str,
    bins: int = 6,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Actual vs expected for each pair of values of two columns, to find pairs that fit worst.

`first` goes along the bottom and `second` down the side. `options` are the same for
every chart. See [docs/charts.md](charts.md).

#### `Evaluation.ae_by_tail`

```python
def ae_by_tail(
    column: str | None = None,
    by: str | None = None,
    share: float = 0.05,
) -> pl.DataFrame: ...
```

Actual vs expected at both ends of every number, where models are most often wrong.

Bins of equal exposure can hide this, because the few largest sums insured share one with
many ordinary ones. The model's own lowest and highest predictions are listed as well.

**Arguments**

- **`column`**: only this one. The default is every number that the model uses.
- **`by`**: a second column, to divide the tails of `column` into its groups.
- **`share`**: how much of the exposure to take, at most, at each end.

#### `Evaluation.plot_tails`

```python
def plot_tails(
    column: str | None = None,
    by: str | None = None,
    *,
    before: Evaluation | None = None,
    share: float = 0.05,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Chart [`ae_by_tail`](#evaluationae_by_tail). `options` are the same for every chart. See [docs/charts.md](charts.md).

Pass the results of another model as `before`, on the same data, to see what changed, such
as a model without " + tails".

#### `Evaluation.plot_tail_corrections`

```python
def plot_tail_corrections(**options: Unpack[ChartOptions]) -> Chart: ...
```

What " + tails" did to each segment, against what these results needed.

A segment on the line got the correction it needed. One at the level of "none" needed no
correction. `options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Evaluation.ae_by_place`

```python
def ae_by_place(
    by: str | None = None,
    *,
    areas: Any = None,
    parts: int | None = None,
    columns: Sequence[str] | None = None,
) -> pl.DataFrame: ...
```

Actual vs expected across the map, whether or not the model used location.

A single place rarely has enough claims to judge. By default, the map is therefore
cut into parts of neighbouring places, with equal exposure and enough data in each.

**Arguments**

- **`by`**: a column, such as "region", to have one row for each of its values instead. With
  `areas`, it is their property that names each one.
- **`areas`**: shapes to have one row for each of: the path of a GeoJSON file, its contents, or
  a geopandas table.
- **`parts`**: how many parts to cut the map into. The default suits the data, up to 40.
- **`columns`**: the latitude and longitude, if they are not found by name.

#### `Evaluation.plot_places`

```python
def plot_places(
    by: str | None = None,
    *,
    areas: Any = None,
    parts: int | None = None,
    columns: Sequence[str] | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Chart [`ae_by_place`](#evaluationae_by_place) as a map, to see whether location is still missing from the model.

Places are pale where chance alone could explain the gap. `options` are the same for every
chart. See [docs/charts.md](charts.md).

#### `Evaluation.plot_over_time`

```python
def plot_over_time(
    every: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Actual vs expected by period, to see whether the model is still right.

**Arguments**

- **`every`**: "1d", "1w", "1mo", "1q" or "1y". The default suits the length of the data.
- **`options`**: the same for every chart. See [docs/charts.md](charts.md).

#### `Evaluation.plot_lift`

```python
def plot_lift(bins: int = 10, **options: Unpack[ChartOptions]) -> Chart: ...
```

Chart [`lift`](#evaluationlift). `options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Evaluation.plot_calibration`

```python
def plot_calibration(**options: Unpack[ChartOptions]) -> Chart: ...
```

Actual against predicted at every level, with the spread of predictions below.

The curve is the best fit that never falls, so it does not depend on a choice of bins. The
shaded band is where it would be 95% of the time if the model were right. `options` are
the same for every chart. See [docs/charts.md](charts.md).

#### `Evaluation.plot_gini`

```python
def plot_gini(**options: Unpack[ChartOptions]) -> Chart: ...
```

The Lorenz curve: how much of the target falls on the exposure predicted to be riskiest.

`options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Evaluation.plot_residuals`

```python
def plot_residuals(**options: Unpack[ChartOptions]) -> Chart: ...
```

Check the distribution that the model assumes, such as Poisson or gamma.

Each result is placed on the scale of a standard normal, by how unusual the model finds it.
If the distribution is right, the points follow the line. A model whose distribution
" + tails" corrected has a panel for before and one for after. `options` are the same for
every chart. See [docs/charts.md](charts.md).

#### `Evaluation.save_record`

```python
def save_record(path: str | Path) -> Path: ...
```

Write a record of the data, the model and these results, for you to complete.

It is a Markdown file with headings for what only you can say, such as the purpose, the
limits and who checked it. An existing file is never replaced.

### `Drift`

Class · [`evaluation/drift.py`](../src/modelling_toolkit/evaluation/drift.py) · From [`Evaluation.check_drift`](#evaluationcheck_drift)

What has changed since an earlier test. `advice` is "keep", "rescale" or "refit".

**Attributes**

- **`level`**: actual against expected in the new period, with a 95% range, and before.
- **`spread`**: how large differences between rows are, as a share of those predicted, in each
  period. Below 1, the best rows are worse than predicted and the worst are better.
- **`groups`**: each feature, the band that moved furthest compared with the rest, and `chance`,
  how often chance alone would move the feature this much. It allows for how many
  there are.

**Values it holds**

```python
advice: str
level: dict[str, Any]
spread: dict[str, Any]
groups: pl.DataFrame
text: str
```

<!-- end -->

### How ranges for actual totals are found

<!-- docstring: evaluation/ranges.py -->

What chance alone can do: ranges for actual totals, and simulated totals.

Every total is treated as a Poisson number of equal amounts, whose size is the variance divided by
the mean. That is exact for claim counts. For amounts it matches the mean and the variance, never
goes below zero, and still gives an upper limit for a group with no claims.

<!-- end -->

### How a new period is checked

<!-- docstring: evaluation/drift.py -->

[`Evaluation.check_drift`](#evaluationcheck_drift): whether a model still works on a new period, and what to do if not.

Three questions, from the cheapest to correct to the most expensive: is the level right, are
differences between rows still as large as predicted, and has any group moved
differently from the others?

<!-- end -->

## How each engine works

An engine is a type of model. [`list_engines`](#list_engines) says which are installed. These are the docstrings of each
one, and of what can be added to it. How to choose between them is in [Models](models.md#which-engine).

### Targets

[`FitModel`](#fitmodel) infers the distribution of the target from its values, unless you pass `objective=`:

<!-- docstring: models/objectives.py:infer_objective -->

Choose an objective from the target's values. Returns its name and the reason.

Raises an error when the values could equally be class codes, ratings or counts, because a
wrong guess would give a plausible model of the wrong thing.

<!-- end -->

### Features as inputs

<!-- docstring: models/encoding.py -->

Turn a table into aligned model inputs.

Everything here is learned from training data and stored as plain JSON. New data is matched to it,
so it may have columns missing, in another order or of another type, and categories never seen.

<!-- end -->

### Engine: glm

<!-- docstring: models/engines/glm.py -->

Generalised linear models, fitted with glum.

Numeric features enter as piecewise-linear curves through a few quantile knots, flat beyond the
outer ones. This fits a curve over age, for example, without bands made by hand. It does not
continue a slope beyond the data.

A light ridge penalty pulls effects towards none when there is little data, which actuaries call
credibility. It equals a normal prior on every effect, with standard deviation `prior_sd` on the
link scale. Levels with little data move towards the average, and those with much data hardly
change.

Two-way interactions are fitted together with the main effects, as surfaces through the same knots.
See `interactions.py` for how they are found.

<!-- end -->

### Engine: gam

<!-- docstring: models/engines/gam.py -->

Generalised additive models: a GLM where the data decides how much each curve bends, and how far
each level is trusted.

Each number gets a cubic spline, and each category an effect for every level. Penalties limit these
effects: one on how much a curve bends, one on its slope, and one on how far levels spread. Their
strengths are estimated by restricted maximum likelihood (REML), so nothing is chosen by hand or by
cross-validation. A curve that the data does not support becomes a straight line, and then flat.

For categories, this is credibility in the sense of Bühlmann and Straub: thin levels move towards
the average, by an amount that depends on how much the levels truly differ.

The penalties are normal priors, so the fit also gives a standard error for every effect.

<!-- end -->

### Engine: xgboost

<!-- docstring: models/engines/xgb.py -->

Gradient boosted trees, fitted with XGBoost.

The number of trees comes from early stopping on part of the training data, and several such fits
are averaged (see `boosting.py`). Missing values and categories are handled natively, without
imputation.

<!-- end -->

### Engine: lightgbm

<!-- docstring: models/engines/lgbm.py -->

Gradient boosted trees, fitted with LightGBM.

It works like the XGBoost engine, but grows each tree at its most useful leaf rather than level by
level, and groups categories by their effect.

<!-- end -->

### Engine: catboost

<!-- docstring: models/engines/cat.py -->

Gradient boosted trees, fitted with CatBoost.

Its strength is categories with many levels. It replaces each level with averages of the target,
computed so that a row never sees its own result.

<!-- end -->

### What the boosting engines share

<!-- docstring: models/boosting.py -->

What the boosting engines share, so that a comparison is between libraries and not settings.

Each model is an average of several fits. A single fit depends on which rows decide when to stop and
which are sampled for each tree, and averaging removes much of that chance variation.

<!-- end -->

### Engine: ebm

<!-- docstring: models/engines/ebm.py -->

Explainable boosting machine, fitted with InterpretML.

It is an additive model like a GLM: one curve for each feature, plus the pairs of features that
interact most. The curves are found by boosting, so nothing has to be banded or chosen by hand, and
the prediction is still a product of factors that can be read, plotted and filed.

<!-- end -->

### Engine: iblm

<!-- docstring: models/engines/iblm.py -->

A GLM corrected by XGBoost, and the relativities that result.

This is the interpretable boosted linear model (IBLM) of Gawlowski and Wang (2025). Trees start from
the GLM's linear predictor and learn what it misses. SHAP values then divide the trees' correction
to each prediction among the features, so each relativity can be read before and after it.

<!-- end -->

### Engines: neural_network and tabm

<!-- docstring: models/engines/networks.py -->

Neural networks, fitted with PyTorch on the same deviance that ranks every other model.

`neural_network` is a plain feed-forward network. `tabm` is TabM (Gorishniy et al., ICLR 2025):
16 networks that share most of their weights, trained together and averaged.

Both see numbers as piecewise-linear curves through quantiles, flat beyond the training range, and
categories as one column for each level. Training stops when held-out rows stop improving.

A feature that is held to one direction (`monotone`) does not go into the network. Instead, the
network says how far the prediction moves over each of a few stretches of that feature, as numbers
that cannot be negative. The direction then holds by construction, and the size of each step can
still depend on every other feature that is not held.

<!-- end -->

### Engine: kumo

<!-- docstring: models/engines/kumo.py -->

NVIDIA Kumo Tabular, a network trained once on millions of invented tables.

How it is used is in `models/pretrained.py`. The small one has weights of about 110 MB.

<!-- end -->

### Engine: tabicl

<!-- docstring: models/engines/tabicl.py -->

TabICLv2, a network trained once on millions of invented tables, from Inria.

How it is used is in `models/pretrained.py`. The weights are about 110 MB.

<!-- end -->

### Engine: tabfm

<!-- docstring: models/engines/tabfm.py -->

TabFM, a network trained once on millions of invented tables, from Google.

How it is used is in `models/pretrained.py`. The weights are about 6.6 GB, and may not be used
commercially, so nothing is downloaded until the user accepts their licence.

<!-- end -->

### What the pretrained engines share

<!-- docstring: models/pretrained.py -->

What the pretrained networks share: `kumo`, `tabicl` and `tabfm`.

Each was trained once, on millions of invented tables. Nothing is fitted to your data. The network
keeps a sample of training rows, and reads them beside each new row to predict it, much as a
language model uses examples in its prompt. The network's own numbers are downloaded once from
Hugging Face.

They cannot take a weight or an exposure for each row, and have no claims distribution. The choice
of rows allows for both instead:

- Rows are drawn in proportion to their exposure.
- For counts and costs that are mostly zero, one group of rows is drawn in proportion to exposure
  and another in proportion to claims, and the network says which group a new row looks more like.
  Those odds are the claim rate relative to the average. This also fills the sample with claims.
- For a rare yes or no, up to half of the rows have the rare answer. The odds are then put right.

<!-- end -->

### Engine: bayesian_network

<!-- docstring: models/engines/bayes.py -->

A Bayesian network that predicts the target.

Every column becomes a few levels, and the network is a set of tables: how common each level of a
feature is, given the target and at most a couple of other features. Bayes' rule turns these into
the chance of each target level for a new row.

By default each feature may depend on one other, and the best such tree is found from the data
(Friedman, Geiger and Goldszmidt, 1997). `edges` uses a network of your own instead.

<!-- end -->

### Engine: mean

<!-- docstring: models/engines/mean.py -->

The no-factor model, which gives everyone the average. Any useful model must beat it.

<!-- end -->

### Joining engines with then and and

Guide: [Combining models](combining.md).

<!-- docstring: models/combined.py -->

Several engines joined into one: "glm then xgboost" to correct a model, "glm and xgboost" to
average.

A combination is an [`Engine`](#engine), so the rest of the toolkit treats it as any other.

- **then:** each model is fitted to what the ones before it miss. For counts and amounts that is
  actual / expected, with weights that make its gradients those of a fit that starts from their
  prediction. `limit` holds the final prediction close to the first model's.
- **and:** the prediction is a weighted average. The weights are learned on rows that the models
  were not fitted on, and are equal unless others are clearly better.

`find_engine` sends any name with "then" or "and" in it to `read`.

<!-- end -->

### Limits on a correction

<!-- docstring: models/limits.py -->

How far a chain such as "glm then xgboost" may move from its first model.

A limit is a pair of ends, or a function of the correction ratio. A function is measured at many
ratios when it is given, and only those numbers are kept. So a saved model holds no code, and a
function that does the same thing finds the same cached results.

<!-- end -->

### Adding features

`+ features`, as in `"glm + features"`. Guide: [Features](features.md).

<!-- docstring: models/feature_search.py -->

Find features that add to what an engine already gets from the columns.

1. The engine is fitted without them, and predicts rows it has not seen.
2. Each candidate is tested alone: do the errors that are left rise or fall with it? A correction
   for it is learned on nine tenths of the rows and scored on the other tenth, ten times.
3. Those that help beyond chance are kept, largest gain first: one for each pair of columns, and no
   near copies.

Everything uses training rows only, and is repeated inside every fold of [`CompareModels`](#comparemodels).

<!-- end -->

The features themselves:

<!-- docstring: models/features.py -->

Features made from the columns of the data, such as `income / debt`.

A feature is written as its name, so the ones that `feature_search.py` picks can be read, pasted
and edited. What it learns, such as the average of each group, comes from the rows the model is
fitted on and is saved with the model as JSON. Raw data is then scored in the same way.

<!-- end -->

Words in free text:

<!-- docstring: models/words.py -->

What each word of free text says about the target, for features such as `words of notes`.

A penalised regression gives every common word an effect, and the feature is their sum for the words
that a row has. Rare words are left out, so names and numbers of single people are not saved.

<!-- end -->

### Adding interactions

`+ interactions`. Guide: [Interactions](interactions.md).

<!-- docstring: models/interactions.py -->

Two-way interactions: finding pairs, checking them on other rows, and their effects.

The search starts from a model without interactions. Each pair of features divides the rows into a
grid, and what the model gets wrong in each cell, beyond what the two features explain separately,
is learned on some rows and scored on others. Pairs that would not reduce the deviance there are
dropped. The strongest is added, and the rest are scored again on what is left, so that two pairs
with the same information are not both added.

Any engine can use this. `WithInteractions` adds a kept pair to an engine's predictions as a
correction. The GLM fits its pairs together with its main effects instead.

<!-- end -->

### Adding location

`+ spatial`. Guide: [Location](spatial.md).

<!-- docstring: models/spatial.py -->

What `+ spatial` does: a smooth surface over a map, as a correction to any engine.

The engine is fitted without the coordinates and predicts rows it has not seen. The surface explains
what is left at each place, on the scale of the link. For counts and amounts, it is therefore a
multiplier for each location. If no surface helps, the engine gets the coordinates back.

There are two kinds. A thin plate spline is the smoothest surface that follows the data. Kriging,
here with an exponential covariance, treats places as alike up to a certain distance. Both are a
penalised regression on the distances to a few hundred places, called knots. The kind, and how
smooth it is, are chosen by predicting whole places that were left out.

<!-- end -->

### Adding tail corrections

`+ tails`. Guide: [Tails](tails.md).

<!-- docstring: models/tails.py -->

What `+ tails` does: corrections where data is thin and the largest losses are, for any engine.

An engine learns mostly from typical rows, so its errors are largest at the extremes. There are
three kinds of correction.

**The ends of a feature**, such as the largest sums insured. The engine predicts rows it was not
fitted on. At each end of each number, what is left is learned as a spline or, where there is less
data, as one factor for the whole tail. Neither assumes a distribution. Both start from nothing, so
prices do not jump, and are flat past the last point. Where groups behave differently at that end,
each can have its own correction, pulled towards the others if it has little data (credibility).

**The largest losses.** A few of them decide the average of whichever group they fell in. The engine
is fitted to losses capped at an amount, and the rest is added back as a loading. How often a loss
goes past the cap may differ by group. How far past it goes is taken to be the same for all, because
there are too few to say.

**The distribution.** `models/distribution.py` corrects how likely extreme results are, which does
not change what is expected.

The other corrections are effects on the scale of the link, so for counts and amounts they are
multipliers.

<!-- end -->

The correction to the distribution:

<!-- docstring: models/distribution.py -->

The distribution of results around a prediction, and a correction that assumes no shape.

An objective such as Poisson says how far results stray from what is expected. Real results often
stray further, most of all in the tails, because some policies are far worse than their features
show. Others stray less, so that very low results are rarer than the objective gives.

The correction has two parts, each kept only if it suits rows left out clearly better.

**The middle.** Averages can be wrong where the least or the most is expected. For counts, that is
often because claims do not grow in proportion to exposure. If this is not corrected first, it looks
like extra spread. So the average that results are spread around may move, along a line with a few
bends. The model's predictions do not move.

**The spread.** Each row has a hidden multiplier of its own. How multipliers are spread is learned
from the data as a list of points with a share each, so no shape is assumed for it (Laird, 1978).
They average 1. If the target can be negative, they are amounts to add, and average 0.

Multipliers can only spread results out. So they go around a narrower version of the objective, if
that suits the data better: a smaller dispersion or, for counts, a binomial.

<!-- end -->

### Adding tuning

`+ tuning`. Guide: [Tuning](tuning.md).

<!-- docstring: models/tuning.py -->

What `+ tuning` does: a short search for better settings, for any engine.

1. Optuna proposes settings, learning from the trials so far. Each trial is scored by
   cross-validation on the training rows, with one fit where the engine would average several.
2. The best trial is compared with the defaults on new folds, with every fit. The defaults are kept
   unless it beats them by more than chance, because the best of many trials is partly luck.

An engine lists what to search in `tunable`. The search is repeated inside every fold of
[`CompareModels`](#comparemodels), so a comparison allows for the chance of choosing poor settings.

<!-- end -->

### Keeping effects in one direction

The `monotone=` option. Guide: [One-way effects](monotone.md).

<!-- docstring: models/monotone.py -->

Hold features to one direction, so that raising one never lowers, or never raises, a prediction.

`{"BonusMalus": "increasing"}` says that a higher bonus-malus may not lower the prediction of any
row, whatever its other features. Each engine keeps this in the best way it has:

- The GLM and GAM solve for the best curves that keep the direction.
- Boosting refuses any split that would break it. EBM's curves are corrected once they are fitted.
- Networks add up steps that cannot be negative.
- Any other engine is corrected when it predicts. See `projection.py`.

What is added to an engine with `+` keeps it too. `check` then tests the finished model.

<!-- end -->

For engines that cannot keep a direction themselves:

<!-- docstring: models/projection.py -->

Directions for any engine that cannot keep them itself, as a correction when it predicts.

For each row, the engine predicts with the held feature moved to a few points of its range. The
closest values that keep the direction are found by isotonic regression, and the row's prediction is
read between the two points around its own value. With two or three held features, the points form a
grid, and every line of it is corrected in turn.

The direction then holds exactly, for every row and between the points as well, whatever the engine
is. The price is time: each row is predicted once for every point.

<!-- end -->

### How effects are measured

<!-- docstring: models/effects.py -->

What each feature does to a model's predictions, as tables for `plots.py`.

Models made of factors, such as a GLM, hold their own effects, which are read here from their saved
state. For any other engine, accumulated local effects are worked out from its predictions.

Effects are multipliers of the prediction, or of the odds for a yes or no. They are amounts to add,
in units of the target, if the target can be negative.

<!-- end -->

## Transforms and links

`FitTransform` puts values on another scale and brings them back. `CompareLinks` compares the scales on which a GLM can
add up its effects. Guide: [Transforms and links](transforms.md), which lists
[every transform](transforms.md#which-transform).

```python
from modelling_toolkit import CompareLinks, FitTransform

transform = FitTransform(train, "Cost")
z = transform(train.frame["Cost"])
transform.back(z)

links = CompareLinks(train)
links.plot()
```

<!-- entry: FitTransform, Transform, CompareLinks, LinkComparison -->

### `FitTransform`

Function · [`transforms/fit.py`](../src/modelling_toolkit/transforms/fit.py)

```python
def FitTransform(
    source: Any,
    column: str | None = None,
    way: str = "auto",
) -> Transform: ...
```

Learn a transform from values, such as one that makes them close to normal.

Call the result to transform, and use `back` to return:

```python
transform = FitTransform(train, "SumInsured")
z = transform(train.frame["SumInsured"])
amounts = transform.back(z)
```

**Arguments**

- **`source`**: the training set, with `column`, or the values themselves.
- **`column`**: the column to transform.
- **`way`**: "log", "root", "arcsinh", "box-cox", "yeo-johnson" or "logit", which are smooth
  curves. "uniform" gives the share of values below, and "normal" turns that share into a
  normal score. "none" changes nothing. By default, the simplest curve that comes about
  as close to normal as any.

### `Transform`

Class · [`transforms/fit.py`](../src/modelling_toolkit/transforms/fit.py) · From [`FitTransform`](#fittransform)

A transform that has been learned from data, and can be reversed.

* `transform(values)` changes values to the new scale, and `transform.back(values)` returns
  them
* [`back_mean(predicted, residuals)`](#transformback_mean): the average on the original scale, which is not
  [`back`](#transformback) of an average
* [`ways`](#transformways): how close to normal each transform gets. `miss` is the typical distance from a
  normal distribution, in standard deviations
* [`plot()`](#transformplot) shows what the transform does, and [`plot_ways()`](#transformplot_ways) compares it with the others

Beyond the values it learned from, "uniform" and "normal" stay at their ends.

**Values it holds**

```python
name: str
origin: str
way: str
```

**Members:** [`__call__`](#transform__call__) · [`back`](#transformback) · [`back_mean`](#transformback_mean) · [`learned`](#transformlearned) · [`ways`](#transformways) · [`compare_to_normal`](#transformcompare_to_normal) · [`describe`](#transformdescribe)

**Charts:** [`plot`](#transformplot) · [`plot_ways`](#transformplot_ways)

#### `Transform.__call__`

```python
def __call__(values: Any) -> Any: ...
```

Values on the new scale, in the same form as given (such as an array).

A value that the transform cannot take becomes missing.

#### `Transform.back`

```python
def back(values: Any) -> Any: ...
```

Values on the original scale.

#### `Transform.back_mean`

```python
def back_mean(predicted: Any, residuals: Any) -> Any: ...
```

The average on the original scale, from averages on the new one.

A model of log(cost) predicts the average log, and the exponential of that is nearer to the
median cost. This adds each residual to the prediction, changes the results back, and then
takes the average (Duan's smearing). It assumes that the spread of residuals is the same for
everyone. If it is not, a model with a log link has no such problem.

A power below 0 can only change back values under a maximum, so an average there can be
infinite. If so, this stops with an error. A message tells you if one residual makes up most
of an average.

**Arguments**

- **`predicted`**: averages on the new scale.
- **`residuals`**: actual less predicted on the new scale, from rows the model has not seen.

#### `Transform.learned`

```python
learned: dict[str, Any]
```

What the transform learned, such as the power.

#### `Transform.ways`

```python
ways: pl.DataFrame
```

Every smooth transform that can take these values, closest to normal first.

#### `Transform.compare_to_normal`

```python
def compare_to_normal(
    ways: Iterable[str] | None = None,
    points: int = 99,
) -> pl.DataFrame: ...
```

How far each transform is from normal along its range, for a chart.

`normal` is where a value would be if the transform was perfect, and `gap` is how much
further along it is, both in standard deviations. `low` to `high` holds 95% of gaps if
the transformed values are normal.

#### `Transform.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

What the transform does: the values before and after, and the curve between them.

#### `Transform.plot_ways`

```python
def plot_ways(**options: Unpack[ChartOptions]) -> Chart: ...
```

Which transform comes closest to normal, and where each one misses.

#### `Transform.describe`

```python
def describe() -> str: ...
```

The transform in a few words, such as "box-cox, power 0.25 (0.21 to 0.29)".

### `CompareLinks`

Function · [`models/link_search.py`](../src/modelling_toolkit/models/link_search.py)

```python
def CompareLinks(
    train: Dataset,
    links: Sequence[str | float] | None = None,
    *,
    objective: str = "auto",
    tweedie_power: float = 1.5,
    params: dict[str, Any] | None = None,
) -> LinkComparison: ...
```

Fit the same GLM with several links, and see which one the data prefers.

The link is the scale on which effects add up. With "log" they multiply, and with "identity"
they add. Powers of the mean give scales between and beyond the two, as Box-Cox powers do for a
transform.

**Arguments**

- **`train`**: the training set from [`SplitData`](#splitdata).
- **`links`**: the default is seven powers from -0.5 to "identity", or "logit", "probit" and
  "cloglog" for a yes or no.
- **`objective, tweedie_power, params`**: as in [`FitModel`](#fitmodel).

### `LinkComparison`

Class · [`models/link_search.py`](../src/modelling_toolkit/models/link_search.py) · From [`CompareLinks`](#comparelinks)

How well each link fits, on the rows that the models were fitted to.

* `table`: `behind` is how much worse each link fits than the best, in units of chance: a
  gap under about 4 is not clear. `explained` is the share of deviance removed
* `best_power`, `low` and `high`: the power that fits best, with its 95% range
* `models`: the fitted model for each link
* [`plot()`](#linkcomparisonplot) draws the comparison

All links have the same number of effects, so the training rows are a fair test.

**Values it holds**

```python
models: dict[Any, Model]
name
target
objective
n_rows: int
best: str | float
table: pl.DataFrame
best_power
low
high
notes: list[str]
```

**Members:** [`curve`](#linkcomparisoncurve) · [`usual_is_fine`](#linkcomparisonusual_is_fine)

**Charts:** [`plot`](#linkcomparisonplot)

#### `LinkComparison.curve`

```python
def curve() -> pl.DataFrame | None: ...
```

`behind` for every power between those tried, or None if there are too few.

#### `LinkComparison.usual_is_fine`

```python
usual_is_fine: bool
```

Whether the usual link fits about as well as the best.

#### `LinkComparison.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

How far each link is behind the best. The options are in [docs/charts.md](charts.md).

<!-- end -->

### How transforms are stored

<!-- docstring: transforms/ways.py -->

The transforms themselves: what each one learns, its arithmetic, and how to reverse it.

What a transform learns is JSON, so that a model can keep it. Amounts are divided by a typical size
first, so that the units of the data do not change a power or its stability.

<!-- end -->

### How a link differs from a transform

<!-- docstring: models/links.py -->

Link functions: the scale on which a GLM adds up its effects.

A link changes the scale of the mean, and not of each value. A transform of the target is different:
changing its average back does not give the average of the target.

<!-- end -->

## Claim sizes

`FitSeverity` fits a curve to claim sizes, with a separate curve for the largest. Guide: [Claim sizes](claim_sizes.md).

```python
from modelling_toolkit import FitSeverity, LoadData

claims = LoadData("claims.csv", target="Loss")
severity = FitSeverity(claims, limit="PolicyLimit", deductible="Deductible")
severity.large_claims()
severity.factors([100_000, 1_000_000, None])  # None is unlimited
```

<!-- entry: FitSeverity, Severity -->

### `FitSeverity`

Function · [`severity/fit.py`](../src/modelling_toolkit/severity/fit.py)

```python
def FitSeverity(
    claims: Dataset,
    *,
    limit: str | float | None = None,
    deductible: str | float | None = None,
    curve: str = "auto",
    large_from: float | str | None = "auto",
    seed: int | None = None,
    force: bool = False,
) -> Severity: ...
```

Fit a curve to claim sizes, with a separate tail for large claims.

Each row must be one claim, and the target its full loss, before the deductible is taken off.

**Arguments**

- **`claims`**: the result of [`LoadData`](#loaddata), or a training set, with the claim amount as target.
- **`limit`**: the most that could be recorded for a claim, as a column or one number. A claim at
  its limit is taken to be at least that large. Leave it empty for a claim with no limit.
- **`deductible`**: a column or one number. Losses below it are taken to be missing from the data.
- **`curve`**: "lognormal", "gamma", "weibull", "pareto" or "burr". By default, the best by AIC.
- **`large_from`**: where the tail starts. By default, it holds the largest 5% of claims, but at
  least 30. Use None for one curve throughout.
- **`seed`**: the default is `settings.seed`. It only affects the ranges.
- **`force`**: ignore the cache.

### `Severity`

Class · [`severity/fit.py`](../src/modelling_toolkit/severity/fit.py) · From [`FitSeverity`](#fitseverity)

The size of a claim: a curve for ordinary claims, and a generalised Pareto for large ones.

[`curves`](#severitycurves) compares the curves that were tried. `observed` has the claims themselves: the
share larger than each amount, allowing for limits and deductibles, and the number.
`claims_behind` is how many claims of known size would give a share with the same certainty.

Ranges are approximate 95% ranges for the fit. They do not cover a change in future claims, such
as inflation, or a kind of large claim that has not happened yet.

**Values it holds**

```python
observed: pl.DataFrame
meta: dict[str, Any]
```

**Members:** [`curves`](#severitycurves) · [`share_above`](#severityshare_above) · [`quantile`](#severityquantile) · [`quantiles`](#severityquantiles) · [`limited_mean`](#severitylimited_mean) · [`large_claims`](#severitylarge_claims) · [`factors`](#severityfactors) · [`compare_amounts`](#severitycompare_amounts) · [`compare_large_from`](#severitycompare_large_from) · [`range_above`](#severityrange_above)

**Charts:** [`plot`](#severityplot) · [`plot_fit`](#severityplot_fit) · [`plot_factors`](#severityplot_factors) · [`plot_large_from`](#severityplot_large_from)

#### `Severity.curves`

```python
curves: pl.DataFrame
```

The curves tried for ordinary claims, best first, and how far behind each is.

#### `Severity.share_above`

```python
def share_above(amount: float) -> float: ...
```

The share of claims larger than an amount.

#### `Severity.quantile`

```python
def quantile(level: float) -> float: ...
```

The amount that a share `level` of claims are below, such as 0.995.

#### `Severity.quantiles`

```python
def quantiles(levels: Sequence[float] | np.ndarray) -> np.ndarray: ...
```

[`quantile`](#severityquantile) for many levels at once, such as random numbers to simulate claims from.

#### `Severity.limited_mean`

```python
def limited_mean(limit: float | None = None) -> float: ...
```

The average claim when each is cut off at `limit`, or without a limit.

#### `Severity.large_claims`

```python
def large_claims(
    one_in: Sequence[float] = (20, 100, 200, 1000, 10000),
) -> pl.DataFrame: ...
```

The amount that one claim in 20, 100 and so on is larger than, with its range.

`claims_above` is how many claims in the data are larger. With fewer than about 10, the
amount rests on the shape of the tail more than on claims of that size.

#### `Severity.factors`

```python
def factors(
    limits: Sequence[float | None],
    deductibles: Sequence[float] = (0,),
    *,
    base_limit: float | None | str = "first",
    base_deductible: float | str = "first",
) -> pl.DataFrame: ...
```

Rating factors for each limit and deductible, against a base of the first of each.

The insurer pays the part of a loss above the deductible, up to the limit. `mean_payment`
is the average over all losses, including those too small to be paid, so apply a factor to
the cost, and do not also reduce the claim frequency. None means unlimited.

`claims_above` counts claims in the data above the deductible plus the limit.

#### `Severity.compare_amounts`

```python
def compare_amounts(points: int = 60) -> pl.DataFrame: ...
```

Claims beside the amount that the curve gives for the same share of claims.

`low` and `high` are where the actual amount would fall 95% of the time if the curve
was right. The smallest 1% of claims are left out.

#### `Severity.compare_large_from`

```python
def compare_large_from() -> pl.DataFrame: ...
```

The shape of the tail for each amount that `large_from` could be, with its range.

`chosen` marks the one in use. For higher ones, `change` is how much the shape differs
from it, with a range that allows for the claims they share. It is worked out from the
claims alone, without the pull towards a typical shape that every fit here has.

#### `Severity.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

How often a claim is above each amount, fitted and observed.

#### `Severity.plot_fit`

```python
def plot_fit(**options: Unpack[ChartOptions]) -> Chart: ...
```

Whether the curve fits: [`compare_amounts`](#severitycompare_amounts), with the range to expect.

#### `Severity.plot_factors`

```python
def plot_factors(
    limits: Sequence[float | None],
    deductibles: Sequence[float] = (0,),
    *,
    base_limit: float | None | str = "first",
    base_deductible: float | str = "first",
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

What a higher limit costs: [`factors`](#severityfactors), with a line for each deductible.

#### `Severity.plot_large_from`

```python
def plot_large_from(**options: Unpack[ChartOptions]) -> Chart: ...
```

Where large claims should start: [`compare_large_from`](#severitycompare_large_from). It fits about 15 tails.

#### `Severity.range_above`

```python
def range_above(amounts: Sequence[float]) -> tuple[np.ndarray, np.ndarray]: ...
```

The range for [`share_above`](#severityshare_above) at each amount, as low and high.

<!-- end -->

### How the curves are built

<!-- docstring: severity/curves.py -->

Severity curves: five for ordinary claims, joined to a generalised Pareto tail for large ones.

Amounts are in units of the median claim. Parameters are rows of an array, so that one call can work
out a curve and the draws that give its range. All are on a scale without limits (mostly logs).

<!-- end -->

## Risks that move together

`FitCopula` measures how columns move together. `CombineRisks` adds risks up, allowing for that. Guide:
[How risks move together](dependence.md).

```python
from modelling_toolkit import CombineRisks, FitCopula

copula = FitCopula(claims, ["Loss", "Expenses"])
copula.large_together()
rows = copula.simulate(100_000)
```

<!-- entry: FitCopula, Copula, CombineRisks, Combined -->

### `FitCopula`

Function · [`dependence/fit.py`](../src/modelling_toolkit/dependence/fit.py)

```python
def FitCopula(
    data: Dataset,
    columns: Sequence[str],
    *,
    family: str = "auto",
    limits: Mapping[str, str | float] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> Copula: ...
```

Fit how columns move together, apart from how each one is spread.

Each value is replaced by its place in its own column, as a share from 0 to 1. A copula is a
distribution of those shares. It says whether large values come together more often than
correlation alone would suggest, which matters for reinsurance, capital and expenses.

**Arguments**

- **`data`**: the result of [`LoadData`](#loaddata), or a training set, with one row for each claim, policy or
  period.
- **`columns`**: two to eight columns of numbers. Zeros and counts are allowed.
- **`family`**: for two columns, "gaussian", "student t", "frank", "clayton", "turned clayton",
  "gumbel" or "turned gumbel". For more, "gaussian", "student t" or "vine", which chooses
  for each pair. By default, the best by AIC.
- **`limits`**: for columns that were cut off at a limit, the most that could be recorded, as a
  column or one number, such as `{"Loss": "PolicyLimit"}`.
- **`seed`**: the default is `settings.seed`. It only affects the ranges.
- **`force`**: ignore the cache.

### `Copula`

Class · [`dependence/fit.py`](../src/modelling_toolkit/dependence/fit.py) · From [`FitCopula`](#fitcopula)

How columns move together.

* [`families`](#copulafamilies): the copulas tried, best first, and how far behind each is by AIC
* [`pairs`](#copulapairs): for every two columns, how strongly they move together, and how often one is
  extreme when the other is
* [`large_together()`](#copulalarge_together): the chance that both are large, against what chance alone would give
* [`simulate()`](#copulasimulate): new rows with the same dependence, from any distribution for each column
* [`compare_tails()`](#copulacompare_tails): whether the copula fits at both ends

[`plot()`](#copulaplot), [`plot_spaces()`](#copulaplot_spaces) and [`plot_tails()`](#copulaplot_tails) draw it.

Ranges are approximate 95% ranges for the fit. They treat rows as independent of each other.

**Values it holds**

```python
seen: pl.DataFrame
meta: dict[str, Any]
columns: list[str]
family: str
vine
```

**Members:** [`families`](#copulafamilies) · [`pairs`](#copulapairs) · [`large_together`](#copulalarge_together) · [`simulate`](#copulasimulate) · [`shares`](#copulashares) · [`compare_tails`](#copulacompare_tails) · [`describe`](#copuladescribe)

**Charts:** [`plot`](#copulaplot) · [`plot_spaces`](#copulaplot_spaces) · [`plot_tails`](#copulaplot_tails)

#### `Copula.families`

```python
families: pl.DataFrame
```

The copulas tried. `aic_gap` is how far each is behind the best. Under 2 is a tie.

#### `Copula.pairs`

```python
pairs: pl.DataFrame
```

How every two columns move together.

`tau` is Kendall's: 0 for unrelated, and 1 or -1 for always in the same order. `actual`
is from the data. `small_together` and [`large_together`](#copulalarge_together) are how often one is among its
smallest or largest 5% when the other is. Unrelated columns would give 5%.

#### `Copula.large_together`

```python
def large_together(
    one_in: Sequence[float] = (10, 20, 100, 200),
    columns: Sequence[str] | None = None,
) -> pl.DataFrame: ...
```

The chance that columns are all beyond a level, which each passes 1 time in `one_in`.

`unrelated` is the chance if they had nothing to do with each other, and `times` how
much more likely the copula makes it. `rows` is how many rows of the data did so. With
fewer than about 10, the answer rests on the family of copula more than on the data.

#### `Copula.simulate`

```python
def simulate(
    rows: int = 10000,
    margins: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> pl.DataFrame: ...
```

New rows that move together as the data does.

**Arguments**

- **`rows`**: how many.
- **`margins`**: how each column is spread. By default, its own values are used, so nothing is
  larger than the largest seen. For more, pass the result of [`FitSeverity`](#fitseverity) or
  [`EstimateReserves`](#estimatereserves), simulated amounts, `{"mean": 100, "cv": 0.12}`, or a
  distribution from scipy, such as `{"Loss": severity}`.
- **`seed`**: the default is `settings.seed`.

#### `Copula.shares`

```python
def shares(rows: int, seed: int | None = None) -> np.ndarray: ...
```

New rows as shares from 0 to 1, not amounts, with a column for each of `columns`.

#### `Copula.compare_tails`

```python
def compare_tails(
    first: str | None = None,
    second: str | None = None,
) -> pl.DataFrame: ...
```

How often two columns are both small, or both large, at each level.

Below 0.5, `actual` is the share of rows with the first at or below `level` whose second
is too. Above 0.5, it is the share beyond `level`. `expected` is what the copula gives,
and 95% of samples like this one would be from `low` to `high`. The default is the pair
that fits worst.

#### `Copula.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

How the columns move together: the data on a normal scale, and the copula's contours.

#### `Copula.plot_spaces`

```python
def plot_spaces(
    first: str | None = None,
    second: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

The same rows as amounts, shares and normal scores. The default is the first two.

#### `Copula.plot_tails`

```python
def plot_tails(
    first: str | None = None,
    second: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Whether the copula is right about small and large values: [`compare_tails`](#copulacompare_tails).

#### `Copula.describe`

```python
def describe() -> str: ...
```

The copula in words, and whether it is clearly better than the others.

### `CombineRisks`

Function · [`dependence/combine.py`](../src/modelling_toolkit/dependence/combine.py)

```python
def CombineRisks(
    parts: Mapping[str, Any],
    together: Copula | float | str | Sequence[Sequence[float]] | np.ndarray = "independent",
    *,
    degrees: float | None = None,
    draws: int = 100000,
    seed: int | None = None,
) -> Combined: ...
```

Add risks up, allowing for how far they move together.

**Arguments**

- **`parts`**: a name and a distribution for each risk, as costs, so that large is bad. Each can be
  the result of [`FitSeverity`](#fitseverity) or [`EstimateReserves`](#estimatereserves), simulated amounts,
  `{"mean": 100, "cv": 0.12}` for a lognormal, or a distribution from scipy.
- **`together`**: "independent", one correlation for every two risks, a table of correlations in the
  order of `parts`, or the result of [`FitCopula`](#fitcopula) on columns with the same names.
  Correlations are those of the normal scores, not of the amounts.
- **`degrees`**: with correlations, use a Student t copula with this many degrees of freedom. Fewer
  make the largest losses come together more. Without it, the copula is Gaussian, whose
  largest losses are close to unrelated.
- **`draws`**: how many totals to simulate.
- **`seed`**: the default is `settings.seed`.

### `Combined`

Class · [`dependence/combine.py`](../src/modelling_toolkit/dependence/combine.py) · From [`CombineRisks`](#combinerisks)

The total of several risks.

* [`table`](#combinedtable): the total at each percentile, against independent risks and risks that all move
  together
* [`percentile()`](#combinedpercentile) and [`tail_mean()`](#combinedtail_mean): the total at one level, and the average beyond it
* [`allocate()`](#combinedallocate): how much of the worst totals each risk brings
* [`price()`](#combinedprice): the average after giving more weight to bad outcomes
* [`simulated`](#combinedsimulated): every simulated amount

[`plot()`](#combinedplot) and [`plot_diversification()`](#combinedplot_diversification) draw it.

**Values it holds**

```python
names: list[str]
words: str
```

**Members:** [`simulated`](#combinedsimulated) · [`mean`](#combinedmean) · [`table`](#combinedtable) · [`compare`](#combinedcompare) · [`percentile`](#combinedpercentile) · [`tail_mean`](#combinedtail_mean) · [`allocate`](#combinedallocate) · [`price`](#combinedprice)

**Charts:** [`plot`](#combinedplot) · [`plot_diversification`](#combinedplot_diversification)

#### `Combined.simulated`

```python
simulated: pl.DataFrame
```

A row for each simulation, with each risk and their `total`.

#### `Combined.mean`

```python
mean: float
```

The average total, which does not depend on how the risks move together.

#### `Combined.table`

```python
table: pl.DataFrame
```

The total at each percentile. See [`compare`](#combinedcompare).

#### `Combined.compare`

```python
def compare(levels: Sequence[float]) -> pl.DataFrame: ...
```

The total at each level, such as 0.75 or 0.995.

`low` and `high` are a 95% range for the simulation alone. `independent` and
`together` are the totals if the risks were unrelated, and if all were bad at once, which
is the sum of each risk's own percentile. `saved` is the diversification benefit: the
share of that sum's margin above the mean that is not needed.

#### `Combined.percentile`

```python
def percentile(level: float) -> float: ...
```

The amount that the total stays at or below with this chance.

For example, 0.995 gives the amount that is passed in 1 year in 200.

#### `Combined.tail_mean`

```python
def tail_mean(level: float) -> float: ...
```

The average of the totals beyond a level: the tail value at risk.

#### `Combined.allocate`

```python
def allocate(level: float = 0.99) -> pl.DataFrame: ...
```

Share the average of the worst totals between the risks that cause them.

`alone` is each risk's own average beyond the level. `within` is its average in the
simulations where the total is beyond it, and these add up to [`tail_mean`](#combinedtail_mean). `share` is
its part of the whole. `low` and `high` are a 95% range for the simulation alone.

#### `Combined.price`

```python
def price(load: float, way: str = "wang") -> float: ...
```

The average total after a transform that makes bad outcomes more likely.

**Arguments**

- **`load`**: 0 or more, where 0 gives [`mean`](#combinedmean). For "wang", how many standard deviations the
  normal score of each outcome is moved by. For "proportional hazard", the chance of
  passing each amount is raised to the power 1 / (1 + load).
- **`way`**: "wang" or "proportional hazard".

#### `Combined.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

The chance that the total passes each amount, against the two extremes of dependence.

#### `Combined.plot_diversification`

```python
def plot_diversification(
    level: float = 0.995,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

From each risk's own percentile to the total's, and what is saved in between.

<!-- end -->

### How a copula for two columns works

<!-- docstring: dependence/pairs.py -->

Copulas for two columns, each with one main parameter.

A copula takes two shares between 0 and 1, which are where each value stands in its own column. The
functions here are the usual ones: the density, the share of `v` below a value given `u` (the
"h-function", from Aas and others, 2009), and its inverse for simulation.

Values known only to lie in a range, such as the zeros in half of a column, or a claim cut off at
its limit, arrive as the two ends of that range. The likelihood is then the chance of the range.

<!-- end -->

### How more than two columns are joined

<!-- docstring: dependence/vine.py -->

Copulas for any number of columns, built from pairs (a D-vine).

The columns are placed in an order. Each column is joined to the next by a pair copula. Then columns
two places apart are joined, after allowing for the column between them, and so on. A Gaussian or
Student t copula is one of these with the same family throughout, so every kind is fitted, compared
and simulated alike.

<!-- end -->

## Capital and ruin

`EstimateRuin` gives the chance that claims use up the premiums and the capital. Guide: [Capital and ruin](ruin.md).

```python
from modelling_toolkit import EstimateRuin

ruin = EstimateRuin(severity, claims_per_year=197, loading=0.2, limit=500)
ruin.capital(0.005)  # for a 1 in 200 chance of ruin
ruin.chance([200, 400])
```

<!-- entry: EstimateRuin, Ruin -->

### `EstimateRuin`

Function · [`ruin/estimate.py`](../src/modelling_toolkit/ruin/estimate.py)

```python
def EstimateRuin(
    severity: Severity,
    claims_per_year: float,
    *,
    loading: float | None = None,
    premium: float | None = None,
    years: float | None | Sequence[float | None] = (1, 5),
    variation: float = 0.0,
    limit: float | None = None,
    retention: float | None = None,
    reinsurance_loading: float | None = None,
    check: str = "always",
) -> Ruin: ...
```

Work out the chance that claims use up the premiums and the capital.

Pass `loading` or `premium`. Either is after expenses, because only what is left can pay
claims. With a retention, the cost of reinsurance is then taken off.

**Arguments**

- **`severity`**: the result of [`FitSeverity`](#fitseverity), in today's money.
- **`claims_per_year`**: how many are expected, counting any below a deductible, as the claim size
  curve does.
- **`loading`**: the premium above the expected cost of claims, such as 0.1 for 10%.
- **`premium`**: the premium for a year, instead of a loading.
- **`years`**: how far to look ahead, as one number or several. None means for ever.
- **`variation`**: how much the claim rate goes up and down from year to year, as its standard
  deviation over its average, such as 0.1. It makes a bad year hit every policy at once.
- **`limit`**: the most that one claim can cost, such as the largest sum insured.
- **`retention`**: the most that is kept of one claim, with the rest passed to a reinsurer.
- **`reinsurance_loading`**: what the reinsurer charges above the expected cost of its part.
- **`check`**: "always" counts ruin at any moment, and "yearly" only at the end of a year.

### `Ruin`

Class · [`ruin/estimate.py`](../src/modelling_toolkit/ruin/estimate.py) · From [`EstimateRuin`](#estimateruin)

How a book of claims could use up its capital. See [`chance`](#ruinchance) and [`capital`](#ruincapital).

Ranges are approximate 95% ranges for the claim size curve. `allowing_for_fit` is the average
over many curves that could also fit the claims. It is usually above [`chance`](#ruinchance). Use it to set
capital. Neither allows for a wrong claim rate, premium or yearly variation.

**Values it holds**

```python
severity: Severity
claims_per_year: float
years: tuple[float | None, ...]
variation: float
limit: float | None
retention: float | None
reinsurance_loading: float | None
check: str
claims_cost: float
reinsurance_cost: float
gross_premium: float
premium: float
```

**Members:** [`loading`](#ruinloading) · [`expected_profit`](#ruinexpected_profit) · [`chance`](#ruinchance) · [`capital`](#ruincapital) · [`compare_retentions`](#ruincompare_retentions) · [`adjustment_coefficient`](#ruinadjustment_coefficient)

**Charts:** [`plot`](#ruinplot) · [`plot_paths`](#ruinplot_paths) · [`plot_retentions`](#ruinplot_retentions)

#### `Ruin.loading`

```python
loading: float
```

The premium kept above the expected cost of the claims kept, as a share of that cost.

#### `Ruin.expected_profit`

```python
expected_profit: float
```

What is left of a year's premium on average, before investment income.

#### `Ruin.chance`

```python
def chance(
    capital: float | Sequence[float],
    years: float | None | str = "all",
) -> pl.DataFrame: ...
```

The chance of ruin for each capital, within each number of years.

#### `Ruin.capital`

```python
def capital(
    chance: float | Sequence[float] = 0.005,
    years: float | None | str = "all",
) -> pl.DataFrame: ...
```

The capital that keeps the chance of ruin down to [`chance`](#ruinchance), such as 0.005.

#### `Ruin.compare_retentions`

```python
def compare_retentions(
    retentions: Sequence[float | None],
    *,
    reinsurance_loading: float | None = None,
    chance: float = 0.005,
    years: float | None | str = "first",
) -> pl.DataFrame: ...
```

The capital needed and the profit left for each retention. None means no reinsurance.

[`capital`](#ruincapital) is empty where reinsurance would take the whole premium.

#### `Ruin.adjustment_coefficient`

```python
def adjustment_coefficient() -> float: ...
```

Lundberg's coefficient R. The chance of ruin is always below `exp(-R * capital)`.

It needs a retention or a limit, because most claim size curves allow such large claims that
no coefficient exists. [`chance`](#ruinchance) is more exact, so use this only to compare with other
work.

#### `Ruin.plot`

```python
def plot(up_to: float | None = None, **options: Unpack[ChartOptions]) -> Chart: ...
```

The chance of ruin for each amount of capital, with a line for each horizon.

#### `Ruin.plot_paths`

```python
def plot_paths(
    capital: float | None = None,
    years: float | str = "last",
    paths: int = 100,
    seed: int | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Draw simulated futures, with those that end in ruin highlighted.

The default capital is what a 1 in 200 chance needs. The title gives the exact chance, as
100 futures are too few to show a small one.

#### `Ruin.plot_retentions`

```python
def plot_retentions(
    retentions: Sequence[float | None],
    *,
    reinsurance_loading: float | None = None,
    chance: float = 0.005,
    years: float | None | str = "first",
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

What each retention saves in capital and costs in profit: [`compare_retentions`](#ruincompare_retentions).

<!-- end -->

### How the chance of ruin is worked out

<!-- docstring: ruin/methods.py -->

The chance that claims use up the premiums and the capital, worked out on a grid.

Claims arrive as a Poisson process, whose rate may be higher or lower in a whole year. Amounts are
rounded to a grid in a way that keeps their mean. Nothing here is simulated, so a small chance is as
exact as a large one. `ruin.md` in the design notes says how far off the grid can be.

<!-- end -->

## Reserving

`EstimateReserves` estimates what is still to be paid on claims that have already happened, by several methods. Guides:
[Reserving](reserving.md) and [Provisions](provisions.md).

```python
from modelling_toolkit import EstimateReserves, MakeTriangles

triangles = MakeTriangles(
    "payments.csv", origin="AccidentDate", valued="PaymentDate", paid="Paid", claim="ClaimNo"
)
reserves = EstimateReserves(triangles)
reserves.summary
reserves.provision(yields=0.04, expenses=0.05)
```

<!-- entry: MakeTriangles, Triangles, EstimateReserves, Reserves -->

### `MakeTriangles`

Function · [`reserving/triangles.py`](../src/modelling_toolkit/reserving/triangles.py)

```python
def MakeTriangles(
    source: Source | Mapping[str, Source],
    *,
    origin: str,
    valued: str | None = None,
    age: str | None = None,
    paid: str | None = None,
    incurred: str | None = None,
    count: str | None = None,
    claim: str | None = None,
    reported: str | None = None,
    exposure: str | ByOrigin | None = None,
    period: str = "year",
    cumulative: bool | None = None,
    as_at: date | int | str | None = None,
    day_first: bool = True,
    name: str | None = None,
) -> Triangles: ...
```

Turn claims data into triangles of paid cost, incurred cost and number of claims.

It takes three layouts:

* transactions, with an accident date and a transaction date on each row. Name `valued`.
* a table with a row for each origin and development period. Name `valued` or `age`.
* finished triangles, one row per origin and one column per age. Pass one for each measure:
  `MakeTriangles({"paid": "paid.csv", "count": "counts.csv"}, origin="Year")`.

**Arguments**

- **`source`**: a file, a frame or a [`Dataset`](#dataset), or finished triangles by measure.
- **`origin`**: the column with the accident (or underwriting) date or period.
- **`valued`**: the column with the date or period of each payment or valuation.
- **`age`**: the column with the development age, instead of `valued`. Any even steps will do.
- **`paid, incurred, count`**: the columns to add up. Incurred is payments plus case estimates.
- **`claim`**: the claim number. Claims are counted from it if `count` is not given.
- **`reported`**: the date each claim was reported, to count it from then. The default is the date
  of its first row.
- **`exposure`**: premium, policy years or similar for each origin period: a column in a table, a
  dictionary such as `{2024: 1_000_000}`, or a list in order.
- **`period`**: "year", "half", "quarter" or "month", for both origin and development.
- **`cumulative`**: whether amounts are running totals. Tables are judged by their shape, and
  transactions are taken as separate amounts.
- **`as_at`**: the valuation date. Anything later is left out. Dated periods are counted back from
  it, so that the last one is complete. The default is the end of the latest month.
- **`day_first`**: read 01/02/2024 as 1 February when a column's values allow both readings.
- **`name`**: a label for messages. The default is the file name.

### `Triangles`

Class · [`reserving/triangles.py`](../src/modelling_toolkit/reserving/triangles.py) · From [`MakeTriangles`](#maketriangles)

Running totals by origin period (rows) and development period (columns).

`values` holds one array for each measure, with NaN for the future.

**Values it holds**

```python
name: str
origins: list[str]
values: dict[str, np.ndarray]
period: str = "year"
exposure: np.ndarray | None = None
notes: list[str] = field(default_factory=list)
```

**Members:** [`paid`](#trianglespaid) · [`incurred`](#trianglesincurred) · [`count`](#trianglescount) · [`table`](#trianglestable) · [`before`](#trianglesbefore)

#### `Triangles.paid`

```python
paid: pl.DataFrame
```

Running totals of payments. Blank cells are in the future.

#### `Triangles.incurred`

```python
incurred: pl.DataFrame
```

Running totals of incurred cost: payments plus case estimates.

#### `Triangles.count`

```python
count: pl.DataFrame
```

Running totals of the number of claims.

#### `Triangles.table`

```python
def table(measure: str, show: str = "cumulative") -> pl.DataFrame: ...
```

One triangle as a table. [`show`](#show) is "cumulative", "incremental" or "factors".

#### `Triangles.before`

```python
def before(periods: int) -> Triangles: ...
```

The triangles as they stood this many periods ago.

### `EstimateReserves`

Function · [`reserving/estimate.py`](../src/modelling_toolkit/reserving/estimate.py)

```python
def EstimateReserves(
    triangles: Triangles,
    *,
    basis: str | None = None,
    methods: Sequence[str] | None = None,
    expected: float | ByOrigin | None = None,
    inflation: float = 0.0,
    recent: int | None = None,
    tail: float | str = 1.0,
    simulations: int = 10000,
    seed: int | None = None,
) -> Reserves: ...
```

Estimate what is still to be paid on claims that have already happened.

**Arguments**

- **`triangles`**: from [`MakeTriangles`](#maketriangles).
- **`basis`**: project "paid" or "incurred" cost. The default is paid if there is a triangle.
- **`methods`**: any of these. The default is all that the data allows:

  * "chain_ladder": the past pattern of development continues.
  * "average_cost": the number of claims times their average cost, also known as payments
    per claim incurred. It needs claim numbers.
  * "bornhuetter_ferguson": later development follows the expected cost, not what has
    been paid so far. It needs exposure.
  * "bayesian": like the chain ladder, but claims may settle faster or slower over time,
    and neighbouring periods may be high or low together. **Use it for the range.** It
    needs 9 to 15 periods, and takes a few seconds.
- **`expected`**: for Bornhuetter-Ferguson, the expected cost per unit of exposure, such as a loss
  ratio of 0.65, as one number or by origin period. The default is the data's own average
  (the Cape Cod method).
- **`inflation`**: for the average cost, the yearly rate of past and future claims inflation.
- **`recent`**: average only this many of the latest periods. The default is all of them. The
  Bayesian model always uses them all.
- **`tail`**: growth in cost after the oldest age in the triangle, as 1.02 for 2%. Use
  "exponential decay" to continue the pattern of growth in the triangle until it fades to
  nothing, which suits paid cost.
- **`simulations`**: how many outcomes to simulate, for the chain ladder and the Bayesian model. Use
  0 for none, which leaves out the Bayesian model.
- **`seed`**: the default is `settings.seed`.

### `Reserves`

Class · [`reserving/estimate.py`](../src/modelling_toolkit/reserving/estimate.py) · From [`EstimateReserves`](#estimatereserves)

Reserves by method. They are not discounted, and hold no margin or claims expenses.

* `summary`: one row for each method. [`plot_differences()`](#reservesplot_differences) shows where they differ
* `by_origin`: one row for each origin period, with frequency and average cost if known.
  `standard_error` is Mack's, for the chain ladder. `enough_75` is from the Bayesian model,
  or the chain ladder without it
* `check`: what each method would have expected in the latest periods, against what happened.
  `low_95` to `high_95` is where actual cost would be 95% of the time if the chain ladder is
  right. [`plot_past()`](#reservesplot_past) draws it
* `simulated`: for "chain_ladder" and "bayesian", reserves by simulation and origin period.
  [`plot_outcomes()`](#reservesplot_outcomes) draws their totals
* [`factors`](#reservesfactors): average growth at each age. [`plot_factors()`](#reservesplot_factors), [`plot_growth()`](#reservesplot_growth),
  [`plot_residuals()`](#reservesplot_residuals) and [`plot_tail()`](#reservesplot_tail) test these

[`explain()`](#reservesexplain) puts the results into words, and [`plot()`](#reservesplot) and [`plot_development()`](#reservesplot_development) draw them.
[`provision()`](#reservesprovision) adds discounting, expenses and a margin, and [`sensitivity()`](#reservessensitivity) changes one
assumption at a time. [`reconcile()`](#reservesreconcile) says why the reserve moved since the last valuation,
and [`plot_reconciliation()`](#reservesplot_reconciliation) draws it.

**Values it holds**

```python
triangles: Triangles
basis: str
summary: pl.DataFrame
by_origin: pl.DataFrame
check: pl.DataFrame
simulated: dict[str, np.ndarray]
development: Development
projected: dict[str, np.ndarray]  # each completed triangle, before the tail
average_costs: np.ndarray | None = None
posterior: Posterior | None = None
notes: list[str] = field(default_factory=list)
options: _Options | None = None
expected: np.ndarray | None = None  # cost per unit of exposure, for Bornhuetter-Ferguson
decay: Decay | None = None  # the pattern that the tail continues, if it was fitted
```

**Members:** [`factors`](#reservesfactors) · [`percentile`](#reservespercentile) · [`provision`](#reservesprovision) · [`sensitivity`](#reservessensitivity) · [`reconcile`](#reservesreconcile) · [`explain`](#reservesexplain)

**Charts:** [`plot_reconciliation`](#reservesplot_reconciliation) · [`plot`](#reservesplot) · [`plot_development`](#reservesplot_development) · [`plot_differences`](#reservesplot_differences) · [`plot_outcomes`](#reservesplot_outcomes) · [`plot_growth`](#reservesplot_growth) · [`plot_residuals`](#reservesplot_residuals) · [`plot_factors`](#reservesplot_factors) · [`plot_tail`](#reservesplot_tail) · [`plot_past`](#reservesplot_past)

#### `Reserves.factors`

```python
factors: pl.DataFrame
```

The development factor from each age to the next, and the share developed by each age.

#### `Reserves.percentile`

```python
def percentile(level: float, method: str | None = None) -> float: ...
```

The total that is enough in this share of simulations, such as 75 for 75%.

Pass a percentage, not a share. 0.75 is refused, because it would mean 0.75%. `method` is
"bayesian" or "chain_ladder". The default is the Bayesian model if it was fitted.

#### `Reserves.provision`

```python
def provision(
    *,
    yields: float | Sequence[float] | None = None,
    expenses: float = 0.0,
    level: float = 75,
    variation: float | None = None,
) -> pl.DataFrame: ...
```

Each method's reserve, discounted, with claims handling expenses and a risk margin.

The margin is the larger of what is enough at `level` and half a standard deviation, which
is the minimum in APRA's GPS 340. It is for one class of business, before reinsurance and
any diversification benefit (the saving because classes are not all bad at once).

**Arguments**

- **`yields`**: risk-free yields a year, as one rate or a list of zero-coupon rates with one
  for each year ahead. Payments are taken as made in the middle of each period, and
  the tail in the period after the oldest age. The default is not to discount.
- **`expenses`**: claims handling expenses as a share of claims, such as 0.05.
- **`level`**: how often the provision should be enough, in percent.
- **`variation`**: your own standard deviation as a share of the reserve, such as 0.12, to
  allow for risks that the triangle does not show. The total is then taken as
  lognormal. The default is the simulations, as in [`percentile`](#reservespercentile).

#### `Reserves.sensitivity`

```python
def sensitivity(*, yields: float | Sequence[float] | None = None) -> pl.DataFrame: ...
```

How each reserve moves when one assumption changes: inflation, tail, average or cost.

With `yields`, as in [`provision`](#reservesprovision), reserves are discounted and yields change too.

The changes are examples, not limits on what could happen. The Bayesian model is not
fitted again, so it has no row for a different average.

#### `Reserves.reconcile`

```python
def reconcile(
    previous: Reserves,
    *,
    yields: float | Sequence[float] | None = None,
    previous_yields: float | Sequence[float] | None = None,
) -> pl.DataFrame: ...
```

Why each method's reserve moved since the last valuation. Both must use paid cost.

`previous` plus these columns is `current`. Expenses and margins are left out.

* `interest`: the growth in the discounted reserve because payments are now closer
* `expected_payments`: what the last valuation expected to be paid by now
* `experience`: the last valuation's assumptions, applied to what is known now
* `basis`: this valuation's assumptions instead of those. `experience_and_basis` has
  both for the Bayesian model, which cannot separate them
* `discount_rates`: the new yields instead of the old
* `new_periods`: origin periods that the last valuation did not have

`shortfall` is how far the last estimate now looks too low, or too high if negative. It
is `actual_payments` over those expected, plus experience, basis and discount rates.

**Arguments**

- **`previous`**: the last valuation's reserves. [`EstimateReserves(triangles.before(1))`](#estimatereserves)
  makes them again from today's data, with the options you used then.
- **`yields, previous_yields`**: as in [`provision`](#reservesprovision), for each valuation. The default is not
  to discount. The old yields are taken to apply from the new date.

#### `Reserves.plot_reconciliation`

```python
def plot_reconciliation(
    previous: Reserves,
    method: str | None = None,
    *,
    yields: float | Sequence[float] | None = None,
    previous_yields: float | Sequence[float] | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Why one method's reserve moved since the last valuation, step by step.

The arguments are those of [`reconcile`](#reservesreconcile). The default method is the first in both.

#### `Reserves.explain`

```python
def explain() -> str: ...
```

What each method did, why they differ and what the range means, in words.

#### `Reserves.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

The total reserve with its range, and reserves by origin period.

`options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Reserves.plot_development`

```python
def plot_development(
    method: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Each origin period's cost by age, and how a method completes it.

Periods whose growth differs from the others by more than chance are highlighted.

#### `Reserves.plot_differences`

```python
def plot_differences(
    method: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

How far each method is from `method`, by origin period.

The default is the one that [`percentile()`](#reservespercentile) uses, or the first without simulations.

#### `Reserves.plot_outcomes`

```python
def plot_outcomes(
    level: float = 75,
    *,
    amount: float | None = None,
    method: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

How likely the reserve is to be enough. Each dot is an equally likely outcome.

**Arguments**

- **`level`**: mark what is enough in this share of simulations, such as 75 for 75%.
- **`amount`**: mark this total instead, to see how often it is enough.
- **`method`**: as in [`percentile`](#reservespercentile).

#### `Reserves.plot_growth`

```python
def plot_growth(**options: Unpack[ChartOptions]) -> Chart: ...
```

The triangle of growth against the average at each age, to find calendar effects.

#### `Reserves.plot_residuals`

```python
def plot_residuals(**options: Unpack[ChartOptions]) -> Chart: ...
```

Whether growth strays from its average by age, origin, calendar period or size.

#### `Reserves.plot_factors`

```python
def plot_factors(**options: Unpack[ChartOptions]) -> Chart: ...
```

How much each growth factor varies, and how far the reserve moves with it.

#### `Reserves.plot_tail`

```python
def plot_tail(**options: Unpack[ChartOptions]) -> Chart: ...
```

Growth at each age, and what is assumed after the oldest: `tail="exponential decay"`.

With another tail, it shows the pattern that this one would continue.

#### `Reserves.plot_past`

```python
def plot_past(**options: Unpack[ChartOptions]) -> Chart: ...
```

What each method would have expected in the latest periods, and what happened.

<!-- end -->

### Method: chain_ladder

<!-- docstring: reserving/methods.py:chain_ladder -->

Each origin's latest total, grown by the average factors.

<!-- end -->

The factors:

<!-- docstring: reserving/methods.py:develop -->

Volume-weighted factors and their variances (Mack, 1993).

<!-- end -->

The standard error:

<!-- docstring: reserving/methods.py:mack_errors -->

The standard error of each origin's reserve, and of the total (Mack, 1993).

The tail factor is taken as known, so its own uncertainty is not included.

<!-- end -->

The simulated range:

<!-- docstring: reserving/bootstrap.py -->

The range of outcomes around the chain ladder, by simulation (England and Verrall, 2002).

<!-- end -->

### Method: average_cost

<!-- docstring: reserving/methods.py:average_cost -->

Number of claims times average cost, one development period at a time.

Also known as payments per claim incurred. `growth` is inflation per period, as 1.05.
Returns the projection, the final number of claims and the average cost at each age, in the
money of the latest period.

<!-- end -->

### Method: bornhuetter_ferguson

<!-- docstring: reserving/methods.py:bornhuetter_ferguson -->

What is known, plus the undeveloped share of the expected cost.

<!-- end -->

The expected cost:

<!-- docstring: reserving/methods.py:expected_cost -->

The cost per unit of exposure, by origin. Without one, the data's own average (Cape Cod).

<!-- end -->

### Method: bayesian

<!-- docstring: reserving/bayes.py -->

A Bayesian reserving model, whose ranges were tested against real outcomes (Meyers, 2015, 2019).

The running total of origin `w` at age `d` is lognormal around

```text
level[w] + pattern[d] * (1 - speed) ** w + link * (how far origin w - 1 was from its own mean)
```

`speed` lets claims settle a little faster or slower each period, and `link` lets neighbouring
origins be high or low together. The chain ladder has neither, which is why its ranges are too
narrow. Variation falls with age.

<!-- end -->

### Growth after the oldest age

`tail="exponential decay"`:

<!-- docstring: reserving/methods.py:fit_decay -->

Continue the pattern of growth past the oldest age (Sherman, 1984).

The log of growth is close to a straight line over age, once cost has started to settle. None
if growth does not fade, or fewer than three ages have any.

<!-- end -->

### How the chain ladder's assumptions are checked

<!-- docstring: reserving/checks.py -->

Whether a triangle grew as the chain ladder assumes, and which growth factors matter most.

The chain ladder assumes that growth from one age to the next does not depend on the origin period,
the calendar period or the size of the claims so far. Each step's gap from the average growth is put
in standard deviations. Their averages and trends are compared with what chance alone would give.

<!-- end -->

## Moves between states

`FitMarkov` fits a Markov chain, where the next move depends only on the present state. Guide:
[Moves between states](markov.md).

```python
from modelling_toolkit import FitMarkov, MakeTransitions

transitions = MakeTransitions(
    "claims.csv", subject="ClaimNo", time="Year", state="Status", origin="AccidentYear"
)
chain = FitMarkov(transitions, changes_at=[1, 2, 3, 5])
chain.moves
chain.forecast(5)
```

<!-- entry: MakeTransitions, Transitions, FitMarkov, MakeChain, MarkovChain -->

### `MakeTransitions`

Function · [`markov/transitions.py`](../src/modelling_toolkit/markov/transitions.py)

```python
def MakeTransitions(
    source: Source,
    *,
    state: str | Mapping[str, str],
    subject: str | None = None,
    time: str | None = None,
    stop: str | None = None,
    next: str | None = None,
    count: str | None = None,
    origin: str | None = None,
    observed: str = "auto",
    period: str | None = None,
    until: str | date | float | None = None,
    endings: Collection[str] | None = None,
    exact: Collection[str] | None = None,
    leaves: str | None = None,
    split: Mapping[str, int] | None = None,
    states: Sequence[str] | None = None,
    day_first: bool = True,
    name: str | None = None,
) -> Transitions: ...
```

Turn records of states, such as the status of a claim, into moves between them.

It takes four layouts:

* one row for each subject, with a column for the date it entered each state. Name them in
  `state`, such as `{"open": "Reported", "settled": "Settled"}`.
* a log, with a row for each time that somebody's state was seen. Name `subject`, `time` and
  `state`.
* stretches of time, with a start and an end on each row. Name `stop` too, and `next` if
  there is a column for the state that followed.
* finished counts of moves. Name `state`, `next` and `count`, or only `state` if there
  is a column for each state moved to.

**Arguments**

- **`source`**: a file, a frame or a [`Dataset`](#dataset).
- **`state`**: the column with the state. For a column of dates for each state, a dictionary from
  each state to its column, in the order that they happen. Empty means never entered.
- **`subject`**: the column that says who or what it is, such as a claim or policy number.
- **`time`**: when the state was seen, or began: dates, whole periods, or the time already elapsed,
  in units of `period`.
- **`stop`**: when a stretch ended. Leave it empty if it had not.
- **`next`**: the state that followed. Leave it empty if none was seen.
- **`count`**: how many moves a row stands for, in finished counts.
- **`origin`**: the column with the date to measure time from, such as the accident date. The
  default is when each subject was first seen.
- **`observed`**: what the rows of a log are. By default it is judged from the gaps between them:

  * "periods": the state once in every period, such as each year end
  * "changes": a row for each change, at its exact time
  * "visits": the state at irregular times, which can change unseen in between
- **`period`**: "day", "week", "month", "quarter", "half" or "year". The length of a period, or the
  unit of time for rates. For a log of changes, `observed="periods"` with this turns it
  into the state at the end of each period.
- **`until`**: when watching stopped, as a date, a time or a column. It is for logs of changes, and
  stretches with no end. The default is the latest time in the data.
- **`endings`**: states that are never left. By default, those that nobody was seen to leave.
- **`exact`**: for visits, endings whose time is known exactly, such as death.
- **`leaves`**: for periods, a name for what happened to those who stop appearing before the last
  period, such as "lapsed". Without it, they are taken as no longer watched.
- **`split`**: for periods, states whose chances depend on how long they have lasted, and into how
  many to split each, such as `{"open": 3}` for the first, second and later periods.
- **`states`**: all of the states, in the order to show them.
- **`day_first`**: read 01/02/2024 as 1 February when a column's values allow both readings.
- **`name`**: a label for messages. The default is the file name.

### `Transitions`

Class · [`markov/transitions.py`](../src/modelling_toolkit/markov/transitions.py) · From [`MakeTransitions`](#maketransitions)

Moves between states, with the time spent at risk of each.

* `rows`: one for each stretch of time that somebody was watched: `_start` and `_stop`
  from their origin, the state and the `_next` one if it was seen, and your other columns
* `latest`: how many were in each state when last seen, and how long since their origin
* [`table()`](#transitionstable): the number of moves from each state to each other

**Values it holds**

```python
name: str
states: list[str]
endings: list[str]
observed: str  # "periods", "changes" or "visits"
unit: str  # "year", "month" and so on, or "period" if the data does not say
rows: pl.DataFrame
latest: pl.DataFrame
exact: list[str] = field(default_factory=list)
split: dict[str, list[str]] = field(default_factory=dict)
column: str = "state"  # the name of your column of states
notes: list[str] = field(default_factory=list)
```

**Members:** [`features`](#transitionsfeatures) · [`dated`](#transitionsdated) · [`table`](#transitionstable) · [`live`](#transitionslive) · [`before`](#transitionsbefore) · [`dataset`](#transitionsdataset) · [`lifetimes`](#transitionslifetimes)

#### `Transitions.features`

```python
features: list[str]
```

Your other columns, as they were at the start of each row.

#### `Transitions.dated`

```python
dated: bool
```

Whether it is known when each row happened, and not only how long since the origin.

#### `Transitions.table`

```python
def table(show: str = "moves") -> pl.DataFrame: ...
```

The number of moves from each state (rows) to each other state.

`show="shares"` gives each as a share of all moves from the same state.

For periods and visits it includes those who were in the same state the next time.

#### `Transitions.live`

```python
live: list[str]
```

The states that can be left.

#### `Transitions.before`

```python
def before(periods: float) -> Transitions: ...
```

The moves that were known this many periods before the last one. It needs dates.

#### `Transitions.dataset`

```python
def dataset(state: str, to: str) -> Dataset: ...
```

Rows in one state, with whether each moved to another as the target, for any model.

Pass it to [`SplitData`](#splitdata), [`CompareModels`](#comparemodels) and so on. With exact times, the target is a
number of moves and the exposure is the time at risk.

#### `Transitions.lifetimes`

```python
def lifetimes(state: str) -> Dataset: ...
```

How long each stay in a state lasted, and what ended it, for survival models.

The target `ended` is the next state, or "ongoing". `time` is the exposure, and
`entry` the time already spent in the state when the row starts.

**Used inside the toolkit.** You should not need these members of `Transitions`.

#### `Transitions.as_table`

```python
def as_table(values: np.ndarray, rows: Sequence[str]) -> pl.DataFrame: ...
```

Numbers as a table, with a column for each state and a row for each name in `rows`.

#### `Transitions.arrays`

```python
def arrays(rows: pl.DataFrame | None = None) -> Rows: ...
```

The rows as numbers, for estimates.

#### `Transitions.match`

```python
def match(name: str) -> list[int]: ...
```

The places of a state, or of every part of one that was split.

### `FitMarkov`

Function · [`markov/fit.py`](../src/modelling_toolkit/markov/fit.py)

```python
def FitMarkov(
    transitions: Transitions,
    *,
    changes_at: Sequence[float] | None = None,
    moves: Collection[tuple[str, str]] | None = None,
    engine: str | None = None,
    features: Sequence[str] | None = None,
    params: dict[str, Any] | None = None,
    simulations: int = 1000,
    seed: int | None = None,
) -> MarkovChain: ...
```

Estimate the chance or rate of each move, and test whether a Markov chain suits the data.

Data seen once a period gives the chance of each move in one period. With exact times, or
visits, it gives the rate of each move for each unit of time.

**Arguments**

- **`transitions`**: from [`MakeTransitions`](#maketransitions).
- **`changes_at`**: times since the origin at which the chances change, such as `[1, 2, 5]` for a
  set of chances up to 1, another from 1 to 2, and so on. The default is one set
  throughout.
- **`moves`**: for visits, the moves that can happen in one step, such as `[("well", "ill")]`.
  The default is every one that was seen between two visits, although some of those may
  have gone through another state.
- **`engine`**: let the chances depend on your other columns, with a model for each move: "glm",
  "xgboost" or any other that [`FitModel`](#fitmodel) takes. `given()` and `predict()` use them.
- **`features`**: the columns for [`engine`](#engine-decorator) to use. The default is all of them, and "elapsed", the
  time since the origin.
- **`params`**: settings for [`engine`](#engine-decorator), as in [`FitModel`](#fitmodel).
- **`simulations`**: how many times to draw the chances again, for ranges. Use 0 for none.
- **`seed`**: the default is `settings.seed`.

### `MakeChain`

Function · [`markov/fit.py`](../src/modelling_toolkit/markov/fit.py)

```python
def MakeChain(
    table: Mapping[str, Mapping[str, float]] | pl.DataFrame | Any,
    *,
    rates: bool = False,
    period: str = "period",
    name: str = "chain",
) -> MarkovChain: ...
```

A Markov chain from chances or rates that you already have, with no data to fit.

Use it for published tables, the rules of a bonus scheme, or your own assumptions.

**Arguments**

- **`table`**: the chance of each move in one period. Pass a dictionary for each state, such as
  `{"well": {"well": 0.9, "ill": 0.1}, "ill": {"ill": 1}}`, or a frame with the state
  moved from in the first column and a column for each state moved to.
- **`rates`**: whether the numbers are rates for each unit of time, instead of chances.
- **`period`**: how long one period, or unit of time, is: "month", "year" and so on.
- **`name`**: a label for messages.

### `MarkovChain`

Class · [`markov/fit.py`](../src/modelling_toolkit/markov/fit.py) · From [`FitMarkov`](#fitmarkov), [`MakeChain`](#makechain)

The chance or rate of each move, and what follows from them.

* [`moves`](#markovchainmoves): each move, with its chance or rate and a 95% range. [`plot()`](#markovchainplot) draws them
* [`matrix(periods)`](#markovchainmatrix): the chance of being in each state later
* [`summary`](#markovchainsummary): how long each state lasts, and the share of time in it in the long run
* [`endings_from()`](#markovchainendings_from): which ending each state leads to, and how long that takes
* [`time_to(state)`](#markovchaintime_to): how likely and how soon a state is reached
* [`forecast(periods)`](#markovchainforecast): how many will be in each state. [`plot_forecast()`](#markovchainplot_forecast) draws it
* [`value(...)`](#markovchainvalue): the expected cost of what is paid in each state or on each move
* [`checks`](#markovchainchecks): whether the chances depend on more than the present state. A Markov chain assumes
  that they do not. [`past`](#markovchainpast) and [`look_back()`](#markovchainlook_back) compare it with what happened
* [`explain()`](#markovchainexplain): the results in words

Ranges are 95% ranges. They allow for the amount of data, but not for a change in the future.

**Values it holds**

```python
states: list[str]
steps: Steps
unit: str
transitions: Transitions | None = None
fit: Fit | None = None
models: MoveModels | None = None
notes: list[str] = field(default_factory=list)
options: _Options = field(default_factory=_Options)
name: str = "chain"
```

**Members:** [`endings`](#markovchainendings) · [`measure`](#markovchainmeasure) · [`moves`](#markovchainmoves) · [`summary`](#markovchainsummary) · [`matrix`](#markovchainmatrix) · [`endings_from`](#markovchainendings_from) · [`time_to`](#markovchaintime_to) · [`forecast`](#markovchainforecast) · [`value`](#markovchainvalue) · [`simulate`](#markovchainsimulate) · [`given`](#markovchaingiven) · [`predict`](#markovchainpredict) · [`checks`](#markovchainchecks) · [`check_by`](#markovchaincheck_by) · [`past`](#markovchainpast) · [`past_from`](#markovchainpast_from) · [`look_back`](#markovchainlook_back) · [`explain`](#markovchainexplain)

**Charts:** [`plot`](#markovchainplot) · [`plot_moves`](#markovchainplot_moves) · [`plot_rates`](#markovchainplot_rates) · [`plot_forecast`](#markovchainplot_forecast) · [`plot_past`](#markovchainplot_past) · [`plot_time_to`](#markovchainplot_time_to)

#### `MarkovChain.endings`

```python
endings: list[str]
```

The states that are never left, at any time since the origin.

#### `MarkovChain.measure`

```python
measure: str
```

What each move has: a "chance" in each period, or a "rate" over time.

#### `MarkovChain.moves`

```python
moves: pl.DataFrame
```

Each move, with how often it was seen, out of how many (or how much time) at risk.

#### `MarkovChain.summary`

```python
summary: pl.DataFrame
```

One row for each state. `long_run` is null if it depends on where someone starts.

#### `MarkovChain.matrix`

```python
def matrix(periods: float = 1, *, start: float = 0) -> pl.DataFrame: ...
```

The chance of being in each state after some periods (columns), from each state (rows).

`start` is how long it had been since the origin, which matters with `changes_at=`.

#### `MarkovChain.endings_from`

```python
def endings_from(start: float = 0) -> pl.DataFrame: ...
```

The chance of each ending from each other state, and the average time to it.

#### `MarkovChain.time_to`

```python
def time_to(state: str, *, start: float = 0) -> pl.DataFrame: ...
```

The chance of ever getting to a state, and the average time it takes those who do.

#### `MarkovChain.forecast`

```python
def forecast(periods: int = 12, start: Start = None) -> pl.DataFrame: ...
```

How many will be in each state at the end of each of the next periods.

Ranges allow for uncertainty in the chances, and for chance in what happens.

**Arguments**

- **`periods`**: how many to look ahead.
- **`start`**: how many are in each state now, such as `{"open": 120}`, or the name of one
  state for the share of those who start in it. The default is where everyone in the
  data was when last seen.

#### `MarkovChain.value`

```python
def value(
    in_state: Mapping[str, float] | None = None,
    on_move: Mapping[tuple[str, str], float] | None = None,
    *,
    yields: float | Sequence[float] | None = None,
    periods: int | None = None,
    start: Start = None,
) -> pl.DataFrame: ...
```

The expected value now of all future payments, for each state and in total.

`each` is for one subject, with the `standard_deviation` of what one could cost.
`enough_75` and `enough_95` are for the total, and allow for chance in what happens and
for uncertainty in the chances, but not for uncertainty in the amounts.

**Arguments**

- **`in_state`**: what is paid for each period in a state, such as `{"disabled": 60_000}`.
  For chances, it is paid for each period that starts in the state.
- **`on_move`**: what is paid on each move, such as `{("open", "closed"): 12_000}`.
- **`yields`**: yields a year, as one rate or a list with one for each year ahead. Payments are
  taken as made in the middle of each period. The default is not to discount.
- **`periods`**: how far to look ahead. The default is until nothing more can be paid.
- **`start`**: as in [`forecast`](#markovchainforecast).

#### `MarkovChain.simulate`

```python
def simulate(
    subjects: int,
    periods: int,
    start: str | None = None,
    *,
    seed: int | None = None,
) -> pl.DataFrame: ...
```

Simulated histories, with a row for each subject and period, from the fitted chances.

`start` is the state that all of them begin in. The default is the first.

#### `MarkovChain.given`

```python
def given(
    row: Mapping[str, Any] | pl.DataFrame | None = None,
    **values: Any,
) -> MarkovChain: ...
```

The chain for one kind of subject, such as `given(sex="F", age=40)`. Needs a model.

A column that is left out counts as missing. Those that change with time stay as given,
except for the time elapsed. It has no ranges.

#### `MarkovChain.predict`

```python
def predict(data: pl.DataFrame | Any, periods: int = 1) -> pl.DataFrame: ...
```

The chance that each row is in each state after some periods, from the one it is in now.

The data needs your column of states, and any that the model uses. `elapsed`, the time
since the origin, is taken as 0 without a column for it.

#### `MarkovChain.checks`

```python
checks: pl.DataFrame
```

Whether the chances depend on more than the present state.

Each row is something that they should not depend on. A low `p_value` says that they do.
With much data, a small and harmless difference has one too, so look at the move that
differs most: its chance or rate `there`, and `overall`.

#### `MarkovChain.check_by`

```python
def check_by(column: str) -> pl.DataFrame: ...
```

The chance or rate of each move by one of your columns, and whether it differs.

#### `MarkovChain.past`

```python
past: pl.DataFrame
```

The share in each state by the time since the origin, against what the chain expects.

#### `MarkovChain.past_from`

```python
def past_from(state: str, at: float = 0) -> pl.DataFrame: ...
```

As [`past`](#markovchainpast), for those who were in a state at one time since the origin.

`actual` does not need the chances to depend only on the present state. If [`checks`](#markovchainchecks) says
that they do not, trust it over [`matrix`](#markovchainmatrix) and [`forecast`](#markovchainforecast).

#### `MarkovChain.look_back`

```python
def look_back(periods: float = 1) -> pl.DataFrame: ...
```

Fit on data up to some periods ago, and compare the moves since with those expected.

It needs dates. `low_95` to `high_95` is where the number of moves would be 95% of the
time if nothing has changed.

#### `MarkovChain.explain`

```python
def explain() -> str: ...
```

What the chain says, how far to trust it, and what to look at, in words.

#### `MarkovChain.plot`

```python
def plot(
    periods: float | None = None,
    *,
    start: float = 0,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

The chance of being in each state after some periods, from each state, as a heatmap.

The default is one period, or with rates, about how long it takes for things to change.

#### `MarkovChain.plot_moves`

```python
def plot_moves(**options: Unpack[ChartOptions]) -> Chart: ...
```

The states as boxes, with an arrow for each move, thicker if it is likelier.

#### `MarkovChain.plot_rates`

```python
def plot_rates(**options: Unpack[ChartOptions]) -> Chart: ...
```

Each move's chance or rate with its range, by elapsed time if there are several.

#### `MarkovChain.plot_forecast`

```python
def plot_forecast(
    periods: int = 12,
    start: Start = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

How many will be in each state. The arguments are those of [`forecast`](#markovchainforecast).

#### `MarkovChain.plot_past`

```python
def plot_past(
    start: str | None = None,
    at: float = 0,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

The share in each state over time, against what the chain expects.

`start` and `at` follow only those who were in a state at one time, as [`past_from`](#markovchainpast_from).

#### `MarkovChain.plot_time_to`

```python
def plot_time_to(
    state: str,
    periods: int | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

The chance of having reached a state by each time, from each other state.

**Used inside the toolkit.** You should not need these members of `MarkovChain`.

#### `MarkovChain.refit`

```python
def refit(transitions: Transitions, **changes: Any) -> Fit: ...
```

The same choices on other data, without ranges or messages.

<!-- end -->

## How long things last

These functions model the time until something ends, when some rows have not ended yet. Guide:
[How long things last](survival.md).

```python
from modelling_toolkit import EvaluateSurvival, FitSurvival, MakeLifetimes, SplitData

policies = MakeLifetimes("policies.csv", start="Inception", end="Ended", ended="Reason")
train, test, holdout = SplitData(policies)
lasting = FitSurvival(train, "cox")
lasting.predict(new_policies, at=[1, 2, 5])
EvaluateSurvival(lasting, test).plot()
```

<!-- entry: MakeLifetimes, EstimateSurvival, SurvivalCurve, FitSurvival, SurvivalModel, CompareSurvival, EvaluateSurvival, SurvivalEvaluation -->

### `MakeLifetimes`

Function · [`survival/lifetimes.py`](../src/modelling_toolkit/survival/lifetimes.py)

```python
def MakeLifetimes(
    source: str | Path | pl.DataFrame | Dataset | Any,
    *,
    start: str | None = None,
    end: str | None = None,
    time: str | None = None,
    ended: str | None = None,
    entry: str | None = None,
    origin: str | None = None,
    observed_from: date | str | None = None,
    as_at: date | str | None = None,
    subject: str | None = None,
    unit: str = "year",
    within: int | None = None,
    ending: str | None = None,
    exclude: Sequence[str] = (),
    keep: Sequence[str] = (),
    day_first: bool = True,
    name: str | None = None,
) -> Dataset: ...
```

Work out how long each row lasted, whether it had ended, and when it was first seen.

It takes two layouts:

* dates: `MakeLifetimes("policies.csv", start="Inception", end="Cancelled")`. A row with no
  end was still going at `as_at`.
* times: `MakeLifetimes("policies.csv", time="Tenure", ended="Lapsed")`.

The result is a [`Dataset`](#dataset) whose target is how each row ended and whose exposure is its time.
[`CleanData`](#cleandata), [`SplitData`](#splitdata) and [`FitModel`](#fitmodel) work on it like any other.

**Arguments**

- **`source`**: a file, a frame or a [`Dataset`](#dataset).
- **`start, end`**: the columns with the date that each row starts and ends.
- **`time`**: the column with how long each row lasted, instead of dates.
- **`ended`**: the column with how it ended: 0 or 1, or a name for each kind of ending, such as
  "lapse" and "claim". Empty and "ongoing" mean that it had not. With dates, the default
  is that every row with an end has ended.
- **`entry`**: the column with the time already passed when the row was first seen. Only with
  `time`.
- **`origin`**: the column with the date that the clock starts, if that is before `start`. Use it
  for a subject with several rows, one for each change in its details.
- **`observed_from`**: the date that the records begin. Rows that ended before it are left out, and
  earlier ones only count from it. Without it, rows that started long ago seem to last too
  long, because those that ended early are missing.
- **`as_at`**: the date that the data was taken. Anything later is not counted. The default is the
  latest date in `start` and `end`.
- **`subject`**: the column that names each person or policy, if it can have several rows.
- **`unit`**: "year", "month", "week" or "day", for times worked out from dates.
- **`within`**: ask only whether each row ended within this many units, such as 5 years. The target
  is then 1 or 0, for any model of [`FitModel`](#fitmodel). Rows that started too recently to know
  are left out, including those that have already ended: keeping only these would make
  ending look too common.
- **`ending`**: with `within`, the kind of ending to count, such as "claim", if `ended` names
  several. The other kinds then count as 0.
- **`exclude, keep`**: as in [`LoadData`](#loaddata).
- **`day_first`**: read 01/02/2024 as 1 February when a column's values allow both readings.
- **`name`**: a label for messages. The default is the file name.

### `EstimateSurvival`

Function · [`survival/curves.py`](../src/modelling_toolkit/survival/curves.py)

```python
def EstimateSurvival(data: Dataset, by: str | None = None) -> SurvivalCurve: ...
```

Estimate how many are still going after each time, allowing for those not yet ended.

This is the Kaplan-Meier estimate. With several kinds of ending, the chance of each one allows
for the others (Aalen and Johansen). Rows that were first seen late only count from then.

**Arguments**

- **`data`**: the result of [`MakeLifetimes`](#makelifetimes), or any dataset whose target says how each row ended
  and whose exposure is its time.
- **`by`**: a column, to have a curve for each of its values. Numbers are cut into four bands.

### `SurvivalCurve`

Class · [`survival/curves.py`](../src/modelling_toolkit/survival/curves.py) · From [`EstimateSurvival`](#estimatesurvival)

The share still going after each time, by group, and the chance of each kind of ending.

[`table`](#survivalcurvetable) has a row for each time that something ended: `at_risk` is how many were still
being watched just before it. `going` is the share still going after it. Ranges are 95%.

**Values it holds**

```python
meta: dict[str, Any]
by: str | None
causes: list[str]
groups: list[str]
```

**Members:** [`table`](#survivalcurvetable) · [`chances`](#survivalcurvechances) · [`at`](#survivalcurveat) · [`quantiles`](#survivalcurvequantiles) · [`mean_time`](#survivalcurvemean_time) · [`compare`](#survivalcurvecompare)

**Charts:** [`plot`](#survivalcurveplot) · [`plot_causes`](#survivalcurveplot_causes)

#### `SurvivalCurve.table`

```python
table: pl.DataFrame
```

One row for each time that something ended, in each group.

#### `SurvivalCurve.chances`

```python
def chances(cause: str | None = None) -> pl.DataFrame: ...
```

The chance of having ended in each way by each time. `cause` keeps only one.

#### `SurvivalCurve.at`

```python
def at(times: float | Sequence[float], cause: str | None = None) -> pl.DataFrame: ...
```

The share still going after each time, or with `cause`, the chance of that ending.

It is empty beyond the last time that anyone in the group was watched.

#### `SurvivalCurve.quantiles`

```python
def quantiles(shares: float | Sequence[float] = 0.5) -> pl.DataFrame: ...
```

The time by which each share has ended, such as 0.5 for the median, with its range.

It is empty if fewer than that have ended by the last time watched.

#### `SurvivalCurve.mean_time`

```python
def mean_time(within: float | None = None) -> pl.DataFrame: ...
```

How long each group lasts on average, counting at most `within`, with its range.

This is the area under the curve. Groups can be compared by it whatever the shape of their
curves, unlike with a hazard ratio. The default is the last time that every group was
watched.

#### `SurvivalCurve.compare`

```python
def compare(cause: str | None = None) -> pl.DataFrame: ...
```

Whether groups end at different rates: actual endings against those if all were alike.

`p_value` is from the log-rank test for all groups together, so it is the same on each
row. With `cause`, only that ending counts. The default is all of them.

#### `SurvivalCurve.plot`

```python
def plot(cause: str | None = None, **options: Unpack[ChartOptions]) -> Chart: ...
```

The share still going over time, or with `cause`, the chance of that ending.

#### `SurvivalCurve.plot_causes`

```python
def plot_causes(group: str | None = None, **options: Unpack[ChartOptions]) -> Chart: ...
```

How many have ended in each way by each time, stacked up to everyone.

### `FitSurvival`

Function · [`survival/fit.py`](../src/modelling_toolkit/survival/fit.py)

```python
def FitSurvival(
    train: Dataset,
    engine: str = "cox",
    *,
    params: dict[str, Any] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> SurvivalModel: ...
```

Fit how fast things end for each row, or reload the fit if nothing has changed.

With several kinds of ending, each has a model of its own, and predictions allow for the others.

**Arguments**

- **`train`**: the training set. Its target says how each row ended and its exposure is its time,
  as in the result of [`MakeLifetimes`](#makelifetimes).
- **`engine`**: "cox" for hazard ratios, with no assumption about how risk moves over time.
  "weibull", "lognormal" or "loglogistic" for a curve that goes on past the data. Any
  engine of [`FitModel`](#fitmodel), such as "xgboost" or "glm + interactions", which is told the
  time passed and so can find effects that change with it. "mean" has no factors.
- **`params`**: `only` and `without` choose the features. "cox" and the curves take
  `prior_sd` (0.5 by default, None for no prior) and `straight`, which lists numeric
  features to keep as straight lines, or True for all. "cox" also takes `strata`
  (columns whose values each have a baseline of their own), `varies` (features whose
  effect may change over time) and `frailty` (a column whose groups share a risk that
  the features do not explain). Other engines take their usual settings.
- **`seed`**: the default is `settings.seed`. "cox" and the curves do not use it.
- **`force`**: ignore the cache.

### `SurvivalModel`

Class · [`survival/model.py`](../src/modelling_toolkit/survival/model.py) · From [`FitSurvival`](#fitsurvival)

How fast each row is expected to end, and in which way.

`terms` has what the model learned. For "cox" it gives hazard ratios against each feature's
most common level: 1.2 means ending 20% faster. For the curves it gives time ratios, where 1.2
means lasting 20% longer. Ranges are 95%.

**Values it holds**

```python
fingerprint: str
meta: dict[str, Any]
terms: pl.DataFrame
engine: str
causes: list[str]
```

**Members:** [`features`](#survivalmodelfeatures) · [`last`](#survivalmodellast) · [`predict`](#survivalmodelpredict) · [`expected_time`](#survivalmodelexpected_time) · [`rate_model`](#survivalmodelrate_model) · [`effects`](#survivalmodeleffects) · [`changes`](#survivalmodelchanges) · [`effect_over_time`](#survivalmodeleffect_over_time)

**Charts:** [`plot`](#survivalmodelplot) · [`plot_effect`](#survivalmodelplot_effect) · [`plot_over_time`](#survivalmodelplot_over_time) · [`plot_rows`](#survivalmodelplot_rows)

#### `SurvivalModel.features`

```python
features: list[str]
```

The columns that the model uses.

#### `SurvivalModel.last`

```python
last: float
```

The last time that can be predicted: that of the data, unless the model is a curve.

#### `SurvivalModel.predict`

```python
def predict(
    data: Dataset | pl.DataFrame | Any,
    at: float | Sequence[float],
    *,
    cause: str | None = None,
    passed: str | float | None = None,
) -> pl.DataFrame: ...
```

The chance that each row is still going after each time, with a column for each.

**Arguments**

- **`data`**: rows to score, as a Dataset or a raw frame.
- **`at`**: one time or several, from the start, or from now with `passed`.
- **`cause`**: an ending, to give the chance that the row has ended in that way instead.
- **`passed`**: how long each row has already lasted, as a column or one number. The chances
  are then for rows known to be still going.

#### `SurvivalModel.expected_time`

```python
def expected_time(
    data: Dataset | pl.DataFrame | Any,
    within: float | None = None,
    *,
    passed: str | float | None = None,
) -> pl.DataFrame: ...
```

How long each row is expected to last from now, counting at most `within`.

`mean` is the average time, and `half_by` the time by which there is an even chance of
having ended, which is empty if that is later than `within`. By default `within` is
the last time in the training data.

#### `SurvivalModel.rate_model`

```python
def rate_model(cause: str | None = None) -> Model: ...
```

The engine's own model of the rate of ending, for its importance and effects.

Only for engines of [`FitModel`](#fitmodel). Its `time_passed` feature is the time since the start.

#### `SurvivalModel.effects`

```python
def effects(cause: str | None = None) -> pl.DataFrame: ...
```

What each feature does, measured so that features can be compared.

A category has each level against its most common one. A number has its 90th percentile
against its 10th. The ratios are those of `terms`. A feature in `varies` has a row for
each period, `from` and `to`.

#### `SurvivalModel.changes`

```python
def changes(cause: str | None = None) -> pl.DataFrame: ...
```

Whether each feature's effect changes over time, which a hazard ratio cannot show.

`p_value` is how often a feature with a constant effect would seem to change this much by
chance. "all" tests every feature together. Only for "cox" without `varies`.

#### `SurvivalModel.effect_over_time`

```python
def effect_over_time(
    feature: str,
    cause: str | None = None,
    periods: int = 4,
) -> pl.DataFrame: ...
```

A feature's hazard ratio in each period of time, with the other effects held.

A number is compared at its 90th percentile against its 10th. A category has its three
most common levels against the usual one. A feature in `varies` has the effects that the
model uses, and any other is fitted again to the endings of each period. Only for "cox".

#### `SurvivalModel.plot`

```python
def plot(cause: str | None = None, **options: Unpack[ChartOptions]) -> Chart: ...
```

Chart [`effects`](#survivalmodeleffects): what each feature does, strongest first. Not for other engines.

#### `SurvivalModel.plot_effect`

```python
def plot_effect(
    feature: str,
    cause: str | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

What one feature does at every level. Only for "cox" and the curves.

#### `SurvivalModel.plot_over_time`

```python
def plot_over_time(
    feature: str,
    cause: str | None = None,
    periods: int = 4,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

Whether a feature's effect holds as time passes: [`effect_over_time`](#survivalmodeleffect_over_time).

#### `SurvivalModel.plot_rows`

```python
def plot_rows(
    rows: pl.DataFrame | Dataset | Any,
    names: Sequence[str] | None = None,
    *,
    cause: str | None = None,
    until: float | None = None,
    **options: Unpack[ChartOptions],
) -> Chart: ...
```

The chance that each of up to six rows is still going, or has ended in one way.

**Used inside the toolkit.** You should not need these members of `SurvivalModel`.

#### `SurvivalModel.of`

```python
@classmethod
def of(
    terms: pl.DataFrame,
    meta: dict[str, Any],
    hazards: list[Hazard],
    train: Dataset,
) -> SurvivalModel: ...
```

A model that has just been fitted, and is not kept.

#### `SurvivalModel.hazards`

```python
hazards: list[Hazard]
```

One for each ending.

#### `SurvivalModel.total_hazard`

```python
def total_hazard(
    frame: pl.DataFrame,
    times: np.ndarray,
    causes: Sequence[int],
    counting: bool = True,
) -> np.ndarray: ...
```

The hazard from the start to each time, for some endings together. For testing.

`times` is rows by times. What builds up between two times is how often a row would be
expected to end if it could repeat. Its total matches the actual number of endings if the
model is right, whatever is still going, which is what makes actual vs expected work.

#### `SurvivalModel.baseline`

```python
baseline: list[Hazard]
```

What tests measure against: one hazard for each ending, the same for every row.

### `CompareSurvival`

Function · [`survival/compare.py`](../src/modelling_toolkit/survival/compare.py)

```python
def CompareSurvival(
    train: Dataset,
    models: Sequence[str] | Mapping[str, Specification] = ("cox", "xgboost"),
    *,
    folds: int = 5,
    method: str = "auto",
    seed: int | None = None,
    force: bool = False,
) -> Comparison: ...
```

Compare survival models by cross-validation on the training set, or reload the results.

The result is the same as that of [`CompareModels`](#comparemodels), with the same tables and charts. Time is
cut into bands, so a model gains from knowing when a row will end as well as which rows end
first. A model with no factors is always included. With several kinds of ending, all of them
count.

**Arguments**

- **`train`**: the training set. The test and holdout sets are not needed.
- **`models`**: engines of [`FitSurvival`](#fitsurvival), or a dictionary of your own names, each with an engine
  or an `(engine, params)` pair, as in [`CompareModels`](#comparemodels).
- **`folds`**: how many times each model is fitted.
- **`method`**: "auto", "time", "group" or "random", as in [`SplitData`](#splitdata).
- **`seed`**: the default is `settings.seed`.
- **`force`**: ignore the cache.

### `EvaluateSurvival`

Function · [`survival/evaluate.py`](../src/modelling_toolkit/survival/evaluate.py)

```python
def EvaluateSurvival(
    model: SurvivalModel,
    data: Dataset,
    cause: str | None = None,
    *,
    final: bool = False,
) -> SurvivalEvaluation: ...
```

Measure a survival model on a dataset, normally the test set.

Rows still going are used too. The model gives the number of endings expected in the time that
each row was watched. The test compares the total with how many ended.

**Arguments**

- **`model`**: the result of [`FitSurvival`](#fitsurvival).
- **`data`**: the test set.
- **`cause`**: test one kind of ending. The default is all of them together.
- **`final`**: confirm that you mean to use the holdout set, as in [`EvaluateModel`](#evaluatemodel).

### `SurvivalEvaluation`

Class · [`survival/evaluate.py`](../src/modelling_toolkit/survival/evaluate.py) · From [`EvaluateSurvival`](#evaluatesurvival)

Actual and expected endings, with every comparison of [`Evaluation`](#evaluation) and some of its own.

An expected number of endings allows for how long each row was watched. Rates are relative to
a model without factors, so 2 is twice the average risk.

`metrics` adds `concordance`: how often, of two rows still going, the model picks the one
that ends first. Chance alone gives 0.5. It also adds `slope`, which is 1 if risks are as far
apart as the model says. Below 1, high risks are overstated and low ones understated, as in a
model that fits chance patterns.

**Values it holds**

```python
survival: SurvivalModel
cause: str | None
```

**Members:** [`ae_by_time`](#survivalevaluationae_by_time) · [`curves`](#survivalevaluationcurves)

**Charts:** [`plot`](#survivalevaluationplot) · [`plot_ae_by_time`](#survivalevaluationplot_ae_by_time) · [`plot_residuals`](#survivalevaluationplot_residuals)

**Inherited:** [`overall`](#evaluationoverall) · [`check_drift`](#evaluationcheck_drift) · [`ae_by`](#evaluationae_by) · [`ae_by_feature`](#evaluationae_by_feature) · [`lift`](#evaluationlift) · [`plot_ae_by_feature`](#evaluationplot_ae_by_feature) · [`plot_ae`](#evaluationplot_ae) · [`plot_ae_pair`](#evaluationplot_ae_pair) · [`ae_by_tail`](#evaluationae_by_tail) · [`plot_tails`](#evaluationplot_tails) · [`plot_tail_corrections`](#evaluationplot_tail_corrections) · [`ae_by_place`](#evaluationae_by_place) · [`plot_places`](#evaluationplot_places) · [`plot_over_time`](#evaluationplot_over_time) · [`plot_lift`](#evaluationplot_lift) · [`plot_calibration`](#evaluationplot_calibration) · [`plot_gini`](#evaluationplot_gini) · [`save_record`](#evaluationsave_record)

#### `SurvivalEvaluation.ae_by_time`

```python
def ae_by_time() -> pl.DataFrame: ...
```

Actual vs expected by time since the start, in bands with about as many endings each.

A trend here means that the model has the wrong shape over time.

#### `SurvivalEvaluation.curves`

```python
def curves(groups: int = 4) -> pl.DataFrame: ...
```

The share still going over time, actual and expected, for groups of predicted risk.

Group 1 has the lowest risk. With `cause`, it is the chance of having ended in that way.
`actual` is the Kaplan-Meier estimate with its 95% range, and `expected` averages the
model over those still being watched at each time, so both allow in the same way for rows
that are no longer watched. A curve stops when fewer than ten rows are left.

#### `SurvivalEvaluation.plot`

```python
def plot(groups: int = 4, **options: Unpack[ChartOptions]) -> Chart: ...
```

Chart [`curves`](#survivalevaluationcurves): whether each group of predicted risk lasts as long as expected.

#### `SurvivalEvaluation.plot_ae_by_time`

```python
def plot_ae_by_time(**options: Unpack[ChartOptions]) -> Chart: ...
```

Chart [`ae_by_time`](#survivalevaluationae_by_time), to see whether the model has the right shape over time.

#### `SurvivalEvaluation.plot_residuals`

```python
def plot_residuals(**options: Unpack[ChartOptions]) -> Chart: ...
```

Not for survival, where a row ends once at most. Use [`plot`](#survivalevaluationplot) or [`plot_ae_by_time`](#survivalevaluationplot_ae_by_time).

<!-- end -->

### Engine: cox

<!-- docstring: survival/cox.py -->

The Cox model: relative risks from who ended, among those who could have, at each time.

Rows may start late, stop and start again, or belong to strata with a baseline each. Ties are
handled by Efron's method. A normal prior on each effect pulls it towards no effect when there is
little data (credibility), as in the GLM. Everything is worked out from sums over the rows at risk
at each time, so that the cost grows with the number of rows and not with the number of pairs.

<!-- end -->

### Engines: weibull, lognormal and loglogistic

<!-- docstring: survival/accelerated.py -->

Accelerated failure time models: a curve for how long things last, stretched by the features.

Unlike the Cox model, the curve goes on past the data. If `z = (log t - eta) / sigma`, each curve
is given by its cumulative hazard in terms of z. The Weibull is also a proportional hazards model.

<!-- end -->

### How features enter these models

<!-- docstring: survival/design.py -->

Features as columns for the Cox and accelerated models, and their effects as a table.

Numeric features are piecewise-linear curves through the same knots as in the GLM, unless they are
asked for as straight lines. A category has a column for each level.

<!-- end -->

### How the rate of ending is stored

<!-- docstring: survival/hazards.py -->

The hazard of one kind of ending for any row and any time, whichever method it came from.

`Stepped` is a relative risk for each row times a baseline that steps up at each ending. The Cox
model gives one risk to a row, and an engine gives one for each band of time. `Smooth` is a curve
that goes on past the data.

<!-- end -->

## Possible causes

`SuggestCauses` shows which columns add information about the target, and which only move with those. Guide:
[Possible causes](causes.md).

```python
from modelling_toolkit import SuggestCauses

causes = SuggestCauses(train)
causes.drivers
causes.links
```

<!-- entry: SuggestCauses, Causes -->

### `SuggestCauses`

Function · [`causal/suggest.py`](../src/modelling_toolkit/causal/suggest.py)

```python
def SuggestCauses(
    train: Dataset,
    *,
    order: Order = (),
    objective: str = "auto",
    seed: int | None = None,
    force: bool = False,
) -> Causes: ...
```

Suggest possible causes of the target, and links between features.

These are suggestions to check, not proof. They assume that every feature was known before the
target, and that nothing missing from the data affects two of its columns at once.

**Arguments**

- **`train`**: the training set from [`SplitData`](#splitdata).
- **`order`**: what you know about timing, earliest first, such as `["Area", ["VehAge", "VehGas"], "BonusMalus"]`. A column cannot be caused by one that comes later. Columns that you
  leave out can go anywhere.
- **`objective`**: what kind of number the target is, as in [`FitModel`](#fitmodel).
- **`seed`**: the default is `settings.seed`.
- **`force`**: ignore the cache.

### `Causes`

Class · [`causal/suggest.py`](../src/modelling_toolkit/causal/suggest.py) · From [`SuggestCauses`](#suggestcauses)

What adds information about the target, and how the columns may affect one another.

`links` has one row for each pair that is linked even when all other columns are known:

* `cause` and `effect`, in the direction that most halves of the data settled on
* `link_stability`, the share of random halves of the data in which the link appears
* `arrow_stability`, the share in which the direction is also settled
* `direction`: "assumed" from timing, "strong", "likely", or "unsettled"
* `strength`, from 0 to 1, the share of the effect's variation that only this cause explains

Stability says how repeatable a finding is, not how likely it is to be a cause. A column that
stands in for something missing from the data can be perfectly stable.

**Values it holds**

```python
links: pl.DataFrame
meta: dict[str, Any]
```

**Members:** [`drivers`](#causesdrivers) · [`edges`](#causesedges)

**Charts:** [`plot`](#causesplot) · [`plot_drivers`](#causesplot_drivers)

#### `Causes.drivers`

```python
drivers: pl.DataFrame
```

One row per feature: how it relates to the target.

`role` is "direct" if it adds information whatever else is known, "indirect" if it may
act through a direct one, "related" if it predicts the target alone but only
by moving with the direct ones, and "none" if there is no sign of a relationship.
`through` names the direct ones that it is linked to.

#### `Causes.edges`

```python
edges: list[tuple[str, str]]
```

The graph as (cause, effect) pairs without cycles, for a Bayesian network.

These are the rows of `links`, including those whose direction is unsettled.

#### `Causes.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

Draw the graph. `options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Causes.plot_drivers`

```python
def plot_drivers(**options: Unpack[ChartOptions]) -> Chart: ...
```

Draw how much each feature says about the target, and how repeatable that is.

<!-- end -->

### How the search works

<!-- docstring: causal/graph.py -->

Find the graph of direct links that best explains a table, and which way its arrows must point.

A graph is scored by how well each column is predicted by its parents, less a cost for each extra
parameter. Everything is computed from one covariance matrix, so the cost of a search does not
depend on the number of rows.

The search is the best order score search (BOSS) of Andrews et al. (2023): move one column at a time
to its best place in an order of causes before effects, choosing parents among the earlier columns.

Several graphs can fit equally well, for example `a -> b` and `b -> a`. `settled_arrows` keeps
only the arrows that all of them share.

<!-- end -->

How columns become numbers for it:

<!-- docstring: causal/encode.py -->

Summarise a table for the graph search: shapes of each column, and how they vary together.

A number becomes three curves of its rank (the first three Legendre polynomials). Curved
relationships are then found, and a few extreme values have no extra influence. A category becomes
one column for each common level.

<!-- end -->

## The effect of a change

`MeasureChange` compares what happened after a change with what would have happened without it. Guide:
[Measure a change](change.md).

```python
from modelling_toolkit import LoadData, MeasureChange

data = LoadData("motor.csv", target="Claims", exposure="Exposure", time="StartDate")
effect = MeasureChange(data, "2023-01-15", affected={"Region": "R24"})
effect.effect, effect.low, effect.high
```

<!-- entry: MeasureChange, ChangeEffect -->

### `MeasureChange`

Function · [`causal/change.py`](../src/modelling_toolkit/causal/change.py)

```python
def MeasureChange(
    data: Dataset,
    since: date | str | float,
    affected: dict[str, Value | Sequence[Value]] | None = None,
    *,
    method: str = "auto",
    unit: str | None = None,
    period: str = "month",
    objective: str = "auto",
    seed: int | None = None,
    force: bool = False,
) -> ChangeEffect: ...
```

Measure how much a change moved the target, against what would have happened without it.

**Arguments**

- **`data`**: the result of [`LoadData`](#loaddata) or [`CleanData`](#cleandata), with a time column. Do not split it: the
  periods before and after the change are both needed.
- **`since`**: when the change began, such as `"2024-07-01"`, or a value of a time column of
  numbers. Rows from then on count as after it.
- **`affected`**: who it affected, such as `{"State": "QLD"}` or `{"State": ["QLD", "NSW"]}`.
  Everyone else is the comparison. Leave it out if the change affected everyone.
- **`method`**: "difference_in_differences" compares the movement of the affected group with
  that of the others, and is the default with `affected`. "synthetic_control" compares
  it with the mix of others that moved most like it before. "interrupted_time_series"
  continues its own trend and season, and is the only choice without `affected`.
- **`unit`**: the column whose values each move on their own, such as a broker or a region. By
  default it is the column in `affected` if that has enough values, or else the
  customer.
- **`period`**: "day", "week", "month", "quarter" or "year". Not used if the time column holds
  numbers.
- **`objective`**: what kind of number the target is, as in [`FitModel`](#fitmodel). The effect is a percentage
  for "poisson", "gamma" and "tweedie", and a difference for "gaussian" and "binary".
- **`seed`**: the default is `settings.seed`.
- **`force`**: ignore the cache.

### `ChangeEffect`

Class · [`causal/change.py`](../src/modelling_toolkit/causal/change.py) · From [`MeasureChange`](#measurechange)

The effect of a change on the affected group, with a 95% range from `low` to `high`.

`effect` is a share, so -0.1 is 10% lower, if `is_ratio` is true. Otherwise it is a
difference in the average of the target.

`periods` has the actual and expected rate of the affected group in each period. Since the
change, `expected_low` and `expected_high` are the 95% range of what one period would have
been without it, and `so_far_low` and `so_far_high` that of the effect up to that period.

**Values it holds**

```python
periods: pl.DataFrame
meta: dict[str, Any]
effect: float
low: float
high: float
is_ratio: bool
```

**Members:** [`total`](#changeeffecttotal) · [`comparison`](#changeeffectcomparison) · [`build_up`](#changeeffectbuild_up) · [`is_clear`](#changeeffectis_clear) · [`check_failed`](#changeeffectcheck_failed) · [`describe`](#changeeffectdescribe)

**Charts:** [`plot`](#changeeffectplot) · [`plot_build_up`](#changeeffectplot_build_up) · [`plot_check`](#changeeffectplot_check) · [`plot_comparison`](#changeeffectplot_comparison)

#### `ChangeEffect.total`

```python
total: float
```

Actual less expected since the change, in units of the target, such as claims.

#### `ChangeEffect.comparison`

```python
comparison: pl.DataFrame | None
```

How much each comparison group counts for in a synthetic control, largest first.

#### `ChangeEffect.build_up`

```python
build_up: pl.DataFrame
```

The gap between actual and expected in each period, and the gap so far since the change.

Gaps are in units of the target, such as claims, so they add up. If the target is an
average, `gap` is a difference in it, and `so_far` is the average difference. The
ranges are 95%. That of the gap so far is empty until there is something to count.

#### `ChangeEffect.is_clear`

```python
is_clear: bool
```

Whether the 95% range excludes "no effect".

#### `ChangeEffect.check_failed`

```python
check_failed: bool
```

Whether the check found an effect before the change, when there was none to find.

#### `ChangeEffect.plot`

```python
def plot(**options: Unpack[ChartOptions]) -> Chart: ...
```

Draw actual against expected over time. `options` are the same for every chart.

#### `ChangeEffect.plot_build_up`

```python
def plot_build_up(**options: Unpack[ChartOptions]) -> Chart: ...
```

Draw the gap in each period, and how it added up since the change.

#### `ChangeEffect.plot_check`

```python
def plot_check(**options: Unpack[ChartOptions]) -> Chart: ...
```

Draw the effect beside the check, which looks for one before there was any change.

#### `ChangeEffect.plot_comparison`

```python
def plot_comparison(**options: Unpack[ChartOptions]) -> Chart: ...
```

Draw how much each group counts for in a synthetic control.

#### `ChangeEffect.describe`

```python
def describe(numbers: dict[str, float] | None = None) -> str: ...
```

An effect and its range in words. The default is the effect of the change.

<!-- end -->

### What the methods share

<!-- docstring: causal/effect.py -->

What would have happened without a change, by three methods, and how uncertain that is.

Each method takes a table of totals by unit and period, and returns what it expects for the affected
units together. The effect is the actual total after the change against the expected one. It is a
ratio when the target cannot be negative, so that a trend or a season moves every unit by the same
percentage, and otherwise a difference in the average.

<!-- end -->

### Method: difference_in_differences

<!-- docstring: causal/effect.py:difference_in_differences -->

Expect each unit to stay at its own level before the change, and to move as the comparison
units did.

The spread of single units around their group says how far apart two groups drift by chance.

<!-- end -->

### Method: synthetic_control

<!-- docstring: causal/effect.py:synthetic_control -->

The mix of comparison units that moved most like the affected ones before the change.

Units are compared by movement around their own level, so the affected ones can be the highest
or lowest. Uncertainty comes from treating each comparison unit as if it had been affected.

<!-- end -->

### Method: interrupted_time_series

<!-- docstring: causal/effect.py:interrupted_time_series -->

The trend and season before the change, carried on.

The range allows for error in the trend, and for good or bad runs that last several periods.

<!-- end -->

## Forecasting

`ForecastSeries` forecasts a total or a rate over time, and tests itself on past periods. Guide:
[Forecasting](forecasting.md).

```python
from modelling_toolkit import ForecastSeries, LoadData

forecast = ForecastSeries(LoadData("crashes.csv", target="Crashes"))
forecast.table
forecast.scores
```

<!-- entry: ForecastSeries, Forecast -->

### `ForecastSeries`

Function · [`forecasting/forecast.py`](../src/modelling_toolkit/forecasting/forecast.py)

```python
def ForecastSeries(
    data: Dataset,
    horizon: int | None = None,
    *,
    by: str | Sequence[str] = (),
    every: str | None = None,
    methods: str | Sequence[str] = ("ets", "arima", "theta"),
    level: float = 0.9,
    combine: str = "sum",
    gaps: str | None = None,
    drop_partial: bool = True,
    force: bool = False,
) -> Forecast: ...
```

Forecast the target over time, and test the same methods on the latest periods.

Rows are added up in each period. If the data has an exposure, the forecast is the target per
unit of exposure.

**Arguments**

- **`data`**: from [`LoadData`](#loaddata), with a target and a time column.
- **`horizon`**: how many periods to forecast. The default is about a year, or 4 weeks of days.
- **`by`**: columns that separate one series from another, such as "State".
- **`every`**: the length of a period: "day", "week", "month", "quarter" or "year", or "1d", "1w",
  "1mo", "1q" or "1y". Inferred by default.
- **`methods`**: any of "ets", "arima", "theta" and "chronos". With several, the forecast is
  their median.
- **`level`**: how often the actual value should fall in the range.
- **`combine`**: "sum" to add up the rows in a period, or "mean" to average them.
- **`gaps`**: "zero" or "interpolate", for periods without rows. By default they are zero if rows
  are being added up or other series have that period, and otherwise lie between their
  neighbours.
- **`drop_partial`**: leave out a first or last period that the data only partly covers.
- **`force`**: ignore the cache.

### `Forecast`

Class · [`forecasting/forecast.py`](../src/modelling_toolkit/forecasting/forecast.py) · From [`ForecastSeries`](#forecastseries)

A forecast for each series, and how the same methods did on past periods.

`table` has the `forecast` for each period, which is named by its first day, and the
`low` and `high` ends of its range. `history` has the values it was made from. `past`
has what each method forecast in the tests on past periods, beside what happened. Those
forecasts used only the values up to `known_to`.

**Values it holds**

```python
meta: dict[str, Any]
past: pl.DataFrame
table: pl.DataFrame
history: pl.DataFrame
```

**Members:** [`scores`](#forecastscores)

**Charts:** [`plot`](#forecastplot) · [`plot_past`](#forecastplot_past) · [`plot_methods`](#forecastplot_methods) · [`plot_season`](#forecastplot_season) · [`plot_series`](#forecastplot_series)

#### `Forecast.scores`

```python
scores: pl.DataFrame
```

How each method did in the tests on past periods, best first.

`error` is the average miss as a share of the average actual value. `inside` is the
share of actual values within the range. "repeat" is a forecast that repeats the last
season.

#### `Forecast.plot`

```python
def plot(*series: Any, **options: Unpack[ChartOptions]) -> Chart: ...
```

Draw the history, forecast and range.

With several series, name one by its value in each `by` column: `plot("NSW")`.
`options` are the same for every chart. See [docs/charts.md](charts.md).

#### `Forecast.plot_past`

```python
def plot_past(*series: Any, **options: Unpack[ChartOptions]) -> Chart: ...
```

Draw the forecasts of the past tests over what happened. Name a series as in [`plot`](#forecastplot).

#### `Forecast.plot_methods`

```python
def plot_methods(*series: Any, **options: Unpack[ChartOptions]) -> Chart: ...
```

Rank the methods by how far they missed in the past tests.

With several series, it covers all of them unless you name one.

#### `Forecast.plot_season`

```python
def plot_season(*series: Any, **options: Unpack[ChartOptions]) -> Chart: ...
```

Draw one line for each year, or each week of days, to show the pattern within it.

`highlight=2020` highlights a year. Name a series as in [`plot`](#forecastplot).

#### `Forecast.plot_series`

```python
def plot_series(*, relative: bool = False, **options: Unpack[ChartOptions]) -> Chart: ...
```

Draw the series side by side on one scale, with the largest forecast first.

**Arguments**

- **`relative`**: draw each as a percentage of its own average over the last year (or week,
  for days), so that small series can be compared with large ones. Those forecast to
  grow the most come first.
- **`options`**: the same for every chart. See [docs/charts.md](charts.md). `highlight=` also brings in a
  series that there was no room for.

<!-- end -->

### Method: ets

<!-- docstring: forecasting/methods.py:ets -->

Exponential smoothing, with the kind of error, trend and season chosen by AICc.

<!-- end -->

### Method: arima

<!-- docstring: forecasting/methods.py:arima -->

ARIMA, with its orders chosen by a stepwise search on AICc.

<!-- end -->

### Method: theta

<!-- docstring: forecasting/methods.py:theta -->

Theta, which averages a long-run trend with recent changes.

<!-- end -->

### Method: chronos

<!-- docstring: forecasting/methods.py:chronos -->

Chronos-2, a network trained by Amazon on many other series. It finds the season itself.

<!-- end -->

### How forecasts are combined

<!-- docstring: forecasting/methods.py:combine -->

The median forecast, within the widest range.

The methods' own ranges are too narrow, because each assumes that its model is the right one.

<!-- end -->

The forecast that they are compared with:

<!-- docstring: forecasting/methods.py:repeat -->

A forecast that repeats the last season. A useful forecast should beat it.

<!-- end -->

## Charts

Every method called `plot`, or that starts with `plot_`, returns a `Chart` and takes the same options. Guide:
[Charts](charts.md), with a picture of [every chart](charts.md#every-chart-by-question).

```python
chart = results.plot_ae("DrivAge", title="Claims by driver age", size="slide")
chart.save("age.png")
chart.table  # the numbers behind it
```

`write_page` is imported from `modelling_toolkit.charts.html`.

<!-- entry: Chart, ChartOptions, write_page -->

### `Chart`

Class · [`charts/chart.py`](../src/modelling_toolkit/charts/chart.py)

A chart that shows itself in a notebook.

* [`save(path)`](#chartsave): write a .png at 300 dpi, or .svg, .pdf or .html
* `table`: the numbers behind it
* [`alt`](#chartalt): a description for people who cannot see it
* [`figure`](#chartfigure): the matplotlib figure, to change anything else

**Values it holds**

```python
options: Options
palette
table: pl.DataFrame
title: str
subtitle: str
source: str
zoom: bool
tips: list[Tip]
panels: list[Axes]
```

**Members:** [`alt`](#chartalt) · [`figure`](#chartfigure) · [`save`](#chartsave) · [`savefig`](#chartsavefig) · [`svg`](#chartsvg)

#### `Chart.alt`

```python
alt: str
```

A description for people who cannot see the chart.

#### `Chart.figure`

```python
figure: Figure
```

The matplotlib figure, to change anything that has no option.

#### `Chart.save`

```python
def save(path: str | Path, *, dpi: float = 300) -> Path: ...
```

Write the chart, in the format that the name ends with.

`.png` suits reports and slides. `.svg` and `.pdf` stay sharp at any size. `.html`
opens in any browser without the internet, and shows the numbers behind each point.

#### `Chart.savefig`

```python
def savefig(target: Any, **settings: Any) -> None: ...
```

Like matplotlib's, at 300 dpi unless you say otherwise.

#### `Chart.svg`

```python
def svg() -> str: ...
```

The chart as SVG, with its description inside.

**Used inside the toolkit.** You should not need these members of `Chart`.

#### `Chart.name`

```python
def name(column: Any) -> str: ...
```

The readable name of a column, model, method or group.

#### `Chart.is_lit`

```python
def is_lit(name: Any) -> bool: ...
```

Whether a group keeps its colour. All do unless `highlight=` names some.

#### `Chart.colour`

```python
def colour(name: Any, colour: str) -> str: ...
```

`colour`, or grey if `highlight=` names other groups.

#### `Chart.tip`

```python
def tip(
    panel: Axes,
    x: Any,
    y: Any,
    lines: Sequence[str],
    *,
    width: float | None = None,
    height: float | None = None,
) -> None: ...
```

Say what web pages show at a point, given in the panel's units. The first line is bold.

Points answer to the nearest pointer. Bars and cells answer over their `width` and
`height`, which are centred on the point.

#### `Chart.before_layout`

```python
def before_layout(step: Callable[[], None]) -> None: ...
```

Run a step once the panels have a size, before the final layout. For `axes.py`.

#### `Chart.after_layout`

```python
def after_layout(step: Callable[[], None]) -> None: ...
```

Run a step once every panel is in its final place. For `marks.py`.

#### `Chart.text_width`

```python
def text_width(text: str, size: float = 9.5, weight: str = "normal") -> float: ...
```

How wide a line of text will be, in inches.

#### `Chart.wrap`

```python
def wrap(text: str, width: float, size: float = 9.5, weight: str = "normal") -> str: ...
```

Break text into lines no wider than `width`, in inches.

### `ChartOptions`

Class · [`charts/options.py`](../src/modelling_toolkit/charts/options.py)

Options for any chart.

- **`title, subtitle`**: replace the words. `""` removes them.
- **`highlight`**: the bands, groups, years or methods to keep in colour. The rest turn grey.
- **`size`**: "page", "slide", "wide", or a width and height in inches.
- **`labels`**: readable names, such as `{"DrivAge": "Driver age"}`.

**Values it holds**

```python
title: str
subtitle: str
highlight: Any
size: Literal["page", "slide", "wide"] | tuple[float, float]
labels: Mapping[str, str]
```

### `write_page`

Function · [`charts/html.py`](../src/modelling_toolkit/charts/html.py)

```python
def write_page(
    path: str | Path,
    charts: Mapping[str, Chart],
    *,
    title: str,
    intro: str = "",
    notes: Mapping[str, str] | None = None,
    choose: bool = False,
) -> Path: ...
```

Write one or more charts to a single .html file.

**Arguments**

- **`charts`**: a name for each chart. Names show if there is more than one.
- **`title`**: names the browser tab, and heads the page if there is more than one chart.
- **`intro`**: a sentence or two under the title.
- **`notes`**: a few words about each chart, by name.
- **`choose`**: show one chart at a time, picked from a list, instead of all of them.

<!-- end -->

## Settings, messages and saved results

```python
from modelling_toolkit import cache_info, quiet, settings, show

settings.seed = 7
with quiet():
    model = FitModel(train, "glm")
show(model.terms)  # every row and column
cache_info()
```

Two environment variables set folders before Python starts: `MODELLING_TOOLKIT_CACHE` for `settings.cache_dir`, and
`MODELLING_TOOLKIT_ENGINES` for `settings.engines_dir`.

<!-- entry: settings, quiet, show, cache_info, clear_cache -->

### `settings`

Object · [`core/settings.py`](../src/modelling_toolkit/core/settings.py)

Mutable settings, shared through the `settings` instance.

- **`cache_dir`**: where saved results are stored. Resolved to an absolute path on import, so a later
  change of working directory does not split the cache.
- **`engines_dir`**: a folder of your own engines, one to a file. See [docs/engines.md](engines.md).
- **`seed`**: default seed for anything random.
- **`verbose`**: print what each stage inferred and whether it came from the cache.
- **`chart_colours`**: your own colours for every chart, as a list such as `["#1f6fd0", "#dd5a1c"]`,
  or by name. Names and order: actual, expected, second, fourth, exposure.
- **`chart_font`**: the name of an installed font, or the path of a .ttf or .otf file.
- **`chart_labels`**: readable names for every chart, such as `{"DrivAge": "Driver age"}`.

**Values it holds**

```python
cache_dir: Path | str = field(default_factory=_default_cache_dir)
engines_dir: Path | str | None = field(default_factory=_default_engines_dir)
seed: int = 42
verbose: bool = True
chart_colours: dict[str, str] | list[str] = field(default_factory=dict)
chart_font: str | None = None
chart_labels: dict[str, str] = field(default_factory=dict)
```

### `quiet`

Function · [`core/settings.py`](../src/modelling_toolkit/core/settings.py)

```python
def quiet() -> Iterator[None]: ...
```

Hide the messages of every step inside a `with quiet():` block.

Read them once first: a line that starts "Decision needed" is easy to miss here.

### `show`

Function · [`core/show.py`](../src/modelling_toolkit/core/show.py)

```python
def show(*items: Any, rows: int | None = None) -> None: ...
```

Print every column and row of a table, or draw a chart. Pass several to see them in order.

polars would leave some columns and rows out to fit the screen.

**Arguments**

- **`items`**: tables, such as `model.terms` or `results.ae_by("DrivAge")`, and charts, such as
  `results.plot_lift()`. A chart is drawn in a notebook or a VS Code cell. Elsewhere it
  can only be named, so save it.
- **`rows`**: print only this many of each table, from the top.

### `cache_info`

Function · [`core/cache.py`](../src/modelling_toolkit/core/cache.py)

```python
def cache_info() -> pl.DataFrame: ...
```

List saved results with their size and age, largest first.

Remains of interrupted writes are listed under the stage "(interrupted)".

### `clear_cache`

Function · [`core/cache.py`](../src/modelling_toolkit/core/cache.py)

```python
def clear_cache(stage: str | None = None, *, older_than_days: float = 0) -> int: ...
```

Delete saved results, optionally for one stage or above an age. Returns the count.

Clearing every stage also removes the remains of interrupted writes.

<!-- end -->

## Writing your own engine

An engine can live in your own folder or a notebook. It then works with every function that takes an engine name. Guide, with
a full example: [Your own engines](engines.md).

```python
from modelling_toolkit.models.boosting import Boosting
from modelling_toolkit.models.engines import Engine, Fitted, Task, engine
```

<!-- entry: engine, Engine, Task, Fitted, Boosting -->

### `engine` decorator

Function · [`models/engines/__init__.py`](../src/modelling_toolkit/models/engines/__init__.py)

```python
def engine(name: str) -> Callable[[type[Engine]], type[Engine]]: ...
```

Register an engine, and add interactions and directions unless it handles them itself.

### `Engine`

Class · [`models/engines/__init__.py`](../src/modelling_toolkit/models/engines/__init__.py) · From [`engine`](#engine-decorator)

What the rest of the toolkit needs to know about a modelling library.

**Values it holds**

```python
# Packages, by the names pip knows them by, whose upgrade should refresh cached results
libraries: tuple[str, ...] = ()
# For engines that are slow to score: the most rows to predict while searching for features, or
# to work out training figures on
checked_rows: int | None = None
# True if the engine matches the total itself, so that ``FitModel`` leaves the total alone
matches_total = False
# Cheaper settings, for the extra fits that ``+ features``, ``+ interactions`` and ``+ tuning``
# need
quick: dict[str, Any] = {}
# The settings that ``+ tuning`` searches, and the range of each
tunable: dict[str, Range] = {}
# What it is good for, in at most 30 characters, for ``list_engines``
suits = ""
# True if its ``terms`` can be read as a rating table
readable = False
# The extra in pyproject.toml that installs ``libraries``, if they are optional
extra: str | None = None
# True if the engine reads ``params["interactions"]`` itself. Otherwise ``WithInteractions``
# takes that setting out and corrects the engine's predictions.
own_interactions = False
# True if the engine keeps to ``task.monotone`` itself. Otherwise ``KeepsDirections`` corrects
# its predictions, which takes longer.
keeps_directions = False
# True if the engine splits columns itself, and so has no use for averages of the target
trees = False
# True if the engine can add to ``Task.start``. It is then given one for a yes or no target when
# it corrects another model. Its own prediction must leave the start out.
can_start = False
# A fingerprint of the code of an engine from outside the toolkit, set when it is registered
source = ""
# The engines that this one is made of, for a combination such as "glm then xgboost"
parts: Sequence[Any] = ()
```

**Members:** [`depends_on`](#enginedepends_on) · [`settings`](#enginesettings) · [`unknown_settings`](#engineunknown_settings) · [`check_params`](#enginecheck_params) · [`fit`](#enginefit) · [`predict`](#enginepredict)

#### `Engine.depends_on`

```python
depends_on: tuple[str, ...]
```

Every package that can change a result.

#### `Engine.settings`

```python
def settings() -> Iterable[str] | None: ...
```

Every setting that `params` may have, so that a misspelt one is caught before fitting.

None leaves it to [`fit`](#enginefit) to refuse those it does not know.

#### `Engine.unknown_settings`

```python
def unknown_settings(params: dict[str, Any]) -> list[str]: ...
```

Those of `params` that would do nothing or stop the fit.

#### `Engine.check_params`

```python
def check_params(params: dict[str, Any]) -> None: ...
```

Raise `ValueError` if the engine cannot be used with these settings at all.

#### `Engine.fit`

```python
def fit(task: Task) -> Fitted: ...
```

Fit to the rows of `task`. What it returns is saved and given to [`predict`](#enginepredict).

#### `Engine.predict`

```python
def predict(
    state: bytes,
    inputs: Inputs,
    encoding: Encoding,
    objective: Objective,
) -> np.ndarray: ...
```

Expected target per unit of exposure, on the scale the engine was given.

### `Task`

Class · [`models/engines/__init__.py`](../src/modelling_toolkit/models/engines/__init__.py)

Everything an engine needs to fit.

**Values it holds**

```python
inputs: Inputs
encoding: Encoding
target_name: str
target: np.ndarray
weight: np.ndarray
objective: Objective
# Marks rows for early stopping, if an engine wants them. Folds 0 to 4 are different rows,
# unless the data has dates, when it is always the latest.
validation: Callable[..., np.ndarray]
params: dict[str, Any]
seed: int
averaged: bool = False  # True if this is one of several fits to average
# Features that may only move the prediction one way: 1 to raise it, -1 to lower it. An engine
# that sets ``keeps_directions`` must do so. Others are corrected.
monotone: dict[str, int] = field(default_factory=dict)
# A linear predictor for the model to add to, for engines with ``can_start``
start: np.ndarray | None = None
```

**Members:** [`take`](#tasktake)

#### `Task.take`

```python
def take(rows: np.ndarray) -> Task: ...
```

The same task on the marked rows only.

### `Fitted`

Class · [`models/engines/__init__.py`](../src/modelling_toolkit/models/engines/__init__.py) · From [`Boosting.fit_once`](#boostingfit_once), [`Engine.fit`](#enginefit)

An engine's result.

- **`state`**: whatever `predict` needs, in a format that is safe to load (never a pickle).
- **`terms`**: a table that explains the model, such as relativities or importance.
- **`info`**: settings worth reporting.
- **`notes`**: decisions made while fitting, to announce with the model.

**Values it holds**

```python
state: bytes
terms: pl.DataFrame
info: dict[str, Any] = field(default_factory=dict)
notes: list[str] = field(default_factory=list)
```

### `Boosting`

Class · [`models/boosting.py`](../src/modelling_toolkit/models/boosting.py)

Fits a library several times and averages the predictions.

Each fit has its own seed and, unless the data has dates, its own fifth of the rows for early
stopping. A library provides [`fit_once`](#boostingfit_once) and [`predict_once`](#boostingpredict_once).

**Values it holds**

```python
rounds = "n_estimators"  # the setting that fixes the length of training
quick = {"fits": 1}  # enough to show what the engine misses
```

**Members:** [`library_settings`](#boostinglibrary_settings) · [`fit_once`](#boostingfit_once) · [`predict_once`](#boostingpredict_once)

**Inherited:** [`depends_on`](#enginedepends_on) · [`settings`](#enginesettings) · [`unknown_settings`](#engineunknown_settings) · [`check_params`](#enginecheck_params) · [`fit`](#enginefit) · [`predict`](#enginepredict)

#### `Boosting.library_settings`

```python
def library_settings() -> set[str] | None: ...
```

The names that the library itself takes. None if it cannot say.

#### `Boosting.fit_once`

```python
def fit_once(task: Task) -> Fitted: ...
```

One of the fits to average, as [`Engine.fit`](#enginefit) would do it.

#### `Boosting.predict_once`

```python
def predict_once(
    state: bytes,
    inputs: Inputs,
    encoding: Encoding,
    objective: Objective,
) -> np.ndarray: ...
```

Predictions from one fit, as [`Engine.predict`](#enginepredict) would give them.

<!-- end -->

### How your engines are found

<!-- docstring: models/private.py -->

Engines kept outside the toolkit: in the folder `settings.engines_dir`, or in a notebook.

The folder is read when an engine that is not part of the toolkit is asked for, and again when a
file in it has changed. An engine keeps a fingerprint of the code it was loaded from, which is part
of the key of every cached result, so editing it refits.

<!-- end -->

## Index

<!-- index -->

| Name | What it says first | Chapter |
| --- | --- | --- |
| [`AdjustAmounts`](#adjustamounts) | Make amounts from different years comparable, before a model is fitted to them. | [Preparing policies and claims](#preparing-policies-and-claims) |
| [`Boosting`](#boosting) | Fits a library several times and averages the predictions. | [Writing your own engine](#writing-your-own-engine) |
| [`Build`](#build) | What each step of [`BuildModel`](#buildmodel) returned, so that you can inspect any step or continue from it. | [The whole process in one call](#the-whole-process-in-one-call) |
| [`BuildModel`](#buildmodel) | Load, clean and split the data, compare models, then fit and test the best one. | [The whole process in one call](#the-whole-process-in-one-call) |
| [`cache_info`](#cache_info) | List saved results with their size and age, largest first. | [Settings, messages and saved results](#settings-messages-and-saved-results) |
| [`Causes`](#causes) | What adds information about the target, and how the columns may affect one another. | [Possible causes](#possible-causes) |
| [`ChangeEffect`](#changeeffect) | The effect of a change on the affected group, with a 95% range from `low` to `high`. | [The effect of a change](#the-effect-of-a-change) |
| [`Chart`](#chart) | A chart that shows itself in a notebook. | [Charts](#charts) |
| [`ChartOptions`](#chartoptions) | Options for any chart. | [Charts](#charts) |
| [`CleanData`](#cleandata) | Clean a loaded dataset. | [Loading and splitting data](#loading-and-splitting-data) |
| [`clear_cache`](#clear_cache) | Delete saved results, optionally for one stage or above an age. | [Settings, messages and saved results](#settings-messages-and-saved-results) |
| [`Combined`](#combined) | The total of several risks. | [Risks that move together](#risks-that-move-together) |
| [`CombineRisks`](#combinerisks) | Add risks up, allowing for how far they move together. | [Risks that move together](#risks-that-move-together) |
| [`CompareLinks`](#comparelinks) | Fit the same GLM with several links, and see which one the data prefers. | [Transforms and links](#transforms-and-links) |
| [`CompareModels`](#comparemodels) | Compare models by cross-validation on the training set, or reload the results. | [Fitting and comparing models](#fitting-and-comparing-models) |
| [`CompareSurvival`](#comparesurvival) | Compare survival models by cross-validation on the training set, or reload the results. | [How long things last](#how-long-things-last) |
| [`Comparison`](#comparison) | Predictions by several models for the same unseen rows, and ways to compare them. | [Fitting and comparing models](#fitting-and-comparing-models) |
| [`Copula`](#copula) | How columns move together. | [Risks that move together](#risks-that-move-together) |
| [`Dataset`](#dataset) | A table plus the roles of its columns and a fingerprint of its contents. | [Loading and splitting data](#loading-and-splitting-data) |
| [`Drift`](#drift) | What has changed since an earlier test. `advice` is "keep", "rescale" or "refit". | [Testing models](#testing-models) |
| [`engine`](#engine-decorator) | Register an engine, and add interactions and directions unless it handles them itself. | [Writing your own engine](#writing-your-own-engine) |
| [`Engine`](#engine) | What the rest of the toolkit needs to know about a modelling library. | [Writing your own engine](#writing-your-own-engine) |
| [`EstimateReserves`](#estimatereserves) | Estimate what is still to be paid on claims that have already happened. | [Reserving](#reserving) |
| [`EstimateRuin`](#estimateruin) | Work out the chance that claims use up the premiums and the capital. | [Capital and ruin](#capital-and-ruin) |
| [`EstimateSurvival`](#estimatesurvival) | Estimate how many are still going after each time, allowing for those not yet ended. | [How long things last](#how-long-things-last) |
| [`EvaluateModel`](#evaluatemodel) | Measure a model on a dataset, normally the test set. | [Testing models](#testing-models) |
| [`EvaluateSurvival`](#evaluatesurvival) | Measure a survival model on a dataset, normally the test set. | [How long things last](#how-long-things-last) |
| [`Evaluation`](#evaluation) | Actual and expected values with ways to compare them. | [Testing models](#testing-models) |
| [`Exclusion`](#exclusion) | Why a column is kept out of the model. | [Loading and splitting data](#loading-and-splitting-data) |
| [`FitCopula`](#fitcopula) | Fit how columns move together, apart from how each one is spread. | [Risks that move together](#risks-that-move-together) |
| [`FitMarkov`](#fitmarkov) | Estimate the chance or rate of each move, and test whether a Markov chain suits the data. | [Moves between states](#moves-between-states) |
| [`FitModel`](#fitmodel) | Fit a model, or reload it if nothing has changed. | [Fitting and comparing models](#fitting-and-comparing-models) |
| [`FitQuantiles`](#fitquantiles) | Fit a model for each quantile of an amount, or reload them if nothing has changed. | [Quantiles](#quantiles) |
| [`FitSeverity`](#fitseverity) | Fit a curve to claim sizes, with a separate tail for large claims. | [Claim sizes](#claim-sizes) |
| [`FitSurvival`](#fitsurvival) | Fit how fast things end for each row, or reload the fit if nothing has changed. | [How long things last](#how-long-things-last) |
| [`Fitted`](#fitted) | An engine's result. | [Writing your own engine](#writing-your-own-engine) |
| [`FitTransform`](#fittransform) | Learn a transform from values, such as one that makes them close to normal. | [Transforms and links](#transforms-and-links) |
| [`Forecast`](#forecast) | A forecast for each series, and how the same methods did on past periods. | [Forecasting](#forecasting) |
| [`ForecastSeries`](#forecastseries) | Forecast the target over time, and test the same methods on the latest periods. | [Forecasting](#forecasting) |
| [`LinkComparison`](#linkcomparison) | How well each link fits, on the rows that the models were fitted to. | [Transforms and links](#transforms-and-links) |
| [`list_engines`](#list_engines) | Every engine, what it is good for, and how to install the ones that are not yet. | [Fitting and comparing models](#fitting-and-comparing-models) |
| [`LoadData`](#loaddata) | Load a data file (or a polars or pandas frame) and work out what its columns are for. | [Loading and splitting data](#loading-and-splitting-data) |
| [`LoadModel`](#loadmodel) | Read a model written by `save`, such as one from [`FitModel`](#fitmodel) or [`MultiplyModels`](#multiplymodels). | [Fitting and comparing models](#fitting-and-comparing-models) |
| [`MakeChain`](#makechain) | A Markov chain from chances or rates that you already have, with no data to fit. | [Moves between states](#moves-between-states) |
| [`MakeExposure`](#makeexposure) | Cut each policy, loan or person into periods, to model how often something happens. | [Preparing policies and claims](#preparing-policies-and-claims) |
| [`MakeLifetimes`](#makelifetimes) | Work out how long each row lasted, whether it had ended, and when it was first seen. | [How long things last](#how-long-things-last) |
| [`MakeTransitions`](#maketransitions) | Turn records of states, such as the status of a claim, into moves between them. | [Moves between states](#moves-between-states) |
| [`MakeTriangles`](#maketriangles) | Turn claims data into triangles of paid cost, incurred cost and number of claims. | [Reserving](#reserving) |
| [`MarkovChain`](#markovchain) | The chance or rate of each move, and what follows from them. | [Moves between states](#moves-between-states) |
| [`MeasureChange`](#measurechange) | Measure how much a change moved the target, against what would have happened without it. | [The effect of a change](#the-effect-of-a-change) |
| [`Model`](#model) | A fitted model that carries everything it needs to score raw data. | [Fitting and comparing models](#fitting-and-comparing-models) |
| [`MultiplyModels`](#multiplymodels) | Multiply a model of how often by a model of how much, and get one model of the cost. | [Frequency times severity](#frequency-times-severity) |
| [`PriceModel`](#pricemodel) | A frequency model times a severity model. [`parts`](#pricemodelparts) has the two, with their own charts. | [Frequency times severity](#frequency-times-severity) |
| [`QuantileEvaluation`](#quantileevaluation) | Actual amounts beside the predicted quantiles. | [Quantiles](#quantiles) |
| [`QuantileModel`](#quantilemodel) | Fitted quantiles. `terms` has the importance of each feature to each quantile. | [Quantiles](#quantiles) |
| [`quiet`](#quiet) | Hide the messages of every step inside a `with quiet():` block. | [Settings, messages and saved results](#settings-messages-and-saved-results) |
| [`Reserves`](#reserves) | Reserves by method. | [Reserving](#reserving) |
| [`Roles`](#roles) | What each special column is for. | [Loading and splitting data](#loading-and-splitting-data) |
| [`Ruin`](#ruin) | How a book of claims could use up its capital. | [Capital and ruin](#capital-and-ruin) |
| [`settings`](#settings) | Mutable settings, shared through the `settings` instance. | [Settings, messages and saved results](#settings-messages-and-saved-results) |
| [`Severity`](#severity) | The size of a claim: a curve for ordinary claims, and a generalised Pareto for large ones. | [Claim sizes](#claim-sizes) |
| [`show`](#show) | Print every column and row of a table, or draw a chart. | [Settings, messages and saved results](#settings-messages-and-saved-results) |
| [`SplitData`](#splitdata) | Split into training, test and holdout sets. | [Loading and splitting data](#loading-and-splitting-data) |
| [`SuggestCauses`](#suggestcauses) | Suggest possible causes of the target, and links between features. | [Possible causes](#possible-causes) |
| [`SurvivalCurve`](#survivalcurve) | The share still going after each time, by group, and the chance of each kind of ending. | [How long things last](#how-long-things-last) |
| [`SurvivalEvaluation`](#survivalevaluation) | Actual and expected endings, with every comparison of [`Evaluation`](#evaluation) and some of its own. | [How long things last](#how-long-things-last) |
| [`SurvivalModel`](#survivalmodel) | How fast each row is expected to end, and in which way. | [How long things last](#how-long-things-last) |
| [`Task`](#task) | Everything an engine needs to fit. | [Writing your own engine](#writing-your-own-engine) |
| [`Transform`](#transform) | A transform that has been learned from data, and can be reversed. | [Transforms and links](#transforms-and-links) |
| [`Transitions`](#transitions) | Moves between states, with the time spent at risk of each. | [Moves between states](#moves-between-states) |
| [`Triangles`](#triangles) | Running totals by origin period (rows) and development period (columns). | [Reserving](#reserving) |
| [`write_page`](#write_page) | Write one or more charts to a single .html file. | [Charts](#charts) |

<!-- end -->
