# modelling-toolkit

Fast, cached statistical modelling in Python, with defaults that suit actuarial and business data.

> [!WARNING]
> **This is an experimental project, and most of its code was written by AI.** Human review is limited.
> A commit or merged pull request here is no guarantee that anything is reliable or accurate, and that
> includes the tests, measurements and guides. Check the methods and results yourself before you rely on
> them, above all for pricing, reserving or any other decision that matters.

## Install

Needs Python 3.12 or later.

```bash
git clone https://github.com/Shau-n/modelling-toolkit
cd modelling-toolkit
uv sync --extra boosting  # or: pip install -e ".[boosting]"
```

`boosting` adds LightGBM, CatBoost and EBM. Leave it out if you only need a GLM and XGBoost. For neural
networks, see [Models](docs/models.md#which-engine).

## Build a model

Name your data and the column to predict:

```python
from modelling_toolkit import BuildModel, show

build = BuildModel("motor.csv", target="Claims", exclude="Cost")
```

This loads, cleans and splits the data, compares a GLM with XGBoost, then fits the best one and
tests it on data it has not seen. It prints what it decided at each step. From 678,013 French motor policies:

```
  xgboost: explains 6.3%, A/E 1.001
  glm: explains 4.8%, A/E 1.000, 1.5 points behind (1.4 to 1.7)
  mean: explains 0.0%, A/E 1.000, 6.3 points behind (6.0 to 6.6)
  xgboost is clearly the best of these.
...
Tested xgboost on motor (test): explains 6.6%, A/E 0.998, normalised Gini 0.345
```

"Explains" is the share of deviance removed, compared with a model that has no factors (`mean`). A summary in plain
words follows, which `build.explain()` returns again.

**Then do three things:**

1. **Answer any line that starts "Decision needed".** It names a column that the data cannot settle.
   Run again with `exclude="column"` or `keep="column"`.
2. **Exclude anything only known after the event,** as `Cost` is here. Check the columns listed as
   "strongest alone" first.
3. **Look at the results,** and use the model:

```python
build.report("motor.html")  # the whole result on one web page
build.results.plot_ae("DrivAge").save("age.png")  # one chart: actual vs expected by any column
show(build.model.terms)  # GLM relativities, or importance. show prints every row and column
build.save_tables("motor.xlsx")  # the summary and every table, for Excel

build.model.predict(new_policies)  # raw data is fine
build.model.save("motor.model")  # LoadModel reads it on any machine
```

<img src="docs/images/motor_age.png" width="600" alt="Actual and expected claims by driver age, with a range for each band">

Actual is within its range in every band, and the summary says that no group of any other feature stands out either.

Running it again is quick, because each step is reloaded unless its data, options or code changed.

## Take over any step

`BuildModel` calls these in order. Call them yourself when you want to change something in between:

```python
from modelling_toolkit import LoadData, CleanData, SplitData, CompareModels, EvaluateModel

data = LoadData("motor.csv", target="Claims", exclude="Cost")
train, test, holdout = SplitData(CleanData(data))
comparison = CompareModels(train, ["glm", "xgboost", "lightgbm"])
model = comparison.fit()  # the best, or name one. The same as FitModel(train, "xgboost")
results = EvaluateModel(model, test)

EvaluateModel(model, holdout, final=True)  # once, when you have finished choosing
```

| Step | What it decides for you |
| --- | --- |
| `LoadData` | File format and types, the exposure and date columns, and which columns are identifiers or copies of the target |
| `CleanData` | Drops rows with no target or exposure, and flags missing values |
| `SplitData` | 60% training, 20% test, 20% holdout: by date if there is one, or by customer if they repeat, or at random with repeated risks kept together |
| `CompareModels` | Cross-validates on the training set, and says whether the winner is clearly better |
| `FitModel` | The distribution (Poisson, gamma, Tweedie, Gaussian or binary) and the rate per unit of exposure |
| `EvaluateModel` | Actual vs expected, lift and Gini on unseen data |

Every decision can be overridden. `help(LoadData)` lists the options for a step.

## Guides

| Building models | Read it to |
| --- | --- |
| [Data](docs/data.md) | Settle which columns to use, refresh the data, or add your own features |
| [Preparing policies and claims](docs/preparing.md) | Get exposure from dates, split two tables alike, allow for inflation, or multiply frequency by claim cost |
| [Models](docs/models.md) | Choose an engine, read a comparison, change settings or score new data |
| [Testing](docs/testing.md) | See where a model is wrong, and whether to trust it |
| [Explaining](docs/explaining.md) | See what each feature does, and what a GLM misses |
| [Combining models](docs/combining.md) | Correct one model with another, within limits, or average several |
| [Your own engines](docs/engines.md) | Use a private model type, kept outside the toolkit |
| [Features](docs/features.md) | Find ratios, group comparisons and target averages that improve a model |
| [Interactions](docs/interactions.md) | Find pairs of features that matter together, with any engine |
| [Tuning](docs/tuning.md) | Search for better settings than the defaults, with any engine |
| [One-way effects](docs/monotone.md) | Make sure that raising a feature never lowers the prediction, or never raises it |
| [Location](docs/spatial.md) | Smooth over latitude and longitude, and get a relativity for each postcode |
| [Transforms and links](docs/transforms.md) | Put values on a better scale and come back, or choose whether effects multiply or add |
| [Tails](docs/tails.md) | Find and correct bias at the ends of features, in the largest losses and in the chance of extreme results |
| [Quantiles](docs/quantiles.md) | Predict how large a claim could be, such as its 90th percentile |

| Claims | Read it to |
| --- | --- |
| [Claim sizes](docs/claim_sizes.md) | Price limits and deductibles, and see how large a claim could be |
| [How risks move together](docs/dependence.md) | Fit a copula, and add risks up for capital, reinsurance or a risk margin |
| [Capital and ruin](docs/ruin.md) | See how much capital a book of claims needs, and what reinsurance would save |
| [Reserving](docs/reserving.md) | Estimate what is still to be paid on claims that have already happened |
| [Provisions](docs/provisions.md) | Discount a reserve, add a margin, and explain what moved since the last valuation |
| [Moves between states](docs/markov.md) | Follow claims, policies or people through states such as open and settled, with a Markov chain |

| Causes and trends | Read it to |
| --- | --- |
| [How long things last](docs/survival.md) | Predict when customers lapse, claims close or lives end, while some are still going |
| [Possible causes](docs/causes.md) | See which columns add information about the target, and which only move with them |
| [Measure a change](docs/change.md) | See how much a new price or rule moved the target |
| [Forecasting](docs/forecasting.md) | Forecast claims, premium or a rate by month, quarter or year |

| Charts, examples and development | Read it to |
| --- | --- |
| [Charts](docs/charts.md) | Find the chart that answers your question, then label, resize or save it |
| [Worked examples](examples/README.md) | Follow a full analysis on public data, for each area and for several together |
| [Australian guidance](docs/professional_guidance.md) | See which professional standards and laws may apply, and what is left to you |
| [Developing](docs/developing.md) | Change or extend the toolkit |

**Short of time?** Run `uv run python examples/first_model.py`, then change the file and the target.
