# Data

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

The toolkit decides what each column is for. This guide says how it decides, and how to change its decisions. The options
work in both `LoadData` and `BuildModel`.

## Loading

It reads CSV, TSV, Excel, Parquet, Feather and JSON files, and polars or pandas frames. For SAS, SPSS
and Stata files, install with `pip install -e ".[legacy]"`.

| To | Use |
| --- | --- |
| Choose the exposure, date or customer column, or have none | `exposure="Years"`, `time=None`, `group="customer_id"` |
| Leave a column out, or always use it | `exclude="Cost"`, `keep="broker_id"` |
| Choose an Excel sheet, when it is not the first | `sheet="2024"` |
| Treat other text as missing | `null_values=["n/a", "-1"]` |
| Read 01/02/2024 as 2 January | `day_first=False` |

**For claim severity** (the average cost of a claim), use the total cost as the target and the claim count as the
exposure: `LoadData(claims, target="Cost", exposure="Claims")`.

**If your data has a row for each policy or claim, with dates,** see [Preparing policies and claims](preparing.md).

To see the result, use `data.profile` (one row for each column), `data.features` and `data.frame`.

## Which columns are left out

- **Identifiers, near-unique text and columns with one value** are left out. They stay in the data. `+ features` can still
  use the [words in text](features.md#words-in-free-text).
- **Exact copies of the target** are left out. These are the same values under other names or on another scale that keeps
  their order (strictly monotone), and columns that are empty or zero exactly when there was no event.

You are asked, with "Decision needed", about two kinds of column:

- **One that predicts the target very well alone** (association or AUC of 0.90 or more). It is **used** until you
  answer. Both measures are 1 for a perfect predictor. AUC (area under the curve) is the chance that a row with an event
  ranks above a row without one. The column may be a leak, which is only known after the event, or a fair predictor,
  such as last year's premium. Only you know whether it was available in time.
- **An identifier with few values,** such as `broker_id`. It is **left out** until you answer. If you
  keep it, it is used as a category and never as a number.

**A second date,** such as when a claim was reported, is used, but a note tells you. New rows have later dates
than any in training, so replace it with the days since the first date. In
[`claim_triage.py`](../examples/claim_triage.py) that took predictions from 17% too low to within 1%.

**You are not asked about weaker leaks.** `train.strongest` ranks every feature by how well it predicts
alone, so check the first few yourself.

**To use the exposure or date as a feature too,** add a copy with another name, such as
`with_columns(Size=pl.col("Loan"))`. `keep` does not do this, and stops with an error.

## Looking at the data

Each chart works on the data as loaded or after `CleanData`. For what each one answers, see [the
gallery](charts.md#data).

```python
data.plot()  # every column on one chart
data.plot_target("Region").save("region.png")
data.plot_target("DrivAge", bins=20)  # at most 20 bands
data.plot_column("Cost", log=False)  # a long tail gets a log scale unless you say not to
data_2024.plot_mix(data_2025, columns=["Region", "DrivAge"])  # two extracts
```

- **`plot_target` does not allow for other factors.** Young drivers may claim more only because of the cars
  they drive. Use `plot_ae` and the model's own charts for that. It refuses test and holdout sets, because
  choices made by looking at them would make the test results too good.
- **`plot_related` gives no direction,** and no range. It is 0 for unrelated columns and 1 where one column determines the
  other. If two features are above about 0.9, a model cannot reliably say which of them has the effect.
- **`plot_mix` without another set** splits the rows at the middle of the date column.
- **Values far beyond the rest** are left off a histogram so that the others can be seen. It says how many.

## Refreshing the data

Save what each column is for, so that the next extract is treated the same way:

```python
data = LoadData("motor_2024.csv", target="Claims")
data.save_decisions("motor.toml")

data = LoadData("motor_2025.csv", decisions="motor.toml")
```

The file is short. Edit it, and keep it with your code:

```toml
target = "Claims"
exposure = "Exposure"

[columns]
IDpol = { use = "exclude", type = "number", why = "a different value on every row, so it is a key" }
DrivAge = { use = "feature", type = "number" }
broker_id = { use = "undecided", type = "number", why = "an identifier with only 200 values, which could be a factor" }
```

To answer a "Decision needed" question, change the use to `keep` or `exclude`. The toolkit then makes decisions only
for new columns. It reports columns that are new, missing or of a different type.

## Adding your own features

```python
clean = CleanData(data)
clean = clean.with_frame(clean.frame.with_columns(young=pl.col("DrivAge") < 25))
```

Columns keep their purpose, and the new ones are checked for leaks. Use only fixed rules here. Anything
learned from the data, such as an average by region, would let test rows influence the model. The
[features guide](features.md) shows how to add those safely.

## Splitting

- **By date,** the test set is later than training and the holdout is the latest. The same customer
  can then be in more than one set.
- **By customer,** all rows of a customer stay in one set.
- **At random,** rows with the same value in every feature stay in one set, because they are often one risk
  recorded twice. A model tested on a risk that it was fitted on looks better than it is, especially a boosted one. If
  you have a customer number, name it with `group=`, because it also catches a risk whose details changed. This is
  not done if the features have so few values that many different risks look the same.
- **Like another table,** such as claims split like their policies: `SplitData(claims, like=train)`. See
  [Two tables, one split](preparing.md#two-tables-one-split).
- To choose, use `SplitData(clean, method="random", test=0.2, holdout=0.2)`. The method can be
  `time`, `group` or `random`, which splits up repeated rows too.

**"Different in the test period"** names features whose values have moved by more than 25% of rows since training. Check
that each means the same in both periods. For example, an interest rate of 6% was high in 2015 and ordinary in 2023. The
margin over the market rate can be compared between years. Amounts of money can be put in
[the money of one date](preparing.md#amounts-from-different-years). Not every shift is a problem, so nothing is dropped.

## The cache

Results are kept in `.modelling_cache/`, in the folder you start Python from. It holds copies of your
data, and git ignores it.

- **To move it,** set `settings.cache_dir` or the `MODELLING_TOOLKIT_CACHE` environment variable.
- **To see or empty it,** use `cache_info()` and `clear_cache()`. Nothing is deleted automatically.
- **To redo a step,** pass `force=True`. You need this if a file was edited without changing its size
  or modified time.
- **Windows and Linux** share data but keep separate models, because boosting libraries choose
  random rows differently on each.
