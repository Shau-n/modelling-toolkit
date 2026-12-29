# Charts

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

To draw any result, call its `plot()` method, or one that starts with `plot_`.

**Find a chart by question:** [data](#data) · [testing a model](#testing-a-model) ·
[comparing models](#comparing-models) · [how long things last](#how-long-things-last) ·
[what a model does](#what-a-model-does) · [location](#location) · [reserves](#reserves) ·
[moves between states](#moves-between-states) · [claim sizes](#claim-sizes) ·
[capital and ruin](#capital-and-ruin) · [quantiles](#quantiles) ·
[causes and changes](#causes-and-changes) · [forecasts](#forecasts)

**Or see** [how to read a chart](#reading-one), [options](#options), [formats](#which-format-to-use) and
[the whole result on one page](#one-report).

```python
chart = build.results.plot_ae("DrivAge")
chart  # drawn in a notebook or a VS Code cell
show(chart, chart.table)  # several at once, from one cell
chart.save("age.png")  # 300 dpi. Also .svg, .pdf and .html
```

| To get | Use |
| --- | --- |
| The numbers behind the chart | `chart.table` |
| A description for people who cannot see it | `chart.alt`, which is also saved inside the file |
| The matplotlib figure, to change anything else | `chart.figure` |

## Reading one

- **Blue is usually what happened, and orange what the model expects.** In heatmaps, maps and waterfalls, orange is
  higher and blue is lower. Grey is exposure, or context.
- **Bars and shading are ranges,** and the subtitle gives their level, such as 95%. A pale range usually includes "no
  difference", so what it shows could be chance.
- **A title names a finding only if chance does not easily explain it,** allowing for how many points were tested.
  Otherwise it says what the chart shows. A title with no finding is not proof that nothing is wrong.
- **Ratios are on a log scale,** so half and double are equally far from 1.

## Options

These work on every chart.

| Option | What it does |
| --- | --- |
| `title=`, `subtitle=` | Replace the words. `""` removes them |
| `highlight=` | Keeps the bands, groups, years or methods you name in colour, and turns the rest grey |
| `size=` | `"page"` (the default), `"slide"`, `"wide"`, or a width and height in inches |
| `labels=` | Readable names, such as `{"DrivAge": "Driver age"}` |

```python
build.results.plot_ae("VehBrand", highlight="B10", size="slide", labels={"VehBrand": "Brand"})
```

A few charts have nothing to highlight. They stop with an error if you pass `highlight=`.

To set colours, names and a font for every chart in a project:

```python
from modelling_toolkit import settings

settings.chart_colours = ["#1b4f9c", "#d1601f"]  # actual, then expected
settings.chart_labels = {"DrivAge": "Driver age", "ClaimNb": "Claims"}
settings.chart_font = "Arial"  # or the path of a .ttf or .otf file
```

You are warned if your colours are too pale, or hard to tell apart for some colour-blind readers. The
order is actual, expected, second model, fourth series and exposure. To set only some of them, use names:
`{"exposure": "#dddddd"}`.

## Which format to use

- **`.png`** for reports, slides and email.
- **`.svg` or `.pdf`** for print, or to edit the chart in another program.
- **`.html`** to explore the numbers, which helps most with maps, triangles, pairs and long lists of features. It is one file that opens without the internet. Point at the chart, or use
  the Tab and arrow keys, to see the numbers. The table is underneath, and there is a second version
  for phones, unless you changed the chart through `chart.figure`.

**Check an `.html` file before you share it.** It holds the numbers in `chart.table`, and a band made from
one policy could reveal that policy. You are told if any band has fewer than 5 rows.

For the whole result of `BuildModel` on one page, see [One report](#one-report). To put a few charts of your
own on one page, with a list to choose from:

```python
from modelling_toolkit.charts.html import write_page

factors = ["DrivAge", "VehBrand", "Region"]
charts = {name: build.results.plot_ae(name) for name in factors}
write_page("factors.html", charts, title="Actual vs expected by factor", choose=True)
```

## One report

```python
build = BuildModel("motor.csv", target="Claims")
build.report("motor.html", labels={"DrivAge": "Driver age"})
```

This writes one page to email or keep. It starts with a summary in plain language, then shows:

| Part | Answers |
| --- | --- |
| Comparison | Which model is best, and where do the best two disagree? |
| Fit | Does it rank risks well, and is it right at every level and over time? |
| Where it misses | Which features fit worst? Choose any feature to see actual vs expected |
| What it does | Which features matter most? Choose any one to see its effect |
| Data | Which rows and columns were used? Do test rows look like training rows? |

- Maps, pairs of features and tuning appear if the model has them. Lists stop at 12 features.
- Results are from the test set. The holdout set is not used.
- Each feature takes about a second to draw. Without GLM, GAM, EBM or IBLM, effects take longer the first time,
  and are then reloaded.
- **Check it before you share it.** Columns you left out show no values, and a map is left out if most places
  have fewer than 5 rows. A small group could still reveal someone, and you are told if there are any.

If choosing a chart changes nothing, the page is probably in a file preview that runs no scripts, as on some
phones. Tick **Choose charts without scripts** near the top, or open the page in a browser.

To print it or make a PDF, print from the browser. Every chart in a list is then shown.

## Every chart, by question

Pictures use made-up data or a published triangle. Click one to enlarge it.

### Data

`data` is from `LoadData` or `CleanData`. For how to read them, see [Data](data.md#looking-at-the-data).

| Question | Chart | Picture |
| --- | --- | --- |
| What is in this file? | `data.plot()` | <img src="../tests/images/data_columns.png" width="260" alt="A small histogram for each column"> |
| How is one column spread? | `data.plot_column("SumInsured")` | <img src="../tests/images/data_log.png" width="260" alt="Histogram on a log scale"> |
| How does the target move with a factor, before any model? | `data.plot_target("Age")` | <img src="../tests/images/data_target_bands.png" width="260" alt="Dots with ranges, above exposure"> |
| Where are values missing, and do gaps go together? | `data.plot_missing()` | <img src="../tests/images/data_missing.png" width="260" alt="Grid of columns by time"> |
| Which columns say the same thing? | `data.plot_related()` | <img src="../tests/images/data_related.png" width="260" alt="Triangular heatmap"> |
| Has the mix changed? | `data.plot_mix()` | <img src="../tests/images/data_mix.png" width="260" alt="Two dots joined by a line for each group"> |

### Testing a model

`results` is from `EvaluateModel`, or `build.results`. For how to read them, see [Testing](testing.md#reading-a-chart).

| Question | Chart | Picture |
| --- | --- | --- |
| Which features fit worst? | `results.plot()` | <img src="../tests/images/evaluation_worst_features.png" width="260" alt="Features ranked by gap, beside what chance gives"> |
| Does it fit at every value of a feature? | `results.plot_ae("DrivAge")` | <img src="../tests/images/ae_bands.png" width="260" alt="Actual dots with ranges around an expected line"> |
| Does it hold at the extremes? | `results.plot_tails()` | <img src="../tests/images/evaluation_tails.png" width="260" alt="A dot with a range for each end of each feature"> |
| What did a change to the model do at the extremes? | `after.plot_tails(before=results)` | <img src="../tests/images/evaluation_tails_before.png" width="260" alt="Two dots for each tail, before and after"> |
| Did `+ tails` correct by the right amount? | `results.plot_tail_corrections()` | <img src="../tests/images/evaluation_tail_corrections.png" width="260" alt="Correction needed against correction applied, by segment"> |
| Is it wrong for some pairs of values of two features? | `results.plot_ae_pair("DrivAge", "Body")` | <img src="../tests/images/evaluation_pair.png" width="260" alt="Heatmap of actual over expected"> |
| Is it still right in later periods? | `results.plot_over_time()` | <img src="../tests/images/evaluation_over_time.png" width="260" alt="Actual over expected by month"> |
| Does it rank risks well? | `results.plot_lift()` | <img src="../tests/images/lift.png" width="260" alt="Actual and expected in ten bins, low to high"> |
| Is it right at every level? | `results.plot_calibration()` | <img src="../tests/images/evaluation_calibrated.png" width="260" alt="Curve of actual against predicted"> |
| How much does it separate risks? | `results.plot_gini()` | <img src="../tests/images/evaluation_gini.png" width="260" alt="Lorenz curve"> |
| Is the distribution right? | `results.plot_residuals()` | <img src="../tests/images/evaluation_residuals.png" width="260" alt="Residuals against what the distribution gives"> |
| Did `+ tails` correct the distribution? | `results.plot_residuals()` | <img src="../tests/images/evaluation_residuals_corrected.png" width="260" alt="Residuals before and after, against what each distribution gives"> |

### Comparing models

`comparison` is from `CompareModels`, or `build.comparison`. For how to read them, see [Models](models.md#reading-a-comparison).

| Question | Chart | Picture |
| --- | --- | --- |
| Which is best, and is it clear? | `comparison.plot()` | <img src="../tests/images/compare_ranking.png" width="260" alt="Models ranked, with ranges"> |
| Is the better model better in every fold? | `comparison.plot_folds()` | <img src="../tests/images/compare_folds.png" width="260" alt="The gap between two models in each fold"> |
| Which is right where two disagree? | `comparison.plot_double_lift()` | <img src="../tests/images/double_lift.png" width="260" alt="Two models and actual, by how far the models differ"> |
| How many prices would change, and by how much? | `comparison.plot_differences()` | <img src="../tests/images/compare_differences.png" width="260" alt="Histogram of the ratio of two predictions"> |

### How long things last

`curve` is from `EstimateSurvival`, `lasting` from `FitSurvival` and `tested` from `EvaluateSurvival`. For how to read
them, see [How long things last](survival.md).

| Question | Chart | Picture |
| --- | --- | --- |
| How long does each group last? | `curve.plot()` | <img src="../tests/images/survival_curve.png" width="260" alt="Falling curves with ranges, above the number of rows still watched"> |
| How do they end (which kind of ending)? | `curve.plot_causes()` | <img src="../tests/images/survival_causes.png" width="260" alt="Stacked areas for each kind of ending"> |
| What makes them end sooner? | `lasting.plot()` | <img src="../tests/images/survival_effects.png" width="260" alt="Hazard ratios with ranges on a log scale"> |
| What does one feature do? | `lasting.plot_effect("Age")` | <img src="../tests/images/survival_effect.png" width="260" alt="Hazard ratio curve with its range, above time watched"> |
| Does its effect fade or grow? | `lasting.plot_over_time("Age")` | <img src="../tests/images/survival_over_time.png" width="260" alt="Hazard ratio in each of four periods"> |
| How long would these last? | `lasting.plot_rows(rows)` | <img src="../tests/images/survival_rows.png" width="260" alt="A predicted curve for each of two rows"> |
| Does each group last as long as predicted? | `tested.plot()` | <img src="../tests/images/survival_test.png" width="260" alt="Actual curves with ranges beside dashed expected curves"> |
| Is the timing right? | `tested.plot_ae_by_time()` | <img src="../tests/images/survival_test_by_time.png" width="260" alt="Actual and expected endings in ten periods"> |

`tested` also has the charts in [Testing a model](#testing-a-model), except `plot_residuals`.

### What a model does

`model` is from `FitModel`, or `build.model`. For which engines each one suits, see [Explaining](explaining.md).

| Question | Chart | Picture |
| --- | --- | --- |
| Which features matter most? | `model.plot()` | <img src="../tests/images/effects_importance.png" width="260" alt="Ranked bars"> |
| What does a feature do? | `model.plot_effect("DrivAge")` | <img src="../tests/images/effects_curve.png" width="260" alt="Relativity curve with its range, above exposure"> |
| How do two features act together? | `model.plot_interaction("Cover", "Region")` | <img src="../tests/images/effects_pair.png" width="260" alt="Heatmap of extra multipliers"> |
| What does the GLM miss? | `model.plot_corrections("Region")` | <img src="../tests/images/effects_corrections.png" width="260" alt="GLM and corrected relativities joined by lines"> |
| Why did this row get its prediction? | `model.plot_prediction(row)` | <img src="../tests/images/effects_prediction.png" width="260" alt="Waterfall of multipliers"> |
| Did tuning help? | `model.plot_tuning()` | <img src="../tests/images/tuning_trials.png" width="260" alt="Score of each trial, and the second check"> |

### Location

For how to read them, see [Location](spatial.md#reading-the-maps).

| Question | Chart | Picture |
| --- | --- | --- |
| Where is risk higher? | `model.plot_places(data, by="postcode")` | <img src="../tests/images/places_effect.png" width="260" alt="Map with a coloured dot for each place"> |
| Does the model miss a pattern? | `results.plot_places()` | <img src="../tests/images/places_ae.png" width="260" alt="Map of actual over expected"> |

### Reserves

`reserves` is from `EstimateReserves`. For how to read them, see [Reserving](reserving.md#explaining-and-checking-the-answer).

| Question | Chart | Picture |
| --- | --- | --- |
| How much, by which method, and how sure? | `reserves.plot()` | <img src="../tests/images/reserves.png" width="260" alt="Total for each method with ranges, and by origin year"> |
| Has development changed? | `reserves.plot_development()` | <img src="../tests/images/development.png" width="260" alt="A line for each origin year by age"> |
| Where do the methods differ? | `reserves.plot_differences()` | <img src="../tests/images/reserving_differences.png" width="260" alt="Gap between methods by origin year"> |
| How likely is this to be enough? | `reserves.plot_outcomes(75)` | <img src="../tests/images/reserving_outcomes.png" width="260" alt="Forty dots, each an equal chance"> |
| Did something happen in one calendar year? | `reserves.plot_growth()` | <img src="../tests/images/reserving_calendar_effect.png" width="260" alt="Triangle with one diagonal outlined"> |
| Does the chain ladder miss a pattern? | `reserves.plot_residuals()` | <img src="../tests/images/reserving_residuals.png" width="260" alt="Four panels of residuals"> |
| Which growth factors matter most? | `reserves.plot_factors()` | <img src="../tests/images/reserving_factors.png" width="260" alt="Each year's factor as a dot, beside bars"> |
| What does the tail assume? | `reserves.plot_tail()` | <img src="../tests/images/reserving_tail.png" width="260" alt="Growth at each age on a log scale, with a line that continues past the oldest"> |
| Were past estimates right? | `reserves.plot_past()` | <img src="../tests/images/reserving_past.png" width="260" alt="Actual against expected, by method"> |
| Why did the reserve move? | `reserves.plot_reconciliation(previous)` | <img src="../tests/images/reserving_reconciliation.png" width="260" alt="Waterfall between two valuations"> |

### Moves between states

`chain` is from `FitMarkov` or `MakeChain`. For how to read them, see [Moves between states](markov.md#reading-the-charts).

| Question | Chart | Picture |
| --- | --- | --- |
| Where will each state lead? | `chain.plot(5)` | <img src="../tests/images/markov_matrix.png" width="260" alt="Heatmap of states now by states later"> |
| Which moves happen, and how long does a state last? | `chain.plot_moves()` | <img src="../tests/images/markov_moves.png" width="260" alt="Boxes for states, joined by arrows"> |
| How sure is each chance or rate? | `chain.plot_rates()` | <img src="../tests/images/markov_rates.png" width="260" alt="A dot with a range for each move, on a log scale"> |
| How many will be in each state? | `chain.plot_forecast(12)` | <img src="../tests/images/markov_forecast.png" width="260" alt="A panel for each state, with a line and shaded range"> |
| How soon is a state reached? | `chain.plot_time_to("settled")` | <img src="../tests/images/markov_time_to.png" width="260" alt="Rising lines, one for each state to start from"> |
| Does the chain match what happened? | `chain.plot_past()` | <img src="../tests/images/markov_past.png" width="260" alt="Dots for actual shares against a line for expected"> |

### Claim sizes

`severity` is from `FitSeverity`. For how to read them, see [Claim sizes](claim_sizes.md#reading-the-charts).

| Question | Chart | Picture |
| --- | --- | --- |
| How often is a claim above each amount? | `severity.plot()` | <img src="../tests/images/severity.png" width="260" alt="Share of claims above each amount, on log scales"> |
| Does the curve fit? | `severity.plot_fit()` | <img src="../tests/images/severity_fit.png" width="260" alt="Actual against fitted amounts"> |
| What does a higher limit cost? | `severity.plot_factors([10_000, 50_000, None])` | <img src="../tests/images/severity_factors.png" width="260" alt="Factors by limit, a line for each deductible"> |
| Where should large claims start? | `severity.plot_large_from()` | <img src="../tests/images/severity_large_from.png" width="260" alt="Tail shape by starting amount"> |

### Transforms and links

`transform` is from `FitTransform`, and `links` is from `CompareLinks`. For how to read them, see [Transforms and links](transforms.md#reading-the-charts).

| Question | Chart | Picture |
| --- | --- | --- |
| What does a transform do? | `transform.plot()` | <img src="../tests/images/transforms_transform.png" width="260" alt="Values before and after, and the curve between"> |
| Which comes closest to normal? | `transform.plot_ways()` | <img src="../tests/images/transforms_ways.png" width="260" alt="Gaps from normal for four transforms"> |
| Should effects multiply or add? | `links.plot()` | <img src="../tests/images/links_power.png" width="260" alt="How far each power is behind the best"> |

### How risks move together

`copula` is from `FitCopula`, and `combined` is from `CombineRisks`. For how to read them, see [How risks move together](dependence.md#reading-the-charts).

| Question | Chart | Picture |
| --- | --- | --- |
| How do columns move together? | `copula.plot()` | <img src="../tests/images/dependence_pair.png" width="260" alt="Rows by rank on a normal scale, under contours"> |
| What do amounts, ranks and normal scores show? | `copula.plot_spaces()` | <img src="../tests/images/dependence_spaces.png" width="260" alt="The same rows in three scatters"> |
| Is the copula right about the extremes? | `copula.plot_tails()` | <img src="../tests/images/dependence_tails.png" width="260" alt="How often both are extreme, by level"> |
| How large could the total be? | `combined.plot()` | <img src="../tests/images/dependence_total.png" width="260" alt="Chance of passing each total, on a log scale"> |
| What does diversification save? | `combined.plot_diversification(0.995)` | <img src="../tests/images/dependence_diversification.png" width="260" alt="Waterfall from each risk to the total"> |

### Capital and ruin

`ruin` is from `EstimateRuin`. For how to read them, see [Capital and the chance of ruin](ruin.md).

| Question | Chart | Picture |
| --- | --- | --- |
| How much capital is enough? | `ruin.plot()` | <img src="../tests/images/ruin_capital.png" width="260" alt="Chance of ruin falling as capital rises, by number of years"> |
| What would ruin look like? | `ruin.plot_paths(10_000)` | <img src="../tests/images/ruin_paths.png" width="260" alt="A hundred simulated futures, with those that end in ruin highlighted"> |
| Which reinsurance is worth it? | `ruin.plot_retentions([None, 50_000, 10_000])` | <img src="../tests/images/ruin_retentions.png" width="260" alt="Capital needed against profit left for each retention"> |

### Quantiles

`results` is from `EvaluateModel` on a `FitQuantiles` model. For how to read them, see [Quantiles](quantiles.md#reading-the-charts).

| Question | Chart | Picture |
| --- | --- | --- |
| Is the right share of rows below each quantile? | `results.plot()` | <img src="../tests/images/quantiles_coverage.png" width="260" alt="Distance of each quantile from its target"> |
| Is that also true in each group? | `results.plot_coverage_by("Region")` | <img src="../tests/images/quantiles_groups.png" width="260" alt="A panel for each quantile, a row for each group"> |

### Causes and changes

`causes` is from `SuggestCauses`, and `effect` from `MeasureChange`. For how to read them, see [Possible causes](causes.md#reading-the-charts) and
[Measure a change](change.md#reading-the-charts).

| Question | Chart | Picture |
| --- | --- | --- |
| What may drive the target? | `causes.plot()` | <img src="../tests/images/causes.png" width="260" alt="Graph of columns joined by arrows"> |
| How strong and repeatable is each driver? | `causes.plot_drivers()` | <img src="../tests/images/causes_drivers.png" width="260" alt="Ranked dots, beside bars"> |
| What did the change do? | `effect.plot()` | <img src="../tests/images/change_plot.png" width="260" alt="Actual and expected, with the time after shaded"> |
| How did the effect build up? | `effect.plot_build_up()` | <img src="../tests/images/change_build_up.png" width="260" alt="Gap by period, and the running total"> |
| Does the check support the effect? | `effect.plot_check()` | <img src="../tests/images/change_check.png" width="260" alt="The effect beside the check"> |
| Who is it compared with? | `effect.plot_comparison()` | <img src="../tests/images/change_comparison.png" width="260" alt="Ranked bars of each group's share"> |

### Forecasts

`forecast` is from `ForecastSeries`. For how to read them, see [Forecasting](forecasting.md#reading-the-charts).

| Question | Chart | Picture |
| --- | --- | --- |
| What happens next, and how sure is it? | `forecast.plot()` | <img src="../tests/images/forecast.png" width="260" alt="History, then a forecast with its range"> |
| How good were past forecasts? | `forecast.plot_past()` | <img src="../tests/images/forecast_past.png" width="260" alt="Past forecasts over what happened"> |
| Which method did best? | `forecast.plot_methods()` | <img src="../tests/images/forecast_methods.png" width="260" alt="Methods ranked by average error"> |
| What is the pattern in the year? | `forecast.plot_season()` | <img src="../tests/images/forecast_season.png" width="260" alt="A line for each year, the latest in colour"> |
| How do many series compare? | `forecast.plot_series()` | <img src="../tests/images/forecast_series.png" width="260" alt="Small panels on one scale"> |

How charts are designed, and how to add one, is in [design/charts.md](design/charts.md).
