# Forecasting

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`ForecastSeries` forecasts a total or a rate over time, such as claims by month. It also tests itself on past periods, so
you can see how far to trust it.

1. Install the extra packages:

   ```bash
   uv sync --inexact --extra forecasting  # or: pip install -e ".[forecasting]"
   ```

2. Make a forecast:

   ```python
   from modelling_toolkit import ForecastSeries, LoadData

   forecast = ForecastSeries(LoadData("crashes.csv", target="Crashes"))
   forecast.table  # the forecast and its range for each period
   forecast.scores  # how each method did on past periods
   forecast.plot().save("forecast.png")
   ```

For crashes in Queensland with a death or a hospital stay, it prints:

```
Forecast: Crashes in 'crashes', next 12 months
  2026-01-01: 582.4 (90% range 527.8 to 663.1)
...
  In 3 past tests of 12 months each, it missed by 6.1% on average, and repeating the last year by 7.3%. 94% of values were in the 90% range.
```

![Serious road crashes in Queensland by month, with a forecast](images/crash_forecast.png)

Data: [Queensland Government](https://www.data.qld.gov.au/dataset/crash-data-from-queensland-roads), CC BY 4.0.

**Read the line about past tests first.** If the forecast is hardly better than repeating the last year, the history tells
you little about the future.

**An example that also uses other methods:** [`seat_belt_law.py`](../examples/seat_belt_law.py).

## What it does with your data

A message tells you each time one of these applies:

| Your data | What happens | To change it |
| --- | --- | --- |
| One row for each claim or policy | Rows are added up by month | `every="week"`, or `combine="mean"` for an average |
| An exposure column (how much each row counts for, such as years insured) | It forecasts the target per unit of exposure | `exposure=None` in `LoadData` |
| Several states or products | One forecast for the total | `by="State"` for one each |
| An unfinished first or last month | It is left out | `drop_partial=False` |
| Months without rows | They count as zero if rows are added up, or if other series have that month. Otherwise they get a value between their neighbours | `gaps="zero"` or `gaps="interpolate"` |

**Pass the result of `LoadData`,** not a training set from `SplitData`, because a forecast needs the latest periods.

**Recent claims are usually incomplete,** because some are still to be reported or settled. This looks like a fall, and the
forecast will continue it. Use figures that allow for later claims (developed figures), or leave out recent months.

## Methods

The forecast is the median of three methods. Its range is the widest of their three ranges.

- **ETS** (error, trend and season) smooths the level, trend and season, and gives recent periods more weight.
- **ARIMA** (autoregressive integrated moving average) models how each value depends on the ones before it.
- **Theta** averages a long-run trend with recent changes.

You can add a fourth method, **Chronos-2**. It is a neural network from Amazon that was trained in advance on other data,
so it needs no fitting. Add it with `methods=["ets", "arima", "theta", "chronos"]`. It needs `--extra neural`, and
downloads about 480 MB from Hugging Face once. Its code and weights have the Apache 2.0 licence, which allows commercial
use.

The table shows the average miss on public series from the M4 forecasting competition, compared with repeating the last
season:

| Series | The default | Chronos-2 alone | Default with Chronos-2 | Default's 90% range held |
| --- | --- | --- | --- | --- |
| 300 yearly | 22% lower | 16% lower | 23% lower | 84% |
| 400 quarterly | 29% lower | 26% lower | 30% lower | 91% |
| 240 monthly | 27% lower | 23% lower | 28% lower | 92% |

Chronos-2 may have seen these series in training. If so, its results here are better than you should expect.

## Reading the charts

[The gallery](charts.md#forecasts) shows each chart and the question it answers.

- **With `by="State"`,** name the series, as in `forecast.plot("NSW")`. Only `plot_methods()` can cover all series at once.
- **In `plot_season()`,** `highlight=2020` picks out a year.
- **In `plot_series()`,** use `relative=True` if the sizes of the series differ a lot.
- **Past forecasts are in `forecast.past`,** for every method, beside what happened. Each forecast used only the values up
  to `known_to`.
- **Three tests cannot show which method is best.** The ranking shows each test as a small dot. If the dots of two methods
  overlap, treat the methods as equal.
- **A title names a month only if chance does not easily explain it,** judging by the years shown. February is often low
  because it is short. To allow for that, give the data an exposure.

## Limits

- **It knows only the past of the series itself.** It does not know about a price change, a new product or a storm. Leave
  out history that no longer applies.
- **Ranges are for one period at a time.** If you add up the low ends, the total is too low.
- **Forecasts by state do not add up to the forecast of the total.** Forecast at the level you will use.
- **Take care with weeks and days.** Daily forecasts follow a weekly pattern but not a yearly one. To look more than a few
  weeks ahead, forecast by month.
- **Each monthly series takes about 2 seconds,** nearly all for ARIMA. With hundreds of series, use
  `methods=["ets", "theta"]`.

The reasons for these choices are in the [design notes](design/forecasting.md).
