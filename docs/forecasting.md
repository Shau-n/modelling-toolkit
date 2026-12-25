# Forecasting

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`ForecastSeries` forecasts a total or a rate over time, such as claims by month, and tests itself on past
periods.

```bash
uv sync --inexact --extra forecasting  # or: pip install -e ".[forecasting]"
```

```python
from modelling_toolkit import ForecastSeries, LoadData

forecast = ForecastSeries(LoadData("crashes.csv", target="Crashes"))
forecast.table  # the forecast and its range for each period
forecast.scores  # how each method did on past periods
forecast.plot().savefig("forecast.png")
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

**Read the line about past tests first.** If the forecast hardly beats repeating the last year, the
history says little about the future.

**With other methods:** [`seat_belt_law.py`](../examples/seat_belt_law.py).

## Charts

| Question | Chart |
| --- | --- |
| What happens next, and how sure is it? | `forecast.plot()` |
| How good were past forecasts? | `forecast.plot_past()` |
| Which method did best? | `forecast.plot_methods()` |
| What is the pattern in the year? | `forecast.plot_season()`, with `highlight=2020` to pick out a year |
| How do many series compare? | `forecast.plot_series()`, or `plot_series(relative=True)` if their sizes differ a lot |

With `by="State"`, name the series: `forecast.plot("NSW")`. Only `plot_methods()` can cover all of them at once.
Every chart takes the [same options](charts.md), and saves as a picture or a web page.

- **Past forecasts are in `forecast.past`,** for every method, beside what happened. Each used only the values
  up to `known_to`.
- **Three tests cannot say which method is best.** The ranking shows each test as a small dot. If the dots of two
  methods overlap, treat the methods as equal.
- **A title names a month only if chance does not easily explain it,** judging by the years shown. February is
  often low because it is short. Give the data an exposure to allow for that.

## What it does with your data

| Your data | What happens | To change it |
| --- | --- | --- |
| One row for each claim or policy | Rows are added up by month | `every="week"`, or `combine="mean"` for an average |
| An exposure column | It forecasts the target per unit of exposure | `exposure=None` in `LoadData` |
| Several states or products | One forecast for the total | `by="State"` for one each |
| An unfinished first or last month | It is left out | `drop_partial=False` |
| Months without rows | Zero if rows are added up or other series have that month, and otherwise between their neighbours | `gaps="zero"` or `gaps="interpolate"` |

Each of these is announced. Pass the result of `LoadData`, not a training set from `SplitData`, because a
forecast needs the latest periods.

**Recent claims are usually incomplete,** because some are still to be reported or settled. That looks like
a fall, and the forecast will continue it. Use developed figures, or leave out recent months.

## Methods

The forecast is the median of three methods, within the widest of their ranges:

- **ETS** smooths the level, trend and season, giving recent periods more weight.
- **ARIMA** models how each value depends on the ones before it.
- **Theta** averages a long-run trend with recent changes.

**Chronos-2** is Amazon's pretrained network, which needs no fitting. Add it with
`methods=["ets", "arima", "theta", "chronos"]`. It needs `--extra neural`, and downloads about 480 MB from
Hugging Face once. Its code and weights are Apache 2.0, which allows commercial use.

Average miss on public series from the M4 competition, compared with repeating the last season:

| Series | The default | Chronos-2 alone | Default with Chronos-2 | Default's 90% range held |
| --- | --- | --- | --- | --- |
| 300 yearly | 22% lower | 16% lower | 23% lower | 84% |
| 400 quarterly | 29% lower | 26% lower | 30% lower | 91% |
| 240 monthly | 27% lower | 23% lower | 28% lower | 92% |

Chronos-2 may have seen these series in training, which would flatter it.

## Limits

- **It only knows the past of the series itself,** not a price change, a new product or a storm. Leave
  out history that no longer applies.
- **Ranges are for one period at a time.** Adding up the low ends gives a total that is too low.
- **Forecasts by state do not add up to the forecast of the total.** Forecast the level you will use.
- **Weeks and days need care.** Days follow a weekly pattern but not a yearly one, so forecast by
  month to look more than a few weeks ahead.
- **It takes about 2 seconds for each monthly series,** nearly all for ARIMA. With hundreds of series, use
  `methods=["ets", "theta"]`.
