# Forecasting: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../forecasting.md) explains the terms.

- **Forecasts are a median of three methods: ETS, ARIMA and Theta.** This was chosen on 1,020 series from the M4
  competition. No single method was reliably better than the median, and adding a fourth (CES) did not help. ARIMA's
  approximate search takes a third of the time and scored the same.
- **Forecast ranges are the widest of the three.** The median of the ranges, meant to hold 90% of values, held 73% for
  yearly series and 86% for monthly ones. The widest held 84% and 92%, and had a better interval score (a measure that
  rewards ranges for being narrow and penalises them for each miss).
- **Short histories have their season taken out first.** With 2 or 3 years of months, ETS and Theta often
  miss a clear season. A regression on a line and the season finds it, if its p-value is below 0.05.
  On 200 monthly M4 series cut to 2 years, this lowered the error by 14%. From 4 years, it did not help.
- **For weekly series,** ETS and Theta have a yearly season, and ARIMA has none. This was chosen on 80 M4 series and
  checked on 117 others, where the miss was 63% lower than repeating the last year.
- **Forecasting needs pandas 2,** because `statsforecast` does not allow pandas 3. Forecasting is therefore an
  optional extra, and the development environment uses pandas 2 as well. Nothing else in the toolkit needs pandas 2.

## Charts

- **Past forecasts of every method are kept,** and not only the combined one. They take little space, and the
  ranking needs them for each test.
- **The ranking has no ranges, and its title names no winner.** There are three tests at most, and the errors within
  each test are related. A range from them would look more certain than it is.
- **Months are compared with the 12 months centred on them,** which takes out the trend. The title rule in
  `find_misses` then applies to all 12.
- **That comparison uses cube roots, and one measure of spread for all months.** In simulations without a season, a
  plain t-test on skewed costs named a month in 20% to 45% of titles. The method used here named one in 2% to 6%, and
  in 9% in the worst case tried: 4 years with one month far more variable than the rest.
- **Side by side panels share one scale,** so that a small series looks small. `relative=True` divides each by its
  own average, and leaves out those that average zero or less.
- **The percentage on each panel has no range.** Ranges are for one period at a time, and adding up their ends
  would overstate how uncertain the total is.
