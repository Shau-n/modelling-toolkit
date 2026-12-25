# Forecasting: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Forecasts are a median of three methods.** Chosen on 1,020 series from the M4 competition. No single
  method was reliably better than the median, and adding a fourth (CES) did not help. ARIMA's approximate
  search takes a third of the time and scored the same.
- **Forecast ranges are the widest of the three.** The median of the ranges, meant to hold 90% of values, held
  73% for yearly series and 86% for monthly ones. The widest held 84% and 92%, with a better interval score.
- **Short histories have their season taken out first.** With 2 or 3 years of months, ETS and Theta often
  miss a clear season. A regression on a line and the season finds it, if its p-value is below 0.05.
  On 200 monthly M4 series cut to 2 years, this lowered the error by 14%. From 4 years, it did not help.
- **Weekly series** mix a yearly season in ETS and Theta with an ARIMA that has none. This was chosen on
  80 M4 series and checked on 117 others, where the miss was 63% lower than repeating the last year.
- **Forecasting needs pandas 2,** because `statsforecast` does not allow pandas 3. It is therefore optional,
  and the development environment uses pandas 2 as well. Nothing else in the toolkit needs pandas 2.
