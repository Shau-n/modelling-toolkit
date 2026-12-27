# Testing a model

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

```python
results = EvaluateModel(model, test)  # or build.results
results.plot()  # which features fit worst
results.plot_ae("DrivAge").save("age.png")  # then look at one
results.ae_by("DrivAge")  # the same as a table
```

**Use the test set** to check the model you chose. The holdout is for one last check, so it needs `final=True`, and each
use is logged in the cache folder.

The numbers are in `results.metrics`, `ae_by(column)`, `ae_by_feature()` and `lift()`. For every chart and
the question it answers, see [the gallery](charts.md#testing-a-model). For quantiles, see
[their guide](quantiles.md#checking-it).

## Reading the results

- **A/E** is actual divided by expected, so 1.1 means 10% more than the model expected. If the target can be
  negative, charts show actual minus expected instead.
- **The 95% range** is where the true A/E could be, given how much results vary by chance. A faded range includes 1. If
  the data names customers who have several rows, the range allows for it.
- **Expect some misses by luck.** With 20 bands, about one falls outside its range. Chart titles only name a miss that
  chance does not explain, and so does `stands_out` in `ae_by_feature()`. That table judges all features
  together, so a model that is right has about a 5% chance of any.

## Reading a chart

- **`plot()`** compares the typical gap in each feature with what chance gives. Name other columns to see whether the
  model should have used them, as in `plot_ae_by_feature(["Broker", "State"])`. A ring marks a
  gap that is less than chance gives. That is no miss, and about one feature in 40 does it by luck.
- **`plot_over_time()`** needs a time column. It uses months, or longer periods if there are over 24. Change that with
  `every="1q"`.
- **`plot_calibration()`** draws the best curve that never falls, so it needs no bins. If it leaves the band, the
  model is too high or too low there.
- **`plot_gini()`** can only be compared between models on the same data. Even a perfect model has a Gini below 1.
- **`plot_residuals()`** checks the distribution. For claim counts, points above the line at the right mean that
  repeat claims are more common than Poisson gives. Predictions can still be right on average, but simulated
  totals would vary too little. [`+ tails`](tails.md#the-distribution) can correct this. It does not apply to yes or no targets.

## Keeping the results

| To get | Use |
| --- | --- |
| One web page to email or keep | `build.report("motor.html")`. See [One report](charts.md#one-report) |
| Every table in a workbook | `build.save_tables("motor.xlsx")` |
| A record of the data, settings, versions and results, to complete and sign off | `results.save_record("motor_record.md")`. See [Australian guidance](professional_guidance.md#records-and-checks) |
