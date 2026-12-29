# Testing a model

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Check where a model is wrong, and whether you can rely on it:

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
- **Expect some misses by chance.** With 20 bands, about one has a range that leaves out 1, even if the model is right.
  Chart titles only name a miss that chance does not explain, and so does `stands_out` in `ae_by_feature()`. That table
  judges all features together, so a model that is right has about a 5% chance of showing any miss.

## Reading a chart

- **`plot()`** compares the typical gap between actual and expected in each feature with the gap that chance alone
  gives. Name other columns to see whether the model should have used them, as in `plot_ae_by_feature(["Broker",
  "State"])`. A ring marks a gap that is less than chance gives. That is not a miss, and about one feature in 40 does it
  by chance.
- **`plot_over_time()`** needs a time column. It uses months, or longer periods if there are over 24. Change that with
  `every="1q"`.
- **`plot_calibration()`** draws the best curve that never falls, so it needs no bins. Where the curve is outside the
  shaded band, the model is too high or too low.
- **`plot_gini()`** shows how well the model separates high risks from low ones. It can only be compared between models
  on the same data. Even a perfect model has a Gini below 1.
- **`plot_residuals()`** checks the distribution. For claim counts, points above the line at the right mean that repeat
  claims are more common than Poisson gives. Predictions can still be right on average, but simulated totals would vary
  too little. [`+ tails`](tails.md#the-distribution) can correct this. It does not apply to yes or no targets.

## Checking a new period

When results for a later period arrive, ask whether the model still works:

```python
later = CleanData(LoadData("motor_2026.csv", decisions="decisions.toml"))
drift = EvaluateModel(build.model, later).check_drift(build.results)
```

```
glm on motor 2026 (cleaned), since motor 2025 (test):
  level: A/E 1.116 (1.085 to 1.148), and 0.988 before. Clearly changed.
  spread: differences between rows are 101% of those predicted (89% to 112%), and 93% before. No clear change.
  groups: none moved against the others by more than chance would. ...
  Rescale: only the level is off. Multiply predictions by 1.116, if this period is a fair guide to the next.
```

| If this changed | It means | `drift.advice` |
| --- | --- | --- |
| Nothing | No sign that the model is out of date | `keep` |
| Only the level | Every row costs more or less by the same share, as with inflation | `rescale` |
| The spread | The model's differences between rows are now too large or too small | `refit` |
| A group, in `drift.groups` | Some rows have moved and others have not, so one factor cannot fix it | `refit` |

- **Compare like with like.** Recent claims are often incomplete, which looks like a fall in the level. Use claims of
  the same age as in the earlier period, or allow for claims [not yet reported](preparing.md#claims-not-yet-reported)
  or [still growing](preparing.md#claims-that-are-still-growing). Put amounts in the same money as the training data.
- **"No clear change" is not "no change".** With 20,000 policies in each period, a 28% rise in a region that held 20% of
  them was missed four times in ten, and taken for a change of level three times in ten. With 100,000 it was always
  found. Read the ranges.
- **It can be wrong.** If nothing has changed, it says so about 9 times in 10, or 8 in 10 if the mix of rows has moved a
  lot. See what moved with `build.test.plot_mix(later)`.
- **The advice is a starting point.** It does not know why results changed, or what a refit would cost you.

## Keeping the results

| To get | Use |
| --- | --- |
| One web page to email or keep | `build.report("motor.html")`. See [One report](charts.md#one-report) |
| Every table in a workbook | `build.save_tables("motor.xlsx")` |
| A record of the data, settings, versions and results, to complete and sign off | `results.save_record("motor_record.md")`. See [Australian guidance](professional_guidance.md#records-and-checks) |
