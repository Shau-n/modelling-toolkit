# Measure a change

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`MeasureChange` estimates how much a change moved the target, such as a new price, excess or claims
rule. It compares what happened with what would have happened without the change.

```python
from modelling_toolkit import LoadData, MeasureChange

data = LoadData("motor.csv", target="Claims", exposure="Exposure", time="StartDate")
effect = MeasureChange(data, "2023-01-15", affected={"Region": "R24"})  # do not split the data
effect.plot().save("effect.png")
```

This is real motor data with invented dates, and a 10% cut in claims made in one region:

```
Effect of the change in 'motor' from 2023-01-15 on Claims: -9.4% (-16.0% to -2.2%)
  difference in differences: Region R24 against 21 other groups, 25 periods before and 12 after
  total since then: -193 against expected
  check: pretending that it began at 2022-01-15 finds no clear effect: -2.4% (-8.8% to +4.5%)
```

The brackets hold a 95% range, which allows for chance. **Read the check before the effect.** It runs the same method on the
time before the change, where there was no effect to find. If it finds one, do not rely on the result. The check finds
one by chance about 1 time in 15.

**An example with other methods:** [`seat_belt_law.py`](../examples/seat_belt_law.py).

## Choose a method

Each method estimates what would have happened without the change in a different way. The "affected" group is the one
that the change applied to, and the "others" are the comparison group.

| `method` | Expected without the change | Use it when |
| --- | --- | --- |
| `difference_in_differences` | The affected group's own level, moved as the others moved | Some groups were not affected. The default with `affected` |
| `synthetic_control` | The mix of other groups that moved most like the affected group before | Groups move differently. Needs 5 others and 5 periods before, and works better with 20 |
| `interrupted_time_series` | The affected group's own trend and season | Everyone was affected. The only choice without `affected` |

A comparison group is much safer than a time series. A time series counts anything else that happened at the same time
as an effect of the change.

California's 1988 tobacco law, by synthetic control. `effect.comparison` lists the mix of states:

![Cigarette sales in California, actual and expected](images/change.png)

## Reading the charts

`effect.plot()`, `plot_build_up()`, `plot_check()` and, for synthetic control, `plot_comparison()` are [pictured in the
gallery](charts.md#causes-and-changes).

- **Look at the build-up for an effect that fades or grows.** One period alone is usually too variable to judge, so
  use the total so far. The numbers are in `effect.build_up`.
- **The check supports an effect only if it could have noticed one that large.** If its range is so wide that it
  includes the effect, the check could have missed it, and the title says so.

## Useful options

- **`unit`** names what moves on its own, such as a broker, branch or region. The range depends on how far
  apart these units move by chance. By default it is the column in `affected`, if at least three
  of its values were not affected. Otherwise customers or rows are used, and a note says
  what the range then leaves out.
- **Totals work too,** with one row for each group and month. The range then comes from how far the two
  groups moved apart from month to month, so it needs at least 8 periods before the change.
- **To measure a number of rows,** such as policies sold, count the rows first: one row for each month and group. Put 0 where
  there were none, and leave out a month that the data only partly covers, or it looks like a fall.
- **`objective`** decides the kind of answer. Counts and skewed amounts give a percentage. Averages and yes or
  no targets give a difference. Pass `objective="tweedie"` for a percentage.
- **`period`** is a month by default. Periods are counted from the day of the change.

**To allow for a change in mix,** use expected claims from a model as the exposure. The effect is then on
actual claims divided by expected claims. Fit the model on data from before the change.

## When it is wrong

- **Recent claims are not fully reported,** which looks like an improvement. Adjust them for later reports and payments first, or leave
  out recent months.
- **A change that applies at renewal** reaches customers over a year. Use the policy start date as the
  time column, not the claim date.
- **Something else changed for the same group,** such as a storm or a competitor's price. No method here
  can tell the two apart.
- **The change moved the comparison group too,** for example if customers switched to it.
- **Groups changed at different dates.** Measure each date separately, and leave out those that had already changed.
- **A time series had long good or bad runs.** With strong ones, the 95% ranges included the true effect only 86 to
  89% of the time in simulations.
- **A time series had less than two years before the change.** Seasons are then not allowed for, and can look like an
  effect.
