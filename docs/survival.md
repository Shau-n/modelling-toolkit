# How long things last

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Use this guide to model the time until something happens: until customers lapse, claims close or people die. This is called
survival analysis. In such data, some rows have not ended yet. If you leave those rows out, or count them as finished, the
typical time looks too short. These functions use them correctly.

```python
from modelling_toolkit import (
    CompareSurvival,
    EstimateSurvival,
    EvaluateSurvival,
    FitSurvival,
    MakeLifetimes,
    SplitData,
)

policies = MakeLifetimes(
    "policies.csv", start="Inception", end="Ended", ended="Reason", observed_from="2020-01-01"
)
EstimateSurvival(policies, by="Channel").plot()  # straight from the data, with no model

train, test, holdout = SplitData(policies)
comparison = CompareSurvival(train, ["cox", "weibull", "xgboost"])
lasting = comparison.fit()
EvaluateSurvival(lasting, test).plot()  # does each group last as long as expected?
lasting.predict(new_policies, at=[1, 2, 5])  # the chance that each is still going
```

This chart is for 7,032 telephone customers. 73% of them had not left:

<img src="images/survival.png" width="600" alt="Share still going by contract, above the number of customers behind it">

**A full analysis:** [`customer_churn.py`](../examples/customer_churn.py).

## The data

Use one row for each lifetime. Give it dates (`start`, `end`), or a length (`time`, `ended`). The result is an ordinary
`Dataset`, so `CleanData` and `SplitData` work as usual.

| Your data | What to pass |
| --- | --- |
| Ends in several ways, such as lapse and claim | `ended=` the column that names the ending. Empty means still going |
| Leaves out anything that ended before records began | `observed_from=` that date. Without it, old rows make lifetimes look too long |
| Is only needed for a yes or no, such as "claimed within 5 years" | `within=5`, and `ending="claim"`. See [the guide](preparing.md#yes-or-no-within-a-fixed-time) |
| Has a new row each time details change | `subject=` the column that says who it is, and `origin=` when their time started |

**Use only what was known at the start of each row.** For example, a policy that lasts longer has more time to make claims.
So "number of claims" over the whole policy looks like a reason for lasting, when it is a result of it. Add a new row at
each change instead.

## Which model

**Start with `cox`,** and check how much a stronger engine adds.

| Engine | Use it for |
| --- | --- |
| `cox` | Ratios that are easy to explain. It assumes nothing about how the overall risk changes over time |
| `weibull`, `lognormal`, `loglogistic` | Times beyond the data. Each assumes a shape for the curve, and the answer is only as good as that shape |
| Any engine of `FitModel`, such as `xgboost` or `"glm + interactions"` | The best predictions. Time passed is one of its features, so it finds effects that change over time |

The table shows the share of deviance explained on unseen rows (rows the model was not fitted on) of six public datasets.
This is the share of prediction error that the model removes, compared with a model with no factors:

| | Customers | Breast cancer | Blood test | Blood disorder | Breast cancer, small | Prison release |
| --- | --- | --- | --- | --- | --- | --- |
| Rows | 7,032 | 2,982 | 7,871 | 1,384 | 686 | 432 |
| `cox` | 23.8% | 6.9% | 14.7% | 7.0% | 4.9% | 0.0% |
| `weibull` | 20.8% | 6.8% | 13.0% | 5.0% | 3.8% | 0.6% |
| `xgboost` | 25.7% | 7.7% | 15.0% | 7.4% | 4.5% | 0.0% |
| `glm + interactions` | 25.3% | 7.8% | 14.7% | 7.1% | 5.0% | −0.8% |

**Do not use a curve beyond the data if it fits badly within it.** It will be worse beyond. On customers, Weibull expected
half of the departures seen in the first month.

What works in `FitModel` also works here, such as [combined engines](combining.md) and [`+ tails`](tails.md). To hold a
feature to [one direction](monotone.md), pass `params={"monotone": {"Age": "increasing"}}`. The risk then never falls as
the feature rises.

## Hazard ratios

The hazard is the rate of ending among rows that are still going. A hazard ratio of 2 means ending at twice that rate. **It
does not mean half the time, or twice the chance.** For those, use `lasting.expected_time(rows)` and
`lasting.predict(rows, at)`. `weibull`, `lognormal` and `loglogistic` give time ratios instead, where 2 does mean lasting
twice as long.

**Read a ratio as an average, because most effects fade or grow over time.** The fit names those that clearly change. With
many rows, even a small change is clear, so look at its size with `plot_over_time`:

<img src="images/survival_over_time.png" width="600" alt="Hazard ratio of monthly charges in four periods">

If the change matters, or groups differ in ways the data does not explain, add one of these to `params`:

| You want to | Pass in `params` |
| --- | --- |
| Give a feature a separate effect in each period | `"varies": "monthly_charges"` |
| Give each level of a feature its own baseline risk over time, with no ratio | `"strata": "contract"` |
| Allow for groups that share a risk nothing in the data explains, such as a broker (this is called frailty) | `"frailty": "broker"` |
| Fit the textbook model | `"straight": True, "prior_sd": None` |

To compare groups with no model, use `EstimateSurvival(data, by="contract").mean_time()`. It gives the average time each
group lasts, up to a date.

## Several endings

If rows can end in several ways, each ending has its own model. Every chance allows for the other endings. Pass
`cause="lapse"` for one of them. Do not treat claims as "not lapsed yet". That would overstate lapses, because a policy
that has claimed can no longer lapse.

**A ratio is about the rate, not the chance.** For example, suppose that something halves claims and leaves the rate of
lapsing the same. Its ratio for lapses is 1. More policies are then left to lapse, so the chance of lapsing rises. Check
`lasting.predict(rows, 5, cause="lapse")` before you say what a feature does.

## Testing

`EvaluateSurvival` counts how many rows ended, against how many were expected to in the time each was observed. All the
charts in [Testing](testing.md) work, with 1 as the average rate. It prints four numbers:

| Number | Good value |
| --- | --- |
| `explains` (deviance explained, against a model with no factors) | Above 0 |
| `A/E` (actual endings divided by expected) | 1 |
| `slope` | 1. Below 1, the model overstates high risks and understates low ones |
| `concordance` (how often it picks which of two rows ends first) | Close to 1. 0.5 is chance |

**Concordance does not test the number or timing of endings.** On customers, Weibull scores 0.864 and Cox 0.865. Yet
Weibull misses half of the departures in the first month. Look at `results.plot()` and `results.plot_ae_by_time()` as
well.

## Limits

- **Leaving the data must be unrelated to risk.** If people disappear from the data because they are about to end, every
  method here is too optimistic. Nothing in the data will show it.
- **Predictions from `cox` and from `FitModel` engines stop at the last time in the data.** `lasting.last` is that time.
- **Ranges treat rows as independent,** unless `subject=` names the rows that belong together.
- **Frailty assumes that the shared risk follows a gamma distribution.** With fewer than about 50 groups, its variance is
  only approximate.
- **This follows one state to its end.** For moves back and forth, use a [Markov chain](markov.md). Its
  `transitions.lifetimes("open")` gives the time spent in one state to the functions here.

The reasons for these choices are in the [design notes](design/survival.md).
