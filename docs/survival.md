# How long things last

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Use this for the time until something happens, when some rows are still waiting: customers until they lapse, claims
until they close, lives until death. Leaving those rows out, or counting them as finished, makes lives look short.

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
EvaluateSurvival(lasting, test).plot()  # does each group last as long as it should?
lasting.predict(new_policies, at=[1, 2, 5])  # the chance that each is still going
```

This is 7,032 telephone customers, 73% of whom had not left:

<img src="images/survival.png" width="600" alt="Share still going by contract, above the number of customers behind it">

**A full analysis:** [`customer_churn.py`](../examples/customer_churn.py). **Why it works this way:**
[design notes](design/survival.md).

## The data

One row for each lifetime, with dates (`start`, `end`) or with a length (`time`, `ended`). The result is an ordinary
`Dataset`, so `CleanData` and `SplitData` work as usual.

| Your data | What to pass |
| --- | --- |
| Ends in several ways, such as lapse and claim | `ended=` the column that names them. Empty means still going |
| Leaves out anything that ended before records began | `observed_from=` that date. Without it, old rows look too long-lived |
| Is only needed for a yes or no, such as "claimed within 5 years" | `within=5`, and `ending="claim"`. See [the guide](preparing.md#yes-or-no-within-a-fixed-time) |
| Has a new row when details change | `subject=` who it is, and `origin=` when their clock started |

**Only use what was known at the start of each row.** "Number of claims" for the whole policy is higher because the
policy lasted, and will look like a reason that it did. Add a row at each change instead.

## Which model

| Engine | Use it for |
| --- | --- |
| `cox` | Ratios that are easy to explain, with nothing assumed about how risk moves over time |
| `weibull`, `lognormal`, `loglogistic` | Times beyond the data. They are only as good as the shape you choose |
| Any engine of `FitModel`, such as `xgboost` or `"glm + interactions"` | The best predictions. It is told the time passed, so it finds effects that change |

Share of deviance explained on unseen rows of six public datasets:

| | Customers | Breast cancer | Blood test | Blood disorder | Breast cancer, small | Prison release |
| --- | --- | --- | --- | --- | --- | --- |
| Rows | 7,032 | 2,982 | 7,871 | 1,384 | 686 | 432 |
| `cox` | 23.8% | 6.9% | 14.7% | 7.0% | 4.9% | 0.0% |
| `weibull` | 20.8% | 6.8% | 13.0% | 5.0% | 3.8% | 0.6% |
| `xgboost` | 25.7% | 7.7% | 15.0% | 7.4% | 4.5% | 0.0% |
| `glm + interactions` | 25.3% | 7.8% | 14.7% | 7.1% | 5.0% | −0.8% |

What works in `FitModel` works here too, such as [joined engines](combining.md) and [`+ tails`](tails.md). To hold a
feature to [one direction](monotone.md), pass `params={"monotone": {"Age": "increasing"}}`: the risk then never falls as it
rises.

So start with `cox`, and check what a stronger engine adds. **A curve that fits badly within the data will be worse
beyond it.** On customers, Weibull expected half of the departures seen in the first month.

## Hazard ratios

A ratio of 2 means ending at twice the rate, among those still there. It does not mean half the time, or twice the
chance. For those, use `lasting.expected_time(rows)` and `lasting.predict(rows, at)`. The curves give time ratios instead,
where 2 does mean lasting twice as long.

**Most effects fade or grow, so read a ratio as an average.** The fit names those that clearly change. With many
rows even a small change is clear, so look at its size with `plot_over_time`:

<img src="images/survival_over_time.png" width="600" alt="Hazard ratio of monthly charges in four periods">

| If it matters | Pass in `params` |
| --- | --- |
| Give a feature an effect for each period | `"varies": "monthly_charges"` |
| Drop its ratio, and give each of its values a baseline | `"strata": "contract"` |
| Groups share a risk that nothing in the data explains, such as a broker | `"frailty": "broker"` |
| You want the textbook model | `"straight": True, "prior_sd": None` |

To compare groups with no model, use `EstimateSurvival(data, by="contract").mean_time()`: how long each lasts on
average, up to a date.

## Several endings

Each has a model of its own, and every chance allows for the others. Pass `cause="lapse"` for one of them. Treating
claims as "not lapsed yet" would overstate lapses, because a policy that has claimed can no longer lapse.

**A ratio is about the rate, not the chance.** If something halves claims, more policies are left to lapse, so the
chance of lapsing rises though its ratio is 1. Check `lasting.predict(rows, 5, cause="lapse")` before you say what a
feature does.

## Testing

`EvaluateSurvival` counts how many ended against how many were expected to, given how long each row was watched. So all
of the charts in [Testing](testing.md) work, with 1 as the average rate. It prints four numbers:

| | A good value |
| --- | --- |
| `explains` | Above 0, against a model with no factors |
| `A/E` | 1 |
| `slope` | 1. Below it, high and low risks are overstated |
| `concordance` | How often it picks which of two ends first. 0.5 is chance |

**Concordance says nothing about level or timing.** On customers Weibull scores 0.864 and Cox 0.865, yet Weibull misses
half of the first month. Look at `results.plot()` and `results.plot_ae_by_time()` as well.

## Limits

- **Leaving must be unrelated to risk.** If people vanish from the data because they are about to end, every method here
  is too optimistic, and nothing in the data will show it.
- **Predictions from `cox` and engines stop at the last time in the data.** `lasting.last` is that time.
- **Ranges treat rows as independent** unless `subject=` names what they share.
- **A frailty assumes gamma-distributed risk,** and with under about 50 groups its variance is rough.
- **This follows one state to its end.** For moves back and forth, use a [Markov chain](markov.md). Its
  `transitions.lifetimes("open")` gives the stays in one state to the functions here.
