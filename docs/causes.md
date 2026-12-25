# Possible causes

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`SuggestCauses` shows which columns add information about the target, which only move with those that
do, and how the features may affect one another. **It gives you possible causes to check, not proof.**

```python
from modelling_toolkit import SuggestCauses

causes = SuggestCauses(train)  # train is from SplitData, or build.train from BuildModel
causes.drivers  # each feature and how it relates to the target
causes.links  # each pair of linked columns, and how stable the direction is
causes.plot().savefig("causes.png")
```

For 406,808 French motor policies, it takes 2 seconds:

![What adds information about motor claims](images/motor_causes.png)

**With other methods:** [`choosing_factors.py`](../examples/choosing_factors.py).

## Reading it

| Role in `drivers` | Meaning | What to do |
| --- | --- | --- |
| direct | Adds information whatever else is known | Keep it as a factor. To call it a cause, ask whether changing it would change the target |
| indirect | May act through a direct one | Leave it out if the direct one is always available |
| related | Predicts alone, but adds nothing once the direct ones are known | A stand-in. Avoid relying on it |
| none | No sign of a relationship | Usually safe to drop |

`stability` is the share of 30 random halves of the data that agree. **It says how repeatable a
finding is, not how likely it is to be a cause:** a stand-in can be perfectly stable. `strength` is the share of
variation that only this column explains, which is always small for rare events.

In `links`, `direction` is "assumed" from timing, "strong" (at least 90% of the halves agree),
"likely" (at least 60%) or "unsettled". `causes.edges` has the same links as pairs, for a Bayesian
network.

## Charts

| Question | Chart |
| --- | --- |
| What may drive the target, and what is linked to what? | `causes.plot()` |
| How strong and repeatable is each driver? | `causes.plot_drivers()` |

- **In the graph, pale links are weak.** They explain less than 5% of the variation in the column they point to.
- **In the ranking, compare the two dots in each row.** The pale one is what the column says alone. The other is
  what it adds to the direct ones. If they are far apart, most of what it says is already in other columns.
- **Bars show how often a column is direct** in random halves of the data. The title counts only those that are
  direct in at least 90%.

Both take the [same options](charts.md) as every chart, such as `highlight="BonusMalus"`.

## Tell it what you know

Many directions cannot be found from data at all. Saying what came first often settles them:

```python
SuggestCauses(train, order=["Region", ["VehAge", "VehGas"], "BonusMalus"])
```

A column cannot be caused by one that comes later. Columns that you leave out can go anywhere. Three
things are assumed without asking:

- Features were known before the target.
- Nothing causes the time column.
- Nothing causes a person's age, sex, birth date or ethnicity, which are found by name and reported.

## When it is wrong

**The main risk is a cause that is missing from your data.** It makes its effects look as if they
cause one another. Two examples from public data:

- **`BonusMalus` is "direct" for motor claims, with 100% stability.** It is a record of past claims,
  so it stands in for driving skill, which is not in the data. It is a good rating factor, but
  resetting it would not prevent a claim.
- **In the bank marketing data, a housing loan "strongly" causes the month of the call.** More likely,
  the bank called different customers at different times, and the year is not in the data.

This is how often suggestions were right in 150 datasets with known causes: 90 simulated ones, and 60
from two published networks, one of car insurance and one of child health. In half of them, a
quarter of the features were then hidden. "Right" means that the cause does lead to the effect,
directly or through other columns.

| Suggestion | Nothing hidden | A quarter hidden |
| --- | --- | --- |
| Direct column causes the target, stability of 90% or more | 97% | 88% |
| Direct column causes the target, less stable | 88% | 70% |
| Link between features, "strong" | 98% | 85% |
| Link between features, "likely" | 88% | 64% |
| Link between features, "unsettled" | 64% | 55% |

About 90% of the true direct causes were found. Real data has hidden causes, so use the right-hand
column at best. On the car insurance network, "strong" fell further, to 69%. These are averages: a
column that stands in for a hidden cause, as `BonusMalus` does, is not a cause however stable it is.

Other limits:

- **It misses a cause that only matters in combination** with another column.
- **It assumes no feedback,** such as price affecting claims and claims affecting price.
- **It leaves out a column that another one determines,** such as an age band, because their effects
  cannot be separated.
- **It uses the 40 features that predict best alone.** With 40, it takes about 35 seconds.

To confirm a cause that matters, use an experiment, such as a randomised price test, or a change
that affected only some customers. [`MeasureChange`](change.md) measures either.
