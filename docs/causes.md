# Possible causes

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`SuggestCauses` helps you choose which columns to look at first. **It suggests possible causes for you to check. It does
not prove them.** It shows:

- which columns add information about the target (the column you want to predict)
- which columns only rise and fall with those
- how the features may affect one another.

```python
from modelling_toolkit import SuggestCauses

causes = SuggestCauses(train)  # train is from SplitData, or build.train from BuildModel
causes.drivers  # each feature and how it relates to the target
causes.links  # each pair of linked columns, and how stable the direction is
causes.plot().save("causes.png")
```

For 406,808 French motor policies, it takes 2 seconds:

![What adds information about motor claims](images/motor_causes.png)

**An example that also uses other methods:** [`choosing_factors.py`](../examples/choosing_factors.py).

## Reading the tables

**`drivers`** gives each feature a role:

| Role | Meaning | What to do |
| --- | --- | --- |
| direct | Adds information whatever else is known | Keep it as a factor. Before you call it a cause, ask whether changing it would change the target |
| indirect | May act through a direct column | Leave it out if the direct column is always available |
| related | Predicts the target alone, but adds nothing once the direct columns are known | Avoid relying on it. It only stands in for other columns |
| none | No sign of a relationship | Usually safe to drop |

- **`stability`** is the share of 30 random halves of the data that agree. **It says how repeatable a finding is, not how
  likely the column is to be a cause.** A column that only stands in for the real cause can be perfectly stable.
- **`strength`** is the share of variation that only this column explains. It is always small for rare events.

**`links`** gives each pair of linked columns a `direction`:

| `direction` | Meaning |
| --- | --- |
| assumed | Comes from timing. See [Say what you know](#say-what-you-know) |
| strong | At least 90% of the halves agree |
| likely | At least 60% agree |
| unsettled | Fewer agree |

`causes.edges` has the same links as pairs, for use in a Bayesian network.

## Reading the charts

`causes.plot()` draws the graph of links, and `causes.plot_drivers()` ranks the features. See the
[pictures](charts.md#causes-and-changes).

- **In the graph, pale links are weak.** They explain less than 5% of the variation in the column they point to.
- **In the ranking, compare the two dots in each row.** The pale dot shows what the column explains alone. The other shows
  what it adds to the direct columns. If they are far apart, other columns already hold most of its information.
- **Bars show how often a column is direct** in random halves of the data. The title counts only columns that are direct in
  at least 90% of them.

## Say what you know

Data alone cannot settle many directions. Often, saying which columns came first does:

```python
SuggestCauses(train, order=["Region", ["VehAge", "VehGas"], "BonusMalus"])
```

A column cannot be caused by one that comes later in the list. Columns in the same inner list have no set order between
them. Columns that you leave out can go anywhere.

Three things are always assumed:

- Features were known before the target.
- Nothing causes the time column.
- Nothing causes a person's age, sex, birth date or ethnicity. These columns are found by name, and a message lists them.

## When it is wrong

**The main risk is a cause that is missing from your data.** Its effects can then look as if they cause one another. Two
examples from public data:

- **`BonusMalus` is "direct" for motor claims, with 100% stability.** It is a record of past claims. So it stands in for
  driving skill, which is not in the data. It is a good rating factor, but resetting it would not prevent a claim.
- **In the bank marketing data, a housing loan "strongly" causes the month of the call.** More likely, the bank called
  different customers at different times.

**How often suggestions were right.** This was tested on 150 datasets with known causes: 90 simulated, and 60 from
published networks. In half of them, a quarter of the features were then hidden. "Right" means that the cause leads to the
effect, directly or through other columns.

| Suggestion | Nothing hidden | A quarter hidden |
| --- | --- | --- |
| Direct column causes the target, stability of 90% or more | 97% | 88% |
| Direct column causes the target, less stable | 88% | 70% |
| Link between features, "strong" | 98% | 85% |
| Link between features, "likely" | 88% | 64% |
| Link between features, "unsettled" | 64% | 55% |

Real data has hidden causes, so expect no better than the right-hand column.

**Other limits:**

- **It misses a cause that matters only in combination** with another column.
- **It assumes no feedback.** An example of feedback is price affecting claims while claims affect price.
- **It leaves out a column that another one determines,** such as an age band made from age. Their effects cannot be
  separated.
- **It uses only the 40 features that predict best alone.** With 40, it takes about 35 seconds.

**To confirm a cause that matters,** use an experiment, such as a randomised price test, or a change that affected only
some customers. [`MeasureChange`](change.md) measures the effect of either.

The reasons for these choices are in the [design notes](design/causes.md).
