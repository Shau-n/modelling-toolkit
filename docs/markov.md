# Moves between states

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Use this guide to follow claims, policies, loans or people as they move between states, such as open, settled and
reopened. `FitMarkov` fits a Markov chain, which is a model where the next move depends only on the present state. It
gives:

- the chance or rate of each move
- how many will be in each state at a later date
- what that costs.

```python
from modelling_toolkit import FitMarkov, MakeTransitions

transitions = MakeTransitions(
    "claims.csv",  # a row for each claim at each year end
    subject="ClaimNo",
    time="Year",
    state="Status",
    origin="AccidentYear",
)
chain = FitMarkov(transitions, changes_at=[1, 2, 3, 5])  # new chances after 1, 2, 3 and 5 years

chain.moves  # the chance of each move, with a 95% range
chain.forecast(5)  # how many will be open or settled at each of the next 5 year ends
print(chain.explain())  # what it says, and how far to trust it
chain.plot_past("open", at=2).save("past.png")
```

**Check the chain before you use it.** The assumption that only the present state matters is often wrong. For example,
take 102,317 French liability claims. With one set of chances for all years, the chain expects 11% of claims open after 2
years to be open after 4. In fact, 24% were:

![Claims open after 2 years: actual and expected share still open](images/claim_status.png)

With `changes_at=[1, 2, 3, 5]`, as above, it expects 25%. Even this chain does not know that settlement has slowed.
`chain.look_back(1)` shows 2,131 settlements in the latest year, where earlier years suggest 2,679.

**A full analysis:** [`illness_and_recovery.py`](../examples/illness_and_recovery.py).

## What your data can look like

A subject is whatever you follow, such as a claim or a person.

| Your data | What you get | Option to set |
| --- | --- | --- |
| The state once in every period, such as each year end | The chance of each move in one period | `observed="periods"` |
| A row for each change, at its exact time. `stop=` and `next=` are optional | The rate of each move for each unit of time | `observed="changes"` |
| The state at irregular visits, which can change unseen in between | Rates that allow for changes nobody saw | `observed="visits"` |
| One row for each subject, with a date for each state | The rate of each move | `state={"open": "Reported", "settled": "Settled"}` |
| Finished counts of moves | The chance of each move | `state="From"`, with `next=` and `count=`, or a column for each state |
| A published table, or your own assumptions | Everything that needs no data | Use `MakeChain` instead |

If you leave out `observed=`, the toolkit chooses one of the first three from the gaps between rows. A message says which.

More options for `MakeTransitions`:

- **`origin=`** is the point that time is measured from, such as the accident date. The default is when each subject was
  first seen.
- **`until=`** is when observation stopped, for data with a row for each change. Subjects still in a state count up to
  then.
- **`leaves="lapsed"`** names what happened to subjects who disappear before the last period. Without it, they are taken
  as no longer observed. That is wrong if leaving tells you something about them.
- **`exact=["dead"]`** is for visits, when the time of an ending is known exactly.

## When the past matters

`chain.checks` tests whether the chances depend on anything besides the present state. A note names each dependence that
is both clear and large.

| The chances depend on | What to do |
| --- | --- |
| The time since the origin | `FitMarkov(transitions, changes_at=[1, 2, 5])` |
| The time in the state | `MakeTransitions(..., split={"open": 3})` gives the first, second and later periods their own chances. With exact times, `transitions.lifetimes("open")` gives a dataset for a [survival model](survival.md) |
| The state before | Create states that record it, such as "open again" |
| Calendar time | Judge which years the future will be like. `chain.look_back(1)` compares the latest year |
| Your own columns | `chain.check_by("Region")`, then fit a model as [below](#different-chances-for-different-subjects) |

`chain.past_from("open", at=2)` follows only the subjects who were open after 2 years. **Its "actual" figures do not
assume a Markov chain, so trust them over the chain where the two differ.** They use less data, so their range is wider.

## Different chances for different subjects

You can fit a model for each move, using your other columns and the time elapsed:

```python
chain = FitMarkov(transitions, engine="glm")  # or "xgboost", or any engine for FitModel
chain.given(Region="North", elapsed=2).matrix(3)
chain.predict(open_claims, periods=3)  # a chance of each state for every row
transitions.dataset("open", "settled")  # one move, to split, compare and test models on
```

**These chances have no ranges, and are not tested on unseen data** (rows the model was not fitted on). Test the move that
matters to you with `EvaluateModel` first.

## What it costs

```python
chain.value({"open": 2_000}, {("open", "settled"): 15_000}, yields=0.04)
```

This example costs 2,000 for each period that starts open, and 15,000 for each settlement. The result is the expected
value today. Each payment is discounted from the middle of its period.

`enough_75` and `enough_95` are amounts that would be enough 75% and 95% of the time. They allow for chance and for
uncertainty in the chances of each move. They take the costs you enter as certain.

## Reading the charts

[See a picture of each chart](charts.md#moves-between-states).

- **`chain.plot(5)`** shows the present state in rows, and the state 5 periods later in columns. Rows based on fewer than
  30 chances to move are pale.
- **`chain.plot_moves()`** shows where subjects go when they leave a state, as shares. The shares do not show how soon
  they leave. The time in each box does.
- **`chain.plot_past()`** compares what happened with what the chain expects. If a dot's bar misses the line by a lot, the
  chain is wrong there. About 1 bar in 20 misses by chance.

## Limits

- **Ranges treat subjects as independent.** A court ruling or a recession can move many subjects at once. The truth is
  then less certain than the ranges say.
- **To change the length of a period, use rates.** For a chain with yearly rates, `chain.matrix(1 / 12)` gives the chances
  for one month. Yearly chances cannot always be divided into months, so fit monthly data instead.
- **Visits need enough data to separate the moves.** A note names any rate that the data cannot settle.
- **Every state must be recorded in the data.** Hidden states are not covered, such as a market that switches between calm
  and crisis.

The reasons for these choices are in the [design notes](design/markov.md).
