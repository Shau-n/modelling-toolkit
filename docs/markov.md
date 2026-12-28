# Moves between states

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Follow claims, policies, loans or people as they move between states, such as open, settled and reopened,
with a Markov chain. It gives the chance or rate of each move, how many will be in each state, and what that costs.

```python
from modelling_toolkit import FitMarkov, MakeTransitions

transitions = MakeTransitions(
    "claims.csv",  # a row for each claim at each year end
    subject="ClaimNo",
    time="Year",
    state="Status",
    origin="AccidentYear",
)
chain = FitMarkov(transitions, changes_at=[1, 2, 3, 5])

chain.moves  # the chance of each move, with a 95% range
chain.forecast(5)  # how many will be open or settled at each of the next 5 year ends
print(chain.explain())  # what it says, and how far to trust it
chain.plot_past("open", at=2).save("past.png")
```

**Check it before you use it.** A chain assumes that the next move depends on the present state alone, which is
often wrong. For 102,317 French liability claims, one set of chances expects 11% of those open after 2 years to
be open after 4. In fact, 24% were:

![Claims open after 2 years: actual and expected share still open](images/claim_status.png)

With `changes_at=[1, 2, 3, 5]`, as above, it expects 25%. Even then, `chain.look_back(1)` shows 2,131 settlements in the
latest year where earlier years suggest 2,679. The chain does not know that settlement has slowed.

**A full analysis:** [`illness_and_recovery.py`](../examples/illness_and_recovery.py).

## What your data can look like

| Your data | What it gives | Say so with |
| --- | --- | --- |
| The state once in every period, such as each year end | The chance of each move in one period | `observed="periods"` |
| A row for each change, at its exact time. `stop=` and `next=` are optional | The rate of each move for each unit of time | `observed="changes"` |
| The state at irregular visits, which can change unseen in between | Rates, allowing for what was not seen | `observed="visits"` |
| One row for each subject, with a date for each state | The rate of each move | `state={"open": "Reported", "settled": "Settled"}` |
| Finished counts of moves | The chance of each move | `state="From"`, with `next=` and `count=`, or a column for each state |
| A published table, or your own assumptions | Everything that needs no data | `MakeChain` instead |

The first three are told apart by the gaps between rows, and a message says which was chosen.

- **`origin=`** is what time is measured from, such as the accident date. The default is when each subject was first seen.
- **`until=`** is when watching stopped, for a record of changes. Those still in a state count up to then.
- **`leaves="lapsed"`** names what happened to those who disappear before the last period. Without it, they are
  taken as no longer watched, which is wrong if leaving says something about them.
- **`exact=["dead"]`** is for visits, when the time of an ending is known exactly.

## When the past matters

`chain.checks` tests whether chances depend on the time since the origin, the time in the state, calendar time or
the state before. A note names those that are both clear and large.

| It depends on | What to do |
| --- | --- |
| The time since the origin | `FitMarkov(transitions, changes_at=[1, 2, 5])` |
| The time in the state | `MakeTransitions(..., split={"open": 3})` gives the first, second and later periods their own chances. With exact times, `transitions.lifetimes("open")` is a dataset for a survival model |
| The state before | Name states that say so, such as "open again" |
| Calendar time | Judge which years the future will be like. `chain.look_back(1)` compares the latest |
| Your own columns | `chain.check_by("Region")`, then a model, as below |

`chain.past_from("open", at=2)` follows only those who were open after 2 years. **What it calls actual needs no Markov
assumption, so trust it over the chain where they differ.** It has less data behind it, so its range is wider.

## Different chances for different subjects

```python
chain = FitMarkov(transitions, engine="glm")  # or "xgboost", or any engine for FitModel
chain.given(Region="North", elapsed=2).matrix(3)
chain.predict(open_claims, periods=3)  # a chance of each state for every row
transitions.dataset("open", "settled")  # one move, to split, compare and test models on
```

It fits a model for each move with your other columns and the time elapsed. These have no ranges, and
were not tested on unseen data, so test the move that matters with `EvaluateModel` first.

## What it costs

```python
chain.value({"open": 2_000}, {("open", "settled"): 15_000}, yields=0.04)
```

This is the expected value now of 2,000 for each period that starts open and 15,000 on each settlement. Payments
are discounted from the middle of each period. `enough_75` and `enough_95` allow for luck and for uncertainty in
the chances, but the amounts are taken as certain.

## Reading the charts

[All of them, with pictures](charts.md#moves-between-states).

- **`chain.plot(5)`** has the state now in rows, and 5 periods later in columns. Rows with under 30 chances to move are pale.
- **`chain.plot_moves()`** shows, of those who leave a state, the share who go to each other. It does not show how
  soon: the time in each box does.
- **`chain.plot_past()`** compares what happened with the chain. If a dot's bar misses the line by a lot, the chain
  is wrong there. About 1 in 20 miss by chance.

## Limits

- **Ranges take subjects as independent.** A court ruling or recession that moves many at once makes the truth less
  certain than they say.
- **Use rates to change the length of a period.** `chain.matrix(1 / 12)` is one month of a chain with yearly rates. Yearly chances cannot
  always be cut into months, so fit monthly data instead.
- **Visits need enough of them** to tell moves apart. A note names any rate that the data cannot settle.
- States must be seen. Hidden states, such as a market that switches between calm and crisis, are not covered.

[Why it works this way](design/markov.md).
