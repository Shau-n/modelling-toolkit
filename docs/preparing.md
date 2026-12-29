# Preparing policies and claims

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Turn tables of policies, loans and claims into data that a model can use. Each step below replaces code that is long to
write and easy to get slightly wrong.

| You have | You want | Use |
| --- | --- | --- |
| Policies with start and end dates, and claims | Claims and time covered, for each period | [`MakeExposure`](#claims-and-time-covered) |
| Start and end dates | Whether each one ended within 5 years | [`MakeLifetimes(..., within=5)`](#yes-or-no-within-a-fixed-time) |
| A date for each status | Moves between states | [`MakeTransitions(state={...})`](#a-column-of-dates-for-each-status) |
| Two tables about the same policies | The same training and test policies in both | [`SplitData(..., like=train)`](#two-tables-one-split) |
| Amounts from several years | Amounts that can be compared | [`AdjustAmounts`](#amounts-from-different-years) |
| A claim frequency model and a claim cost model | One price, tested as one model | [`MultiplyModels`](#one-price-from-two-models) |

**Why it works this way:** [design notes](design/preparing.md).

## Claims and time covered

```python
data = MakeExposure(
    "policies.csv",
    start="Start",
    end="End",
    claims="claims.csv",
    event="AccidentDate",
    subject="PolicyNo",
    as_at="2026-06-30",
    every="quarter",
)
```

This gives one row for each policy and quarter. `exposure` is the years covered in that quarter, and `events` is the
number of claims. For example, a policy that starts on 15 February has 45 days of exposure in the first quarter of an
ordinary year. The result works with `CleanData`, `SplitData` and `FitModel` like any other data.

| To | Use |
| --- | --- |
| Take the date of the event from the same table, if each row has at most one | `event="Defaulted"`, without `claims` |
| Add up policies with the same details, for a smaller table | `by=["Region", "Product"]` |
| Also cut at each anniversary, to see how risk changes with time since the start | `elapsed="year"`, and `most_elapsed=9` to put 9 years and above together |
| Leave out the time before your claims records begin | `observed_from="2018-01-01"` |

- **`as_at` is the date that the data was extracted.** It is always needed. The data cannot show claims after that date, so
  counting the time after it would make claims look too rare.
- **Every event counts once.** One on the first day of a quarter belongs to that quarter. One on the day that cover
  stopped still counts.
- **Rows and events that do not fit are left out,** such as a claim outside the time covered. A note says how many.

### Claims not yet reported

Some accidents from last month have not been reported yet, so recent claims look too low. Name the date that each claim
was reported, and the toolkit allows for this:

```python
data = MakeExposure(..., claims="claims.csv", event="AccidentDate", reported="ReportDate")
```

It works out from your claims how long reports take. It then reduces the exposure (time covered) of recent periods to match. For example, if 60% of
claims are reported within a quarter, a quarter of cover counts as 60% of a quarter. A note lists the shares.

In 25 simulated portfolios, the latest quarter seemed to have 35% of its true claims. With `reported`, it had 102%, and
the three quarters before it had 100% to 101%.

- **It assumes that reports take as long as they used to.** If reporting has become faster or slower, use an earlier
  `as_at` instead.
- **It needs at least 30 claims,** and it assumes that no report takes longer than the longest delay with enough claims to judge.
- **It allows for claims that are missing,** and not for claims whose cost is still growing. For those, see
  [`developed`](#claims-that-are-still-growing).

## Yes or no within a fixed time

```python
data = MakeLifetimes(
    "loans.csv",
    start="Lent",
    end="Ended",
    ended="Reason",
    ending="default",
    within=5,
    as_at="2026-06-30",
)
```

The target, `ended`, is 1 if the loan defaulted within 5 years and 0 if not.

**Loans lent less than 5 years ago are left out, even those that have defaulted.** Nobody knows yet how the others will
end. Counting them as 0 makes the rate look too low. Keeping only those that have defaulted makes it look too high. On
800,000 loans of the US Small Business Administration, the true rate is 3.9%. With recent loans counted as 0, it seems
to be 3.3%.

To use recent loans as well, model [how long things last](survival.md) or [claims and time covered](#claims-and-time-covered).

## A column of dates for each status

```python
transitions = MakeTransitions(
    "loans.csv",
    subject="LoanId",
    state={"approved": "Approved", "lent": "Lent", "repaid": "Repaid", "defaulted": "Defaulted"},
    endings=["repaid", "defaulted"],
    until="2026-06-30",
)
```

List the states in the order that they happen. An empty date means that the loan never reached that state. Rows whose
dates are out of order are left out, with a note. The rest is in [Moves between states](markov.md).

## Two tables, one split

Policies and their claims need the same split. Split the second table like the first:

```python
train, test, holdout = SplitData(CleanData(policies))
claims_train, claims_test, claims_holdout = SplitData(CleanData(claims), like=train)
```

**Each claim goes where its policy went.** If each table is split by itself, the parts do not match. On the loans above,
55 of the 5,093 claims in the test years had been used to fit the claim cost model. The test then looks better than it
should.

Rows are matched on an identifier that both tables have, such as a policy number. If there is none, the same dates are
used. If a policy is in several parts, as happens with a row for each year, the dates decide as well.

## Amounts from different years

```python
data = LoadData("claims.csv", target="Cost", time="AccidentDate")
data = AdjustAmounts(data, inflation=0.04, to="2026-06-30")
train, test, holdout = SplitData(CleanData(data))
```

This multiplies each cost by the inflation from its own date to 30 June 2026. **Without it, a model learns the prices of
the training years and is too low for later ones.** Predictions are now in the money of June 2026.

- **You say how much is inflation.** The toolkit does not estimate it, because rising prices look the same as a move
  towards larger claims.
- **To use an index,** pass its levels by year or by date: `inflation={2024: 131.4, 2025: 136.2, 2026: 140.1}`.
- **Name other columns of money too,** such as `columns=["Cost", "SumInsured"]`. Otherwise an old sum insured of
  $100,000 is treated like a new one.
- **Give new data the same options, with the same `to`,** before you test the model on it.
- **Cap large claims after this step.** Otherwise a cap of $100,000 cuts more off recent claims than old ones.

### Claims that are still growing

The cost of a recent claim is often not final. Pass the share of the final cost that each year has reached:

```python
data = AdjustAmounts(data, inflation=0.04, developed={2024: 0.93, 2025: 0.8, 2026: 0.5})
```

A cost of $5,000 from 2026 then becomes $10,000. Years that are not listed are taken as final. If you have a
[claims triangle](reserving.md), use `developed=reserves.by_origin`.

- **For the average cost of a claim, use shares for the average.** A triangle of total cost also grows because more claims
  are reported. Divide its share by the share of claims reported. Without this, late claims are counted twice.
- **It corrects the average, and not each claim.** One claim may settle for far less and another for far more. Below a
  share of 30%, a note suggests leaving the claims out.

**Allow for both. Otherwise, two errors can cancel and the total looks right.** Inflation makes recent claims larger, and unfinished claims make
them smaller. In 20 simulated portfolios with 5% inflation, actual over expected claims (A/E) on the test set was:

| Allowed for | A/E |
| --- | --- |
| Nothing | 1.05 |
| Only inflation | 0.90 |
| Only unfinished claims | 1.16 |
| Both | 0.99 |

## One price from two models

```python
frequency = FitModel(train, "glm")  # the number of claims
severity = FitModel(claims_train, "glm")  # the cost of each claim
price = MultiplyModels(frequency, severity)

results = EvaluateModel(price, costs_test)  # each policy, with its total cost or 0
results.plot_lift()
price.plot_effect("DriverAge", train)  # through both models
```

The price is a model. It predicts and saves, and `EvaluateModel` tests it with nearly every chart. `price.parts` has the two
models, with their own charts, and `price.predict_parts(rows)` shows how each price was made.

- **Split all three tables [the same way](#two-tables-one-split).**
- **For the cost of each claim,** use the total cost as the target and the number of claims as the exposure.
- **Predictions multiply the two averages.** This is right if the models have the features that affect both. Check it with
  `results.plot_ae` on features that matter to claim numbers and cost.
- **It has no distribution of its own,** so `plot_residuals` works only on the two parts.
- **A chance for each policy times a loss for each dollar insured** does not give the average price in training. What the
  price explains is then measured against the average of the test rows. To compare it with another model, use both on the
  same test rows and look at A/E and the lift chart as well.

A full example: [`motor_pricing.py`](../examples/motor_pricing.py).
