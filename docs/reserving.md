# Reserving

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Estimate what is still to be paid on claims that have already happened.

```python
from modelling_toolkit import MakeTriangles, EstimateReserves

triangles = MakeTriangles(
    "payments.csv",
    origin="AccidentDate",
    valued="PaymentDate",
    paid="Paid",
    claim="ClaimNo",
    exposure={2022: 81_000, 2023: 84_500, 2024: 90_200},
)
reserves = EstimateReserves(triangles)

reserves.summary  # one row for each method
reserves.by_origin  # reserve, frequency and average cost for each accident year
reserves.percentile(75)  # enough in 75% of simulations
reserves.plot().savefig("reserves.png")
```

For US motor insurers from 1998 to 2007 (Friedland, 2010, in thousands of dollars):

```
  chain_ladder: 74,869,788, standard error 1,351,682 (2%), A/E 0.96 over the last 3 years
  bornhuetter_ferguson: 77,996,181, A/E 0.89 over the last 3 years
  bayesian: 69,276,539, standard error 2,046,785 (3%), A/E 1.03 over the last year
  Range (bayesian): 70,567,332 is enough 75% of the time, and 72,722,206 is enough 95%
  note: Cost seems to be developing faster for recent periods (100% likely). The other methods ignore that, so they may be too high.
```

![Reserve by origin year, and the total with its range](images/reserves.png)

Case estimates back up that note. With `basis="incurred"`, which a change in payment speed hardly
affects, all three methods give 71 to 73 million.

Reserves are not discounted, and leave out claims expenses, reinsurance and any risk margin. The next section
adds all but reinsurance.

## From a reserve to a provision

```python
reserves.provision(yields=[0.040, 0.041, 0.042], expenses=0.05)  # one yield for each year ahead
reserves.sensitivity(yields=0.04)  # each reserve after one change at a time
```

`provision` discounts each year's payments, adds claims handling expenses and a margin. The margin is the
larger of what is enough 75% of the time and half a standard deviation, as APRA's GPS 340 sets for the minimum.

- **The margin only knows this triangle.** Pass `variation=0.15` to use your own standard deviation, as a share
  of the reserve, that allows for the model being wrong or the world changing.
- **It is for one class, before reinsurance and diversification.**
- **Discounting needs a paid triangle.** A tail is taken as paid in the year after the oldest age.
- **Write percentages as 0.04,** except `level`, which is 75. Values that look typed the wrong way are refused.
- **Sensitivities are examples, not limits.** Without `yields`, they are not discounted.

## Since the last valuation

```python
previous = EstimateReserves(
    triangles.before(1)
)  # or the reserves you kept, with the options used then
reserves.reconcile(previous, yields=0.045, previous_yields=0.040)
```

`reserves.plot_reconciliation(previous)` draws one method's change as a waterfall. It calls
`basis` "New assumptions".

For each method this splits the change into interest, expected payments, experience, basis, discount rates and
new periods. `shortfall` is how far the last estimate now looks too low.

- **`experience`** keeps the last assumptions and changes only the data. **`basis`** is the effect of new
  assumptions, including factors that moved because the data did.
- **Payments that differ from plan are separate:** compare `actual_payments` with `expected_payments`.
- **`before(1)` uses today's data,** so it misses corrections to past payments. Reserves you kept do not.
- **Both need paid triangles.** The Bayesian model gives experience and basis together.

[Australian guidance](professional_guidance.md) says which standards may apply, and what is left to you.

**A full analysis:** [`reserves.py`](../examples/reserves.py).

## Choosing a method

| Method | What it assumes | Needs | Weak when |
| --- | --- | --- | --- |
| `chain_ladder` | Claims grow from here as they did in the past | Only a triangle | Recent years have little data, or payments have sped up or slowed down |
| `average_cost` | Each claim costs the average at each age, times the number of claims | Claim numbers | The mix of claims or inflation has changed |
| `bornhuetter_ferguson` | Later cost follows exposure, not what has been paid so far | Exposure | The expected cost is wrong |
| `bayesian` | As the chain ladder, but claims may speed up or slow down, and neighbouring years may be high or low together | 9 to 15 periods | There is little data to learn a change from |

**None is best everywhere, so compare them.** Large differences usually sit in the latest years.
Look at A/E first: each method is fitted to the data as it stood 1, 2 and 3 periods ago, and compared
with what then happened. `reserves.check` has each period. The Bayesian model only looks back while 9 periods are left.

- **`expected=`** sets the cost per unit of exposure for Bornhuetter-Ferguson, such as a planned loss
  ratio. Without it, the data's own average is used (the Cape Cod method).
- **`basis="incurred"`** projects incurred cost instead of paid.
- **`recent=5`** averages only the latest 5 periods. The Bayesian model, and so the range, still uses them all.
- **`tail=1.02`** adds 2% for development after the oldest age. You are asked when it seems to matter.

## Explaining the answer

```python
print(reserves.explain())  # what each method did, why they differ, and what the range means
reserves.plot()  # the chart above
reserves.plot_development()  # cost by age for each year, to see what has changed
```

![Paid cost by age for each accident year](images/reserve_development.png)

`plot_development()` turns a year orange if it grew more or less than the others by more than chance.

`explain()` for the same data includes:

> Why they differ: bornhuetter_ferguson is 13% above bayesian. The largest part, 3,452,785, is from 2007,
> where only 41% of the cost is known. The chain ladder multiplies that by 2.4, so a small change in it
> matters a lot.

## Charts to check the answer

| Question | Chart |
| --- | --- |
| Where do the methods differ? | `reserves.plot_differences()` |
| How likely is this to be enough? | `reserves.plot_outcomes(75)`, or `plot_outcomes(amount=20_000_000)` |
| Has something changed in one calendar year? | `reserves.plot_growth()` |
| Does the chain ladder miss a pattern? | `reserves.plot_residuals()` |
| Which growth factors matter most? | `reserves.plot_factors()` |
| Did past estimates hold? | `reserves.plot_past()` |
| Why did the reserve move? | `reserves.plot_reconciliation(previous)` |

- **In `plot_growth()`, a diagonal is a calendar year.** Faster payments, inflation or a new way of handling
  claims shows up as a stripe along it. Unusual ones are outlined. If you see one, ask what happened
  that year, and try `recent=`.
- **In `plot_residuals()`, the averages should stay inside the grey.** A line that slopes means that growth is
  changing, and the chain ladder ignores that.
- **In `plot_factors()`, look for long bars on the right.** Ask whether the dots beside them belong together.
- **Finding nothing is weak evidence.** With 10 years of simulated data, extra inflation of 10% in each calendar
  year was noticed only about 1 time in 7, and of 20% about 2 times in 7.

The charts of growth, residuals and factors use the chain ladder's averages, whichever methods you fitted. Every chart takes the
[usual options](charts.md).

## How far to trust the range

**Use the Bayesian range.** We gave each method what was known at the time for 348 US insurer triangles, and
compared its 90% range with what the claims had cost ten years on. A good range holds 90% of outcomes:

| 90% range | Paid, 1998 to 2007 | Paid, 1988 to 1997 | Incurred, 1998 to 2007 | Incurred, 1988 to 1997 |
| --- | --- | --- | --- | --- |
| `chain_ladder` (bootstrap) | 72% | 65% | 82% | 85% |
| `bayesian` | 95% | 94% | 95% | 90% |

The Bayesian average is no more accurate than the chain ladder, only more honest about its error. On paid
cost for 1998 to 2007 it also leaned low, with 64% of outcomes above its middle. No range allows for something that the data has not seen, such as a new law or a sudden change in inflation.

`percentile()` takes a percentage, such as 75. It uses the Bayesian model if it was fitted. Pass `method="chain_ladder"` for the other.

## Using it with a model

Recent claims are still growing, which makes recent years look cheap to a pricing model. Scale them up
first:

```python
growth = reserves.by_origin.select(
    AccidentYear=pl.col("origin").cast(pl.Int64),
    growth=1 + pl.col("chain_ladder") / pl.col("to_date"),  # for basis="paid"
)
claims = claims.join(growth, on="AccidentYear").with_columns(pl.col("Cost") * pl.col("growth"))
build = BuildModel(claims, target="Cost", exclude="growth")
```

This gives every claim in a year the same growth. It fixes the level of each year, but not the difference
between small claims, which settle early, and large ones.

## Getting data into shape

`MakeTriangles` takes three layouts:

| Layout | Call |
| --- | --- |
| One row per payment | `MakeTriangles(source, origin="AccidentDate", valued="PaymentDate", paid="Paid")` |
| One row per accident year and age | `MakeTriangles(source, origin="Year", age="Age", paid="Paid", incurred="Incurred", count="Claims")` |
| Finished triangles | `MakeTriangles({"paid": "paid.csv", "count": "counts.csv"}, origin="Year")` |

`triangles.paid`, `triangles.incurred` and `triangles.count` show the results, and
`triangles.table("paid", "factors")` shows the growth from each age to the next. For one sheet of a
workbook, pass `pl.read_excel(path, sheet_name="Paid")` as the source.

Six things to check in what it prints:

- **Where years end.** With dates, periods count back from the valuation month, so that the last one is
  complete. Data to June gives years to June. `as_at="2023-12-31"` chooses another date.
- **Separate amounts or running totals.** Tables are judged by their shape, and transactions are taken as
  separate amounts. `cumulative=` settles it.
- **Latest amounts missing.** A running total with no value at the latest valuation is taken as unchanged, which
  makes the reserve too low. You are asked about it.
- **Zeros in the future.** Spreadsheets often fill the empty half of a finished triangle with zeros. These are
  read as blanks, with a note, if every amount after the last origin period is zero.
- **Old years with early payments missing.** These make claims look slower than they are. You are asked
  if the first payment is much later than the first accident.
- **Whether every claim is there.** A file of payments has no row for a claim with nothing paid, so recent
  years look low and `average_cost` is too small. Use a list of all claims, with `reported=` if you
  have the date.

Origin and development periods are the same length: "year", "half", "quarter" or "month".
