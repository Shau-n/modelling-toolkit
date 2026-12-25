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

On the motor injury triangles in Berquist and Sherman (1977), with `inflation=0.1`:

```
  chain_ladder: 31,754, standard error 1,547 (5%), A/E 1.07 over the last 3 years
  average_cost: 32,387, A/E 1.04 over the last 3 years
  Simulated chain ladder: 32,697 is enough 75% of the time, and 34,196 is enough 95%
```

![Reserve by origin year, and the simulated total](images/reserves.png)

Reserves are not discounted, and leave out claims expenses, reinsurance and any risk margin.

## Choosing a method

| Method | What it assumes | Needs | Weak when |
| --- | --- | --- | --- |
| `chain_ladder` | Claims grow from here as they did in the past | Only a triangle | Recent years have little data, or payments have sped up or slowed down |
| `average_cost` | Each claim costs the average at each age, times the number of claims | Claim numbers | The mix of claims or inflation has changed |
| `bornhuetter_ferguson` | Later cost follows exposure, not what has been paid so far | Exposure | The expected cost is wrong |

**None is best everywhere, so compare them.** Large differences usually sit in the latest years.
Look at A/E first: each method is fitted to the data as it stood 1, 2 and 3 periods ago, and compared
with what then happened. `reserves.check` has each period. In the example, `average_cost` had an A/E of
1.30 until `inflation=0.1` was allowed for.

- **`expected=`** sets the cost per unit of exposure for Bornhuetter-Ferguson, such as a planned loss
  ratio. Without it, the data's own average is used (the Cape Cod method).
- **`basis="incurred"`** projects incurred cost instead of paid.
- **`recent=5`** averages only the latest 5 periods.
- **`tail=1.02`** adds 2% for development after the oldest age. You are asked when it seems to matter.

## How far to trust the range

Two things give a range for the chain ladder: Mack's standard error, and a bootstrap that simulates
other triangles that could have happened. **Both are too narrow for paid cost.** We compared them with
what 173 US insurer triangles from 1998 to 2007 had cost ten years on:

| Basis | Enough 75% of the time, in fact | Enough 95% of the time, in fact |
| --- | --- | --- |
| Paid | 69% | 86% |
| Incurred | 80% | 95% |

For other liability, the paid figures were 55% and 75%. The range knows nothing about a change in inflation, claims
handling or the mix of business, so treat it as a minimum.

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

Four things to check in what it prints:

- **Where years end.** With dates, periods count back from the valuation month, so that the last one is
  complete. Data to June gives years to June. `as_at="2023-12-31"` chooses another date.
- **Separate amounts or running totals.** Tables are judged by their shape, and transactions are taken as
  separate amounts. `cumulative=` settles it.
- **Old years with early payments missing.** These make claims look slower than they are. You are asked
  if the first payment is much later than the first accident.
- **Whether every claim is there.** A file of payments has no row for a claim with nothing paid, so recent
  years look low and `average_cost` is too small. Use a list of all claims, with `reported=` if you
  have the date.

Origin and development periods are the same length: "year", "half", "quarter" or "month".
