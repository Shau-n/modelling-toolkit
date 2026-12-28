# Reserving

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

A reserve is an estimate of what is still to be paid on claims that have already happened. `EstimateReserves` calculates
it by several methods, so that you can compare them.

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
reserves.plot().save("reserves.png")
```

This is the result for US motor insurers from 1998 to 2007 (Friedland, 2010, in thousands of dollars):

```
  chain_ladder: 74,869,788, standard error 1,351,682 (2%), A/E 0.96 over the last 3 years
  bornhuetter_ferguson: 77,996,181, A/E 0.89 over the last 3 years
  bayesian: 69,276,539, standard error 2,046,785 (3%), A/E 1.03 over the last year
  Range (bayesian): 70,567,332 is enough 75% of the time, and 72,722,206 is enough 95%
  note: Cost seems to be developing faster for recent periods (100% likely). The other methods ignore that, so they may be too high.
```

![Reserve by origin year, and the total with its range](images/reserves.png)

The estimates that claims handlers make for each claim (case estimates) support that note. `basis="incurred"` uses paid
amounts plus case estimates, which a change in payment speed hardly affects. All three methods then give 71 to 73 million.

**The reserve is not the full amount to hold.** It is not discounted, and it leaves out claims expenses, reinsurance and any
risk margin. [Provisions](provisions.md) adds all of these except reinsurance, and explains what moved since the last
valuation.

**A full analysis:** [`reserves.py`](../examples/reserves.py).

## Terms used here

- **Triangle:** a table with a row for each accident year (or other origin period), and a column for each age. The most
  recent years have the fewest ages, so the filled part is a triangle.
- **Development:** how the total for a year grows as claims are reported and paid.
- **A/E:** actual divided by expected. 1 is a perfect match, and below 1 means that the method expected too much.
- **Exposure:** how much risk was insured in a year, such as the number of insured vehicles.

## Choosing a method

**No method is best everywhere, so compare them.**

| Method | What it assumes | Needs | Weak when |
| --- | --- | --- | --- |
| `chain_ladder` | Claims grow from here as they did in the past | Only a triangle | Recent years have little data, or payments have sped up or slowed down |
| `average_cost` | Each claim costs the average at each age, times the number of claims | Claim numbers | The mix of claims or inflation has changed |
| `bornhuetter_ferguson` | Later cost depends on exposure, not on what has been paid so far | Exposure | The expected cost is wrong |
| `bayesian` | The same as the chain ladder. But claims may speed up or slow down, and neighbouring years may be high or low together | 9 to 15 periods | There is little data to learn a change from |

Large differences are usually in the latest years. **Look at A/E first.** Each method is fitted to the data as it stood 1, 2
and 3 periods ago, and compared with what then happened. `reserves.check` shows each period. The Bayesian method only looks
back while 9 periods are left.

Options for `EstimateReserves`:

- **`expected=`** sets the cost per unit of exposure for Bornhuetter-Ferguson, such as a planned loss ratio. Without it, the
  data's own average is used (the Cape Cod method).
- **`basis="incurred"`** projects incurred cost instead of paid cost.
- **`recent=5`** averages only the latest 5 periods. The Bayesian method still uses them all, and so does the range.
- **`tail=1.02`** adds 2% for development after the oldest age in the data. You are asked for it when it seems to matter. On
  paid cost, `tail="exponential decay"` works it out by [continuing the pattern of growth](#growth-after-the-oldest-age).

## Growth after the oldest age

`tail="exponential decay"` assumes that growth keeps shrinking by the same share with each age, until nothing is left.
`reserves.plot_tail()` shows whether growth shrinks that steadily. The dots should follow the line, above all the last few.

This was tested on about 300 triangles from US insurers. Each was cut off early, so that the rest could be checked. The table
shows how far final paid cost was from the truth:

| Cut off after | Average error with no tail | With exponential decay | Typical error with no tail | With exponential decay |
| --- | --- | --- | --- | --- |
| 5 years | 10.0% too low | 1.0% too low | 6.5% | 3.8% |
| 6 years | 5.3% too low | 0.4% too low | 3.1% | 2.1% |
| 7 years | 2.7% too low | 0.1% too low | 1.3% | 1.2% |

- **Do not use it on incurred cost.** Case estimates already allow for later payments. There, it was further from the truth
  than no tail.
- **Check a large tail.** A message asks you to if it is above 10%. In small triangles, one unusual year can make it too
  large.
- **The range treats the tail as certain,** as it does with any tail. `reserves.sensitivity()` shows what another tail would
  do.

## Explaining and checking the answer

`print(reserves.explain())` says in words what each method did, why they differ and what the range means. For the same
data, part of it is:

> Why they differ: bornhuetter_ferguson is 13% above bayesian. The largest part, 3,452,785, is from 2007,
> where only 41% of the cost is known. The chain ladder multiplies that by 2.4, so a small change in it
> matters a lot.

`reserves.plot_development()` shows whether development has changed. A year is orange if it grew more or less than the others
by more than chance.

![Paid cost by age for each accident year](images/reserve_development.png)

[The gallery](charts.md#reserves) shows each chart and the question it answers. To read them:

- **`plot_growth()`:** a diagonal is a calendar year. Faster payments, inflation or a new way of handling claims appears as a
  stripe along a diagonal. Unusual diagonals are outlined. If you see one, ask what happened that year, and try `recent=`.
- **`plot_residuals()`:** the averages should stay inside the grey area. A sloping line means that growth is changing, and
  the chain ladder ignores that.
- **`plot_factors()`:** look for long bars on the right. Ask whether the dots beside them belong together.

**If a chart finds nothing, that is weak evidence.** In simulations with 10 years of data, extra inflation of 10% in each
calendar year was noticed only about 1 time in 7. Extra inflation of 20% was noticed about 2 times in 7.

The charts of growth, residuals and factors use the chain ladder's averages, whichever methods you fitted.

## How far to trust the range

**Use the Bayesian range.** A good 90% range holds 90% of outcomes. The table shows how many it held for 348 triangles from
US insurers, ten years later:

| 90% range | Paid, 1998 to 2007 | Paid, 1988 to 1997 | Incurred, 1998 to 2007 | Incurred, 1988 to 1997 |
| --- | --- | --- | --- | --- |
| `chain_ladder` (bootstrap) | 72% | 65% | 82% | 85% |
| `bayesian` | 95% | 94% | 95% | 90% |

The Bayesian average is no more accurate than the chain ladder. Only its range is better. No range allows for something that
the data has not seen, such as a new law or a sudden change in inflation.

`percentile()` takes a percentage, such as 75. It uses the Bayesian method if that was fitted. Pass `method="chain_ladder"`
for the other.

## Using it with a model

Recent claims are still growing, so recent years look cheap to a pricing model. Scale them up first:

```python
growth = reserves.by_origin.select(
    AccidentYear=pl.col("origin").cast(pl.Int64),
    growth=1 + pl.col("chain_ladder") / pl.col("to_date"),  # for basis="paid"
)
claims = claims.join(growth, on="AccidentYear").with_columns(pl.col("Cost") * pl.col("growth"))
build = BuildModel(claims, target="Cost", exclude="growth")
```

This gives every claim in a year the same growth. It corrects the level of each year. It does not correct the difference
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

Check these six things in what it prints:

- **Where years end.** With dates, periods count back from the valuation month, so that the last one is complete. For
  example, data to June gives years to June. `as_at="2023-12-31"` chooses another date.
- **Separate amounts or running totals.** The toolkit judges which one a table holds from its shape, and takes transactions
  as separate amounts. If it is wrong, set `cumulative=`.
- **Latest amounts missing.** A running total with no value at the latest valuation is taken as unchanged. This makes the
  reserve too low, so you are asked about it.
- **Zeros in the future.** Spreadsheets often fill the empty half of a finished triangle with zeros. They are read as blanks,
  with a note, if every amount after the last origin period is zero.
- **Old years with early payments missing.** These make claims look slower than they are. You are asked if the first payment
  is much later than the first accident.
- **Whether every claim is there.** A file of payments has no row for a claim with nothing paid. Recent years then look low,
  and `average_cost` is too small. Use a list of all claims, with `reported=` if you have the date.

Origin and development periods are the same length: "year", "half", "quarter" or "month".

The reasons for these choices are in the [design notes](design/reserving.md).
