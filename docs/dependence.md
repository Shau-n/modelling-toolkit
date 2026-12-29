# How risks move together

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Losses that are large at the same time cost more than losses that are not. Two functions help you allow for this:

- **`FitCopula`** measures how columns move together. It does this whatever the distribution of each column looks like.
- **`CombineRisks`** adds risks up, allowing for how they move together. Use it for capital, reinsurance and risk margins.

```python
from modelling_toolkit import CombineRisks, FitCopula, FitSeverity

copula = FitCopula(claims, ["Loss", "Expenses"], limits={"Loss": "PolicyLimit"})
copula.large_together()  # the chance that both are large, against what chance alone would give
copula.plot().save("copula.png")

rows = copula.simulate(100_000, {"Loss": FitSeverity(claims, limit="PolicyLimit")})
```

This example uses 1,500 US liability claims with their expenses. The contours come to a point at the top right, because the
largest losses and the largest expenses occur together:

![Losses and expenses by rank on a normal scale, with the copula's contours](images/copula.png)

```
Copula of Loss, Expenses in 'liability claims', 1,500 rows
  Gumbel: the largest move together more than the smallest. Clearly better than turned Clayton, the next best
  Loss and Expenses: tau 0.30 (0.28 to 0.33). Both in their largest 5%: 43% of the time that one is
  note: 34 values of Loss reached their limit, so could be more.
```

Gumbel is a type of copula, [explained below](#what-a-copula-is). Tau (Kendall's tau) measures how often two columns rise
together: 1 is always, 0 is no relationship, and -1 means that one always falls as the other rises. Frees and Valdez
(1998), who made these claims well known, also chose a Gumbel copula.

**Why it matters.** Suppose that a reinsurer pays losses from 250,000 to 1 million, and the same share of the expenses. The
expenses then cost 1,137 for each claim. If you treated losses and expenses as unrelated, you would get 168.

**A full analysis:** [`loss_and_expenses.py`](../examples/loss_and_expenses.py).

## What a copula is

Replace each value with its rank, as a share from 0 to 1. For example, a loss larger than 90% of the others becomes 0.9.
This removes the shape of each column. What is left is how the columns move together. A copula is a distribution of those
shares. So you can choose the curve for each column separately from how the columns move together.

`copula.plot_spaces()` shows the same rows as amounts, as shares, and as shares on a normal scale.

**A correlation is not enough.** The copulas below can all have the same rank correlation. They differ at the extremes,
where the cost is highest:

| Family | Do large values occur together? | Do small values occur together? |
| --- | --- | --- |
| `gaussian` | Almost unrelated at the extreme | The same |
| `student t` | Yes, and more so with fewer degrees of freedom | The same |
| `gumbel` | Yes | Weakly |
| `turned clayton` | Yes, and hardly at all elsewhere | No |
| `clayton` | No | Yes |
| `turned gumbel` | Weakly | Yes |
| `frank` | No. Mostly the middle values | No |

**How one is chosen.** Every family is fitted, and the one with the lowest AIC is used. AIC (Akaike information criterion)
scores how well a model fits, less a penalty for each parameter. A family less than 2 behind the best is as good as tied.
`families` lists them all. If one column is large when the other is small, the last five families in the table are turned
to match.

**For three to eight columns,** the choices are `gaussian`, `student t` and `vine`. A vine joins the columns in pairs, and
each pair has its own family. Fitting takes seconds for two columns, and up to a minute or so for more.

## Before you fit

- **Remove what you already know.** Two lines of business can move together only because both depend on the size of the
  policy. If your model has rating factors, fit the copula to actual divided by predicted.
- **Zeros and counts are fine.** Rows that share a value are treated as somewhere in a range. Ranking them would invent an
  order, and fits that do so are biased.
- **Give the limits.** Without them, a claim at its limit looks like an ordinary large claim.
- **Do not use claims that were recorded only above a total.** For example, 2,167 Danish fires are split into building,
  contents and profits. Only fires above 1 million kroner in total were recorded, so two parts are never both small. The
  result says that the vine does not fit, and `plot_tails` shows why.

## Check the extremes

**Look at `copula.plot_tails()` before you use the answer.** It shows how often one column is extreme when the other is,
from the smallest values to the largest. Dots outside the shaded range show where the copula is wrong.

`large_together()` gives the number of `rows` behind each answer. Below about 10, the answer comes from the family more
than from the data.

**The ranges treat the family as known.** They cover only uncertainty about its parameters. So try another family with
`family="student t"`, and see how far the answer moves.

## Add risks up

```python
combined = CombineRisks(
    {"Motor": reserves, "Liability": severity, "Property": {"mean": 150, "cv": 0.25}},
    together=0.25,  # or a table of correlations, or a copula with these column names
    degrees=4,  # leave out for a Gaussian copula
)
combined.table  # each percentile, against independent risks and all bad at once
combined.allocate(0.99)  # how much of the worst 1% each risk brings
combined.price(0.3)  # the average with bad outcomes made more likely (Wang)
combined.plot_diversification(0.995)
```

Each risk can be:

- the result of `FitSeverity` (one claim) or `EstimateReserves`
- simulated amounts
- an average and a coefficient of variation (`cv`, the standard deviation divided by the mean)
- a distribution from scipy.

**Read the result with care:**

- **`saved` is the diversification benefit.** It is the share of the margin above the mean that is not needed, because the
  risks are not all bad at once. At 0.75, it is the usual figure for a risk margin.
- **The table is only as good as the dependence you put in.** Data rarely settles it for a whole insurer. Work on
  Australian risk margins uses correlations of 25%, 50% and 75%. It warns that they suit margins up to about the 90% level,
  and not 99.5% (Marshall and others, 2008). For capital, compare `degrees=None` with `degrees=4`, and report both.
- **Its range covers only the simulation.** It leaves out the risk of a wrong curve or a wrong copula.
- **Some curves have no average.** If the [tail shape](claim_sizes.md) is 1 or more, the average is infinite, and the
  result says so. Percentiles are still valid. The mean, tail averages, prices and `saved` are not. Cap the amounts first.
- **Correlations that cannot all hold together are refused.** The message gives the nearest table that can.
- **`all bad at once` is not a maximum.** Above the mean it is usually the highest figure. With very heavy tails, a total
  can be worse still.

**`price` gives bad outcomes more weight.** `load` sets how much more, and a load of 0 gives the mean. There are two
methods. "wang" adds `load` to the normal score of each outcome. "proportional hazard" raises the chance of passing each
amount to a power.

## Reading the charts

- **`copula.plot()`** shows ranks on a normal scale, which spreads out both ends. An oval is a Gaussian copula. A point at
  one corner means that those extremes occur together. With three or more columns, there is one panel for each pair.
- **`combined.plot()`** shows the total along the bottom, and how rare it is up the side.

The reasons for these choices are in the [design notes](design/dependence.md).
