# How risks move together

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`FitCopula` measures how columns move together, whatever each one looks like alone. `CombineRisks` adds
risks up with that dependence, for capital, reinsurance and risk margins.

```python
from modelling_toolkit import CombineRisks, FitCopula, FitSeverity

copula = FitCopula(claims, ["Loss", "Expenses"], limits={"Loss": "PolicyLimit"})
copula.large_together()  # the chance that both are large, against what chance alone would give
copula.plot().save("copula.png")

rows = copula.simulate(100_000, {"Loss": FitSeverity(claims, limit="PolicyLimit")})
```

1,500 US liability claims with their expenses. The curves come to a point at the top right, because the largest of
each come together:

![Losses and expenses by rank on a normal scale, with the copula's contours](images/copula.png)

```
Copula of Loss, Expenses in 'liability claims', 1,500 rows
  Gumbel: the largest move together more than the smallest. Clearly better than turned Clayton, the next best
  Loss and Expenses: tau 0.30 (0.28 to 0.33). Both in their largest 5%: 43% of the time that one is
  note: 34 values of Loss reached their limit, so could be more.
```

Frees and Valdez (1998), who made these claims well known, also chose a Gumbel copula.

**Why it matters.** A reinsurer pays losses from 250,000 to 1 million, and the same share of the expenses. The
expenses cost 1,137 for each claim. If you took losses and expenses as unrelated, you would get 168.

**A full analysis:** [`loss_and_expenses.py`](../examples/loss_and_expenses.py).

## What a copula is

Replace each value with its rank, as a share from 0 to 1. The shape of each column is gone, and what is left is how
they move together. A copula is a distribution of those shares, so you can choose each column's curve and
the dependence apart from each other. `copula.plot_spaces()` shows the same rows as amounts, shares and normal scores.

**A correlation is not enough.** These all have the same rank correlation, and differ where it costs most:

| Family | Large values together | Small values together |
| --- | --- | --- |
| `gaussian` | Close to unrelated at the extreme | The same |
| `student t` | Yes, and more with fewer degrees of freedom | The same |
| `gumbel` | Yes | Weakly |
| `turned clayton` | Yes, and hardly at all elsewhere | No |
| `clayton` | No | Yes |
| `turned gumbel` | Weakly | Yes |
| `frank` | No. Mostly the middle | No |

Each is fitted, and the best by AIC is used. `families` lists the rest. Under 2 behind is a tie. If one column is large
when the other is small, the last five of these are turned to match.

**For three to eight columns** the choices are `gaussian`, `student t` and `vine`. A vine joins the columns in
pairs, each with its own family. Fitting takes seconds for two columns and up to a minute or so for more.

## Before you fit

- **Take out what you already know.** Two lines can move together only because both depend on the size of the
  policy. If your model has rating factors, fit the copula to actual divided by predicted.
- **Zeros and counts are fine.** Rows that share a value count as somewhere in a range, because ranking them would
  invent an order. Fits that ignore this are biased.
- **Give the limits.** Without them, a claim at its limit looks like an ordinary large one.
- **Claims recorded only above a total cannot be used as they are.** On 2,167 Danish fires split into building, contents and
  profits, the result says that the vine does not fit, and `plot_tails` shows why. Only fires above 1 million kroner in all were recorded, so
  two parts are never both small.

## Check the ends

**`copula.plot_tails()` is the chart to look at before you use the answer.** It shows how often one column is
extreme when the other is, from the smallest values to the largest. Dots outside the shaded range are where the copula is wrong.

`large_together()` gives the number of `rows` behind each answer. Under about 10, the answer comes from the family more
than from the data. The ranges are for the parameters, and treat the family as known. So try another family with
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

Each risk can be the result of `FitSeverity` (one claim) or `EstimateReserves`, simulated amounts, an average and
coefficient of variation, or a distribution from scipy.

- **`saved` is the diversification benefit:** how much of the margin above the mean goes away because the risks are not all
  bad at once. At 0.75 it is the usual figure for a risk margin.
- **The table is only as good as the dependence you put in.** Data rarely settles it for a whole insurer. Work on
  Australian risk margins uses bands of 25%, 50% and 75%, and warns that they suit adequacy up to about 90% and
  not 99.5% (Marshall and others, 2008). For capital, compare `degrees=None` with `degrees=4`, and report both.
- **Its range is for the simulation alone.** It does not cover the risk of a wrong curve or a wrong copula.
- **Some curves have no average.** A tail shape of 1 or more makes it infinite, and the result says so. Percentiles still hold,
  but the mean, tail averages, prices and `saved` do not. Cap the amounts first.
- **Correlations that cannot happen are refused,** with the nearest table that can.
- **`all bad at once` is not a limit.** Past the mean it is usually the highest, but with very heavy tails a total can
  be worse still.

`price` weighs outcomes on another scale. "wang" moves the normal score of each by `load`, and "proportional hazard"
raises the chance of passing each amount to a power. A load of 0 gives the mean.

## Reading the charts

- **`copula.plot()`** spreads both ends out by putting ranks on a normal scale. An oval is a Gaussian copula. A point
  at one corner means that those extremes come together. With three or more columns it is a grid of them.
- **`combined.plot()`** has the total along the bottom, and how rare it is down the side.

The reasons behind these choices are in [the design notes](design/dependence.md).
