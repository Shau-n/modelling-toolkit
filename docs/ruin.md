# Capital and the chance of ruin

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Ruin means that claims use up both the premiums and the capital. `EstimateRuin` gives the chance of ruin, and the capital
that keeps this chance low. Use it to compare reinsurance, or as a rough check on a capital model.

```python
from modelling_toolkit import EstimateRuin, FitSeverity, LoadData

severity = FitSeverity(LoadData("claims.csv", target="Loss"))
ruin = EstimateRuin(severity, claims_per_year=197, loading=0.2, limit=500)

ruin.capital(0.005)  # the capital for a 1 in 200 chance of ruin
ruin.chance([200, 400])  # the chance of ruin with this much capital
ruin.compare_retentions([None, 100, 50, 25, 10], reinsurance_loading=0.4)
```

`loading` is the share added to expected claims to give the premium. `limit` is the most that one claim can cost.

This example has claims like those of 2,167 Danish fires, in millions of kroner. The first run takes 2 to 20 seconds.
Later runs use saved results:

<img src="images/ruin.png" width="600" alt="Chance of ruin within 1 and 5 years, falling as capital rises">

```
  a year: premium 800, claims 667, so a loading of 20.0%
  capital for a 1 in 200 chance of ruin:
    within 1 year: 424 (230 to 634), or 491 allowing for doubt about the claim sizes
    within 5 years: 497 (250 to 1,076), or 664 allowing for doubt about the claim sizes
```

**A full analysis:** [`fire_capital.py`](../examples/fire_capital.py).

## Which number to use

**To set capital, use `allowing_for_fit`.** It is the figure "allowing for doubt about the claim sizes" above. The best
estimate, `capital`, is too low as often as it is too high, and being too low costs more. The table shows the result on 80
simulated sets of 1,000 claims with very large losses, aiming for a 0.5% chance of ruin:

| Capital from | Actual chance of ruin, on average |
| --- | --- |
| `capital` | 1.3% |
| `allowing_for_fit` | 0.4% |

**Enter the loading after expenses.** For example, a premium may be 20% above expected claims, with 15 of those points
paying expenses. Then use `loading=0.05`.

## What to set

| Option | Meaning |
| --- | --- |
| `variation=0.1` | Allows for years that are bad for every policy at once, such as a wet year. The claim rate then varies by 10% (one standard deviation) |
| `limit=500` | The most that one claim can cost. Set it if you can, because the fitted curve has no limit of its own |
| `years=[1, 5, None]` | How far ahead to look. `None` means for ever |
| `check="yearly"` | Counts ruin only at the end of a year, as most capital rules do. By default, ruin counts at any moment |
| `retention=`, `reinsurance_loading=` | The amount you keep of each claim, and the cost of reinsuring the part above it |

- **Set `variation` for a large book of policies.** Without it, claims are independent, so a large book looks almost free
  of risk. To choose a value, measure how much your claim rate has moved from year to year, beyond what chance would do.
- **Say which `check` you used.** For the fires, a yearly check needs capital of 331 over one year. Checking at every
  moment needs 424.
- **A 1 in 200 chance over several years is much stricter than 1 in 200 over one year.** Decide which one you need.

## Reinsurance

<img src="images/reinsurance.png" width="600" alt="Capital needed against profit left, for five retentions">

In this example, reinsuring only the largest losses saves the most capital for its cost:

- **A retention of 100** reinsures the part of each fire above 100. Capital halves, from 424 to 216. Average profit falls
  by 4, from 133.
- **Going from a retention of 25 to one of 10** saves another 40 of capital, but costs 29 of profit.

`reinsurance_loading` decides the answer, so use a real quote if you have one.

## How far to trust it

- **Read the note about one claim.** For the fires, one loss could use up the capital in a year, and no loss in the data
  was that large. The answer then depends on the assumed shape of the curve for very large claims. This is true of any
  method.
- **Ranges cover only the claim size curve.** They leave out uncertainty about the number of claims, the loading and the
  variation. Try other values of each.
- **It leaves out** investment income, tax, dividends, growth, inflation, late payment, and price changes after a bad year.
  A full capital model needs them.
- **`plot_paths()` is for explaining ruin, not for estimating it.** It draws a hundred simulated futures, which seldom show
  a 1 in 200 event. The title gives the calculated chance.
- **`adjustment_coefficient()` is only for comparing with other work.** It gives an upper limit for the chance of ruin, not
  the chance itself.

The reasons for these choices are in the [design notes](design/ruin.md).
