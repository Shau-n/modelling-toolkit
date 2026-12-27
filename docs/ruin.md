# Capital and the chance of ruin

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`EstimateRuin` gives the chance that claims use up the premiums and the capital, and the capital that keeps this chance
low. Use it to compare reinsurance, or to sense check a capital model.

```python
from modelling_toolkit import EstimateRuin, FitSeverity, LoadData

severity = FitSeverity(LoadData("claims.csv", target="Loss"))
ruin = EstimateRuin(severity, claims_per_year=197, loading=0.2, limit=500)

ruin.capital(0.005)  # for a 1 in 200 chance
ruin.chance([200, 400])  # with this much capital
ruin.compare_retentions([None, 100, 50, 25, 10], reinsurance_loading=0.4)
```

This is a book like 2,167 Danish fire losses, in millions of kroner. The first run takes 2 to 20 seconds, and later
ones come from the cache:

<img src="images/ruin.png" width="600" alt="Chance of ruin within 1 and 5 years, falling as capital rises">

```
  a year: premium 800, claims 667, so a loading of 20.0%
  capital for a 1 in 200 chance of ruin:
    within 1 year: 424 (230 to 634), or 491 allowing for doubt about the claim sizes
    within 5 years: 497 (250 to 1,076), or 664 allowing for doubt about the claim sizes
```

**A full analysis:** [`fire_capital.py`](../examples/fire_capital.py). **Why it works this way:**
[design notes](design/ruin.md).

## Which number to use

**To set capital, use `allowing_for_fit`.** The best estimate is too low as often as it is too high, and being too low
costs more. On 80 simulated sets of 1,000 heavy claims, aiming for a 0.5% chance:

| Capital from | Actual chance of ruin, on average |
| --- | --- |
| `capital` | 1.3% |
| `allowing_for_fit` | 0.4% |

**The loading is after expenses.** A premium with 20% on top of claims, of which 15 points pay expenses, has
`loading=0.05`.

## What to set

| Option | Use it for |
| --- | --- |
| `variation=0.1` | Years that are bad for every policy at once, such as a wet one. The claim rate then moves by 10% |
| `limit=500` | The most that one claim can cost. Set it if you can, because the curve has no limit of its own |
| `years=[1, 5, None]` | How far to look ahead. `None` is for ever |
| `check="yearly"` | Counting ruin only at the end of a year, as most capital rules do. The default is any moment |
| `retention=`, `reinsurance_loading=` | Reinsurance of the part of each claim above an amount, and its cost |

- **Set `variation` for a large book.** Without it, claims are independent, so a large book looks almost free of risk. A
  start is how much your claim rate has moved from year to year, beyond what chance would do.
- **The check matters.** For the fires, a yearly check needs 331 over one year and a constant one 424. Say which you used.
- **Do not hold several years to 1 in 200 without thinking.** That is much stricter than 1 in 200 for one year.

## Reinsurance

<img src="images/reinsurance.png" width="600" alt="Capital needed against profit left, for five retentions">

The first cut is the cheapest. Passing on the part of each fire above 100 halves the capital, from 424 to 216, and costs 4
of 133 in average profit. Going from 25 to 10 saves another 40, but costs 29. `reinsurance_loading` decides the answer, so
use a real quote if you have one.

## How far to trust it

- **Read the note about one claim.** For the fires, one loss could use up the capital in a year, and none in the data
  was that large. The answer then rests on the shape of the tail, whatever the method.
- **Ranges cover the claim size curve only.** They leave out doubt about the number of claims, the loading and the
  variation. Try other values of each.
- **It leaves out** investment income, tax, dividends, growth, inflation, late payment and price changes after a bad
  year. A full capital model needs them.
- **`plot_paths()` is for explaining.** A hundred futures seldom show a 1 in 200 event. The title gives the calculated chance.
- **`adjustment_coefficient()`** is there to compare with other work. It only gives a ceiling for the chance.
