# Claim sizes and large losses

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`FitSeverity` fits a curve to claim sizes, with a separate curve for the largest claims (the tail). Use it to:

- price limits (increased limits factors) and deductibles
- add a loading for large losses
- estimate how large a claim could be.

```python
from modelling_toolkit import FitSeverity, LoadData

claims = LoadData("claims.csv", target="Loss")  # one row for each claim
severity = FitSeverity(claims, limit="PolicyLimit", deductible="Deductible")

severity.large_claims()  # what 1 claim in 20, 100, 200, 1,000 and 10,000 is above
severity.factors([100_000, 250_000, 1_000_000, None], deductibles=[0, 10_000])  # None is unlimited
severity.plot().save("claims.png")
```

This example uses 22,036 Australian injury claims, and takes about 3 seconds:

![How often injury claims are above each amount](images/claim_sizes.png)

```
Fitted: Claim size AggClaim in 'injury claims', 22,036 claims
  ordinary claims: burr
  large claims: the 1,102 above 148,652, tail shape 0.32 (0.24 to 0.40)
  1 claim in 100 is above 391,819 (370,650 to 415,467), 223 in the data
  1 claim in 1,000 is above 1,045,271 (930,002 to 1,208,927), 23 in the data
  worst fit: 83.6% of claims are above 4,496, and the curve says 80.9%
```

- **Burr** is the type of curve used for ordinary claims.
- **Tail shape** says how common very large claims are. A higher number means more of them. See
  [How far to trust the tail](#how-far-to-trust-the-tail).
- **Amounts in brackets** are 95% ranges.

**A full analysis:** [`large_losses.py`](../examples/large_losses.py).

## Limits and deductibles

**The target must be the full loss,** before the deductible is taken off. If your data has the amount paid, add the
deductible back first.

| Option | What it tells the fit |
| --- | --- |
| `limit` | The most that could be recorded for a full loss. A claim at its limit may have been larger. If your limit applies after the deductible, add the two together |
| `deductible` | Losses below this happened, but are missing from the data |

Each is a column or one number. If they apply and you leave them out, typical claims look too large and large ones too
small.

The fit stops if a claim is above its limit or below its deductible, because the amounts are then not full losses as it
expects.

To allow for expenses that rise with the loss, see [How risks move together](dependence.md).

## Factors

A factor is the average cost with one limit and deductible, divided by the average cost with the base ones. `factors`
assumes that the insurer pays the part of a loss above the deductible, up to the limit. The base is the first limit and the
first deductible in your lists, unless you set `base_limit` and `base_deductible`. For the same injury claims:

| Deductible | Limit | Factor | Range |
| --- | --- | --- | --- |
| 0 | 100,000 | 1.000 | |
| 0 | 250,000 | 1.245 | 1.234 to 1.257 |
| 0 | 1,000,000 | 1.409 | 1.382 to 1.438 |
| 0 | unlimited | 1.433 | 1.398 to 1.474 |
| 10,000 | 100,000 | 0.730 | 0.726 to 0.735 |

For example, raising the limit from 100,000 to 250,000 adds 24.5% to the average cost.

- **Apply the factors to total cost per loss.** They already allow for losses that fall below the deductible, so do not
  also reduce the claim frequency.
- **They assume that everyone has the same losses.** People who choose a high limit or a low deductible often claim
  differently, and the factors do not allow for that.
- **For a large loss loading,** model claims capped at 100,000, then multiply by
  `severity.factors([None], base_limit=100_000)`.

## Reading the charts

[The gallery](charts.md#claim-sizes) shows each chart and the question it answers. The numbers are in
`compare_amounts()`, `factors()` and `compare_large_from()`.

- **`plot()`:** the curve is dashed beyond the largest claim, where no data supports it. The title gives the rarest amount
  that at least 10 claims are above.
- **`plot_fit()`:** dots on the line are a perfect fit. The range shows how far they would stray by chance. With thousands
  of claims, it is very narrow, so small misses fall outside it. The title names the miss that costs most. Use its size to
  judge whether it matters.
- **`plot_factors()`:** a pale range means that fewer than 10 claims in your data are larger. The factor then depends on the
  assumed shape of the tail. This chart takes the same `base_limit` and `base_deductible` as `factors`.
- **`plot_large_from()`:** this helps you choose where the tail starts. Look for the lowest start from which the dots stay
  level. If the title says that the tail is clearly heavier or lighter from a higher start, try that as `large_from`. "No
  clear difference" does not prove that the start is right, above all with few large claims.

## How far to trust the tail

**Read the `claims_above` column first.** It counts the claims in your data that are larger than each amount. Below about
10, the amount comes from the assumed shape of the tail, not from claims of that size.

**Typical errors.** Samples of 1,000 claims were taken from ten public datasets, and each estimate was compared with the
full data:

| Estimate | 1 claim in 200 | 1 claim in 1,000 |
| --- | --- | --- |
| `FitSeverity` | 13% | 23% |
| Reading it off the sample | 15% | 23% |
| One lognormal curve | 41% | 57% |
| One gamma curve | 54%, always too low | 72%, always too low |

- **Ranges are a little narrow.** On the same datasets, the 95% range held the right answer about 90% of the time with
  1,000 claims, and 85% to 90% with 3,000.
- **Ranges cover only the fit.** They do not allow for inflation, claims that are still open, or a kind of loss that has not
  happened yet. Bring amounts to today's cost before you fit.
- **Limits hide the information that the tail needs.** This was tested on simulated claims with many large losses and limits
  of 10,000 to 50,000. The amount that 1 claim in 1,000 is above was typically 20% too low, against 7% to 11% without
  limits. The ranges still held the truth.
- **With few large claims, the tail shape is pulled towards 0.3,** a typical value. With more than a few hundred, this
  makes little difference.
- **A tail shape near 1 means that the average depends on a few huge claims.** At 1 or more, the average is infinite, so
  use only results that have a limit. French motor liability is close, at 0.88, and its unlimited factors have very wide
  ranges.
- **Check the "worst fit" line.** Many payments of the same fixed amount make a spike that no smooth curve can follow. In
  French motor data, a third of claims cost one of two amounts. The average claim capped near those amounts is 8% too low.
  The tail is not affected.

## Change the settings

| Option | What it does |
| --- | --- |
| `curve="lognormal"` | Chooses the curve for ordinary claims: `lognormal`, `gamma`, `weibull`, `pareto` or `burr`. `severity.curves` shows how they compared |
| `large_from=500_000` | Starts the tail at your own amount. With over 20,000 claims, a higher start improves the very largest amounts, but makes factors around the start less accurate |
| `large_from=None` | Uses one curve for all claims |

For your own code, `quantile(0.995)`, `share_above(500_000)` and `limited_mean(500_000)` return single numbers.

The reasons for these choices are in the [design notes](design/claim_sizes.md).
