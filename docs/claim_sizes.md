# Claim sizes and large losses

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`FitSeverity` fits a curve to claim sizes, with a separate tail for large ones. Use it for increased
limits factors, deductible discounts, large loss loadings, and to see how large a claim could be.

```python
from modelling_toolkit import FitSeverity, LoadData

claims = LoadData("claims.csv", target="Loss")  # one row for each claim
severity = FitSeverity(claims, limit="PolicyLimit", deductible="Deductible")

severity.large_claims()  # what 1 claim in 20, 100, 200, 1,000 and 10,000 is above
severity.factors([100_000, 250_000, 1_000_000, None], deductibles=[0, 10_000])  # None is unlimited
severity.plot().savefig("claims.png")
```

This is 22,036 Australian injury claims, which take about 3 seconds:

![How often injury claims are above each amount](images/claim_sizes.png)

```
Fitted: Claim size AggClaim in 'injury claims', 22,036 claims
  ordinary claims: burr
  large claims: the 1,102 above 148,652, tail shape 0.32 (0.24 to 0.40)
  1 claim in 100 is above 391,819 (370,650 to 415,467), 223 in the data
  1 claim in 1,000 is above 1,045,271 (930,002 to 1,208,927), 23 in the data
  worst fit: 83.6% of claims are above 4,496, and the curve says 80.9%
```

**A full analysis:** [`large_losses.py`](../examples/large_losses.py).

## Limits and deductibles

**The target must be the full loss,** before the deductible is taken off. If your data has the amount
paid, add the deductible back first.

| Option | What it tells the fit |
| --- | --- |
| `limit` | The most that could be recorded for a full loss. A claim at its limit may have been larger. If your limit applies after the deductible, add the two together |
| `deductible` | Losses below this are missing from the data, not absent |

Each is a column or one number. Leaving them out when they apply makes typical claims look too large
and large ones too small. The fit stops if a claim is above its limit or below its deductible,
because the amounts are then not what it expects.

## Factors

`factors` assumes the insurer pays the part of a loss above the deductible, up to the limit. The base is
the first of each unless you set `base_limit` and `base_deductible`. For the same injury claims:

| Deductible | Limit | Factor | Range |
| --- | --- | --- | --- |
| 0 | 100,000 | 1.000 | |
| 0 | 250,000 | 1.245 | 1.234 to 1.257 |
| 0 | 1,000,000 | 1.409 | 1.382 to 1.438 |
| 0 | unlimited | 1.433 | 1.398 to 1.474 |
| 10,000 | 100,000 | 0.730 | 0.726 to 0.735 |

- **Apply them to total cost per loss.** They already allow for losses that fall below the deductible, so
  do not also reduce the claim frequency.
- **They assume everyone has the same losses.** People who choose a high limit or a low deductible often
  claim differently, and these factors do not see that.
- **For a large loss loading,** model claims capped at 100,000 and multiply by
  `severity.factors([None], base_limit=100_000)`.

## Charts

```python
severity.plot()
severity.plot_fit()
severity.plot_factors([100_000, 250_000, 1_000_000, None], deductibles=[0, 10_000, 50_000])
severity.plot_large_from()
```

| Chart | Question it answers | Its table |
| --- | --- | --- |
| `plot()` | How often is a claim above each amount, and where does the data run out? | The curve and its range |
| `plot_fit()` | Does the curve fit? | `compare_amounts()` |
| `plot_factors()` | What does a higher limit cost? | `factors()` |
| `plot_large_from()` | Where should large claims start? | `compare_large_from()` |

- **In `plot()`,** the curve is dashed beyond the largest claim, where nothing in the data supports it. The title
  gives the rarest amount that at least 10 claims are above.
- **In `plot_fit()`,** dots on the line are a perfect fit. The range shows how far they would stray by chance. With
  thousands of claims it is very narrow, so small misses fall outside it. The title names the one that costs
  most, and its size says whether it matters.
- **In `plot_factors()`,** a pale range means that fewer than 10 claims in your data are larger, so the factor rests on
  the shape of the tail. It takes the same `base_limit` and `base_deductible` as `factors`.
- **In `plot_large_from()`,** look for the lowest start from which the dots stay level. If the title says that the
  tail is clearly heavier or lighter from a higher start, try that as `large_from`. "No clear difference" does not
  prove that the start is right, most of all with few large claims.

They take the [same options as every chart](charts.md).

## How far to trust the tail

**`claims_above` is the column to read first.** It counts the claims in your data that are larger. Below
about 10, the amount comes from the shape of the tail, not from claims of that size.

We drew samples of 1,000 claims from ten public sets, and compared each estimate with the full data:

| Typical error | 1 claim in 200 | 1 claim in 1,000 |
| --- | --- | --- |
| `FitSeverity` | 13% | 23% |
| Reading it off the sample | 15% | 23% |
| Lognormal | 41% | 57% |
| Gamma | 54%, always too low | 72%, always too low |

So the tail matters most when the alternative is one curve for everything. Where you have enough claims, it
is no more accurate than counting them, but it also gives a range and goes beyond the largest claim.

- **Ranges are a little narrow.** On the same sets, the 95% range held the right answer about 90% of the
  time with 1,000 claims, and 85% to 90% with 3,000.
- **Limits hide the information the tail needs.** On simulated heavy claims with limits of 10,000 to
  50,000, 1 claim in 1,000 was typically put 20% too low, against 7% to 11% without limits. Factors up to a limit
  of 100,000 were typically 1% to 3% too low. The ranges still held the truth at least 97% of the time.
- **The tail's shape leans towards 0.3,** a typical value, when there are few large claims. On the 109 Danish fire
  losses above 10 million kroner it gives 0.45, where the usual published fit gives 0.50 (McNeil, 1997), so
  the most extreme amounts come out lower. Above a few hundred large claims it makes little difference.
- **They cover the fit only.** They do not allow for inflation, claims that are still open, or a kind of
  loss that has not happened yet. Bring amounts to today's cost before fitting.
- **A tail shape near 1 means the average rests on a few huge claims.** At 1 or more, it is infinite,
  so only use results that have a limit. French motor liability is close, at 0.88, and its
  unlimited factors have very wide ranges.
- **Watch the "worst fit" line.** Fixed payments make a spike that no smooth curve follows. In the same
  French data, a third of claims cost about 1,128 or 1,204, and the average claim capped near there is
  8% too low. The tail is not affected.

## Changing it

| Option | Use it to |
| --- | --- |
| `curve="lognormal"` | Choose the curve for ordinary claims: `lognormal`, `gamma`, `weibull`, `pareto` or `burr`. `severity.curves` shows how the others compared |
| `large_from=500_000` | Start the tail elsewhere. With over 20,000 claims, starting higher improves the very largest amounts, but makes factors around the start less accurate |
| `large_from=None` | Use one curve throughout |

`quantile(0.995)`, `share_above(500_000)` and `limited_mean(500_000)` return single numbers for use in
your own code.
