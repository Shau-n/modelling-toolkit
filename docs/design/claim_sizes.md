# Claim sizes: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../claim_sizes.md) explains the terms.

- **The severity tail holds the largest 5% of claims,** with a normal prior on its shape (mean 0.3, standard deviation
  0.25). A prior pulls the estimate towards a typical value when there is little data. On ten public sets of claims, a
  sample of 1,000 put the 99.9% claim within a root mean square error of 35% on the log scale, against 43% with no
  prior and 58% with the largest 10% and no prior. The prior matters little above a few hundred large claims. On the
  109 Danish fire losses above 10 million kroner it gives a shape of 0.45, where the usual published fit gives 0.50
  (McNeil, 1997), so the most extreme amounts are lower.
- **With limits, factors run slightly low.** On simulated heavy claims with limits of 10,000 to 50,000, factors up to
  a limit of 100,000 were typically 1% to 3% too low. The ranges contained the true value at least 97% of the time.
- **Severity is fitted in two parts.** The curve for ordinary claims is fitted only to those below the tail, so large
  claims do not affect it. There can be a small step where the two parts meet. Limits and deductibles enter the
  likelihood of both, as in the R package actuarialfitdist. The likelihood is how probable the data is under a given
  curve.
- **Tried and left out for severity:** a tail of at most 250 claims. It was better at 99.98% with 20,000
  claims, but put the average claim 10% too low on Washington workers' compensation.

## Charts

- **The range in `plot_fit()` is for the claims, not the curve.** If the curve is right, the share above the k-th
  largest claim follows a beta distribution. With limits and deductibles, some claims are only partly known.
  Greenwood's variance then gives the number of fully known claims that would be equally certain, `claims_behind`,
  which is used instead of the count. The range treats the curve as known, although it was fitted to the same claims,
  so it is a little too wide. In 120 simulated sets where the curve was of the right kind, no title named a miss.
- **The title names the miss that costs most:** the gap times the share of claims around it. The largest gap in
  percent is nearly always among the smallest claims, where it does not matter.
- **`plot_large_from()` compares each higher start with the one in use.** Their claims overlap, so their ranges cannot
  be compared by eye. The variance of the difference is the difference of the variances (Hausman, 1978). It leaves out
  the prior's pull towards a shape of 0.3, which is stronger with fewer claims. With the pull, titles named a change
  in a tail of 0.9 that never changed 13% to 25% of the time. Without it, they did so 5% to 8% of the time (150 sets
  of 800 to 20,000 claims). At 0.3, it was 4% to 9%. When the shape did change within the top 5%, the chart found it
  in 46% of sets of 8,000 claims, so "no clear difference" is weak evidence.
- **Unlimited cover is set apart and joined with a dashed line,** because it has no place on a scale of limits.
