# How risks move together: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Ranks, not fitted curves, feed the copula.** A wrong curve for one column would otherwise look like dependence.
- **A value shared by 1% of rows or more is a range.** Its likelihood is the chance of the range. Ignoring ties biases both fits
  and tests ([arXiv 1609.05519](https://arxiv.org/abs/1609.05519)). Limits work the same way, from the limit upwards, with ranks from the
  Kaplan-Meier estimate.
- **Every copula is a vine.** A Gaussian or Student t in many columns equals a vine of the same family, so one set of
  code fits, checks and simulates them all. Columns are ordered by the strongest path of rank correlations.
- **It is our own code.** pyvinecopulib is good, but it needs processors with AVX2 and has no build for Linux on ARM. It is
  the check instead: over nine cases with every family, densities agreed to 13 decimals, and fitted parameters and
  likelihoods matched. In four columns, Gaussian and Student t vines match scipy's joint densities.
- **Ranges come from leaving out a twentieth of the rows at a time,** ranked again each time. In 180 simulated sets of 600 rows (Gumbel,
  Student t with 40% zeros, and a falling Clayton), 95% ranges for tau held the truth 93%, 93% and 90% of the time. For both
  being in their largest 5%, it was 95% and 98%, but 78% for the falling pair, where that almost never happens.
- **Independence gets the range of a Gaussian copula.** It has no parameter to vary, so its own range would have no width, although 300
  rows can hide a tau of 0.09.
- **The tail check is cautious.** It treats the fitted copula as known, so it rejected the right family in 0% to 3% of those sets, not 5%.
- **Each risk keeps the same amounts whatever the dependence.** `CombineRisks` takes them evenly from each curve, and the copula only decides
  their order. Independent, assumed and "all bad at once" then differ in dependence alone.
- **Shares of the tail are averages in the worst simulations** (co-TVaR), which add up. On normal risks, percentiles, tail averages, shares and
  Wang prices match their formulas.
- **Results depend heavily on the copula** when they reach 99.5%, which is why the guide asks for more than one.

**Left out**

- Copulas inside a frequency and severity model. Average cost with claim count as a factor does much of the same, and is easier to
  explain ([arXiv 1910.05676](https://arxiv.org/abs/1910.05676)).
- Dependence that changes with a covariate or over time, and other vine shapes.
- Turned copulas for only one of two columns, except where one falls as the other rises.
