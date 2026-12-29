# How risks move together: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../dependence.md) explains the terms.

- **Ranks, not fitted curves, feed the copula.** Otherwise, a wrong curve for one column would look like dependence
  between columns.
- **A value shared by 1% of rows or more is a range.** A row with that value is scored by the chance of falling
  anywhere in the range. Ignoring tied values biases both fits and tests ([arXiv
  1609.05519](https://arxiv.org/abs/1609.05519)). Limits work the same way, from the limit upwards, with ranks from
  the Kaplan-Meier estimate.
- **Every copula is stored as a vine,** which is a set of copulas for pairs of columns. A Gaussian or Student t in
  many columns equals a vine of the same family, so one set of code fits, checks and simulates them all. Columns are
  ordered by the strongest path of rank correlations.
- **The code is our own,** because the pyvinecopulib package needs processors with AVX2 and has no build for Linux on
  ARM. That package was used as a check instead. Over nine cases with every family, densities agreed to 13 decimals,
  and fitted parameters and likelihoods matched. In four columns, Gaussian and Student t vines match scipy's joint
  densities.
- **Ranges come from leaving out a twentieth of the rows at a time,** ranked again each time. In 180 simulated sets of
  600 rows (Gumbel, Student t with 40% zeros, and a falling Clayton), 95% ranges for tau contained the true value 93%,
  93% and 90% of the time. For the chance that both are in their largest 5%, the figures were 95% and 98%. They were
  only 78% for the falling pair, where that almost never happens.
- **Independence gets the range of a Gaussian copula.** Independence has no parameter to vary, so its own range would
  have no width. Yet with 300 rows, a true tau of 0.09 can go unnoticed.
- **The tail check is cautious.** It treats the fitted copula as known, so it rejected the right family in 0% to 3% of
  those sets, not the 5% it aims for.
- **Each risk keeps the same amounts whatever the dependence.** `CombineRisks` takes them evenly from each curve, and
  the copula only decides their order. Independent, assumed and "all bad at once" then differ in dependence alone.
- **Shares of the tail are averages in the worst simulations** (co-TVaR), which add up. On normal risks, percentiles,
  tail averages, shares and Wang prices match their formulas.
- **Results depend heavily on the copula** when they reach 99.5%, which is why the guide asks for more than one.

**Left out**

- Copulas inside a frequency and severity model. Average cost with claim count as a factor does much of the same, and
  is easier to explain ([arXiv 1910.05676](https://arxiv.org/abs/1910.05676)).
- Dependence that changes with a covariate or over time, and other vine shapes.
- Turned copulas for only one of two columns, except where one falls as the other rises.
