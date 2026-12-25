# Claim sizes: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **The severity tail holds the largest 5% of claims,** with a normal prior on its shape (mean 0.3, standard
  deviation 0.25). On ten public sets of claims, a sample of 1,000 put the 99.9% claim within a root mean
  square error of 35% on the log scale, against 43% with no prior and 58% with the largest 10% and no
  prior. The prior matters little above a few hundred large claims.
- **Severity is fitted in two parts.** The curve for ordinary claims is fitted only to those below the
  tail, so large claims cannot bend it. The two parts need not meet smoothly. Limits and deductibles
  enter the likelihood of both, as in the R package actuarialfitdist.
- **Tried and left out for severity:** a tail of at most 250 claims. It was better at 99.98% with 20,000
  claims, but put the average claim 10% too low on Washington workers' compensation.
