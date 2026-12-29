# Transforms and links: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../transforms.md) explains the terms.

- **The default is the simplest curve near the best,** by distance from normal in standard deviations: none, then log,
  root, logit, arcsinh, Box-Cox and Yeo-Johnson. A test of normality would reject every curve on a large file.
- **Powers are worked out on the log scale** and kept from -3 to 3, because the usual formula overflows ([arXiv
  2510.04995](https://arxiv.org/abs/2510.04995)). Values are first divided by their median size. This does not change
  Box-Cox. It does change Yeo-Johnson, which otherwise depends on the unit. Both agree with scipy to three decimals on
  the same values.
- **`plot_ways` removes the diagonal from the Q-Q plot** (a chart that compares the values with a normal
  distribution). A small gap is then as easy to see at the ends as in the middle.
- **`link` once gave wrong predictions.** `params={"link": "identity"}` went to glum, but predictions still used the
  exponential. Matching the totals hid the error. Links are now part of the objective, so fitting, predictions,
  effects and saved models all use the same one, and tests compare each with data made that way.
- **Totals are matched for every link,** as for the default one, so actual divided by expected on the training set is
  1.
- **`CompareLinks` uses the training deviance.** Every link has the same number of effects, so none has an advantage.
  On simulated data with an identity, root or log link, the best power was within 0.2 of the truth. The comparison
  divides the deviance by the dispersion (the amount of random variation). A gap can then be compared with chance, and
  the 95% range holds the powers with a gap under 3.84.
- **Transformed features are not in the automatic `+ features` search.** The GLM and networks put knots at quantiles,
  and trees depend only on order, so there is little to gain and more to search.

**Left out**

- Transforming a model's target. It is the easiest way to get a wrong total, and a link does the job.
- An offset for exposure with `cloglog`. The toolkit scales yes or no targets in another way.
- Links for `gam`, `iblm`, interactions and spatial effects, which work on the usual scale throughout.
