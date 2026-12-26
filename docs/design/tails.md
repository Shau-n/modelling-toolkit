# Tails: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **It asks if errors on unseen rows lie the way that others said they would.** The gain in deviance over its own standard error
  was tried first. It was about half as sensitive, and missed plain bias. The limit is divided by the number of
  corrections tried.
- **False alarms are rare.** In 180 simulated datasets where a GLM was right, 6 had a correction at the end of a feature.
  Where large losses were equally likely for all, 1 loading in 20 differed by group.
- **Overall tails are tested again after each correction.** Without this, corrections for groups in one tail moved
  French drivers under 26 from an A/E of 1.00 to 0.91, because the two overlap.
- **Tails are usually right in total and wrong in segments.** A GLM's curves already balance each feature. On the French test set, none of
  the ten overall tails was a clear miss, and the gains came from brand, age and region within the worst bonus-malus.
- **Only how often losses pass the cap differs by group.** For a Pareto tail, the average excess depends on the cap and not on the
  scale, and there are too few large losses to learn more.
- **Capping has a low bar,** a gain of any size on rows left out, because it is there for stability. Over 11 pairs of
  dataset and engine it was better in 8, mostly not clearly.

## Tried and left out

- **Corrections to claim size curves.** `FitSeverity` can show dots off the line in `plot_fit()`. Five ways of moving the curve to
  the claims were tried on samples of 1,000 to 13,000 claims: a spline on the log of the share above, with several kinds of shrinkage, and a
  test on claims left out. They fixed a curve that was wrong by design (two kinds of claim mixed, where a 16% miss fell
  to about 5% with 13,000 claims). On real claims nothing improved. The curve has its own Pareto tail, so what is left there is
  mostly chance. French claims got worse, because of their fixed payments: the average claim capped near the 90th percentile went from 1% to between 3% and 15% out.
- **Choosing where that tail starts by AIC.** It picked much too low a start for French claims, whose fixed payments look like the start
  of a tail.
- **Correcting quantiles.** On 4,406 injury claims, 98.9% were below the predicted 99% level (98.6% to 99.2%), so there was no bias to correct.
