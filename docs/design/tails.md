# Tails: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../tails.md) explains the terms.

- **The test for a correction asks if errors on unseen rows go the way that other rows predicted.** The first version
  compared the gain in deviance with its own standard error. It was about half as sensitive, and missed plain bias. To
  allow for trying many corrections, the significance level is divided by the number tried.
- **False alarms are rare.** In 180 simulated datasets where a GLM was right, 6 had a correction at the end of a
  feature. Where large losses were equally likely for all groups, 1 loading in 20 wrongly differed by group.
- **Overall tails are tested again after each correction.** Without this, corrections for groups in one tail moved
  French drivers under 26 from an A/E of 1.00 to 0.91, because the two overlap.
- **One customer's rows count as one result.** In 50 simulated datasets with nothing wrong, but five rows for each
  customer that shared a hidden multiplier, 24 had a false correction when rows counted separately. With rows counted
  by customer, 2 in 75 do.
- **Most corrections hold up.** On 40 random samples of 200,000 French motor policies, 150 of 156 corrections lowered
  the deviance of the policies left out. A stricter test would have lost more good ones than bad: all 10 with between
  3.6 and 3.9 standard errors helped. The correction for the least dense areas in the usual split is one of the bad
  ones. Those areas had 108 claims in training where the GLM expected 74, and 13 in the test set where it expected 23.
- **Tails are usually right in total and wrong in segments.** A GLM's curves already balance each feature. On the
  French test set, none of the ten overall tails was a clear miss, and the gains came from brand, age and region
  within the worst bonus-malus.
- **Only how often losses pass the cap differs by group.** For a Pareto tail, the average excess depends on the cap
  and not on the scale, and there are too few large losses to learn more.
- **Capping needs only a gain of any size on rows left out,** because its purpose is stability. Over 11 pairs of
  dataset and engine it was better in 8, mostly not clearly. Real losses vary too much by chance to settle it, so it
  was also tried on 160 simulated datasets of 4,000 losses where the right answer is known. With Pareto tails of index
  3, 2 and 1.5, the squared error of a GLM fell by 24%, 63% and 77% where it was used. With no heavy tail it was used
  half the time and made no difference.
- **The distribution has hidden multipliers.** The alternative was to adjust the residuals to the line with a spline.
  That also works for every objective, but it moved averages by up to 8%, and still missed the extremes for large
  predictions. On 30,000 made-up rows, 117 residuals were beyond the 1 in 1,000 level. The spline left 42 and the
  multipliers 36, where 30 is right. The data was made with multipliers, which favours them, so French claims are the
  better test.
- **The average is corrected before the spread.** Multipliers must average 1, so with an average that was too low for
  short policies, they could explain two claims only by spreading out. Then the chance of any claim was too low: 4,716
  French test policies, where 4,987 had one and Poisson gives 5,078. With the average first it is 5,006, and very high
  results are 1.0 times as common as they should be, not 1.5.
- **The share of rows with each multiplier is solved directly.** The usual expectation-maximisation (EM) algorithm was
  still far from its answer when it was stopped at 300 steps. With averages corrected it gave 80 French policies with
  three or more claims in the training data, which had 46. An interior point method gets to the answer (52) in about
  30 steps, and is several times as fast.
- **Amounts may need a much narrower distribution around each multiplier.** With a quarter of the usual dispersion as
  the narrowest, 112 French claims were expected above 16,375 and 53 were. Going down to 3% gives 53.
- **Counts that vary less than a Poisson use a binomial distribution,** because multipliers can only add spread. On
  20,000 made-up counts of about 6 that varied too little, very low results went from 0.1 times as common as they
  should be to 1.0 times, on rows left out.
- **Residuals of counts get evenly spaced positions, not independent random ones.** A count covers a stretch of its
  distribution, so its residual needs a position within that stretch. Results of 0 cover most of the distribution, so
  with random positions the low end showed only that randomness: 19 very low results where 30 were due, and between 16
  and 48 with other seeds. With evenly spaced positions, there are 27 to 33. The band allows for it, so it is narrower
  at that end. In 200 simulations at each of three claim rates, it held 95% of points at both ends.
- **The spread may differ by the size of the prediction.** With one spread for all, 34 French policies were expected
  to have three or more claims and 15 did. With four sizes it was 17, and the likelihood of the test results was
  better.
- **False corrections to the distribution are rare.** In 185 simulated datasets where the objective was right, the
  spread was never corrected, and the average was in 2, both gamma.
- **For a Tweedie, one multiplier moves how often and how much together,** so it can leave part of a miss that is in
  only one of the two.

## Tried and left out

- **Corrections to claim size curves.** `FitSeverity` can show dots off the line in `plot_fit()`. Five ways of moving
  the curve to the claims were tried on samples of 1,000 to 13,000 claims: a spline on the log of the share above,
  with several kinds of shrinkage, and a test on claims left out. They fixed a curve that was wrong by design (two
  kinds of claim mixed, where a 16% miss fell to about 5% with 13,000 claims). On real claims nothing improved. The
  curve has its own Pareto tail, so what is left there is mostly chance. French claims got worse, because of their
  fixed payments: the average claim capped near the 90th percentile went from 1% to between 3% and 15% out.
- **Choosing where that tail starts by AIC.** It picked much too low a start for French claims, whose fixed payments
  look like the start of a tail.
- **Correcting quantiles.** On 4,406 injury claims, 98.9% were below the predicted 99% level (98.6% to 99.2%), so
  there was no bias to correct.
