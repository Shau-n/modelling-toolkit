# Possible causes: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../causes.md) explains the terms.

- **Causes are searched for with one covariance matrix.** Each number enters as three curves of its rank, and each
  category as its levels. So mixed data and curved effects work, and more rows add little time. The search method is
  BOSS (best order score search; Andrews et al., 2023) with basis functions (Ramsey et al., 2025). The PC method,
  which tests full contingency tables, was slightly more precise on purely categorical networks. But it cannot use
  numbers.
- **Each link points the way that most random halves of the data agreed on.** `links`, `edges` and the chart share
  this one graph. The best graph on all the data picks a direction at random where both directions fit. In 150
  datasets with known causes, it disagreed with the halves on about 5% of the links that they had settled. The halves
  were right about four times in five.
- **Links between features count at most 10,000 rows as evidence.** In simulations of 100,000 rows, using them all
  lowered the share of correct links from 95% to 83%, because small misfits then look like links. Links to the target
  use every row, because the causes of rare events are weak.
- **A cause of the target has to pass a chi-squared threshold, not BIC** (Bayesian information criterion, a score that
  penalises each extra parameter). With claims simulated on 20,000 real motor policies, BIC found 76% of the causes.
  The threshold found 95%, with no false ones. BIC penalises categories with many levels too heavily.

## Charts

- **Links fade by strength, not stability.** On motor and bank data, nearly every link appeared in all 30 halves, so
  fading by stability would fade almost none of them.
- **The ranking has no range for strength,** because none is calculated. The share of halves shows how repeatable
  each finding is.
- **Titles say "adds information", never "causes".** They name a column only if at least 90% of the halves agree.
