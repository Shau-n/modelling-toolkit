# Possible causes: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Causes are searched for with one covariance matrix.** Numbers enter as three curves of their rank
  and categories as levels, so mixed and curved data work and rows cost little. The search is BOSS
  (Andrews et al., 2023) with basis functions (Ramsey et al., 2025). On purely categorical networks, a
  test on full contingency tables (PC) was slightly more precise, but it cannot use numbers.
- **Each link points the way that most halves of the data settled on.** `links`, `edges` and the chart
  share this one graph. The best graph on all the data picks a direction at random where either fits.
  In 150 datasets with known causes, it disagreed with the halves on about 5% of the links that they
  had settled, and the halves were right about four times in five.
- **Links between features count at most 10,000 rows as evidence.** In simulations of 100,000 rows,
  using them all lowered the share of correct links from 95% to 83%, because small misfits then look
  like links. The target uses every row, because the causes of rare events are weak.
- **A cause of the target has to pass a chi-squared threshold, not BIC.** With claims simulated on
  20,000 real motor policies, BIC found 76% of the causes and this found 95%, with no false ones. BIC
  asks too much of categories with many levels.

## Charts

- **Links fade by strength, not stability.** On motor and bank data, nearly every link appeared in all 30 halves,
  so stability would fade almost none of them.
- **The ranking has no range for strength,** because none is calculated. The share of halves shows how repeatable
  each finding is.
- **Titles say "adds information", never "causes".** They name a column only if at least 90% of the halves agree.
