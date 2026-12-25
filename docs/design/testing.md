# Testing a model: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

## Ranges for A/E

- **Totals are treated as a Poisson number of equal amounts,** each worth the variance divided by the mean. For
  claim counts this is the exact Poisson range (Garwood, 1936). For amounts it keeps the right variance, never
  goes below zero, and still gives an upper limit where there were no claims. The old range, a margin either
  side, went below zero with fewer than about 4 expected claims.
- **Thin groups borrow the variance of the whole table.** A group without a large claim looks steadier than it is.
  With lognormal claim costs and a model that was right, this is how often a group fell outside its 95% range:

  | Expected claims in the group | 3 | 10 | 30 | 100 | 1,000 |
  | --- | --- | --- | --- | --- | --- |
  | Before | 34% | 20% | 14% | 7% | 7% |
  | Now | 0% | 0% | 1% | 1% | 5% |

  Each figure is from 600 simulations. The target is 5%, so thin groups are now cautious: a real miss in one is
  easier to overlook than before. Averaging a group's own variance with the table's was less cautious, but
  still missed up to 12% of the time where claim sizes differed between groups.
- **A customer's rows count as one observation,** as they do when models are compared.
- **A target that can be negative** gets a plain margin, and charts show differences. A ratio means nothing if the
  total can be near zero.

## Charts

- **Features are ranked by their typical gap,** the root mean square gap between actual and expected across bands,
  weighted by what is expected and after matching the totals. By chance alone, its square is close to a scaled
  chi-square. In 20,000 simulations, it was beyond the 95% point 5.1% of the time. The order takes off what
  chance gives, so that a feature with many thin groups does not lead for that reason alone.
- **Its "Furthest clear miss" column judges the bands of all features together.** In 200 simulations each of five
  kinds of target, at 1,000 and 10,000 rows, with six features and a model that was right, 0% to 5% had a clear
  miss. Judging each feature on its own gave up to 25%. `stands_out` in `ae_by_feature()` is the
  same rule, so the table and the chart agree.
- **The calibration curve is CORP** (Dimitriadis, Gneiting and Jordan, 2021): the best fit that never falls,
  against a band from 1,000 simulated results. A chart with ten bins can hide a miss inside a bin. The title rests on
  one test of the whole curve, not on the band, because the curve touches the band somewhere more than 5% of the
  time. It is worked out from 200 bins of equal exposure, which takes 0.1 seconds on 135,603 rows.
- **The Gini's range** covers chance in the results, with the model and the exposure as they are. It does not
  cover fitting the model again.
- **Residuals are randomised quantile residuals** (Dunn and Smyth, 1996). Ordinary ones for claim counts fall in
  stripes. The random numbers are fixed, so a chart does not change. The title counts results beyond a
  1 in 1,000 level, or 1 in 100 for under 20,000 rows, and gives none for under 2,000.
- **Scales use logs** for the calibration curve if the highest prediction is over 8 times the lowest. Otherwise
  most of the exposure is squeezed into a corner.
- **Ranges beyond 4 times expected may run off the chart,** with an arrow, unless a dot is further out. One thin
  group would otherwise flatten the rest.
