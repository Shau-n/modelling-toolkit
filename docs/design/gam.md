# The GAM: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../explaining.md) explains the terms.

- **The generalised additive model (GAM) sets its penalties by REML** (restricted maximum likelihood). A penalty
  controls how smooth a curve is, or how far a group is pulled towards the average. The method is the Fellner and
  Schall update (Wood and Fasiolo, 2017), applied to fits from the glum package. This needs no new package. The
  alternative, pyGAM, requires an older SciPy, and searches a grid instead. On equal groups, the result matches
  Bühlmann's credibility. In 60 simulated portfolios, its 95% ranges contained the true curve 94% of the time.
- **The GAM's curves** have 13 knots (points where the curve can bend). Two are near the ends, for the youngest and
  oldest drivers. On French motor claims this explained more than 10 evenly spaced ones, and elsewhere it made no
  difference. Features with a few very large values are fitted on a log scale. Otherwise, those values would decide
  how smooth the rest is. That helped 18 of 50 public datasets and hurt 5.
- **The GAM against the GLM:** on those 50 datasets, of 300 to 15,000 training rows, it explained more of the
  test set on 36 and less on 9, counting gaps of more than 0.2 points. Seven of the 9 were yes or no targets,
  mostly with under 1,000 rows.
