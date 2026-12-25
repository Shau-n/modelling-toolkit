# The GAM: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **The GAM sets its penalties by REML,** with the update of Fellner and Schall (Wood and Fasiolo, 2017),
  on glum's fits. This needs no new package: pyGAM requires an older SciPy, and searches a grid instead.
  On equal groups it matches Bühlmann's credibility. In 60 simulated portfolios, its 95%
  intervals held the true curve 94% of the time.
- **The GAM's curves** have 13 knots, two of them near the ends for the youngest and oldest drivers. On
  French motor claims this explained more than 10 evenly spaced ones, and elsewhere it made no difference.
  Long-tailed features are curved on a log scale, or their few large values would decide how smooth the
  rest is. That helped 18 of 50 public datasets and hurt 5.
- **The GAM against the GLM:** on those 50 datasets, of 300 to 15,000 training rows, it explained more of the
  test set on 36 and less on 9, counting gaps of more than 0.2 points. Seven of the 9 were yes or no targets,
  mostly with under 1,000 rows.
