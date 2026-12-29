# Survival: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../survival.md) explains the terms.

## One form of data

Everything reads a `Dataset` whose target says how each row ended and whose exposure is the time it was watched. A
column excluded as "entry" holds the time already passed. Cleaning, splitting, folds and evaluation then need no
special case, and a dataset made by hand works too. Rows still going are "ongoing", not empty, because `CleanData` drops
an empty target.

## Checked against

- **Published values:** the leukaemia trial of Freireich and others (1963) for the curve, log-rank test, Cox and Weibull
  models. The tests hold them.
- **lifelines 0.30 and scikit-survival 0.28,** outside the tests: Cox with ties, strata and late entry, the curves with
  late entry, robust errors without ties, and the weighted concordance, all to at least four digits.
- **Simulation:** frailty with 60 groups of 15 and a true variance of 0.5. In 150 sets, 95% ranges contained the true
  value 93% of the time for a row's own feature, and 96% for one shared by a group. The estimated variance averaged
  0.47.

## Choices

- **Features are curves through the GLM's knots, not straight lines.** On six public datasets, straight lines explained
  5.1% against 6.9% on breast cancer and 0.7% against 6.8% on a blood disorder, and were never better on any.
- **The prior has a standard deviation of 0.5,** and the GLM's is 1. Endings are often few. On the same six datasets,
  0.5 was better or level on every one, by up to 1.5 points on the smallest. 0.3 did a little better on small data,
  but pulls real effects closer to 1.
- **When several rows end at the same time (ties), effects and chances use Efron's method.** Expected numbers use
  Breslow's method, because only that makes the total match the data. With monthly data, Efron's put A/E 3% too low on
  the training rows themselves.
- **An engine gets a row for each band of time,** with a count of 0 or 1 and the time in the band as exposure
  (Holford, 1980). The level at each time then comes from the data, as in a Cox model, so the engine only has to learn
  how risks compare.
- **Deviance on bands of time, not the integrated Brier score,** chooses between models. Both are proper scores. This
  one needs no model of who drops out, handles late entry and several endings, and reuses the comparison and its
  ranges.
- **The weight in a test is what a model without factors expects.** A rate per year would mix up risk with how long
  each row was watched.
- **Concordance gives late endings more weight** (Uno and others, 2011), so that it does not depend on when people
  dropped out. It leaves out the last tenth of endings, where one of them could decide the answer.
- **Calibration groups are compared with an average over those still watched,** not the average prediction at the
  start. The two only agree if nobody enters late and those who drop out are typical.
- **The test for changing effects suggests what to look at. It does not decide anything.** Effects nearly always
  change a little (Stensrud and Hernán, 2020), so the note says that a ratio is an average, and points to the chart of
  its size over time. Mean time up to a date compares groups with no such assumption.
- **Too little data gets a note.** It compares the effects fitted, less what the prior takes away, with how much they
  explain (Riley and others, 2019). A fixed number of endings for each feature is a poor guide.

## Charts

- **The table under each curve, and its range,** are what 1,274 readers found most useful in a survey (Morris and
  others, 2019). They disliked fading lines, so a line stops when fewer than 10 rows are left.
- **Rare endings are drawn as they build up** (Pocock and others, 2002). Near 100%, a falling curve hides them or
  needs a broken axis.
- **`plot()` compares numbers at their 90th and 10th percentiles,** so that a scale in dollars does not look weaker than
  one in thousands.

## Left out

- **Fine and Gray's model.** A ratio for the chance of one ending cannot also be a rate, and its chances can add up to
  more than 1. Predictions from one model for each ending answer the same question.
- **Cure models.** Whether some rows never end cannot be told from data that stops first. If a curve levels off, "cox"
  follows it.
- **Gamma and Gompertz curves, and shared frailty with strata,** until someone needs them.
- **Survival forests.** Boosting on bands of time already covers flexible models, with every engine and its tuning.
- **Saving a model to a file.** The cache keeps it. `LoadModel` could be extended if it has to move between machines.
