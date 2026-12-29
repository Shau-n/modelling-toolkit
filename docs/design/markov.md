# Moves between states: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../markov.md) explains the terms.

- **The design follows reserving.** `MakeTransitions` tidies the data and says what it assumed. `FitMarkov` returns
  one result with tables, checks, explanations and charts. The code to read files is shared with `MakeTriangles`, the
  code to discount is shared with provisions, and models are fitted by `FitModel`. The chain itself is not cached,
  because 800,000 rows take about 2 seconds. The models for each move are cached by `FitModel`.
- **Exact times give rates, not chances for a period.** Counting only the state at each year end loses the moves in
  between. For credit ratings, counting gave a chance of zero for rare defaults, where rates gave more than zero. Its
  ranges were also much wider (Hanson and Schuermann, 2004, Federal Reserve Bank of New York Staff Report 190).
- **Rates become chances through the matrix exponential,** which allows for several moves in one period. Converting
  each rate on its own ignores a second move in the same period, which can matter a lot (Gidwani and Russell, 2020).
- **Visits use the likelihood of Kalbfleisch and Lawless (1985),** with exact endings as in the R package `msm`. On
  the heart transplant data in the `msm` manual, all seven rates, the likelihood (-2 log-likelihood of 3968.8), the
  10-year chances and the average stays agree with it.
- **Ranges come from drawing whole subjects at random again,** because the moves of one subject are related. With
  fewer than 30 subjects, moves are taken as independent instead. In 200 simulated datasets of each size, 95% ranges
  for a chance contained the true value 94% to 96% of the time with 20 to 600 subjects. For a rate they held it 91% to
  92% of the time with 20 or 40, and 95% with 150 or more.
- **Checks are tests of whether groups share the same chances,** one for each thing that should not matter. In the
  same data, which had nothing to find, p-values were below 5% in 3% to 8% of datasets with 150 or more subjects, and
  up to 13% with 20. A note needs a p-value under 0.001, a move at least 1.25 times as likely or unlikely as overall,
  and 20 moves expected there. It then gave a false alarm in at most 1 in 200. With much data, a tiny difference has a
  tiny p-value, so size matters more.
- **An ending is a state that nobody ever left.** With `changes_at=`, a state that people left earlier but not after
  the last time stays in the tables and charts, with a note. The model then assumes that subjects still in that state
  never leave it, because the data shows none leaving.
- **The past is drawn without assuming a Markov chain.** The share in each state over time (the Aalen-Johansen
  estimate) is right even if the chain is wrong, but the chance of moving from one state to another is not.
  `past_from()` therefore keeps only those in one state at one time (landmarking), as Putter and Spitoni (2018)
  propose. `matrix()` still uses everyone, because following only some subjects leaves little data and wide ranges.
- **Visits are compared with the visit before, grouped by when that was.** Grouping by when the next one was
  would put too many deaths in short gaps, because death ends a gap early. `msm` warns of the same.
- **`look_back()` allows for chance and for uncertainty in the earlier data.** In 300 simulated datasets of each size,
  96% to 99% of its ranges contained what happened. Ranges for a forecast of 50 subjects 3 periods ahead held 96% to
  97%.
- **Charts:**
  - *Small panels, not stacked areas,* for the share in each state. Only the lowest layer of a stack has a flat base
    to read from, and a stack has no room for ranges. Small panels were also as good as or better than shared ones for
    comparing values across a wide span (Javed and others, 2010).
  - *Arrows are straight unless a move also goes back.* Then the two bend apart. In a study of links with a direction,
    links shown only by a curve were read slowest and least accurately, and links that narrow towards one end were
    best (Holten and others, 2010). Here, width already shows the share, so arrows have heads instead of narrowing.
  - *Small shares are left out of the graph:* under 0.5%, or under 5% with more than 16 arrows. The heatmap and tables
    have them all.
- **Left out:**
  - *Hidden states and regime switching.* They need other methods and starting values, and their answers are
    harder to check. This would be the next thing to add.
  - *Turning yearly chances into monthly ones.* Many matrices have no exact root, and the usual repair changes the
    chances.
  - *Smoothing rates by age.* An engine such as `engine="gam"` with the time elapsed does it.
  - *Models that let rates depend on time in the state.* `lifetimes()` hands these to survival methods.
