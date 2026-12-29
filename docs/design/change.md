# Measuring a change: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../change.md) explains the terms.

- **A change is measured without the CausalPy package,** although it covers the same three methods. CausalPy needs
  PyMC below version 6, and has no exposure or claims distribution. **The answers are close to other sources.** On
  deaths in England and Wales from 2020, a time series gave 4,448 extra deaths a month here, and 4,268 in CausalPy
  0.9. For California's tobacco law, difference in differences gave the published -27.3 packs, and synthetic control
  gave -17.1. Published synthetic control results run from -11.1 to -19.6 (Arkhangelsky et al., 2021).
- **The spread between units (such as states) sets the range for a change,** not the number of rows. The variance of a
  unit has one part that falls with its size and one that does not (Ferman and Pinto, 2019), which also works for one
  affected unit. The range is never narrower than chance in the affected group's own rows allows. In simulations with
  no effect, 95% ranges contained the true value 90 to 98% of the time for difference in differences and 93 to 98% for
  synthetic control.
- **Totals are not split into random pools.** With one row for each side and month, pools of rows gave an answer that
  depended on the seed, or an error, and a range that was far too narrow: 32% to 40% for the British seat belt law,
  against 9% to 55% now. With fewer than 10 rows in a typical period, each side is one series. The range then comes
  from how far the two sides drifted apart before the change. In 150 simulations, it contained the true value 93% of
  the time.
- **Random pools do not depend on the order of the rows.** Rows are sorted before they are divided into pools, so
  sorting the data differently gives the same answer. A different seed gives different pools, and so a slightly
  different answer.
- **One change date at a time.** Comparing groups that changed at different dates in one regression can
  give the wrong sign.

## Charts

- **Each period, and the total so far, has its own range,** from the same calculation as the main interval. In
  simulations with no effect, ranges for one period contained the true value 94 to 96% of the time, and ranges for the
  total so far 93 to 99%, for all three methods, with common and rare claims. With one total for each side and rare
  claims, the ranges are wider than they need to be. They contained the true value 96 to 100% of the time.
- **A period with no claims still has a range.** Chance is taken from all periods since the change, because no
  claims in one month would otherwise look like no chance at all.
- **The range of one period is around what was expected.** The range of the total so far is around the effect, so that
  its last value matches the range in the title. It needs at least one claim.
- **Periods before the change have no range,** because the method was fitted to them.
