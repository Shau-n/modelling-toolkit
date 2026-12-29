# Ruin: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../ruin.md) explains the terms.

## Checked against

| Check | Result |
| --- | --- |
| Exact formulas for exponential claims, ever and by a date | Within 0.5% of the chance, from 90% down to 1 in a million |
| Published bounds for Pareto claims (the `actuar` vignette) | Inside them |
| Simulation with heavy claims, a retention, varying years and yearly checks | No difference beyond chance |
| 10,000 claims a year for 10 years, with little capital | Up to 4% low, because the steps have to be larger |

The automated tests cover all but the last.

## Choices

- **The chance is calculated and not simulated.** A chance of 1 in 200 needs over a million futures to be within 1.5%,
  and the answer would change with the random seed. One calculation gives the chance for every amount of capital at
  once.
- **No approximations from textbooks.** Formulas for heavy claims are only right for very large capital, and those for
  light ones miss the tail ([study](https://arxiv.org/abs/1404.6411)).
- **The calculation works backwards in time, in steps of premium.** If claims in a step come before its premium, ruin
  is overstated. If the premium comes first, ruin is understated. The two are the same sum one step apart, so both
  come from one pass. Their geometric mean is used, because the chance falls exponentially as capital rises.
- **Ruin ever uses Pollaczek and Khinchine's formula,** with amounts rounded up and then down.
- **Rounding claims to the steps does not change their mean.** This uses averages of the share of claims above each
  amount. Differences between limited means are the same in theory, but lost too many digits.
- **`allowing_for_fit` averages the chance over 100 versions of the curve.** The chance rises faster and faster as
  large claims become more common, so an answer from the best curve alone is too low. On 80 simulated sets of 1,000
  claims (Pareto, shape 2.5), aiming for 0.5% gave 1.3% on average, and 0.4% with the averaging. The 95% range held
  the right capital in all 80, so it is probably too wide.
- **Years vary by a gamma factor,** which makes the number of claims in a year negative binomial. A new factor is
  drawn each year, so ruin ever is not offered with it.
- **`limit` is not guessed.** A generalised Pareto tail has no maximum, so capital could depend on losses larger than
  anything insured. If the average claim is infinite, a limit is required.
- **`reinsurance_loading` has no default,** because any default would make reinsurance look free, or give it a price
  that nobody quoted.

## Charts

- **The chance is on a log scale,** labelled as "1 in 200". Only the first horizon has a shaded range, because several
  hide one another.
- **Futures are drawn as single paths,** not a fan. A fan of percentiles hides that ruin comes from one sudden
  drop. The few that end in ruin are picked out and counted.
- **Reinsurance is drawn as capital against profit,** because buying reinsurance trades one for the other. A chart of
  ruin against retention would hide the cost.

## Left out

- **Proportional reinsurance.** Without a limit on losses, it only scales every amount, so it can be worked out by
  hand.
- **Investment income, and claims that arrive in clusters,** until someone needs them.
- **Links between lines of business.** This is one book with one claim size curve.
