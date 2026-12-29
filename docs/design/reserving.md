# Reserving: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../reserving.md) explains the terms.

- **Reserving is not an engine and is not cached.** It works on triangles, not rows, and takes under
  five seconds. Its results match the published ones for the RAA and Taylor-Ashe triangles, and those of the
  `chainladder` package, which is not a dependency because it brings pandas and scikit-learn.
- **Dated periods count back from the valuation date,** so years end in June for data to June. With calendar years,
  the last one would be only partly complete, and the chain ladder would read that as low cost.
- **No reserving method is called the best.** On 173 US triangles, Bornhuetter-Ferguson with the data's
  own average was closer than the chain ladder half the time, on paid and on incurred cost.
- **The Bayesian reserving model combines two by Meyers** (CAS monographs 1 and 8): a change in settlement speed, and
  a link between neighbouring years. On older paid data, the link alone left 13% of outcomes below its 5% level, and
  the two together left 3%. The sampling is done in NumPy, with the linear terms solved by formula, so it needs no
  PyMC or Stan. Meyers developed his models on data from 1988 to 1997, so the results here for 1998 to 2007 are from
  data he did not use. On that data, the model's average was low on paid cost, with 64% of outcomes above its middle.
- **It needs nine periods.** With seven or fewer, a few extreme simulations pulled its average to 1.3 times the
  outcome or more. With 20 periods, it took 20 seconds, and the simulations had not settled on an answer.
- **There is one fitted tail, exponential decay, and not a choice of several.** Triangles from the Casualty Actuarial
  Society for 1988 to 1997 were cut off after 5, 6 and 7 years, and growth after that compared with what came by year
  10. On paid cost, exponential decay left almost no bias. Sherman's inverse power curve (1984) went 4 to 14 points
  too far on average, because it fades more slowly than cost did. Picking the curve that fitted best was also worse
  than always using exponential decay. On incurred cost, having no tail was closer than either curve. All ages count
  the same: more weight on later ages did not help. Growth that fades by less than 5% with each age is refused,
  because the tail would then rest on ages far beyond the data.
- **Reserving ideas tried and left out,** in December 2026:
  - *Claim-by-claim reserving* (Richman and Wüthrich, 2026, arXiv 2603.11660). On 168,000 French fire and damage
    claims valued in 6 to 8 different years, linear models of each claim were hardly closer than the incurred chain
    ladder (1.4% average error against 1.5%), and XGBoost was worse (5.4%).
  - *Averaged factors on a log scale* and *blends of the chain ladder with Cape Cod* moved the typical error by at
    most 0.3 points on 348 US triangles, in either direction.
  - *Neural networks* need many insurers' triangles to train on, and tuning mattered more than their design
    (Risks 14(7), 162).
- **Titles name a pattern only when chance does not explain it.** Each step's growth is compared with the average
  at its age, in Mack's standard deviations. The averages for each origin period, calendar period and size, and
  the trend across them, are compared with the furthest found in 4,000 random triangles of the same shape. The
  random ones need no assumption about the true factors, but they do assume normal errors.
- **How often titles were wrong,** in 400 simulated triangles of each kind with no pattern (5% is the aim): titles
  named one in 4% to 8% with 5 or 10 periods, and in 7% to 10% with 20 periods and skewed errors.
- **The averages by age are drawn but never tested.** They are near zero by design. Testing them gave false
  alarms in a third of triangles, because of rounding.
- **Size is relative to the average at the same age.** Plain amounts mostly show age again.
- **`recent=` does not change these checks,** because the question is whether growth has changed. With only 5 recent
  periods to measure the spread, false alarms rose to 12%. `plot_factors()` does use it.
- **The range in `reserves.check` is only for the chain ladder.** Mack's error for one period ahead has a formula. It
  uses a t distribution, because each variance comes from a few periods: with a normal distribution, 9% of outcomes
  fell outside a 95% range for 10 periods. With the t distribution, 5% to 6% did (9% with 5 periods). Titles then
  named a miss in 5% to 10% of triangles without one, and 13% with 5 periods.
- **`plot_past()` shows amounts, not A/E.** Incurred cost can be expected to fall, or hardly move, and a ratio then
  means nothing.
- **The effect of a factor in `plot_factors()` is one standard error of that factor,** times the final cost of every
  period that still needs it. Added up as squares, they are the part of Mack's error that comes from
  estimating the averages.
