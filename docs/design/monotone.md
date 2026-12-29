# One-way effects: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../monotone.md) explains the terms.

- **Off by default, and set for each feature.** The direction is knowledge that the data cannot supply. Guessing the
  direction from the data would only repeat the model's own mistakes.
- **One option for every engine,** in words. The libraries each have their own name and order for it, and a list of 0s
  and 1s in the wrong order holds the wrong feature, with no error.
- **Every finished model is checked,** because libraries can be wrong. LightGBM's `advanced` method broke its own
  constraint in 171 of 259 small trials, by up to 0.11 on the log scale. `basic` broke none of 334 and `intermediate`
  none of 337. `intermediate` was as accurate as `basic` or better on all three datasets, so it is the one used.
- **The GLM and GAM are solved exactly.** They use Newton's method, and each step keeps the directions by non-negative
  least squares. The glum package instead adds a large penalty when a direction is broken, and did not reach an answer
  for the GAM. The answer matches a general solver (SLSQP). The curves have few coefficients, so keeping the
  directions adds little time. A free fit that already keeps them is returned as it is.
- **A GAM curve is cubic between knots** (the points where it can bend). So its slope is held at both ends of each
  piece and in the middle. The condition is sufficient and slightly stricter than necessary.
- **EBM is corrected after fitting,** by isotonic regression of the curve. The library can hold it while fitting, but
  explained 92.4% on Miami house prices against 93.7% this way and 93.9% when free. On workers' compensation it was
  0.6 points better, and on motor claims there was no clear difference.
- **IBLM (a GLM corrected by trees) holds both of its parts.** Only the total has to go one way, but trees cannot be
  told what the GLM already does. So the correction can make the GLM's curve steeper, never flatter. This cost 0.8
  points on motor claims.
- **Networks keep held features out of their layers.** Each held feature only adds steps, and the other features set
  the size of the steps. So a held feature can still interact with the free ones.
- **Other engines are corrected when they predict.** This works for any model, so it is what your own engines get.
  Boosting does better with the library's constraint: with three features held on 120,000 motor policies, XGBoost
  explained 5.2% with its own and 5.0% corrected. On Miami the correction won by 0.7 points, and on workers'
  compensation it lost by 3.4.
- **Half of the points used for that correction are quantiles, and half are evenly spaced.** With quantiles alone, a
  feature such as bonus-malus, where most rows share one value, was left with few points, and the same test gave 4.5%.
- **The boosting defaults do not change.** Deeper trees helped held models on Miami and hurt them on motor claims. Use
  `+ tuning`, which searches with the directions in place.
- **Combined engines hold every part.** The parts of a chain add up on the link scale (the log scale, for counts and
  amounts). An average has no weight below 0. So the whole goes one way if each part does. A plain `limit` moves with
  the first model. Correcting the whole as it predicts would be slower, and would stop at three features. As with
  IBLM, a chain's correction can make the first model's curve steeper but not flatter.
- **A limit function is checked, not corrected.** The final price is the first model's times a function of the
  correction. Both rise along a held feature, so for counts the function only has to rise as well. Yes or no targets and
  amounts below 0 need more, because the ratio then also depends on the first prediction. It is stored as straight
  pieces, so the check is exact and comes before the fit. For yes or no targets it is slightly stricter than necessary.
- **Tails are solved under the direction too,** with the same method as the GLM. Held features do not form groups for
  other tails or for large losses, because each group would need its own rule. The finished model is tried with its
  tails on.
