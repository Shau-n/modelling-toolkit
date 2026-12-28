# Location: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../spatial.md) explains the terms.

- **The surface replaces the coordinates.** With `+ spatial`, the engine does not see latitude and longitude. On
  163,000 Belgian policies, a GLM that kept its curves of them explained 3.35% on unseen postcodes, against 3.50%
  without, because the curves left so little to explain that no surface was added in two of five folds.
- **A surface has to help in places left out,** by two standard errors, or it is not added. In 140
  simulated datasets with no pattern, none was. The engine's part comes from fits without each row, so a
  surface cannot learn from what a boosted model has memorised.
- **Both surfaces use at most 200 knots,** which makes them one small ridge regression that works with every
  distribution. A knot is a place that anchors the surface. With a knot at every place, they match the usual kriging
  formula and scipy's spline.
- **Inverse distance weighting was left out,** because it did not beat the GLM alone on random folds.

## Maps

- **Actual vs expected is shown for parts of the map, not for each place.** On 32,642 Belgian policies for
  testing, a GLM without location missed claims around Brussels by 63%, which was clear with 40 parts. Each
  part should expect at least 30 claims, or as much information as that, which gives A/E to within about 40%.
- **Parts are boxes with equal exposure,** made by cutting the map in two across its longer side, again and again. The
  parts do not depend on the results, so the ranges are valid. If parts were drawn around the worst places, the ranges
  would be too narrow.
- **Maps are dots, with no background map.** Background images need the internet, and boundaries would be a large file
  for each country. Users can pass their own shapes instead.
- **Each row is matched to an area by its location,** not by a shared name. Codes differ in type and padding between
  files, and a wrong match would give no error.
- **Colours stop at half and double** for A/E, so that a place with one claim does not set the scale.
- **The surface has no range for each place,** because the covariance is not saved. The chart gives the share of
  deviance explained in places left out instead, which also covers the choice of surface.
