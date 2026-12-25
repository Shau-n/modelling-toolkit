# Charts of effects: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

The numbers are worked out in `models/effects.py` and drawn in `models/plots.py`. Keep them apart: changing
a file that only draws does not make anyone's saved fits stale.

## Effects

- **A model's own effects are read from its saved state,** not from `terms`, so a curve is exact between its points.
  The tests check that all parts add up to the prediction for each engine made of factors.
- **Other engines use accumulated local effects** (Apley and Zhu, 2020). Partial dependence sets one feature for
  every row and leaves the rest, so with related features it asks about rows that cannot exist. SHAP values
  give a cloud and not a curve, and are only quick for trees.
- **Curves follow 40 stretches with equal numbers of rows,** with extra points at the 0.2%, 0.5% and 1% ends.
  Without those, one straight line joined the drivers of 18 and 23.
- **Groups have no order,** and accumulating needs one. The usual answer is to make one up from how alike the groups
  are. Here, every two groups are compared on the rows of those two, and least squares finds the effects that
  agree best with every comparison. It gives a GLM's own relativities back exactly, in any order.
- **Up to 1,000 rows are used in each stretch or group,** and fewer for slow engines. The largest 30 groups are
  measured, and any that `highlight=` names.

## Importance

- **GLM, GAM, EBM and IBLM use the average size of each effect,** weighted by exposure, on the scale of the link.
  Their own measures differ, so two of them could not be compared.
- **Other engines keep their own measure,** because a single one would need many more predictions. The
  subtitle says which.
- **Bars that make up the first 80% are coloured.** It is only a guide to where to start reading.

## Drawing

- **Relativities are on a log scale,** so that 0.5 and 2 are equally far from 1. Amounts that can be negative are
  added, on an even scale.
- **A skewed feature has its high end squeezed** if the average is under an eighth of the way along. Otherwise 83%
  of exposure by `Density` was in the first tenth of the chart. The axis says so.
- **Bars of exposure have no numbers under a curve.** The model saves exposure for each point only, so the shape is
  about right and heights are not exact. Tips have the exact shares.
- **An end with under 0.25% of exposure may run off the chart.** Otherwise 53 cars over 60
  years old, of 406,808, set the scale for all of them.
- **A pair's cell is pale** with under 0.1% of the exposure, or 50 rows if that is more.
- **EBM pairs are joined into about 10 places a side,** weighted by exposure. Full grids had up to 3,300 cells.
- **The waterfall starts from the average effect of each feature,** not from its base level, because a base
  level can be the cheapest, as brand B12 is, and then that step only ever goes up. It shows the 9 largest steps and joins the rest.

## Left out

- **A range for effects that are worked out from predictions.** It needs many fits. One from the rows alone would be far
  too narrow, and would look like the GAM's.
- **`plot_prediction` for trees.** SHAP values would do it, but they divide pairs between features in a way that
  needs its own explanation.
