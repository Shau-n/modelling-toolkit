# Transforms and links

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Some questions are easier on another scale. `FitTransform` moves values to one and brings answers back.
`CompareLinks` chooses the scale on which a GLM adds its effects up.

```python
from modelling_toolkit import CompareLinks, FitTransform

transform = FitTransform(train, "Cost")  # the curve that comes closest to normal
z = transform(train.frame["Cost"])  # and transform.back(z) returns
transform.plot().save("transform.png")

links = CompareLinks(train)  # should effects multiply, add, or something between?
links.plot().save("links.png")
```

100,000 workers' compensation claims. A log leaves them skewed, and a power of -0.16 does not:

![Claim costs before and after a Box-Cox transform, and the curve between](images/transform.png)

## A transform or a link?

**They are not the same.** A transform changes each value, and a link changes only the average:

| | Log transform, then a Gaussian model | A GLM with a log link |
| --- | --- | --- |
| Predicts | The average of the log | The log of the average |
| Going back | The exponential is near the median, so it is too low for a total. Use `back_mean` | Already in dollars |
| If the spread of the log differs between groups | The averages come out wrong, even with `back_mean` | The averages are still right |

**For a price or a reserve, use a link.** Use a transform for a feature, for residuals, to compare columns
with different shapes, or to simulate.

## Which transform

| `way` | Takes | Use it for |
| --- | --- | --- |
| `log`, `root` | Above 0, or 0 and above | Amounts. They are the easiest to explain |
| `arcsinh` | Anything | Amounts with zeros or negatives, such as profit. It is close to a log for large ones |
| `box-cox` | Above 0 | The power that comes closest to normal, with its 95% range |
| `yeo-johnson` | Anything | The same, with zeros and negatives |
| `logit` | Between 0 and 1 | Shares |
| `uniform` | Anything | The share of values below each one |
| `normal` | Anything | Normal scores: that share as a place on a normal distribution |

By default you get the simplest smooth curve that is about as close to normal as the best. `ways` lists them all,
and `plot_ways` draws how far each one is from normal along its range.

- **No transform can split a spike.** If a third of values are zero, a third still share one value afterwards.
  The result says so. Model whether there is a claim apart from its size.
- **`uniform` and `normal` stop at the ends.** A new value beyond any seen gets the same score as the largest.
- **Use the training set,** so that nothing about the test set leaks into the scale.

## From one distribution to another

Any distribution becomes any other in two steps: to shares, then back from shares.

```python
shares = FitTransform(ratios, way="uniform")
scores = FitTransform(ratios, way="normal")(ratios)  # residuals as normal scores
like_ours = FitTransform(ours, way="uniform").back(shares(ratios))  # their ranks, with our amounts
fitted = scipy.stats.gamma(2).ppf(shares(ratios))  # or any distribution from scipy
```

Normal scores suit residuals whose raw size is dominated by a few large claims. They keep the order and drop the
amounts, so an average of them says nothing about dollars. [Copulas](dependence.md) are built on the same two steps.

## The way back

```python
z = transform(actual)
predicted = transform.back_mean(z_predicted, residuals=z - z_predicted)  # an average, not a median
```

This adds each residual before going back, then averages (Duan's smearing, 1983). On simulated lognormal costs that
averaged 5,499, going straight back gave 3,383 and this gave 5,516. It assumes that everyone's residuals have
the same spread. Take them from rows that the model has not seen.

**A power below 0 can have no average.** It only goes back from values under a ceiling, so large predictions plus their
residuals can pass it. `back_mean` then stops, or says so if one residual makes up most of an average. Use `way="log"`, or a
[log link](#links).

## Transforms as features

```python
FitModel(train, "glm", params={"features": ["log of Income", "normal score of Age"]})
```

Use "log of", "root of", "arcsinh of", "box-cox of", "yeo-johnson of" or "normal score of" before any number. What
they learn comes from the training rows, and is saved with the model.

**They seldom add accuracy here.** The GLM and networks already bend each number through its own quantiles, and
trees give the same answer whatever the scale. They help [ratios and other features](features.md), charts, and
engines of your own that expect a straight line.

## Links

```python
FitModel(train, "glm", params={"link": "identity"})
```

| Target | `link` |
| --- | --- |
| Amounts, counts and rates | `log` (the default), `root`, `identity`, or any power from -3 to 3 |
| A yes or no | `logit` (the default), `probit` or `cloglog` |

With `log`, effects multiply. With `identity`, they add, so a factor is worth the same number of dollars to everyone.
Powers lie between, and 0 is the log. `CompareLinks` fits several and shows how far each is behind the best. A gap
under about 4 is not clear. It also gives the best power with a 95% range.

**A clear difference can still be too small to matter.** On 678,013 French motor policies the best power was 0.20
(0.09 to 0.31), so the log is clearly not the best. It explained 4.98% against 4.99%, so keep it, and keep a
rating table that multiplies.

- **Only a log or a logit gives relativities,** and a cloglog nearly does. With another link, a level's effect depends on the
  other factors, so `relativities` stops with a message. Use `model.plot_effect(feature, test)`, which averages over your data.
- **Some links do not settle.** Straight lines with `identity` can take a rate below zero. The comparison leaves those out and says so.
- **It works with `glm` and `glm + features`,** and not with the other engines or additions.

## Reading the charts

- **`transform.plot()`** has the values, the curve, and the values after it with a normal distribution on top.
- **`transform.plot_ways()`** is a Q-Q plot with the diagonal taken out. Level at zero is normal. Up at the right means
  that the largest values are still too large.
- **`links.plot()`** has the power along the bottom. The lowest point fits best, and the shaded range holds the
  powers that the data cannot tell from it.

The reasons behind these choices are in [the design notes](design/transforms.md).
