# Transforms and links

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Some questions are easier to answer on another scale, such as the log of a cost. There are two tools:

- **`FitTransform`** changes each value to another scale, and changes answers back.
- **`CompareLinks`** helps you choose how the effects in a generalised linear model (GLM) combine: whether they multiply,
  add, or something between the two.

```python
from modelling_toolkit import CompareLinks, FitTransform

transform = FitTransform(train, "Cost")  # the curve that comes closest to normal
z = transform(train.frame["Cost"])  # and transform.back(z) returns
transform.plot().save("transform.png")

links = CompareLinks(train)  # should effects multiply, add, or something between?
links.plot().save("links.png")
```

This example uses 100,000 workers' compensation claims. After a log, a few high values still stretch the distribution to one
side (it is skewed). Raising the costs to a power of -0.16 removes this:

![Claim costs before and after a Box-Cox transform, and the curve between](images/transform.png)

## A transform or a link?

**For a price or a reserve, use a link.** Use a transform for a feature, for residuals (actual less predicted), to compare
columns with different shapes, or to simulate.

They are not the same. A transform changes each value. A link changes only how the average is modelled:

| | Log transform, then a Gaussian model | A GLM with a log link |
| --- | --- | --- |
| Predicts | The average of the log | The log of the average |
| To return to dollars | Taking the exponential gives a value near the median, which is too low for a total. Use `back_mean` | Predictions are already in dollars |
| If the spread of the log differs between groups | The averages come out wrong, even with `back_mean` | The averages are still right |

## Which transform

| `way` | Takes | Use it for |
| --- | --- | --- |
| `log`, `root` | Above 0 for `log`. 0 and above for `root` | Amounts. These are the easiest to explain |
| `arcsinh` | Any number | Amounts with zeros or negatives, such as profit. For large amounts, it is close to a log |
| `box-cox` | Above 0 | The power that comes closest to normal, with its 95% range |
| `yeo-johnson` | Any number | The same, with zeros and negatives |
| `logit` | Between 0 and 1 | Shares |
| `uniform` | Any number | The share of values below each one |
| `normal` | Any number | Normal scores: that share, as a position on a normal distribution |

By default, you get the simplest smooth curve that is about as close to normal as the best one. `ways` lists them all, and
`plot_ways` draws how far each one is from normal along its range.

- **No transform can split a repeated value.** If a third of values are zero, a third still share one value afterwards. The
  result says so. Use one model for whether there is a claim, and another for its size.
- **`uniform` and `normal` stop at the ends.** A new value beyond any seen gets the same score as the largest.
- **Fit the transform on the training set,** so that it learns nothing from the test set.

## From one distribution to another

You can change any distribution to any other in two steps: first to shares, then from shares to the new distribution.

```python
shares = FitTransform(ratios, way="uniform")
scores = FitTransform(ratios, way="normal")(ratios)  # residuals as normal scores
like_ours = FitTransform(ours, way="uniform").back(shares(ratios))  # their ranks, with our amounts
fitted = scipy.stats.gamma(2).ppf(shares(ratios))  # or any distribution from scipy
```

Normal scores suit residuals where a few large claims dominate. They keep the order and drop the amounts, so an average of
them tells you nothing about dollars. [Copulas](dependence.md) use the same two steps.

## Return to the original scale

```python
z = transform(actual)
predicted = transform.back_mean(z_predicted, residuals=z - z_predicted)  # an average, not a median
```

`back_mean` adds each residual to the prediction, changes the results back, then averages them (Duan's smearing, 1983). It
was tested on simulated lognormal costs with an average of 5,499. Changing the prediction straight back gave 3,383, and
`back_mean` gave 5,516.

**It assumes that every row's residuals have the same spread.** Take the residuals from rows that the model was not fitted
on.

**With a power below 0, there may be no average.** Such a power can only change back values under a maximum, and a large
prediction plus its residual can be above it. `back_mean` then stops. If one residual makes up most of an average, a message
says so. In either case, use `way="log"` or a [log link](#links).

## Transforms as features

```python
FitModel(train, "glm", params={"features": ["log of Income", "normal score of Age"]})
```

Put "log of", "root of", "arcsinh of", "box-cox of", "yeo-johnson of" or "normal score of" before the name of any numeric
feature. The transform is learned from the training rows, and saved with the model.

**They seldom add accuracy here.** The GLM and networks already fit a curve to each number, and tree models give the same
answer on any scale. Transforms help with [ratios and other features](features.md), with charts, and with engines of your
own that expect a straight line.

## Links

```python
FitModel(train, "glm", params={"link": "identity"})
```

| Target | `link` |
| --- | --- |
| Amounts, counts and rates | `log` (the default), `root`, `identity`, or any power from -3 to 3 |
| A yes or no | `logit` (the default), `probit` or `cloglog` |

- **With `log`, effects multiply.** For example, a factor adds 20% to every price.
- **With `identity`, effects add.** For example, a factor adds 50 dollars to every price.
- **Powers from 0 to 1 are between the two.** 0 is the log, and 1 is the identity.

`CompareLinks` fits several links, and shows how far each one is behind the best. A gap under about 4 is not clear. It also
gives the best power, with a 95% range.

**A clear difference can still be too small to matter.** On 678,013 French motor policies, the best power was 0.20 (0.09 to
0.31), so the log is clearly not the best. But the log explained 4.98% of deviance (prediction error), against 4.99%. So keep
the log, and keep a rating table that multiplies.

- **Only a log or a logit gives relativities** (multipliers for each level), and a cloglog nearly does. With another link, a
  level's effect depends on the other factors, so `relativities` stops with a message. Use
  `model.plot_effect(feature, test)` instead, which averages over your data.
- **Some links cannot be fitted to some data.** For example, straight lines with `identity` can take a rate below zero. The
  comparison leaves those links out, and says so.
- **Links work with `glm` and `glm + features`.** They do not work with the other engines or additions.

## Reading the charts

- **`transform.plot()`** shows the values, the curve, and the changed values with a normal distribution on top.
- **`transform.plot_ways()`** shows how far the values are from normal along their range. It is a Q-Q plot with the diagonal
  removed. A level line at zero is normal. A line that rises at the right means that the largest values are still too large.
- **`links.plot()`** shows the power along the bottom. The lowest point fits best. The shaded range holds the powers that the
  data cannot tell from the best.

The reasons for these choices are in the [design notes](design/transforms.md).
