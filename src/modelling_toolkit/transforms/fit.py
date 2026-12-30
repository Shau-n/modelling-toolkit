"""FitTransform: put values on another scale, such as normal, and bring results back."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cached_property
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl
from scipy import stats
from scipy.special import ndtr, ndtri

from modelling_toolkit.core.checks import expect_columns, expect_one_of
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.transforms.ways import WAYS, Learned

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

_FEWEST = 10
_CLOSE = 0.02  # a simpler transform wins if its miss is within this of the best
_FAR = 0.15  # a miss above which no curve is close to normal
_FROM_SIMPLE = ("none", "log", "root", "logit", "arcsinh", "box-cox", "yeo-johnson")
_BY_RANK = ("uniform", "normal")
_MOST_RESIDUALS = 1000
_MOST_FROM_ONE = 0.5  # of an average that one residual may bring before it cannot be trusted
_STEP = 0.05  # share of values that are the same, which no transform can spread out


def FitTransform(source: Any, column: str | None = None, way: str = "auto") -> Transform:
    """Learn a transform from values, such as one that makes them close to normal.

    Call the result to transform, and use ``back`` to return::

        transform = FitTransform(train, "SumInsured")
        z = transform(train.frame["SumInsured"])
        amounts = transform.back(z)

    Args:
        source: the training set, with ``column``, or the values themselves.
        column: the column to transform.
        way: "log", "root", "arcsinh", "box-cox", "yeo-johnson" or "logit", which are smooth
            curves. "uniform" gives the share of values below, and "normal" turns that share into a
            normal score. "none" changes nothing. By default, the simplest curve that comes about
            as close to normal as any.
    """
    expect_one_of("way", way, ["auto", *WAYS])
    values, name, origin = _read(source, column)
    known = values[np.isfinite(values)]
    if len(known) < _FEWEST:
        raise ValueError(f"{name} has {len(known)} known values. At least {_FEWEST} are needed.")
    if np.ptp(known) == 0:
        raise ValueError(f"{name} is the same on every row, so there is nothing to transform.")
    if way != "auto" and not WAYS[way].allows(known).all():
        refused = int((~WAYS[way].allows(known)).sum())
        others = [other for other in _FROM_SIMPLE[1:] if WAYS[other].allows(known).all()]
        raise ValueError(
            f"{way!r} needs {WAYS[way].needs}, and {refused:,} of {len(known):,} are not. "
            f"These would work: {', '.join([*others, *_BY_RANK])}."
        )
    transform = Transform(known, name, origin, None if way == "auto" else way)
    announce(f"Fitted: {transform!r}")
    return transform


class Transform:
    """A transform that has been learned from data, and can be reversed.

    * ``transform(values)`` changes values to the new scale, and ``transform.back(values)`` returns
      them
    * ``back_mean(predicted, residuals)``: the average on the original scale, which is not
      ``back`` of an average
    * ``ways``: how close to normal each transform gets. ``miss`` is the typical distance from a
      normal distribution, in standard deviations
    * ``plot()`` shows what the transform does, and ``plot_ways()`` compares it with the others

    Beyond the values it learned from, "uniform" and "normal" stay at their ends.
    """

    def __init__(self, values: np.ndarray, name: str, origin: str, way: str | None) -> None:
        self._values, self.name, self.origin = values, name, origin
        self._chosen = way is None
        self.way: str = way or _choose(self.ways)
        self._learned = self._all.get(self.way) or Learned.of(self.way, values)

    def __call__(self, values: Any) -> Any:
        """Values on the new scale, in the same form as given (such as an array).

        A value that the transform cannot take becomes missing.
        """
        return _like(values, self._learned.forward)

    def back(self, values: Any) -> Any:
        """Values on the original scale."""
        return _like(values, self._learned.back)

    def back_mean(self, predicted: Any, residuals: Any) -> Any:
        """The average on the original scale, from averages on the new one.

        A model of log(cost) predicts the average log, and the exponential of that is nearer to the
        median cost. This adds each residual to the prediction, changes the results back, and then
        takes the average (Duan's smearing). It assumes that the spread of residuals is the same for
        everyone. If it is not, a model with a log link has no such problem.

        A power below 0 can only change back values under a maximum, so an average there can be
        infinite. If so, this stops with an error. A message tells you if one residual makes up most
        of an average.

        Args:
            predicted: averages on the new scale.
            residuals: actual less predicted on the new scale, from rows the model has not seen.
        """
        spread = _numbers(residuals)
        spread = spread[np.isfinite(spread)]
        if not len(spread):
            raise ValueError("There are no residuals.")
        if len(spread) > _MOST_RESIDUALS:
            spread = np.quantile(spread, (np.arange(_MOST_RESIDUALS) + 0.5) / _MOST_RESIDUALS)

        def average(centres: np.ndarray) -> np.ndarray:
            found, shaky = np.empty(len(centres)), 0
            for start in range(0, len(centres), 10_000):  # a block at a time, to save memory
                amounts = self._learned.back(centres[start : start + 10_000, None] + spread)
                found[start : start + 10_000] = amounts.mean(axis=1)
                sizes = np.abs(amounts)
                shaky += int((sizes.max(axis=1) > _MOST_FROM_ONE * sizes.sum(axis=1)).sum())
            self._check_averages(found, shaky if len(spread) >= _FEWEST else 0)
            return found

        return _like(predicted, average)

    def _check_averages(self, found: np.ndarray, shaky: int) -> None:
        """Stop if an average is infinite, and say if any rests on a single residual."""
        instead = 'Use way="log", or fit the amounts themselves with a log link.'
        if endless := int(np.isinf(found).sum()):
            raise ValueError(
                f"{endless:,} of {len(found):,} averages are infinite. With {self.describe()}, "
                f"some predictions plus their residuals are past the most that it can go back "
                f"from. {instead}"
            )
        if shaky:
            announce(
                f"note: For {shaky:,} of {len(found):,} averages, one residual brings more than "
                f"half, so they could be far too high. {instead}"
            )

    @property
    def learned(self) -> dict[str, Any]:
        """What the transform learned, such as the power."""
        return self._learned.learned

    @cached_property
    def _all(self) -> dict[str, Learned]:
        ways = [way for way in _FROM_SIMPLE if WAYS[way].allows(self._values).all()]
        return {way: Learned.of(way, self._values) for way in ways}

    @cached_property
    def ways(self) -> pl.DataFrame:
        """Every smooth transform that can take these values, closest to normal first."""
        rows = []
        for way, learned in self._all.items():
            z = _standard(learned.forward(self._values))
            rows.append({
                "way": way, "power": learned.learned.get("power"), "miss": _miss(z),
                "skew": float(stats.skew(z)), "excess_kurtosis": float(stats.kurtosis(z)),
            })  # fmt: skip
        schema = {"power": pl.Float64}
        return pl.DataFrame(rows, schema_overrides=schema).sort("miss", maintain_order=True)

    def compare_to_normal(
        self, ways: Iterable[str] | None = None, points: int = 99
    ) -> pl.DataFrame:
        """How far each transform is from normal along its range, for a chart.

        ``normal`` is where a value would be if the transform was perfect, and ``gap`` is how much
        further along it is, both in standard deviations. ``low`` to ``high`` holds 95% of gaps if
        the transformed values are normal.
        """
        ways = list(ways) if ways is not None else [*self._all]
        for way in ways:
            expect_one_of("ways", way, WAYS)
        n = len(self._values)
        end = ndtri(1 - 0.5 / n)
        normal = np.linspace(-end, end, points)  # even on this scale, so that the ends show
        shares = ndtr(normal)
        # The spread of an order statistic, less what is lost by estimating the centre and scale
        error = np.sqrt(np.maximum(shares * (1 - shares) / stats.norm.pdf(normal) ** 2
                                   - 1 - normal**2 / 2, 0.05) / n)  # fmt: skip
        frames = []
        for way in ways:
            learned = self._all.get(way) or Learned.of(way, self._values)
            z = _standard(learned.forward(self._values))
            gap = np.quantile(z, shares, method="hazen") - normal
            frames.append(pl.DataFrame({
                "way": way, "normal": normal, "gap": gap, "low": -1.96 * error,
                "high": 1.96 * error,
            }))  # fmt: skip
        return pl.concat(frames)

    # --- Charts. The options are the same for every chart. See docs/charts.md ---

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """What the transform does: the values before and after, and the curve between them."""
        from modelling_toolkit.transforms.plot import plot_transform

        return plot_transform(self, options=options)

    def plot_ways(self, **options: Unpack[ChartOptions]) -> Chart:
        """Which transform comes closest to normal, and where each one misses."""
        from modelling_toolkit.transforms.plot import plot_ways

        return plot_ways(self, options=options)

    def __repr__(self) -> str:
        lines = [f"Transform of {self.name}: {self.describe()}, {len(self._values):,} values"]
        table = self.ways
        before = table.row(by_predicate=pl.col("way") == "none", named=True)
        if self.way in table["way"]:
            after = table.row(by_predicate=pl.col("way") == self.way, named=True)
            lines.append(
                f"  distance from normal: {after['miss']:.2f} standard deviations, from "
                f"{before['miss']:.2f} before. Skew {after['skew']:.1f}, from {before['skew']:.1f}"
            )
            if self._chosen and after["miss"] > _FAR:
                lines.append(
                    '  note: No smooth curve gets close to normal. way="normal" does, by rank.'
                )
        same = _largest_step(self._values)
        if same[1] >= _STEP:
            lines.append(
                f"  note: {same[1]:.0%} of values are {same[0]:g}. No transform can separate them, "
                "so consider a yes or no feature for that value."
            )
        return "\n".join(lines)

    def describe(self) -> str:
        """The transform in a few words, such as "box-cox, power 0.25 (0.21 to 0.29)"."""
        found = self.learned
        if "power" not in found:
            return self.way
        ends = "" if found["low"] is None else f" ({found['low']:.2f} to {found['high']:.2f})"
        return f"{self.way}, power {found['power']:.2f}{ends}"


def _choose(ways: pl.DataFrame) -> str:
    """The simplest transform that comes about as close to normal as the best."""
    miss = dict(ways.select("way", "miss").iter_rows())
    return next(way for way in _FROM_SIMPLE if miss.get(way, np.inf) <= min(miss.values()) + _CLOSE)


def _standard(values: np.ndarray) -> np.ndarray:
    spread = values.std()
    return (values - values.mean()) / (spread if spread > 0 else 1)


def _miss(standard: np.ndarray) -> float:
    """The root mean square gap between sorted values and where normal ones would be."""
    n = len(standard)
    return float(np.sqrt(np.mean((np.sort(standard) - ndtri((np.arange(n) + 0.5) / n)) ** 2)))


def _largest_step(values: np.ndarray) -> tuple[float, float]:
    at, counts = np.unique(values, return_counts=True)
    most = int(np.argmax(counts))
    return float(at[most]), float(counts[most] / len(values))


def _read(source: Any, column: str | None) -> tuple[np.ndarray, str, str]:
    """The values, what to call them, and where they are from."""
    if isinstance(source, Dataset):
        if column is None:
            raise ValueError("Name the column to transform, such as FitTransform(train, 'Age').")
        if source.stage in ("test", "holdout"):
            raise ValueError(f"This is the {source.stage} set. Fit transforms on the training set.")
        expect_columns([column], source.columns)
        frame, origin = source.frame, f"{source.name}, "
    elif hasattr(source, "columns"):
        from modelling_toolkit.core.checks import as_frame

        if column is None:
            raise ValueError("Name the column to transform.")
        frame, origin = as_frame(source), ""
        expect_columns([column], frame.columns)
    else:
        name = getattr(source, "name", None) or "the values"
        return _numbers(source), str(name) if column is None else column, ""
    if not frame[column].dtype.is_numeric():
        raise ValueError(f"{column} is not a number, so it has no scale to change.")
    return _numbers(frame[column]), column, origin


def _numbers(values: Any) -> np.ndarray:
    if isinstance(values, pl.Series):
        return values.cast(pl.Float64).to_numpy().astype(float)
    return np.asarray(values, dtype=float).ravel()


def _like(values: Any, change: Any) -> Any:
    """Apply a function of an array, and return the same kind of thing that was given."""
    if isinstance(values, pl.Series):
        return pl.Series(values.name, change(_numbers(values)), nan_to_null=True)
    found = change(np.atleast_1d(np.asarray(values, dtype=float)))
    if np.ndim(values) == 0:
        return float(found[0])
    index = getattr(values, "index", None)
    if index is not None and hasattr(values, "iloc"):  # pandas
        return type(values)(found, index=index, name=values.name)
    return found
