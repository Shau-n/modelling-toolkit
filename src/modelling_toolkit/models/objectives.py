"""What a model assumes about its target, and how to infer it."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from modelling_toolkit.core.checks import did_you_mean
from modelling_toolkit.models.links import make_link, read_link

NAMES = ("poisson", "gamma", "tweedie", "gaussian", "binary")
_POWERS = {"gaussian": 0.0, "poisson": 1.0, "gamma": 2.0}
_LARGEST_TYPICAL_COUNT = 50
_SKEWED = 1.0
_FEW_CODES = 10
_MOST_CODES = 100
_CODE_REPEATS = 5
_EVEN_SHARE = 0.1  # the rarest class is at least this share of the most common


@dataclass(frozen=True)
class Objective:
    """A target distribution. ``power`` relates its variance to its mean (none for binary).

    ``chosen_link`` is a link other than the usual one: a name, or a power of the mean.
    """

    name: str
    power: float | None
    chosen_link: str | float | None = None

    @classmethod
    def named(cls, name: str, tweedie_power: float = 1.5) -> Objective:
        if name not in NAMES:
            hint = did_you_mean(name, NAMES)
            raise ValueError(f"objective must be 'auto' or one of {NAMES}, not {name!r}.{hint}")
        if not 1 < tweedie_power < 2:
            raise ValueError("tweedie_power must be between 1 and 2.")
        return cls(name, tweedie_power if name == "tweedie" else _POWERS.get(name))

    def with_link(self, link: str | float | None) -> Objective:
        """The same distribution with another link, or None for the usual one."""
        chosen = None if link is None else read_link(link, self.name == "binary")
        return replace(self, chosen_link=None if chosen == self.usual_link else chosen)

    @property
    def usual_link(self) -> str:
        return {"gaussian": "identity", "binary": "logit"}.get(self.name, "log")

    @property
    def link(self) -> str | float:
        return self.usual_link if self.chosen_link is None else self.chosen_link

    @property
    def effect_link(self) -> str:
        """The scale that effects are shown on: relativities, odds or amounts.

        On any other link, the effect of a feature depends on the others, so it has no one size.
        """
        return self.link if self.link in ("identity", "log", "logit") else self.usual_link

    @property
    def per_unit(self) -> bool:
        """Whether the target is modelled per unit of exposure."""
        return self.name != "binary"

    def inverse_link(self, eta: np.ndarray) -> np.ndarray:
        if self.chosen_link is not None:
            return make_link(self.chosen_link).inverse(eta)
        if self.link == "log":
            return np.exp(eta)
        return 1 / (1 + np.exp(-eta)) if self.link == "logit" else eta

    def link_of(self, mean: np.ndarray) -> np.ndarray:
        """The linear predictor for a mean, which is kept off the ends of its range."""
        if self.chosen_link is not None:
            return make_link(self.chosen_link).of(mean)
        if self.link == "log":
            return np.log(np.maximum(mean, 1e-12))
        if self.link == "logit":
            mean = np.clip(mean, 1e-6, 1 - 1e-6)
            return np.log(mean / (1 - mean))
        return mean

    def variance(self, mean: np.ndarray) -> np.ndarray:
        return mean * (1 - mean) if self.power is None else mean**self.power

    def deviance(self, actual: np.ndarray, expected: np.ndarray, weight: np.ndarray) -> float:
        """Mean deviance per unit of weight."""
        return float(np.average(self.unit_deviance(actual, expected), weights=weight))

    def unit_deviance(self, y: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """Deviance of each row, for actual ``y`` and expected ``mu``."""
        p = self.power
        if p == 0:
            return (y - mu) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            if p is None:
                mu = np.clip(mu, 1e-15, 1 - 1e-15)
                return -2 * np.where(y > 0, np.log(mu), np.log1p(-mu))
            if p == 1:
                return 2 * (np.where(y > 0, y * np.log(y / mu), 0) - y + mu)
            if p == 2:
                return 2 * (np.log(mu / y) + y / mu - 1)
        return 2 * (
            y ** (2 - p) / ((1 - p) * (2 - p))
            - y * mu ** (1 - p) / (1 - p)
            + mu ** (2 - p) / (2 - p)
        )

    def check(self, target: np.ndarray) -> None:
        lowest = target.min()
        if (self.name in ("poisson", "tweedie") and lowest < 0) or (
            self.name == "gamma" and lowest <= 0
        ):
            limit = "positive" if self.name == "gamma" else "non-negative"
            raise ValueError(f"A {self.name} model needs a {limit} target; the lowest is {lowest}.")


def infer_objective(target: pl.Series, has_exposure: bool) -> tuple[str, str]:
    """Choose an objective from the target's values. Returns its name and the reason.

    Raises an error when the values could equally be class codes, ratings or counts, because a
    wrong guess would give a plausible model of the wrong thing.
    """
    if not target.dtype.is_numeric():
        return "binary", "the target has two classes"
    values = target.cast(pl.Float64)
    distinct = values.n_unique()
    lowest = values.min()
    if distinct == 2 and not (has_exposure and lowest == 0):
        return "binary", "the target has two values"
    whole = bool((values % 1 == 0).all())
    if distinct == 1 and not has_exposure:
        raise ValueError(f"{target.name} is the same on every row, so there is nothing to model.")
    if whole and not has_exposure and _could_be_codes(values, distinct):
        raise ValueError(
            f"{target.name} has {distinct} whole-number values from {lowest:g} to "
            f"{values.max():g}, which could be classes, ratings or counts. Pass objective="
            "'gaussian' for a rating or amount, or 'poisson' for a count. More than two classes "
            "are not supported."
        )
    if lowest < 0:
        return "gaussian", "the target can be negative"
    positive = values.filter(values > 0)
    has_zeros = len(positive) < len(values)
    if whole and has_zeros and (positive.mean() or 0) <= _LARGEST_TYPICAL_COUNT:
        return "poisson", "the target is a count"
    if (values.skew() or 0) <= _SKEWED:
        return "gaussian", "the target is not strongly skewed"
    if has_zeros:
        return "tweedie", "the target is skewed, with zeros"
    return "gamma", "the target is positive and skewed"


def _could_be_codes(values: pl.Series, distinct: int) -> bool:
    """Whether whole numbers look like labels: a few that repeat, or more that are evenly common.

    Counts are exempt when they start at 0 and 0 is the most common. Beyond a few values, amounts
    are told apart by their tails, where values are rare.
    """
    if distinct > _MOST_CODES:
        return False
    values = values.alias("value")  # a column called "count" would clash with the result
    sizes = values.value_counts()["count"]
    if distinct <= _FEW_CODES:
        repeated = len(values) >= _CODE_REPEATS * distinct
    else:
        repeated = sizes.min() >= max(_CODE_REPEATS, _EVEN_SHARE * sizes.max())
    zeros = int((values == 0).sum())
    others = values.filter(values != 0).value_counts()["count"].max() or 0
    return repeated and (values.min() != 0 or zeros <= others)


def positive_class(target: pl.Series) -> str | float | None:
    """The class a binary model predicts: the last in order, such as 'yes' over 'no' or 2 over 1.

    None means that the target is already 0 or 1.
    """
    if target.dtype == pl.Boolean:
        return None
    if target.dtype.is_numeric():
        classes = target.cast(pl.Float64).unique().sort().to_list()
        if set(classes) <= {0.0, 1.0}:
            return None
    else:
        classes = sorted(target.cast(pl.String).unique())
    if len(classes) != 2:
        raise ValueError(
            f"{target.name} has {len(classes)} classes. Only numeric and two-class targets are "
            "supported."
        )
    return classes[-1]


def as_numbers(target: pl.Series, positive: str | float | None) -> pl.Series:
    """The target as numbers, with the positive class as 1."""
    if isinstance(positive, str):
        target = target.cast(pl.String) == positive
    elif positive is not None:
        target = target.cast(pl.Float64) == positive
    return target.cast(pl.Float64)
