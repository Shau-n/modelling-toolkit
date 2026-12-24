"""What a model assumes about its target, and how to infer it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

NAMES = ("poisson", "gamma", "tweedie", "gaussian", "binary")
_POWERS = {"gaussian": 0.0, "poisson": 1.0, "gamma": 2.0}
_LARGEST_TYPICAL_COUNT = 50
_SKEWED = 1.0


@dataclass(frozen=True)
class Objective:
    """A target distribution. ``power`` relates its variance to its mean (none for binary)."""

    name: str
    power: float | None

    @classmethod
    def named(cls, name: str, tweedie_power: float = 1.5) -> Objective:
        if name not in NAMES:
            raise ValueError(f"objective must be 'auto' or one of {NAMES}, not {name!r}.")
        if not 1 < tweedie_power < 2:
            raise ValueError("tweedie_power must be between 1 and 2.")
        return cls(name, tweedie_power if name == "tweedie" else _POWERS.get(name))

    @property
    def link(self) -> str:
        return {"gaussian": "identity", "binary": "logit"}.get(self.name, "log")

    @property
    def per_unit(self) -> bool:
        """Whether the target is modelled per unit of exposure."""
        return self.name != "binary"

    def inverse_link(self, eta: np.ndarray) -> np.ndarray:
        if self.link == "log":
            return np.exp(eta)
        return 1 / (1 + np.exp(-eta)) if self.link == "logit" else eta

    def variance(self, mean: np.ndarray) -> np.ndarray:
        return mean * (1 - mean) if self.power is None else mean**self.power

    def deviance(self, actual: np.ndarray, expected: np.ndarray, weight: np.ndarray) -> float:
        """Mean deviance per unit of weight."""
        return float(np.average(self._unit_deviance(actual, expected), weights=weight))

    def _unit_deviance(self, y: np.ndarray, mu: np.ndarray) -> np.ndarray:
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
    """Choose an objective from the target's values. Returns its name and the reason."""
    if not target.dtype.is_numeric():
        return "binary", "the target has two classes"
    values = target.cast(pl.Float64)
    if not has_exposure and set(values.unique()) == {0.0, 1.0}:
        return "binary", "the target is 0 or 1"
    if values.min() < 0:
        return "gaussian", "the target can be negative"
    positive = values.filter(values > 0)
    has_zeros = len(positive) < len(values)
    whole = bool((values % 1 == 0).all())
    if whole and has_zeros and (positive.mean() or 0) <= _LARGEST_TYPICAL_COUNT:
        return "poisson", "the target is a count"
    if (values.skew() or 0) <= _SKEWED:
        return "gaussian", "the target is not strongly skewed"
    if has_zeros:
        return "tweedie", "the target is skewed, with zeros"
    return "gamma", "the target is positive and skewed"


def positive_class(target: pl.Series) -> str | None:
    """The class a binary model predicts: the last in sorted order, such as 'yes' over 'no'."""
    if target.dtype.is_numeric() or target.dtype == pl.Boolean:
        return None
    classes = sorted(target.cast(pl.String).unique())
    if len(classes) != 2:
        raise ValueError(
            f"{target.name} has {len(classes)} classes. Only numeric and two-class targets are "
            "supported."
        )
    return classes[-1]


def as_numbers(target: pl.Series, positive: str | None) -> pl.Series:
    """The target as numbers, with the positive class as 1."""
    if positive is not None:
        target = target.cast(pl.String) == positive
    return target.cast(pl.Float64)
