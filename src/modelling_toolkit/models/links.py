"""Link functions: the scale on which a GLM adds up its effects.

A link turns the mean, and not each value. That is the difference from a transform of the target,
whose average on the new scale does not turn back into the average of the target.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtr, ndtri

from modelling_toolkit.core.checks import did_you_mean

SHARES = ("logit", "probit", "cloglog")  # for a yes or no
LINK_ALONE = "link works with a GLM on its own, or with features added to it, and nothing else."
AMOUNTS = ("log", "identity", "root")  # for everything else, with any power
_LARGEST_POWER = 3
_SMALLEST = 1e-9  # the least that a mean can be, where a link could take it to zero or below
_EDGE = 1e-10  # how near a share can be to 0 or 1


@dataclass(frozen=True)
class Link:
    """``of`` gives the linear predictor for a mean, and ``inverse`` the mean. ``slope`` and
    ``bend`` are the first two derivatives of ``inverse``."""

    of: Callable[[np.ndarray], np.ndarray]
    inverse: Callable[[np.ndarray], np.ndarray]
    slope: Callable[[np.ndarray], np.ndarray]
    bend: Callable[[np.ndarray], np.ndarray]


def read_link(link: Any, binary: bool) -> str | float:
    """Check a link, and give it its usual name: a power of 0 is "log", and 1 is "identity"."""
    allowed = SHARES if binary else AMOUNTS
    if isinstance(link, (int, float)) and not isinstance(link, bool) and not binary:
        if not abs(link) <= _LARGEST_POWER:
            raise ValueError(f"A power for link must be from -3 to 3, not {link}.")
        return {0.0: "log", 0.5: "root", 1.0: "identity"}.get(float(link), float(link))
    if link not in allowed:
        hint = did_you_mean(link, allowed) if isinstance(link, str) else ""
        kinds = "a yes or no" if binary else "an amount or a count"
        power = "" if binary else ", or a power such as 0.3"
        raise ValueError(
            f"link for {kinds} can be {', '.join(allowed)}{power}, not {link!r}.{hint}"
        )
    return link


def power_of(link: str | float) -> float:
    """The power that a link raises the mean to, where 0 is a log."""
    return {"log": 0.0, "root": 0.5, "identity": 1.0}.get(link, link)


def make_link(link: str | float) -> Link:
    if link == "probit":
        return Link(
            lambda mean: ndtri(np.clip(mean, _EDGE, 1 - _EDGE)),
            lambda eta: np.clip(ndtr(eta), _EDGE, 1 - _EDGE),
            _normal, lambda eta: -eta * _normal(eta),
        )  # fmt: skip
    if link == "cloglog":
        return Link(
            lambda mean: np.log(-np.log1p(-np.clip(mean, _EDGE, 1 - _EDGE))),
            lambda eta: np.clip(-np.expm1(-_exp(eta)), _EDGE, 1 - _EDGE),
            lambda eta: np.exp(np.minimum(eta, 30) - _exp(eta)),
            lambda eta: np.exp(np.minimum(eta, 30) - _exp(eta)) * (1 - _exp(eta)),
        )
    p = float(power_of(link))
    if p == 1:
        return Link(
            lambda mean: mean, lambda eta: np.maximum(eta, _SMALLEST),
            lambda eta: np.ones_like(eta), lambda eta: np.zeros_like(eta),
        )  # fmt: skip
    if p == 0:
        return Link(lambda mean: np.log(np.maximum(mean, _SMALLEST)), _exp, _exp, _exp)
    least = _SMALLEST**p if p > 0 else 0.0

    def base(eta: np.ndarray) -> np.ndarray:
        # Where a line would take the mean below zero, or a negative power to infinity
        return np.maximum(1 + p * eta, least if p > 0 else 1e-6)

    return Link(
        lambda mean: (np.maximum(mean, _SMALLEST) ** p - 1) / p,
        lambda eta: base(eta) ** (1 / p),
        lambda eta: base(eta) ** (1 / p - 1),
        lambda eta: (1 - p) * base(eta) ** (1 / p - 2),
    )


def for_glum(link: str | float) -> Any:
    """The link in the form that glum takes."""
    import glum

    made = make_link(link)

    class Chosen(glum.Link):
        def link(self, mu):
            return made.of(np.asarray(mu))

        def derivative(self, mu):
            return 1 / made.slope(made.of(np.asarray(mu)))

        def inverse(self, lin_pred):
            return made.inverse(np.asarray(lin_pred))

        def inverse_derivative(self, lin_pred):
            return made.slope(np.asarray(lin_pred))

        def inverse_derivative2(self, lin_pred):
            return made.bend(np.asarray(lin_pred))

    return Chosen()


def _exp(eta: np.ndarray) -> np.ndarray:
    return np.exp(np.minimum(eta, 30))


def _normal(eta: np.ndarray) -> np.ndarray:
    return np.exp(-(eta**2) / 2) / np.sqrt(2 * np.pi)
