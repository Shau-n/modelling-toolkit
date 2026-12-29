"""How far a chain such as "glm then xgboost" may move from its first model.

A limit is a pair of ends, or a function of the correction ratio. A function is measured at many
ratios when it is given, and only those numbers are kept. So a saved model holds no code, and a
function that does the same thing finds the same cached results.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from modelling_toolkit.core.cache import fingerprint
from modelling_toolkit.models.objectives import Objective

_POINTS = 2001
_WIDEST = 14.0  # logs: the ratios measured run from about one in a million to a million
_DENSITY = 6.0  # how much closer together they are near 1, where they are under 0.05% apart
_SHOWN = (0.5, 0.8, 1.25, 2.0)  # the ratios that describe a function in a record
_ROUNDING = 1e-9
_FURTHEST = 8.0  # on the link scale, for the shift that keeps the total right

Ends = tuple[float, float]


@dataclass(frozen=True)
class Curve:
    """A function of the ratio of the corrected prediction to the first model's, as numbers."""

    values: tuple[float, ...]
    name: str

    @classmethod
    def measure(cls, function: Callable[[float], float]) -> Curve:
        """Call the function with one number at a time, so that ``min`` and ``if`` work in it."""

        def ask(ratio: float) -> float:
            try:
                found = float(function(float(ratio)))
            except Exception as error:
                raise ValueError(
                    f"The limit function failed for a ratio of {ratio:.4g}: {error}"
                ) from error
            if not (math.isfinite(found) and found > 0):
                raise ValueError(
                    "The limit function must give a ratio above 0, but it gave "
                    f"{found:.4g} for {ratio:.4g}."
                )
            return found

        if abs(ask(1.0) - 1) > 0.001:
            raise ValueError(
                "The limit function must leave a ratio of 1 as it is, because that is no "
                f"correction, but it gave {ask(1.0):.4g}. It takes corrected / first prediction, "
                "so 1.2 is 20% above, as in lambda r: min(max(r, 0.9), 1.1)."
            )
        name = getattr(function, "__name__", type(function).__name__)
        return cls(tuple(map(ask, _ratios())), "a function" if name == "<lambda>" else name)

    def __call__(self, ratio: np.ndarray) -> np.ndarray:
        return np.interp(ratio, _ratios(), self.values)

    def __str__(self) -> str:
        """For records and cache keys, so it has to differ whenever the values do."""
        shown = ", ".join(f"{r:g} to {self(np.array(r)):.3g}" for r in _SHOWN)
        return f"{self.name} that takes {shown} [{fingerprint(self.values)}]"


@cache
def _ratios() -> np.ndarray:
    steps = np.linspace(-1, 1, _POINTS)
    return np.exp(_WIDEST * np.sinh(_DENSITY * steps) / np.sinh(_DENSITY))


def read_limit(given: Any) -> Ends | Curve | None:
    if given is None or isinstance(given, Curve):
        return given
    if callable(given):
        return Curve.measure(given)
    ends = (-given, given) if is_number(given) else given
    if (
        not isinstance(ends, Sequence)
        or len(ends) != 2
        or not all(map(is_number, ends))
        or not -1 < ends[0] <= 0 <= ends[1]
        or ends[0] == ends[1]
    ):
        raise ValueError(
            "limit must be a share between 0 and 1, such as 0.1 to stay within 10% of the first "
            "model, a pair such as (-0.05, 0.1), or a function of corrected / first prediction, "
            f"not {given!r}."
        )
    return float(ends[0]), float(ends[1])


def to_saved(limit: Ends | Curve | None) -> Any:
    return {"values": limit.values, "name": limit.name} if isinstance(limit, Curve) else limit


def from_saved(saved: Any) -> Ends | Curve | None:
    return Curve(tuple(saved["values"]), saved["name"]) if isinstance(saved, dict) else saved


def hold(
    objective: Objective, expected: np.ndarray, first: np.ndarray, limit: Ends | Curve
) -> np.ndarray:
    """The prediction after the limit. ``first`` is what it is measured from."""
    size = np.abs(first)  # an amount can be negative
    if not isinstance(limit, Curve):
        return np.clip(expected, first + limit[0] * size, first + limit[1] * size)
    # Below 0, which only an amount can reach, a ratio counts as the lowest one
    ratio = 1 + (expected - first) / np.maximum(size, 1e-300)
    held = first + size * (limit(ratio) - 1)
    return np.minimum(held, 1 - 1e-9) if objective.link == "logit" else held


def check_order(limit: Ends | Curve | None, objective: Objective) -> None:
    """Stop if a limit could turn round a feature that every part holds to one direction.

    Along a held feature, both the first prediction and the correction go one way. A plain limit
    keeps that, except for amounts below 0 that may more than double. A function has to pass each of
    these, which are exact because it is straight between the points it was measured at:

    - It never falls, so a larger correction never gives less.
    - For a yes or no, the ratio also depends on how close the first prediction is to 1. So the
      function may not rise by a larger share than the ratio does.
    - When effects add up, the first prediction also sets the size of a step, and can be negative.
      Then the line through each piece must be between 0 and 2 at a ratio of 1.
    """
    if limit is None:
        return
    why = ""
    if not isinstance(limit, Curve):
        if objective.link == "identity" and limit[1] > 1:
            why = "with amounts that can be negative, the upper end of a limit can be at most 1"
    else:
        ratios, values = _ratios(), np.array(limit.values)
        slope = np.append(np.diff(values) / np.diff(ratios), 0.0)  # flat past the last
        if (np.diff(values) < -_ROUNDING * values[1:]).any():
            why = "the limit function gives a lower ratio for some larger corrections"
        elif objective.link == "logit" and (
            np.diff(np.log(values / ratios)) > _ROUNDING
        ).any():  # fmt: skip
            why = "for a yes or no, the limit function may not make any correction larger"
        elif objective.link == "identity":
            at_one = np.append(values + slope * (1 - ratios), values[0])
            if at_one.min() < -_ROUNDING or at_one.max() > 2 + _ROUNDING:
                why = (
                    "with amounts that can be negative, the limit function lets large corrections "
                    "go too far"
                )
    if why:
        raise ValueError(
            f"This limit cannot be used with monotone: {why}, so a held feature could go the other "
            "way. A plain limit such as 0.1 keeps every direction."
        )


def find_shift(excess: Callable[[float], float]) -> float:
    """The shift nearest to 0 at which ``excess`` changes sign, or 0 if it never does.

    A function that ignores large corrections brings the total back as the shift grows, so there can
    be other shifts, far away, that would undo every correction.
    """
    from scipy.optimize import brentq

    start = excess(0.0)
    if start == 0:
        return 0.0
    step, last = 0.01, {-1: 0.0, 1: 0.0}
    while step <= _FURTHEST * 2:
        # A higher shift usually raises the total, so look that way first
        for side in (1, -1) if start < 0 else (-1, 1):
            shift = side * min(step, _FURTHEST)
            if excess(shift) * start <= 0:
                return float(brentq(excess, last[side], shift, xtol=1e-12))
            last[side] = shift
        step *= 2
    return 0.0


def is_number(value: Any) -> bool:
    real = isinstance(value, (int, float)) and not isinstance(value, bool)
    return real and math.isfinite(value)
