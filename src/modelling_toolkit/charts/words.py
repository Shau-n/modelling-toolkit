"""Numbers and sentences on charts, and the rule for what a title may claim."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

_UNITS = ((1e9, "bn"), (1e6, "m"), (1e3, "k"))
_SHORTEN_FROM = 1e4  # 1,250 is shown in full, and 12,500 as 12.5k
MISSING = "(missing)"


def number(value: float | None, digits: int = 3) -> str:
    """1,250, 12.5k, 3.4m or 1.2bn. The one number format for every chart."""
    if value is None or not np.isfinite(value):
        return "none" if value is None or np.isnan(value) else "unlimited"
    size = abs(value)
    # Rounding comes first, so that 999,950 is 1m and not 1,000k.
    rounded = float(f"{size:.{digits}g}") if size >= _SHORTEN_FROM else size
    for unit, suffix in _UNITS if size >= _SHORTEN_FROM else ():
        if rounded >= unit:
            return sign(value) + _plain(rounded / unit, digits) + suffix
    return sign(value) + _plain(size, 4 if size >= 1000 else digits)


def percent(value: float, digits: int = 0) -> str:
    return f"{sign(value)}{abs(value):.{digits}%}"


def signed(text: str) -> str:
    """With a plus if it is not negative, such as "+4%"."""
    return text if text.startswith("−") else f"+{text}"


def sign(value: float) -> str:
    return "−" if value < 0 else ""


def _plain(size: float, digits: int) -> str:
    if size == 0:
        return "0"
    places = max(0, digits - 1 - int(np.floor(np.log10(size))))
    text = f"{size:,.{places}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def shorten(name: Any, most: int = 40) -> str:
    """Cut a long name in the middle, because names often differ only at the end."""
    name = str(name)
    if len(name) <= most:
        return name
    end = (most - 1) // 3
    return f"{name[: most - 1 - end].rstrip()}…{name[-end:].lstrip()}"


def listed(names: Sequence[str], most: int = 3) -> str:
    """ "A", "A and B", or "A, B and 4 others"."""
    names = [str(name) for name in names]
    if len(names) > most:
        names = [*names[: most - 1], f"{len(names) - most + 1} others"]
    return " and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else "".join(names)


@dataclass(frozen=True)
class Misses:
    """Which ranges leave out "no difference", and what a title may say about them.

    outside: the positions whose range leaves it out, furthest first.
    clear: those too far out to be chance, after allowing for how many ranges were looked at.
    count: how many ranges there were.
    level: what each range covers, such as 0.95.
    """

    outside: list[int]
    clear: list[int]
    count: int
    level: float

    @property
    def by_chance(self) -> str:
        """The sentence that every chart with several ranges must carry."""
        share = f"1 in {1 / (1 - self.level):.0f}"
        return f"By chance alone, about {share} would fall outside its {self.level:.0%} range"


def find_misses(
    values: Sequence[float],
    low: Sequence[float],
    high: Sequence[float],
    *,
    none: float = 1,
    level: float = 0.95,
) -> Misses:
    """Apply the title rule: a title may only name a miss that is in ``clear``.

    One range in 20 leaves out the true value by chance, so a chart of 20 bands is likely to have
    one. A miss is clear if all of the ranges together would show one that far out less than 5% of
    the time (the Šidák correction, at 1 - ``level``).

    ``none`` is the value that means no difference: 1 for a ratio, 0 for a gap. Ratios are compared
    on a log scale where possible.
    """
    value, below, above = (np.array(v, dtype=float) for v in (values, low, high))
    usable = np.isfinite(value) & np.isfinite(below) & np.isfinite(above) & (above > below)
    z = np.zeros(len(value))
    half = norm.ppf(0.5 + level / 2)
    for i in np.flatnonzero(usable):
        near = below[i] if value[i] > none else above[i]
        ends = np.array([value[i], none, near])
        if none > 0 and (ends > 0).all():
            ends = np.log(ends)
        width = abs(ends[0] - ends[2])
        # A value at the very edge of its range says nothing about how far out it is.
        z[i] = half * abs(ends[0] - ends[1]) / width if width else 0
    out = usable & ((below > none) | (above < none))
    order = [int(i) for i in np.argsort(-z, kind="stable") if out[i]]
    count = int(usable.sum())
    needed = norm.ppf(0.5 + level ** (1 / count) / 2) if count else np.inf
    return Misses(order, [i for i in order if z[i] >= needed], count, level)
