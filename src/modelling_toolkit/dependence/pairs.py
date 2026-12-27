"""Copulas for two columns, each with one main parameter.

A copula takes two shares between 0 and 1, which are where each value stands in its own column. The
functions here are the usual ones: the density, the share of ``v`` below a value given ``u`` (the
"h-function", from Aas and others, 2009), and its inverse for simulation.

Values known only to lie in a range, such as the zeros in half of a column, or a claim cut off at
its limit, arrive as the two ends of that range. The likelihood is then the chance of the range.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, ndtri, stdtr, stdtrit

_EDGE = 1e-10
_LEAST = 1e-300
_NODES, _NODE_WEIGHTS = np.polynomial.legendre.leggauss(24)
_FREEDOM = (2.0, 60.0)  # above this, a Student t is a Gaussian


def _inside(share: np.ndarray) -> np.ndarray:
    return np.clip(share, _EDGE, 1 - _EDGE)


@dataclass(frozen=True)
class Family:
    """``ends`` limits the parameter, on the scale that it is searched on, which ``read`` undoes."""

    ends: tuple[float, float]
    read: Callable[[float], float]
    write: Callable[[float], float]
    log_density: Callable[..., np.ndarray]
    given: Callable[..., np.ndarray]  # the share of v below, given u
    invert: Callable[..., np.ndarray]
    tau: Callable[[float], float]
    low_tail: Callable[..., float] = lambda *_: 0.0
    high_tail: Callable[..., float] = lambda *_: 0.0
    both_signs: bool = False  # whether it can follow columns that move in opposite directions
    freedom: bool = False  # whether it also has degrees of freedom


# --- Gaussian and Student t -----------------------------------------------------------------------


def _gaussian_density(u, v, r):
    x, y = ndtri(u), ndtri(v)
    rest = 1 - r * r
    return -0.5 * np.log(rest) - (r * r * (x * x + y * y) - 2 * r * x * y) / (2 * rest)


def _gaussian_given(u, v, r):
    return ndtr((ndtri(v) - r * ndtri(u)) / np.sqrt(1 - r * r))


def _gaussian_invert(u, share, r):
    return ndtr(ndtri(share) * np.sqrt(1 - r * r) + r * ndtri(u))


def _t_density(u, v, r, freedom):
    from scipy.special import gammaln

    x, y = stdtrit(freedom, u), stdtrit(freedom, v)
    rest = 1 - r * r
    whole = gammaln((freedom + 2) / 2) + gammaln(freedom / 2) - 2 * gammaln((freedom + 1) / 2)
    joint = (freedom + 2) / 2 * np.log1p((x * x + y * y - 2 * r * x * y) / (freedom * rest))
    alone = (freedom + 1) / 2 * (np.log1p(x * x / freedom) + np.log1p(y * y / freedom))
    return whole - 0.5 * np.log(rest) - joint + alone


def _t_scale(x, r, freedom):
    return np.sqrt((freedom + x * x) * (1 - r * r) / (freedom + 1))


def _t_given(u, v, r, freedom):
    x = stdtrit(freedom, u)
    return stdtr(freedom + 1, (stdtrit(freedom, v) - r * x) / _t_scale(x, r, freedom))


def _t_invert(u, share, r, freedom):
    x = stdtrit(freedom, u)
    return stdtr(freedom, stdtrit(freedom + 1, share) * _t_scale(x, r, freedom) + r * x)


def _t_tail(r, freedom):
    return float(2 * stdtr(freedom + 1, -np.sqrt((freedom + 1) * (1 - r) / (1 + r))))


# --- Clayton, Gumbel and Frank --------------------------------------------------------------------


def _clayton_sum(u, v, a):
    """log(u^-a + v^-a - 1), without the powers, which overflow."""
    x, y = -a * np.log(u), -a * np.log(v)
    top = np.maximum(x, y)
    return top + np.log(np.maximum(np.exp(x - top) + np.exp(y - top) - np.exp(-top), _LEAST))


def _clayton_density(u, v, a):
    return np.log1p(a) - (a + 1) * (np.log(u) + np.log(v)) - (2 + 1 / a) * _clayton_sum(u, v, a)


def _clayton_given(u, v, a):
    return np.exp(-(a + 1) * np.log(u) - (1 + 1 / a) * _clayton_sum(u, v, a))


def _clayton_invert(u, share, a):
    # v^-a = 1 + u^-a (share^(-a / (1 + a)) - 1)
    power = -a / (1 + a) * np.log(share)
    grown = np.log(np.expm1(np.maximum(power, 1e-300))) - a * np.log(u)
    return np.exp(-np.logaddexp(0, grown) / a)


def _gumbel_parts(u, v, a):
    x, y = -np.log(u), -np.log(v)
    top = np.maximum(x, y)
    whole = top * ((x / top) ** a + (y / top) ** a) ** (1 / a)
    return x, y, whole


def _gumbel_density(u, v, a):
    x, y, whole = _gumbel_parts(u, v, a)
    return (
        -whole + x + y + (a - 1) * (np.log(x) + np.log(y)) + (1 - 2 * a) * np.log(whole)
        + np.log(whole + a - 1)
    )  # fmt: skip


def _gumbel_given(u, v, a):
    x, _, whole = _gumbel_parts(u, v, a)
    return np.exp(-whole + x + (a - 1) * (np.log(x) - np.log(whole)))


def _frank_density(u, v, a):
    # Written so that neither sign of a can overflow
    p, q, r = -np.expm1(-a * u), -np.expm1(-a * v), -np.expm1(-a)
    return np.log(a * r) - a * (u + v) - 2 * np.log(np.abs(r - p * q))


def _frank_given(u, v, a):
    p, q, r = np.expm1(-a * u), np.expm1(-a * v), np.expm1(-a)
    return q * (p + 1) / (r + p * q)


def _frank_invert(u, share, a):
    p, r = np.expm1(-a * u), np.expm1(-a)
    return -np.log1p(share * r / (1 + p * (1 - share))) / a


def _frank_tau(a):
    if abs(a) < 1e-4:
        return a / 9
    debye = quad(lambda t: t / np.expm1(t) if t else 1.0, 0, abs(a))[0] / abs(a)
    return float(np.sign(a) * (1 - 4 / abs(a) * (1 - debye)))


def _by_halving(given: Callable) -> Callable:
    """The inverse of ``given``, for a copula that has no formula for it."""

    def invert(u, share, *parameters):
        low, high = np.full_like(u, _EDGE), np.full_like(u, 1 - _EDGE)
        for _ in range(40):
            middle = (low + high) / 2
            below = given(u, middle, *parameters) < share
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        return (low + high) / 2

    return invert


_ROUND = (np.tanh, np.arctanh)
_ABOVE_0 = (np.exp, np.log)

FAMILIES: dict[str, Family] = {
    "gaussian": Family(
        (-3.8, 3.8), *_ROUND, _gaussian_density, _gaussian_given, _gaussian_invert,
        lambda r: float(2 / np.pi * np.arcsin(r)), both_signs=True,
    ),
    "student t": Family(
        (-3.8, 3.8), *_ROUND, _t_density, _t_given, _t_invert,
        lambda r: float(2 / np.pi * np.arcsin(r)), _t_tail, _t_tail, both_signs=True, freedom=True,
    ),
    "frank": Family(
        (-35, 35), float, float, _frank_density, _frank_given, _frank_invert, _frank_tau,
        both_signs=True,
    ),
    "clayton": Family(
        (-7, 3.3), *_ABOVE_0, _clayton_density, _clayton_given, _clayton_invert,
        lambda a: a / (a + 2), low_tail=lambda a: float(2 ** (-1 / a)),
    ),
    "gumbel": Family(
        (-7, 3), lambda x: 1 + np.exp(x), lambda a: np.log(max(a - 1, 1e-3)), _gumbel_density,
        _gumbel_given, _by_halving(_gumbel_given), lambda a: 1 - 1 / a,
        high_tail=lambda a: float(2 - 2 ** (1 / a)),
    ),
}  # fmt: skip
TURNED = "turned "  # a copula with small and large swapped, such as one for large claims
# What can be asked for, and what each one is for
SUITS = {
    "gaussian": "The same at both ends, and the largest values are unrelated",
    "student t": "The largest move together, and so do the smallest",
    "frank": "Mostly the middle moves together",
    "clayton": "The smallest move together, and the largest do not",
    "turned clayton": "The largest move together, and the smallest do not",
    "gumbel": "The largest move together more than the smallest",
    "turned gumbel": "The smallest move together more than the largest",
}




def written(family: str) -> str:
    """The name of a family for a sentence, such as "turned Gumbel"."""
    if family in ("independent", "vine"):
        return family
    turned = TURNED if family.startswith(TURNED) else ""
    name = family.removeprefix(TURNED)
    return f"{turned}{name[0].upper()}{name[1:]}"


# --- One pair -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Seen:
    """Where each row's value stands in its column. ``low`` equals ``high`` if it is known."""

    low: np.ndarray
    high: np.ndarray

    @property
    def is_range(self) -> np.ndarray:
        return self.high - self.low > 1e-12

    @property
    def middle(self) -> np.ndarray:
        return (self.low + self.high) / 2

    def take(self, rows: np.ndarray) -> Seen:
        return Seen(self.low[rows], self.high[rows])


@dataclass(frozen=True)
class Pair:
    """A copula for two columns. ``falling`` means that one is large when the other is small."""

    family: str = "independent"
    parameters: tuple[float, ...] = field(default=())
    falling: bool = False

    @property
    def _base(self) -> Family:
        return FAMILIES[self.family.removeprefix(TURNED)]

    @property
    def _turned(self) -> bool:
        return self.family.startswith(TURNED)

    @property
    def count(self) -> int:
        """How many parameters were fitted."""
        return len(self.parameters)

    def log_density(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        if self.family == "independent":
            return np.zeros(np.broadcast(u, v).shape)
        u, v = self._turn(_inside(u), _inside(v))
        return self._base.log_density(u, v, *self.parameters)

    def second_given_first(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """The share of the second column that is below ``v``, for rows at ``u`` in the first."""
        if self.family == "independent":
            return v
        ends = np.where(v <= _EDGE, 0.0, np.where(v >= 1 - _EDGE, 1.0, np.nan))
        first, second = self._turn(_inside(u), _inside(v))
        found = np.clip(self._base.given(first, second, *self.parameters), 0, 1)
        found = 1 - found if self._turned != self.falling else found
        return np.where(np.isnan(ends), found, ends)

    def first_given_second(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        # Every family is the same with its columns swapped, once ``falling`` turns the same one.
        if not self.falling:
            return self.second_given_first(v, u)
        ends = np.where(u <= _EDGE, 0.0, np.where(u >= 1 - _EDGE, 1.0, np.nan))
        first, second = self._turn(_inside(u), _inside(v))
        found = np.clip(self._base.given(second, first, *self.parameters), 0, 1)
        return np.where(np.isnan(ends), 1 - found if self._turned else found, ends)

    def invert(self, u: np.ndarray, share: np.ndarray) -> np.ndarray:
        """Where the second column stands, given the first and what ``second_given_first`` found."""
        if self.family == "independent":
            return share
        u, share = _inside(u), _inside(share)
        swapped = self._turned != self.falling
        first = 1 - u if self._turned else u
        found = self._base.invert(first, 1 - share if swapped else share, *self.parameters)
        return _inside(1 - found if swapped else found)

    def _turn(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = 1 - v if self.falling else v
        return (1 - u, 1 - v) if self._turned else (u, v)

    # --- With ranges ---

    def log_likelihood(self, first: Seen, second: Seen) -> np.ndarray:
        """Each row's density, relative to what independent columns would give."""
        if self.family == "independent":
            return np.zeros(len(first.low))
        found = np.empty(len(first.low))
        a, b = first.is_range, second.is_range
        for rows, chance in (
            (~a & ~b, None), (~a & b, self._strip), (a & ~b, self._strip_first), (a & b, self._box),
        ):  # fmt: skip
            if not rows.any():
                continue
            one, two = first.take(rows), second.take(rows)
            if chance is None:
                found[rows] = self.log_density(one.low, two.low)
            else:
                found[rows] = np.log(np.maximum(chance(one, two), _LEAST))
        return found

    def _strip(self, first: Seen, second: Seen) -> np.ndarray:
        """The first is known, and the second is in a range."""
        above = self.second_given_first(first.low, second.high)
        below = self.second_given_first(first.low, second.low)
        return (above - below) / (second.high - second.low)

    def _strip_first(self, first: Seen, second: Seen) -> np.ndarray:
        above = self.first_given_second(first.high, second.low)
        below = self.first_given_second(first.low, second.low)
        return (above - below) / (first.high - first.low)

    def _box(self, first: Seen, second: Seen) -> np.ndarray:
        """Both are in ranges. Rows often share a box, such as "no claim of either kind"."""
        boxes = np.column_stack([first.low, first.high, second.low, second.high])
        each, place = np.unique(boxes, axis=0, return_inverse=True)
        a, b, c, d = each.T[:, :, None]
        # Nodes crowd towards both ends, where a copula can be steep.
        steps = (np.sin(np.pi / 2 * _NODES) + 1) / 2
        weights = _NODE_WEIGHTS * np.pi / 4 * np.cos(np.pi / 2 * _NODES)
        at = a + (b - a) * steps
        inside = self.second_given_first(at, np.broadcast_to(d, at.shape))
        inside = inside - self.second_given_first(at, np.broadcast_to(c, at.shape))
        return ((inside @ weights) / (d - c)[:, 0])[place.ravel()]

    def given_first(self, first: Seen, second: Seen) -> Seen:
        """The second column's place among rows like this one in the first."""
        return _condition(self.second_given_first, self._mean_given, first, second)

    def given_second(self, first: Seen, second: Seen) -> Seen:
        def swapped(b: np.ndarray, a: np.ndarray) -> np.ndarray:
            return self.first_given_second(a, b)

        return _condition(swapped, self._mean_given, second, first, swapped)

    def _mean_given(self, given: Seen, at: np.ndarray, function: Callable) -> np.ndarray:
        """The average of ``function`` over the range that the known column is in."""
        steps = (np.sin(np.pi / 2 * _NODES) + 1) / 2
        weights = _NODE_WEIGHTS * np.pi / 4 * np.cos(np.pi / 2 * _NODES)
        keys = np.column_stack([given.low, given.high, at])
        each, place = np.unique(keys, axis=0, return_inverse=True)
        low, high, target = each.T[:, :, None]
        places = low + (high - low) * steps
        return (function(places, np.broadcast_to(target, places.shape)) @ weights)[place.ravel()]

    # --- What it says ---

    @property
    def tau(self) -> float:
        """Kendall's tau: the chance that two rows agree on which is larger, less the chance not."""
        if self.family == "independent":
            return 0.0
        tau = self._base.tau(self.parameters[0])
        return -tau if self.falling else float(tau)

    @property
    def tails(self) -> tuple[float, float]:
        """How often one is extreme when the other is, at the limit: for small, then for large.

        For ``falling``, they are for a small first with a large second, then the opposite.
        """
        if self.family == "independent":
            return 0.0, 0.0
        base = self._base
        low, high = base.low_tail(*self.parameters), base.high_tail(*self.parameters)
        return (high, low) if self._turned else (low, high)

    def moved(self, change: np.ndarray) -> Pair:
        """The same family with its parameters moved, on the scale they are searched on."""
        if self.family == "independent":
            return self
        first = np.clip(self._base.write(self.parameters[0]) + change[0], *self._base.ends)
        parameters = [float(self._base.read(first))]
        if self._base.freedom and len(self.parameters) > 1:
            parameters.append(float(np.clip(self.parameters[1] * np.exp(change[1]), *_FREEDOM)))
        return Pair(self.family, tuple(parameters), self.falling)

    def place(self) -> np.ndarray:
        """The parameters on the scale they are searched on, with room for two."""
        if self.family == "independent":
            return np.zeros(2)
        freedom = np.log(self.parameters[1]) if len(self.parameters) > 1 else 0.0
        return np.array([self._base.write(self.parameters[0]), freedom])


def _condition(point: Callable, average: Callable, given: Seen, other: Seen, function=None) -> Seen:
    function = function or point
    known = ~given.is_range
    ends = []
    for at in (other.low, other.high):
        found = np.empty(len(at))
        found[known] = point(given.low[known], at[known])
        if not known.all():
            found[~known] = average(given.take(~known), at[~known], function)
        ends.append(found)
    return Seen(np.minimum(*ends), np.maximum(*ends))


def fit_pair(
    first: Seen, second: Seen, family: str, *, falling: bool, freedom: float | None = None,
    near: Pair | None = None,
) -> tuple[Pair, float]:  # fmt: skip
    """The best pair in a family, and its log likelihood.

    ``freedom`` fixes the degrees of freedom of a Student t. ``near`` starts from an earlier fit,
    which is quicker.
    """
    base = FAMILIES[family.removeprefix(TURNED)]
    falling = falling and not base.both_signs

    def score(place: float, more: tuple[float, ...]) -> float:
        pair = Pair(family, (float(base.read(place)), *more), falling)
        with np.errstate(all="ignore"):
            total = float(pair.log_likelihood(first, second).sum())
        return -total if np.isfinite(total) else 1e300

    def best(more: tuple[float, ...] = ()) -> tuple[float, float]:
        low, high = base.ends
        if near is not None:
            middle = near.place()[0]
            low, high = max(low, middle - 0.7), min(high, middle + 0.7)
        found = minimize_scalar(
            score, bounds=(low, high), args=(more,), method="bounded", options={"xatol": 1e-3}
        )
        return float(found.x), float(found.fun)

    if not base.freedom:
        place, loss = best()
        return Pair(family, (float(base.read(place)),), falling), -loss
    if freedom is None:
        ends = np.log(_FREEDOM)
        if near is not None:
            middle = near.place()[1]
            ends = max(ends[0], middle - 1), min(ends[1], middle + 1)
        found = minimize_scalar(
            lambda x: best((float(np.exp(x)),))[1], bounds=ends, method="bounded",
            options={"xatol": 0.05},
        )  # fmt: skip
        freedom = float(np.exp(found.x))
    place, loss = best((freedom,))
    return Pair(family, (float(base.read(place)), freedom), falling), -loss
