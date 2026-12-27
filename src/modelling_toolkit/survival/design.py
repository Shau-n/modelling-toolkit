"""Features as columns for the Cox and accelerated models, and their effects as a table.

Numeric features are piecewise-linear curves through the same knots as in the GLM, unless they are
asked for as straight lines. A category has a column for each level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy import sparse
from scipy.stats import norm

from modelling_toolkit.models.encoding import Encoding, Inputs, encode, learn_encoding
from modelling_toolkit.models.interactions import KNOT_QUANTILES, MISSING, place_knots

_LEVEL = 0.95
Z = float(norm.ppf(0.5 + _LEVEL / 2))
STRAIGHT = "each 1 more"  # the level of a feature with a straight line


@dataclass(frozen=True)
class Design:
    """How each feature becomes columns. It is plain JSON apart from ``encoding``."""

    encoding: Encoding
    knots: dict[str, list[float]]
    straight: dict[str, tuple[float, float]]  # the middle and spread of each straight line
    base: dict[str, int]  # the place of the level that the others are compared with
    shares: dict[str, list[float]]  # of time at risk, by level or nearest knot

    @classmethod
    def learn(
        cls, frame: pl.DataFrame, features: list[str], straight: list[str], weight: np.ndarray
    ) -> tuple[Design, Inputs, list[str]]:
        encoding, notes = learn_encoding(frame, features)
        if wrong := [n for n in straight if n in encoding.categorical]:
            raise ValueError(f"{', '.join(wrong)} holds names, so it cannot be a straight line.")
        inputs, _ = encode(frame, encoding)
        knots, lines, base, shares = {}, {}, {}, {}
        for name, values in inputs.numeric.items():
            known = values[~np.isnan(values)]
            if name in straight:
                lines[name] = (float(encoding.numeric[name]["median"]), float(known.std()) or 1.0)
                continue
            knots[name] = place_knots(values, KNOT_QUANTILES)
            nearest = np.abs(values[:, None] - np.array(knots[name])).argmin(axis=1)
            nearest = np.where(np.isnan(values), len(knots[name]), nearest)
            shares[name] = _shares(nearest, weight, len(knots[name]) + 1)
            base[name] = int(np.argmax(shares[name][:-1]))
        for name, codes in inputs.codes.items():
            levels = len(encoding.categorical[name]["levels"])
            shares[name] = _shares(np.where(codes < 0, levels, codes), weight, levels + 1)
            base[name] = int(np.argmax(shares[name][:-1]))
        return cls(encoding, knots, lines, base, shares), inputs, notes

    @property
    def owners(self) -> np.ndarray:
        """The feature that each column belongs to."""
        found = []
        for name, learned in self.encoding.numeric.items():
            found += [name] * (1 if name in self.straight else len(self.knots[name]))
            found += [name] * learned["missing"]
        for name, learned in self.encoding.categorical.items():
            found += [name] * (len(learned["levels"]) + learned["missing"])
        return np.array(found, dtype=object)

    def columns(self, inputs: Inputs) -> sparse.csr_matrix:
        """The columns for each row. Every one is between 0 and 1, or a standardised number."""
        count = inputs.n_rows
        rows, places, values = [], [], []
        size = 0

        def add(row: np.ndarray, place: np.ndarray, value: np.ndarray) -> None:
            rows.append(row), places.append(place + size), values.append(value)

        every = np.arange(count)
        for name, learned in self.encoding.numeric.items():
            given = inputs.numeric[name]
            absent = np.isnan(given)
            filled = np.where(absent, learned["median"], given)
            if name in self.straight:
                middle, spread = self.straight[name]
                add(every, np.zeros(count, int), (filled - middle) / spread)
                size += 1
            else:
                knots = self.knots[name]
                position = np.interp(filled, knots, np.arange(len(knots)))
                lower = np.minimum(position.astype(int), len(knots) - 2)
                add(every, lower, 1 - (position - lower))
                add(every, lower + 1, position - lower)
                size += len(knots)
            if learned["missing"]:
                gaps = np.flatnonzero(absent)
                add(gaps, np.zeros(len(gaps), int), np.ones(len(gaps)))
                size += 1
        for name, learned in self.encoding.categorical.items():
            codes, levels = inputs.codes[name], len(learned["levels"])
            # A level never seen takes the place of missing values, or else the usual level.
            codes = np.where(codes < 0, levels if learned["missing"] else self.base[name], codes)
            add(every, codes, np.ones(count))
            size += levels + learned["missing"]
        shape = (count, size)
        if not rows:
            return sparse.csr_matrix(shape)
        cells = np.concatenate(values), (np.concatenate(rows), np.concatenate(places))
        return sparse.csr_matrix(cells, shape=shape)

    def table(self, effects: np.ndarray, covariance: np.ndarray, ratio: str) -> pl.DataFrame:
        """Each level against the most common one, with a 95% range. ``ratio`` names the ratios."""
        rows, places = [], []
        size, start = len(effects), 0

        def add(name: str, level: str, share: float | None, contrast: np.ndarray, is_base: bool):
            rows.append((name, level, share, is_base))
            places.append(contrast)

        def unit(place: int) -> np.ndarray:
            return np.eye(1, size, place)[0]

        for name, learned in self.encoding.numeric.items():
            if name in self.straight:
                add(name, STRAIGHT, None, unit(start) / self.straight[name][1], False)
                usual = np.zeros(size)
                start += 1
            else:
                knots, shares = self.knots[name], self.shares[name]
                usual = unit(start + self.base[name])
                for i, knot in enumerate(knots):
                    add(name, f"{knot:g}", shares[i], unit(start + i) - usual, i == self.base[name])
                start += len(knots)
            if learned["missing"]:
                middle = np.zeros(size)
                if name not in self.straight:
                    knots = self.knots[name]
                    first = start - len(knots)
                    for i in range(len(knots)):
                        tent = np.interp(learned["median"], knots, np.eye(len(knots))[i])
                        middle[first + i] = tent
                share = None if name in self.straight else self.shares[name][-1]
                add(name, MISSING, share, unit(start) + middle - usual, False)
                start += 1
        for name, learned in self.encoding.categorical.items():
            levels = [*learned["levels"], *([MISSING] if learned["missing"] else [])]
            usual = unit(start + self.base[name])
            for i, level in enumerate(levels):
                add(name, level, self.shares[name][i], unit(start + i) - usual,
                    i == self.base[name])  # fmt: skip
            start += len(levels)
        schema = {"feature": pl.String, "level": pl.String, "time_share": pl.Float64,
                  "is_base": pl.Boolean}  # fmt: skip
        table = pl.DataFrame(rows, schema, orient="row")
        contrasts = np.array(places).reshape(-1, size)
        middle = contrasts @ effects
        error = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", contrasts, covariance, contrasts), 0))
        return table.with_columns(
            pl.Series("coefficient", middle), pl.Series("std_error", error),
            pl.Series(ratio, np.exp(middle)), pl.Series("low", np.exp(middle - Z * error)),
            pl.Series("high", np.exp(middle + Z * error)),
        )  # fmt: skip

    def compare(
        self, frame: pl.DataFrame, effects: np.ndarray, covariance: np.ndarray
    ) -> pl.DataFrame:
        """Each feature in terms that can be set side by side: feature, compares, ratio and range.

        A category has each level against the most common one. A number has its 90th percentile
        against its 10th, so that a scale in dollars does not look weaker than one in thousands.
        """
        rows, contrasts = [], []
        for name in self.encoding.numeric:
            values = frame[name].cast(pl.Float64)
            low, high = ends_of(values)
            if low == high:
                continue
            pair = pl.concat([frame[:1], frame[:1]]).with_columns(pl.Series(name, [low, high]))
            low_row, high_row = self.columns(encode(pair, self.encoding)[0]).toarray()
            rows.append((name, f"{high:.4g} against {low:.4g}", True))
            contrasts.append(high_row - low_row)
        start = sum(owner in self.encoding.numeric for owner in self.owners)
        for name, learned in self.encoding.categorical.items():
            levels = [*learned["levels"], *([MISSING] if learned["missing"] else [])]
            base = self.base[name]
            for i in np.argsort(-np.array(self.shares[name][: len(levels)]), kind="stable"):
                if i != base:
                    rows.append((name, f"{levels[i]} against {levels[base]}", False))
                    contrasts.append(np.eye(1, len(effects), start + i)[0]
                                     - np.eye(1, len(effects), start + base)[0])  # fmt: skip
            start += len(levels)
        table = pl.DataFrame(
            rows,
            {"feature": pl.String, "compares": pl.String, "is_number": pl.Boolean},
            orient="row",
        )
        contrasts = np.array(contrasts).reshape(-1, len(effects))
        middle = contrasts @ effects
        error = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", contrasts, covariance, contrasts), 0))
        return table.with_columns(
            ratio=np.exp(middle), low=np.exp(middle - Z * error), high=np.exp(middle + Z * error)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric": self.encoding.numeric, "categorical": self.encoding.categorical,
            "knots": self.knots, "straight": self.straight, "base": self.base,
            "shares": self.shares,
        }  # fmt: skip

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Design:
        saved = dict(saved)
        encoding = Encoding(saved.pop("numeric"), saved.pop("categorical"))
        saved["straight"] = {name: tuple(pair) for name, pair in saved["straight"].items()}
        return cls(encoding, **saved)


def ends_of(values: pl.Series) -> tuple[float, float]:
    """The 10th and 90th percentiles, or the lowest and highest value if those are the same."""
    known = values.drop_nulls().drop_nans().to_numpy()
    low, high = np.quantile(known, (0.1, 0.9), method="nearest")
    return (float(low), float(high)) if low < high else (float(known.min()), float(known.max()))


def _shares(place: np.ndarray, weight: np.ndarray, size: int) -> list[float]:
    return (np.bincount(place, weight, size) / weight.sum()).tolist()
