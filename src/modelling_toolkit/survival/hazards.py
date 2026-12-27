"""The hazard of one kind of ending for any row and any time, whichever method it came from.

``Stepped`` is a relative risk for each row times a baseline that steps up at each ending. The Cox
model gives one risk to a row, and an engine gives one for each band of time. ``Smooth`` is a curve
that goes on past the data.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import encode
from modelling_toolkit.models.model import Model
from modelling_toolkit.survival.accelerated import cumulative
from modelling_toolkit.survival.design import Design

PASSED = "time_passed"  # the feature that tells an engine how much time has passed
_LARGEST = 50.0


@dataclass(frozen=True)
class Scored:
    """What a hazard needs to know about each row: its risk in each band, and its baseline."""

    risk: np.ndarray  # rows by bands
    stratum: np.ndarray | None
    notes: list[str]
    known: tuple[np.ndarray, np.ndarray] | None = None  # endings and hazard of each row's group


class Steps(NamedTuple):
    """A baseline: the running total of the hazard after each time that something ended.

    ``level`` gives chances, and ``counted`` gives expected numbers. See ``RiskSets.counted``.
    """

    times: np.ndarray
    level: np.ndarray
    counted: np.ndarray

    def at(self, times: np.ndarray | float, counting: bool) -> np.ndarray:
        """The running total at each time."""
        if counting:
            known = np.concatenate([[0.0], self.times]), np.concatenate([[0.0], self.counted])
            return np.interp(times, *known)
        levels = np.concatenate([[0.0], self.level])
        return levels[np.searchsorted(self.times, times, side="right")]


@dataclass(frozen=True)
class Stepped:
    """``steps`` has a baseline for each stratum, and ``cuts`` the times where the risks change."""

    cuts: np.ndarray
    steps: list[Steps]
    design: Design | None = None  # for a Cox model: the features, and their effects in each band
    effects: np.ndarray | None = None
    engine: tuple[dict[str, Any], bytes] | None = None  # for an engine: its metadata and state
    strata: tuple[list[str], list[str]] | None = None  # the columns, and the name of each stratum
    frailty: dict[str, Any] | None = None

    def score(self, frame: pl.DataFrame) -> Scored:
        notes: list[str] = []
        bands = len(self.cuts) + 1
        if self.design is not None:
            inputs, notes = encode(frame, self.design.encoding)
            risk = np.exp(
                np.clip(self.design.columns(inputs) @ self.effects.T, -_LARGEST, _LARGEST)
            )
        elif self.engine is not None:
            meta, state = self.engine
            model = Model("", meta, pl.DataFrame(), state)
            middles = np.repeat(self.middles, frame.height)
            wide = pl.concat([frame] * bands).with_columns(pl.Series(PASSED, middles))
            rates, notes = model.score(wide, per_unit=True)
            risk = np.maximum(rates.to_numpy(), 0).reshape(bands, frame.height).T
        else:
            risk = np.ones((frame.height, bands))
        stratum = known = None
        if self.strata is not None:
            columns, names = self.strata
            found = strata_names(frame, columns)
            place = {name: i for i, name in enumerate(names)}
            stratum = np.array([place.get(name, 0) for name in found])
            if unseen := sum(name not in place for name in found):
                notes.append(
                    f"{unseen:,} rows have {' and '.join(columns)} not seen in training, so the "
                    f"baseline of {names[0]} is used."
                )
        if self.frailty is not None:
            groups = frame[self.frailty["column"]].cast(pl.String).to_list()
            place = self.frailty["groups"]
            nothing = (0.0, 0.0)
            pairs = np.array([place.get(g, nothing) for g in groups]).reshape(-1, 2)
            known = pairs[:, 0], pairs[:, 1]
        return Scored(risk, stratum, notes, known)

    @property
    def middles(self) -> np.ndarray:
        """The time that stands for each band."""
        last = max((s.times[-1] for s in self.steps if len(s.times)), default=1.0)
        edges = np.concatenate([[0.0], self.cuts, [max(last, *self.cuts, 0.0)]])
        return (edges[:-1] + edges[1:]) / 2

    def cumulative(
        self, scored: Scored, times: np.ndarray, *, counting: bool = False
    ) -> np.ndarray:
        """The total hazard from the start to each time. ``times`` is rows by times, or one row.

        ``counting`` is for comparing an expected number of endings with the actual one. It uses
        the level for that, and spreads each step over the time since the one before, so that no
        time is free of risk.
        """
        spread = np.broadcast_to(times, (len(scored.risk), np.shape(times)[-1]))
        total = np.zeros(spread.shape)
        edges = np.concatenate([[0.0], self.cuts, [np.inf]])
        for s, steps in enumerate(self.steps):
            rows = slice(None) if scored.stratum is None else scored.stratum == s
            within = spread[rows]
            for band in range(len(edges) - 1):
                risk = scored.risk[rows, band, None]
                reached = np.clip(within, edges[band], edges[band + 1])
                start = steps.at(edges[band], counting)
                total[rows] += risk * (steps.at(reached, counting) - start)
        if scored.known is not None:
            # What is left after averaging over what the group's risk could be.
            ended, hazard = (v[:, None] for v in scored.known)
            shape = 1 / self.frailty["variance"]
            total = (ended + shape) * np.log1p(total / (hazard + shape))
        return total

    def to_dict(self) -> dict[str, Any]:
        engine = None
        if self.engine is not None:
            engine = [self.engine[0], base64.b64encode(self.engine[1]).decode()]
        return {
            "kind": "stepped", "cuts": self.cuts.tolist(),
            "steps": [[part.tolist() for part in steps] for steps in self.steps],
            "design": self.design and self.design.to_dict(),
            "effects": None if self.effects is None else self.effects.tolist(),
            "engine": engine, "strata": self.strata, "frailty": self.frailty,
        }  # fmt: skip


@dataclass(frozen=True)
class Smooth:
    """An accelerated model. ``effects`` holds the intercept and then each column's."""

    curve: str
    design: Design | None
    effects: np.ndarray
    sigma: float

    def score(self, frame: pl.DataFrame) -> Scored:
        if self.design is None:
            return Scored(np.full((frame.height, 1), self.effects[0]), None, [])
        inputs, notes = encode(frame, self.design.encoding)
        middle = self.effects[0] + self.design.columns(inputs) @ self.effects[1:]
        return Scored(middle[:, None], None, notes)

    def cumulative(
        self, scored: Scored, times: np.ndarray, *, counting: bool = False
    ) -> np.ndarray:
        return cumulative(self.curve, scored.risk, self.sigma, np.asarray(times, dtype=float))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "smooth", "curve": self.curve,
                "design": self.design and self.design.to_dict(),
                "effects": self.effects.tolist(), "sigma": self.sigma}  # fmt: skip


Hazard = Stepped | Smooth


def read_hazard(saved: dict[str, Any]) -> Hazard:
    design = None if saved["design"] is None else Design.from_dict(saved["design"])
    effects = None if saved["effects"] is None else np.array(saved["effects"])
    if saved["kind"] == "smooth":
        return Smooth(saved["curve"], design, effects, saved["sigma"])
    engine = saved["engine"] and (saved["engine"][0], base64.b64decode(saved["engine"][1]))
    steps = [Steps(*(np.array(part) for part in steps)) for steps in saved["steps"]]
    return Stepped(np.array(saved["cuts"]), steps, design, effects, engine,
                   saved["strata"], saved["frailty"])  # fmt: skip


def strata_names(frame: pl.DataFrame, columns: list[str]) -> list[str]:
    """One name for each row's combination of these columns."""
    parts = [pl.col(name).cast(pl.String).fill_null("(missing)") for name in columns]
    return frame.select(pl.concat_str(parts, separator=" · ").alias("name"))["name"].to_list()
