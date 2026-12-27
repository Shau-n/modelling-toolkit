"""How a feature's effect in a Cox model moves as time passes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy import sparse

from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.models.encoding import encode
from modelling_toolkit.models.interactions import MISSING
from modelling_toolkit.survival.cox import RiskSets, fit_cox
from modelling_toolkit.survival.design import Z
from modelling_toolkit.survival.hazards import strata_names
from modelling_toolkit.survival.lives import cut_evenly, read_lives

if TYPE_CHECKING:
    from modelling_toolkit.survival.model import SurvivalModel

_LEVELS = 3
_ENDS = (0.1, 0.9)


def effect_over_time(
    model: SurvivalModel, train: Dataset, feature: str, cause: int, periods: int
) -> pl.DataFrame:
    """Refit one feature to the endings of each period in turn, with the other effects as they were.

    The Cox likelihood is a product over endings, so each period can be taken by itself.
    """
    if not 2 <= periods <= 12:
        raise ValueError("periods must be between 2 and 12.")
    lives, frame = read_lives(train, "effect_over_time", model.causes)
    hazard = model.hazards[cause - 1]
    design = hazard.design
    inputs, _ = encode(frame, design.encoding)
    x, own = design.columns(inputs), design.owners == feature
    others = x[:, ~own] @ hazard.effects[0][~own]
    if hazard.frailty is not None:
        known = hazard.score(frame).known
        shape = 1 / hazard.frailty["variance"]
        others = others + np.log((known[0] + shape) / (known[1] + shape))
    labels, columns = _contrasts(design, inputs, feature)
    layers = None
    if hazard.strata is not None:
        names, known_names = hazard.strata
        place = {name: i for i, name in enumerate(known_names)}
        layers = np.array([place[name] for name in strata_names(frame, names)])

    ended = lives.cause == cause
    cuts = cut_evenly(lives.stop[ended], periods)
    edges = np.concatenate([[0.0], cuts, [lives.stop[ended].max()]])
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        inside = ended & (lives.stop > low) & (lives.stop <= high)
        if not inside.any():
            continue
        sets = RiskSets(lives.entry, lives.stop, inside, layers)
        fit = fit_cox(sets, columns, 1.0, others)
        error = np.sqrt(np.maximum(np.diag(fit.covariance), 0))
        for i, label in enumerate(labels):
            effect = fit.effects[i]
            rows.append((float(low), float(high), label, int(inside.sum()), float(np.exp(effect)),
                         float(np.exp(effect - Z * error[i])),
                         float(np.exp(effect + Z * error[i]))))  # fmt: skip
    schema = {"from": pl.Float64, "to": pl.Float64, "compares": pl.String, "ended": pl.Int64,
              **dict.fromkeys(("hazard_ratio", "low", "high"), pl.Float64)}  # fmt: skip
    return pl.DataFrame(rows, schema, orient="row")


def _contrasts(design, inputs, feature: str) -> tuple[list[str], sparse.csr_matrix]:
    if feature in inputs.numeric:
        values = inputs.numeric[feature]
        low, high = np.nanquantile(values, _ENDS)
        if low == high:
            low, high = np.nanmin(values), np.nanmax(values)
        filled = np.where(np.isnan(values), design.encoding.numeric[feature]["median"], values)
        column = (filled - low) / (high - low)
        return [f"{high:g} against {low:g}"], sparse.csr_matrix(column[:, None])
    learned = design.encoding.categorical[feature]
    names = [*learned["levels"], *([MISSING] if learned["missing"] else [])]
    base, shares = design.base[feature], design.shares[feature]
    order = [i for i in np.argsort(-np.array(shares[: len(names)])) if i != base][:_LEVELS]
    codes = np.where(inputs.codes[feature] < 0, len(names) - 1, inputs.codes[feature])
    # Rarer levels keep a column of their own, so that they do not count as the usual one.
    rest = [i for i in range(len(names)) if i != base and i not in order]
    columns = np.column_stack([codes == i for i in [*order, *rest]]).astype(float)
    return [f"{names[i]} against {names[base]}" for i in order], sparse.csr_matrix(columns)
