"""The parts of a fitted combination: each as a model of its own, and the prediction after each."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from modelling_toolkit.models.combined import THEN, Combination, keep, saved_fits
from modelling_toolkit.models.corrections import separate_pairs
from modelling_toolkit.models.encoding import Encoding, Inputs, encode
from modelling_toolkit.models.engines import find_engine
from modelling_toolkit.models.features import Feature, add_features
from modelling_toolkit.models.spatial import leave_out

if TYPE_CHECKING:
    from modelling_toolkit.models.model import Model


def open_parts(model: Model) -> list[Model]:
    """Each part of a combination as a model. Empty for any other engine."""
    from modelling_toolkit.models.model import Model

    wrapper = find_engine(model.engine)
    if not isinstance(wrapper, Combination):
        return []
    header, states = wrapper.unpack(separate_pairs(model._state)[1])
    meta, link = model.meta, model.objective.link
    _, whole = _without_surface(model, Inputs({}, {}, 0))
    parts = []
    for i, (label, fit) in enumerate(
        zip(wrapper.labels, saved_fits(wrapper, header, states), strict=True)
    ):
        corrects = wrapper.word == THEN and i > 0
        nothing = Inputs(dict.fromkeys(whole.numeric), dict.fromkeys(whole.categorical), 0)
        encoding = keep(fit.columns, nothing, whole)[1]
        terms = model.terms.filter(
            (pl.col("model") == label) | pl.col("model").str.starts_with(f"{label}: ")
        )
        inner = pl.col("model").str.strip_prefix(f"{label}: ")
        terms = terms.with_columns(model=pl.when(pl.col("model") != label).then(inner))
        terms = terms.select(c.name for c in terms if c.null_count() < terms.height)
        own = {
            "engine": fit.part.name, "numeric": encoding.numeric,
            "categorical": encoding.categorical, "info": meta["info"]["parts"][i]["info"],
            "balance": meta["balance"] * (math.exp(fit.level) if link == "log" else 1.0),
            "training_metrics": dict.fromkeys(meta["training_metrics"]),
            "notes": [f"Part of {model.engine}."],
            "monotone": {n: way for n, way in model.monotone.items() if n in encoding.numeric},
            **dict.fromkeys(("spatial", "tails", "distribution", "tuning")),
        }  # fmt: skip
        if corrects:
            own["exposure"] = None  # a correction does not depend on it
            own["notes"] = [f"Part of {model.engine}, as a correction to what comes before it."]
            if link == "log":
                own |= {"scale": 1.0, "balance": math.exp(fit.level)}
        parts.append(Model(f"{model.fingerprint} {i}", {**meta, **own}, terms, fit.fitted.state))
    return parts


def predict_stages(model: Model, frame: pl.DataFrame) -> pl.DataFrame:
    """The rate that each part predicts or, in a chain, the rate after each part."""
    wrapper = find_engine(model.engine)
    if not isinstance(wrapper, Combination):
        raise ValueError(
            f"{model.engine} is one model, so it has no parts. Combine some with 'glm then "
            "xgboost' or 'glm and xgboost'."
        )
    added = [Feature.from_dict(item) for item in model.meta.get("added", [])]
    inputs, _ = encode(add_features(frame, added), model.encoding)
    inputs, encoding = _without_surface(model, inputs)
    state = separate_pairs(model._state)[1]
    stages = wrapper.stages(state, inputs, encoding, model.objective)
    factor = model.meta["scale"] * model.meta["balance"]
    names = wrapper.labels
    if wrapper.word == THEN:
        names = [names[0], *(f"then {name}" for name in names[1:])]
    # An average has one more stage, the average itself, which ``predict`` gives
    return pl.DataFrame({n: s * factor for n, s in zip(names, stages, strict=False)})


def part_shares(model: Model) -> list[float]:
    """How much of the prediction comes from each part: weights, or the size of its effects."""
    sizes = np.array([part["size"] for part in model.meta["info"]["parts"]], dtype=float)
    return (sizes / (sizes.sum() or 1.0)).tolist()


def _without_surface(model: Model, inputs: Inputs) -> tuple[Inputs, Encoding]:
    """What the engine sees: ``+ spatial`` takes the coordinates away."""
    surface = model.meta.get("spatial")
    if not surface:
        return inputs, model.encoding
    if not inputs.numeric:
        inputs = Inputs(dict.fromkeys(model.encoding.numeric), inputs.codes, inputs.n_rows)
    return leave_out(surface["columns"], inputs, model.encoding)
