"""What the boosting engines share, so that a comparison is between libraries and not settings.

Each model is an average of several fits. A single fit depends on which rows decide when to stop and
which are sampled for each tree, and averaging removes much of that chance variation.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import polars as pl

from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Engine, Fitted, Task
from modelling_toolkit.models.objectives import Objective

FITS = 5
MAX_TREES = 3000
PATIENCE = 50
MANY_ROWS = 50_000  # from here, trees are not fitted again on all rows. See docs/design/engines.md
_AVERAGED = b"averaged "
_CERTAIN = 1e-6  # probabilities are kept this far from 0 and 1


class Boosting(Engine):
    """Fits a library several times and averages the predictions.

    Each fit has its own seed and, unless the data has dates, its own fifth of the rows for early
    stopping. A library provides ``fit_once`` and ``predict_once``.
    """

    rounds = "n_estimators"  # the setting that fixes the length of training
    quick = {"fits": 1}  # enough to show what the engine misses

    def settings(self) -> set[str] | None:
        library = self.library_settings()
        return None if library is None else {*library, "fits", self.rounds}

    def library_settings(self) -> set[str] | None:
        """The names that the library itself takes. None if it cannot say."""
        return None

    def fit(self, task: Task) -> Fitted:
        params = dict(task.params)
        fits = params.pop("fits", 1 if self.rounds in params else FITS)
        if not isinstance(fits, int) or fits < 1:
            raise ValueError(f"fits must be a whole number of at least 1, not {fits!r}.")
        parts = [
            self.fit_once(
                replace(
                    task, params=params, seed=task.seed + i, averaged=fits > 1,
                    validation=lambda fold=i: task.validation(fold),
                )
            )
            for i in range(fits)
        ]  # fmt: skip
        first = parts[0]
        if fits == 1:
            return first
        info = {**first.info, "fits": fits}
        for name in ("trees", "epochs", "validation_loss"):
            if name in info:
                info[name] = float(np.mean([part.info[name] for part in parts]))
        terms = pl.concat(part.terms for part in parts).group_by("feature", maintain_order=True)
        terms = terms.agg(pl.col("importance").mean()).sort("importance", descending=True)
        return Fitted(join_states([part.state for part in parts]), terms, info)

    def predict(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        parts = [self.predict_once(s, inputs, encoding, objective) for s in separate_states(state)]
        return np.mean(parts, axis=0)

    def fit_once(self, task: Task) -> Fitted:
        """One of the fits to average, as ``Engine.fit`` would do it."""
        raise NotImplementedError

    def predict_once(
        self, state: bytes, inputs: Inputs, encoding: Encoding, objective: Objective
    ) -> np.ndarray:
        """Predictions from one fit, as ``Engine.predict`` would give them."""
        raise NotImplementedError


def missed(task: Task, expected: np.ndarray, can_start: bool = False) -> Task:
    """What one model leaves for another to explain, as a task for any engine.

    For counts and amounts it is actual / expected, and for a gaussian target actual - expected.
    With these weights, the gradients equal those of a model that starts from ``expected``. Giving
    XGBoost a start makes it score every earlier tree again in each round, which is far slower.

    For a yes or no target, there is no such simple form. An engine that ``can_start`` is given
    ``expected`` as its start. Any other gets each yes weighted by 1 - p and each no by p, for an
    expected probability p. If p is right, every group then has as many of each. Otherwise, the odds
    that are left are what p has to be corrected by. The 2 keeps the information in a row the same
    as in the usual fit.
    """
    objective = task.objective
    if objective.link == "identity":
        return replace(task, target=task.target - expected)
    if objective.link == "log":
        weight = task.weight * expected ** (2 - objective.power)
        return replace(task, target=task.target / expected, weight=weight)
    expected = np.clip(expected, _CERTAIN, 1 - _CERTAIN)
    if can_start:
        return replace(task, start=objective.link_of(expected))
    share = np.where(task.target > 0, 1 - expected, expected)
    return replace(task, weight=2 * task.weight * share)


def is_enough(task: Task) -> bool:
    """Whether a fit can stay without the rows that stopped it, and not be repeated on all rows.

    Averaged fits leave out different rows, so together they use all the data. With dates they all
    leave out the latest rows, which matter most. On less data, every row helps and fits are quick.
    """
    return (
        task.averaged
        and len(task.target) >= MANY_ROWS
        and not np.array_equal(task.validation(0), task.validation(1))
    )


def join_states(states: list[bytes]) -> bytes:
    sizes = json.dumps([len(state) for state in states]).encode()
    return _AVERAGED + sizes + b"\n" + b"".join(states)


def separate_states(state: bytes) -> list[bytes]:
    if not state.startswith(_AVERAGED):
        return [state]
    header, body = state.removeprefix(_AVERAGED).split(b"\n", 1)
    ends = np.cumsum(json.loads(header)).tolist()
    return [body[start:end] for start, end in zip([0, *ends], ends, strict=False)]


def smallest_leaf(task: Task) -> float:
    """The least information a leaf may hold, in units of the second derivative of the loss.

    For counts this is about 10 claims, or fewer if there are under 1,000. Otherwise it is 1, the
    libraries' own default.
    """
    if task.objective.name != "poisson":
        return 1.0
    return float(np.clip(np.sum(task.target * task.weight) / 100, 1, 10))


def importance_table(encoding: Encoding, gains: Sequence[float]) -> pl.DataFrame:
    """Share of the total improvement in the loss that comes from each feature."""
    shares = np.asarray(gains, dtype=float) / (sum(gains) or 1.0)
    table = pl.DataFrame({"feature": encoding.features, "importance": shares})
    return table.sort("importance", descending=True)
