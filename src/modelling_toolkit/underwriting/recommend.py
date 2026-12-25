"""RecommendTerms: which cases to refer to an underwriter, why, and the limit to start from.

It never recommends declining a case. A case it does not refer has passed the checks, and nothing
more: a model cannot see what is not in its data.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.data.clean import as_text, tidy_values
from modelling_toolkit.evaluation.bins import equal_bins, range_label
from modelling_toolkit.models.encoding import as_float
from modelling_toolkit.models.fit import FitModel
from modelling_toolkit.models.model import Model
from modelling_toolkit.models.quantiles import QuantileModel
from modelling_toolkit.severity.fit import Severity
from modelling_toolkit.underwriting.familiar import unfamiliar

# Chosen by simulation. See "Design choices" in docs/developing.md.
# Two models disagree if they are this many times apart, or more if over 5% of rows would be.
MAX_GAP = 1.5
MAX_SHARE_APART = 0.05
MIN_ALIKE = 30
MIN_CLAIMS_ABOVE = 10

APART, UNFAMILIAR, COST, LOSS_RATIO, UNKNOWN = (
    "models disagree", "unlike the training data", "expected cost", "loss ratio", "not known",
)  # fmt: skip
_MAX_EXACT_LEVELS = 20
_MOST_COMPARED = 100_000


def RecommendTerms(
    model: Model,
    train: Dataset,
    cases: Dataset | pl.DataFrame | Any,
    *,
    second: str | Model | None = None,
    max_gap: float | str = "auto",
    min_alike: int = MIN_ALIKE,
    max_expected: float | None = None,
    premium: str | None = None,
    max_loss_ratio: float | None = None,
    severity: Severity | None = None,
    limits: Sequence[float] | None = None,
    min_claims_above: int = MIN_CLAIMS_ABOVE,
) -> Recommendations:
    """Say which cases to refer to an underwriter, with reasons, and what limit to offer.

    A case is referred if a second kind of model gives a very different answer, or few training rows
    are like it, or it costs more than you allow. No case is ever recommended for declining.

    Args:
        model: the result of ``FitModel``.
        train: the training set it was fitted on.
        cases: the policies to assess, as a Dataset or a raw frame.
        second: the model to compare with, or the name of an engine to fit on ``train``. The default
            is "xgboost" if ``model`` is a "glm" or "gam", and "gam" if it is anything else.
        max_gap: refer a case if one model expects at least this many times the other. The default
            is 1.5, or the gap that 5% of training rows reach if that is larger.
        min_alike: refer a case if fewer training rows than this are like it in any one feature, or
            fewer than 0.2% of the training rows if that is less.
        max_expected: refer a case if its expected cost is above this.
        premium: the column of ``cases`` with the premium.
        max_loss_ratio: refer a case if its expected cost is above this share of its premium.
        severity: the result of ``FitSeverity``, to recommend a limit. ``model`` must then predict
            the number of claims, and the expected cost is claims times the average claim up to the
            limit.
        limits: the limits you offer. Each case gets the highest that meets ``max_expected`` and
            ``max_loss_ratio``, or the highest of all if you set neither.
        min_claims_above: recommend a limit only if this many claims in the data are above it.
    """
    if isinstance(model, QuantileModel) or isinstance(second, QuantileModel):
        raise ValueError("RecommendTerms needs a model of the average, from FitModel.")
    if model.objective.link == "identity":
        raise ValueError(
            "A gaussian model can predict zero or less, so two of them have no ratio to compare. "
            "Use a tweedie or gamma objective."
        )
    if train.stage in ("test", "holdout"):
        raise ValueError(f"This is the {train.stage} set. Pass the training set.")
    if (model.target, model.exposure) != (train.roles.target, _used_exposure(model, train)):
        raise ValueError("The model was fitted to other data. Pass its own training set.")
    if max_gap != "auto" and (isinstance(max_gap, str) or max_gap <= 1):
        raise ValueError('max_gap must be "auto" or a number above 1, such as 1.5.')
    if (severity is None) != (limits is None):
        raise ValueError("To recommend limits, pass both severity and limits.")
    if max_loss_ratio is not None and premium is None:
        raise ValueError("max_loss_ratio needs premium, the name of a column.")
    counts = model.objective.name in ("poisson", "binary")
    if severity is not None and model.objective.name != "poisson":
        raise ValueError("To recommend limits, the model must predict the number of claims.")
    if severity is None and counts and premium is not None:
        raise ValueError(
            f"The model predicts {model.target}, not a cost to compare with the premium. Pass "
            "severity and limits, or use a model of the cost."
        )

    if isinstance(cases, Dataset):
        cases = cases.frame
    frame = cases if isinstance(cases, pl.DataFrame) else pl.from_pandas(cases)
    if frame.is_empty():
        raise ValueError("There are no cases to assess.")
    if premium is not None and premium not in frame.columns:
        raise ValueError(f"The cases have no {premium!r} column to use as the premium.")

    if second is None:
        second = "xgboost" if model.engine in ("glm", "gam") else "gam"
    if isinstance(second, str):
        name, power = model.objective.name, model.objective.power
        options = {"tweedie_power": power} if name == "tweedie" else {}
        second = FitModel(train, second, objective=name, **options)
    if (second.target, second.objective.link) != (model.target, model.objective.link):
        raise ValueError("Both models must predict the same target, in the same way.")

    reasons = _Reasons(frame.height)
    expected, notes = model.score(frame)
    expected = expected.cast(pl.Float64).to_numpy()
    reasons.add(UNKNOWN, ~np.isfinite(expected), f"{model.exposure} is missing")

    gap = _gap_between(model, second, frame)
    if max_gap == "auto":
        max_gap = _usual_gap(model, second, train)
    apart = _size(gap) >= max_gap
    what = "odds" if model.objective.link == "logit" else "expected"
    texts = [f"{second.engine} says {ratio:.2g} times the {what}" for ratio in gap[apart]]
    reasons.add(APART, apart, texts)
    for rows, texts in unfamiliar(model.encoding, train.frame, frame, min_alike):
        found = np.zeros(frame.height, dtype=bool)
        found[rows] = True
        reasons.add(UNFAMILIAR, found, texts)

    other = second.score(frame)[0].cast(pl.Float64).to_numpy()
    table = {"expected": expected, "second_opinion": other, "gap": gap}
    paid = None
    if premium is not None:
        paid = frame[premium].cast(pl.Float64).fill_null(np.nan).to_numpy()
        reasons.add(UNKNOWN, ~(paid > 0), f"{premium} is missing or not above zero")
        paid = np.where(paid > 0, paid, np.nan)

    cost, at = expected, ""
    if severity is not None:
        offered, note = _backed(severity, limits, min_claims_above)
        notes += note
        most = np.full(frame.height, np.inf if max_expected is None else max_expected)
        if max_loss_ratio is not None:
            most = np.fmin(most, max_loss_ratio * paid)
            most[np.isnan(paid)] = np.nan
        costs = expected[:, None] * offered["mean_payment"].to_numpy()
        fits = (costs <= most[:, None]).sum(axis=1)  # costs rise with the limit
        place = np.maximum(fits - 1, 0)
        cost = costs[np.arange(frame.height), place]
        limit = offered["limit"].to_numpy()[place]
        table["limit"] = np.where(fits > 0, limit, np.nan)
        table["expected_cost"] = cost
        at = " even at the lowest limit"
    if max_expected is not None:
        over = cost > max_expected
        texts = [f"expected {_money(c)} is above {_money(max_expected)}{at}" for c in cost[over]]
        reasons.add(COST, over, texts)
    if paid is not None:
        table["loss_ratio"] = cost / paid
    if max_loss_ratio is not None:
        over = cost > max_loss_ratio * paid
        texts = [f"expected cost is {ratio:.0%} of premium{at}" for ratio in (cost / paid)[over]]
        reasons.add(LOSS_RATIO, over, texts)

    table = pl.DataFrame({"refer": reasons.any, "reasons": reasons.text, **table}, nan_to_null=True)
    result = Recommendations(model, second, max_gap, train, frame, table, reasons.found, notes)
    announce(repr(result))
    return result


class Recommendations:
    """Which cases to refer, and why.

    ``table`` has a row for each case, in order:

    - ``refer`` and ``reasons``. False means that no check failed, not that the risk is good.
    - ``expected`` from the model, ``second_opinion`` from the other, and ``gap``, the second over
      the first. For a yes or no target, ``gap`` compares odds.
    - ``limit`` and the ``expected_cost`` up to it, if you asked for limits. With no limit, that is
      the cost at the lowest one.
    - ``loss_ratio``, if you gave a premium.

    ``max_gap`` is how many times apart the models had to be to disagree.
    """

    def __init__(
        self,
        model: Model,
        second: Model,
        max_gap: float,
        train: Dataset,
        cases: pl.DataFrame,
        table: pl.DataFrame,
        found: dict[str, np.ndarray],
        notes: list[str],
    ) -> None:
        self.model = model
        self.second = second
        self.max_gap = max_gap
        self.table = table
        self.notes = notes
        self._train = train
        self._cases = cases
        self._found = found

    @property
    def summary(self) -> pl.DataFrame:
        """How many cases each check refers, and how many of those no other check does."""
        failed = np.sum(list(self._found.values()), axis=0)
        rows = [
            (kind, int(rows.sum()), float(rows.mean()), int((rows & (failed == 1)).sum()))
            for kind, rows in self._found.items()
            if rows.any()
        ]
        types = {
            "reason": pl.String,
            "cases": pl.Int64,
            "share": pl.Float64,
            "only_reason": pl.Int64,
        }
        return pl.DataFrame(rows, types, orient="row").sort("cases", descending=True)

    def stability(self, *, bins: int = 10, min_cases: int = 30) -> pl.DataFrame:
        """Where the predictions are least reliable, by the values of each feature, worst first.

        ``share_apart`` is the share of cases where the models disagree, and ``share_unfamiliar``
        the share with few training rows like them. ``typical_gap`` is the middle ratio of the
        larger prediction to the smaller. Pass the test set as ``cases`` to map the whole portfolio.
        """
        train, tables = self._train.frame, []
        gap, none = self.table["gap"].to_numpy(), np.zeros(len(self.table), dtype=bool)
        checks = pl.DataFrame({
            "gap": _size(gap),
            "apart": self._found.get(APART, none),
            "unfamiliar": self._found.get(UNFAMILIAR, none),
        })  # fmt: skip
        # Training rows have no checks, but share the bins, so that they can be counted in each.
        rows = pl.concat([checks, checks.clear(train.height)])
        rows = rows.with_columns(is_case=np.arange(rows.height) < checks.height)
        for name in self.model.encoding.features:
            if name not in self._cases.columns or name not in train.columns:
                continue
            number = name in self.model.encoding.numeric
            both = [tidy_values(part.select(name))[name] for part in (self._cases, train)]
            values = pl.concat([as_float(part) if number else as_text(part) for part in both])
            found = (
                rows.with_columns(value=values, bin=_bins(values, number, bins))
                .group_by("bin")
                .agg(
                    pl.struct(low=pl.col("value").min(), high=pl.col("value").max()).alias("ends"),
                    cases=pl.col("is_case").sum(),
                    training_rows=(~pl.col("is_case")).sum(),
                    share_apart=pl.col("apart").mean(),
                    share_unfamiliar=pl.col("unfamiliar").mean(),
                    typical_gap=pl.col("gap").median(),
                )
            )
            labels = [
                range_label(ends) if number else ends["low"] or "(missing)"
                for ends in found["ends"]
            ]
            names = [pl.lit(name).alias("feature"), pl.Series("value", labels, pl.String)]
            tables.append(found.select(*names, pl.exclude("bin", "ends")))
        worst_first = ["share_apart", "typical_gap", "feature", "value"]
        return (
            pl.concat(tables)
            .filter(pl.col("cases") >= min_cases)
            .sort(worst_first, descending=[True, True, False, False])
        )

    def __repr__(self) -> str:
        refer = self.table["refer"]
        lines = [
            f"Recommendations for {len(refer):,} cases: refer {refer.sum():,} "
            f"({refer.mean():.1%}), comparing {self.model.engine} with {self.second.engine}"
        ]
        lines.append(f"  models disagree if one says {self.max_gap:.3g} times the other or more")
        lines += [
            f"  {kind}: {cases:,} ({share:.1%})"
            for kind, cases, share, _ in self.summary.iter_rows()
        ]
        if "limit" in self.table.columns:
            limits = self.table["limit"].drop_nulls().value_counts().sort("limit")
            shown = ", ".join(f"{_money(limit)} for {n:,}" for limit, n in limits.iter_rows())
            lines.append(f"  limits: {shown or 'none'}")
        lines.append("  The rest passed these checks, which is not a decision to accept them.")
        return "\n".join([*lines, *(f"  note: {note}" for note in self.notes)])


class _Reasons:
    """Collects the reasons for each case, and which kinds of reason it has."""

    def __init__(self, cases: int) -> None:
        self.found: dict[str, np.ndarray] = {}
        self._texts: list[list[str]] = [[] for _ in range(cases)]

    def add(self, kind: str, rows: np.ndarray, texts: str | list[str]) -> None:
        self.found[kind] = self.found.get(kind, np.zeros(len(rows), dtype=bool)) | rows
        places = np.flatnonzero(rows)
        texts = [texts] * len(places) if isinstance(texts, str) else texts
        for place, text in zip(places, texts, strict=True):
            self._texts[place].append(text)

    @property
    def any(self) -> np.ndarray:
        return np.any(list(self.found.values()), axis=0)

    @property
    def text(self) -> list[str]:
        return ["; ".join(texts) for texts in self._texts]


def _used_exposure(model: Model, train: Dataset) -> str | None:
    """The exposure a model of this kind would have taken from the training set."""
    return train.roles.exposure if model.objective.per_unit else None


def _gap_between(model: Model, second: Model, frame: pl.DataFrame) -> np.ndarray:
    """The second model's rate per unit of exposure, or odds, over the first's."""
    first, other = (
        m.score(frame, per_unit=True)[0].cast(pl.Float64).to_numpy() for m in (model, second)
    )
    if model.objective.link == "logit":
        first, other = (
            p / (1 - p) for p in (np.clip(x, 1e-9, 1 - 1e-9) for x in (first, other))
        )  # fmt: skip
    return other / first


def _size(gap: np.ndarray) -> np.ndarray:
    """How many times the smaller prediction the larger one is."""
    return np.maximum(gap, 1 / gap)


def _usual_gap(model: Model, second: Model, train: Dataset) -> float:
    """The gap that few training rows reach, so that a case is judged the same in any batch.

    With a lot of data, one kind of model often misses what the other finds. Without this, that
    would refer far too many cases.
    """
    rows = train.frame
    if rows.height > _MOST_COMPARED:
        rows = rows.sample(_MOST_COMPARED, seed=0)
    gap = _size(_gap_between(model, second, rows))
    usual = float(np.nanquantile(gap, 1 - MAX_SHARE_APART))
    return max(MAX_GAP, usual * (1 - 1e-9))  # so that rounding cannot split rows that are equal


def _bins(values: pl.Series, number: bool, bins: int) -> pl.Series:
    if number and values.n_unique() > _MAX_EXACT_LEVELS:
        return equal_bins(values, pl.repeat(1.0, len(values), eager=True), bins)
    return values.rank("dense")


def _backed(
    severity: Severity, limits: Sequence[float], min_claims_above: int
) -> tuple[pl.DataFrame, list[str]]:
    """The limits with enough claims above them, lowest first, and the average claim up to each."""
    if not limits or None in limits or not np.all(np.isfinite(limits)):
        raise ValueError("limits must be amounts, such as [100_000, 1_000_000].")
    offered = severity.factors(sorted({float(limit) for limit in limits}))
    kept = offered.filter(pl.col("claims_above") >= min_claims_above)
    if kept.is_empty():
        raise ValueError(
            f"Fewer than {min_claims_above} claims are above every one of these limits, so the "
            "data says little about their cost. Add a lower limit, or lower min_claims_above."
        )
    left_out = [_money(limit) for limit in offered["limit"][kept.height :]]
    notes = [
        f"Limits left out, because fewer than {min_claims_above} claims in the data are larger: "
        f"{', '.join(left_out)}."
    ]
    return kept, notes if left_out else []


def _money(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"
