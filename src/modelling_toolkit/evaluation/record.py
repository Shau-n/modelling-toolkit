"""A model record: what was done, filled in, with headings for what only the user can say."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from modelling_toolkit.data.roles import find_protected

if TYPE_CHECKING:
    from modelling_toolkit.evaluation.evaluate import Evaluation

_MOST_LEVELS = 20
_TODO = "*To complete:*"


def write_record(evaluation: Evaluation, path: Path) -> Path:
    if path.exists():
        raise FileExistsError(
            f"{path} already exists, and may hold what you wrote. Choose another name."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(describe_model(evaluation), encoding="utf-8")
    return path


def describe_model(evaluation: Evaluation) -> str:
    model = evaluation.model
    meta = model.meta
    fit: dict[str, Any] = meta.get("record") or {}
    unknown = "not recorded, because the model was fitted by an earlier version"
    parts = [
        f"# Model record: {model.target}, {model.engine}",
        "Written by modelling-toolkit, which is experimental. It records what was run. It does not "
        "show that the model is right, or that it meets any standard.",
        "## Purpose",
        f"{_TODO} the decision this supports, who will use it, and what it must not be used for.",
        "## Data",
        *_bullets({
            "Fitted on": f"{fit.get('data', unknown)}, {meta['n_rows']:,} rows",
            "Fingerprint": fit.get("data_fingerprint", unknown),
            "Target": model.target,
            "Exposure": model.exposure or "none",
        }),
        "Left out:" if fit.get("excluded") else "Nothing was left out.",
        *_bullets(fit.get("excluded", {})),
        *_listed("What the toolkit noted:", fit.get("data_notes", [])),
        f"{_TODO} where the data came from, how it was reconciled, and any known gaps.",
        "## Model",
        *_bullets({
            "Engine": model.engine,
            "Distribution": model.objective.name,
            "Features": ", ".join(model.features) or "none",
            "Settings you chose": json.dumps(fit["params"]) if fit.get("params") else "none",
            "Settings found by tuning": json.dumps(model.tuned) if model.tuned else "none",
            "Seed": fit.get("seed", unknown),
            "Fitted": f"{fit.get('fitted_at', unknown)}, on {meta.get('system', 'unknown')}",
            "Versions": ", ".join(f"{k} {v}" for k, v in fit.get("versions", {}).items())
            or unknown,
            "Fingerprint": model.fingerprint,
        }),
        *_listed("What the toolkit noted:", meta["notes"]),
        f"{_TODO} why this model was chosen, and what else was tried.",
        "## Results",
        f"On {evaluation.name}, {evaluation.frame.height:,} rows:",
        *_bullets({k: f"{v:,.4g}" for k, v in evaluation.metrics.items() if v is not None}),
        "From the lowest to the highest prediction, in bins of equal exposure:",
        _table(evaluation.lift()),
        "## Fairness",
        *_describe_groups(evaluation),
        f"{_TODO} the evidence for using any protected attribute, or anything that stands in for "
        "one, and who agreed to it.",
        "## Limits and monitoring",
        *_listed("Questions still open:", meta.get("open_decisions", [])),
        f"{_TODO} where the model is weak, how sensitive the decision is to it, what will be "
        "monitored, and when it will be reviewed.",
        "## Review",
        f"{_TODO} who is accountable, who checked it without having built it, what they checked, "
        "and the date.",
        f"Record written {dt.date.today():%d %B %Y}.",
    ]  # fmt: skip
    return _join(parts)


def _describe_groups(evaluation: Evaluation) -> list[str]:
    origin, others = find_protected(evaluation._features)
    names = [*origin, *others]
    if not names:
        return [
            "No column has the name of a protected attribute, so nothing could be compared. Others "
            "may still stand in for one."
        ]
    parts = ["Columns that discrimination law may protect, found by name only:"]
    for name in names:
        used = "used by the model" if name in evaluation.model.features else "not used by the model"
        parts.append(f"**{name}**, {used}:")
        table = evaluation.ae_by(name)
        parts.append(_table(table.head(_MOST_LEVELS)))
        if table.height > _MOST_LEVELS:
            parts.append(f"The first {_MOST_LEVELS} of {table.height:,} levels.")
    return parts


def _bullets(items: dict[str, Any]) -> Iterable[str]:
    return [f"- {name}: {value}" for name, value in items.items()]


def _listed(title: str, notes: list[str]) -> list[str]:
    return [title, *(f"- {note}" for note in notes)] if notes else []


def _table(table: pl.DataFrame) -> str:
    def show(value: Any) -> str:
        text = f"{value:,.4g}" if isinstance(value, float) else str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    rows = [table.columns, ["---"] * table.width, *table.rows()]
    return "\n".join(f"| {' | '.join(show(value) for value in row)} |" for row in rows)


def _join(parts: list[str]) -> str:
    """Blank lines between everything but the items of a list."""
    text = parts[0]
    for before, part in zip(parts, parts[1:], strict=False):
        text += ("\n" if before.startswith("- ") and part.startswith("- ") else "\n\n") + part
    return text + "\n"
