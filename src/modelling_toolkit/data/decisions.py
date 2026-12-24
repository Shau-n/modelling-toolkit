"""Decisions about columns, saved in a file that people can read and edit.

Without one, every refresh of the data is judged afresh, so a column near a threshold can quietly
change from a feature to an identifier. With one, only columns that are new are judged.
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from modelling_toolkit.core.dataset import Dataset

ROLES = ("target", "exposure", "time", "group")
USES = ("feature", "keep", "exclude", "undecided")
_HEADER = """\
# What each column is for. Pass this file to LoadData(..., decisions="{name}").
#
# use = "feature"    used in models, and asked about if it predicts the target suspiciously well
#       "keep"       used in models, and settled, so there are no more questions
#       "exclude"    left out of models
#       "undecided"  left out of models, and asked about every time
"""


@dataclass(frozen=True)
class Decisions:
    """Roles, and for each column its use, its type and the reason if it was left out."""

    roles: dict[str, str]
    columns: dict[str, dict[str, str]] = field(default_factory=dict)

    def using(self, *uses: str) -> list[str]:
        return [name for name, item in self.columns.items() if item.get("use") in uses]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_decisions(data: Dataset, path: str | Path) -> Path:
    from modelling_toolkit.data.clean import MISSING_SUFFIX

    path = Path(path)
    roles = data.roles
    schema = data.frame.schema
    lines = [_HEADER.format(name=path.name)]
    lines += [f"{role} = {_quote(name)}" for role in ROLES if (name := getattr(roles, role))]
    lines += ["", "[columns]"]
    for name in data.columns:
        if name.endswith(MISSING_SUFFIX):
            continue  # CleanData adds these
        item = {}
        excluded = roles.excluded.get(name)
        if name in roles.keep:
            item["use"] = "keep"
        elif excluded and excluded.kind == "undecided":
            item["use"] = "undecided"
        elif excluded and excluded.kind != "constant":  # it may vary in the next extract
            item["use"] = "exclude"
        elif name not in (roles.target, roles.exposure, roles.time):
            item["use"] = "feature"
        item["type"] = kind_of(schema[name])
        if item.get("use") in ("exclude", "undecided"):
            item["why"] = excluded.reason
        inside = ", ".join(f"{key} = {_quote(value)}" for key, value in item.items())
        lines.append(f"{_key(name)} = {{ {inside} }}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_decisions(path: str | Path) -> Decisions:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"No decisions file at {path.absolute()}. Write one with data.save_decisions(path)."
        )
    try:
        content = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path} cannot be read: {error}") from error
    columns = content.pop("columns", {})
    if unknown := sorted(set(content) - set(ROLES)):
        raise ValueError(f"{path} has unknown settings: {unknown}. Expected {ROLES} and [columns].")
    given = set(content.values())
    for name, item in columns.items():
        if not isinstance(item, dict):
            raise ValueError(f'{path}: {name} should look like {{ use = "feature" }}.')
        use = item.get("use")
        if use not in USES and not (use is None and name in given):
            problem = f"has the use {use!r}" if use else "has no role and no use"
            raise ValueError(f"{path}: {name} {problem}. Choose a use from {USES}.")
    return Decisions(content, columns)


def describe_differences(saved: Decisions, frame: pl.DataFrame) -> list[str]:
    """Say how the data differs from when the decisions were saved."""
    notes = []
    known = {*saved.columns, *saved.roles.values()}
    if gone := [name for name in saved.columns if name not in frame.columns]:
        notes.append(f"Changed since decisions were saved: no longer in the data: {_list(gone)}.")
    if new := [name for name in frame.columns if name not in known]:
        notes.append(
            f"Changed since decisions were saved: new columns: {_list(new)}. They were judged as "
            "usual. Add them to the file to settle them."
        )
    for name, item in saved.columns.items():
        if (
            name not in frame.columns
            or "type" not in item
            or frame[name].null_count() == len(frame)
        ):
            continue
        if (now := kind_of(frame.schema[name])) != item["type"]:
            notes.append(
                f"Changed since decisions were saved: {name} was {item['type']} and is now {now}."
            )
    return notes


def kind_of(dtype: pl.DataType) -> str:
    if dtype.is_numeric():
        return "number"
    if dtype in (pl.String, pl.Categorical, pl.Enum):
        return "text"
    if dtype == pl.Boolean:
        return "yes/no"
    return "date" if dtype.is_temporal() else "other"


def _list(names: list[str]) -> str:
    return ", ".join(names)


def _key(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else _quote(name)


def _quote(text: str) -> str:
    """A JSON string is also a TOML string, except for one control character."""
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")
