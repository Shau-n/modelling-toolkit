"""Public data for the examples, downloaded once to ``audit/data/``, and a folder for charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "examples" / "output"
sys.path.insert(0, str(ROOT))

from audit.public_data import MANIFEST, download, parse_arff  # noqa: E402

BANK_COLUMNS = (
    "age", "job", "marital", "education", "in_default", "balance", "housing_loan", "personal_loan",
    "contact_type", "day", "month", "call_seconds", "contacts_this_campaign",
    "days_since_last_campaign", "contacts_before", "last_outcome", "subscribed",
)  # fmt: skip


def french_motor() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Policies, and individual claims with their cost. Both have ``IDpol``."""
    policies = _read(41214).drop("ClaimNb")  # it includes claims with no recorded cost
    claims = _read(41215)
    return tuple(frame.with_columns(pl.col("IDpol").cast(pl.Int64)) for frame in (policies, claims))


def bank_marketing() -> pl.DataFrame:
    """Phone calls offering a term deposit, in date order, and whether each led to a sale."""
    frame = _read(1461)
    frame = frame.rename(dict(zip(frame.columns, BANK_COLUMNS, strict=True)))
    return frame.with_columns(pl.col("subscribed").replace({"1": "no", "2": "yes"}))


def save_chart(figure, name: str) -> None:
    OUTPUT.mkdir(exist_ok=True)
    figure.savefig(OUTPUT / f"{name}.png", dpi=150)


def _read(number: int) -> pl.DataFrame:
    datasets = json.loads(MANIFEST.read_text(encoding="utf-8"))
    folder = ROOT / "audit" / "data"
    folder.mkdir(exist_ok=True)
    path = download(next(item for item in datasets if item["id"] == number), folder)
    if path is None:
        raise ConnectionError(f"Could not download dataset {number} from www.openml.org.")
    table = parse_arff(path.read_text(encoding="utf-8"))
    frame = pl.DataFrame(table.rows, schema=dict.fromkeys(table.types, pl.String), orient="row")
    numbers = [name for name, kind in table.types.items() if kind == "number"]
    return frame.with_columns(pl.col(numbers).replace("", None).cast(pl.Float64))
