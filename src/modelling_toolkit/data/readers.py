"""File readers, chosen by extension.

To support another format, write a function that takes ``(path, sheet)`` and returns a polars
frame, then register it with ``@reader(".ext")``. Set ``typed=False`` if the format stores plain
text, so that column types are worked out afterwards. Set ``library`` if another package does the
parsing, so that upgrading it refreshes the cache.
"""

from __future__ import annotations

import io
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from modelling_toolkit.core.checks import did_you_mean

COMPRESSION_SUFFIXES = {".gz", ".zst"}
DELIMITERS = ",;\t|"


@dataclass(frozen=True)
class Reader:
    read: Callable[[Path, str | None], pl.DataFrame]
    typed: bool
    library: str | None = None  # the package that parses the file, if it is not polars


READERS: dict[str, Reader] = {}


def reader(*suffixes: str, typed: bool = True, library: str | None = None):
    """Register a reader for one or more file extensions."""

    def register(function: Callable[[Path, str | None], pl.DataFrame]):
        for suffix in suffixes:
            READERS[suffix] = Reader(function, typed, library)
        return function

    return register


def find_reader(path: Path) -> Reader:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if suffixes and suffixes[-1] in COMPRESSION_SUFFIXES:
        suffixes.pop()
        if not suffixes or suffixes[-1] not in {".csv", ".tsv", ".txt"}:
            raise ValueError(f"Compressed files must be .csv, .tsv or .txt inside: {path.name}")
    suffix = suffixes[-1] if suffixes else ""
    if suffix not in READERS:
        raise ValueError(
            f"No reader for {suffix or 'files without an extension'!r}. "
            f"Supported: {', '.join(sorted(READERS))}."
        )
    return READERS[suffix]


@reader(".csv", ".tsv", ".txt", typed=False)
def read_delimited(path: Path, sheet: str | None) -> pl.DataFrame:
    """Read every column as text. Types are inferred later, from all rows rather than a sample."""
    options = {"infer_schema": False, "encoding": "utf8"}
    try:
        return pl.read_csv(path, separator=_sniff_delimiter(path, "utf8"), **options)
    except (pl.exceptions.ComputeError, UnicodeDecodeError) as error:
        if "utf" not in str(error).lower():
            raise
    # Older Windows and Excel exports are usually cp1252.
    options["encoding"] = "cp1252"
    return pl.read_csv(path, separator=_sniff_delimiter(path, "cp1252"), **options)


def _sniff_delimiter(path: Path, encoding: str) -> str:
    """Pick the delimiter that splits the first lines into the most, consistent, fields."""
    lines = pl.read_csv(
        path, separator="\x01", has_header=False, infer_schema=False, quote_char=None,
        n_rows=50, encoding=encoding, new_columns=["line"], truncate_ragged_lines=True,
    )["line"].drop_nulls().to_list()  # fmt: skip

    def score(delimiter: str) -> tuple[float, int]:
        counts = [_count_outside_quotes(line, delimiter) for line in lines]
        common, frequency = Counter(counts).most_common(1)[0] if counts else (0, 0)
        return (frequency / len(counts), common) if common else (0.0, 0)

    best = max(DELIMITERS, key=score)
    return best if score(best)[1] else ","


def _count_outside_quotes(line: str, delimiter: str) -> int:
    return sum(part.count(delimiter) for part in line.split('"')[::2])


@reader(".parquet", ".pq")
def read_parquet(path: Path, sheet: str | None) -> pl.DataFrame:
    return pl.read_parquet(path)


@reader(".feather", ".arrow", ".ipc")
def read_ipc(path: Path, sheet: str | None) -> pl.DataFrame:
    return pl.read_ipc(io.BytesIO(path.read_bytes()))  # leaves no file open on Windows


@reader(".xlsx", ".xlsm", ".xls", ".xlsb", typed=False, library="fastexcel")
def read_excel(path: Path, sheet: str | None) -> pl.DataFrame:
    import fastexcel

    names = fastexcel.read_excel(path).sheet_names
    if sheet is not None and sheet not in names:
        hint = did_you_mean(sheet, names)
        raise ValueError(f"{path.name} has no sheet {sheet!r}.{hint} Sheets: {', '.join(names)}.")
    return pl.read_excel(path, sheet_name=sheet, infer_schema_length=None)


def sheet_notes(path: Path, sheet: str | None) -> list[str]:
    """Say which sheet was read, if the user did not choose from several."""
    if sheet is not None or find_reader(path).read is not read_excel:
        return []
    import fastexcel

    first, *others = fastexcel.read_excel(path).sheet_names
    if not others:
        return []
    return [
        f"Read the first sheet, {first!r}. For another, pass sheet=. Others: {', '.join(others)}."
    ]


@reader(".json", typed=False)
def read_json(path: Path, sheet: str | None) -> pl.DataFrame:
    return pl.read_json(path, infer_schema_length=None)


@reader(".jsonl", ".ndjson", typed=False)
def read_ndjson(path: Path, sheet: str | None) -> pl.DataFrame:
    return pl.read_ndjson(path, infer_schema_length=None)


@reader(".sas7bdat", ".xpt", ".sav", ".dta", library="pyreadstat")
def read_statistical(path: Path, sheet: str | None) -> pl.DataFrame:
    try:
        import pyreadstat
    except ImportError as error:
        raise ImportError(
            'SAS, SPSS and Stata files need: pip install "modelling-toolkit[legacy]"'
        ) from error
    functions = {
        ".sas7bdat": pyreadstat.read_sas7bdat,
        ".xpt": pyreadstat.read_xport,
        ".sav": pyreadstat.read_sav,
        ".dta": pyreadstat.read_dta,
    }
    columns, _ = functions[path.suffix.lower()](path, output_format="dict")
    return pl.DataFrame(columns, strict=False, nan_to_null=True)
