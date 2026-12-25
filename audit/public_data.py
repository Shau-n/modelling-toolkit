"""Run the toolkit, with no overrides, on public datasets that its builders did not choose.

    uv run python audit/public_data.py                    compare with the approved baseline
    uv run python audit/public_data.py --update-baseline  rewrite the baseline, for review
    uv run python audit/public_data.py --rebuild-manifest look the datasets up on OpenML again

See audit/README.md for what is checked and what to do when it fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import polars as pl

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "datasets.json"
BASELINE = HERE / "baseline.json"
OPENML = "https://www.openml.org"

# Suites chosen by OpenML's curators, plus French motor claims.
SUITES = {353: "regression", 99: "classification"}
FRENCH_MOTOR = (41214, 41215)

MAX_BYTES = 45_000_000
MAX_FIT_ROWS, MAX_FIT_COLUMNS = 12_000, 60  # larger datasets are not fitted, to save time
ENGINES = ("glm", "xgboost")
TOLERANCE = 0.02  # allowed change in deviance explained
# Datasets are audited side by side, one for each processor. If each also used every processor, they
# would compete, and the audit would take four times as long.
ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS")
MAX_UNAVAILABLE = 0.1  # share of downloads that may fail before the run does


# --- Data ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Table:
    """An ARFF file: its header, and its rows as text."""

    types: dict[str, str]  # "number", "date" or "text"
    rows: list[list[str]]


_ATTRIBUTE = re.compile(r"""@attribute\s+('(?:[^'\\]|\\.)*'|"[^"]*"|\S+)\s+(.+)""", re.I)
_KINDS = {"numeric": "number", "real": "number", "integer": "number", "date": "date"}


def parse_arff(text: str) -> Table:
    """Read the dense ARFF that OpenML serves. Raises ValueError for a row that does not fit."""
    lines = iter(text.splitlines())
    types: dict[str, str] = {}
    for line in lines:
        if match := _ATTRIBUTE.match(line.strip()):
            name = re.sub(r"\\(.)", r"\1", match[1].strip("'\""))
            types[name] = _KINDS.get(match[2].split()[0].lower(), "text")
        elif line.strip().lower().startswith("@data"):
            break
    body = [line for line in lines if line.strip() and not line.startswith("%")]
    sample = "".join(body[:200])
    quote = '"' if sample.count('"') > sample.count("'") else "'"
    rows = []
    for row in csv.reader(body, quotechar=quote, escapechar="\\", skipinitialspace=True):
        if len(row) != len(types):
            raise ValueError(f"Row {len(rows) + 1} has {len(row)} values, not {len(types)}.")
        rows.append(["" if value.strip() == "?" else value.strip() for value in row])
    return Table(types, rows)


def download(dataset: dict[str, Any], folder: Path) -> Path | None:
    """Fetch a dataset unless it is already there. Returns None if it is unavailable."""
    path = folder / f"{dataset['id']}.arff"
    if not path.exists():
        try:
            with urllib.request.urlopen(_file_url(dataset["id"]), timeout=90) as response:
                content = response.read()
        except OSError:
            return None
        path.write_bytes(content)
    if hashlib.md5(path.read_bytes()).hexdigest() != dataset["md5"]:
        path.unlink()
        return None
    return path


def _file_url(number: int) -> str:
    return f"{OPENML}/s3/datasets/{number // 10_000:04d}/{number:04d}/dataset_{number}.arff"


# --- Audit of one dataset -----------------------------------------------------------------------


def audit(dataset: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Load, clean, split and fit one dataset with default settings, and record what happened."""
    from modelling_toolkit import CleanData, LoadData, SplitData, settings

    path = download(dataset, folder)
    if path is None:
        return {"status": "unavailable"}
    settings.verbose = False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        settings.cache_dir = Path(scratch) / "cache"
        table = parse_arff(path.read_text(encoding="utf-8", errors="replace"))
        source = Path(scratch) / "data.csv"
        with source.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows([list(table.types), *table.rows])
        try:
            loaded = LoadData(source, dataset["target"])
            clean = CleanData(loaded)
            train, test, _ = SplitData(clean)
            record = _decisions(dataset, table, loaded, train)
            if clean.n_rows <= MAX_FIT_ROWS and len(table.types) <= MAX_FIT_COLUMNS:
                record |= _fits(train, test)
        except Exception as error:
            return {"status": "crashed", "error": f"{type(error).__name__}: {error}"[:300]}
    return {"status": "ok", **record}


def _decisions(dataset: dict[str, Any], table: Table, loaded: Any, train: Any) -> dict[str, Any]:
    roles = train.roles
    marked = {}
    for name in dataset["marked"]:
        if name in roles.excluded:
            marked[name] = "excluded"
        else:
            marked[name] = "warned" if any(name in note for note in train.notes) else "silent"
    schema = loaded.frame.schema
    misread = [
        name
        for position, (name, declared) in enumerate(table.types.items())
        if any(row[position] for row in table.rows) and _is_misread(declared, schema[name])
    ]
    return {
        "exposure": roles.exposure,
        "time": roles.time,
        "group": roles.group,
        "excluded": sorted(roles.excluded),
        "marked": marked,
        "misread": misread,
    }


def _is_misread(declared: str, dtype: pl.DataType) -> bool:
    """Whether the type differs from the file's own header in a way that changes the meaning."""
    if declared == "number":
        return not (dtype.is_numeric() or dtype == pl.Boolean)
    return declared == "text" and dtype.is_temporal()


def _fits(train: Any, test: Any) -> dict[str, Any]:
    from modelling_toolkit import EvaluateModel, FitModel

    scores = {}
    for engine in ENGINES:
        # One thread, so that results repeat exactly.
        params = {"nthread": 1} if engine == "xgboost" else None
        try:
            model = FitModel(train, engine, params=params)
        except ValueError as error:  # the toolkit's way to decline a target it cannot model
            return {"objective": "refused", "reason": str(error)[:200]}
        scores[engine] = round(EvaluateModel(model, test).metrics["deviance_explained"], 4)
    return {"objective": model.objective.name, "scores": scores}


# --- Verdict ------------------------------------------------------------------------------------


def broken_rules(dataset: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """Problems that fail the audit whatever the baseline says."""
    if result["status"] == "crashed":
        return [f"crashed: {result['error']}"]
    objective = result.get("objective")
    if dataset["task"] == "classification" and objective not in (None, "binary", "refused"):
        return [f"classes were modelled as amounts ({objective})"]
    return []


def changes(before: dict[str, Any] | None, after: dict[str, Any]) -> list[str]:
    """Differences from the approved baseline."""
    if before is None:
        return ["not in the baseline"]
    found = []
    for key in sorted((before.keys() | after.keys()) - {"scores", "reason", "error"}):
        if before.get(key) != after.get(key):
            found.append(f"{key}: {before.get(key)} is now {after.get(key)}")
    if before.get("objective") != after.get("objective"):
        return found  # scores under different objectives cannot be compared
    old_scores, new_scores = before.get("scores", {}), after.get("scores", {})
    for engine in sorted(old_scores.keys() | new_scores.keys()):
        old, new = old_scores.get(engine), new_scores.get(engine)
        if old is None or new is None or abs(new - old) > TOLERANCE:
            found.append(f"{engine} deviance explained: {old} is now {new}")
    return found


def verdict(
    manifest: list[dict[str, Any]], results: dict[str, Any], baseline: dict[str, Any]
) -> tuple[bool, str]:
    """Whether the audit passes, and a Markdown report."""
    broken, changed, missing = [], [], []
    for dataset in manifest:
        result = results[str(dataset["id"])]
        label = f"{dataset['name']} ({dataset['id']})"
        if result["status"] == "unavailable":
            missing.append(label)
            continue
        broken += [f"- **{label}** {problem}" for problem in broken_rules(dataset, result)]
        found = changes(baseline.get(str(dataset["id"])), result)
        changed += [f"- **{label}** {change}" for change in found]
    too_many_missing = len(missing) > MAX_UNAVAILABLE * len(manifest)
    passed = not (broken or changed or too_many_missing)

    lines = [f"# Public dataset audit: {'passed' if passed else 'failed'}", "", *_totals(results)]
    if too_many_missing:
        lines += ["", f"Too few datasets could be downloaded to trust this run: {missing}"]
    if broken:
        lines += ["", "## Broken rules", "", *broken]
    if changed:
        lines += ["", "## Changes from the baseline", "", *changed]
    return passed, "\n".join(lines) + "\n"


def _totals(results: dict[str, Any]) -> list[str]:
    loaded = [result for result in results.values() if result["status"] == "ok"]
    statuses = Counter(result["status"] for result in results.values())
    objectives = Counter(result["objective"] for result in loaded if "objective" in result)
    marked = Counter(fate for result in loaded for fate in result["marked"].values())
    scores = [score for result in loaded for score in result.get("scores", {}).values()]
    return [
        "| Measure | Result |",
        "| --- | --- |",
        f"| Datasets | {_tally(statuses)} |",
        f"| Objectives | {_tally(objectives)} |",
        f"| Columns that curators marked as not for modelling | {_tally(marked)} |",
        f"| Columns read as the wrong type | {sum(len(r['misread']) for r in loaded)} |",
        f"| Fits worse than using no factors | {sum(s < 0 for s in scores)} of {len(scores)} |",
    ]


def _tally(counts: Counter[str]) -> str:
    return ", ".join(f"{number} {name}" for name, number in counts.most_common()) or "none"


# --- Manifest -----------------------------------------------------------------------------------


def build_manifest() -> list[dict[str, Any]]:
    """List every dataset in the suites that is available as a dense file of moderate size."""
    tasks = dict.fromkeys(FRENCH_MOTOR, "regression")
    for suite, task in SUITES.items():
        found = _api(f"study/{suite}")["study"]["data"]["data_id"]
        tasks |= {int(number): task for number in found}
    with ThreadPoolExecutor(6) as pool:
        entries = pool.map(lambda item: _describe(*item), sorted(tasks.items()))
    return [entry for entry in entries if entry]


def _describe(number: int, task: str) -> dict[str, Any] | None:
    about = _api(f"data/{number}")["data_set_description"]
    try:
        with urllib.request.urlopen(_file_url(number), timeout=90) as response:
            if int(response.headers.get("Content-Length") or 0) > MAX_BYTES:
                return None
            content = response.read()
        table = parse_arff(content.decode("utf-8", errors="replace"))
    except (OSError, ValueError) as error:
        print(f"Left out {about['name']} ({number}): {error}", file=sys.stderr)
        return None
    target = {41214: "ClaimNb", 41215: "ClaimAmount"}.get(number) or about[
        "default_target_attribute"
    ]
    marked = [*_listed(about.get("ignore_attribute")), *_listed(about.get("row_id_attribute"))]
    return {
        "id": number,
        "name": about["name"],
        "task": task,
        "target": target,
        "licence": about.get("licence"),
        "md5": hashlib.md5(content).hexdigest(),
        "marked": [
            name for name in dict.fromkeys(marked) if name in table.types and name != target
        ],
    }


def _api(path: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{OPENML}/api/v1/json/{path}", timeout=60) as response:
        return json.load(response)


def _listed(value: str | list[str] | None) -> list[str]:
    values = [value] if isinstance(value, str) else value or []
    return [name.strip().strip("'\"") for item in values for name in item.split(",")]


# --- Command line -------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=HERE / "data", help="download folder")
    parser.add_argument("--report", type=Path, help="also write the report to this file")
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--rebuild-manifest", action="store_true")
    options = parser.parse_args()

    if options.rebuild_manifest:
        _save(MANIFEST, build_manifest())
        return 0
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    options.data.mkdir(parents=True, exist_ok=True)
    os.environ.update(dict.fromkeys(ONE_THREAD, "1"))  # the new processes inherit this
    with ProcessPoolExecutor() as pool:
        found = pool.map(partial(audit, folder=options.data), manifest)
        results = {str(d["id"]): r for d, r in zip(manifest, found, strict=True)}
    if options.update_baseline:
        _save(BASELINE, results)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    passed, report = verdict(manifest, results, baseline)
    print(report)
    if options.report:
        options.report.write_text(report, encoding="utf-8")
    return 0 if passed else 1


def _save(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
