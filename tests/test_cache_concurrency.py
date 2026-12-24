"""The cache when a run is killed part-way, or when several runs share it."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from modelling_toolkit import LoadData, cache_info, settings
from modelling_toolkit.core.settings import CACHE_ENV_VAR
from modelling_toolkit.data import readers

# Runs the whole pipeline in a separate process and prints a digest of each part's values.
PIPELINE = """
import hashlib, json, sys
from modelling_toolkit import CleanData, LoadData, SplitData, settings
settings.verbose = False
parts = SplitData(CleanData(LoadData(sys.argv[1], "ClaimNb")))
print(json.dumps([hashlib.sha256(p.frame.write_csv().encode()).hexdigest() for p in parts]))
"""

# Ends the process abruptly, with no clean-up, at the first call to the named method.
KILLED_AT = """
import os, pathlib, sys
import polars as pl
from modelling_toolkit import LoadData
owner = {{"write_parquet": pl.DataFrame, "replace": pathlib.Path}}["{method}"]
original = getattr(owner, "{method}")
def die(self, *args, **kwargs):
    if "{method}" == "write_parquet":
        original(self, *args, **kwargs)
    elif not self.name.startswith(".partial-"):
        return original(self, *args, **kwargs)
    os._exit(3)
setattr(owner, "{method}", die)
LoadData(sys.argv[1], "ClaimNb")
"""


@pytest.fixture
def csv(tmp_path, policies):
    path = tmp_path / "policies.csv"
    policies.write_csv(path)
    return path


def run_python(code, *args):
    return subprocess.run(
        [sys.executable, "-c", code, *map(str, args)],
        env={**os.environ, CACHE_ENV_VAR: str(settings.cache_dir)},
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize("method", ["write_parquet", "replace"])
def test_killed_run_leaves_nothing_that_can_be_loaded(csv, policies, method):
    killed = run_python(KILLED_AT.format(method=method), csv)
    assert killed.returncode == 3, killed.stderr
    assert "load" not in cache_info()["stage"]
    data = LoadData(csv, "ClaimNb")
    assert data.frame["ClaimNb"].to_list() == policies["ClaimNb"].to_list()
    assert cache_info()["stage"].to_list().count("load") == 1


def test_entry_stored_by_a_faster_run_is_left_in_place(csv, monkeypatch):
    """Replacing it would pull the file away from a process that is about to read it."""
    original = readers.READERS[".csv"]
    stored = []

    def slow_read(path, sheet):
        monkeypatch.setitem(readers.READERS, ".csv", original)
        faster = LoadData(path, "ClaimNb")
        stored.append(settings.cache_dir / "load" / faster.fingerprint / "data.parquet")
        os.utime(stored[0], (1, 1))
        return original.read(path, sheet)

    monkeypatch.setitem(readers.READERS, ".csv", readers.Reader(slow_read, typed=False))
    slower = LoadData(csv, "ClaimNb")
    assert stored[0].stat().st_mtime == 1
    assert slower.frame.equals(LoadData(csv, "ClaimNb").frame)
    LoadData(csv, "ClaimNb", force=True)
    assert stored[0].stat().st_mtime > 1


def test_simultaneous_runs_agree(csv):
    with ThreadPoolExecutor(4) as pool:
        runs = list(pool.map(lambda _: run_python(PIPELINE, csv), range(4)))
    assert [run.stderr for run in runs if run.returncode] == []
    results = [json.loads(run.stdout) for run in runs]
    assert results == [results[0]] * len(runs)
    assert sorted(cache_info()["stage"]) == ["clean", "load", "split"]
    assert json.loads(run_python(PIPELINE, csv).stdout) == results[0]
