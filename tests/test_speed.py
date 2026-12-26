"""What the toolkit adds to a fit, measured against loading the same data on the same machine.

A share of the library's own time would mislead, because a GLM on this data takes a fraction of a
second. Slower code in a library, or more fits by an engine, does not count.

The limits are loose, so that a busy machine does not fail them. They catch slow row-by-row Python,
not a slowdown of a few per cent.
"""

import time
from collections.abc import Callable
from pkgutil import resolve_name
from typing import Any

import numpy as np
import polars as pl

from engine_examples import EXAMPLES
from modelling_toolkit import CleanData, FitModel, LoadData, SplitData

ROWS = 200_000
REPEATS = 3


def seconds(action: Callable[[], Any], clock: Callable[[], float] = time.perf_counter) -> float:
    start = clock()
    action()
    return clock() - start


def test_toolkit_adds_little_time(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    path = tmp_path / "policies.csv"
    pl.DataFrame(
        {
            "claims": rng.poisson(0.1, ROWS),
            "exposure": rng.uniform(0.1, 1, ROWS),
            "age": rng.integers(18, 90, ROWS),
            "value": rng.normal(size=ROWS),
            "region": rng.choice(list("abcdefgh"), ROWS),
            "make": rng.choice([f"make {i}" for i in range(50)], ROWS),
        }
    ).write_csv(path)

    def prepare(force: bool = False):
        data = LoadData(path, "claims", exposure="exposure", force=force)
        parts = SplitData(CleanData(data, force=force), force=force)
        return [part.frame for part in parts]

    loading = min(seconds(lambda: prepare(force=True)) for _ in range(REPEATS))
    # A reload is so short that waiting for a busy machine can take longer than the work itself. So
    # this counts the processor's time, which leaves out waiting.
    fresh = min(seconds(lambda: prepare(force=True), time.process_time) for _ in range(REPEATS))
    reloading = min(seconds(prepare, time.process_time) for _ in range(REPEATS))
    train = SplitData(CleanData(LoadData(path, "claims", exposure="exposure")))[0]

    in_library = 0.0

    def timed(call):
        def wrapper(*args, **kwargs):
            nonlocal in_library
            start = time.perf_counter()
            try:
                return call(*args, **kwargs)
            finally:
                in_library += time.perf_counter() - start

        return wrapper

    added = {}
    for engine, example in EXAMPLES.items():
        if example.library_calls is None:
            continue
        for call in example.library_calls:
            monkeypatch.setattr(call, timed(resolve_name(call)))
        runs = []
        for _ in range(REPEATS):
            in_library = 0.0
            total = seconds(
                lambda e=engine, p=example.tiny: FitModel(train, e, params=p, force=True)
            )
            assert in_library > 0 or not example.library_calls, f"{engine} calls were not timed"
            runs.append(total - in_library)
        added[engine] = min(runs) / loading

    report = {engine: f"{share:.0%}" for engine, share in added.items()}
    print(f"Loading took {loading:.2f} s. Reloading: {reloading / fresh:.1%}. Added: {report}")
    assert reloading < fresh / 10
    assert max(added.values()) < 1, f"Time added to a fit, as a share of loading: {report}"
