import os
import subprocess
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
import xgboost

from affected import TESTS, affected_tests, changed_files
from modelling_toolkit import settings
from modelling_toolkit.models import pretrained


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_setupnodes():
    """When tests run side by side, give each worker one thread, so that they do not compete."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ.setdefault(name, "1")


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cache_dir", tmp_path / "cache")
    monkeypatch.setattr(settings, "verbose", False)


class StandInNetwork:
    """Takes the place of the pretrained networks, whose weights are too large for tests.

    It has the same interface and learns from the same sample, but with a few boosted trees. Like
    the real one, it returns the classes in an order that depends on the seed.
    """

    def __init__(self, task: str) -> None:
        self.classes = task == "classification"

    def fit(self, x, y, num_estimators, generator) -> None:
        labels = y.categorical.code if self.classes else y.numerical
        if self.classes:
            names = y.categorical.categories[0].tolist()
            labels = np.array(names, dtype=float)[labels.numpy().ravel()]
        settings = {"objective": "binary:logistic"} if self.classes else {}
        data = xgboost.DMatrix(self._columns(x), np.asarray(labels, dtype=float).ravel())
        self.trees = xgboost.train({"max_depth": 3, "eta": 0.1, **settings}, data, 60)
        fitted = self.trees.predict(data)
        self.spread = 0 if self.classes else float(np.std(np.ravel(labels) - fitted))
        self.swapped = bool(torch.randint(2, (1,), generator=generator))

    def _columns(self, table) -> np.ndarray:
        columns = [column.numpy() for column in table.numerical.T]
        if table.categorical.numel():
            for code, names in zip(
                table.categorical.code.T, table.categorical.categories, strict=True
            ):
                names = np.array([*names.tolist(), np.nan], dtype=float)
                columns.append(names[code.numpy()])
        return np.column_stack(columns)

    def predict(self, x) -> SimpleNamespace:
        found = torch.from_numpy(self.trees.predict(xgboost.DMatrix(self._columns(x))))
        steps = NormalDist().inv_cdf
        parts = [found + self.spread * steps(i / 1000) for i in range(1, 1000)]
        names = tuple(f"q{i:03d}" for i in range(1, 1000))
        if self.classes:
            parts, names = [1 - found, found], ("0", "1")
            if self.swapped:
                parts, names = parts[::-1], names[::-1]
        return SimpleNamespace(numerical=torch.stack(parts, -1), numerical_columns=names)


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    """Set REAL_NETWORKS=1 to test kumo and tabicl themselves. See docs/design/engines.md."""
    real = pretrained._network if os.environ.get("REAL_NETWORKS") else None

    def network(engine, task, own):
        # Never tabfm, which is 6.6 GB and needs its licence accepted by a person
        if real and "accept_license" not in engine.own:
            return real(engine, task, own)
        return StandInNetwork(task)

    monkeypatch.setattr(pretrained, "_network", network)
    pretrained._prepare.cache_clear()


@pytest.fixture
def policies() -> pl.DataFrame:
    """Claim frequency data with a key, exposure, gaps, and three leaked columns."""
    rng = np.random.default_rng(1)
    n = 4000
    age = rng.integers(18, 90, n)
    exposure = rng.uniform(0.1, 1, n).round(3)
    claims = rng.poisson(0.15 * exposure * (1 + (age < 25)))
    cost = np.where(claims > 0, rng.lognormal(7, 1.5, n), 0).round(2)
    return pl.DataFrame(
        {
            "IDpol": rng.permutation(n * 3)[:n],
            "ClaimNb": claims,
            "Exposure": exposure,
            "DrivAge": age,
            "Region": rng.choice(["North", "South", "East"], n),
            "Density": np.where(rng.random(n) < 0.1, np.nan, rng.lognormal(5, 1, n)),
            "ClaimCost": cost,
            "ClaimStatus": np.where(claims > 0, "open", "none"),
            "SettledDays": pl.Series(np.where(claims > 0, rng.integers(1, 400, n), -1)).replace(
                -1, None
            ),
            "Country": ["AU"] * n,
        }
    ).with_columns(pl.col("Density").fill_nan(None))


def pytest_addoption(parser):
    parser.addoption(
        "--update-charts", action="store_true", help="approve the charts as they are now drawn"
    )
    parser.addoption(
        "--since", metavar="COMMIT", help="only run test files that changes since then can affect"
    )


CHOSEN = pytest.StashKey[set | None]()


def pytest_configure(config):
    config.addinivalue_line("markers", "layout: calls check_layout. Marked by conftest.py")
    since = config.getoption("--since")
    try:
        config.stash[CHOSEN] = affected_tests(changed_files(since)) if since else None
    except subprocess.CalledProcessError as error:
        raise pytest.UsageError(f"--since {since}: {error.stderr.strip()}") from error


def pytest_ignore_collect(collection_path, config):
    chosen = config.stash[CHOSEN]
    if chosen is not None and collection_path.match("test_*.py") and collection_path not in chosen:
        return True


@pytest.hookimpl(tryfirst=True)  # before pytest applies -m
def pytest_collection_modifyitems(items):
    """Let ``-m "not layout"`` leave out every test of where the words in a chart go."""
    for item in items:
        if "check_layout" in item.function.__code__.co_names:
            item.add_marker("layout")


def pytest_report_header(config):
    if not (since := config.getoption("--since")):
        return None
    chosen, every = config.stash[CHOSEN], list(TESTS.glob("test_*.py"))
    if chosen is None:
        return f"changes since {since} can affect every test file"
    names = ", ".join(sorted(path.stem.removeprefix("test_") for path in chosen))
    return f"changes since {since} can affect {len(chosen)} of {len(every)} test files: {names}"


def pytest_sessionfinish(session, exitstatus):
    """No tests is a pass when the changes can affect none, or none of those that -m asks for."""
    since = session.config.getoption("--since")
    if since and exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED:
        session.exitstatus = pytest.ExitCode.OK
