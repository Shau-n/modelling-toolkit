"""The tests that ``pytest --since`` chooses for a change."""

import subprocess

import pytest

import affected
from affected import ROOT, SOURCE, affected_tests, changed_files


def names(*changed: str) -> set[str]:
    chosen = affected_tests(changed)
    assert chosen is not None, "every test was chosen"
    return {path.stem.removeprefix("test_") for path in chosen}


@pytest.mark.parametrize(
    ("changed", "runs", "skips"),
    [
        ("reserving/plot.py", {"reserving", "reconcile", "charts"}, {"models", "forecast"}),
        ("causal/graph.py", {"causes", "change", "charts"}, {"models", "reserving", "load"}),
        ("evaluation/compare.py", {"compare", "workflow"}, {"models", "evaluation", "severity"}),
        # Every engine is loaded by the folder's __init__.py, which names none of them
        ("models/engines/xgb.py", {"models", "compare", "speed"}, {"reserving", "load"}),
        # Used by a program that this test keeps in a string
        ("data/split.py", {"cache_concurrency", "clean_and_split"}, {"reserving", "forecast"}),
        ("charts/page.css", {"charts"}, set()),
    ],
)
def test_code_runs_the_tests_that_use_it(changed, runs, skips):
    chosen = names(f"src/modelling_toolkit/{changed}")
    assert runs <= chosen
    assert not skips & chosen


def test_a_change_to_the_shared_core_runs_nearly_everything():
    chosen = names("src/modelling_toolkit/core/cache.py")
    assert {"models", "load", "charts", "reserving", "forecast", "severity"} <= chosen


def test_guides_run_only_the_quick_tests_that_read_them():
    chosen = names(
        "docs/models.md", "docs/images/reserves.png", "README.md", "examples/reserves.py"
    )
    assert {"show", "private_engines", "examples"} <= chosen
    assert not {"models", "charts", "features", "interactions"} & chosen
    assert names("audit/README.md") == {"audit"}
    assert names(".gitignore") == set()


def test_files_that_tests_compare_with():
    charts = names("tests/images/lift.png")
    assert "charts" in charts and not {"models", "reserving", "evaluation"} & charts
    assert names("tests/saved_models/glm.model") == {"systems"}
    assert names("tests/reference_models.json") == {"reference_models"}
    assert names("tests/test_gam.py") == {"gam"}
    assert {"provision", "reconcile"} <= names("tests/test_reserving.py")


@pytest.mark.parametrize(
    "changed",
    [
        "uv.lock", "pyproject.toml", ".github/workflows/checks.yml", "tests/conftest.py",
        "tests/affected.py", "tests/unheard_of.json", "src/modelling_toolkit/__init__.py",
        "src/modelling_toolkit/models/deleted.py", "new_folder/new.txt",
    ],
)  # fmt: skip
def test_anything_that_cannot_be_placed_runs_everything(changed):
    assert affected_tests([changed, "docs/models.md"]) is None


def test_finds_changes_whether_committed_or_not(tmp_path, monkeypatch):
    def git(*arguments):
        identity = ["-c", "user.name=a", "-c", "user.email=a@example.com"]
        subprocess.run(["git", *identity, *arguments], cwd=tmp_path, check=True)

    def write(name):
        (tmp_path / name).write_text(name * 20, encoding="utf-8")

    monkeypatch.setattr(affected, "ROOT", tmp_path)
    git("init", "-q", "-b", "main")
    write("moved.py")
    write("edited.py")
    git("add", ".")
    git("commit", "-q", "-m", "start")
    git("checkout", "-q", "-b", "mine")
    git("mv", "moved.py", "new_name.py")
    git("commit", "-q", "-m", "move")
    (tmp_path / "edited.py").write_text("edited", encoding="utf-8")
    write("café.md")
    git("checkout", "-q", "main")
    git("commit", "-q", "--allow-empty", "-m", "someone else's")
    git("checkout", "-q", "mine")
    assert set(changed_files("main")) == {"moved.py", "new_name.py", "edited.py", "café.md"}


def test_every_file_can_be_placed_or_is_known_to_affect_everything():
    """A file in a new kind of place runs every test each time, which someone should notice."""
    found = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, encoding="utf-8", check=True
    ).stdout.splitlines()
    assert SOURCE.is_dir() and found
    everything = [name for name in found if affected_tests([name]) is None]
    assert set(everything) <= {
        ".github/workflows/checks.yml", "pyproject.toml", "uv.lock", "tests/conftest.py",
        "tests/affected.py", "src/modelling_toolkit/__init__.py",
    }, "Say in tests/affected.py which tests these files need"  # fmt: skip
