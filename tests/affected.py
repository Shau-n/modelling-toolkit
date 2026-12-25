"""Choose the test files that a change can affect, for ``pytest --since``.

A test file is chosen if it changed, or if anything that it imports did, however far down. A name in
``from modelling_toolkit import FitModel`` is followed to the file that defines it. Any file that
cannot be placed, such as ``pyproject.toml`` or ``conftest.py``, chooses every test.
"""

import ast
import re
import subprocess
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
PACKAGE = "modelling_toolkit"
SOURCE = ROOT / "src" / PACKAGE
# Nothing imports these, but tests check them, and name the folder or file.
GUIDES = {"docs", "examples", "README.md"}
UNTESTED = {".gitignore", ".github/workflows/audit.yml"}
# Code in a string, which a test runs as a separate program or saves as a file.
_IMPORT = re.compile(rf"from ({PACKAGE}[\w.]*) import \(?([\w, ]+)")
_MODULE = re.compile(rf"{PACKAGE}(?:\.\w+)+")


def changed_files(since: str) -> list[str]:
    """Files that differ from where this branch left ``since``, committed or not."""
    start = _git("merge-base", since, "HEAD")[0].strip()
    new = _git("ls-files", "-z", "--others", "--exclude-standard")
    # Without --no-renames, the old name of a file that moved would not be listed.
    return [*_git("diff", "-z", "--name-only", "--no-renames", start), *new]


def _git(*arguments: str) -> list[str]:
    found = subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, encoding="utf-8", check=True
    )
    return [part for part in found.stdout.split("\0") if part]


def affected_tests(changed: Iterable[str]) -> set[Path] | None:
    """The test files that these files can affect, or None for all of them."""
    sources: set[Path] = set()
    named: set[str] = set()
    for name in changed:
        path, top = ROOT / name, name.split("/")[0]
        if name in UNTESTED:
            continue
        if top in GUIDES:
            named.add(top)
        elif top == "audit":
            sources.add(ROOT / "audit" / "public_data.py")
        elif SOURCE in path.parents and path.suffix != ".py":  # a font or a style sheet
            folder = next(p for p in path.parents if (p / "__init__.py").exists())
            sources.update(folder.glob("*.py"))
        elif path == TESTS / "reference_models.json":
            sources.add(path.with_suffix(".py"))
        elif TESTS in path.parent.parents:  # an image or a saved model
            named.add(path.parent.name)
        elif path in _placeable():
            sources.add(path)
        else:
            return None
    if named - GUIDES - {word for file in TESTS.glob("*.py") for word in _words(file)}:
        return None
    return {
        test
        for test in TESTS.glob("test_*.py")
        if any(file in sources or named & _words(file) for file in _reach(test))
    }


@cache
def _placeable() -> set[Path]:
    """Files whose effect is known from what imports them."""
    everywhere = {SOURCE / "__init__.py", TESTS / "conftest.py", Path(__file__).resolve()}
    return {*SOURCE.rglob("*.py"), *TESTS.glob("*.py")} - everywhere


def _reach(file: Path) -> set[Path]:
    """The file, and everything that it imports, directly or not."""
    seen, waiting = {file}, [file]
    while waiting:
        new = _imports(waiting.pop()) - seen
        seen |= new
        waiting += new
    return seen


@cache
def _imports(file: Path) -> set[Path]:
    found = {path for module, name in _imported(file) for path in _files(module, name)}
    if file == SOURCE / "models" / "engines" / "__init__.py":  # it imports every file beside it
        found.update(file.parent.glob("*.py"))
    if TESTS in file.parents and "src" in _words(file):  # it reads the code as text
        found.update(SOURCE.rglob("*.py"))
    return found


def _imported(file: Path) -> Iterator[tuple[str, str | None]]:
    """Each module and the name taken from it, wherever in the file it is imported."""
    for node in ast.walk(_tree(file)):
        if isinstance(node, ast.ImportFrom):
            yield from ((node.module or "", name.name) for name in node.names)
        elif isinstance(node, ast.Import):
            yield from ((name.name, None) for name in node.names)
    for text in _words(file):
        for module, names in _IMPORT.findall(text):
            yield from ((module, name.strip()) for name in names.split(","))
        yield from ((module, None) for module in _MODULE.findall(text))


def _files(module: str, name: str | None) -> Iterable[Path]:
    """The files that an import runs, apart from the package's own ``__init__.py``."""
    top, *parts = module.split(".")
    if top != PACKAGE:
        beside = (folder / f"{module}.py" for folder in (TESTS, ROOT / "audit"))
        return [path for path in beside if path.exists()]
    if not parts and name in _exports():
        parts = _exports()[name].split(".")[1:]
    elif not parts and name is None:
        return SOURCE.rglob("*.py")
    elif name:
        parts = [*parts, name]
    path, files = SOURCE, []
    for part in parts:  # anything after the last file is a name inside it
        path = path / part
        files += [f for f in (path / "__init__.py", path.with_suffix(".py")) if f.exists()]
    return files


@cache
def _exports() -> dict[str, str]:
    """The module that defines each name in ``modelling_toolkit``."""
    nodes = ast.walk(_tree(SOURCE / "__init__.py"))
    imports = (node for node in nodes if isinstance(node, ast.ImportFrom) and node.module)
    return {name.name: node.module for node in imports for name in node.names}


@cache
def _words(file: Path) -> set[str]:
    """Every string in the file."""
    nodes = ast.walk(_tree(file))
    return {n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)}


@cache
def _tree(file: Path) -> ast.Module:
    return ast.parse(file.read_text(encoding="utf-8"))
