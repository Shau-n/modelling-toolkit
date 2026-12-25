"""The examples run once a week, in audit.yml, because they download data. This checks the rest."""

import ast
from pathlib import Path

import pytest

import modelling_toolkit

FOLDER = Path(__file__).parent.parent / "examples"
EXAMPLES = [path for path in FOLDER.glob("*.py") if path.name != "example_data.py"]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_example_is_listed_and_uses_names_that_exist(path):
    text = path.read_text(encoding="utf-8")
    assert f"[`{path.name}`]({path.name})" in (FOLDER / "README.md").read_text(encoding="utf-8")
    assert f"uv run python examples/{path.name}" in text
    loaders = ast.parse((FOLDER / "example_data.py").read_text(encoding="utf-8"))
    known = {
        "modelling_toolkit": set(dir(modelling_toolkit)),
        "example_data": {node.name for node in loaders.body if isinstance(node, ast.FunctionDef)}
        | {"OUTPUT"},
    }
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and node.module in known:
            assert {name.name for name in node.names} <= known[node.module]
