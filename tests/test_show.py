from pathlib import Path

import polars as pl

from engine_examples import EXAMPLES
from modelling_toolkit import FitModel, list_engines, show
from modelling_toolkit.models.engines import ENGINES, find_engine


def test_prints_every_row_and_column(capsys):
    table = pl.DataFrame({f"column_{i}": range(100_000, 100_050) for i in range(30)})
    show(table)
    lines = capsys.readouterr().out.splitlines()
    assert "column_29" in lines[0]
    assert "100,049" in lines[-1]
    assert not any("…" in line for line in lines)
    show(table, rows=5)
    assert capsys.readouterr().out.splitlines()[-1].strip() == "and 45 more rows"


def test_lists_every_engine_with_what_it_is_for():
    table = list_engines()
    assert {"glm", "xgboost", "kumo"} <= set(table["engine"])
    for row in table.iter_rows(named=True):
        assert 0 < len(row["suits"]) <= 30, row["engine"]
        assert row["readable"] == find_engine(row["engine"]).readable


def test_every_engine_is_tested_and_documented():
    assert ENGINES.keys() == EXAMPLES.keys(), "Add an entry to tests/engine_examples.py"
    guide = (Path(__file__).parents[1] / "docs" / "models.md").read_text(encoding="utf-8")
    for name in ENGINES:
        assert f'"{name}"' in FitModel.__doc__, f"Add {name} to the docstring of FitModel"
        assert f"`{name}`" in guide, f"Add {name} to docs/models.md"
