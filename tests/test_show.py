import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest

from engine_examples import EXAMPLES
from modelling_toolkit import FitModel, LoadData, list_engines, quiet, settings, show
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


def test_shows_several_things_in_order(capsys):
    show(pl.DataFrame({"first": [1]}), "a line", pl.DataFrame({"second": [2]}))
    text = capsys.readouterr().out
    assert text.index("first") < text.index("a line") < text.index("second")
    with pytest.raises(TypeError, match="rows=5"):
        show(pl.DataFrame({"first": [1]}), 5)


def test_draws_a_chart_only_in_a_notebook(monkeypatch, capsys):
    table = pl.DataFrame({"x": np.arange(100.0) ** 2})
    chart = LoadData(table, "x", name="squares").plot_column("x")
    monkeypatch.setitem(sys.modules, "IPython", None)
    show(chart)
    assert "<Chart:" in capsys.readouterr().out

    drawn = []
    notebook = ModuleType("IPython")
    notebook.get_ipython = object
    notebook.display = ModuleType("IPython.display")
    notebook.display.display = drawn.append
    monkeypatch.setitem(sys.modules, "IPython", notebook)
    monkeypatch.setitem(sys.modules, "IPython.display", notebook.display)
    show(chart)
    assert drawn == [chart]
    assert not capsys.readouterr().out


def test_quiet_hides_messages_and_puts_the_setting_back(capsys):
    table = pl.DataFrame({"x": np.arange(100.0) ** 2})
    capsys.readouterr()
    before = settings.verbose
    settings.verbose = True
    try:
        with pytest.raises(ZeroDivisionError), quiet():
            LoadData(table, "x", name="unheard")
            raise ZeroDivisionError
        assert not capsys.readouterr().out
        assert settings.verbose
        LoadData(table, "x", name="heard")
        assert "heard" in capsys.readouterr().out
    finally:
        settings.verbose = before
