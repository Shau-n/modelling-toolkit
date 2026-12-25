"""Engines kept outside the toolkit."""

import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CompareModels, FitModel, LoadData, LoadModel, SplitData, settings
from modelling_toolkit.models import private
from modelling_toolkit.models.engines import ENGINES, find_engine

GUIDE = Path(__file__).parents[1] / "docs" / "engines.md"
CONSTANT = """
import json
import numpy as np
import polars as pl
from modelling_toolkit.models.engines import Engine, Fitted, engine
{extra}

@engine("{name}")
class Constant(Engine):
    def fit(self, task):
        return Fitted(b"", pl.DataFrame({{"value": [{value}]}}))

    def predict(self, state, inputs, encoding, objective):
        return np.full(inputs.n_rows, float({value}))
"""


def write(folder: Path, file: str = "mine.py", name: str = "mine", value="1.0", extra="") -> None:
    text = CONSTANT.format(name=name, value=value, extra=extra)
    (folder / file).write_text(text, encoding="utf-8")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    path = tmp_path / "engines"
    path.mkdir()
    monkeypatch.setattr(settings, "engines_dir", str(path))
    yield path
    private._forget(ENGINES)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    region = rng.choice(["North", "South"], 2000)
    y = rng.normal(np.where(region == "North", 5, 0), 1)
    return LoadData(pl.DataFrame({"y": y, "Region": region, "x": rng.normal(size=2000)}), "y")


def value(model) -> float:
    return model.terms["value"][0]


def test_the_example_in_the_guide_works(folder, data, tmp_path):
    example = re.findall(r"```python\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.S)[0]
    (folder / "one_way.py").write_text(example, encoding="utf-8")
    train, test, _ = SplitData(data)
    chosen = ("one_way", {"column": "Region"})
    comparison = CompareModels(train, {"by region": chosen, "glm": "glm"})
    assert comparison.table.height == 3
    model = FitModel(train, "one_way + interactions", params=chosen[1])
    assert model.metrics["deviance_explained"] > 0.8
    saved = model.save(tmp_path / "a.model")
    private._forget(ENGINES)  # as in a new session
    assert LoadModel(saved).predict(test).to_list() == model.predict(test).to_list()


def test_an_edit_refits_and_nothing_else_does(folder, data):
    write(folder)
    glm, first = FitModel(data, "glm"), FitModel(data, "mine")
    assert FitModel(data, "mine").fingerprint == first.fingerprint
    write(folder, value="2.0")  # the same size, and within the same second
    second = FitModel(data, "mine")
    assert (value(first), value(second)) == (1, 2)
    assert first.fingerprint != second.fingerprint
    assert FitModel(data, "glm").fingerprint == glm.fingerprint
    write(folder)
    assert FitModel(data, "mine").fingerprint == first.fingerprint
    assert not list(folder.rglob("*.pyc"))


def test_an_edit_to_shared_code_refits(folder, data):
    shared = folder / "_shared.py"
    shared.write_text("VALUE = 1.0\n", encoding="utf-8")
    write(folder, value="VALUE", extra="from ._shared import VALUE")
    assert value(FitModel(data, "mine")) == 1
    shared.write_text("VALUE = 3.0\n", encoding="utf-8")
    assert value(FitModel(data, "mine")) == 3


def test_an_edit_during_a_comparison_waits_for_the_next(folder, data, monkeypatch):
    write(folder)
    FitModel(data, "mine")
    before = find_engine("mine")
    write(folder, value="2.0")
    assert find_engine("mine") is before
    FitModel(data, "mine")
    assert find_engine("mine") is not before


def test_line_endings_do_not_refit(folder, data):
    write(folder)
    first = FitModel(data, "mine").fingerprint
    file = folder / "mine.py"
    file.write_bytes(file.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert FitModel(data, "mine").fingerprint == first


def test_removed_engines_are_forgotten(folder, data, monkeypatch):
    write(folder)
    FitModel(data, "mine")
    (folder / "mine.py").unlink()
    with pytest.raises(ValueError, match="No engine called 'mine'"):
        FitModel(data, "mine")
    monkeypatch.setattr(settings, "engines_dir", None)
    with pytest.raises(ValueError, match="set settings.engines_dir"):
        FitModel(data, "mine")


def test_a_broken_file_does_not_stop_built_in_engines(folder, data):
    write(folder, "a.py")
    (folder / "b.py").write_text("import not_a_module\n", encoding="utf-8")
    FitModel(data, "glm")
    for _ in range(2):
        with pytest.raises(ModuleNotFoundError, match="not_a_module"):
            FitModel(data, "mine")
    (folder / "b.py").unlink()
    assert value(FitModel(data, "mine")) == 1


def test_names_must_be_unique(folder, data):
    write(folder, name="glm")
    with pytest.raises(ValueError, match="'glm' is an engine in the toolkit"):
        FitModel(data, "mine")
    write(folder)
    write(folder, "other.py")
    with pytest.raises(ValueError, match="Two files"):
        FitModel(data, "mine")


def test_the_folder_must_exist(monkeypatch, data, tmp_path):
    monkeypatch.setattr(settings, "engines_dir", tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="engines_dir"):
        FitModel(data, "mine")


def test_an_engine_can_be_defined_in_a_notebook(data, monkeypatch):
    """Notebooks and Python keep the text of each cell in ``linecache``, under a made-up name."""

    def run(cell: str, text: str | None = None) -> None:
        name = f"<cell {len(cells)}>"
        cells.append(name)
        if text != "":
            private.linecache.cache[name] = (len(cell), None, cell.splitlines(True), name)
        exec(compile(cell, name, "exec"), {"__name__": "__main__"})

    cells: list[str] = []
    monkeypatch.setitem(ENGINES, "cell", None)
    monkeypatch.delitem(ENGINES, "cell")
    try:
        found = []
        for number in ("1.0", "1.0", "2.0"):
            run(CONSTANT.format(name="cell", value=number, extra=""))
            found.append(FitModel(data, "cell"))
        assert [value(model) for model in found] == [1, 1, 2]
        assert found[0].fingerprint == found[1].fingerprint != found[2].fingerprint
        run(CONSTANT.format(name="cell", value="1.0", extra=""), text="")  # its code is unknown
        assert FitModel(data, "cell").fingerprint != found[0].fingerprint
    finally:
        ENGINES.pop("cell", None)
