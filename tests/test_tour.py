"""examples/toolkit_tour.ipynb uses every part of the toolkit, and was saved after a clean run.

It downloads 760 MB, so nothing here runs it. If you add a part to the toolkit, add it to the tour.
"""

import ast
import html
import inspect
import json
import re
from pathlib import Path

import pytest

import modelling_toolkit
from modelling_toolkit.causal.effect import METHODS as CHANGE_METHODS
from modelling_toolkit.forecasting.methods import METHODS as FORECAST_METHODS
from modelling_toolkit.models.engines import EXTRAS
from modelling_toolkit.models.objectives import NAMES as OBJECTIVES
from modelling_toolkit.reserving.estimate import METHODS as RESERVE_METHODS

FOLDER = Path(__file__).parent.parent / "examples"
CELLS = [
    cell
    for cell in json.loads((FOLDER / "toolkit_tour.ipynb").read_text(encoding="utf-8"))["cells"]
    if cell["cell_type"] == "code"
]
TREE = ast.parse("\n".join("".join(cell["source"]) for cell in CELLS))
PUBLIC = {name: getattr(modelling_toolkit, name) for name in modelling_toolkit.__all__}
FUNCTIONS = {name: item for name, item in PUBLIC.items() if inspect.isfunction(item)}
CHARTS = {
    method
    for item in PUBLIC.values()
    if inspect.isclass(item)
    for method in dir(item)
    if method.startswith("plot")
}
NOT_RUN = {"tabfm": "its licence only allows research", "mean": "every comparison adds it"}
ENGINES = {
    name
    for name in modelling_toolkit.list_engines()["engine"]
    if name not in NOT_RUN and "one_way" not in name  # private ones, from other tests
}

calls = [node for node in ast.walk(TREE) if isinstance(node, ast.Call)]
attributes = {node.attr for node in ast.walk(TREE) if isinstance(node, ast.Attribute)}
strings = {
    node.value
    for node in ast.walk(TREE)
    if isinstance(node, ast.Constant) and isinstance(node.value, str)
}


def called(name: str) -> bool:
    return any(
        (isinstance(call.func, ast.Attribute) and call.func.attr == name)
        or (isinstance(call.func, ast.Name) and call.func.id == name)
        for call in calls
    )


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_every_function_is_used(name):
    assert called(name)


@pytest.mark.parametrize("name", sorted(CHARTS))
def test_every_chart_is_drawn(name):
    assert name in attributes


@pytest.mark.parametrize(
    "name",
    sorted(
        {
            *ENGINES,
            *OBJECTIVES,
            *RESERVE_METHODS,
            *FORECAST_METHODS,
            *CHANGE_METHODS,
            *("cox", "weibull", "lognormal", "loglogistic"),
        }
    ),
)
def test_every_engine_response_and_method_is_used(name):
    assert name in strings


def test_every_way_to_extend_or_join_engines_is_used():
    models = [text for text in strings if set(text.split()) & ENGINES]
    for way in (*(f"+ {extra}" for extra in EXTRAS), "then", "and"):
        assert any(f" {way}" in text for text in models), way


def test_options_exist():
    for call in calls:
        name = call.func.attr if isinstance(call.func, ast.Attribute) else ""
        if name in FUNCTIONS:
            known = inspect.signature(FUNCTIONS[name]).parameters
            if all(option.kind != option.VAR_KEYWORD for option in known.values()):
                assert {option.arg for option in call.keywords if option.arg} <= {*known}, name


def test_it_was_saved_after_a_clean_run():
    assert [cell["execution_count"] for cell in CELLS] == list(range(1, len(CELLS) + 1))
    assert not [out for cell in CELLS for out in cell["outputs"] if out["output_type"] == "error"]


def test_it_is_listed():
    row = "[`toolkit_tour.ipynb`](toolkit_tour.ipynb)"
    assert row in (FOLDER / "README.md").read_text(encoding="utf-8")


def test_the_web_page_matches_the_notebook():
    """If this fails, make the page again. The command is in docs/developing.md."""
    page = (FOLDER / "toolkit_tour.html").read_text(encoding="utf-8")
    blocks = re.findall(r'<div class="highlight hl-ipython3"><pre>(.*?)</pre>', page, re.DOTALL)
    code = [html.unescape(re.sub(r"<[^>]+>", "", block)).strip() for block in blocks]
    assert code == ["".join(cell["source"]).strip() for cell in CELLS]
    charts = [
        "".join(out["data"]["image/png"]).replace("\n", "")
        for cell in CELLS
        for out in cell["outputs"]
        if "image/png" in out.get("data", {})
    ]
    shown = re.findall(r'src="data:image/png;base64,([^"]+)"', page)
    # Not compared directly, because pytest would take minutes to describe a difference this long
    same = [chart.replace("\n", "") for chart in shown] == charts
    assert same, "the charts differ"
