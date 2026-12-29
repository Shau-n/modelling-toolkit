"""The gallery in docs/charts.md shows every chart, and every picture it links to exists."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
GUIDE = ROOT / "docs" / "charts.md"
# What the gallery calls each result
NAMES = {
    "Causes": "causes", "ChangeEffect": "effect", "Combined": "combined",
    "Comparison": "comparison", "Copula": "copula", "Dataset": "data", "Evaluation": "results",
    "Forecast": "forecast", "LinkComparison": "links", "MarkovChain": "chain", "Model": "model",
    "PriceModel": "model", "QuantileEvaluation": "results", "Reserves": "reserves", "Ruin": "ruin",
    "Severity": "severity", "SurvivalCurve": "curve", "SurvivalEvaluation": "tested",
    "SurvivalModel": "lasting", "Transform": "transform",
}  # fmt: skip
SAME_AS_PLOT = {"plot_ae_by_feature", "plot_importance"}


def charts() -> list[tuple[str, str]]:
    """The class and name of every public method that draws."""
    return [
        (thing.name, part.name)
        for path in sorted((ROOT / "src").rglob("*.py"))
        for thing in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(thing, ast.ClassDef)
        for part in thing.body
        if isinstance(part, ast.FunctionDef)
        and re.match(r"plot(_|$)", part.name)
        and not isinstance(part.body[-1], ast.Raise)  # one that only says it does not apply
    ]


def gallery() -> dict[str, str]:
    """The picture for each call in the gallery, such as ``results.plot_ae``."""
    rows = re.findall(
        r"^\| [^|]+ \| `([\w.]+)\(.*`.* \| <img src=\"([^\"]+)\"",
        GUIDE.read_text(encoding="utf-8"), re.MULTILINE,
    )  # fmt: skip
    return dict(rows)


def test_there_are_charts_to_check():
    assert {owner for owner, _ in charts()} == set(NAMES)


@pytest.mark.parametrize(("owner", "method"), charts())
def test_every_chart_is_in_the_gallery(owner, method):
    if method not in SAME_AS_PLOT:
        assert f"{NAMES[owner]}.{method}" in gallery()


def test_every_picture_exists():
    assert not [src for src in gallery().values() if not (GUIDE.parent / src).is_file()]
