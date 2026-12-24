"""The public dataset audit must notice what it is there to notice."""

import pytest

import public_data as audit

DATASET = {"id": 1, "name": "example", "task": "classification", "target": "y", "marked": []}
GOOD = {
    "status": "ok",
    "exposure": None,
    "time": None,
    "group": None,
    "excluded": [],
    "marked": {},
    "misread": [],
    "objective": "binary",
    "scores": {"glm": 0.3, "xgboost": 0.4},
}


def passes(result, baseline=GOOD):
    return audit.verdict([DATASET], {"1": result}, {"1": baseline})[0]


def test_no_change_passes():
    assert passes(GOOD)
    assert passes({**GOOD, "scores": {"glm": 0.31, "xgboost": 0.39}})


@pytest.mark.parametrize(
    "change",
    [
        {"excluded": ["age"]},
        {"time": "version"},
        {"misread": ["version"]},
        {"objective": "refused"},
        {"scores": {"glm": 0.3, "xgboost": 0.37}},
        {"scores": {"glm": 0.3}},
        {"status": "unavailable"},
    ],
)
def test_any_change_fails(change):
    assert not passes({**GOOD, **change})


@pytest.mark.parametrize(
    "bad", [{**GOOD, "objective": "gaussian"}, {"status": "crashed", "error": "KeyError: 'y'"}]
)
def test_broken_rules_fail_even_if_the_baseline_has_them(bad):
    assert not passes(bad, baseline=bad)


def test_arff():
    text = """% a comment
@RELATION example
@ATTRIBUTE 'driver\\'s age' NUMERIC
@attribute area {'North, east', south}
@attribute seen DATE 'yyyy-MM-dd'
@DATA
41, 'North, east', 2020-01-02
?, south, ?
"""
    table = audit.parse_arff(text)
    assert table.types == {"driver's age": "number", "area": "text", "seen": "date"}
    assert table.rows == [["41", "North, east", "2020-01-02"], ["", "south", ""]]
    with pytest.raises(ValueError, match="Row 1 has 1 values, not 3"):
        audit.parse_arff(text.replace("41, 'North, east', 2020-01-02", "41"))
