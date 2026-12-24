import copy

import pytest

import reference_models as reference


@pytest.mark.parametrize("name", reference.MODELS)
def test_results_match_the_approved_ones(name):
    approved = reference.read_approved().get(name, {})
    moved = reference.differences(name, approved, reference.fit(name))
    message = f"{name} changed. If this is intended, run: {reference.UPDATE}"
    assert not moved, "\n".join([message, *moved])


def test_every_approved_result_is_still_checked():
    assert list(reference.read_approved()) == reference.MODELS, f"Run: {reference.UPDATE}"


def test_only_sampled_results_may_differ_away_from_linux(monkeypatch):
    monkeypatch.setattr(reference, "ON_LINUX", False)
    approved = reference.read_approved()
    for name, allowed in (("lapse, xgboost", True), ("lapse, glm", False)):
        found = copy.deepcopy(approved[name])
        found["test"]["deviance"] *= 1.01
        assert (reference.differences(name, approved[name], found) == []) is allowed
        found = copy.deepcopy(approved[name])
        found["data"]["test rows"] += 1
        assert reference.differences(name, approved[name], found)
    found = copy.deepcopy(approved["lapse, xgboost"])
    found["settings"]["params"]["max_depth"] += 1
    assert reference.differences("lapse, xgboost", approved["lapse, xgboost"], found)


def test_summary_shows_what_moved():
    approved = reference.read_approved()
    name = "claim frequency, glm"
    found = copy.deepcopy(approved)
    assert reference.summary(approved, found) == "No reference model changed."

    found[name]["test"]["deviance_explained"] *= 1 + 1e-9
    assert reference.differences(name, approved[name], found[name]) == [], "rounding"

    found[name]["predictions"][0] *= 1.03
    found[name]["settings"]["prior_sd"] = 2.0
    del found["profit, glm"]
    summary = reference.summary(approved, found)
    assert "3.00%" in summary
    assert "prior_sd: 1.0 → 2.0" in summary
    assert "| removed |" in summary
    assert f"unchanged: {len(approved) - 2}" in summary
