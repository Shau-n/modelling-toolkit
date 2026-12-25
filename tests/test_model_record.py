"""The model record, and noticing attributes that discrimination law protects."""

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CleanData, EvaluateModel, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.data.roles import find_protected


@pytest.mark.parametrize(
    "name",
    ["Sex", "DrivAge", "age", "age_group", "Age_Band", "date_of_birth", "DOB", "is_disabled"],
)
def test_finds_protected_names(name):
    assert find_protected([name]) == ([], [name])


@pytest.mark.parametrize(
    "name",
    [
        "CountryOfBirth", "ethnicity", "Race", "national_origin", "MaritalStatus", "is_pregnant",
        "relationship_status", "sexual_orientation", "breastfeeding", "GenderIdentity",
    ],
)  # fmt: skip
def test_those_with_no_insurance_exemption_are_separate(name):
    assert find_protected([name]) == ([name], [])


@pytest.mark.parametrize(
    "name", ["VehAge", "driver_vehicle_age", "building_age", "birth_weight", "Region", "Trace"]
)
def test_leaves_other_names_alone(name):
    assert find_protected([name]) == ([], [])


def test_only_features_are_mentioned(policies):
    def notes(**options):
        return [n for n in LoadData(policies, "ClaimNb", **options).notes if "discrimination" in n]

    (note,) = notes()
    assert note.startswith("DrivAge:")
    assert notes(exclude="DrivAge") == []


def test_evidence_is_never_said_to_be_enough_without_an_exemption(policies):
    frame = policies.with_columns(married=pl.col("DrivAge") > 40)
    notes = [n for n in LoadData(frame, "ClaimNb").notes if "discrimination" in n]
    (strong,) = [note for note in notes if note.startswith("married:")]
    assert "no exemption" in strong and "evidence" not in strong


@pytest.fixture
def results(policies):
    sex = np.random.default_rng(0).choice(["F", "M"], policies.height)
    data = LoadData(
        policies.with_columns(Sex=pl.Series(sex)), "ClaimNb", exclude=["Sex", "ClaimCost"]
    )
    train, test, _ = SplitData(CleanData(data))
    return EvaluateModel(
        FitModel(train, "glm", params={"prior_sd": 0.5, "without": "Region"}), test
    )


def test_the_record_holds_what_a_reader_needs(results, tmp_path):
    text = results.save_record(tmp_path / "new" / "motor.md").read_text(encoding="utf-8")
    for expected in (
        "- ClaimCost: excluded by you", "- Region: not used in this model",
        '"prior_sd": 0.5', "- Seed: 42", "polars ",
        results.model.fingerprint, "**DrivAge**, used by the model",
        "**Sex**, not used by the model",
        "| F |", "| M |", "*To complete:* who is accountable",
    ):  # fmt: skip
        assert expected in text


def test_a_record_is_never_replaced(results, tmp_path):
    path = results.save_record(tmp_path / "motor.md")
    path.write_text("my notes", encoding="utf-8")
    with pytest.raises(FileExistsError):
        results.save_record(path)
    assert path.read_text(encoding="utf-8") == "my notes"


def test_a_saved_model_keeps_its_record(results, policies, tmp_path):
    model = LoadModel(results.model.save(tmp_path / "motor.model"))
    assert model.meta["record"] == results.model.meta["record"]
    del model.meta["record"]  # as from an earlier version
    data = LoadData(policies, "ClaimNb")
    path = EvaluateModel(model, data).save_record(tmp_path / "old.md")
    assert "earlier version" in path.read_text(encoding="utf-8")


def test_a_reused_fit_is_recorded_under_its_own_file(policies, tmp_path):
    texts = []
    for name in ("first", "second"):
        train, test, _ = SplitData(CleanData(LoadData(policies, "ClaimNb", name=name)))
        model = FitModel(train, "mean")
        path = EvaluateModel(model, test).save_record(tmp_path / f"{name}.md")
        texts.append(path.read_text(encoding="utf-8"))
    assert "- Fitted on: first (train)" in texts[0]
    assert "- Fitted on: second (train)" in texts[1]
    assert "first" not in texts[1]
