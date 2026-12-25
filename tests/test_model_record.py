"""The model record, and noticing attributes that discrimination law protects."""

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CleanData, EvaluateModel, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.data.roles import find_protected


@pytest.mark.parametrize(
    "name", ["Sex", "DrivAge", "age", "MaritalStatus", "date_of_birth", "DOB", "is_pregnant"]
)
def test_finds_protected_names(name):
    assert find_protected([name]) == ([], [name])


@pytest.mark.parametrize("name", ["CountryOfBirth", "ethnicity", "Race", "nationality"])
def test_race_and_origin_are_separate(name):
    assert find_protected([name]) == ([name], [])


@pytest.mark.parametrize("name", ["VehAge", "building_age", "birth_weight", "Region", "Trace"])
def test_leaves_other_names_alone(name):
    assert find_protected([name]) == ([], [])


def test_only_features_are_mentioned(policies):
    def notes(**options):
        return [n for n in LoadData(policies, "ClaimNb", **options).notes if "discrimination" in n]

    (note,) = notes()
    assert note.startswith("DrivAge:")
    assert notes(exclude="DrivAge") == []


@pytest.fixture
def results(policies):
    sex = np.random.default_rng(0).choice(["F", "M"], policies.height)
    data = LoadData(
        policies.with_columns(Sex=pl.Series(sex)), "ClaimNb", exclude=["Sex", "ClaimCost"]
    )
    train, test, _ = SplitData(CleanData(data))
    return EvaluateModel(FitModel(train, "glm", params={"prior_sd": 0.5}), test)


def test_the_record_holds_what_a_reader_needs(results, tmp_path):
    text = results.save_record(tmp_path / "new" / "motor.md").read_text(encoding="utf-8")
    for expected in (
        "- ClaimCost: excluded by you", '{"prior_sd": 0.5}', "- Seed: 42", "polars ",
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
