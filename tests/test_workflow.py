import numpy as np
import polars as pl
import pytest

from modelling_toolkit import BuildModel, CleanData, FitModel, LoadData, SplitData


def test_matches_the_separate_steps_and_keeps_the_winner_settings():
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=(2, 2000))
    frame = pl.DataFrame({"x": x, "z": z, "y": x + rng.normal(size=2000)})
    params = {"prior_sd": 0.5}
    build = BuildModel(frame, "y", models={"mine": ("glm", params)}, exclude="z")
    train, test, holdout = SplitData(CleanData(LoadData(frame, "y", exclude="z")))
    assert build.comparison.best == "mine"
    assert build.model.fingerprint == FitModel(train, "glm", params=params).fingerprint
    assert build.model.features == ["x"]
    assert build.results.frame.height == len(test)
    assert build.holdout.fingerprint == holdout.fingerprint


def test_needs_a_target(policies):
    with pytest.raises(ValueError, match="Name the column to predict"):
        BuildModel(policies)


def test_reads_the_target_from_a_decisions_file(policies, tmp_path):
    path = LoadData(policies, "ClaimNb").save_decisions(tmp_path / "motor.toml")
    assert BuildModel(policies, decisions=path, models="glm").model.target == "ClaimNb"
