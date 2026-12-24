import datetime as dt

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import (
    CleanData,
    CompareModels,
    EvaluateModel,
    FitModel,
    LoadData,
    SplitData,
    settings,
)

ROWS = 2000


def extract(seed=0, brokers=50) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    start = dt.date(2024, 1, 1)
    return pl.DataFrame(
        {
            "policy_id": r.integers(0, 700, ROWS) + 10_000,
            "broker_id": r.integers(0, brokers, ROWS),
            "start_date": [start + dt.timedelta(days=int(d)) for d in r.integers(0, 365, ROWS)],
            "exposure": r.uniform(0.1, 1, ROWS),
            "Driver's age": r.integers(18, 85, ROWS),
            "region": r.choice(["N", "S"], ROWS),
            "claims": r.poisson(0.3, ROWS),
        }
    )


@pytest.fixture
def path(tmp_path):
    return LoadData(extract(), "claims").save_decisions(tmp_path / "motor.toml")


def edit(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_saving_and_reusing_gives_the_same_roles(path):
    first = LoadData(extract(), "claims")
    again = LoadData(extract(seed=1), decisions=path)
    for role in ("target", "exposure", "time", "group"):
        assert getattr(first.roles, role) == getattr(again.roles, role) is not None
    assert again.features == first.features
    assert set(again.roles.excluded) == set(first.roles.excluded)
    assert not any("Changed since" in note for note in again.notes)


def test_a_column_near_a_threshold_does_not_flip(tmp_path):
    """agent_ref counts as an identifier once it has more than 5% distinct values."""

    def frame(levels):
        r = np.random.default_rng(0)
        return pl.DataFrame({"agent_ref": np.arange(ROWS) % levels, "y": r.normal(size=ROWS)})

    before = LoadData(frame(95), "y")
    assert "agent_ref" in before.features
    assert "agent_ref" not in LoadData(frame(105), "y").features
    path = before.save_decisions(tmp_path / "d.toml")
    assert "agent_ref" in LoadData(frame(105), decisions=path).features


def test_differences_are_reported(path):
    changed = extract().drop("region").with_columns(
        pl.col("start_date").cast(pl.String), colour=pl.lit("red"),
        customer_id=pl.int_range(ROWS) + 5,
    )  # fmt: skip
    edit(path, 'time = "start_date"\n', "")
    edit(path, "start_date = { type", 'start_date = { use = "feature", type')
    data = LoadData(changed, decisions=path)
    notes = "\n".join(data.notes)
    assert "no longer in the data: region" in notes
    assert "new columns: colour, customer_id" in notes
    assert "start_date was date and is now text" in notes
    assert "customer_id" not in data.features, "new columns are judged as usual"
    assert data.roles.time is None, "a role removed from the file is not inferred again"


def test_new_copy_of_the_target_is_left_out_unless_kept(path):
    leaked = extract().with_columns(region=pl.col("claims") * 2 + 1)
    data = LoadData(leaked, decisions=path)
    assert "region" not in data.features
    assert any("region is now left out" in note for note in data.notes)
    edit(path, 'region = { use = "feature"', 'region = { use = "keep"')
    assert "region" in LoadData(leaked, decisions=path).features


def test_editing_the_file_settles_a_question(path):
    undecided = LoadData(extract(), decisions=path)
    assert len(undecided.open_decisions) == 1
    assert "broker_id" not in undecided.features
    edit(path, 'broker_id = { use = "undecided"', 'broker_id = { use = "keep"')
    settled = LoadData(extract(), decisions=path)
    assert settled.open_decisions == []
    assert "broker_id" in settled.features


def test_any_column_can_be_marked_undecided(path):
    edit(path, 'region = { use = "feature"', 'region = { use = "undecided"')
    data = LoadData(extract(), decisions=path)
    assert "region" not in data.features
    assert any("Decision needed on region" in note for note in data.open_decisions)


def test_arguments_win_over_the_file(path):
    data = LoadData(extract(), "region", exposure=None, keep="broker_id", decisions=path)
    assert (data.roles.target, data.roles.exposure) == ("region", None)
    assert "broker_id" in data.features


def test_strong_predictors_are_still_asked_about(tmp_path):
    r = np.random.default_rng(0)
    last = r.lognormal(6, 0.8, ROWS)
    frame = pl.DataFrame({"last_premium": last, "premium": last * r.normal(1, 0.02, ROWS)})
    train = SplitData(CleanData(LoadData(frame, "premium")))[0]
    path = train.save_decisions(tmp_path / "d.toml")
    again = SplitData(CleanData(LoadData(frame, decisions=path)))[0]
    assert "last_premium" in again.open_decisions[0]
    edit(path, 'use = "feature"', 'use = "keep"')
    assert SplitData(CleanData(LoadData(frame, decisions=path)))[0].open_decisions == []


def test_awkward_names_survive(tmp_path):
    names = ['a "quoted" name', "back\\slash", "tab\there", "ünïcode", "with.dot", "a = b # c"]
    r = np.random.default_rng(0)
    frame = pl.DataFrame({name: r.normal(size=100) for name in [*names, "y"]})
    path = LoadData(frame, "y").save_decisions(tmp_path / "d.toml")
    data = LoadData(frame, decisions=path)
    assert data.features == names
    assert not any("Changed since" in note for note in data.notes)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('region = { use = "feature"', 'region = { use = "featur"', "region has the use 'featur'"),
        ('target = "claims"', 'targt = "claims"', "unknown settings"),
        ('target = "claims"', "target = claims", "cannot be read"),
        ('exposure = "exposure"', 'exposure = "years"', "exposure has no role and no use"),
    ],
)
def test_mistakes_in_the_file_are_explained(path, old, new, message):
    edit(path, old, new)
    with pytest.raises(ValueError, match=message):
        LoadData(extract(), decisions=path)


def test_missing_role_column_stops_the_load(path):
    with pytest.raises(ValueError, match="Not in the data: .'exposure'"):
        LoadData(extract().drop("exposure"), decisions=path)


def test_missing_file_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="save_decisions"):
        LoadData(extract(), decisions=tmp_path / "none.toml")


def test_open_decisions_appear_beside_results():
    train, test, _ = SplitData(CleanData(LoadData(extract(), "claims")))
    question = "Decision needed on broker_id"
    assert question in repr(CompareModels(train, ["glm"], folds=2))
    assert question in repr(EvaluateModel(FitModel(train, "glm"), test))
    answered = LoadData(extract(), "claims", exclude="broker_id")
    train, test, _ = SplitData(CleanData(answered))
    assert question not in repr(EvaluateModel(FitModel(train, "glm"), test))


def test_strongest_predictors_are_always_printed(monkeypatch, capsys):
    monkeypatch.setattr(settings, "verbose", True)
    r = np.random.default_rng(0)
    x = r.normal(size=ROWS)
    frame = pl.DataFrame({"x": x, "z": r.normal(size=ROWS), "y": x + r.normal(size=ROWS)})
    SplitData(CleanData(LoadData(frame, "y")))
    assert "strongest alone: x (association 0.7" in "".join(capsys.readouterr())
