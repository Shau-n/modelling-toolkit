import json

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CleanData, CompareModels, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.models.features import WORDS, Feature
from modelling_toolkit.models.objectives import Objective

FILLER = [f"word{i}" for i in range(60)]


def notes_of(rng, n: int, strong: np.ndarray) -> list[str]:
    """Notes of 4 to 9 common words and one that no other row has, with "Fracture" in some."""
    texts = []
    for i in range(n):
        words = [*rng.choice(FILLER, rng.integers(4, 10)), f"person{i}"]
        texts.append(" ".join(["Fracture,", *words] if strong[i] else words))
    return texts


@pytest.fixture(scope="module")
def claims() -> pl.DataFrame:
    """The cost is three times as much if the notes mention a fracture. Age also matters."""
    rng = np.random.default_rng(3)
    n = 3000
    fracture = rng.random(n) < 0.2
    age = rng.uniform(20, 65, n)
    mean = 1000 * np.exp(0.01 * (age - 40)) * np.where(fracture, 3, 1)
    notes = notes_of(rng, n, fracture)
    notes[5:40] = [None] * 35
    return pl.DataFrame({"cost": mean * rng.gamma(2, 0.5, n), "age": age, "notes": notes})


def split(frame: pl.DataFrame, target: str = "cost", **options):
    return SplitData(CleanData(LoadData(frame, target=target, **options)))


@pytest.mark.parametrize("engine", ["glm", "xgboost"])
def test_finds_the_words_that_matter(claims, engine, tmp_path):
    train, test, _ = split(claims)
    assert "notes" not in train.features
    plain, model = (FitModel(train, name) for name in (engine, f"{engine} + features"))
    assert model.added_features == ["words of notes"]
    first = model.words.row(0, named=True)
    assert (first["column"], first["word"]) == ("notes", "fracture")
    assert np.exp(first["effect"]) == pytest.approx(3, rel=0.25)

    actual = test.frame["cost"]
    error = [((m.predict(test) - actual) ** 2).mean() for m in (plain, model)]
    assert error[1] < 0.8 * error[0]
    # A saved model reads raw text, and one row at a time gives the same answer.
    raw = test.frame.select("age", "notes")
    loaded = LoadModel(model.save(tmp_path / "claims.model"))
    assert loaded.predict(raw).to_list() == pytest.approx(model.predict(test).to_list())
    assert loaded.predict(raw[:1])[0] == pytest.approx(loaded.predict(raw)[0])


def test_the_model_can_be_explained_and_does_without_the_text(claims):
    train, test, _ = split(claims)
    model = FitModel(train, "glm", params={"features": ["words of notes"]})
    model.plot_effect("words of notes")
    model.plot_prediction(test.frame[0])
    assert model.predict(test.frame.drop("notes")).is_finite().all()
    assert model.predict(pl.DataFrame({"age": [40.0], "notes": ["never seen"]})).is_finite().all()


def test_words_of_single_people_are_not_saved(claims):
    model = FitModel(split(claims)[0], "glm + features")
    assert "person" not in json.dumps(model.meta["added"])


def test_nothing_is_added_when_the_words_say_nothing(claims):
    rng = np.random.default_rng(8)
    nothing = np.zeros(claims.height, dtype=bool)
    frame = claims.with_columns(notes=pl.Series(notes_of(rng, claims.height, nothing)),
                                cost=claims["cost"].shuffle(seed=1))  # fmt: skip
    assert not FitModel(split(frame)[0], "glm + features").added_features


def test_training_rows_do_not_see_their_own_target():
    rng = np.random.default_rng(1)
    n = 2000
    texts = notes_of(rng, n, np.zeros(n, dtype=bool))
    target, folds = rng.normal(size=n), np.arange(n) % 5
    frame, objective = pl.DataFrame({"notes": texts}), Objective.named("gaussian")
    feature = Feature(WORDS, ("notes",))
    before = feature.build_unseen(frame, target, np.ones(n), folds, objective)
    assert abs(np.corrcoef(before, target)[0, 1]) < 0.1
    changed = np.where(folds == 0, 99.0, target)
    after = feature.build_unseen(frame, changed, np.ones(n), folds, objective)
    assert (before[folds == 0] == after[folds == 0]).all()


def test_only_text_that_was_left_out_by_itself_is_used(claims):
    params = {"without": ["notes"]}
    assert not FitModel(split(claims)[0], "glm + features", params=params).added_features
    train = split(claims, exclude=["notes"])[0]
    assert not FitModel(train, "glm + features").added_features
    with pytest.raises(ValueError, match="Cannot read the feature"):
        FitModel(train, "glm", params={"features": ["words of notes"]})


def test_a_decisions_file_changes_nothing(claims, tmp_path):
    path = LoadData(claims, target="cost").save_decisions(tmp_path / "claims.toml")
    train = SplitData(CleanData(LoadData(claims, decisions=path)))[0]
    assert FitModel(train, "glm + features").added_features == ["words of notes"]


@pytest.mark.parametrize("kind", ["binary", "poisson"])
def test_yes_or_no_and_counts(kind):
    rng = np.random.default_rng(6)
    n = 4000
    strong = rng.random(n) < 0.3
    exposure = rng.uniform(0.2, 1, n)
    y = rng.random(n) < np.where(strong, 0.5, 0.2)
    if kind == "poisson":
        y = rng.poisson(exposure * np.where(strong, 0.9, 0.3))
    frame = pl.DataFrame({"y": y.astype(int), "x": rng.normal(size=n), "exposure": exposure,
                          "notes": notes_of(rng, n, strong)})  # fmt: skip
    options = {"exposure": "exposure"} if kind == "poisson" else {}
    model = FitModel(split(frame, "y", **options)[0], "glm + features")
    assert model.words["word"][0] == "fracture"
    truth = np.log(3) if kind == "poisson" else np.log(4)
    assert 0.6 * truth < model.words["effect"][0] < 1.1 * truth  # effects lean towards none


def test_folds_learn_their_own_words(claims):
    comparison = CompareModels(split(claims)[0], ["glm", "glm + features"], folds=2)
    assert comparison.best == "glm + features"
