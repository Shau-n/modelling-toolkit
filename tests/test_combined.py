"""Several engines as one: chains with "then", and averages with "and"."""

import json
import math

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import (
    BuildModel,
    CompareModels,
    EvaluateModel,
    FitModel,
    LoadData,
    LoadModel,
    SplitData,
    settings,
)
from modelling_toolkit.models import private
from modelling_toolkit.models.boosting import missed
from modelling_toolkit.models.combined import _best_weights, read
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import (
    ENGINES,
    Engine,
    Fitted,
    Task,
    find_engine,
    read_specification,
)
from modelling_toolkit.models.engines.kumo import Kumo
from modelling_toolkit.models.objectives import NAMES, Objective

FEW = {"xgboost.n_estimators": 30}


def simulate(kind: str = "poisson", n: int = 4000, seed: int = 0) -> pl.DataFrame:
    """Two curves that a GLM can follow, and a product of them that it cannot."""
    rng = np.random.default_rng(seed)
    x, z, group = rng.normal(size=n), rng.normal(size=n), rng.choice(["a", "b", "c"], n)
    years = rng.uniform(0.2, 1, n)
    eta = -0.5 + 0.4 * x + 0.5 * x * z + 0.5 * (group == "a")
    target = {
        "poisson": lambda: rng.poisson(years * np.exp(eta)),
        "gamma": lambda: 1000 * np.exp(eta) * rng.gamma(3, 1 / 3, n),
        "tweedie": lambda: np.exp(eta) * rng.gamma(3, 1 / 3, n) * (rng.random(n) < 0.6),
        "gaussian": lambda: 20 * eta - 10 + rng.normal(size=n) * 10,
        "binary": lambda: (rng.random(n) < 1 / (1 + np.exp(-2 * eta))).astype(int),
    }[kind]()
    exposure = {"years": years} if kind == "poisson" else {}
    return pl.DataFrame({"y": target, "x": x, "z": z, "group": group, **exposure})


def load(kind: str = "poisson", **options):
    given = {"exposure": "years"} if kind == "poisson" else {}
    return LoadData(simulate(kind, **options), "y", **given)


# --- Names ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "name", "params"),
    [
        ("glm then xgboost", "glm then xgboost", {}),
        ("(glm then xgboost)", "glm then xgboost", {}),
        ("glm  and xgboost+tuning", "glm and xgboost", {"tuning": "auto"}),
        ("(glm and xgboost) + spatial", "glm and xgboost", {"spatial": "auto"}),
        ("glm + interactions then xgboost", "(glm + interactions) then xgboost", {}),
        ("(glm then xgboost) and mean", "(glm then xgboost) and mean", {}),
        ("glm then (xgboost and mean)", "glm then (xgboost and mean)", {}),
    ],
)
def test_names_are_read(text, name, params):
    assert read_specification(text, None) == (name, params)
    assert find_engine(name).name == name  # it can be read back


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("glm then", "name of an engine is missing"),
        ("then glm", "name of an engine is missing"),
        ("glm then xgboost and mean", "brackets are needed"),
        ("(glm then xgboost", "bracket is not closed"),
        ("glm then xgboost)", "not expected"),
        ("glm then xgboost +", "nothing follows"),
        ("glm + spatial then xgboost", "Put the rest at the end"),
        ("glm then xgbost", "Did you mean 'xgboost'"),
        ("glm then xgboost + tunning", "Did you mean 'tuning'"),
    ],
)
def test_a_name_that_cannot_be_read_says_why(text, message):
    with pytest.raises(ValueError, match=message):
        read_specification(text, None)


@pytest.mark.parametrize(
    ("engine", "params", "message"),
    [
        ("glm then xgboost", {"max_depth": 3}, "Did you mean 'xgboost.max_depth'"),
        ("glm then xgboost", {"xgboost.max_dept": 3}, "Did you mean 'xgboost.max_depth'"),
        ("glm then xgboost", {"weights": "equal"}, "no setting called 'weights'"),
        ("glm and xgboost", {"limit": 0.1}, "no setting called 'limit'"),
        ("glm then xgboost", {"limit": 10}, "share between 0 and 1"),
        ("glm then xgboost", {"limit": 0}, "share between 0 and 1"),
        ("glm then xgboost", {"limit": (0.1, 0.2)}, "share between 0 and 1"),
        ("glm and xgboost", {"weights": [1, 2, 3]}, "2 positive numbers"),
        ("glm and xgboost", {"weights": "best"}, "'auto', 'equal'"),
        ("glm and xgboost", {"xgboost.without": "colour"}, "Not in the data"),
        ("glm and xgboost", {"glm.only": []}, "No columns are left for glm"),
    ],
)
def test_a_setting_that_would_do_nothing_stops_the_fit(engine, params, message):
    with pytest.raises(ValueError, match=message):
        FitModel(load(n=200), engine, params=params)


def test_settings_reach_the_part_they_name():
    engine, _ = read("(glm then xgboost) and lightgbm")
    params = {"limit": 0.1, "xgboost.max_depth": 3, "lightgbm.fits": 1, "glm.prior_sd": 0.5}
    assert engine.unknown_settings(params) == []
    assert {"xgboost.max_depth", "lightgbm.num_leaves", "glm.prior_sd"} <= set(engine.tunable)
    data = load(n=1000)
    model = FitModel(data, "glm then xgboost", params={**FEW, "glm.prior_sd": 0.05})
    alone = FitModel(data, "glm", params={"prior_sd": 0.05})
    assert model.parts[0].terms.drop("model", strict=False).equals(alone.terms)


# --- Chains ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", NAMES)
def test_a_chain_finds_what_the_first_model_misses(kind):
    data = load(kind)
    unseen = load(kind, seed=1).frame
    glm, chain = (FitModel(data, engine, objective=kind) for engine in ("glm", "glm then xgboost"))
    actual = unseen["y"].to_numpy()
    weight = unseen["years"].to_numpy() if kind == "poisson" else np.ones(len(actual))

    def deviance(model):
        expected = model.predict(unseen).to_numpy()
        return model.objective.deviance(actual / weight, expected / weight, weight)

    assert deviance(chain) < 0.97 * deviance(glm)
    if kind != "gaussian":
        assert chain.metrics["actual_vs_expected"] == pytest.approx(1, abs=0.02)
    # The first part is the same model as it would be alone
    np.testing.assert_allclose(chain.parts[0].predict(unseen), glm.predict(unseen), rtol=1e-9)


@pytest.mark.parametrize("kind", ["poisson", "gaussian"])
def test_a_chain_is_the_iblm_without_its_relativities(kind):
    data, params = load(kind), {"n_estimators": 30}
    chain = FitModel(data, "glm then xgboost", objective=kind, params=FEW)
    iblm = FitModel(data, "iblm", objective=kind, params=params)
    np.testing.assert_allclose(chain.predict(data), iblm.predict(data), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("kind", NAMES)
@pytest.mark.parametrize("limit", [0.1, (-0.05, 0.2)])
def test_a_limit_holds_for_every_row_and_keeps_the_total(kind, limit):
    data = load(kind)
    model = FitModel(data, "glm then xgboost", objective=kind, params={**FEW, "limit": limit})
    low, high = (-limit, limit) if isinstance(limit, float) else limit
    unseen = load(kind, seed=1).frame.with_columns(pl.col("x") * 3)  # further than in training
    stages = model.predict_parts(unseen)
    first, last = stages["glm"].to_numpy(), stages["expected"].to_numpy()
    change = (last - first) / np.abs(first)
    assert change.min() == pytest.approx(low, abs=1e-9)
    assert change.max() == pytest.approx(high, abs=1e-9)
    if kind != "gaussian":  # which is not made to match otherwise
        assert model.predict(data).sum() == pytest.approx(data.frame["y"].sum(), rel=1e-6)
    assert 0 < model.meta["info"]["held_back"] < 1


def test_the_limit_is_from_the_first_model_however_long_the_chain():
    data = load()
    params = {"limit": 0.1, "xgboost.n_estimators": 20, "lightgbm.n_estimators": 20}
    stages = FitModel(data, "glm then xgboost then lightgbm", params=params).predict_parts(data)
    assert stages.columns == ["glm", "then xgboost", "then lightgbm", "expected"]
    # The steps are shown before the limit, which applies once, at the end
    assert (stages["then lightgbm"] / stages["glm"] - 1).abs().max() > 0.1
    assert (stages["expected"] / stages["glm"] - 1).abs().max() < 0.1 + 1e-9


def smooth(ratio):
    return 1.1 ** math.tanh(math.log(ratio) / math.log(1.1))


def fading(ratio):
    """Gaussian dampening: small corrections pass, and large ones are ignored."""
    return 1 + (ratio - 1) * math.exp(-0.5 * ((ratio - 1) / 0.2) ** 2)


@pytest.mark.parametrize("kind", NAMES)
def test_a_limit_can_be_a_function(kind):
    data = load(kind)
    unseen = load(kind, seed=1).frame

    def fit(limit):
        params = {**FEW, "limit": limit}
        return FitModel(data, "glm then xgboost", objective=kind, params=params)

    # The same as the plain limit, whether or not the function would take a whole array
    plain = fit(0.1).predict(unseen)
    for same in (lambda r: min(max(r, 1 - 0.1), 1 + 0.1), lambda r: np.clip(r, 0.9, 1.1)):
        np.testing.assert_allclose(fit(same).predict(unseen), plain, rtol=5e-4)
    for function in (smooth, fading):
        model = fit(function)
        stages = model.predict_parts(unseen)
        first, last = stages["glm"].to_numpy(), stages["expected"].to_numpy()
        size, before = np.abs(first), stages["then xgboost"].to_numpy()
        ratio = np.maximum(1 + (before - first) / size, 1e-6)
        wanted = first + size * (np.array([function(r) for r in ratio]) - 1)
        np.testing.assert_allclose((last - wanted) / size, 0, atol=5e-4)
        if kind != "gaussian":
            assert model.predict(data).sum() == pytest.approx(data.frame["y"].sum(), rel=1e-6)
        assert any("limit function keeps" in note for note in model.meta["notes"])


def test_a_limit_function_is_saved_and_cached_as_numbers(tmp_path):
    train, test, _ = SplitData(load())
    engines = {"glm": "glm", "faded": ("glm then xgboost", {**FEW, "limit": fading})}
    model = CompareModels(train, engines).fit("faded")
    path = model.save(tmp_path / "a.model")
    assert LoadModel(path).predict(test).equals(model.predict(test))
    EvaluateModel(model, test).save_record(tmp_path / "record.md")
    record = (tmp_path / "record.md").read_text(encoding="utf-8")
    assert "fading that takes 0.5 to 0.978" in record

    def fingerprint(limit):
        params = {**FEW, "limit": limit}
        return FitModel(train, "glm then xgboost", params=params).fingerprint

    first = fingerprint(lambda r: min(max(r, 0.9), 1.1))
    assert fingerprint(lambda r: max(min(r, 1.1), 0.9)) == first
    assert fingerprint(lambda r: min(max(r, 0.9), 1.10001)) != first


@pytest.mark.parametrize(
    ("limit", "message"),
    [
        (lambda change: min(max(change, -0.1), 0.1), "leave a ratio of 1 as it is"),
        (lambda r: 2 * r - 1, "a ratio above 0, but it gave"),
        (lambda r: r if r < 5 else float("nan"), "a ratio above 0, but it gave nan"),
        (lambda r: r.clip(0.9, 1.1), "failed for a ratio of 1"),
    ],
)
def test_a_limit_function_that_cannot_work_stops_the_fit(limit, message):
    with pytest.raises(ValueError, match=message):
        FitModel(load(n=100), "glm then xgboost", params={"limit": limit})


@pytest.mark.parametrize("kind", NAMES)
def test_what_is_missed_has_the_gradient_of_a_fit_that_starts_there(kind):
    rng = np.random.default_rng(0)
    n = 50
    objective = Objective.named(kind)
    before = objective.inverse_link(rng.normal(size=n))
    target = {"binary": rng.integers(0, 2, n).astype(float)}.get(kind, rng.gamma(2, 1, n))
    task = Task(
        Inputs({}, {}, n), Encoding({}, {}), "y", target, rng.uniform(1, 2, n), objective,
        lambda fold=0: np.zeros(n, bool), {}, 0,
    )  # fmt: skip

    def slope(task, start):
        """How the deviance of each row moves as something is added on the link scale."""
        step = 1e-5
        ends = [objective.inverse_link(start + side) for side in (-step, step)]
        low, high = (task.weight * objective.unit_deviance(task.target, mean) for mean in ends)
        return (high - low) / (2 * step)

    left = missed(task, before)
    np.testing.assert_allclose(
        slope(left, np.zeros(n)), slope(task, objective.link_of(before)), rtol=1e-4
    )


def test_yes_and_no_work_for_an_engine_that_cannot_start_from_a_prediction():
    """The weights must lead to the same correction as a fit that starts from the first model."""
    assert find_engine("xgboost").can_start and not find_engine("lightgbm").can_start
    data = load("binary", n=20_000)
    params = {"lightgbm.num_leaves": 15}
    ways = [
        FitModel(data, engine, params=chosen).predict(data).to_numpy()
        for engine, chosen in (("glm then xgboost", {}), ("glm then lightgbm", params))
    ]
    glm = FitModel(data, "glm").predict(data).to_numpy()
    logits = [np.log(way / (1 - way)) - np.log(glm / (1 - glm)) for way in ways]
    assert np.corrcoef(*logits)[0, 1] > 0.9
    assert np.polyfit(*logits, 1)[0] == pytest.approx(1, abs=0.15)


def test_a_correction_can_use_other_columns():
    data = load()
    params = {**FEW, "glm.without": "group", "xgboost.only": ["x", "z"]}
    model = FitModel(data, "glm then xgboost", params=params)
    glm, trees = model.parts
    assert glm.features == ["x", "z"] and trees.features == ["x", "z"]
    changed = data.frame.with_columns(group=pl.lit("c"))
    assert model.predict(changed).equals(model.predict(data.frame))


# --- Averages -------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["poisson", "binary"])
def test_an_average_weighs_its_parts(kind):
    data = load(kind)
    params = {**FEW, "weights": [1, 3]}
    model = FitModel(data, "glm and xgboost", params=params)
    stages = model.predict_parts(data, per_unit=True)
    mean = 0.25 * stages["glm"] + 0.75 * stages["xgboost"]
    np.testing.assert_allclose(stages["expected"], mean, rtol=1e-9)
    glm = FitModel(data, "glm")
    np.testing.assert_allclose(stages["glm"], glm.predict(data, per_unit=True), rtol=1e-9)


def test_weights_are_learned_from_unseen_rows(monkeypatch):
    """A model that memorises is perfect on its own rows, and the worst on others."""

    class Memory(Engine):
        name = "memory"

        def fit(self, task):
            rows = np.argsort(task.inputs.numeric["x"])
            seen = [task.inputs.numeric["x"][rows].tolist(), task.target[rows].tolist()]
            return Fitted(json.dumps(seen).encode(), pl.DataFrame({"importance": [1.0]}))

        def predict(self, state, inputs, encoding, objective):
            x, target = map(np.array, json.loads(state))
            return target[np.clip(np.searchsorted(x, inputs.numeric["x"]), 0, len(x) - 1)]

    monkeypatch.setitem(ENGINES, "memory", Memory())
    glm, memory = FitModel(load("gamma"), "glm and memory").meta["info"]["weights"]
    assert glm + memory == pytest.approx(1)
    assert glm > 0.85


def test_weights_stay_equal_without_evidence():
    model = FitModel(load(n=400), "glm and gam")
    assert model.meta["info"]["weights"] == [0.5, 0.5]
    assert any("no others were clearly better" in note for note in model.meta["notes"])


def test_a_useless_model_gets_little_weight():
    glm, mean = FitModel(load(), "glm and mean").meta["info"]["weights"]
    assert glm > 0.8 and mean == pytest.approx(1 - glm)  # some of the mean only shrinks the GLM


@pytest.mark.parametrize("kind", NAMES)
def test_the_best_weights_are_found(kind):
    rng = np.random.default_rng(1)
    n, objective = 20_000, Objective.named(kind)
    parts = objective.inverse_link(rng.normal(size=(n, 3)) * 0.8)
    mean = parts @ [0.7, 0.3, 0]
    target = {
        "poisson": lambda: rng.poisson(mean), "gamma": lambda: mean * rng.gamma(2, 0.5, n),
        "tweedie": lambda: mean * rng.gamma(2, 0.5, n),
        "gaussian": lambda: mean + rng.normal(size=n), "binary": lambda: rng.random(n) < mean,
    }[kind]().astype(float)  # fmt: skip
    task = Task(Inputs({}, {}, n), None, "y", target, np.ones(n), objective, None, {}, 0)
    np.testing.assert_allclose(_best_weights(task, parts), [0.7, 0.3, 0], atol=0.06)


def test_with_dates_the_latest_rows_choose_the_weights(monkeypatch):
    frame = simulate(n=2000).with_columns(
        date=pl.date_range(pl.date(2020, 1, 1), pl.date(2025, 6, 22), "1d", eager=True)[:2000]
    )
    calls = []
    original = type(find_engine("glm")).fit
    monkeypatch.setattr(
        type(find_engine("glm")), "fit",
        lambda self, task: calls.append(len(task.target)) or original(self, task),
    )  # fmt: skip
    FitModel(LoadData(frame, "y", exposure="years", time="date"), "glm and mean")
    assert calls == [1700, 2000]  # once without the latest 15%, and once on everything


# --- With the rest of the toolkit -----------------------------------------------------------------


@pytest.mark.parametrize("engine", ["glm then xgboost", "(glm then xgboost) and lightgbm"])
@pytest.mark.parametrize("kind", ["poisson", "gaussian", "binary"])
def test_everything_a_model_can_do(engine, kind, tmp_path):
    train, test, _ = SplitData(load(kind))
    params = {"xgboost.fits": 1, "limit": 0.3}
    if "lightgbm" in engine:
        params["lightgbm.fits"] = 1
    model = FitModel(train, engine, objective=kind, params=params)
    assert engine in repr(model)
    loaded = LoadModel(model.save(tmp_path / "a.model"))
    assert loaded.predict(test).equals(model.predict(test))
    assert [part.engine for part in loaded.parts] == [part.engine for part in model.parts]
    importance = model.plot_importance().table
    assert importance["importance"].sum() == pytest.approx(1)
    model.plot_effect("x", train)
    results = EvaluateModel(model, test)
    results.save_record(tmp_path / "record.md")
    for part in model.parts:
        assert part.terms.height and ("model" in part.terms.columns) == bool(part.parts)
        part.plot_importance()
        part.plot_effect("x", train)
        assert part.predict(test).len() == test.n_rows
        assert "Part of" in repr(part)


def test_the_parts_multiply_to_the_prediction():
    data = load()
    model = FitModel(data, "glm + interactions then xgboost", params=FEW)
    glm, trees = model.parts
    np.testing.assert_allclose(glm.predict(data) * trees.predict(data), model.predict(data))
    assert glm.interactions.height and glm.plot_interaction()
    assert glm.plot_effect("x")  # it is a GLM, so it needs no data


def test_a_model_inside_a_model_has_parts():
    model = FitModel(load(n=1000), "(glm then xgboost) and mean", params=FEW)
    chain, mean = model.parts
    assert [part.engine for part in chain.parts] == ["glm", "xgboost"]
    assert chain.parts[0].terms.columns == FitModel(load(n=1000), "glm").terms.columns
    assert (chain.parts[1].engine, mean.parts) == ("xgboost", [])


def test_the_same_engine_twice_has_two_names():
    params = {"xgboost.n_estimators": 10}
    model = FitModel(load(n=1000), "xgboost then xgboost", params=params)
    assert model.predict_parts(load(n=1000)).columns == ["xgboost", "then xgboost 2", "expected"]
    assert [part.terms.height for part in model.parts] == [3, 3]


def test_one_model_has_no_parts():
    model = FitModel(load(n=300), "glm")
    assert model.parts == []
    with pytest.raises(ValueError, match="one model, so it has no parts"):
        model.predict_parts(load(n=300))


@pytest.mark.parametrize("extra", ["interactions", "features", "tuning"])
@pytest.mark.parametrize("engine", ["glm then xgboost", "glm and xgboost"])
def test_what_is_added_applies_to_the_whole(engine, extra):
    data = load(n=1500)
    params = {"xgboost.fits": 1}
    if extra == "tuning":
        params["tuning"] = {"trials": 2, "ranges": {"xgboost.max_depth": (2, 4)}}
    model = FitModel(data, f"{engine} + {extra}", params=params)
    assert model.engine == engine
    assert len(model.parts) == 2
    assert not any("too few rows" in note for note in model.meta["notes"])
    if extra == "tuning":
        assert len(model.meta["tuning"]["trials"]) == 2
        assert set(model.tuned) <= {"xgboost.max_depth"}


def test_a_surface_goes_on_top():
    rng = np.random.default_rng(0)
    frame = simulate(n=3000)
    at = rng.integers(0, 100, 3000)
    places = rng.uniform([-38, 144], [-33, 151], (100, 2))
    frame = frame.with_columns(lat=places[at, 0], long=places[at, 1])
    data = LoadData(frame, "y", exposure="years", keep=["lat", "long"])
    model = FitModel(data, "glm then xgboost", params={**FEW, "spatial": "thin plate"})
    glm, trees = model.parts
    assert "lat" not in glm.features + trees.features
    together = glm.predict(data) * trees.predict(data) * model.place_effect(data.frame)
    ratio = (model.predict(data) / together).to_numpy()
    np.testing.assert_allclose(ratio, ratio[0])  # and one factor, for the total


def test_comparisons_and_the_whole_workflow(tmp_path):
    models = {
        "glm": "glm", "capped": ("glm then xgboost", {**FEW, "limit": 0.1}),
        "both": ("glm and xgboost", FEW),
    }  # fmt: skip
    comparison = CompareModels(load(), models, folds=2)
    assert set(comparison.table["model"]) == {"glm", "capped", "both", "mean"}
    assert comparison.best == "both"
    build = BuildModel(simulate(), "y", exposure="years", models={"both": models["both"]}, folds=2)
    assert "glm and xgboost" in build.model.engine
    assert "What matters most to it: " in build.explain()
    assert build.report(tmp_path / "report.html").stat().st_size > 10_000


def test_a_slow_engine_only_scores_a_sample(monkeypatch):
    asked = []
    original = Kumo.predict

    def predict(self, state, inputs, encoding, objective):
        asked.append(inputs.n_rows)
        return original(self, state, inputs, encoding, objective)

    monkeypatch.setattr(Kumo, "predict", predict)
    monkeypatch.setattr(Kumo, "checked_rows", 500)
    for engine in ("glm and kumo", "kumo then glm", "glm then kumo"):
        model = FitModel(load(n=3000), engine)
        assert model.metrics["actual_vs_expected"] == pytest.approx(1, abs=0.2)  # of a sample
    assert max(asked) <= 10_000  # its own importance scores several shuffled copies
    assert sum(size > 500 for size in asked) <= 8  # one for each fit


@pytest.fixture
def engines_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "engines_dir", tmp_path)
    yield tmp_path
    private._forget(ENGINES)  # or tests that list every engine would find these


def test_an_edited_private_engine_refits_the_combination(engines_folder):
    code = (
        "import json\nimport numpy as np\nimport polars as pl\n"
        "from modelling_toolkit.models.engines import Engine, Fitted, engine\n"
        "@engine('flat')\nclass Flat(Engine):\n"
        "    def fit(self, task):\n"
        "        return Fitted(b'{value}', pl.DataFrame({{'importance': [1.0]}}))\n"
        "    def predict(self, state, inputs, encoding, objective):\n"
        "        return np.full(inputs.n_rows, float(state))\n"
    )
    file = engines_folder / "flat.py"
    file.write_text(code.format(value="1.0"), encoding="utf-8")
    data = load(n=300)
    first = FitModel(data, "glm and flat").fingerprint
    assert FitModel(data, "glm and flat").fingerprint == first
    file.write_text(code.format(value="2.0"), encoding="utf-8")
    assert FitModel(data, "glm and flat").fingerprint != first
