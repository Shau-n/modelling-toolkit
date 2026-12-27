import json

import numpy as np
import polars as pl
import pytest
from scipy.optimize import LinearConstraint, minimize
from sklearn.isotonic import IsotonicRegression

from engine_examples import EXAMPLES
from modelling_toolkit import (
    BuildModel,
    CompareModels,
    FitModel,
    FitQuantiles,
    LoadData,
    LoadModel,
)
from modelling_toolkit.models.engines import ENGINES, Engine, Fitted, engine, glm
from modelling_toolkit.models.monotone import pool
from modelling_toolkit.models.projection import POINTS, KeepsDirections

NAMED = [name for name in EXAMPLES if name != "mean"]
WAYS = {"age": "increasing", "size": "decreasing"}
SIGNS = {"increasing": 1, "decreasing": -1}


def simulate(objective: str = "poisson", n: int = 3000, seed: int = 0) -> pl.DataFrame:
    """The effect of ``age`` rises and then falls, by an amount that depends on ``region``."""
    rng = np.random.default_rng(seed)
    age, size, other = rng.uniform(18, 80, n), rng.lognormal(3, 1, n), rng.uniform(0, 1, n)
    region = rng.choice(["A", "B", "C"], n)
    effect = np.sin((age - 18) / 13) * np.where(region == "A", 1.2, 0.3) - 0.3 * np.log(size)
    effect += other * (age - 18) / 62
    target = {
        "poisson": lambda: rng.poisson(np.exp(effect)),
        "gamma": lambda: rng.gamma(2, 500 * np.exp(effect)),
        "gaussian": lambda: rng.normal(100 * effect, 50),
        "binary": lambda: np.where(rng.random(n) < 1 / (1 + np.exp(-effect)), "yes", "no"),
    }[objective]()
    frame = pl.DataFrame({"y": target, "age": age, "size": size, "other": other, "region": region})
    gaps = pl.Series(rng.random(n) < 0.05)
    return frame.with_columns(size=pl.when(gaps).then(None).otherwise("size"))


def wrong_way(model, frame: pl.DataFrame, feature: str, way: str, rows: int = 60) -> float:
    """The largest step the wrong way, on the link scale, as one feature moves and others do not."""
    values = frame[feature].drop_nulls()
    low, high = values.min(), values.max()
    # Points in the data and between them, and past both ends
    steps = np.unique(np.concatenate([
        values.sample(40, seed=1).to_numpy(), np.linspace(low - 1, high + 1, 60)
    ]))  # fmt: skip
    base = frame.head(rows).with_row_index("row").drop(feature)
    moved = base.join(pl.DataFrame({feature: steps}), how="cross").sort("row", feature)
    found = model.predict(moved)
    columns = [found] if isinstance(found, pl.Series) else found.get_columns()
    worst = 0.0
    for column in columns:
        values = column.to_numpy()
        eta = values if model.meta["objective"] == "quantile" else model.objective.link_of(values)
        falls = -SIGNS[way] * np.diff(eta.reshape(rows, len(steps)), axis=1)
        worst = max(worst, falls.max() / max(np.abs(eta).max(), 1))
    return worst


@pytest.mark.parametrize("name", NAMED)
@pytest.mark.parametrize("objective", ["poisson", "binary"])
def test_every_engine_keeps_directions_that_the_data_goes_against(name, objective, tmp_path):
    frame, params = simulate(objective), EXAMPLES[name].quick
    data = LoadData(frame, "y", keep=[*WAYS, "other"])
    free = FitModel(data, name, params=params)
    held = FitModel(data, name, params=params, monotone=WAYS)
    assert wrong_way(free, frame, "age", "increasing") > 0.01, "or this shows nothing"
    for feature, way in WAYS.items():
        assert wrong_way(held, frame, feature, way) < 1e-6
    assert held.monotone == WAYS
    assert free.monotone == {}
    assert held.metrics["deviance_explained"] > 0
    loaded = LoadModel(held.save(tmp_path / "held.model"))
    assert loaded.monotone == WAYS
    assert loaded.predict(frame).to_list() == pytest.approx(held.predict(frame).to_list())


@pytest.mark.parametrize("name", ["glm", "gam", "xgboost", "lightgbm", "neural_network"])
@pytest.mark.parametrize("objective", ["gamma", "gaussian"])
def test_amounts_keep_directions(name, objective):
    frame = simulate(objective)
    model = FitModel(LoadData(frame, "y"), name, params=EXAMPLES[name].quick, monotone=WAYS)
    for feature, way in WAYS.items():
        assert wrong_way(model, frame, feature, way) < 1e-6


@pytest.mark.parametrize("name", [name for name in NAMED if name != "ebm"])
def test_interactions_keep_directions(name):
    """Pairs that share a held feature, have two of them, or have one with a category."""
    frame = simulate()
    pairs = [("age", "region"), ("other", "age"), ("age", "size")]
    params = {**EXAMPLES[name].quick, "interactions": pairs}
    model = FitModel(LoadData(frame, "y"), name, params=params, monotone=WAYS)
    assert model.interactions.height == len(pairs)
    for feature, way in WAYS.items():
        assert wrong_way(model, frame, feature, way) < 1e-6


def test_an_interaction_can_still_make_a_held_effect_steeper():
    rng = np.random.default_rng(0)
    x, group = rng.uniform(0, 1, 6000), rng.choice(["flat", "steep"], 6000)
    y = rng.poisson(0.5 * np.exp(np.where(group == "steep", 2 * x, 0)))
    frame = pl.DataFrame({"y": y, "x": x, "group": group})
    model = FitModel(LoadData(frame, "y"), "glm + interactions", monotone={"x": "increasing"})
    ends = pl.DataFrame({"x": [0.0, 1.0] * 2, "group": ["flat"] * 2 + ["steep"] * 2})
    flat_low, flat_high, steep_low, steep_high = model.predict(ends)
    assert 1 <= flat_high / flat_low < 1.3
    assert steep_high / steep_low > 4


def test_ebm_leaves_held_features_out_of_pairs():
    data, quick = LoadData(simulate(), "y"), EXAMPLES["ebm"].quick
    model = FitModel(data, "ebm", params=quick, monotone=WAYS)
    assert model.interactions.height
    assert not set(WAYS) & {*model.interactions["first"], *model.interactions["second"]}
    with pytest.raises(ValueError, match="EBM cannot hold age"):
        FitModel(data, "ebm", params={"interactions": [("age", "other")]}, monotone=WAYS)


@pytest.mark.parametrize("name", ["glm", "gam"])
def test_a_direction_that_the_data_already_follows_changes_nothing(name):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 4000)
    frame = pl.DataFrame({"y": rng.poisson(np.exp(2 * x)), "x": x, "z": rng.normal(size=4000)})
    data = LoadData(frame, "y")
    free, held = (FitModel(data, name, monotone=ways) for ways in (None, {"x": "increasing"}))
    assert held.predict(frame).to_list() == free.predict(frame).to_list()


@pytest.mark.parametrize("objective", ["poisson", "gaussian", "binary"])
def test_the_glm_finds_the_best_curves_that_keep_the_direction(objective):
    """A general solver, given the same columns, penalty and rules, must not do better."""
    frame = simulate(objective, 1500).select("y", "age", "other")
    data = LoadData(frame, "y")
    params = {"gradient_tol": 1e-9}
    model = FitModel(data, "glm", params=params, monotone={"age": "increasing"})
    y = model.actual(frame).to_numpy() / model.meta["scale"]
    columns = [
        glm._hats(frame[name].to_numpy(), glm.place_knots(frame[name].to_numpy(), quantiles))
        for name, quantiles in (("age", glm.KNOT_QUANTILES), ("other", glm.KNOT_QUANTILES))
    ]
    x, size = np.column_stack([np.ones(len(y)), *columns]), columns[0].shape[1]
    penalty = np.append(0, np.full(x.shape[1] - 1, model.meta["info"]["alpha"]))

    def loss(found):
        mean = model.objective.inverse_link(x @ found)
        return model.objective.unit_deviance(y, mean).mean() / 2 + penalty @ found**2 / 2

    def slope(found):
        return x.T @ (model.objective.inverse_link(x @ found) - y) / len(y) + penalty * found

    rules = np.zeros((size - 1, x.shape[1]))
    rules[np.arange(size - 1), np.arange(1, size)] = -1
    rules[np.arange(size - 1), np.arange(2, size + 1)] = 1
    best = minimize(
        loss, np.zeros(x.shape[1]), jac=slope, method="SLSQP",
        constraints={"type": "ineq", "fun": lambda c: rules @ c, "jac": lambda c: rules},
        options={"ftol": 1e-14, "maxiter": 1000},
    )  # fmt: skip
    assert LinearConstraint(rules, 0).residual(best.x)[0].min() > -1e-8
    ours = model.objective.link_of(model.predict(frame).to_numpy() / model.meta["scale"])
    shift = np.log(model.meta["balance"]) if model.objective.link == "log" else 0
    assert ours - shift == pytest.approx(x @ best.x, abs=1e-3)


def test_a_direction_that_is_right_helps_on_noisy_data():
    """Rows are few and noisy, so a free model follows chance dips that a held one cannot."""
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(8):
        x, z = rng.uniform(0, 1, (2, 800))
        truth = np.exp(x + z - 1)
        frame = pl.DataFrame({"y": rng.poisson(truth), "x": x, "z": z})
        data, ways = LoadData(frame, "y"), {"x": "increasing", "z": "increasing"}
        errors = [
            np.std(
                np.log(
                    FitModel(data, "xgboost", objective="poisson", monotone=m).predict(frame)
                    / truth
                ).to_numpy()
            )
            for m in (None, ways)
        ]
        gains.append(errors[0] - errors[1])
    assert np.mean(gains) > 0
    assert np.sum(np.array(gains) > 0) >= 6


def test_warns_when_the_data_points_the_other_way():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 3000)
    frame = pl.DataFrame({"y": rng.poisson(np.exp(-2 * x)), "x": x, "z": rng.normal(size=3000)})
    model = FitModel(LoadData(frame, "y"), "glm", monotone={"x": "increasing"})
    assert any("x has almost no effect when it is held" in note for note in model.meta["notes"])


def test_pooling_matches_isotonic_regression():
    rng = np.random.default_rng(0)
    values, weight = rng.normal(size=(50, 9)), rng.uniform(0.1, 3, 9)
    expected = [
        IsotonicRegression().fit_transform(np.arange(9), row, sample_weight=weight)
        for row in values
    ]
    assert pool(values, weight) == pytest.approx(np.array(expected))
    # Correcting a second axis must leave the first in order
    grid = pool(values, weight)
    both = pool(grid.T, np.ones(50)).T
    assert np.diff(both, axis=1).min() > -1e-12


# --- Several models at once -----------------------------------------------------------------------


def test_a_comparison_shares_directions_unless_a_model_has_its_own():
    data = LoadData(simulate(), "y")
    models = {
        "held": ("glm", {}),
        "free": ("glm", {"monotone": False}),
        "own": ("glm", {"monotone": {"other": "increasing"}}),
        "no age": ("glm", {"without": "age"}),
    }
    comparison = CompareModels(data, models, folds=2, monotone=WAYS)
    asked = {
        name: params.get("monotone") for name, (_, params) in comparison.specifications.items()
    }
    assert asked == {
        "mean": None, "held": WAYS, "free": False, "own": {"other": "increasing"},
        "no age": {"size": "decreasing"},
    }  # fmt: skip
    assert comparison.fit("held").monotone == WAYS
    assert comparison.fit("free").monotone == {}
    held = comparison.frame["expected: held"].to_numpy()
    assert not np.allclose(held, comparison.frame["expected: free"].to_numpy())


def test_build_model_passes_directions_on():
    build = BuildModel(simulate(), "y", models=["glm"], folds=2, monotone=WAYS)
    assert build.model.monotone == WAYS


def test_quantiles_keep_directions():
    frame = simulate("gamma")
    model = FitQuantiles(LoadData(frame, "y"), [0.5, 0.9], params={"fits": 1}, monotone=WAYS)
    for feature, way in WAYS.items():
        assert wrong_way(model, frame, feature, way) == 0
    assert model.monotone == WAYS


# --- With what "+" adds ---------------------------------------------------------------------------


def test_tuning_keeps_directions():
    frame = simulate()
    params = {"tuning": {"trials": 2, "ranges": {"max_depth": (2, 3)}}, "n_estimators": 20}
    model = FitModel(LoadData(frame, "y"), "xgboost", params=params, monotone=WAYS)
    assert wrong_way(model, frame, "age", "increasing") < 1e-6


def test_features_are_not_made_from_held_columns():
    rng = np.random.default_rng(0)
    a, b, c = rng.uniform(1, 10, (3, 5000))
    y = rng.poisson(np.exp(a / b / 4 + a / c / 4))
    data = LoadData(pl.DataFrame({"y": y, "a": a, "b": b, "c": c}), "y")
    assert any("b" in name.split() for name in FitModel(data, "glm + features").added_features)
    model = FitModel(data, "glm + features", monotone={"b": "decreasing"})
    assert not any("b" in name.split() for name in model.added_features)
    with pytest.raises(ValueError, match="'a / b' also changes with b"):
        FitModel(data, "glm", params={"features": ["a / b"]}, monotone={"b": "decreasing"})
    # A feature can have a direction of its own
    model = FitModel(
        data, "glm", params={"features": ["a / b"], "only": ["a", "b"]},
        monotone={"a / b": "increasing"},
    )  # fmt: skip
    assert model.monotone == {"a / b": "increasing"}


def test_a_surface_cannot_have_a_direction():
    rng = np.random.default_rng(0)
    frame = pl.DataFrame({
        "y": rng.normal(size=500), "lat": rng.uniform(-38, -33, 500),
        "long": rng.uniform(144, 151, 500), "x": rng.normal(size=500),
    })  # fmt: skip
    data = LoadData(frame, "y", keep=["lat", "long"])
    with pytest.raises(ValueError, match="lat cannot also be held"):
        FitModel(data, "glm + spatial", monotone={"lat": "increasing"})


# --- Engines joined together ----------------------------------------------------------------------

JOINED = [
    ("glm then xgboost", {}),
    ("glm then xgboost", {"limit": 0.1}),
    ("glm then xgboost", {"limit": (-0.05, 0.2)}),
    ("glm then xgboost + interactions", {"limit": 0.1}),
    ("xgboost then glm", {}),
    ("glm and xgboost", {}),
    ("glm and xgboost", {"weights": [0.3, 0.7]}),
    ("(glm then xgboost) and lightgbm", {"weights": "equal"}),
]
FEW_TREES = {"xgboost.n_estimators": 30, "lightgbm.n_estimators": 30}


def few(engine, params):
    return {**{name: n for name, n in FEW_TREES.items() if name.split(".")[0] in engine}, **params}


@pytest.mark.parametrize(("name", "params"), JOINED)
@pytest.mark.parametrize("objective", ["poisson", "binary"])
def test_joined_engines_keep_directions(name, params, objective):
    """The true effect of age goes both ways, and every part is told that it may not."""
    frame = simulate(objective)
    data, params = LoadData(frame, "y", keep=[*WAYS, "other"]), few(name, params)
    free = FitModel(data, name, params=params)
    held = FitModel(data, name, params=params, monotone=WAYS)
    assert wrong_way(free, frame, "age", "increasing") > 0.01, "or this shows nothing"
    for feature, way in WAYS.items():
        assert wrong_way(held, frame, feature, way) < 1e-6
    assert held.monotone == WAYS


@pytest.mark.parametrize("name", ["glm then xgboost", "glm and xgboost"])
@pytest.mark.parametrize("objective", ["gamma", "gaussian"])
def test_joined_engines_keep_directions_for_amounts(name, objective):
    frame = simulate(objective)
    params = few(name, {"limit": 0.1} if "then" in name else {})
    model = FitModel(LoadData(frame, "y"), name, params=params, monotone=WAYS)
    for feature, way in WAYS.items():
        assert wrong_way(model, frame, feature, way) < 1e-6


def test_a_part_that_cannot_keep_a_direction_is_corrected_once(wavy):
    """The part is corrected as it predicts, and the whole is not corrected again."""
    wavy()
    frame = simulate()
    model = FitModel(LoadData(frame, "y"), "glm then wavy", monotone={"age": "increasing"})
    assert wrong_way(model, frame, "age", "increasing") < 1e-9
    assert not model._state.startswith(b"monotone ")
    assert model.parts[1]._state.startswith(b"monotone ")


def test_parts_say_which_directions_they_keep():
    params = few("glm then xgboost", {"xgboost.without": "age"})
    model = FitModel(LoadData(simulate(), "y"), "glm then xgboost", params=params, monotone=WAYS)
    glm_part, correction = model.parts
    assert glm_part.monotone == WAYS
    assert correction.monotone == {"size": "decreasing"}


def test_a_part_cannot_have_the_library_s_own_directions_as_well():
    params = {"xgboost.monotone_constraints": (1, 0, 0, 0)}
    with pytest.raises(ValueError, match="own xgboost.monotone_constraints, not both"):
        FitModel(LoadData(simulate(n=300), "y"), "glm then xgboost", params=params, monotone=WAYS)


# --- Engines from outside the toolkit -------------------------------------------------------------


@pytest.fixture
def wavy():
    """Registers an engine whose predictions go up and down, whatever it is told."""

    def register(**attributes):
        class Wavy(Engine):
            def fit(self, task):
                return Fitted(b"\n", pl.DataFrame({"feature": ["age"]}))

            def predict(self, state, inputs, encoding, objective):
                return np.exp(np.sin(inputs.numeric["age"] / 5) + inputs.numeric["other"])

        for name, value in attributes.items():
            setattr(Wavy, name, value)
        engine("wavy")(Wavy)

    yield register
    ENGINES.pop("wavy", None)


def test_your_own_engine_is_corrected(wavy):
    wavy()
    assert isinstance(ENGINES["wavy"], KeepsDirections)
    frame = simulate()
    model = FitModel(LoadData(frame, "y"), "wavy", monotone={"age": "increasing"})
    assert wrong_way(model, frame, "age", "increasing") < 1e-9
    header = json.loads(model._state.split(b"\n")[0].removeprefix(b"monotone "))
    assert [name for name, *_ in header] == ["age"]
    too_many = dict.fromkeys(["age", "size", "other"], "increasing")
    assert len(too_many) == max(POINTS)
    wider = frame.with_columns(more=pl.col("other").reverse())
    with pytest.raises(ValueError, match="can only hold 3 features"):
        FitModel(LoadData(wider, "y"), "wavy", monotone={**too_many, "more": "increasing"})


def test_a_broken_promise_stops_the_fit(wavy):
    wavy(keeps_directions=True)
    with pytest.raises(RuntimeError, match="age increasing, but on some rows it goes the other"):
        FitModel(LoadData(simulate(), "y"), "wavy", monotone={"age": "increasing"})


# --- Mistakes -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ways", "message"),
    [
        ({"agee": "increasing"}, "Did you mean 'age'"),
        ({"age": "increase"}, "Did you mean 'increasing'"),
        ({"age": 1}, "must be 'increasing' or 'decreasing'"),
        (["age"], "must be a dictionary"),
        ({"region": "increasing"}, "region is a category"),
    ],
)
def test_explains_mistakes(ways, message):
    data = LoadData(simulate(n=300), "y")
    with pytest.raises(ValueError, match=message):
        FitModel(data, "glm", monotone=ways)
    with pytest.raises(ValueError, match=message):
        CompareModels(data, ["glm"], monotone=ways, folds=2)


def test_explains_directions_that_a_model_could_not_keep():
    data = LoadData(simulate(n=300), "y")
    with pytest.raises(ValueError, match="age, which this model does not use"):
        FitModel(data, "glm", params={"without": "age", "monotone": {"age": "increasing"}})
    params = {"monotone_constraints": [1, 0, 0, 0]}
    with pytest.raises(ValueError, match="not both"):
        FitModel(data, "xgboost", params=params, monotone=WAYS)
    with pytest.raises(ValueError, match="l1_ratio=0"):
        FitModel(data, "glm", params={"l1_ratio": 0.5, "alpha": 1e-4}, monotone=WAYS)
