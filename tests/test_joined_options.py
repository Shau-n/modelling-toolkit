"""Options that change the same prediction, used together: directions, tails and joined engines."""

import math

import numpy as np
import polars as pl
import pytest
from scipy.sparse import csr_matrix

from modelling_toolkit import (
    CompareModels,
    CompareSurvival,
    EvaluateModel,
    EvaluateSurvival,
    FitModel,
    FitSurvival,
    LoadData,
    LoadModel,
    MakeLifetimes,
    SplitData,
)
from modelling_toolkit.models.encoding import Inputs
from modelling_toolkit.models.engines import Task
from modelling_toolkit.models.limits import check_order, hold, read_limit
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.models.tails import HIGH, Tail, _one_way, _Search
from test_monotone import simulate as against
from test_monotone import wrong_way

SHARE = 0.1  # of exposure at each end, so that few rows are enough
FEW = {"xgboost.n_estimators": 30}
CHAIN, AVERAGE = "glm then xgboost", "glm and xgboost"


def simulate(bend: float, n: int = 8000, seed: int = 0) -> pl.DataFrame:
    """Counts that rise with ``x`` until its top end, where segment ``a`` bends by ``bend``."""
    rng = np.random.default_rng(seed)
    x, z, segment = rng.uniform(0, 100, n), rng.uniform(0, 100, n), rng.choice(list("abc"), n)
    top = np.clip((x - 90) / 5, 0, 1)
    mean = 0.6 * np.exp(0.005 * x + 0.3 * (segment == "b") + bend * top * (segment == "a"))
    # Another tail, whose size depends on x
    mean = mean * np.exp(1.2 * np.clip((z - 90) / 5, 0, 1) * (x < 30))
    return pl.DataFrame({"y": rng.poisson(mean), "x": x, "z": z, "segment": segment})


def load(frame: pl.DataFrame):
    return LoadData(frame, "y", keep=["x", "z", "segment"])


def ends(model) -> list[tuple[str, str | None]]:
    """The feature of each correction, and what divides it into groups."""
    found = (model.meta["tails"] or {"ends": []})["ends"]
    return [(item["feature"], item["axis"] and item["axis"][0]) for item in found]


@pytest.mark.parametrize("engine", ["glm", CHAIN, AVERAGE])
def test_tails_keep_directions_that_the_data_goes_against(engine):
    """Segment a falls at the top, and what is left there would be corrected downwards."""
    frame, params = simulate(-2.0), {"tails": {"share": SHARE}}
    params |= FEW if "xgboost" in engine else {}
    free = FitModel(load(frame), engine, params=params)
    held = FitModel(load(frame), engine, params=params, monotone={"x": "increasing"})
    assert wrong_way(free, frame, "x", "increasing") > 0.05, "or this shows nothing"
    assert wrong_way(held, frame, "x", "increasing") < 1e-6
    assert ("x", "segment") in ends(free)
    assert not {feature for feature, _ in ends(held)} & {"x"}
    assert "x" not in {by for _, by in ends(held)}  # nor may it say where other tails differ


def test_rounding_is_not_taken_for_a_correction():
    """Where only the wrong way would help, attempts end at about 1e-17, which may all agree."""
    rng, n = np.random.default_rng(0), 400
    rules, sd = _one_way(Tail("x", HIGH, [0.0, 1.0, 2.0, 3.0]), 3, {"x": 1}), np.full(3, 0.5)
    for _ in range(50):
        columns = csr_matrix(np.clip(rng.uniform(0, 3, n)[:, None] - np.arange(3), 0, 1))
        target = rng.poisson(np.exp(-columns.sum(axis=1).A1)).astype(float)
        poisson = Objective.named("poisson")
        task = Task(Inputs({}, {}, n), None, "y", target, np.ones(n), poisson, None, {}, 0)
        search = _Search(task, np.zeros(n), rng.integers(0, 5, n), None)
        tested = search.test(np.arange(n), columns, sd, rules)
        assert (tested.gain, tested.z) == (0, 0)
        assert not search.add(tested, np.arange(n), columns, sd, rules).any()


def test_a_free_tail_can_differ_by_a_feature_that_is_not_held():
    assert ("z", "x") in ends(FitModel(load(simulate(0.0)), "glm + tails"))


@pytest.mark.parametrize(("way", "flip"), [("increasing", 1), ("decreasing", -1)])
@pytest.mark.parametrize("method", ["spline", "factor"])
def test_a_tail_can_still_be_corrected_the_way_it_is_held(way, flip, method):
    """At the high end and, with ``x`` turned round, at the low end."""
    frame = simulate(1.5).with_columns(x=pl.col("x") * flip)
    params = {"tails": {"share": SHARE, "method": method}}
    held = FitModel(load(frame), "glm", params=params, monotone={"x": way})
    assert ("x", "segment") in ends(held)
    assert wrong_way(held, frame, "x", way) < 1e-6
    top = frame.filter((pl.col("x") * flip > 95) & (pl.col("segment") == "a"))
    plain = FitModel(load(frame), "glm", monotone={"x": way})
    actual = top["y"].sum()
    miss = [abs(np.log(model.predict(top).sum() / actual)) for model in (plain, held)]
    assert miss[1] < 0.6 * miss[0]


def test_the_loading_for_large_losses_does_not_differ_by_a_held_feature():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 6000)
    loss = 1000 * np.exp(0.2 * x) * rng.gamma(2, 0.5, 6000)
    huge = (x < 0.3) & (rng.uniform(size=6000) < 0.05)
    loss = np.where(huge, 50_000 * (1 + rng.pareto(3, 6000)), loss)
    frame = pl.DataFrame({"y": loss, "x": x, "z": rng.normal(size=6000)})
    data = LoadData(frame, "y", keep=["x", "z"])
    params = {"tails": {"features": False, "large_from": 20_000}}

    def groups(**options):
        model = FitModel(data, "glm", objective="gamma", params=params, **options)
        return model, [group["axis"][0] for group in model.meta["tails"]["large"]["groups"]]

    assert groups()[1] == ["x"]
    held, divided = groups(monotone={"x": "increasing"})
    assert divided == []
    assert wrong_way(held, frame, "x", "increasing") < 1e-6


@pytest.mark.parametrize("engine", [CHAIN, AVERAGE])
def test_tails_correct_a_whole_combination(engine, tmp_path):
    """After any limit, so a correction can go further from the first model than the limit does."""
    train, test, _ = SplitData(load(simulate(1.5, 12_000)))
    params = {**FEW, "xgboost.max_depth": 1, "tails": {"share": SHARE}}
    params |= {"limit": 0.05} if engine == CHAIN else {"weights": "equal"}
    model = FitModel(train, engine, params=params)
    assert ("x", "segment") in ends(model)
    assert model.metrics["actual_vs_expected"] == pytest.approx(1)
    loaded = LoadModel(model.save(tmp_path / "joined.model"))
    assert loaded.predict(test).to_list() == pytest.approx(model.predict(test).to_list())

    # The parts are what they were without tails, and only the final prediction has them
    stages = model.predict_parts(test)
    if engine == CHAIN:  # the limit comes between the last step and the tails
        first = stages["glm"].to_numpy()
        joined = np.clip(stages["then xgboost"].to_numpy(), 0.95 * first, 1.05 * first)
    else:
        joined = stages.to_numpy()[:, :2].mean(axis=1)
    added = stages["expected"].to_numpy() / joined
    top = test.frame.select((pl.col("x") > 95) & (pl.col("segment") == "a")).to_series().to_numpy()
    inside = test.frame.select(pl.col("x", "z").is_between(15, 85)).to_numpy().all(axis=1)
    assert np.median(added[top]) > 1.2 * np.median(added[inside])
    assert np.ptp(added[inside]) < 1e-9
    assert all(part.meta["tails"] is None for part in model.parts)
    assert EvaluateModel(model, test).plot_tails() is not None


def test_a_comparison_can_have_all_of_them():
    params = {**FEW, "tails": "auto", "limit": 0.1}
    models = {"glm": "glm", "all": (CHAIN, params)}
    comparison = CompareModels(
        load(simulate(-1.0, 4000)), models, folds=2, monotone={"x": "increasing"}
    )
    assert comparison.fit("all").monotone == {"x": "increasing"}


# --- Limits and directions ------------------------------------------------------------------------


def smooth(ratio):
    return 1.1 ** math.tanh(math.log(ratio) / math.log(1.1))


def fading(ratio):
    return 1 + (ratio - 1) * math.exp(-0.5 * ((ratio - 1) / 0.2) ** 2)


def late(ratio):
    """Ignores corrections until they are large, and then takes them up at once."""
    return 1 + 0.3 * min(max((ratio - 1.8) / 0.05, 0), 1)


LIMITS = {
    "plain": 0.1, "uneven": (-0.05, 0.2), "double": (-0.5, 3.0), "smooth": smooth,
    "half": lambda r: r**0.5, "late": late, "fading": fading,
}  # fmt: skip
UNSAFE = {
    "poisson": {"fading"},
    "binary": {"fading", "late"},
    "gaussian": {"fading", "late", "double", "half"},
}


@pytest.mark.parametrize("name", LIMITS)
@pytest.mark.parametrize("objective", UNSAFE)
def test_only_limits_that_could_turn_a_feature_round_are_refused(objective, name):
    """A search for cases where the first model and the correction rise, but not the result."""
    limit, kind = read_limit(LIMITS[name]), Objective.named(objective)
    rng = np.random.default_rng(0)
    rises = rng.exponential(size=(2, 40_000, 2)) * rng.choice([0, 0.01, 0.3, 3], (2, 40_000, 2))
    start = rng.normal(size=(2, 40_000, 1)) * rng.choice([0.1, 1, 4], (2, 40_000, 1))
    first, change = np.concatenate([start, start + rises[..., :1]], axis=2)
    before, after = (
        hold(kind, kind.inverse_link(first[:, i] + change[:, i]), kind.inverse_link(first[:, i]),
             limit)
        for i in (0, 1)
    )  # fmt: skip
    falls = ((before - after) / np.maximum(np.abs(before), 1e-3)).max() > 1e-6
    assert falls == (name in UNSAFE[objective])
    if falls:
        with pytest.raises(ValueError, match="cannot be used with monotone"):
            check_order(limit, kind)
    else:
        check_order(limit, kind)


@pytest.mark.parametrize("objective", ["poisson", "binary", "gaussian"])
def test_a_limit_function_keeps_directions(objective):
    frame, ways = against(objective), {"age": "increasing", "size": "decreasing"}
    data = LoadData(frame, "y", keep=[*ways, "other"])
    model = FitModel(data, CHAIN, params={**FEW, "limit": smooth}, monotone=ways)
    for feature, way in ways.items():
        assert wrong_way(model, frame, feature, way) < 1e-6


def test_a_limit_function_that_could_break_a_direction_stops_the_fit():
    data = load(simulate(0.0, 500))
    params = {**FEW, "limit": fading}
    FitModel(data, CHAIN, params=params)  # it is only refused with a direction
    with pytest.raises(ValueError, match="lower ratio for some larger corrections"):
        FitModel(data, CHAIN, params=params, monotone={"x": "increasing"})


def test_a_part_without_the_held_feature_leaves_the_other_to_keep_it():
    frame = against()
    params = {**FEW, "glm.without": "age", "limit": 0.1}
    data = LoadData(frame, "y", keep=["age", "size", "other"])
    model = FitModel(data, CHAIN, params=params, monotone={"age": "increasing"})
    assert wrong_way(model, frame, "age", "increasing") < 1e-6


def test_tails_go_on_the_whole_and_not_on_one_part():
    with pytest.raises(ValueError, match="Put the rest at the end"):
        FitModel(load(simulate(0.0, 500)), "glm + tails then xgboost")


# --- Survival models, which use the same engines --------------------------------------------------


@pytest.fixture(scope="module")
def lives():
    """Risk rises with ``size`` and then falls. A quarter are still going at the end."""
    rng = np.random.default_rng(0)
    size, other = rng.uniform(0, 1, (2, 3000))
    lasted = rng.exponential(size=3000) / (0.1 * np.exp(2 * np.sin(4 * size) + 0.5 * other))
    left = rng.uniform(2, 20, 3000)
    frame = pl.DataFrame({
        "time": np.minimum(lasted, left), "ended": lasted <= left, "size": size, "other": other,
    })  # fmt: skip
    return SplitData(MakeLifetimes(frame, time="time", ended="ended", name="lives"))


@pytest.mark.parametrize("engine", ["glm + tails", f"{CHAIN} + tails", AVERAGE])
def test_survival_models_take_joined_engines_tails_and_directions(lives, engine):
    train, test, _ = lives
    params = {**FEW, "limit": smooth} if CHAIN in engine else {}
    params |= {**FEW, "weights": "equal"} if engine == AVERAGE else {}
    ways = {"monotone": {"size": "increasing"}}
    free = FitSurvival(train, engine, params=params)
    held = FitSurvival(train, engine, params=params | ways)
    grid = test.frame.head(20).drop("size").join(
        pl.DataFrame({"size": np.linspace(0, 1, 30)}), how="cross"
    )  # fmt: skip

    def rises(model) -> float:
        """The most that the chance of still going rises along a feature that raises the risk."""
        lasting = model.predict(grid, 5.0).to_series(-1).to_numpy().reshape(20, 30)
        return np.diff(lasting, axis=1).max()

    assert rises(free) > 0.01, "or this shows nothing"
    assert rises(held) < 1e-6
    assert EvaluateSurvival(held, test).metrics


def test_survival_directions_are_checked_before_the_fit(lives):
    params = {"monotone": {"sizes": "increasing"}}
    for run in (
        lambda: FitSurvival(lives[0], "glm", params=params),
        lambda: CompareSurvival(lives[0], {"held": ("glm", params)}),
    ):
        with pytest.raises(ValueError, match="Did you mean 'size'"):
            run()
