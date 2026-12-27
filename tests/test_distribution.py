"""The corrected distribution that ``+ tails`` learns, and what it says about extreme results."""

import numpy as np
import polars as pl
import pytest

from chart_checks import check_layout
from modelling_toolkit import EvaluateModel, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.evaluation.curves import quantile_residuals, residuals_of
from modelling_toolkit.models.distribution import Distribution, learn_distribution
from modelling_toolkit.models.objectives import Objective

ONLY = {"tails": "distribution"}


def learn(objective, rate, mean, weight, cluster=None):
    folds = np.random.default_rng(0).integers(0, 5, len(rate))
    return learn_distribution(objective, rate, mean, weight, folds, cluster)


def simulate(name: str, wide: bool, n: int = 6000):
    """Results and what is expected of them. ``wide`` ones stray further than the objective says."""
    rng = np.random.default_rng(0)
    mean = 0.5 * np.exp(rng.normal(0, 0.4, n))
    hidden = rng.gamma(0.5, 2, n) if wide else np.ones(n)
    if name == "poisson":
        return rng.poisson(mean * hidden) * 1.0, mean
    if name == "gamma":
        return np.maximum(mean * hidden, 1e-6) * rng.gamma(3, 1 / 3, n), mean
    if name == "gaussian":
        return mean + (rng.standard_t(3, n) if wide else rng.normal(size=n)), mean
    each = np.sqrt(mean * hidden)  # power 1.5 and dispersion 1
    number = rng.poisson(2 * each)
    each = rng.gamma(np.maximum(number, 1e-9), np.maximum(each, 1e-9) / 2)
    return np.where(number > 0, each, 0), mean


@pytest.mark.parametrize("name", ["poisson", "gamma", "tweedie", "gaussian"])
def test_corrects_only_a_distribution_that_is_wrong(name):
    objective, weight = Objective.named(name), np.ones(3000)
    for wide in (False, True):
        actual, mean = simulate(name, wide)
        found, note = learn(objective, actual[::2], mean[::2], weight)
        assert found.is_corrected == wide and ("corrected" in note) == wide
    # Judged on the other half of the rows
    actual, mean = actual[1::2], mean[1::2]
    usual = Distribution.usual(objective, actual, mean, weight)
    before, after = (
        np.sort(residuals_of(each.chances(actual, mean, weight)))[-15:].mean()
        for each in (usual, found)
    )
    assert abs(after - 2.8) < min(0.35, before - 2.8)  # what a standard normal gives is 2.8
    assert (np.log(found.likelihood(actual, mean, weight)).sum()
            > np.log(usual.likelihood(actual, mean, weight)).sum())  # fmt: skip
    assert np.sum(found.chances(actual, mean, weight), axis=0) == pytest.approx(1)


def test_corrects_both_ends_when_results_are_too_close_to_expected():
    """Very low and very high counts are rarer than a Poisson gives, so it overstates both."""
    rng, n = np.random.default_rng(5), 20_000
    mean = np.exp(rng.normal(1.8, 0.3, n))
    trials = np.ceil(mean / 0.6)
    actual = rng.binomial(trials.astype(int), mean / trials) * 1.0
    poisson, ones = Objective.named("poisson"), np.ones(n // 2)
    found, _ = learn(poisson, actual[::2], mean[::2], ones)
    assert found.size < 1
    unseen = (actual[1::2], mean[1::2], ones)
    for spread, right in ((None, False), (found, True)):
        times = quantile_residuals(poisson, *unseen, spread).tails["times"]
        assert (times.is_between(0.3, 1.9) if right else times < 0.3).all()
    few, one = np.geomspace(0.05, 9, 20), np.ones(20)
    more = sum(found.chances(np.full(20, k), few, one)[2] for k in range(400))
    assert more == pytest.approx(few, rel=1e-3)


def test_an_average_that_is_out_is_not_taken_for_spread():
    """Claims that do not grow in proportion to exposure, as on French motor policies."""
    rng, n = np.random.default_rng(0), 40_000
    exposure = rng.uniform(0.02, 1, n)
    mean = 0.3 * exposure
    actual = rng.poisson(0.3 * exposure**0.4 * 0.7) * 1.0
    poisson, ones = Objective.named("poisson"), np.ones(n // 2)
    found, note = learn(poisson, actual[::2], mean[::2], ones)
    assert found.knots and not found.points and "where least is expected" in note
    unseen, expected = actual[1::2], mean[1::2]
    for part in (expected < 0.05, expected > 0.25):
        rows = (np.zeros(part.sum()), expected[part], ones[part])
        some = (unseen[part] > 0).sum()
        assert found.chances(*rows)[2].sum() == pytest.approx(some, rel=0.12)
        assert abs(Distribution(poisson).chances(*rows)[2].sum() / some - 1) > 0.2


def test_the_spread_agrees_with_how_common_each_result_is():
    """Learning that stops early leaves too many extremes, even on the rows it learned from."""
    rng, n = np.random.default_rng(1), 200_000
    mean = 0.05 * np.exp(rng.normal(0, 0.5, n))
    actual = rng.poisson(mean * rng.gamma(1, 1, n)) * 1.0
    found, _ = learn(Objective.named("poisson"), actual, mean, np.ones(n))
    for above in range(3):
        given = found.chances(np.full(n, float(above)), mean, np.ones(n))[2].sum()
        assert given == pytest.approx((actual > above).sum(), rel=0.06)


def test_rows_of_one_customer_count_once():
    """Each customer has 40 copies of one result, so 25 customers say little."""
    rng = np.random.default_rng(3)
    actual, mean = np.repeat(rng.standard_t(3, 25), 40), np.zeros(1000)
    customer, normal = np.repeat(np.arange(25), 40), Objective.named("gaussian")
    assert learn(normal, actual, mean, np.ones(1000))[0].is_corrected
    assert not learn(normal, actual, mean, np.ones(1000), customer)[0].is_corrected


def test_averages_do_not_change():
    """Even if small predictions are less certain than large ones."""
    rng, n = np.random.default_rng(0), 20_000
    mean = np.where(rng.uniform(size=n) < 0.7, 0.1, 2.0) * np.exp(rng.normal(0, 0.1, n))
    actual = rng.poisson(mean * np.where(mean < 0.5, rng.gamma(0.2, 5, n), 1)) * 1.0
    poisson, ones = Objective.named("poisson"), np.ones(n)
    found, _ = learn(poisson, actual, mean, ones)
    assert len(found.levels) > 1 and not found.knots
    few, one = np.geomspace(0.05, 3, 20), np.ones(20)
    more = sum(found.chances(np.full(20, k), few, one)[2] for k in range(1000))
    assert more == pytest.approx(few, rel=1e-3)
    amounts = Objective.named("gaussian")
    found, _ = learn(amounts, *simulate("gaussian", True), ones[:6000])
    assert np.array(found.shares) @ found.points == pytest.approx(0, abs=1e-6)


def test_too_few_rows_change_nothing():
    actual, mean = simulate("poisson", True, 200)
    found, note = learn(Objective.named("poisson"), actual, mean, np.ones(200))
    assert not found.is_corrected and "too few rows" in note


def claims(n: int = 12_000) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    x, exposure = rng.normal(size=n), rng.uniform(0.2, 1, n)
    mean = 0.3 * np.exp(0.3 * x) * exposure
    return pl.DataFrame(
        {"y": rng.poisson(mean * rng.gamma(0.5, 2, n)), "x": x, "exposure": exposure}
    )


@pytest.fixture(scope="module")
def parts():
    return SplitData(LoadData(claims(), "y", exposure="exposure", keep=["x"]))


def test_a_model_gives_the_chance_of_extreme_results(parts, tmp_path):
    train, test, _ = parts
    model, plain = FitModel(train, "glm", params=ONLY), FitModel(train, "glm")
    assert model.predict(test).to_list() == plain.predict(test).to_list()
    chance, actual = model.chance_above(test, 2), test.frame["y"]
    seen = (actual > 2).sum()
    poisson = Distribution(model.objective)
    mean, ones = plain.predict(test).to_numpy(), np.ones(len(actual))
    usual = poisson.chances(np.full(len(actual), 2), mean, ones)[2].sum()
    assert usual < 0.4 * seen and chance.sum() == pytest.approx(seen, rel=0.3)
    loaded = LoadModel(model.save(tmp_path / "wide.model"))
    assert loaded.chance_above(test.frame, 2).to_list() == pytest.approx(chance.to_list())
    assert model.chance_above(test, -1).to_list() == pytest.approx([1] * test.frame.height)
    with pytest.raises(ValueError, match="was not checked"):
        plain.chance_above(test, 2)


@pytest.mark.parametrize("size", ["page", "phone"])
def test_residuals_are_drawn_before_and_after(parts, size):
    train, test, _ = parts
    before, after = (EvaluateModel(FitModel(train, "glm", params=p), test) for p in ({}, ONLY))
    chart = after.plot_residuals(size=size)
    check_layout(chart)
    assert len(chart.panels) == 2 and "after correction" in chart.title
    # The first panel is what the same model shows without a correction
    first = chart.table.filter(distribution="Poisson").drop("distribution")
    assert first.equals(before.plot_residuals().table)


def test_a_yes_or_no_target_has_nothing_to_correct(parts):
    frame = claims(3000).select("x", y=(pl.col("y") > 0).cast(pl.Int8))
    data = LoadData(frame, "y", keep=["x"])
    assert FitModel(data, "glm + tails").meta["distribution"] is None
    with pytest.raises(ValueError, match="only one possible distribution"):
        FitModel(data, "glm", params=ONLY)


def test_amounts_are_corrected_on_their_own_scale():
    """Large units and uneven exposure, so that nothing depends on how the engine scales them."""
    rng = np.random.default_rng(0)
    n = 6000
    weight = rng.uniform(1, 3, n)
    cost = 1e6 * weight * rng.gamma(0.5, 2, n) * rng.gamma(3 * weight, 1 / (3 * weight)) + 1
    frame = pl.DataFrame({"cost": cost, "x": rng.normal(size=n), "years": weight})
    data = LoadData(frame, "cost", exposure="years", keep=["x"])
    model = FitModel(data, "glm", objective="gamma", params=ONLY)
    spread = Distribution.from_dict(model.objective, model.meta["distribution"])
    found = quantile_residuals(
        model.objective, cost, model.predict(data).to_numpy(), weight, spread
    )
    high = found.table.filter(pl.col("expected") > -2)
    assert spread.points and (high["residual"] - high["expected"]).abs().max() < 0.35
    assert model.chance_above(data, 5e6).sum() == pytest.approx((cost > 5e6).sum(), rel=0.15)
