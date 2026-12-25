import numpy as np
import polars as pl
import pytest

from modelling_toolkit import FitModel, LoadData


def term(model, feature):
    return model.terms.filter(pl.col("feature") == feature)


def test_levels_are_shrunk_as_by_buhlmann():
    """With equal groups, REML has an exact answer: credibility of 1 - within / between."""
    rng = np.random.default_rng(1)
    groups, size = 12, 50
    group = np.repeat(np.arange(groups), size)
    y = rng.normal(0, 0.3, groups)[group] + rng.normal(size=len(group))
    means = y.reshape(groups, size).mean(axis=1)
    within = y.reshape(groups, size).var(axis=1, ddof=1).mean()
    between = size * means.var(ddof=1)
    credibility = 1 - within / between
    assert 0.3 < credibility < 0.95, "otherwise the test shows little"

    names = [f"g{i}" for i in group]
    table = term(FitModel(LoadData(pl.DataFrame({"y": y, "g": names}), "y"), "gam"), "g")
    found = dict(table.select("level", "coefficient").rows())
    expected = {f"g{i}": credibility * (means[i] - means.mean()) / y.std() for i in range(groups)}
    assert found == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize("link", ["identity", "logit"])
def test_total_matches_without_rebalancing(link):
    """The average effect of a feature must move to the intercept, not vanish."""
    rng = np.random.default_rng(0)
    group = rng.choice(["a", "b", "c"], 3000, p=[0.8, 0.15, 0.05])
    y = np.select([group == "a", group == "b"], [0.1, 0.5], 0.9)
    y = y + rng.normal(size=3000) if link == "identity" else (rng.random(3000) < y).astype(int)
    model = FitModel(LoadData(pl.DataFrame({"y": y, "g": group}), "y"), "gam")
    assert model.objective.link == link
    assert model.metrics["actual_vs_expected"] == pytest.approx(1, abs=1e-3)


def test_smoothness_comes_from_the_data():
    rng = np.random.default_rng(0)
    line, wave, noise = rng.uniform(0, 1, (3, 8000))
    y = 2 * line + np.sin(7 * wave) + rng.normal(size=8000)
    frame = pl.DataFrame({"y": y, "line": line, "wave": wave, "noise": noise})
    model = FitModel(LoadData(frame, "y"), "gam")
    freedom = {name: term(model, name)["degrees_of_freedom"][0] for name in model.features}
    assert freedom["noise"] < 1 < freedom["wave"] - 3
    assert freedom["line"] == pytest.approx(1, abs=0.8)
    knots = term(model, "line")["level"].cast(pl.Float64)
    assert np.corrcoef(knots, term(model, "line")["coefficient"])[0, 1] > 0.999


def test_intervals_hold_the_truth_about_as_often_as_they_say():
    held = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        age = rng.uniform(18, 80, 4000)
        exposure = rng.uniform(0.2, 1, 4000)
        truth = np.sin(age / 12)
        claims = rng.poisson(0.3 * exposure * np.exp(truth))
        frame = pl.DataFrame({"claims": claims, "age": age, "exposure": exposure})
        curve = term(FitModel(LoadData(frame, "claims"), "gam"), "age")
        knots = curve["level"].cast(pl.Float64).to_numpy()
        relative = np.exp(np.sin(knots / 12) - np.average(truth, weights=exposure))
        held.append(curve["relativity_low"] < relative)
        held.append(curve["relativity_high"] > relative)
    share = 1 - 2 * (1 - np.mean(held))
    assert 0.88 < share <= 1


def test_long_tails_do_not_flatten_the_curve_where_the_data_is():
    """Density in people per square kilometre: most values are small, and a few are huge."""
    rng = np.random.default_rng(0)
    density = np.exp(rng.normal(5, 1.5, 6000))
    truth = np.sin(np.log(density))
    frame = pl.DataFrame({"density": density, "y": truth + rng.normal(0, 0.3, 6000)})
    predicted = FitModel(LoadData(frame, "y"), "gam").predict(frame).to_numpy()
    assert np.corrcoef(predicted, truth)[0, 1] > 0.98


def test_predictions_are_level_outside_the_training_range():
    rng = np.random.default_rng(0)
    x = rng.uniform(10, 20, 2000)
    model = FitModel(LoadData(pl.DataFrame({"x": x, "y": x + rng.normal(size=2000)}), "y"), "gam")
    low, high, *beyond = model.predict(pl.DataFrame({"x": [x.min(), x.max(), -1e6, 1e6]}))
    assert beyond == pytest.approx([low, high])


def test_awkward_columns():
    rng = np.random.default_rng(0)
    n = 1000
    gaps = rng.random(n) < 0.3
    y = rng.poisson(np.where(gaps, 1.5, 0.5))
    frame = pl.DataFrame(
        {
            "y": y,
            "constant or missing": pl.Series(np.where(gaps, np.nan, 3.0)).fill_nan(None),
            "two values": rng.integers(0, 2, n) + 0.5,
            "x": rng.normal(size=n),
        }
    )
    model = FitModel(LoadData(frame, "y"), "gam")
    missing = term(model, "constant or missing").filter(pl.col("level") == "(missing)")
    assert missing["relativity"][0] > 1.5
    assert model.predict(frame).is_finite().all()
    assert model.terms["std_error"].is_finite().all()


def test_perfectly_separated_events_keep_finite_effects():
    x = np.linspace(-1, 1, 600)
    frame = pl.DataFrame({"x": x, "y": np.where(x > 0, "yes", "no")})
    model = FitModel(LoadData(frame, "y"), "gam")
    assert model.metrics["deviance_explained"] > 0.9
    assert model.terms["coefficient"].abs().max() < 100
