import numpy as np
import polars as pl
import pytest

from modelling_toolkit import (
    CleanData,
    EvaluateModel,
    FitQuantiles,
    LoadData,
    LoadModel,
    SplitData,
)
from modelling_toolkit.models.engines import EXTRAS
from modelling_toolkit.models.quantiles import pinball_loss

LEVELS = [0.5, 0.9, 0.95]
NORMAL = np.array([0.0, 1.281552, 1.644854])
QUICK = {"fits": 1}


def simulate(n=6000, seed=0):
    """Claims whose spread differs by region, so that no multiple of the mean gives the tail."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n)
    region = rng.choice(["North", "South"], n)
    centre, spread = 7 + age / 40, np.where(region == "North", 0.4, 1.2)
    truth = np.exp(centre[:, None] + spread[:, None] * NORMAL)
    cost = np.exp(rng.normal(centre, spread))
    return pl.DataFrame({"Age": age, "Region": region, "Cost": cost}), truth


@pytest.fixture
def splits():
    frame, _ = simulate()
    return SplitData(CleanData(LoadData(frame, "Cost")))


def test_finds_the_true_quantiles(splits):
    model = FitQuantiles(splits[0], LEVELS)
    new, truth = simulate(4000, seed=1)
    found = model.predict(new)
    assert found.columns == ["q50", "q90", "q95"]
    for i, name in enumerate(found.columns):
        error = np.abs(np.log(found[name].to_numpy() / truth[:, i]))
        assert np.median(error) < 0.15, name
    # What drives the tail is not what drives the middle
    terms = {row["feature"]: row for row in model.terms.iter_rows(named=True)}
    assert terms["Region"]["q95"] > terms["Region"]["q50"]


@pytest.mark.parametrize("engine", ["kumo", "tabicl"])
def test_pretrained_networks_give_their_own_quantiles(engine, tmp_path):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 2, 4000)
    data = LoadData(pl.DataFrame({"x": x, "cost": np.exp(rng.normal(5 + x, 0.5))}), "cost")
    model = FitQuantiles(data, [0.0015, *LEVELS], engine=engine)
    new = pl.DataFrame({"x": np.linspace(0.1, 1.9, 50)})
    found = model.predict(new)
    assert found.columns == ["q0.15", "q50", "q90", "q95"]
    truth = np.exp(5 + new["x"].to_numpy()[:, None] + 0.5 * NORMAL)
    assert found.to_numpy()[:, 1:] == pytest.approx(truth, rel=0.25)
    assert (np.diff(found.to_numpy(), axis=1) > 0).all()
    assert model.terms.columns == ["feature", "q0.15", "q50", "q90", "q95"]
    assert LoadModel(model.save(tmp_path / "cost.model")).predict(new).equals(found)
    assert model.predict(new.head(0)).shape == (0, 4)
    with pytest.raises(ValueError, match="from 0.001 to 0.999"):
        FitQuantiles(data, 0.9995, engine=engine)
    with pytest.raises(ValueError, match="Did you mean 'kumo'"):
        FitQuantiles(data, engine="kumu")
    with pytest.raises(ValueError, match="cannot keep to monotone"):
        FitQuantiles(data, engine=engine, monotone={"x": "increasing"})


def test_evaluation_on_unseen_rows(splits):
    train, test, holdout = splits
    model = FitQuantiles(train, LEVELS, params=QUICK)
    results = EvaluateModel(model, test)
    table, actual = results.table, test.frame["Cost"].to_numpy()
    assert table["share_below"].to_list() == pytest.approx(LEVELS, abs=0.04)
    assert (table["explained"] > 0).all()
    found = model.predict(test)["q90"].to_numpy()
    gap = actual - found
    expected = np.where(gap > 0, 0.9 * gap, -0.1 * gap).mean()
    assert table["pinball_loss"][1] == pytest.approx(expected)
    assert "q90: " in repr(results)

    by_region = results.coverage_by("Region")
    assert by_region["rows"].sum() == test.n_rows
    average = (by_region["q90"] * by_region["rows"]).sum() / test.n_rows
    assert average == pytest.approx(table["share_below"][1])
    assert results.coverage_by("Age", bins=5).height == 5
    with pytest.raises(ValueError, match="Not in the data"):
        results.coverage_by("Cost")
    with pytest.raises(ValueError, match="final=True"):
        EvaluateModel(model, holdout)


def test_pinball_loss_is_lowest_at_the_quantile():
    values = np.random.default_rng(0).lognormal(0, 1, 20_000)
    guesses = np.linspace(0.5, 10, 400)
    losses = [pinball_loss(values, guess, 0.9).mean() for guess in guesses]
    assert guesses[np.argmin(losses)] == pytest.approx(np.quantile(values, 0.9), abs=0.05)


def test_quantiles_never_cross():
    rng = np.random.default_rng(0)
    frame = pl.DataFrame({"x": rng.normal(size=400), "y": rng.lognormal(size=400)})
    levels = [0.9, 0.5, 0.52, 0.51]
    found = FitQuantiles(LoadData(frame, "y"), levels, params=QUICK).predict(frame)
    assert found.columns == ["q50", "q51", "q52", "q90"]
    assert (np.diff(found.to_numpy(), axis=1) >= 0).all()


def test_saves_loads_and_reloads_from_the_cache(splits, tmp_path):
    train, test, _ = splits
    model = FitQuantiles(train, LEVELS, params=QUICK)
    again = FitQuantiles(train, LEVELS, params=QUICK)
    loaded = LoadModel(model.save(tmp_path / "cost.model"))
    raw = test.frame.drop("Cost")
    for other in (again, loaded):
        assert other.fingerprint == model.fingerprint
        assert other.predict(raw).equals(model.predict(test))
    assert FitQuantiles(train, [0.5], params=QUICK).fingerprint != model.fingerprint


@pytest.mark.parametrize("shift", [0, -3000])
def test_amounts_can_be_zero_or_negative(shift):
    frame, _ = simulate()
    none = np.random.default_rng(1).random(frame.height) < 0.2
    amounts = np.where(none, 0, frame["Cost"]) + shift
    train, test, _ = SplitData(LoadData(frame.with_columns(Cost=amounts), "Cost"))
    model = FitQuantiles(train, LEVELS, params=QUICK)
    results = EvaluateModel(model, test)
    assert results.table["share_below"].to_list() == pytest.approx(LEVELS, abs=0.05)
    assert model.predict(test)["q50"].min() >= shift


def test_exposure_is_a_feature():
    rng = np.random.default_rng(0)
    claims = rng.integers(1, 6, 5000)
    frame = pl.DataFrame({
        "Claims": claims, "Age": rng.integers(18, 80, 5000),
        "Cost": [rng.lognormal(7, 1, count).sum() for count in claims],
    })  # fmt: skip
    model = FitQuantiles(LoadData(frame, "Cost", exposure="Claims"), [0.9], params=QUICK)
    assert "Claims" in model.features
    assert any("used as a feature" in note for note in model.meta["notes"])
    found = model.predict(frame).with_columns(frame["Claims"]).group_by("Claims").mean()
    one, five = (found.filter(pl.col("Claims") == n)["q90"][0] for n in (1, 5))
    assert 1.5 < five / one < 4  # not 5, because several claims average out


def test_says_when_few_rows_are_beyond_a_level():
    frame, _ = simulate(1000)
    notes = FitQuantiles(LoadData(frame, "Cost"), [0.5, 0.99], params=QUICK).meta["notes"]
    assert [note for note in notes if "rough" in note] == [
        "Only about 10 training rows are above q99, so it is a rough estimate."
    ]


@pytest.mark.parametrize("levels", [[], [0], [90], [0.5, 1]])
def test_rejects_impossible_levels(levels, splits):
    with pytest.raises(ValueError, match="between 0 and 1"):
        FitQuantiles(splits[0], levels)


def test_rejects_what_it_cannot_fit(splits):
    train, _, holdout = splits
    for extra in EXTRAS:
        with pytest.raises(ValueError, match=f"does not take {extra}"):
            FitQuantiles(train, params={extra: "auto"})
    with pytest.raises(ValueError, match="holdout"):
        FitQuantiles(holdout)
    frame = simulate(500)[0].with_columns(Big=pl.col("Cost") > 2000)
    with pytest.raises(ValueError, match="not an amount"):
        FitQuantiles(LoadData(frame, "Big", exclude="Cost"))


def test_chooses_columns(splits):
    model = FitQuantiles(splits[0], [0.5], params={**QUICK, "without": "Region"})
    assert model.features == ["Age"]
