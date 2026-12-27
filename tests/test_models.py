import sys
from functools import partial
from pkgutil import resolve_name

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import PoissonRegressor

from engine_examples import EXAMPLES
from modelling_toolkit import (
    CleanData,
    Dataset,
    FitModel,
    LoadData,
    LoadModel,
    Model,
    SplitData,
    settings,
)
from modelling_toolkit.core import cache
from modelling_toolkit.models import boosting, engines, pretrained
from modelling_toolkit.models.encoding import encode, learn_encoding
from modelling_toolkit.models.engines import ebm, glm, iblm
from modelling_toolkit.models.objectives import infer_objective

ENGINES = [engine for engine in EXAMPLES if engine != "mean"]
BOOSTING = ["xgboost", "lightgbm", "catboost"]
REAL_NETWORK = pretrained._network  # before no_downloads in conftest.py replaces it


def simulate(objective: str, n: int = 6000) -> tuple[pl.DataFrame, np.ndarray]:
    """Data with a known mean that bends in ``age`` and differs by ``region``."""
    rng = np.random.default_rng(3)
    age = rng.uniform(18, 80, n)
    region = rng.choice(["A", "B", "C"], n, p=[0.5, 0.3, 0.2])
    effect = 0.8 * np.abs(age - 45) / 35 + np.select([region == "B", region == "C"], [0.5, -0.5])
    exposure = rng.uniform(0.2, 1, n)
    mean = {"gaussian": 100 * effect, "binary": 1 / (1 + np.exp(-(3 * effect - 1)))}.get(
        objective, 0.3 * np.exp(effect)
    )
    if objective == "poisson":
        target = rng.poisson(mean * exposure)
    elif objective == "gamma":
        mean = mean * 5000
        target = rng.gamma(2, mean / 2)
    elif objective == "tweedie":
        claims = rng.poisson(mean)
        target = np.array([rng.gamma(2, 500, k).sum() for k in claims])
        mean = mean * 1000
    elif objective == "gaussian":
        target = rng.normal(mean, 20)
    else:
        target = np.where(rng.random(n) < mean, "yes", "no")
    data = {"y": target, "age": age, "region": region}
    if objective == "poisson":
        data["exposure"] = exposure
    return pl.DataFrame(data), mean


def explained(model: Model, test: Dataset) -> float:
    """The share of deviance explained on rows that the model has not seen."""
    weight = test.frame[model.exposure].to_numpy() if model.exposure else np.ones(test.n_rows)
    actual = model.actual(test.frame).to_numpy() / weight
    expected = model.predict(test, per_unit=True).to_numpy()
    average = np.full_like(expected, np.average(actual, weights=weight))
    deviance = model.objective.deviance
    return 1 - deviance(actual, expected, weight) / deviance(actual, average, weight)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("objective", ["poisson", "gamma", "tweedie", "gaussian", "binary"])
def test_recovers_the_true_mean_for_every_objective(engine, objective):
    frame, truth = simulate(objective)
    model = FitModel(LoadData(frame, "y"), engine, params=EXAMPLES[engine].quick)
    assert model.objective.name == objective
    rate = model.predict(frame, per_unit=True).to_numpy()
    assert np.corrcoef(rate, truth)[0, 1] > EXAMPLES[engine].accuracy
    tolerance = 0.1 if engines.ENGINES[engine].matches_total else 0.01
    assert model.metrics["actual_vs_expected"] == pytest.approx(1, abs=tolerance)
    assert model.metrics["deviance_explained"] > 0


def test_glm_matches_scikit_learn(policies):
    """An independent solver on the same design must give the same predictions."""
    frame = policies.with_columns(pl.col("Density").fill_null(100.0))
    data = LoadData(frame, "ClaimNb", exclude="Country")
    model = FitModel(data, "glm", params={"gradient_tol": 1e-9})
    design = [
        glm._hats(frame[name].to_numpy().astype(float), glm.place_knots(frame[name].to_numpy(), q))
        for name, q in (("DrivAge", glm.KNOT_QUANTILES), ("Density", glm.KNOT_QUANTILES))
    ]
    design += [
        (frame["Region"] == level).to_numpy()[:, None] for level in ("North", "South", "East")
    ]
    weight = frame["Exposure"].to_numpy()
    reference = PoissonRegressor(alpha=model.meta["info"]["alpha"], tol=1e-9, max_iter=5000)
    x = np.column_stack(design).astype(float)
    reference.fit(x, frame["ClaimNb"].to_numpy() / weight, sample_weight=weight)
    ours = model.predict(frame, per_unit=True).to_numpy()
    assert ours == pytest.approx(reference.predict(x), rel=1e-4)


def test_glm_relativities_match_one_way_rates_without_the_prior():
    frame, _ = simulate("poisson")
    data = LoadData(frame.drop("age"), "y")
    terms = FitModel(data, "glm", params={"prior_sd": 1e4, "gradient_tol": 1e-10}).terms
    totals = frame.group_by("region").agg(pl.col("y").sum() / pl.col("exposure").sum())
    rates = dict(totals.rows())
    for level, relativity in terms.select("level", "relativity").rows():
        assert relativity == pytest.approx(rates[level] / rates["A"], rel=1e-4)
    assert terms["exposure_share"].sum() == pytest.approx(1)


def test_prior_pulls_thin_levels_towards_the_average():
    rng = np.random.default_rng(0)
    region = np.array(["big"] * 5000 + ["other"] * 5000 + ["tiny"] * 5)
    y = np.append(rng.poisson(0.2, 10_000), [2, 2, 2, 2, 2])
    data = LoadData(pl.DataFrame({"y": y, "region": region, "x": rng.normal(size=10_005)}), "y")
    terms = FitModel(data, "glm", params={"prior_sd": 0.3}).terms
    tiny = terms.filter(pl.col("level") == "tiny")["relativity"][0]
    assert 1 < tiny < 3, "the raw relativity is 10"


@pytest.mark.parametrize("engine", ENGINES)
def test_scores_imperfect_new_data(engine, policies, monkeypatch, capsys):
    train, test, _ = SplitData(CleanData(LoadData(policies, "ClaimNb")))
    model = FitModel(train, engine, params=EXAMPLES[engine].quick)
    raw = policies.filter(pl.col("IDpol").is_in(test.frame["IDpol"].implode()))
    expected = model.predict(test)
    assert model.predict(raw).to_numpy() == pytest.approx(expected.to_numpy()), "raw = cleaned"
    assert model.predict(raw.to_pandas()).to_numpy() == pytest.approx(expected.to_numpy())
    assert (
        model.predict(raw.select(reversed(raw.columns))).to_list() == model.predict(raw).to_list()
    )

    monkeypatch.setattr(settings, "verbose", True)
    awkward = raw.drop("Density", "ClaimNb").with_columns(
        Region=pl.lit("Atlantis"),
        DrivAge=pl.when(pl.col("DrivAge") > 80).then(pl.lit("old")).otherwise(
            pl.col("DrivAge").cast(pl.String)
        ),
    )  # fmt: skip
    scored = model.predict(awkward)
    messages = capsys.readouterr().out
    assert scored.is_finite().all() and (scored > 0).all()
    for part in ("absent, so treated as missing: Density", "levels not seen", "not numbers"):
        assert part in messages

    unit = model.predict(raw.drop("Exposure"))
    assert "1 was assumed" in capsys.readouterr().out
    assert unit.to_list() == model.predict(raw, per_unit=True).to_list()


@pytest.mark.parametrize("engine", ENGINES)
def test_models_reload_and_travel(engine, policies, tmp_path, monkeypatch):
    data = CleanData(LoadData(policies, "ClaimNb"))
    first = FitModel(data, engine, params=EXAMPLES[engine].quick)
    assert (
        FitModel(data, engine, params=EXAMPLES[engine].quick, seed=1).fingerprint
        != first.fingerprint
    )
    monkeypatch.setattr(type(engines.ENGINES[engine]), "fit", None)
    again = FitModel(data, engine, params=EXAMPLES[engine].quick)
    travelled = LoadModel(first.save(tmp_path / "out" / "claims.model"))
    for copy in (again, travelled):
        assert repr(copy) == repr(first)
        assert copy.terms.equals(first.terms)
        assert copy.predict(policies).to_list() == first.predict(policies).to_list()


@pytest.mark.parametrize("engine", ["lightgbm", "catboost"])
def test_other_boosting_libraries_stop_early_and_repeat(engine, policies):
    train = SplitData(CleanData(LoadData(policies, "ClaimNb")))[0]
    first, again = (FitModel(train, engine, force=True) for _ in range(2))
    assert 0 < first.meta["info"]["trees"] < 1000
    assert np.isfinite(first.meta["info"]["validation_loss"])
    assert first.predict(policies).to_list() == again.predict(policies).to_list()
    assert first.terms["importance"].sum() == pytest.approx(1)
    assert set(first.terms["feature"]) == set(first.features)


def test_catboost_stays_sensible_on_rare_counts():
    """Published settings with almost no leaf penalty gave a test deviance 9 times the average's."""
    rng = np.random.default_rng(0)
    frame = pl.DataFrame({f"x{i}": rng.normal(size=20_000) for i in range(4)}).with_columns(
        Exposure=pl.Series(rng.uniform(0.01, 1, 20_000)),
        ClaimNb=pl.Series(rng.poisson(0.02, 20_000)),
    )
    train, test, _ = SplitData(CleanData(LoadData(frame, "ClaimNb")))
    assert explained(FitModel(train, "catboost"), test) > -0.05


@pytest.mark.parametrize("engine", BOOSTING)
def test_fits_with_different_seeds_are_averaged(engine, tmp_path):
    frame, _ = simulate("gaussian", 1000)
    data = LoadData(frame, "y")
    both = FitModel(data, engine, params={"n_estimators": 20, "fits": 2}, seed=1)
    alone = [FitModel(data, engine, params={"n_estimators": 20}, seed=s) for s in (1, 2)]
    expected = np.mean([model.predict(frame).to_numpy() for model in alone], axis=0)
    assert both.predict(frame).to_numpy() == pytest.approx(expected)
    assert alone[0].predict(frame).to_list() != alone[1].predict(frame).to_list()
    assert both.terms["importance"].sum() == pytest.approx(1)
    travelled = LoadModel(both.save(tmp_path / "m"))
    assert travelled.predict(frame).to_list() == both.predict(frame).to_list()


@pytest.mark.parametrize(
    ("engine", "library"),
    [
        ("xgboost", "xgboost.train"),
        ("iblm", "xgboost.train"),
        ("lightgbm", "lightgbm.train"),
        ("catboost", "catboost.CatBoost.fit"),
    ],
)
def test_trees_are_only_fitted_again_when_every_fit_leaves_out_the_same_rows(
    engine, library, monkeypatch
):
    """That is one fit alone, or any number with dates, when the latest rows are left out."""
    monkeypatch.setattr(boosting, "MANY_ROWS", 600)
    frame, _ = simulate("gaussian", 600)
    days = pl.date_range(pl.date(2024, 1, 1), pl.date(2025, 8, 22), eager=True)
    dated = frame.with_columns(date=days)
    calls = []
    train = resolve_name(library)
    monkeypatch.setattr(library, lambda *a, **k: calls.append(1) or train(*a, **k))
    for data, fits, expected in ((frame, 2, 2), (frame, 1, 2), (dated, 2, 4)):
        calls.clear()
        model = FitModel(LoadData(data, "y"), engine, params={"fits": fits})
        assert (model.meta["info"].get("fits", 1), len(calls)) == (fits, expected)
    monkeypatch.setattr(boosting, "MANY_ROWS", 601)
    calls.clear()
    FitModel(LoadData(frame, "y"), engine, params={"fits": 2}, force=True)
    assert len(calls) == 4, "on little data, every row is worth a second fit"


def test_boosting_averages_five_fits_unless_trees_are_fixed():
    frame, _ = simulate("gaussian", 1000)
    data = LoadData(frame, "y")
    assert FitModel(data).meta["info"]["fits"] == 5
    assert "fits" not in FitModel(data, params={"n_estimators": 5}).meta["info"]
    for wrong in (0, 2.5):
        with pytest.raises(ValueError, match="fits must be"):
            FitModel(data, params={"fits": wrong})


def test_missing_optional_library_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    with pytest.raises(ImportError, match="--extra boosting"):
        engines.require("lightgbm")


@pytest.mark.parametrize("package", ["torch", "tabm"])
def test_upgrading_any_library_of_an_engine_refits(package, policies, monkeypatch):
    data, params = LoadData(policies, "ClaimNb"), EXAMPLES["tabm"].tiny
    before = FitModel(data, "tabm", params=params)
    original = cache.version
    monkeypatch.setattr(cache, "version", lambda n: "999" if n == package else original(n))
    assert FitModel(data, "tabm", params=params).fingerprint != before.fingerprint


def test_early_stopping_is_reproducible_and_stops(policies):
    data = CleanData(LoadData(policies, "ClaimNb"))
    first = FitModel(data)
    assert first.meta["info"]["trees"] < 1000
    assert (
        FitModel(data, force=True).predict(policies).to_list() == first.predict(policies).to_list()
    )


@pytest.mark.parametrize("column", ["accident_year", "policy_id"])
def test_early_stopping_respects_time_and_groups(column):
    rng = np.random.default_rng(0)
    values = {
        "accident_year": rng.integers(2015, 2024, 3000),
        "policy_id": rng.integers(0, 999, 3000),
    }
    x = rng.normal(size=3000)
    data = LoadData(
        pl.DataFrame({column: values[column], "x": x, "y": x + rng.normal(size=3000)}), "y"
    )
    from modelling_toolkit.models.fit import validation_rows

    train, _, _ = SplitData(data)
    folds = [validation_rows(train, train.frame, 42, fold) for fold in range(5)]
    rows = folds[0]
    if column == "accident_year":
        assert all((fold == rows).all() for fold in folds), "always the latest rows"
    else:
        assert (np.sum(folds, axis=0) == 1).all(), "each row is in one fold"
    inside, outside = (set(train.frame[column].filter(pl.Series(r))) for r in (rows, ~rows))
    assert not inside & outside
    assert 0.05 < rows.mean() < 0.3
    if column == "accident_year":
        assert min(inside) > max(outside)


@pytest.mark.parametrize("target", ["count", "y"])
def test_a_column_may_be_called_count(target):
    rng = np.random.default_rng(0)
    values = {"y": rng.integers(0, 300, 600), "x": rng.normal(size=600)}
    frame = pl.DataFrame({**values, "kind": rng.choice(["a", "b"], 600)})
    frame = frame.rename({"y": "count"} if target == "count" else {"kind": "count"})
    model = FitModel(CleanData(LoadData(frame, target)), "glm")
    assert model.predict(frame).is_finite().all()


def test_severity_uses_the_claim_count_as_exposure():
    rng = np.random.default_rng(0)
    count = rng.integers(1, 4, 3000)
    kind = rng.choice(["a", "b"], 3000)
    cost = rng.gamma(2.0 * count, np.where(kind == "a", 500, 1000))
    data = LoadData(
        pl.DataFrame({"cost": cost, "claims": count, "kind": kind}), "cost", exposure="claims"
    )
    model = FitModel(data, "glm")
    assert model.objective.name == "gamma"
    rates = model.predict(pl.DataFrame({"kind": ["a", "b"]}), per_unit=True)
    assert rates.to_list() == pytest.approx([1000, 2000], rel=0.05)


@pytest.mark.parametrize(
    ("values", "exposure", "expected"),
    [
        ([0, 1, 0, 1], False, "binary"),
        ([0, 1, 0, 1], True, "poisson"),
        ([0, 1, 2, 0], False, "poisson"),
        ([-1.0, 2.0, 3.0], False, "gaussian"),
        ([0.0] * 9 + [1234.5, 99.5], False, "tweedie"),
        ([0] * 9 + [12345, 678], False, "tweedie"),
        ([1.5] * 9 + [900.0, 2.5], False, "gamma"),
        ([10.0, 11.0, 12.0], False, "gaussian"),
        ([True, False], False, "binary"),
        ([1, 2, 1, 2], False, "binary"),
        ([-1, 1, 1], False, "binary"),
        ([1, 2, 1, 2], True, "binary"),
        ([0, 2, 0, 2], True, "poisson"),
        ([0] * 30 + [1] * 10 + [2] * 5, False, "poisson"),
        ([1, 2, 3, 4] * 10, True, "gaussian"),
    ],
)
def test_objective_inference(values, exposure, expected):
    assert infer_objective(pl.Series("y", values), exposure)[0] == expected


@pytest.mark.parametrize("values", [[1, 2, 3], [0, 1, 2], [-1, 0, 1], [1.0, 2.0, 5.0]])
def test_possible_class_codes_need_a_decision(values):
    target = pl.Series("grade", values * 20)
    with pytest.raises(ValueError, match="grade has 3 whole-number values.*Pass objective="):
        infer_objective(target, False)
    x = np.random.default_rng(0).normal(size=60)
    data = LoadData(pl.DataFrame({"grade": target, "x": x}), "grade")
    assert FitModel(data, "glm", objective="gaussian").objective.name == "gaussian"


def test_many_evenly_common_codes_need_a_decision_but_amounts_do_not():
    texture = list(range(1, 12))  # 11 classes, as in OpenML 40499
    letters = list(range(26))
    for classes in (texture, letters):
        with pytest.raises(ValueError, match="could be classes"):
            infer_objective(pl.Series("y", classes * 100), False)
    ages = np.random.default_rng(0).normal(45, 6, 5000).round().astype(int)
    assert len(set(ages)) > 11
    assert infer_objective(pl.Series("y", ages), False)[0] == "gaussian"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("codes", [(1, 2), (-1, 1), (4.0, 7.0)])
def test_numeric_class_codes_match_a_yes_no_target(engine, codes, tmp_path):
    frame, _ = simulate("binary")
    reference = FitModel(LoadData(frame, "y"), engine, params=EXAMPLES[engine].quick)
    low, high = codes
    coded = frame.with_columns(y=pl.when(pl.col("y") == "yes").then(high).otherwise(low))
    model = FitModel(LoadData(coded, "y"), engine, params=EXAMPLES[engine].quick)
    assert model.objective.name == "binary"
    assert any(f"is '{high:g}'" in note for note in model.meta["notes"])
    assert model.predict(frame).to_list() == pytest.approx(reference.predict(frame).to_list())
    reloaded = LoadModel(model.save(tmp_path / "m"))
    expected = reloaded.predict(coded).sum()
    assert reloaded.actual(coded).sum() / expected == pytest.approx(1, abs=0.01)


def test_clear_errors(policies):
    data = LoadData(policies, "ClaimNb")
    with pytest.raises(ValueError, match="No engine"):
        FitModel(data, "magic")
    with pytest.raises(ValueError, match="no target"):
        FitModel(LoadData(policies))
    with pytest.raises(ValueError, match="needs a positive target"):
        FitModel(data, "glm", objective="gamma")
    with pytest.raises(ValueError, match="holdout"):
        FitModel(SplitData(data)[2])
    with pytest.raises(ValueError, match="3 classes"):
        FitModel(LoadData(policies, "Region"))


# --- Data outside the training range ------------------------------------------------------------


def range_notes(fitted, frame):
    return [note for note in fitted.score(frame)[1] if "in training" in note]


@pytest.fixture
def on_policies(policies):
    return FitModel(LoadData(policies, "ClaimNb"), "glm")


def test_values_outside_the_training_range_are_reported(on_policies, policies):
    in_months = policies.with_columns(pl.col("DrivAge") * 12)
    (note,) = range_notes(on_policies, in_months)
    assert note.startswith("DrivAge: 4,000 rows are above 89")
    (note,) = range_notes(on_policies, policies.head(1).with_columns(DrivAge=pl.lit(-1)))
    assert note.startswith("DrivAge: 1 rows are below 18")


def test_values_outside_are_treated_like_the_nearest(on_policies, policies):
    row = policies.head(1)
    ages = [on_policies.predict(row.with_columns(DrivAge=pl.lit(age)))[0] for age in (89, 500)]
    assert ages[0] == ages[1]


def test_new_rows_from_the_same_source_rarely_warn():
    """200 samples, each with two ends to check, at a rate of 1 in 1,000."""
    rng = np.random.default_rng(0)
    warned = 0
    for _ in range(200):
        train = pl.DataFrame({"x": rng.normal(size=300), "y": rng.normal(size=300)})
        encoding, _ = learn_encoding(train, ["x"])
        warned += len(encode(pl.DataFrame({"x": rng.normal(size=300)}), encoding)[1])
    assert warned <= 4


def test_missing_values_are_not_outside_the_range(on_policies, policies):
    assert range_notes(on_policies, policies.with_columns(DrivAge=pl.lit(None, pl.Int64))) == []


@pytest.mark.parametrize("engine", ["glm", "iblm", "gam", "xgboost"])
def test_numbers_too_close_to_zero_are_read_as_zero(engine):
    """Corrupt values can be near 1e-312, where dividing by the gap between two overflows."""
    frame, _ = simulate("gaussian", 600)
    tiny = np.arange(600) * 1e-314
    clean = frame.with_columns(mixed=pl.Series(np.where(tiny < 3e-312, 0, 5.0)))
    odd = frame.with_columns(
        mixed=pl.Series(np.where(tiny < 3e-312, tiny, 5.0)), account=pl.Series(tiny)
    )
    model, plain = (FitModel(LoadData(data, "y"), engine) for data in (odd, clean))
    assert (
        "account: left out, because every value is zero or too close to it." in model.meta["notes"]
    )
    np.testing.assert_allclose(model.predict(odd), plain.predict(clean))


def test_gaps_stay_gaps_beside_numbers_too_close_to_zero():
    frame = pl.DataFrame({"x": [None, 1e-312, -1e-312, 1e-99, 2.0]})
    encoding, _ = learn_encoding(frame, ["x"])
    values = encode(frame, encoding)[0].numeric["x"]
    np.testing.assert_array_equal(values, [np.nan, 0, 0, 1e-99, 2])


# --- Bayesian network, EBM and pretrained model ---------------------------------------------------


@pytest.fixture
def chain():
    """``cause`` drives ``link``, which drives the target. ``noise`` does nothing."""
    rng = np.random.default_rng(0)
    cause = rng.choice(["a", "b"], 8000)
    link = np.where(rng.random(8000) < 0.9, cause, "c")
    y = rng.random(8000) < np.select([link == "a", link == "b"], [0.1, 0.4], 0.8)
    noise = rng.choice(["x", "y", "z"], 8000)
    frame = {"y": y.astype(int), "cause": cause, "link": link, "noise": noise}
    return pl.DataFrame(frame)


def test_bayesian_network_matches_the_true_chances(chain):
    model = FitModel(LoadData(chain, "y"), "bayesian_network")
    assert "noise" not in model.features or "noise" not in model.terms["feature"]
    found = chain.with_columns(p=model.predict(chain)).group_by("link").agg(pl.col("p").mean())
    assert dict(found.rows()) == pytest.approx({"a": 0.1, "b": 0.4, "c": 0.8}, abs=0.03)


def test_bayesian_network_uses_the_edges_it_is_given(chain, monkeypatch, capsys):
    data = LoadData(chain, "y")
    edges = [("cause", "link"), ("y", "link"), ("when", "y")]  # there is no column called when
    model = FitModel(data, "bayesian_network", params={"edges": edges})
    assert model.terms.select("feature", "depends_on").rows() == [("link", "cause")]
    behind = FitModel(
        data, "bayesian_network", params={"edges": [("cause", "link"), ("link", "y")]}
    )
    assert behind.terms.select("feature", "depends_on").rows() == [("link", "")]
    monkeypatch.setattr(settings, "verbose", True)
    alone = FitModel(data, "bayesian_network", params={"edges": [("cause", "link")]})
    assert "No edge touches y" in capsys.readouterr().out
    assert alone.predict(chain).to_numpy() == pytest.approx(chain["y"].mean(), rel=1e-6)


def test_ebm_predicts_as_its_own_library_does(policies, monkeypatch):
    """The toolkit scores from a table of numbers, without a pickled model."""
    fitted = []
    original = ebm._state
    monkeypatch.setattr(ebm, "_state", lambda m, n: fitted.append(m) or original(m, n))
    data = LoadData(policies, "ClaimNb")
    model = FitModel(data, "ebm")
    inputs, _ = encode(policies, model.encoding)
    ours = model.predict(policies, per_unit=True).to_numpy() / model.meta["balance"]
    assert ours == pytest.approx(fitted[0].predict(ebm._array(inputs)))
    curve = model.terms.filter(pl.col("feature") == "Region")
    assert set(curve["level"].drop_nulls()) == {"North", "South", "East"}
    assert curve["exposure_share"].sum() == pytest.approx(1)


def crossing(n: int = 20_000) -> pl.DataFrame:
    """``age`` works in opposite directions in two regions, and ``fuel`` acts alone."""
    rng = np.random.default_rng(0)
    age, exposure = rng.uniform(18, 80, n), rng.uniform(0.2, 1, n)
    north, diesel = rng.random(n) < 0.5, rng.random(n) < 0.4
    rate = 0.3 * np.exp(np.where(north, 1, -1) * (age - 49) / 31 + 0.4 * diesel)
    return pl.DataFrame(
        {
            "claims": rng.poisson(rate * exposure),
            "exposure": exposure,
            "age": age,
            "region": np.where(north, "North", "South"),
            "fuel": np.where(diesel, "diesel", "petrol"),
        }
    )


def test_iblm_learns_what_the_glm_misses_and_shows_where():
    train, test, _ = SplitData(LoadData(crossing(), "claims"))
    glm, iblm = (explained(FitModel(train, name), test) for name in ("glm", "iblm"))
    assert iblm > glm + 0.05
    terms = FitModel(train, "iblm").terms
    spread = terms.select("feature", wide=pl.col("varies_to") / pl.col("varies_from"))
    widest = dict(spread.group_by("feature").agg(pl.col("wide").max()).rows())
    assert min(widest["age"], widest["region"]) > 1.5 > 1.2 > widest["fuel"]


def test_iblm_starts_from_the_glm_and_its_corrections_add_up():
    """The GLM's relativity and each SHAP value multiply to the prediction."""
    frame = crossing(4000).with_columns(age=pl.when(pl.col("age") > 25).then("age"))
    data = LoadData(frame, "claims")
    model = FitModel(data, "iblm", params={"prior_sd": 0.5})
    plain = FitModel(data, "glm", params={"prior_sd": 0.5})
    before = plain.terms["relativity"].to_numpy()
    assert model.terms["glm_relativity"].to_numpy() == pytest.approx(before)
    assert model.terms["level"].to_list() == plain.terms["level"].to_list()
    assert model.terms.filter("is_base")["relativity"].to_list() == [1, 1, 1]

    inputs, _ = encode(frame, model.encoding)
    trees = model._state.split(b"\n", 1)[1]
    shap = iblm._corrections(trees, inputs, model.encoding, by_feature=True)
    start = plain.predict(frame, per_unit=True).to_numpy() / plain.meta["balance"]
    ours = model.predict(frame, per_unit=True).to_numpy() / model.meta["balance"]
    assert ours == pytest.approx(start * np.exp(shap.sum(axis=1)), rel=1e-5)

    fuel, weight = frame["fuel"].to_numpy(), frame["exposure"].to_numpy()
    average = {
        level: np.average(shap[fuel == level, 2], weights=weight[fuel == level])
        for level in ("diesel", "petrol")
    }
    row = model.terms.filter(pl.col("level") == "diesel").to_dicts()[0]
    expected = row["glm_relativity"] * np.exp(average["diesel"] - average["petrol"])
    assert model.encoding.features[2] == "fuel"
    assert row["relativity"] == pytest.approx(expected)


def test_kumo_learns_the_claim_rate_for_each_unit_of_exposure():
    """Policies with little exposure are common in one region, so counting policies misleads."""
    rng = np.random.default_rng(0)
    short = rng.random(40_000) < 0.5
    exposure = np.where(short, 0.1, 1.0)
    region = np.where(short, "short", "long")
    claims = rng.poisson(np.where(short, 0.2, 0.05) * exposure)
    frame = pl.DataFrame(
        {"claims": claims, "exposure": exposure, "region": region, "x": rng.random(40_000)}
    )
    data = LoadData(frame, "claims", exposure="exposure")
    model = FitModel(data, "kumo", params={"rows": 20_000})
    rates = frame.with_columns(rate=model.predict(frame, per_unit=True))
    means = dict(rates.group_by("region").agg(pl.col("rate").mean()).rows())
    assert means["short"] / means["long"] == pytest.approx(4, rel=0.2)


@pytest.mark.parametrize("target", ["claimed", "claims"])
def test_kumo_is_right_whichever_order_the_library_returns_the_classes_in(target):
    rng = np.random.default_rng(0)
    x = rng.random(2000)
    claims = rng.poisson(np.where(x > 0.5, 0.6, 0.05))
    claimed = np.where(claims > 0, "yes", "no")
    data = LoadData(
        pl.DataFrame({"x": x, target: claimed if target == "claimed" else claims}), target
    )
    for seed in range(6):
        low, high = FitModel(data, "kumo", seed=seed).predict(pl.DataFrame({"x": [0.2, 0.8]}))
        assert high > 3 * low, seed


def test_kumo_matches_the_total_when_exposure_varies_widely():
    """Rows with long exposure are nearly all in the sample, so those outside it are not typical."""
    rng = np.random.default_rng(0)
    long = rng.random(30_000) < 0.05
    exposure = np.where(long, 50.0, 0.1)
    claims = rng.poisson(np.where(long, 0.02, 0.1) * exposure)
    kind = np.where(long, "fleet", "private")
    frame = pl.DataFrame({"claims": claims, "exposure": exposure, "kind": kind})
    model = FitModel(LoadData(frame, "claims", exposure="exposure"), "kumo", params={"rows": 5000})
    assert model.predict(frame).sum() == pytest.approx(claims.sum(), rel=0.1)


def test_pretrained_networks_treat_values_outside_the_training_range_as_its_ends():
    """Checked on what reaches the network, because the trees of the stand-in do this anyway."""
    frame = pl.DataFrame({"x": np.linspace(20, 60, 100), "gaps": [None] * 50 + [1.0, 2.0] * 25})
    learned = learn_encoding(frame, ["x", "gaps"])[0]
    new = pl.DataFrame({"x": [0.0, 30.0, 900.0], "gaps": [None, 0.0, 5.0]})
    given = pretrained._array(encode(new, learned)[0], learned)
    assert given.tolist() == [[20, pytest.approx(np.nan, nan_ok=True)], [30, 1], [60, 2]]


def test_kumo_reads_more_of_a_rare_answer_without_raising_its_chance():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=20_000)
    chance = 0.02 + 0.06 * x
    for common, rare in (("no", "yes"), ("yes", "no")):  # "yes" is the class that is predicted
        y = np.where(rng.uniform(size=x.size) < chance, rare, common)
        data = LoadData(pl.DataFrame({"x": x, "y": y}), "y")
        model = FitModel(data, "kumo", params={"rows": 4000})
        found = model.predict(pl.DataFrame({"x": np.linspace(0.05, 0.95, 50)})).to_numpy()
        found = found if rare == "yes" else 1 - found
        assert found.mean() == pytest.approx(0.05, rel=0.1)
        assert found[-10:].mean() > 1.8 * found[:10].mean()


def test_tabfm_needs_its_licence_accepted_and_says_what_it_allows(policies):
    data = SplitData(CleanData(LoadData(policies, "ClaimNb")))[0]
    for attempt in (
        lambda: FitModel(data, "tabfm"),
        lambda: FitModel(data, "tabfm", params={"accept_license": "no"}),
        lambda: FitModel(data, "glm and tabfm"),
    ):
        with pytest.raises(ValueError, match="does not allow commercial.*accept_license"):
            attempt()
    for engine, name in (("tabfm", ""), ("glm and tabfm", "tabfm.")):
        model = FitModel(data, engine, params={f"{name}accept_license": True})
        assert any("research" in note for note in model.meta["notes"])


@pytest.mark.parametrize("target", ["amount", "class"])
def test_tabfm_works_with_the_library_itself(target, monkeypatch, tmp_path):
    """A small network of the same design, with random weights in place of the 6.6 GB download."""
    from sdm.models.tabfm import model as library

    small = partial(
        library._TabFM, channels=16, num_embedding_layers=1, num_inducing_points=4, num_icl_layers=1
    )
    monkeypatch.setattr(library, "_TabFM", small)
    whole = library.TabFM.__init__
    monkeypatch.setattr(
        library.TabFM, "__init__", lambda self, **options: whole(self, pretrained=False, **options)
    )
    monkeypatch.setattr(pretrained, "_network", REAL_NETWORK)
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = x + 3 if target == "amount" else np.where(x > 0.5, "yes", "no")
    frame = pl.DataFrame({"x": x, "kind": rng.choice(["a", "b"], 400), "y": y})
    model = FitModel(LoadData(frame, "y"), "tabfm", params={"accept_license": True})
    found = model.predict(frame)
    assert found.is_finite().all()
    assert LoadModel(model.save(tmp_path / "t.model")).predict(frame).to_list() == found.to_list()


def test_neural_networks_repeat_and_stop_early(policies):
    data = SplitData(CleanData(LoadData(policies, "ClaimNb")))[0]
    first, again = (FitModel(data, "neural_network", force=True) for _ in range(2))
    assert first.predict(policies).to_list() == again.predict(policies).to_list()
    assert 0 < first.meta["info"]["epochs"] < 200
    assert first.terms["importance"].sum() == pytest.approx(1)


@pytest.mark.parametrize("engine", ["glm", "gam", "iblm", "ebm"])
def test_effects_that_add_up_are_in_units_of_the_target(engine):
    rng = np.random.default_rng(0)
    group, x = rng.choice(["A", "B"], 3000, p=[0.6, 0.4]), rng.uniform(size=3000)
    y = 1000 + 300 * (group == "B") + 200 * x + rng.normal(0, 100, 3000)
    data = LoadData(pl.DataFrame({"group": group, "x": x, "y": y}), "y")
    model = FitModel(
        data, engine, objective="gaussian", params={"fits": 1} if engine == "iblm" else None
    )
    effects = dict(
        model.terms.filter(pl.col("feature") == "group").select("level", "coefficient").rows()
    )
    assert effects["B"] - effects["A"] == pytest.approx(300, rel=0.05)


@pytest.mark.parametrize("engine", ENGINES)
def test_misspelt_settings_are_refused(engine, policies):
    with pytest.raises(ValueError, match=f"{engine} has no setting called 'max_dept'"):
        FitModel(LoadData(policies, "ClaimNb"), engine, params={"max_dept": 3})


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"only": "DrivAge", "without": "Region"}, "only.*without"),
        ({"without": "Regoin"}, "Did you mean 'Region'"),
        ({"only": "Exposure"}, "Exposure"),
    ],
)
def test_stops_at_a_choice_of_columns_that_cannot_be_met(policies, params, message):
    leaked = ["ClaimCost", "ClaimStatus", "SettledDays"]
    train = SplitData(LoadData(policies, "ClaimNb", exclude=leaked))[0]
    with pytest.raises(ValueError, match=message):
        FitModel(train, "glm", params=params)
