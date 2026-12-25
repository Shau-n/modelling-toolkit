import numpy as np
import polars as pl
import pytest
from scipy.interpolate import RBFInterpolator

from engine_examples import EXAMPLES
from modelling_toolkit import CompareModels, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.models import spatial
from modelling_toolkit.models.encoding import Encoding, Inputs
from modelling_toolkit.models.engines import Task
from modelling_toolkit.models.objectives import Objective
from modelling_toolkit.models.spatial import KRIGING, METHODS, THIN_PLATE, read_options

COLUMNS = ["x", "lat", "long"]


def simulate(n: int = 6000, *, places: int = 400, height: float = 0.6, seed: int = 0):
    """Counts in south-east Australia, with a hill that no curve of one coordinate can follow."""
    rng = np.random.default_rng(seed)
    lat, long = rng.uniform(-38, -33, places), rng.uniform(144, 151, places)
    at = rng.integers(0, places, n)
    x, exposure = rng.normal(size=n), rng.uniform(0.2, 1, n)
    effect = height * np.sin(lat[at] * 1.3) * np.sin(long[at])
    mean = 0.5 * np.exp(0.3 * x + effect)
    frame = pl.DataFrame({
        "y": rng.poisson(mean * exposure), "exposure": exposure, "x": x,
        "lat": lat[at], "long": long[at],
    })  # fmt: skip
    return frame, mean


def load(frame: pl.DataFrame):
    return LoadData(frame, "y", exposure="exposure", keep=COLUMNS)


@pytest.mark.parametrize("method", ["auto", *METHODS])
def test_a_surface_improves_the_glm(method):
    frame, mean = simulate()
    plain, better = (
        FitModel(load(frame), "glm", params=params) for params in ({}, {"spatial": method})
    )
    error = [
        np.std(np.log(m.predict(frame, per_unit=True) / mean).to_numpy()) for m in (plain, better)
    ]
    assert error[1] < 0.6 * error[0]
    assert better.metrics["actual_vs_expected"] == pytest.approx(1)
    assert better.meta["spatial"]["method"] in (METHODS if method == "auto" else (method,))


@pytest.mark.parametrize("engine", EXAMPLES)
def test_every_engine_can_have_a_surface(engine, tmp_path):
    train, test, _ = SplitData(load(simulate(2500)[0]))
    params = {**EXAMPLES[engine].quick, "spatial": THIN_PLATE}
    model = FitModel(train, engine, params=params)
    assert model.meta["spatial"]
    loaded = LoadModel(model.save(tmp_path / "map.model"))
    raw = test.frame.select("exposure", *COLUMNS)
    assert loaded.predict(raw).to_list() == pytest.approx(model.predict(test).to_list())


@pytest.mark.parametrize("seed", range(5))
def test_adds_nothing_when_places_do_not_differ(seed):
    model = FitModel(load(simulate(3000, height=0, seed=seed)[0]), "glm + spatial")
    assert model.meta["spatial"] is None
    assert any(note.startswith("No surface added") for note in model.meta["notes"])


def test_combines_with_features_and_interactions_in_any_order():
    train = load(simulate(2500)[0])
    one = FitModel(train, "glm + spatial + features + interactions")
    two = FitModel(train, "glm + features + interactions + spatial")
    # The interaction of the coordinates may leave nothing to add, but it has to be looked for.
    assert any("urface" in note for note in one.meta["notes"])
    assert one.predict(train).to_list() == pytest.approx(two.predict(train).to_list())


def test_comparison_learns_the_surface_in_every_fold():
    comparison = CompareModels(load(simulate()[0]), ["glm", "glm + spatial"], folds=2)
    assert comparison.best == "glm + spatial"
    assert comparison.specifications["glm + spatial"] == ("glm", {"spatial": "auto"})


def test_terms_show_the_effect_at_each_knot():
    model = FitModel(load(simulate()[0]), "glm + spatial")
    terms = model.terms.filter(feature="lat and long")
    assert terms.height == spatial.MOST_KNOTS
    assert terms["exposure_share"].sum() == pytest.approx(1)
    place = terms.row(0, named=True)
    lat, long = map(float, place["level"].split(", "))
    here = pl.DataFrame({"x": [0.0, 0.0], "lat": [lat, None], "long": [long, None]})
    inputs = {name: here[name].to_numpy() for name in COLUMNS}
    effect = spatial.surface_effect(model.meta["spatial"], inputs)
    assert np.exp(effect[0]) == pytest.approx(place["relativity"], abs=0.01)
    assert effect[1] == 0  # no location, no effect


def test_rows_without_a_location_are_scored_and_do_not_stop_a_fit():
    frame, _ = simulate()
    gap = pl.int_range(pl.len()) % 10 == 0
    frame = frame.with_columns(pl.when(~gap).then("lat").alias("lat"))
    model = FitModel(load(frame), "glm + spatial")
    assert model.meta["spatial"]
    assert model.predict(frame).is_finite().all()


def test_far_away_is_treated_like_the_edge():
    frame, _ = simulate()
    saved = FitModel(load(frame), "glm + spatial").meta["spatial"]
    lat, long = frame["lat"].max(), 147.0
    far = {"lat": np.array([lat, 60.0]), "long": np.array([long, long])}
    edge, beyond = spatial.surface_effect(saved, far)
    assert beyond == pytest.approx(edge)


def test_places_can_be_on_both_sides_of_180_degrees():
    frame, _ = simulate()
    moved = (pl.col("long") + 32.5 + 180) % 360 - 180
    crossing = frame.with_columns(moved.alias("long"))
    assert crossing["long"].min() < -170 and crossing["long"].max() > 170
    params = {"spatial": THIN_PLATE}
    effects = []
    for part in (frame, crossing):
        saved = FitModel(load(part), "mean", params=params).meta["spatial"]
        numbers = {name: part[name].to_numpy() for name in ("lat", "long")}
        effects.append(spatial.surface_effect(saved, numbers))
    assert effects[0] == pytest.approx(effects[1], abs=1e-3)


def test_many_locations_are_put_together():
    xy = np.random.default_rng(0).normal(size=(20_000, 2))
    places, row = spatial._gather(xy)
    assert spatial.MOST_PLACES / 4 < len(places) <= spatial.MOST_PLACES
    assert np.abs(places[row] - xy).max() < 0.2


def _gaussian_places(n: int = 60):
    rng = np.random.default_rng(3)
    xy = rng.normal(size=(n, 2))
    y = np.sin(2 * xy[:, 0]) + xy[:, 1] + rng.normal(0, 0.1, n)
    task = Task(
        Inputs({}, {}, n), Encoding({}, {}), "y", y, np.ones(n),
        Objective.named("gaussian"), lambda fold=0: None, {}, 0,
    )  # fmt: skip
    return spatial._Places(task, np.zeros(n), xy)


def test_kriging_matches_the_textbook_formula():
    data, spread, reach = _gaussian_places(), 0.5, 0.6
    basis = spatial._Basis(KRIGING, data.xy, reach)
    values = basis.values(data.xy)
    found = values @ data.solve(basis, values, spread)
    covariance = spread**2 * np.exp(-spatial._distances(data.xy, data.xy) / reach)
    # ``_Places`` sorts the places, so the target has to follow
    y = np.empty(len(found))
    y[data.row] = data.task.target
    noisy = np.linalg.inv(covariance + data._dispersion * np.eye(len(y)))
    level = noisy.sum(0) @ y / noisy.sum()
    assert found == pytest.approx(level + covariance @ noisy @ (y - level), abs=1e-3)


def test_a_thin_plate_spline_matches_scipy():
    data, spread = _gaussian_places(), 1.0
    basis = spatial._Basis(THIN_PLATE, data.xy)
    values = basis.values(data.xy)
    found = values @ data.solve(basis, values, spread)
    y = np.empty(len(found))
    y[data.row] = data.task.target
    # scipy's smoothing is the penalty on the bending energy, before the basis is rescaled.
    scale = np.linalg.norm(basis._turn.T @ _bending(data.xy) @ basis._turn, 2)
    smoothing = data._dispersion / spread**2 / scale
    theirs = RBFInterpolator(data.xy, y, smoothing=smoothing, kernel="thin_plate_spline")
    assert found == pytest.approx(theirs(data.xy), abs=1e-3)


def _bending(xy: np.ndarray) -> np.ndarray:
    return spatial._kernel(THIN_PLATE, spatial._distances(xy, xy), None)


@pytest.mark.parametrize(
    "names",
    [("lat", "long"), ("Latitude", "Longitude"), ("risk_lat", "risk_lng"), ("LAT", "LON")],
)
def test_finds_the_coordinates_by_name(names):
    assert read_options("auto", ["flat", "along", *names, "platform"]) == (list(names), METHODS)


def test_bad_options_are_explained():
    train = load(simulate(500)[0])
    for wanted in ("idw", {"kind": KRIGING}):
        with pytest.raises(ValueError, match="spatial must be 'auto', 'thin plate' or 'kriging'"):
            FitModel(train, "glm", params={"spatial": wanted})
    with pytest.raises(ValueError, match="Cannot tell which columns"):
        FitModel(LoadData(train.frame.drop("lat"), "y", keep=["x", "long"]), "glm + spatial")
    with pytest.raises(ValueError, match="numbers that the model may use"):
        FitModel(train, "glm", params={"spatial": {"columns": ["lat", "y"]}})
    metres = simulate(500)[0].with_columns(pl.col("lat") * 1000)
    with pytest.raises(ValueError, match="not in degrees"):
        FitModel(load(metres), "glm + spatial")


def test_too_few_places_are_left_alone():
    model = FitModel(load(simulate(1000, places=10)[0]), "glm + spatial")
    assert model.meta["spatial"] is None


def test_gives_a_relativity_for_each_place():
    frame, _ = simulate()
    model = FitModel(load(frame), "glm + spatial")
    places = frame.unique(["lat", "long"]).select("lat", "long")[:20]
    found = model.place_effect(places)
    same = places.with_columns(x=pl.lit(0.0))
    rates = model.predict(same, per_unit=True)
    assert (rates / found).to_list() == pytest.approx([rates[0] / found[0]] * 20)
    with pytest.raises(ValueError, match="has no surface"):
        FitModel(load(frame), "glm").place_effect(places)


def test_the_engine_gets_the_coordinates_back_if_no_surface_helps():
    train = load(simulate(3000, height=0)[0])
    one, two = FitModel(train, "glm + spatial"), FitModel(train, "glm")
    assert one.predict(train).to_list() == pytest.approx(two.predict(train).to_list())


def test_the_total_is_kept_for_a_yes_or_no():
    frame, _ = simulate()
    model = FitModel(load(frame.with_columns(pl.col("y") > 0)), "glm + spatial")
    assert model.meta["spatial"]
    assert model.metrics["actual_vs_expected"] == pytest.approx(1)
