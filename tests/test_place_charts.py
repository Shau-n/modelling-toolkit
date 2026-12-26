"""The maps of ``+ spatial`` and of actual vs expected."""

import json

import numpy as np
import polars as pl
import pytest
from matplotlib.collections import PatchCollection

from chart_checks import check_image, check_layout
from modelling_toolkit import EvaluateModel, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.charts.areas import find_areas, read_areas
from modelling_toolkit.charts.maps import Ground
from modelling_toolkit.evaluation.evaluate import Evaluation
from modelling_toolkit.evaluation.places import cut, parts_for
from modelling_toolkit.models import place_plots
from modelling_toolkit.models.places import MOST_PLACES, Places, place_effects
from modelling_toolkit.models.spatial import within_training_area

SIZES = ["page", "slide", "wide", "phone", (6, 6)]


def simulate(n=6000, *, places=250, height=0.6, seed=0, moved=0.0) -> pl.DataFrame:
    """Counts at places in south-east Australia, with more in the north-east."""
    rng = np.random.default_rng(seed)
    lat, long = rng.uniform(-38, -33, places), rng.uniform(144, 151, places)
    at = rng.integers(0, places, n)
    x, exposure = rng.normal(size=n), rng.uniform(0.2, 1, n)
    effect = height * ((lat[at] + 35.5) / 2.5 + (long[at] - 147.5) / 3.5) / 2
    return pl.DataFrame({
        "Claims": rng.poisson(0.5 * np.exp(0.3 * x + effect) * exposure), "Exposure": exposure,
        "x": x, "lat": lat[at], "long": (long[at] + moved + 180) % 360 - 180,
        "postcode": [f"P{i}" for i in at],
    })  # fmt: skip


def load(frame, **options):
    options = {"exposure": "Exposure", "exclude": ["postcode"], **options}
    kept = [name for name in ("x", "lat", "long") if name not in options["exclude"]]
    return LoadData(frame, "Claims", keep=kept, **options)


def boxes(rows=3, columns=4, name="district", west=144.0) -> dict:
    """Areas of the same size that cover the simulated places, and one with none."""
    features = []
    for i in range(rows):
        for j in range(columns):
            w, s = west + 7 * j / columns, -38 + 5 * i / rows
            e, n = west + 7 * (j + 1) / columns, -38 + 5 * (i + 1) / rows
            ring = [[w, s], [e, s], [e, n], [w, n], [w, s]]
            features.append({"type": "Feature", "properties": {name: f"D{i}{j}", "size": 1},
                             "geometry": {"type": "Polygon", "coordinates": [ring]}})  # fmt: skip
    ring = [[west - 1, -34], [west - 0.2, -34], [west - 0.6, -33], [west - 1, -34]]
    features.append({"type": "Feature", "properties": {name: "Island", "size": 1},
                     "geometry": {"type": "MultiPolygon", "coordinates": [[ring]]}})  # fmt: skip
    return {"type": "FeatureCollection", "features": features}


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A GLM with a surface, one that leaves location out, and the sets they were made with."""
    from modelling_toolkit import settings

    before = settings.cache_dir, settings.verbose
    settings.cache_dir, settings.verbose = tmp_path_factory.mktemp("cache"), False
    train, test, _ = SplitData(load(simulate(9000, height=1.2)))
    model = FitModel(train, "glm", params={"spatial": "thin plate"})
    plain = FitModel(load(train.frame, exclude=["postcode", "lat", "long"]), "glm")
    yield model, plain, train, test
    settings.cache_dir, settings.verbose = before


# --- A map with written-out numbers ---------------------------------------------------------------


class StandIn:
    """What the chart needs from a model, so that a better fit does not change the picture."""

    target, exposure, engine = "Claims", "Exposure", "glm"

    def __init__(self, link="log", positive=None, gain=(0.021, 0.014, 0.028)):
        self.objective = type("", (), {"link": link})
        surface = {"method": "kriging", "gain": gain}
        self.meta = {"positive_class": positive, "n_rows": 12_345, "spatial": surface}


def places_of(count, seed=3, name="place"):
    rng = np.random.default_rng(seed)
    lat, long = rng.uniform(-38, -33, count), rng.uniform(144, 151, count)
    effect = np.exp(0.35 * np.sin(lat) * np.cos(long))
    table = pl.DataFrame({
        "latitude": lat, "longitude": long, "relativity": effect,
        "rows": np.arange(count) + 5, "exposure": rng.uniform(1, 50, count),
        "trained": np.arange(count) % 17 != 3,
    })  # fmt: skip
    if name != "place":
        table = table.insert_column(0, pl.Series(name, [f"{name} {i}" for i in range(count)]))
    return table.sort("relativity", descending=True)


def effect_map(table=None, areas=None, kind="place", model=None, **options):
    table = places_of(150) if table is None else table
    places = Places(table, np.arange(table.height), kind, table["latitude"].to_numpy(),
                    table["longitude"].to_numpy(), None, None, areas, 0)  # fmt: skip
    return place_plots.plot_places(model or StandIn(), table, places, "", options=options)


def test_effect_map(request):
    check_image(effect_map(), "places_effect", request.config)


def test_effect_map_of_areas(request):
    areas = read_areas(boxes())
    table = places_of(12, name="area").with_columns(area=pl.Series([a.name for a in areas[:12]]))
    middles = np.array([ring[:-1].mean(0) for area in areas[:12] for ring in area.rings])
    table = table.with_columns(longitude=pl.Series(middles[:, 0]),
                               latitude=pl.Series(middles[:, 1]))  # fmt: skip
    chart = effect_map(table, areas, "area")
    hatched = [c for c in chart.figure.axes[0].collections
               if isinstance(c, PatchCollection) and c.get_hatch()]  # fmt: skip
    assert len(hatched) == 1 and len(hatched[0].get_paths()) == 1  # the island has no data
    check_image(chart, "places_effect_areas", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("count", [1, 2, 12, 60, 1500])
def test_effect_map_has_room(size, count):
    check_layout(effect_map(places_of(count), size=size))


@pytest.mark.parametrize("size", SIZES)
def test_long_names_have_room(size):
    table = places_of(12, name="district")
    long = pl.Series([f"A district with a name of forty letters {i}" for i in range(12)])
    chart = effect_map(table.with_columns(district=long), kind="district", size=size,
                       highlight=long.to_list())  # fmt: skip
    check_layout(chart)


def test_effect_map_says_what_it_adds_and_how_sure_it_is():
    chart = effect_map()
    low, high = chart.table["relativity"].min(), chart.table["relativity"].max()
    assert chart.title == f"Effect of location on Claims: {low:.2f}× to {high:.2f}×"
    assert "2.1% of the deviance" in chart.subtitle and "1.4% to 2.8%" in chart.subtitle
    assert "outside the area" in chart.subtitle
    assert "There are no ranges" in effect_map(model=StandIn(gain=None)).subtitle
    odds = effect_map(model=StandIn("logit", "yes"))
    assert "Claims = yes" in odds.title and "odds" in odds.subtitle
    amounts = places_of(30).rename({"relativity": "difference"})
    amounts = amounts.with_columns(pl.col("difference") - 1)
    chart = effect_map(amounts, model=StandIn("identity"))
    assert "−" in chart.title and "amount to add" in chart.subtitle


def test_highlighted_places_are_named_and_the_rest_fade():
    table = places_of(20, name="postcode")
    chart = effect_map(table, kind="postcode", highlight=["postcode 3"])
    words = [text.get_text() for text in chart.figure.axes[0].texts]
    assert any(text.startswith("postcode 3 ") for text in words)
    assert not any(text.startswith("postcode 4 ") for text in words)
    with pytest.raises(ValueError, match="no groups to choose"):
        effect_map(highlight="somewhere")


def test_distances_are_the_same_both_ways():
    for size in SIZES:
        chart = effect_map(size=size)
        panel = chart.figure.axes[0]
        box = panel.get_window_extent()
        across = np.ptp(panel.get_xlim()) / box.width
        up = np.ptp(panel.get_ylim()) / box.height
        assert across == pytest.approx(up, rel=0.01)
    # A degree of latitude is 111 km, and one of longitude is half that at 60 degrees north.
    ground = Ground([10, 11, 10], [60, 60, 61])
    x, y = ground([10, 11, 10], [60, 60, 61])
    assert y[2] - y[0] == pytest.approx(111, abs=1)
    assert x[1] - x[0] == pytest.approx(55, abs=1)


# --- Effects from a model -------------------------------------------------------------------------


def test_places_are_those_of_the_data(fitted, tmp_path):
    model, _, train, _ = fitted
    table, _ = place_effects(model, train, "postcode", None)
    assert set(table["postcode"]) == set(train.frame["postcode"])
    assert table["rows"].sum() == train.n_rows
    assert table["exposure"].sum() == pytest.approx(train.frame["Exposure"].sum())
    row = train.frame.with_columns(effect=model.place_effect(train.frame)).row(0, named=True)
    drawn = table.row(by_predicate=pl.col("postcode") == row["postcode"], named=True)
    assert drawn["relativity"] == pytest.approx(row["effect"])
    assert drawn["latitude"] == pytest.approx(row["lat"])

    knots, _ = place_effects(model, None, None, None)
    assert knots["exposure_share"].sum() == pytest.approx(1)
    again = LoadModel(model.save(tmp_path / "map.model")).plot_places()
    assert again.table.equals(model.plot_places().table)
    share, low, high = model.meta["spatial"]["gain"]
    assert low < share < high and f"{share:.1%}" in again.subtitle

    postcodes = train.frame.unique("postcode").select("postcode", "lat", "long")
    listed = model.plot_places(postcodes, by="postcode")
    assert listed.table.height == postcodes.height
    assert "exposure" not in listed.table.columns


def test_effects_of_areas_are_the_average_inside(fitted):
    model, _, train, _ = fitted
    table, places = place_effects(model, train, "district", boxes())
    assert table.height == 12 and places.without == 0
    inside = train.frame.filter(pl.col("lat") < -38 + 5 / 3, pl.col("long") < 144 + 7 / 4)
    mean = np.average(model.place_effect(inside), weights=inside["Exposure"])
    drawn = table.row(by_predicate=pl.col("district") == "D00", named=True)
    assert drawn["relativity"] == pytest.approx(mean)
    check_layout(model.plot_places(train, areas=boxes(), by="district"))


def test_places_beyond_the_training_area_are_marked(fitted):
    model, *_ = fitted
    far = pl.DataFrame({"lat": [-36.0, 10.0], "long": [147.0, 147.0]})
    table, _ = place_effects(model, far, None, None)
    assert table.sort("latitude")["trained"].to_list() == [True, False]
    saved = model.meta["spatial"]
    knots, _ = place_effects(model, None, None, None)
    inside = within_training_area(
        saved, knots["latitude"].to_numpy(), knots["longitude"].to_numpy()
    )
    assert inside.all()


def test_mistakes_with_maps_are_explained(fitted):
    model, plain, train, test = fitted
    with pytest.raises(ValueError, match="no surface"):
        plain.plot_places()
    with pytest.raises(ValueError, match="Pass the data"):
        model.plot_places(by="postcode")
    with pytest.raises(ValueError, match=r"Not in the data: \['town'\]"):
        model.plot_places(train, by="town")
    with pytest.raises(ValueError, match=r"Not in the data: \['lat', 'long'\]"):
        model.plot_places(train.frame.drop("lat", "long"))
    results = EvaluateModel(model, test)
    with pytest.raises(ValueError, match="parts= is for"):
        results.plot_places("postcode", parts=5)
    with pytest.raises(ValueError, match="must be a latitude and a longitude"):
        results.plot_places(columns=["lat", "town"])
    with pytest.raises(ValueError, match="at least 1"):
        results.plot_places(parts=0)


# --- Actual vs expected ---------------------------------------------------------------------------


def test_a_pattern_that_the_model_leaves_out_is_found(fitted):
    model, plain, _, test = fitted
    missing = EvaluateModel(plain, test).plot_places()
    assert not missing.title.startswith("Actual vs expected") and "expected" in missing.title
    high = missing.table.filter(pl.col("ae_low") > 1)
    assert (high["longitude"].mean() > missing.table["longitude"].mean()
            and high["latitude"].mean() > missing.table["latitude"].mean())  # fmt: skip
    assert EvaluateModel(model, test).plot_places().title.startswith("Actual vs expected")


def test_a_right_model_rarely_has_a_clear_miss():
    """Titles may name a miss by chance about 5% of the time, however many parts there are."""
    named = 0
    for seed in range(60):
        frame = simulate(3000, height=0, seed=seed)
        results = with_expected(frame, 0.5 * np.exp(0.3 * frame["x"].to_numpy()))
        named += not results.plot_places().title.startswith("Actual vs expected")
    assert named <= 8


def with_expected(frame, rate, **meta) -> Evaluation:
    """An evaluation of a model whose predictions are given."""
    from modelling_toolkit.models.objectives import Objective

    results = Evaluation.__new__(Evaluation)
    objective = Objective.named(meta.pop("objective", "poisson"))
    results.model = type("", (), {
        "target": "Claims", "exposure": "Exposure", "engine": "glm", "objective": objective,
        "meta": meta,
    })  # fmt: skip
    results.name, results._features, results._customers = "made up", frame.columns, None
    results.frame = frame.with_columns(
        actual=pl.col("Claims").cast(pl.Float64), weight="Exposure",
        expected=pl.Series(rate) * pl.col("Exposure"),
    )  # fmt: skip
    results._signed = results.frame["actual"].min() < 0
    return results


def misses(height=0.8, **options):
    frame = simulate(5000, height=height)
    rate = 0.5 * np.exp(0.3 * frame["x"].to_numpy())
    return with_expected(frame, rate).plot_places(**options)


def test_ae_map(request):
    check_image(misses(), "places_ae", request.config)


def test_ae_map_of_areas(request):
    check_image(misses(areas=boxes()), "places_ae_areas", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("split", [{}, {"by": "postcode"}, {"areas": boxes()}])
def test_ae_map_has_room(size, split):
    check_layout(misses(size=size, **split))


def test_every_row_with_a_location_is_counted_once():
    frame = simulate(5000)
    gap = pl.int_range(pl.len()) % 10 == 0
    frame = frame.with_columns(pl.when(~gap).then("lat").alias("lat"))
    results = with_expected(frame, np.full(5000, 0.5))
    chart = results.plot_places()
    located = frame.filter(pl.col("lat").is_not_null())
    assert chart.table["rows"].sum() == located.height
    assert chart.table["actual"].sum() == located["Claims"].sum()
    assert chart.table["places"].sum() == 250
    assert "500 rows have no location" in chart.source
    shares = chart.table["exposure"] / chart.table["exposure"].sum() * chart.table.height
    assert shares.min() > 0.7 and shares.max() < 1.3
    by = results.ae_by_place("postcode")
    assert by["rows"].sum() == located.height and by.height == 250
    assert results.ae_by_place(parts=7).height == 7


def test_awkward_data_can_be_drawn():
    frame = simulate(400, places=30)
    none = with_expected(frame.with_columns(Claims=pl.lit(0)), np.full(400, 0.01))
    check_layout(none.plot_places())
    check_layout(none.plot_places("postcode"))
    check_layout(with_expected(frame[:1], np.ones(1)).plot_places())
    signed = frame.with_columns(Claims=pl.col("Claims") - 1.0)
    chart = with_expected(signed, np.full(400, -0.5), objective="gaussian").plot_places()
    assert "minus" in chart.figure.axes[1].get_xlabel()
    check_layout(chart)


def test_maps_can_cross_180_degrees():
    frame = simulate(3000, moved=32.5)
    assert frame["long"].min() < -170 and frame["long"].max() > 170
    rate = np.full(3000, 0.5)
    moved, still = (with_expected(f, rate).plot_places() for f in (frame, simulate(3000)))
    assert moved.table["ae"].to_list() == pytest.approx(still.table["ae"].to_list())
    assert moved.table["longitude"].abs().max() <= 180
    widths = [np.ptp(chart.figure.axes[0].get_xlim()) for chart in (moved, still)]
    assert widths[0] == pytest.approx(widths[1], rel=0.01)


def test_parts():
    rng = np.random.default_rng(0)
    xy, weight = rng.normal(size=(500, 2)), rng.exponential(size=500)
    for count in (1, 3, 8, 40):
        part = cut(xy, weight, count)
        assert len(np.unique(part)) == count
        size = np.bincount(part, weight) / weight.sum() * count
        assert size.max() < 1.8
    assert len(np.unique(cut(np.zeros((9, 2)), np.ones(9), 4))) == 1  # one place cannot be cut
    assert len(np.unique(cut(xy[:3], np.ones(3), 40))) == 3
    assert parts_for(100_000, 100_000, 10**6, False) == 40
    assert parts_for(10, 10, 100, False) == 4
    assert parts_for(300, 300, 9000, False) == 10


def test_many_places_are_put_together():
    frame = simulate(8000, places=8000)
    found = Places.of(frame, ["lat", "long"], None, None)
    assert MOST_PLACES / 4 < len(np.unique(found.number)) <= MOST_PLACES


# --- Areas ----------------------------------------------------------------------------------------


def test_points_are_found_inside_areas_with_holes_and_several_parts():
    ring = [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]]
    hole = [[1, 1], [1, 3], [3, 3], [3, 1], [1, 1]]
    far = [[10, 0], [11, 0], [11, 1], [10, 0]]
    shapes = {"features": [
        {"geometry": {"type": "MultiPolygon", "coordinates": [[ring, hole], [far]]}},
        {"geometry": {"type": "Polygon", "coordinates": [hole]}},
        {"geometry": None},
    ]}  # fmt: skip
    areas = read_areas(shapes)
    assert [area.name for area in areas] == ["Area 1", "Area 2"]
    x, y = np.array([0.5, 2, 10.9, 9, -1]), np.array([0.5, 2, 0.5, 0.5, 2])
    assert find_areas(areas, x, y).tolist() == [0, 1, 0, -1, -1]


def test_areas_are_read_from_files_and_other_libraries(tmp_path):
    path = tmp_path / "districts.geojson"
    path.write_text(json.dumps(boxes()), encoding="utf-8")
    table = type("GeoDataFrame", (), {"__geo_interface__": boxes()})()
    for given in (path, str(path), boxes(), table):
        assert [area.name for area in read_areas(given)][-1] == "Island"
    assert len(read_areas(boxes(), "size")) == 1  # those with the same name become one
    named = boxes(name="LGA_NAME")
    for i, feature in enumerate(named["features"]):
        feature["properties"] = {"code": i, **feature["properties"]}
    assert read_areas(named)[0].name == "D00"


def test_mistakes_with_areas_are_explained():
    with pytest.raises(ValueError, match="must be GeoJSON"):
        read_areas({"type": "Topology", "arcs": []})
    with pytest.raises(ValueError, match="no property 'town'. They have district, size"):
        read_areas(boxes(), "town")
    with pytest.raises(ValueError, match=r"to_crs\(4326\)"):
        read_areas(boxes(west=500_000.0))
    with pytest.raises(ValueError, match="no polygons"):
        read_areas({"features": [{"geometry": {"type": "Point", "coordinates": [0, 0]}}]})
    with pytest.raises(ValueError, match="None of the places"):
        find_areas(read_areas(boxes()), np.array([-36.0]), np.array([80.0]))


def test_neighbours_still_touch_after_boundaries_are_simplified():
    chart = effect_map(places_of(12, name="area").with_columns(
        area=pl.Series([f"D{i}{j}" for i in range(3) for j in range(4)])), read_areas(boxes()),
        "area")  # fmt: skip
    drawn = [path.vertices for shapes in chart.figure.axes[0].collections
             for path in shapes.get_paths()]  # fmt: skip
    corners = {tuple(np.round(corner, 6)) for shape in drawn for corner in shape}
    assert len(corners) == 4 * 5 + 3


def test_web_page_can_zoom(tmp_path):
    chart = misses()
    page = chart.save(tmp_path / "map.html").read_text(encoding="utf-8")
    assert "data-zooms" in page and "Part of the map with" in page
    chart = misses(by="postcode")
    assert len(chart.tips) == chart.table.height == 250
