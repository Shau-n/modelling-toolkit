"""Charts of what a model does. The numbers must add up to its predictions, for every engine."""

import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from engine_examples import EXAMPLES
from modelling_toolkit import FitModel, FitQuantiles, LoadData
from modelling_toolkit.models import effects, plots
from modelling_toolkit.models.effects import FeatureEffect, PairEffect

SIZES = ("page", "slide", "wide", "phone")
LONG = "{} comprehensive cover with windscreens"
CLAIMS = plots.Words(
    "glm", "Claims", "Claims per Exposure", "Exposure", "Model: glm, fitted on 5,000 rows"
)
PROFIT = plots.Words("glm", "Profit", "Profit", "Rows", "Model: glm, fitted on 5,000 rows", True)


# --- Models to draw -------------------------------------------------------------------------------


def _rows(kind: str, n: int = 3000) -> pl.DataFrame:
    """Rows with a curve, a line, three groups and gaps, all with known effects."""
    rng = np.random.default_rng(3)
    age, power = rng.integers(18, 80, n), rng.gamma(4, 30, n).round(1)
    region = rng.choice(["North", "South", "East"], n, p=[0.5, 0.3, 0.2])
    gaps = rng.random(n) < 0.1
    score = 0.6 * np.cos(age / 12) + 0.004 * (power - 120)
    score = score + np.select([region == "South", region == "East"], [0.5, -0.4], 0.0)
    score = score + 0.7 * gaps
    if kind == "claims":
        years = rng.uniform(0.3, 1, n).round(3)
        target = {"target": rng.poisson(years * np.exp(score - 0.5)), "years": years}
    elif kind == "yes":
        target = {"target": np.where(rng.random(n) < 1 / (1 + np.exp(-score)), "yes", "no")}
    else:
        target = {"target": 400 * score - 100 + rng.normal(0, 60, n)}
    return pl.DataFrame({
        **target, "age": age, "region": region,
        "power": pl.Series(np.where(gaps, np.nan, power)).fill_nan(None),
    })  # fmt: skip


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """Fits each model once for the whole file."""
    found = {}

    def fit(engine: str, kind: str = "claims"):
        if (engine, kind) not in found:
            rows = _rows(kind)
            given = {"exposure": "years"} if kind == "claims" else {}
            quick = EXAMPLES[engine.split(" + ")[0]].quick
            model = FitModel(LoadData(rows, "target", **given), engine, params=quick)
            found[engine, kind] = model, rows
        return found[engine, kind]

    return fit


# --- The numbers ----------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["claims", "yes", "amount"])
@pytest.mark.parametrize("engine", [*effects.FACTORS, "glm + interactions"])
def test_the_parts_add_up_to_the_prediction(fitted, engine, kind):
    model, rows = fitted(engine, kind)
    start, parts = effects.Factors(model).of_rows(rows)
    whole = start + sum(parts.values())
    expected, _ = model.score(rows, per_unit=True)
    expected = model.objective.link_of(expected.to_numpy())
    np.testing.assert_allclose(whole, expected, atol=1e-5 * max(1, np.abs(expected).max()))


@pytest.mark.parametrize("kind", ["claims", "yes", "amount"])
@pytest.mark.parametrize("engine", ["glm", "gam"])
def test_effects_from_predictions_match_the_models_own(fitted, engine, kind):
    model, rows = fitted(engine, kind)
    to_link = np.asarray if kind == "amount" else np.log
    size = 400 if kind == "amount" else 1
    own, found = (
        effects.own_effect(model, "region").table.sort("level"),
        effects.local_effect(model, "region", rows).table.sort("level"),
    )
    own, found = to_link(own["effect"]), to_link(found["effect"])
    np.testing.assert_allclose(own - own[0], found - found[0], atol=1e-6 * size)

    own, found = effects.own_effect(model, "age"), effects.local_effect(model, "age", rows)
    own, found = to_link(own.curve(found.places)[0]), to_link(found.curve(found.places)[0])
    np.testing.assert_allclose(own - own[0], found - found[0], atol=0.02 * size)


def test_effects_from_predictions_find_the_truth(fitted):
    model, rows = fitted("xgboost")
    region = effects.local_effect(model, "region", rows)
    found = dict(region.table.select("level", "effect").iter_rows())
    assert found["South"] / found["North"] == pytest.approx(np.exp(0.5), rel=0.15)
    assert found["East"] / found["North"] == pytest.approx(np.exp(-0.4), rel=0.15)
    age = effects.local_effect(model, "age", rows)
    truth = 0.6 * np.cos(age.places / 12)
    assert np.corrcoef(np.log(age.curve(age.places)[0]), truth)[0, 1] > 0.95
    power = effects.local_effect(model, "power", rows).table
    assert power["level"][-1] == "(missing)" and power["exposure_share"].sum() == pytest.approx(1)


def test_effects_from_predictions_do_not_mix_up_related_features():
    """Two features that go together, where only one matters."""
    rng = np.random.default_rng(1)
    group = rng.choice(["a", "b"], 4000)
    age = np.where(group == "a", 30, 50) + rng.normal(0, 8, 4000)
    rows = pl.DataFrame({"y": rng.poisson(np.exp((age - 40) / 20)), "age": age, "group": group})
    # Not boosted trees, which split the effect between the two by chance, differently by seed
    model = FitModel(LoadData(rows, "y"), "gam", objective="poisson")
    found = effects.local_effect(model, "group", rows).table["effect"]
    assert found.max() / found.min() < 1.1  # the averages differ by exp(1), which is 2.7


def test_an_amount_is_in_units_of_the_target_however_terms_are_saved(fitted):
    model, rows = fitted("glm", "amount")
    first = effects.own_effect(model, "region").table["effect"]
    assert 300 < first.max() - first.min() < 420  # the truth is 360
    scaled = pl.col("coefficient") / model.meta["scale"]
    saved = model.terms
    try:
        model.terms = saved.with_columns(scaled)
        again = effects.own_effect(model, "region").table["effect"]
    finally:
        model.terms = saved
    np.testing.assert_allclose(first, again)


@pytest.mark.parametrize("engine", list(EXAMPLES))
def test_every_engine_draws(fitted, engine):
    model, rows = fitted(engine)
    if engine == "mean":
        assert set(model.plot_effect("age", rows).table["effect"]) == {1.0}
        with pytest.raises(ValueError, match="does not say"):
            model.plot()
        return
    data = None if engine in effects.FACTORS else rows
    for feature in ("age", "region", "power"):
        check_layout(model.plot_effect(feature, data))
    table, _ = effects.importance(model)
    assert table["importance"].sum() == pytest.approx(1, abs=0.01)
    assert set(table["feature"]) >= {"age", "region", "power"} or engine == "bayesian_network"
    check_layout(model.plot())


@pytest.mark.parametrize("kind", ["yes", "amount"])
@pytest.mark.parametrize("engine", effects.FACTORS)
def test_every_kind_of_target_draws(fitted, engine, kind):
    model, rows = fitted(engine, kind)
    for chart in (
        model.plot_effect("age"), model.plot_effect("region"), model.plot_effect("power"),
        model.plot_prediction(rows[7]), model.plot(),
    ):  # fmt: skip
        check_layout(chart)


def test_the_largest_importance_is_the_largest_effect(fitted):
    model, _ = fitted("glm")
    table, left_out = effects.importance(model)
    assert table["importance"].is_sorted(descending=True) and not left_out
    assert table["feature"][0] == "age"


def test_a_pair_is_what_it_adds_to_each_feature_alone():
    rng = np.random.default_rng(1)
    one, two = rng.choice(["a", "b"], 6000), rng.choice(["x", "y", "z"], 6000)
    extra = 0.8 * ((one == "a") & (two == "x"))
    rows = pl.DataFrame({"y": rng.poisson(np.exp(extra)), "one": one, "two": two})
    model = FitModel(
        LoadData(rows, "y"), "glm", objective="poisson", params={"interactions": [("one", "two")]}
    )
    pair = effects.pair_effect(model, "two", "one")
    assert (pair.first, pair.second) == ("two", "one")
    assert pair.effects.shape == pair.share.shape == (3, 2)
    assert pair.share.sum() == pytest.approx(1)
    cell = pair.effects[pair.first_levels.index("x"), pair.second_levels.index("a")]
    assert cell == pair.effects.max() > 1.1
    chart = model.plot_interaction()
    assert "95% range" in chart.subtitle and chart.table.height == 6
    check_layout(chart)


def test_an_ebm_pair_joins_neighbours(fitted):
    model, _ = fitted("ebm")
    pair = effects.pair_effect(model)
    assert max(pair.effects.shape) <= 21 and pair.share.sum() == pytest.approx(1)
    check_layout(model.plot_interaction())


def test_corrections_show_the_glm_and_what_it_misses(fitted):
    model, _ = fitted("iblm")
    feature, table, share = effects.corrections(model)
    assert feature in model.features and 0 < share <= 1
    assert (table["varies_from"] <= table["varies_to"]).all()
    for name in ("age", "region", "power"):
        check_layout(model.plot_corrections(name))
    assert model.plot_effect("region").title == "What the GLM misses by region"


def test_a_prediction_is_explained_step_by_step(fitted):
    model, rows = fitted("gam")
    row = rows[5]
    typical, predicted, table = effects.explain_row(model, row)
    assert typical * table["effect"].product() == pytest.approx(predicted)
    assert predicted == pytest.approx(model.score(row, per_unit=True)[0][0])
    assert model.plot_prediction(row.to_dicts()[0]).title == model.plot_prediction(row).title
    assert model.plot_prediction(row).table["so_far"][-1] == pytest.approx(predicted / typical)


def test_clear_errors(fitted):
    boosted, rows = fitted("xgboost")
    glm, _ = fitted("glm")
    with pytest.raises(ValueError, match=r"plot_effect\('age', train\)"):
        boosted.plot_effect("age")
    with pytest.raises(ValueError, match="Did you mean 'region'"):
        glm.plot_effect("regoin")
    with pytest.raises(ValueError, match="no pairs"):
        glm.plot_interaction()
    with pytest.raises(ValueError, match='Only an "iblm"'):
        glm.plot_corrections()
    with pytest.raises(ValueError, match="glm, gam, ebm, iblm"):
        boosted.plot_prediction(rows[0])
    with pytest.raises(ValueError, match="Pass one row, not 3,000"):
        glm.plot_prediction(rows)
    with pytest.raises(ValueError, match="no age column"):
        boosted.plot_effect("age", rows.drop("age"))


def test_a_flag_and_a_constant_draw():
    rng = np.random.default_rng(1)
    flag = rng.integers(0, 2, 2000)
    rows = pl.DataFrame({"y": rng.poisson(1 + flag), "flag": flag, "x": rng.normal(size=2000)})
    model = FitModel(LoadData(rows, "y"), "glm", objective="poisson")
    chart = model.plot_effect("flag")
    assert sorted(chart.table["flag"]) == ["0", "1"]
    check_layout(chart)
    check_layout(model.plot_effect("flag", rows))
    check_layout(model.plot_effect("x", rows[:1]))


def test_models_do_not_load_matplotlib():
    code = "import sys, modelling_toolkit.models.effects; sys.exit('matplotlib' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# --- The drawing, from tables that never change ---------------------------------------------------


def _groups(names: list[str], adds: bool = False, chance: bool = False, ranged: bool = True):
    count = len(names)
    middle = 0.35 * np.sin(np.arange(count) * 2.1 + 0.6) * (0.02 if chance else 1)
    share = 1.5 + np.cos(np.arange(count) * 1.7)
    share = share / share.sum()
    error = 0.02 / np.sqrt(share)
    change = (lambda v: 1000 * v) if adds else np.exp
    table = {"level": names, "exposure_share": share, "effect": change(middle)}
    if ranged:
        table |= {"low": change(middle - error), "high": change(middle + error)}
    return FeatureEffect("Region", pl.DataFrame(table))


def _curve(places, gaps: bool = False, chance: bool = False, ranged: bool = True):
    places = np.asarray(places, dtype=float)
    share = np.exp(-(((places - places.mean()) / (np.ptp(places) / 3)) ** 2))
    share /= share.sum()
    error = 0.012 / np.sqrt(share)
    size = 0.0 if chance else 0.4

    def curve(values):
        middle = size * np.cos((values - places[0]) / np.ptp(places) * 5)
        if not ranged:
            return np.exp(middle), None, None
        margin = np.interp(values, places, error)
        return np.exp(middle), np.exp(middle - margin), np.exp(middle + margin)

    columns = dict(zip(("effect", "low", "high"), curve(places), strict=True))
    table = pl.DataFrame({
        "level": [f"{place:g}" for place in places], "exposure_share": share,
        **{name: values for name, values in columns.items() if values is not None},
    })  # fmt: skip
    if gaps:
        table = table.with_columns(pl.col("exposure_share") * 0.92)
        last = {"level": "(missing)", "exposure_share": 0.08, "effect": 1.2, "low": 1.0,
                "high": 1.44}  # fmt: skip
        table = pl.concat([table, pl.DataFrame([last]).select(table.columns)])
    edges = np.array([places[0], *(places[1:] + places[:-1]) / 2, places[-1]])
    return FeatureEffect("Driver age", table, places=places, edges=edges, curve=curve)


def _importance(names: list[str]) -> pl.DataFrame:
    size = 0.7 ** np.arange(len(names))
    return pl.DataFrame({"feature": names, "importance": size / size.sum()})


def _pair(rows: list[str], columns: list[str], adds: bool = False) -> PairEffect:
    down, across = np.mgrid[: len(rows), : len(columns)]
    middle = 0.3 * np.sin(down * 1.3 + across * 0.9)
    share = 1 / (1 + down + across) ** 4
    share = share / share.sum()
    found = 1000 * middle if adds else np.exp(middle)
    if len(rows) > 2:
        found[-1, -1], share[-1, -1] = np.nan, 0
    return PairEffect("Cover", "Region", rows, columns, found, share, (0.0021, 0.0015, 0.0027))


def _corrections(names: list[str]) -> pl.DataFrame:
    table = _groups(names, ranged=False).table
    table = table.with_columns(pl.col("effect") / pl.col("effect").first())  # the base is 1
    after = table["effect"] * np.exp(0.12 * np.sin(np.arange(len(names)) * 1.9))
    return table.select(
        "level", "exposure_share", is_base=pl.int_range(pl.len()) == 0, glm="effect",
        corrected=after, varies_from=after * 0.92, varies_to=after * 1.1,
    )  # fmt: skip


def _prediction(names: list[str], words=CLAIMS, **options):
    effect = 0.4 * 0.75 ** np.arange(len(names)) * np.where(np.arange(len(names)) % 3 == 1, -1, 1)
    typical, total = 0.08, float(effect.sum())
    predicted = typical * np.exp(total)
    if words.adds:
        effect, typical = effect * 1000, -120.0
        predicted = typical + effect.sum()
    table = pl.DataFrame({
        "feature": names, "value": [str(10 * i) for i in range(len(names))],
        "effect": effect if words.adds else np.exp(effect),
    })  # fmt: skip
    return plots.plot_prediction(typical, float(predicted), table, words, options=options)


def _names(count: int, long: bool = False) -> list[str]:
    return [LONG.format(i) if long else f"R{i + 1}" for i in range(count)]


AGES = np.linspace(18, 90, 10)
CHARTS = {
    "curve": lambda **o: plots.draw_effect(_curve(AGES), CLAIMS, options=o),
    "curve_with_gaps": lambda **o: plots.draw_effect(_curve(AGES, gaps=True), CLAIMS, options=o),
    "curve_squeezed": lambda **o: plots.draw_effect(
        _curve(np.geomspace(1, 27000, 40), ranged=False), CLAIMS, options=o
    ),
    "groups": lambda **o: plots.draw_effect(_groups(_names(12)), CLAIMS, options=o),
    "groups_added": lambda **o: plots.draw_effect(
        _groups([*_names(5), "(missing)"], adds=True), PROFIT, options=o
    ),
    "importance": lambda **o: plots.plot_importance(
        _importance(["age", "power", "age × power", *_names(6)]), CLAIMS, "glm", options=o
    ),
    "pair": lambda **o: plots.plot_pair(
        _pair(_names(6), ["50", "64", "85", "106"]), CLAIMS, 90_000, False, options=o
    ),
    "corrections": lambda **o: plots.plot_corrections(
        "Region", _corrections(_names(8)), 0.12, CLAIMS, options=o
    ),
    "prediction": lambda **o: _prediction(_names(14), **o),
    "prediction_added": lambda **o: _prediction(_names(5), PROFIT, **o),
}  # fmt: skip


@pytest.mark.parametrize("name", CHARTS)
def test_pictures(name, request):
    check_image(CHARTS[name](), f"effects_{name}", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_no_words_overlap(name, size):
    chart = CHARTS[name](size=size)
    check_layout(chart)
    assert chart.table.height and chart.title in chart.alt


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(("count", "long"), [(1, False), (2, False), (12, True), (60, False)])
def test_any_number_of_groups_fits(count, long, size):
    names = _names(count, long)
    for chart in (
        plots.draw_effect(_groups(names), CLAIMS, options={"size": size}),
        plots.plot_importance(_importance(names), CLAIMS, "glm", options={"size": size}),
        plots.plot_corrections(
            "Region", _corrections(names), 0.1, CLAIMS, options={"size": size}
        ),
        plots.plot_pair(
            _pair(names[:20], names[:6]), CLAIMS, 90_000, False, options={"size": size}
        ),
        _prediction(names, size=size),
    ):  # fmt: skip
        check_layout(chart)


def test_the_title_names_a_real_effect_and_not_chance():
    for real, chance in (
        (_groups(_names(12)), _groups(_names(12), chance=True)),
        (_curve(AGES), _curve(AGES, chance=True)),
    ):
        title = plots.draw_effect(real, CLAIMS, options={}).title
        assert title.startswith(f"{real.feature} ") and "times the average Claims" in title
        title = plots.draw_effect(chance, CLAIMS, options={}).title
        assert title == f"Effect of {chance.feature} on Claims"
    title = plots.draw_effect(_groups(_names(12), ranged=False), CLAIMS, options={}).title
    assert title == "Effect of Region on Claims"


def test_a_slide_says_what_it_leaves_out():
    options = {"size": "slide", "highlight": "R9"}
    chart = plots.draw_effect(_groups(_names(12)), CLAIMS, options=options)
    assert "Largest 8 of 12 groups" in chart.subtitle and "R9" in chart.table["Region"]
    chart = plots.plot_corrections("Region", _corrections(_names(12)), 0.1, CLAIMS, options=options)
    assert "compared with Region R1." in chart.subtitle
    chart = plots.plot_importance(_importance(_names(40)), CLAIMS, "glm", options={"size": "slide"})
    assert "Largest 8 of 40" in chart.subtitle


def test_ranges_of_numbers_are_never_cut_short():
    ranges = ["50 to 50.5", "50.5 to 56.5", "56.5 to 64.5", "64.5 to 79.5", "79.5 to 230"]
    pair = _pair(_names(4), ranges)
    chart = plots.plot_pair(pair, CLAIMS, 90_000, False, options={"size": "phone"})
    check_layout(chart)
    shown = [label.get_text() for label in chart.figure.axes[0].get_xticklabels()]
    assert shown and not any("…" in name or "..." in name for name in shown)


def test_names_can_be_changed():
    labels = {"Region": "State", "R3": "Tasmania", "glm": "Price model"}
    chart = plots.draw_effect(_groups(_names(3)), CLAIMS, options={"labels": labels})
    assert "State" in chart.title
    check_layout(chart)


def test_web_pages_have_tips(tmp_path):
    for name, draw in CHARTS.items():
        chart = draw()
        assert chart.tips, name
        assert chart.save(tmp_path / f"{name}.html").stat().st_size > 1000


@pytest.mark.parametrize("added", ["features", "spatial"])
def test_models_with_more_parts_add_up_and_draw(added):
    rng = np.random.default_rng(1)
    latitude, longitude = rng.uniform(-38, -28, 1500), rng.uniform(140, 153, 1500)
    income, loan = rng.gamma(4, 20, (2, 1500))
    mean = np.exp(0.5 * np.sin(latitude) + 0.5 * np.log(loan / income))
    rows = pl.DataFrame({
        "y": rng.poisson(mean), "latitude": latitude, "longitude": longitude, "income": income,
        "loan": loan,
    })  # fmt: skip
    model = FitModel(LoadData(rows, "y"), f"glm + {added}", objective="poisson")
    start, parts = effects.Factors(model).of_rows(rows)
    expected = np.log(model.predict(rows).to_numpy().ravel())
    np.testing.assert_allclose(start + sum(parts.values()), expected, atol=1e-6)
    for chart in (model.plot(), model.plot_prediction(rows[0]), model.plot_effect("income")):
        check_layout(chart)
    if added == "spatial":
        with pytest.raises(ValueError, match="surface over the map"):
            model.plot_effect("latitude")


def test_quantiles_have_importance_only():
    rng = np.random.default_rng(1)
    x = rng.normal(size=1500)
    rows = pl.DataFrame({"y": x + rng.normal(size=1500), "x": x, "z": rng.normal(size=1500)})
    model = FitQuantiles(LoadData(rows, "y"), [0.5, 0.9], params={"fits": 1})
    check_layout(model.plot())
    with pytest.raises(ValueError, match="not available for quantiles"):
        model.plot_effect("x")
