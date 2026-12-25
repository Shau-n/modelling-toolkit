"""Charts that compare models: what they claim, how they look, and awkward data."""

import warnings

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from chart_checks import check_image, check_layout
from modelling_toolkit.evaluation.compare import Comparison
from modelling_toolkit.evaluation.differences import count_differences, rate_range, short_ranges
from modelling_toolkit.models.objectives import Objective

SIZES = ["page", "slide", "wide", "phone", (6, 6)]
LONG = "A name of forty letters, as some have now"


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


def comparison(models, *, rows=20_000, folds=5, dated=False, seed=0, rate=0.1, name="claims",
               objective="poisson", target="ClaimNb") -> Comparison:  # fmt: skip
    """Made-up predictions. Each model is how far, on a log scale, it strays from the truth."""
    rng = np.random.default_rng(seed)
    weight = rng.uniform(0.1, 1, rows)
    truth = rate * np.exp(rng.normal(0, 0.6, rows))
    actual = rng.poisson(truth * weight).astype(float)
    fold = np.arange(rows) % folds + 1
    expected = {"mean": np.full(rows, truth.mean()) * weight}
    for model, stray in models.items():
        stray = np.broadcast_to(stray(fold) if callable(stray) else stray, rows)
        expected[model] = truth * weight * np.exp(rng.normal(0, 1, rows) * stray - stray**2 / 2)
    if objective == "gaussian":
        actual = weight * (truth + rng.normal(0, 0.1, rows) - 0.2)
        expected = {model: values - 0.2 * weight for model, values in expected.items()}
    frame = pl.DataFrame({
        "row": np.arange(rows), "fold": fold, "seen": False, "group": pl.Series([None] * rows,
        dtype=pl.String), "actual": actual, "weight": weight,
        **{f"expected: {model}": values for model, values in expected.items()},
    })  # fmt: skip
    periods = [f"2023-{2 * i + 1:02}-01 to 2023-{2 * i + 2:02}-28" for i in range(folds)]
    meta = {"name": name, "target": target, "exposure": "Exposure", "group": None,
            "method": "time" if dated else "random", "column": "month" if dated else None,
            "folds": folds, "periods": periods if dated else None, "objective": objective,
            "power": {"poisson": 1.0, "gaussian": 0.0}[objective], "notes": [],
            "open_decisions": [], "system": "Linux"}  # fmt: skip
    return Comparison(frame, {model: (model, {}) for model in expected}, meta, fitter=None)


USUAL = {"xgboost": 0.1, "lightgbm": 0.15, "gam": 0.35, "glm": 0.45}


@pytest.fixture(scope="module")
def usual():
    return comparison(USUAL, dated=True, name="made up for tests")


CHARTS = {
    "ranking": lambda result, **options: result.plot(**options),
    "folds": lambda result, **options: result.plot_folds("xgboost", "glm", **options),
    "double_lift": lambda result, **options: result.plot_double_lift("xgboost", "glm", **options),
    "differences": lambda result, **options: result.plot_differences("xgboost", "glm", **options),
}


# --- How they look --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["ranking", "folds", "differences"]
)  # test_charts.py has the other
def test_looks_as_approved(usual, name, request):
    check_image(CHARTS[name](usual), f"compare_{name}", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_has_room(usual, name, size):
    check_layout(CHARTS[name](usual, size=size))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_long_names(usual, name, size):
    labels = {"xgboost": LONG, "glm": f"{LONG} too", "ClaimNb": LONG, "Exposure": "Years ($)"}
    check_layout(CHARTS[name](usual, size=size, labels=labels))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("count", [1, 2, 12, 60])
def test_ranking_copes_with_any_number_of_models(count, size):
    result = comparison({f"model {i}": 0.01 * i for i in range(count)}, rows=2000)
    chart = result.plot(size=size)
    check_layout(chart)
    if count == 60:
        assert chart.table.height < 60 and "of 60 models" in chart.subtitle
        assert result.plot(highlight="model 59").table["model"][-1] == "model 59"


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("folds", [2, 12, 20])
def test_folds_cope_with_any_number(folds, size):
    result = comparison(USUAL, rows=4000, folds=folds, dated=folds < 7)
    if size == "slide" and folds > 7:
        size = "wide"
    check_layout(CHARTS["folds"](result, size=size))


@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize(
    "case", [{"rows": 10}, {"rate": 1e-9}, {"rate": 1e6}, {"rows": 300}], ids=str
)
def test_copes_with_awkward_data(name, case):
    """Very few rows, no claims at all, and very large amounts."""
    check_layout(CHARTS[name](comparison(USUAL, **case)))


def test_negative_amounts():
    result = comparison(USUAL, objective="gaussian")
    for name in ("ranking", "folds", "double_lift"):
        check_layout(CHARTS[name](result))
    assert "difference" in result.double_lift().columns
    with pytest.raises(ValueError, match="zero or negative"):
        result.plot_differences()


def test_models_that_agree_exactly():
    result = comparison({"a": 0, "b": 0})
    for draw in (result.plot, result.plot_folds, result.plot_double_lift, result.plot_differences):
        check_layout(draw())
    assert result.plot_differences().title == "a and b never differ by more than 10%"


def test_every_format_and_tips_match_the_table(usual, tmp_path):
    for name, draw in CHARTS.items():
        chart = draw(usual)
        assert len(chart.tips) == chart.table.height
        assert "nan" not in " ".join(line for tip in chart.tips for line in tip.lines)
        for ending in ("png", "svg", "pdf", "html"):
            assert chart.save(tmp_path / f"{name}.{ending}").stat().st_size > 1000


# --- What titles claim ----------------------------------------------------------------------------


def test_ranking_title_names_a_clear_winner_only():
    clear = comparison({"good": 0.05, "bad": 1.0}).plot()
    assert clear.title == "good explains the most, by a clear margin"
    assert (
        clear.table["model"].to_list() == ["good", "bad"] and "(mean) scores 0%" in clear.subtitle
    )
    close = comparison({"one": 0.2, "two": 0.2, "bad": 1.0}).plot()
    assert "but not clearly more than" in close.title and "bad" not in close.title
    useless = comparison({"wild": 1.5, "wilder": 2.0}, rows=3000).plot()
    assert useless.title == "No model is clearly better than using no factors"
    assert "mean" in useless.table["model"].to_list()


def test_ranking_draws_the_range_of_the_gap(usual):
    chart = usual.plot()
    row = chart.table.row(1, named=True)
    ends = 100 * (chart.table["explained"][0] - np.array([row["behind_high"], row["behind_low"]]))
    drawn = chart.figure.axes[0].collections[0].get_segments()[1]
    assert drawn[:, 0] == pytest.approx(ends)


def test_folds_titles():
    def title(**models):
        return comparison(models).plot_folds("a", "b").title

    assert title(a=0.05, b=1.2) == "a is clearly better than b in every fold"
    assert title(a=1.2, b=0.05) == "b is clearly better than a in every fold"
    assert title(a=0.2, b=0.2) == "No clear difference between a and b over all folds"
    switch = title(a=lambda fold: 1.2 * (fold == 1), b=lambda fold: 1.2 * (fold == 2))
    assert switch == "a and b are each clearly better in some folds"
    mixed = title(a=lambda fold: 0.2 * (fold == 1), b=lambda fold: 0.12 + 0.9 * (fold != 1))
    assert mixed == "a is better than b overall, but not in 1 of 5 folds"


def test_double_lift_names_the_better_model():
    chart = comparison({"a": 0.05, "b": 1.0}).plot_double_lift("a", "b")
    assert chart.title == "a is closer to actual where it and b disagree most"
    swapped = comparison({"a": 0.05, "b": 1.0}).plot_double_lift("b", "a")
    assert swapped.title == "a is closer to actual where it and b disagree most"


def test_double_lift_rarely_names_a_model_when_neither_is_better():
    """Two models that are equally wrong. About 5% of titles may name one."""
    named = sum(
        "where a and b disagree" not in comparison(
            {"a": 0.3, "b": 0.3}, rows=2000, seed=seed, rate=0.5
        ).plot_double_lift("a", "b").title
        for seed in range(60)
    )  # fmt: skip
    assert named <= 9


# --- The numbers ----------------------------------------------------------------------------------


def test_fold_gaps_agree_with_the_other_tables(usual):
    gaps = usual.compare_folds("xgboost", "glm")
    assert gaps["fold"].to_list() == ["1", "2", "3", "4", "5", "all"]
    assert gaps["period"][0].startswith("2023-01-01")
    behind = usual.table.row(by_predicate=pl.col("model") == "glm", named=True)
    last = gaps.row(-1, named=True)
    assert [last[n] for n in ("gap", "gap_low", "gap_high")] == pytest.approx(
        [behind[n] for n in ("behind", "behind_low", "behind_high")]
    )
    first = usual.by_fold().filter(pl.col("fold") == 1, pl.col("model") == "glm")
    assert gaps["glm_explained"][0] == pytest.approx(first["explained"].item())


def test_differences_count_every_row_once(usual):
    table = usual.differences("xgboost", "glm", beyond=0.2)
    frame = usual.frame
    ratio = (frame["expected: xgboost"] / frame["expected: glm"]).to_numpy()
    shares = dict(table.group_by("group").agg(pl.col("share").sum()).iter_rows())
    assert shares["lower"] == pytest.approx((ratio < 0.8).mean())
    assert shares["higher"] == pytest.approx((ratio > 1.2).mean())
    assert table["rows"].sum() == frame.height
    assert table["exposure"].sum() == pytest.approx(frame["weight"].sum())
    width = np.diff(np.log1p(np.append(table["change_low"], table["change_high"][-1])))
    assert width == pytest.approx(width[0])


def test_differences_on_the_limit_are_within_it():
    table = count_differences(np.array([0.9, 1.1, 0.8999, 1.1001]), np.ones(4), 0.1)
    assert table.group_by("group").agg(pl.col("rows").sum()).sort("group")["rows"].to_list() == [
        1, 1, 2,
    ]  # fmt: skip
    for wrong in (0, 1, -0.1, 10):
        with pytest.raises(ValueError, match="between 0 and 1"):
            count_differences(np.ones(3), np.ones(3), wrong)


def test_short_ranges():
    assert short_ranges([(0.05718, 0.6588), (0.659, 5.973)]) == ["0.06 to 0.66", "0.66 to 5.97"]
    assert short_ranges([(0.9981, 0.9992), (0.9993, 1.0)]) == ["0.998 to 0.999", "0.999 to 1.000"]
    assert short_ranges([(-1234.5, 10.0), (10.0, 10.0)]) == ["−1,234 to 10", "10"]
    assert short_ranges([(None, None)]) == ["(missing)"]


@pytest.mark.parametrize("name", ["poisson", "gamma", "gaussian", "binary"])
def test_ranges_for_rates_hold_the_truth(name):
    rng = np.random.default_rng(0)
    rows, truth = 200, 0.2
    held = 0
    for _ in range(1000):
        actual = {
            "poisson": lambda: rng.poisson(truth, rows), "gamma": lambda: rng.gamma(1, truth, rows),
            "gaussian": lambda: rng.normal(truth, 1, rows),
            "binary": lambda: rng.random(rows) < truth,
        }[name]()  # fmt: skip
        error = actual.std(ddof=1) / np.sqrt(rows)
        low, high = rate_range(Objective.named(name), actual.mean(), error, rows)
        held += low <= truth <= high
    assert 0.92 < held / 1000 < 0.98


def test_ranges_for_rates_at_the_edge():
    poisson, gamma, binary = (Objective.named(n) for n in ("poisson", "gamma", "binary"))
    assert rate_range(poisson, 0, 0, 100) == pytest.approx((0, 0.0369), abs=1e-4)
    low, high = rate_range(poisson, 0.02, 0.0001, 100)  # two claims, whatever the spread says
    assert (low, high) == pytest.approx((0.0024, 0.0722), abs=1e-4)
    assert rate_range(gamma, 5, np.inf, 1) == (None, None)
    assert rate_range(gamma, 0, 0, 10) == (None, None)
    low, high = rate_range(binary, 1, 0, 20)
    assert 0.8 < low < 0.9 and high == 1
    z = norm.ppf(0.975)
    assert rate_range(Objective.named("gaussian"), 1, 2, 5) == pytest.approx(
        (1 - 2 * z, 1 + 2 * z), abs=1e-3
    )
