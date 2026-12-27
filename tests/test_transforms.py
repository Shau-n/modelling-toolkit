"""FitTransform against known transforms, and the features made from them."""

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest
from scipy import stats

from chart_checks import check_image, check_layout
from modelling_toolkit import FitModel, FitTransform, LoadData, settings
from modelling_toolkit.transforms.ways import WAYS, Learned

LONG = "A name of forty letters, as some have now"


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


def costs(rows=4000, seed=0):
    return np.random.default_rng(seed).lognormal(7, 1.3, rows)


@pytest.mark.parametrize("way", WAYS)
def test_goes_there_and_back(way):
    values = np.random.default_rng(1).beta(2, 5, 3000)
    learned = Learned.of(way, values)
    np.testing.assert_allclose(learned.back(learned.forward(values)), values, rtol=1e-6)
    grid = np.linspace(values.min(), values.max(), 50)
    assert (np.diff(learned.forward(grid)) > 0).all()


@pytest.mark.parametrize("way", ["box-cox", "yeo-johnson"])
def test_powers_match_scipy(way):
    values = np.random.default_rng(2).gamma(2, 500, 3000)
    learned = FitTransform(values, way=way).learned
    scaled = values / learned["size"]  # which Yeo-Johnson depends on, and Box-Cox does not
    fitted = stats.boxcox(scaled)[1] if way == "box-cox" else stats.yeojohnson(scaled)[1]
    assert learned["power"] == pytest.approx(fitted, abs=0.002)
    assert learned["low"] < learned["power"] < learned["high"]


def test_chooses_the_simplest_curve():
    assert FitTransform(costs()).way == "log"
    assert FitTransform(np.random.default_rng(0).normal(5, 1, 3000)).way == "none"
    assert FitTransform(np.random.default_rng(0).normal(8, 1, 3000) ** 2).way == "root"


def test_residuals_become_uniform_and_then_normal():
    """Any distribution to shares, to normal scores, and on to another distribution."""
    ratios = np.random.default_rng(3).gamma(2, 0.5, 5000)
    shares = FitTransform(ratios, way="uniform")(ratios)
    assert stats.kstest(shares, "uniform").pvalue > 0.99
    scores = FitTransform(ratios, way="normal")
    assert stats.kstest(scores(ratios), "norm").pvalue > 0.99
    other = costs()
    moved = FitTransform(other, way="uniform").back(shares)
    np.testing.assert_allclose(
        np.quantile(moved, [0.1, 0.5, 0.9]), np.quantile(other, [0.1, 0.5, 0.9]), rtol=0.01
    )
    assert np.isfinite(scores(np.array([-1.0, 1e9]))).all()  # beyond what it learned from


def test_going_back_from_an_average_needs_the_residuals():
    values = costs(20_000)
    transform = FitTransform(values, way="log")
    z = transform(values)
    found = transform.back_mean(np.array([z.mean()]), z - z.mean())[0]
    assert found == pytest.approx(values.mean(), rel=0.01)
    assert transform.back(np.array([z.mean()]))[0] < 0.5 * values.mean()


def test_says_when_an_average_cannot_be_trusted(capsys, monkeypatch):
    """A power below 0 has a ceiling, past which there is nothing to go back to."""
    monkeypatch.setattr(settings, "verbose", True)
    values = stats.lomax(2, scale=1000).rvs(20_000, random_state=np.random.default_rng(0))
    transform = FitTransform(values, way="yeo-johnson")
    assert transform.learned["power"] < 0
    z = transform(values)
    spread = z - z.mean()
    assert transform.back_mean(z.mean(), spread) == pytest.approx(values.mean(), rel=0.05)
    assert "note" not in capsys.readouterr().out
    with pytest.raises(ValueError, match="averages are infinite"):
        transform.back_mean(z.mean() + z.std(), spread)
    ceiling = -1 / transform.learned["power"]
    close = ceiling - np.quantile(spread, 0.9995) - 1e-6  # the highest residual it uses
    assert np.isfinite(transform.back_mean(close, spread))
    assert "one residual brings more than half" in capsys.readouterr().out


def test_keeps_the_form_of_what_it_is_given():
    transform = FitTransform(costs(), way="log")
    series = transform(pl.Series("Cost", [1.0, None, np.e]))
    assert isinstance(series, pl.Series) and series.name == "Cost"
    assert series.is_null().sum() + series.is_nan().sum() == 1
    assert isinstance(transform(np.ones(3)), np.ndarray)


@pytest.mark.parametrize(
    ("values", "options", "message"),
    [
        ([0.0, *range(1, 30)], {"way": "log"}, "'log' needs"),
        ([1.0] * 30, {}, "the same on every row"),
        ([1.0, 2.0], {}, "2 known values"),
        (list(range(30)), {"way": "boxcox"}, "box-cox"),
    ],
)
def test_says_what_is_wrong(values, options, message):
    with pytest.raises(ValueError, match=message):
        FitTransform(np.array(values, dtype=float), **options)


def test_transforms_work_as_features():
    """A straight line in log income, which a GLM with a line in income itself would miss."""
    rng = np.random.default_rng(4)
    income = rng.lognormal(10, 1, 3000)
    frame = pl.DataFrame({"Income": income, "y": rng.poisson(0.2 * (income / 2e4) ** 0.5)})
    data = LoadData(frame, "y", name="made up")
    names = ["log of Income", "normal score of Income", "box-cox of Income", "root of Income"]
    model = FitModel(data, "glm", objective="poisson", params={"features": names})
    assert set(names) <= set(model.features)
    predicted = model.predict(data)
    assert np.corrcoef(np.log(predicted), np.log(income))[0, 1] > 0.95


# --- Charts ---------------------------------------------------------------------------------------


@cache
def example(way="auto"):
    data = LoadData(pl.DataFrame({"Cost": costs(1500)}), "Cost", name="made up")
    return FitTransform(data, "Cost", way=way)


CHARTS = {
    "transform": lambda **options: example().plot(**options),
    "ways": lambda **options: example().plot_ways(**options),
}


@pytest.mark.parametrize("name", CHARTS)
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](), f"transforms_{name}", request.config)


@pytest.mark.parametrize("size", ["page", "slide", "wide", "phone", (6, 6)])
@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize("labels", [{}, {"Cost": LONG}], ids=["short", "long"])
def test_has_room(name, size, labels):
    check_layout(CHARTS[name](size=size, labels=labels))


@pytest.mark.parametrize("way", ["uniform", "normal", "none"])
def test_draws_every_kind(way):
    check_layout(example(way).plot())


def test_copes_with_many_zeros():
    values = np.where(np.arange(1000) % 3 == 0, 0.0, costs(1000))
    transform = FitTransform(values)
    assert "33%" in repr(transform)
    check_layout(transform.plot())
    check_layout(transform.plot_ways())
