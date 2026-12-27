"""A link chosen for a GLM, against data made with that link."""

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from modelling_toolkit import CompareLinks, FitModel, LoadData, LoadModel
from modelling_toolkit.models.links import make_link

AVERAGES = {
    "identity": lambda eta: 100 * eta,
    "root": lambda eta: 100 * eta**2,
    "log": lambda eta: 60 * np.exp(eta),
}


def make(link, rows=6000, seed=0):
    rng = np.random.default_rng(seed)
    age, area = rng.uniform(18, 80, rows), rng.choice(list("ABC"), rows)
    eta = 0.3 + 0.02 * age + np.where(area == "B", 0.6, 0.0)
    if link in AVERAGES:
        target = rng.gamma(4, AVERAGES[link](eta) / 4)
    else:
        target = (rng.random(rows) < make_link(link).inverse(eta - 2.2)).astype(int)
    return LoadData(pl.DataFrame({"Age": age, "Area": area, "y": target}), "y", name="made up")


@pytest.mark.parametrize("link", ["log", "identity", "root", 0.3, -0.5, "probit", "cloglog"])
def test_links_go_there_and_back(link):
    chosen = make_link(link)
    average = np.array([0.02, 0.4, 0.9])
    eta = chosen.of(average)
    np.testing.assert_allclose(chosen.inverse(eta), average, rtol=1e-9)
    assert (np.diff(eta) > 0).all() or (np.diff(eta) < 0).all()


@pytest.mark.parametrize("link", AVERAGES)
def test_finds_the_link_that_made_the_data(link):
    compared = CompareLinks(make(link))
    true = {"log": 0.0, "root": 0.5, "identity": 1.0}[link]
    assert compared.best_power == pytest.approx(true, abs=0.2)
    assert compared.usual_is_fine == (link == "log")


def test_the_link_reaches_the_predictions():
    """The link was once passed to glum alone, and predictions still used the exponential."""
    data = make("identity")
    model = FitModel(data, "glm", params={"link": "identity"})
    usual = FitModel(data, "glm")
    assert model.metrics["deviance_explained"] > usual.metrics["deviance_explained"]
    predicted = model.predict(data).to_numpy()
    assert predicted.mean() == pytest.approx(data.frame["y"].mean(), rel=1e-3)
    # Area adds the same amount at every age.
    ages = [20.0, 50.0, 80.0]
    a, b = (model.predict(pl.DataFrame({"Age": ages, "Area": [area] * 3})).to_numpy()
            for area in "AB")  # fmt: skip
    np.testing.assert_allclose(b - a, 60, atol=6)
    np.testing.assert_allclose(np.ptp(b - a), 0, atol=1e-6)


@pytest.mark.parametrize("link", ["probit", "cloglog"])
def test_yes_or_no_links(link, tmp_path):
    data = make(link)
    model = FitModel(data, "glm", params={"link": link})
    predicted = model.predict(data)
    assert predicted.min() > 0 and predicted.max() < 1
    assert predicted.mean() == pytest.approx(data.frame["y"].mean(), rel=1e-3)
    again = LoadModel(model.save(tmp_path / "model"))
    assert again.predict(data).to_list() == pytest.approx(predicted.to_list())


@pytest.mark.parametrize(
    ("engine", "params", "message"),
    [
        ("glm", {"link": "logg"}, "log"),
        ("glm", {"link": "probit"}, "an amount or a count"),
        ("glm + features + interactions", {"link": "root"}, "link"),
        ("gam", {"link": "identity"}, "link"),
        ("glm + tails", {"link": "root"}, "a GLM on its own"),
        ("glm", {"link": "root", "monotone": {"Age": "increasing"}}, "a GLM on its own"),
        ("glm and xgboost", {"glm.link": "root"}, "a GLM on its own"),
    ],
)
def test_says_what_is_wrong(engine, params, message):
    with pytest.raises((ValueError, TypeError), match=message):
        FitModel(make("log", 500), engine, params=params)


# --- Charts ---------------------------------------------------------------------------------------


@cache
def compared(link):
    return CompareLinks(make(link, 3000))


@pytest.mark.parametrize(("link", "name"), [("root", "power"), ("cloglog", "rows")])
def test_looks_as_approved(link, name, request):
    check_image(compared(link).plot(), f"links_{name}", request.config)


@pytest.mark.parametrize("size", ["page", "slide", "wide", "phone", (6, 6)])
@pytest.mark.parametrize("link", ["root", "cloglog"])
def test_has_room(link, size):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        check_layout(compared(link).plot(size=size))
