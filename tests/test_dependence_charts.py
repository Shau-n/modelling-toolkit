"""Charts of copulas and totals: how they look, and awkward data."""

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest
from scipy import stats

from chart_checks import check_image, check_layout
from modelling_toolkit import CombineRisks, FitCopula, LoadData
from modelling_toolkit.dependence.pairs import Pair
from modelling_toolkit.dependence.vine import Vine

SIZES = ["page", "slide", "wide", "phone", (6, 6)]
LONG = "A name of forty letters, as some have now"


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


def fit(columns, **options):
    return FitCopula(LoadData(pl.DataFrame(columns), "Loss", name="made up"), list(columns),
                     **options)  # fmt: skip


@cache
def two():
    shares = Vine((0, 1), {(1, 0): Pair("gumbel", (1.7,))}).draw(
        np.random.default_rng(0).random((1200, 2))
    )
    return fit({"Loss": stats.lognorm(1.5, scale=9000).ppf(shares[:, 0]).round(),
                "Expense": stats.lognorm(1.2, scale=2000).ppf(shares[:, 1]).round()},
               family="gumbel")  # fmt: skip


@cache
def four():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((1000, 4)) + 0.8 * rng.standard_normal((1000, 1))
    z[:, 3] *= -1
    values = np.maximum(np.exp(z) - 0.7, 0)
    return fit(
        dict(zip(["Loss", "Expense", "Injury", "Recovery"], values.T, strict=True)),
        family="gaussian",
    )


@cache
def total():
    parts = {"Motor": {"mean": 300, "cv": 0.1}, "Property": {"mean": 150, "cv": 0.25},
             "Liability": {"mean": 120, "cv": 0.3}}  # fmt: skip
    return CombineRisks(parts, 0.25, degrees=4, draws=20_000)


CHARTS = {
    "pair": lambda **options: two().plot(**options),
    "spaces": lambda **options: two().plot_spaces(**options),
    "tails": lambda **options: two().plot_tails(**options),
    "grid": lambda **options: four().plot(**options),
    "total": lambda **options: total().plot(**options),
    "diversification": lambda **options: total().plot_diversification(**options),
}


@pytest.mark.parametrize("name", CHARTS)
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](), f"dependence_{name}", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_has_room(name, size):
    check_layout(CHARTS[name](size=size))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_long_names(name, size):
    labels = dict.fromkeys(["Loss", "Expense", "Motor", "Property"], LONG)
    check_layout(CHARTS[name](size=size, labels=labels))


def test_copes_with_counts_and_zeros():
    rng = np.random.default_rng(2)
    rate = rng.gamma(1, 0.4, 600)
    copula = fit({"Loss": rng.poisson(rate), "Expense": rng.poisson(rate)})
    for draw in (copula.plot, copula.plot_spaces, copula.plot_tails):
        check_layout(draw())


def test_titles_say_what_was_found():
    assert "more closely linked when they are large" in two().plot().title
    assert "fits at both ends" in two().plot_tails().title
    rng = np.random.default_rng(3)
    apart = fit({"Loss": rng.random(400), "Expense": rng.random(400)}, family="gaussian")
    assert "no clear link" in apart.plot().title
    assert "than if risks were independent" in total().plot().title
    assert "27%" in total().plot_diversification().title


def test_independent_risks_need_no_second_curve():
    apart = CombineRisks({"A": {"mean": 5, "cv": 0.1}, "B": {"mean": 5, "cv": 0.1}})
    chart = apart.plot()
    assert "independent" not in chart.title
    check_layout(chart)
