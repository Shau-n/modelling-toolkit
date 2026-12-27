"""Charts of ruin: what they claim, how they look, and awkward cases."""

import warnings
from functools import cache

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from modelling_toolkit import EstimateRuin, FitSeverity, LoadData

SIZES = ["page", "slide", "wide", "phone", (6, 6)]


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


@cache
def ruin(**options):
    loss = 1000 * np.random.default_rng(0).pareto(2.5, 2000) * 1.5
    severity = FitSeverity(LoadData(pl.DataFrame({"loss": loss}), "loss", name="made up"))
    return EstimateRuin(severity, 50, **{"loading": 0.2, "years": (1, 5, None)} | options)


RETENTIONS = [None, 50_000, 20_000, 10_000, 5000]
CHARTS = {
    "capital": lambda **o: ruin().plot(**o),
    "capital_one_year": lambda **o: ruin(years=1).plot(**o),
    "paths": lambda **o: ruin().plot_paths(10_000, **o),
    "retentions": lambda **o: ruin().plot_retentions(RETENTIONS, reinsurance_loading=0.4, **o),
}


@pytest.mark.parametrize("name", [n for n in CHARTS if n != "capital_one_year"])
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](), f"ruin_{name}", request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_has_room(name, size):
    check_layout(CHARTS[name](size=size))


def test_titles_give_the_exact_chance():
    chart = ruin().plot_paths(10_000)
    exact = ruin().chance(10_000, years=5)["chance"][0]
    assert f"{exact:.0%}" in chart.title
    lost = chart.table.filter(pl.col("surplus") < 0)["future"].n_unique()
    assert f"{lost} of them" in chart.subtitle
    assert "1 in 200" in ruin().plot_paths().title


def test_certain_ruin_and_yearly_checks_can_be_drawn():
    check_layout(ruin(loading=-0.1, years=(1, 5)).plot())
    yearly = ruin(years=3, check="yearly", variation=0.2)
    assert "end of a year" in yearly.plot().subtitle
    assert "end of each year" in yearly.plot_paths().subtitle
