"""Charts of forecasts: what they claim, how they look, and awkward data."""

import datetime as dt
import warnings
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from modelling_toolkit import ForecastSeries, LoadData
from modelling_toolkit.charts.style import palette
from modelling_toolkit.charts.words import find_misses
from modelling_toolkit.forecasting import methods
from modelling_toolkit.forecasting.forecast import Forecast, _forecast
from modelling_toolkit.forecasting.series import PERIODS
from modelling_toolkit.forecasting.summaries import score, usual_season

LONG = "A name of forty letters, as some have now"
SIZES = ["page", "slide", "wide", "phone", (6, 6)]


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


def stand_in(shift: float, width: float):
    """A method that takes no fitting, so that a better library does not change the pictures."""

    def forecast(values, horizon, season, level):
        middle = np.resize(values[-2 * season :], (2, season)).mean(axis=0) + shift * values.std()
        middle = np.resize(middle, horizon)
        grow = width * np.abs(values).mean() / 150 * (1 + np.arange(horizon) / horizon)
        return np.stack([middle, middle - grow, middle + grow])

    return forecast


def forecast(series, *, every="1mo", horizon=12, level=0.9, by="State", label="Claims",
             width=8.0, names=("ets", "arima", "theta")) -> Forecast:  # fmt: skip
    """From lists of values by name, or one list. All of it is real apart from the methods."""
    several = isinstance(series, dict)
    parts = []
    for name, values in (series if several else {"": series}).items():
        dates = pl.select(
            pl.date_ranges(
                pl.date(2016, 1, 4 if every == "1w" else 1), dt.date(2199, 1, 1), every
            ).explode()
        ).to_series()
        parts.append(pl.DataFrame({by: name, "period": dates[: len(values)],
                                   "actual": np.asarray(values, dtype=float)}))  # fmt: skip
    keys = [by] if several else []
    frame = pl.concat(parts).select(*keys, "period", "actual")
    stand_ins = {name: stand_in(0.2 * i - 0.1, width * (1 + 0.3 * i))
                 for i, name in enumerate(names)}  # fmt: skip
    with patch.dict(methods.METHODS, stand_ins):
        found, meta = _forecast(frame, PERIODS[every], [], horizon, keys, list(names), level)
    return Forecast(found, {**meta, "name": "made up for tests", "label": label})


def wave(count=96, *, season=12, noise=8.0, seed=0, size=1.0, swing=20.0):
    steps = np.arange(count)
    noise = np.random.default_rng(seed).normal(0, noise, count)
    return size * (150 + 0.4 * steps + swing * np.sin(2 * np.pi * steps / season) + noise)


STATES = {"NSW": 3.0, "VIC": 2.4, "QLD": 1.9, "WA": 1.0, "SA": 0.6, "TAS": 0.2, "ACT": 0.15}


@pytest.fixture(scope="module")
def one():
    return forecast(wave())


@pytest.fixture(scope="module")
def many():
    return forecast({name: wave(seed=i, size=size) for i, (name, size) in
                     enumerate(STATES.items())})  # fmt: skip


SINGLE = {
    "ahead": lambda result, *series, **options: result.plot(*series, **options),
    "past": lambda result, *series, **options: result.plot_past(*series, **options),
    "methods": lambda result, *series, **options: result.plot_methods(*series, **options),
    "season": lambda result, *series, **options: result.plot_season(*series, **options),
}
MANY = {
    "series": lambda result, **options: result.plot_series(**options),
    "series_relative": lambda result, **options: result.plot_series(relative=True, **options),
}


# --- Past forecasts are kept ----------------------------------------------------------------------


def test_past_forecasts_are_kept_beside_what_happened():
    values = wave(60)
    months = pl.date_range(dt.date(2018, 1, 1), dt.date(2022, 12, 1), "1mo", eager=True)
    data = LoadData(pl.DataFrame({"Month": months, "Claims": values}), "Claims")
    result = ForecastSeries(data, 6, methods="theta")
    past = result.past
    assert past.columns == ["method", "known_to", "period", "actual", "forecast", "low", "high"]
    assert past["method"].unique().sort().to_list() == ["combined", "repeat", "theta"]
    assert past.height == 3 * 3 * 6
    assert (past["known_to"] < past["period"]).all()
    assert past["known_to"].unique().sort().to_list() == [months[41], months[47], months[53]]
    truth = dict(zip(months, values, strict=True))
    assert past["actual"].to_list() == [truth[period] for period in past["period"]]
    # The same values as before each test, forecast on their own, give the same forecast.
    alone = methods.METHODS["theta"](values[:48], 6, 12, 0.9)
    test = past.filter(method="theta", known_to=months[47])
    assert pytest.approx(alone) == test.select("forecast", "low", "high").to_numpy().T
    assert past.filter(method="repeat")["low"].is_null().all()
    assert score(past).sort("method").equals(result.scores.sort("method"))
    assert result.table.height == 6 and result.history.height == 60
    assert ForecastSeries(data, 6, methods="theta").past.equals(past)  # from the cache


def test_past_forecasts_of_several_series(many):
    assert many.past.columns[:2] == ["State", "method"]
    assert set(many.past["State"]) == set(STATES)
    assert many.past.group_by("State", "method", "known_to").len()["len"].unique().to_list() == [12]


# --- How they look --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["past", "methods", "season"])  # test_charts.py has the forecast
def test_looks_as_approved(one, name, request):
    check_image(SINGLE[name](one), f"forecast_{name}", request.config)


@pytest.mark.parametrize("name", MANY)
def test_many_series_look_as_approved(many, name, request):
    check_image(MANY[name](many), f"forecast_{name}", request.config)


@pytest.mark.parametrize("size", SIZES)
def test_has_room(one, many, size):
    for draw in SINGLE.values():
        check_layout(draw(one, size=size))
    for draw in MANY.values():
        check_layout(draw(many, size=size))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
def test_copes_with_long_names(size):
    named = {f"{LONG} {i}": wave(48, seed=i) for i in range(5)}
    result = forecast(named, label="Claims per Exposure")
    labels = {"Claims per Exposure": f"{LONG} ($)", "ets": LONG, "State": LONG}
    for draw in SINGLE.values():
        check_layout(draw(result, f"{LONG} 1", size=size, labels=labels))
    for draw in MANY.values():
        check_layout(draw(result, size=size, labels=labels))


@pytest.mark.parametrize(
    ("every", "count", "season", "horizon"),
    [("1d", 120, 7, 28), ("1w", 200, 52, 13), ("1mo", 40, 12, 1), ("1q", 40, 4, 4),
     ("1y", 20, 1, 3), ("1mo", 9, 12, 3), ("1mo", 300, 12, 24)],
)  # fmt: skip
def test_copes_with_every_period(every, count, season, horizon):
    values = wave(count, season=season)
    result = forecast(values, every=every, horizon=horizon)
    pair = forecast({"a": values, "b": values / 2}, every=every, horizon=horizon)
    for size in ("page", "phone"):
        for name, draw in SINGLE.items():
            if name == "season" and season == 1:
                with pytest.raises(ValueError, match="no pattern within a year"):
                    draw(result)
            elif count == 9 and name in ("past", "methods"):
                with pytest.raises(ValueError, match="too little history to test"):
                    draw(result)
            else:
                check_layout(draw(result, size=size))
        for draw in MANY.values():
            check_layout(draw(pair, size=size))


@pytest.mark.parametrize("case", ["zero", "flat", "negative", "huge", "tiny", "rare"])
def test_copes_with_awkward_values(case):
    values = {
        "zero": np.zeros(60), "flat": np.full(60, 5.0), "negative": wave(60) - 160,
        "huge": wave(60) * 1e9, "tiny": wave(60) * 1e-6,
        "rare": np.random.default_rng(1).poisson(0.3, 60),
    }[case]  # fmt: skip
    result, pair = forecast(values), forecast({"a": values, "b": values})
    for size in ("page", "phone"):
        for name, draw in SINGLE.items():
            if case == "zero" and name == "methods":
                with pytest.raises(ValueError, match="was zero, so methods cannot be ranked"):
                    draw(result)
            else:
                check_layout(draw(result, size=size))
        check_layout(pair.plot_series(size=size))
    if case == "zero":
        with pytest.raises(ValueError, match="average above zero"):
            pair.plot_series(relative=True)


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("count", [1, 2, 12, 60])
def test_copes_with_any_number_of_series(count, size):
    result = forecast({f"G{i}": wave(48, seed=i, size=0.9**i) for i in range(count)})
    chart = result.plot_series(size=size)
    check_layout(chart)
    check_layout(result.plot_methods(size=size))
    if count == 60:
        drawn = chart.table["State"].unique(maintain_order=True).to_list()
        assert drawn == [f"G{i}" for i in range(len(drawn))] and len(drawn) < 60
        assert f"The largest {len(drawn)} of 60 are shown" in chart.subtitle
        found = result.plot_series(size=size, highlight="G57")
        assert found.table["State"].to_list()[-1] == "G57"
        assert found.table["State"].n_unique() == len(drawn)


def test_tips_and_files_match_the_table(one, many, tmp_path):
    charts = {name: draw(one) for name, draw in SINGLE.items()}
    charts |= {name: draw(many) for name, draw in MANY.items()}
    for name, chart in charts.items():
        assert len(chart.tips) == chart.table.height, name
        said = " ".join(line for tip in chart.tips for line in tip.lines)
        assert "nan" not in said and "None" not in said
        assert chart.alt.startswith(chart.title)
        assert chart.save(tmp_path / f"{name}.html").stat().st_size > 1000


# --- What they say --------------------------------------------------------------------------------


def test_the_forecast_says_how_it_did_before(one):
    chart = one.plot()
    scores = {row["method"]: row for row in one.scores.to_dicts()}
    assert chart.title == "Claims by month, with a forecast of the next 12 months"
    assert f"missed by {scores['combined']['error']:.1%} on average" in chart.subtitle
    words = [text.get_text() for text in chart.figure.axes[0].texts]
    assert "Last actual, Dec 2023" in words
    assert any(word.startswith("Forecast ") for word in words)
    worse = forecast(np.tile(np.arange(12.0), 6) ** 2)  # repeats exactly
    assert "did no better than repeating the last year" in worse.plot().subtitle
    assert "did no better than repeating the last year" in worse.plot_methods().title
    assert "too little history to test" in forecast(wave(9)).plot().subtitle


def test_the_past_counts_values_inside_the_range(one):
    chart = one.plot_past()
    mine = one.past.filter(method="combined")
    inside = mine["actual"].is_between(mine["low"], mine["high"])
    assert chart.title == f"{inside.sum()} of 36 past values fell inside the forecast’s 90% range"
    assert chart.table["outside"].sum() == 36 - inside.sum()
    assert sum(tip.lines[-1] == "Outside it" for tip in chart.tips) == 36 - inside.sum()
    assert "about 1 in 10 values falls outside" in chart.subtitle
    assert "about 1 in 5 " in forecast(wave(), level=0.8).plot_past().subtitle


def test_methods_are_ranked_with_the_one_to_beat(one, many):
    chart = one.plot_methods()
    errors = {row["method"]: row["error"] for row in one.scores.to_dicts()}
    assert chart.table["error"].is_sorted()
    assert dict(chart.table.select("method", "error").iter_rows()) == pytest.approx(errors)
    assert f"{errors['combined']:.1%}" in chart.title and f"{errors['repeat']:.1%}" in chart.title
    assert chart.table["error_by_test"].list.len().to_list() == [3] * 5
    rows = [label.get_text() for label in chart.figure.axes[0].get_yticklabels()]
    assert set(rows) == {"Combined", "ETS", "ARIMA", "Theta", "Repeat last year"}
    renamed = one.plot_methods(labels={"ets": "Smoothing"}, highlight="Smoothing")
    assert renamed.is_lit("ets") and not renamed.is_lit("arima")
    assert "over 7 series" in many.plot_methods().subtitle
    one_state = many.plot_methods("NSW")
    assert one_state.title.endswith(", NSW") and "over" not in one_state.subtitle


def test_one_method_is_not_listed_twice():
    chart = forecast(wave(), names=("ets",)).plot_methods()
    assert set(chart.table["method"]) == {"ets", "repeat"}
    assert "Combined" not in chart.subtitle


def test_a_title_names_a_month_only_if_it_is_clear():
    steps = np.arange(96)
    noise = np.random.default_rng(3).normal(0, 4, 96)
    seasonal = 100 + steps + 30 * (steps % 12 == 4) - 20 * (steps % 12 == 1) + noise
    chart = forecast(seasonal).plot_season()
    assert chart.title == "Claims by month, usually high in May and low in February"
    assert "On average, May was " in chart.subtitle
    plain = forecast(100 + steps + noise).plot_season()
    assert plain.title == "Claims by month"
    assert "No month is clearly higher or lower than the rest" in plain.subtitle
    short = forecast(seasonal[:30]).plot_season()
    assert short.title == "Claims by month" and "too few years" in short.subtitle
    days = 100 - 40 * (np.arange(84) % 7 == 2) + noise[:84]  # 2016 began on a Friday
    assert forecast(days, every="1d").plot_season().title.endswith("usually low on Sunday")


@pytest.mark.parametrize("kind", ["normal", "costs", "counts", "follows on"])
def test_few_titles_name_a_month_by_chance(kind):
    """The rule allows 5%. A plain t-test on costs gave 20% to 45%."""
    rng, named, tries = np.random.default_rng(5), 0, 300
    for _ in range(tries):
        noise = rng.normal(0, 1, 72)
        for i in range(1, 72):
            noise[i] += 0.7 * noise[i - 1] * (kind == "follows on")
        values = {"costs": np.exp(noise), "counts": rng.poisson(1, 72) * 1.0}.get(kind, 20 + noise)
        table = usual_season(values, np.arange(72) % 12, 12)
        named += bool(find_misses(table["gap"], table["low"], table["high"], none=0).clear)
    assert named / tries < 0.09


def test_the_latest_year_is_in_colour_unless_others_are_named(one):
    def coloured(chart):
        return [drawn.get_color() for drawn in chart.figure.axes[0].lines if
                drawn.get_linewidth() > 2]  # fmt: skip

    assert coloured(one.plot_season()) == [palette().actual]
    assert len(coloured(one.plot_season(highlight=[2019, 2020]))) == 2
    long = forecast(wave(300))
    assert long.plot_season().table["season"].n_unique() == 10
    assert "for 10 of 25 years" in long.plot_season().subtitle
    assert 2017 in long.plot_season(highlight=2017).table["season"]
    with pytest.raises(ValueError, match="found no 1990"):
        long.plot_season(highlight=1990)


def test_series_come_largest_first_or_fastest_growing():
    growing = {"big": np.full(48, 100.0), "small": np.arange(1.0, 49), "none": np.zeros(48)}
    result = forecast(growing)
    chart = result.plot_series()
    assert chart.table["State"].unique(maintain_order=True).to_list() == ["big", "small", "none"]
    relative = result.plot_series(relative=True)
    assert "none" not in relative.table["State"]
    assert "average zero or less: 1" in relative.subtitle
    last_year = relative.table.filter(State="small").drop_nulls("actual")["actual"][-12:]
    assert last_year.mean() == pytest.approx(1)


def test_explains_which_series_to_name(one, many):
    for name, draw in SINGLE.items():
        with pytest.raises(ValueError, match="no series for NT"):
            draw(many, "NT")
        with pytest.raises(ValueError, match="takes nothing"):
            draw(one, "NSW")
        if name != "methods":
            with pytest.raises(ValueError, match="one value for each of State"):
                draw(many)
    with pytest.raises(ValueError, match="There is one series"):
        one.plot_series()
