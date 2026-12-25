"""ForecastSeries on series whose future is known, and on the ways that dated rows can mislead."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import ForecastSeries, LoadData
from modelling_toolkit.forecasting import methods

MONTHS = pl.date_range(date(2018, 1, 1), date(2023, 12, 1), "1mo", eager=True)


def seasonal(months: int = len(MONTHS), noise: float = 2.0, seed: int = 0) -> np.ndarray:
    steps = np.arange(months)
    wave = 20 * np.sin(2 * np.pi * steps / 12)
    return 100 + 0.5 * steps + wave + np.random.default_rng(seed).normal(0, noise, months)


def load(target: str = "Claims", **columns):
    return LoadData(pl.DataFrame(columns), target)


@pytest.fixture
def monthly():
    return load(Month=MONTHS[:60], Claims=seasonal()[:60])


@pytest.fixture
def events() -> pl.DataFrame:
    """Single claims over three years, with none in June 2022, ending part way through a month."""
    rng = np.random.default_rng(2)
    days = [date(2021, 1, 1) + timedelta(int(day)) for day in rng.integers(0, 1105, 6000)]
    frame = pl.DataFrame({"LossDate": days, "Cost": rng.gamma(2, 500, 6000)})
    return frame.filter(pl.col("LossDate").dt.strftime("%Y-%m") != "2022-06")


def test_follows_trend_and_season_better_than_repeating_the_last_year(monthly):
    forecast = ForecastSeries(monthly)
    assert forecast.table["period"].to_list() == MONTHS[60:].to_list()
    truth = seasonal()[60:]
    assert np.abs(forecast.table["forecast"] - truth).mean() < 5
    inside = (forecast.table["low"] <= truth) & (forecast.table["high"] >= truth)
    assert inside.mean() >= 0.75
    scores = {row["method"]: row for row in forecast.scores.to_dicts()}
    assert set(scores) == {"combined", "ets", "arima", "theta", "repeat"}
    assert scores["combined"]["error"] < 0.7 * scores["repeat"]["error"]
    assert "in 3 past tests of 12 months each, it missed by" in repr(forecast).lower()


@pytest.mark.parametrize("name", ["ets", "theta"])
@pytest.mark.parametrize("months", [24, 30, 36])
@pytest.mark.parametrize("shift", [0, -100])  # effects multiply positive values, and add to others
def test_finds_the_season_in_a_short_history(name, months, shift):
    values = seasonal() + shift
    found = methods.METHODS[name](values[:months], 12, 12, 0.9)[0]
    assert np.abs(found - values[months : months + 12]).mean() < 7


def test_does_not_find_a_season_in_noise_or_a_line():
    noise = [np.random.default_rng(seed).normal(100, 5, 30) for seed in range(100)]
    assert sum(methods._short_season(values, 12) is not None for values in noise) <= 10
    assert methods._short_season(np.arange(30.0), 12) is None
    assert methods._short_season(np.full(30, 7.0), 12) is None


def test_tests_only_see_the_past(monthly, monkeypatch):
    seen = []

    def spy(values, horizon, season, level):
        seen.append(len(values))
        return np.tile(values[-1], (3, horizon))

    monkeypatch.setitem(methods.METHODS, "spy", spy)
    ForecastSeries(monthly, 6, methods="spy")
    assert seen == [54, 48, 42, 60]


def test_the_combination_is_the_median_within_the_widest_range():
    parts = [np.array([[m], [m - w], [m + w]], dtype=float) for m, w in ((1, 1), (2, 5), (9, 2))]
    assert methods.combine(parts).ravel().tolist() == [2, -3, 11]


def test_adds_up_events_and_leaves_out_the_unfinished_month(events):
    forecast = ForecastSeries(LoadData(events, "Cost"), 3)
    assert forecast.history["period"].max() == date(2023, 12, 1)
    assert forecast.history["actual"].sum() == pytest.approx(
        events.filter(pl.col("LossDate") < date(2024, 1, 1))["Cost"].sum()
    )
    quiet = forecast.history.filter(pl.col("period") == date(2022, 6, 1))
    assert quiet["actual"].item() == 0
    text = repr(forecast)
    assert "Forecast by month" in text
    assert "2024-01-01 looks incomplete" in text
    assert "1 month without data were given zero" in text
    whole = ForecastSeries(LoadData(events, "Cost"), 3, drop_partial=False)
    assert whole.history["period"].max() == date(2024, 1, 1)


def test_exposure_gives_a_rate_and_gaps_are_interpolated():
    keep = [i for i in range(60) if i != 30]
    exposure = np.linspace(100, 900, 60)
    data = load(
        Month=MONTHS[:60].gather(keep), Claims=(0.2 * exposure)[keep], Exposure=exposure[keep]
    )
    assert data.roles.exposure == "Exposure"
    forecast = ForecastSeries(data)
    assert forecast.history.height == 60
    assert forecast.history["actual"].to_numpy() == pytest.approx(0.2)
    assert forecast.table["forecast"].to_numpy() == pytest.approx(0.2, abs=1e-3)
    assert "Claims per Exposure" in repr(forecast)


def test_each_series_gets_its_own_forecast():
    parts = [
        pl.DataFrame({"Month": MONTHS, "State": state, "Claims": size * seasonal(seed=size)})
        for state, size in (("NSW", 10), ("QLD", 1))
    ]
    data = LoadData(pl.concat(parts), "Claims")
    forecast = ForecastSeries(data, 6, by="State", methods=["ets", "theta"])
    assert forecast.table.columns == ["State", "period", "forecast", "low", "high"]
    assert forecast.table.height == 12
    level = forecast.table.group_by("State").agg(pl.col("forecast").mean())
    means = dict(level.iter_rows())
    assert means["NSW"] / means["QLD"] == pytest.approx(10, rel=0.1)
    assert "2 series by State" in repr(forecast)
    assert forecast.plot("QLD").axes[0].get_title(loc="left").startswith("Claims by month, QLD")
    with pytest.raises(ValueError, match="value for each of State"):
        forecast.plot()
    with pytest.raises(ValueError, match="no series for VIC"):
        forecast.plot("VIC")


def test_a_period_that_only_some_series_have_is_zero():
    table = pl.DataFrame({"Month": MONTHS, "State": "NSW", "Claims": seasonal()})
    small = table.with_columns(State=pl.lit("ACT"), Claims=pl.lit(3.0))[10:-2].filter(
        pl.col("Month") != date(2020, 3, 1)
    )
    data = LoadData(pl.concat([table, small]), "Claims")
    act = ForecastSeries(data, 3, by="State", methods="theta").history.filter(State="ACT")
    assert act["period"].max() == MONTHS[-1]
    assert act.filter(actual=0)["period"].to_list() == [date(2020, 3, 1), *MONTHS[-2:]]


@pytest.mark.parametrize(
    ("dates", "every"),
    [
        (pl.date_range(date(2023, 1, 1), date(2023, 4, 30), "1d", eager=True), "1d"),
        (pl.date_range(date(2020, 1, 5), date(2022, 12, 25), "1w", eager=True), "1w"),
        (MONTHS.dt.month_end(), "1mo"),
        (pl.date_range(date(2015, 3, 31), date(2023, 1, 1), "1q", eager=True), "1q"),
        (pl.Series(range(2005, 2024)), "1y"),
        (pl.Series([y * 100 + m for y in range(2018, 2024) for m in range(1, 13)]), "1mo"),
    ],
)  # fmt: skip
def test_works_out_the_period(dates, every):
    values = np.random.default_rng(0).normal(50, 3, len(dates))
    data = LoadData(pl.DataFrame({"When": dates, "y": values}), "y", time="When")
    forecast = ForecastSeries(data, 2, methods="theta")
    assert forecast.meta["every"] == every
    assert forecast.history.height == len(dates)
    assert forecast.table["period"].min() > forecast.history["period"].max()


@pytest.mark.parametrize("values", [np.zeros(40), np.full(40, 5.0), np.arange(6.0)])
def test_copes_with_flat_and_short_series(values):
    forecast = ForecastSeries(load(Month=MONTHS[: len(values)], Claims=values), 3)
    assert forecast.table.select(pl.col("forecast", "low", "high").is_finite().all()).row(0) == (
        (True,) * 3
    )
    assert repr(forecast)


def test_a_range_stays_above_zero_when_the_history_does():
    values = np.random.default_rng(0).poisson(0.5, 60)
    data = load(Month=MONTHS[:60], Claims=values)
    assert ForecastSeries(data).table["low"].min() >= 0


def test_says_when_repeating_the_past_does_as_well(monkeypatch, monthly):
    monkeypatch.setitem(methods.METHODS, "bad", lambda y, h, season, level: np.zeros((3, h)))
    assert "do not rely on it" in repr(ForecastSeries(monthly, methods="bad"))


def test_is_cached_until_an_option_changes(monthly, monkeypatch):
    first = ForecastSeries(monthly, 3, methods="theta")
    monkeypatch.setitem(methods.METHODS, "theta", None)  # a second run would fail
    again = ForecastSeries(monthly, 3, methods="theta")
    assert again.table.equals(first.table)
    assert again.scores.equals(first.scores)
    with pytest.raises(ValueError, match="None of theta"):
        ForecastSeries(monthly, 4, methods="theta")


def test_chronos_joins_the_others(monthly, monkeypatch):
    class StandIn:
        """The interface of Chronos-2, whose weights are too large to download for tests."""

        def predict_quantiles(self, inputs, prediction_length, quantile_levels):
            import torch

            assert quantile_levels == pytest.approx([0.5, 0.05, 0.95])
            last = inputs[0][-1] + torch.tensor([0.0, -5.0, 5.0])
            return [last.expand(1, prediction_length, 3)], None

    monkeypatch.setattr(methods, "_network", StandIn)
    alone = ForecastSeries(monthly, 2, methods="chronos")
    last = monthly.frame["Claims"][-1]
    assert alone.table["low"].to_list() == pytest.approx([last - 5] * 2, rel=1e-5)
    assert "chronos" in ForecastSeries(monthly, 2, methods=["theta", "chronos"]).scores["method"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"methods": "prophet"}, "No method called 'prophet'"),
        ({"methods": []}, "at least one method"),
        ({"every": "2w"}, "every must be one of"),
        ({"by": "State"}, r"Not in the data: .'State'"),
        ({"by": "Claims"}, "by cannot use Claims"),
        ({"horizon": 0}, "at least 1"),
        ({"level": 95}, "between 0.5 and 0.99"),
        ({"combine": "max"}, "combine must be one of"),
    ],
)
def test_explains_a_wrong_option(monthly, options, message):
    with pytest.raises(ValueError, match=message):
        ForecastSeries(monthly, **options)


def test_explains_what_the_data_lacks():
    values = seasonal()
    with pytest.raises(ValueError, match="no time column"):
        ForecastSeries(LoadData(pl.DataFrame({"y": values}), "y", time=None))
    with pytest.raises(ValueError, match="does not hold dates"):
        words = pl.DataFrame({"y": values, "When": [f"month {i}" for i in range(len(values))]})
        ForecastSeries(LoadData(words, "y", time="When"))
    with pytest.raises(ValueError, match="only 4 months"):
        ForecastSeries(load(Month=MONTHS[:4], Claims=values[:4]))
