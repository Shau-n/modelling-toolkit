"""The forecasting methods. Each returns a forecast and the two ends of its range."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np

from modelling_toolkit.models.engines import require

# The values so far, how many to forecast, the season's length and the range's level
Method = Callable[[np.ndarray, int, int, float], np.ndarray]

METHODS: dict[str, Method] = {}
LIBRARIES = {"chronos": ("chronos-forecasting", "torch", "transformers")}
CLASSICAL = ("statsforecast", "coreforecast")
CHRONOS = "amazon/chronos-2"

_LONGEST = 24  # ETS and ARIMA cannot follow a longer season by themselves
_FEW_SEASONS = 4
_SEASONAL = 0.05  # the p-value below which a short history has a season


def method(name: str) -> Callable[[Method], Method]:
    def register(function: Method) -> Method:
        METHODS[name] = function
        return function

    return register


def combine(forecasts: Sequence[np.ndarray]) -> np.ndarray:
    """The median forecast, within the widest range.

    The methods' own ranges are too narrow, because each assumes that its model is the right one.
    """
    stacked = np.stack(forecasts)
    middle = np.median(stacked[:, 0], axis=0)
    return np.stack([middle, stacked[:, 1].min(axis=0), stacked[:, 2].max(axis=0)])


def repeat(values: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """A forecast that repeats the last season. A useful forecast should beat it."""
    return np.resize(values[-season:], horizon)


@method("ets")
def ets(values: np.ndarray, horizon: int, season: int, level: float) -> np.ndarray:
    """Exponential smoothing, with the kind of error, trend and season chosen by AICc."""
    models = require("statsforecast.models", "forecasting")
    if factors := _short_season(values, season):
        return _around(factors, values, horizon, lambda rest: ets(rest, horizon, 1, level))
    if season > _LONGEST:
        model = models.MSTL(season, trend_forecaster=models.AutoETS(model="ZZN"))
    else:
        model = models.AutoETS(season)
    return _run(model, values, horizon, level)


@method("arima")
def arima(values: np.ndarray, horizon: int, season: int, level: float) -> np.ndarray:
    """ARIMA, with its orders chosen by a stepwise search on AICc."""
    models = require("statsforecast.models", "forecasting")
    season = season if season <= _LONGEST else 1
    return _run(models.AutoARIMA(season_length=season, approximation=True), values, horizon, level)


@method("theta")
def theta(values: np.ndarray, horizon: int, season: int, level: float) -> np.ndarray:
    """Theta, which averages a long-run trend with recent changes."""
    models = require("statsforecast.models", "forecasting")
    if factors := _short_season(values, season):
        return _around(factors, values, horizon, lambda rest: theta(rest, horizon, 1, level))
    return _run(models.AutoTheta(season), values, horizon, level)


@method("chronos")
def chronos(values: np.ndarray, horizon: int, season: int, level: float) -> np.ndarray:
    """Chronos-2, a network trained by Amazon on many other series. It finds the season itself."""
    torch = require("torch", "neural")
    quantiles = [0.5, (1 - level) / 2, (1 + level) / 2]
    found, _ = _network().predict_quantiles(
        [torch.tensor(values, dtype=torch.float32)],
        prediction_length=horizon,
        quantile_levels=quantiles,
    )
    return np.asarray(found[0], dtype=float).reshape(horizon, 3).T


@lru_cache
def _network():
    return require("chronos", "neural").Chronos2Pipeline.from_pretrained(CHRONOS)


def _short_season(values: np.ndarray, season: int) -> tuple[bool, np.ndarray] | None:
    """The effect of each part of the season, if a short history clearly has one.

    ETS and Theta decide this for themselves, but mostly miss it in fewer than four seasons. The
    effects come from a regression on a straight line and the season, and multiply the rest of the
    series if every value is positive.
    """
    count = len(values)
    if season == 1 or season > _LONGEST or not 2 * season <= count < _FEW_SEASONS * season:
        return None
    from scipy.stats import f as f_distribution

    multiply = bool(values.min() > 0)
    y = np.log(values) if multiply else values
    steps = np.arange(count)
    line = np.column_stack([np.ones(count), steps])
    both = np.column_stack([line, steps[:, None] % season == np.arange(1, season)])
    effects = np.linalg.lstsq(both, y, rcond=None)[0]
    left = ((y - both @ effects) ** 2).sum()
    without = ((y - line @ np.linalg.lstsq(line, y, rcond=None)[0]) ** 2).sum()
    freedom = count - both.shape[1]
    if without - left <= 1e-9 * (y**2).sum():  # flat, or a straight line
        return None
    ratio = (without - left) / (season - 1) / max(left / freedom, 1e-300)
    if f_distribution.sf(ratio, season - 1, freedom) >= _SEASONAL:
        return None
    factors = np.concatenate([[0.0], effects[2:]])
    return multiply, factors - factors.mean()


def _around(
    season: tuple[bool, np.ndarray],
    values: np.ndarray,
    horizon: int,
    forecast: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Take the season out, forecast the rest, and put the season back."""
    multiply, factors = season
    every = np.resize(factors, len(values) + horizon)
    past, ahead = every[: len(values)], every[len(values) :]
    if multiply:
        return forecast(values / np.exp(past)) * np.exp(ahead)
    return forecast(values - past) + ahead


def _run(model, values: np.ndarray, horizon: int, level: float) -> np.ndarray:
    percent = round(100 * level, 1)
    percent = int(percent) if percent == int(percent) else percent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = model.forecast(y=values, h=horizon, level=[percent])
    names = ("mean", f"lo-{percent}", f"hi-{percent}")
    return np.stack([np.asarray(found[name], dtype=float) for name in names])
