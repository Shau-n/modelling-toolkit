import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CleanData, EvaluateModel, FitModel, LoadData


def policies(seed: int, change: str | None = None, target: str = "count", n: int = 20_000):
    rng = np.random.default_rng(seed)
    age, region = rng.uniform(20, 80, n), rng.choice(list("ABCD"), n)
    effect = pl.Series(region).replace_strict({"A": 0.0, "B": 0.3, "C": -0.3, "D": 0.5})
    eta = -0.03 * (age - 50) + effect.to_numpy()
    eta = eta * (0.5 if change == "spread" else 1)
    eta = eta + (0.25 if change == "level" else 0) + 0.6 * ((region == "B") & (change == "group"))
    columns = {"age": age, "region": region}
    if target == "count":
        exposure = rng.uniform(0.2, 1, n)
        columns |= {"y": rng.poisson(0.15 * np.exp(eta) * exposure), "exposure": exposure}
    else:
        columns["y"] = eta + rng.normal(0, 1, n)
    exposure = "exposure" if target == "count" else None
    data = LoadData(pl.DataFrame(columns), "y", exposure=exposure, name=f"year {seed}")
    return CleanData(data)


@pytest.mark.parametrize("target", ["count", "amount"])
@pytest.mark.parametrize(
    ("change", "advice"),
    [("level", "rescale"), ("spread", "refit"), ("group", "refit")],
)
def test_advice_fits_what_changed(change, advice, target):
    model = FitModel(policies(1, target=target), "glm")
    before = EvaluateModel(model, policies(2, target=target))
    now = EvaluateModel(model, policies(3, change, target))
    drift = now.check_drift(before)
    assert drift.advice == advice
    if change == "level":
        gap = 1.284 if target == "count" else 0.25
        assert drift.level["low"] < gap < drift.level["high"]
        assert "Rescale" in repr(drift)
    if change == "group":
        first = drift.groups.row(0, named=True)
        assert (first["feature"], first["band"]) == ("region", "B")
    if change == "spread":
        assert drift.spread["now"] == pytest.approx(0.5, abs=0.15)


def test_false_alarms_are_rare():
    model = FitModel(policies(1), "glm")
    advice = []
    for seed in range(10, 30, 2):
        before, now = (EvaluateModel(model, policies(seed + i)) for i in range(2))
        advice.append(now.check_drift(before).advice)
    assert advice.count("keep") >= 7


def test_rows_of_one_customer_count_as_one():
    def repeated(seed: int, times: int):
        frame = policies(seed).frame[:4000].with_columns(customer=pl.int_range(4000) + 1_000_000)
        frame = pl.concat([frame] * times)
        return LoadData(frame, "y", exposure="exposure", group="customer")

    model = FitModel(policies(1), "glm")
    ranges = []
    for times in (1, 5):
        drift = EvaluateModel(model, repeated(3, times)).check_drift(
            EvaluateModel(model, repeated(2, times))
        )
        ranges.append(drift.spread["high"] - drift.spread["low"])
    assert ranges[1] == pytest.approx(ranges[0], rel=0.05)


def test_a_model_without_factors_and_new_levels():
    before, now = policies(2), policies(3)
    now = now.with_frame(now.frame.with_columns(region=pl.col("region").replace("D", "Z")))
    for engine in ("mean", "glm"):
        model = FitModel(policies(1), engine)
        repr(EvaluateModel(model, now).check_drift(EvaluateModel(model, before)))


def test_results_must_be_of_one_model():
    data = policies(1)
    first, second = (EvaluateModel(FitModel(data, name), policies(2)) for name in ("glm", "mean"))
    with pytest.raises(ValueError, match="different models"):
        first.check_drift(second)
