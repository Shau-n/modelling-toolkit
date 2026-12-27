"""``+ tails``: corrections at the ends of features and for the largest losses, and their chart."""

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from engine_examples import EXAMPLES
from modelling_toolkit import CompareModels, EvaluateModel, FitModel, LoadData, LoadModel, SplitData
from modelling_toolkit.models.tails import HIGH, LOW, METHODS, Tail, find_end

COLUMNS = ["insured", "age", "segment"]


def simulate(n: int = 8000, *, bias: float = 1.0, seed: int = 0):
    """Counts where one segment is far worse than a GLM can say, for the largest sums insured."""
    rng = np.random.default_rng(seed)
    insured, age = rng.uniform(0, 100, n), rng.uniform(18, 80, n)
    segment, exposure = rng.choice(list("abc"), n), rng.uniform(0.3, 1, n)
    mean = 0.6 * np.exp(0.005 * insured + 0.3 * (segment == "b"))
    mean = mean * np.exp(bias * np.clip((insured - 90) / 5, 0, 1) * (segment == "a"))
    frame = pl.DataFrame({
        "y": rng.poisson(mean * exposure), "exposure": exposure, "insured": insured, "age": age,
        "segment": segment,
    })  # fmt: skip
    return frame, mean


def amounts(n: int = 6000, seed: int = 0) -> pl.DataFrame:
    """Heavy losses, where only ``b`` has the very largest."""
    rng = np.random.default_rng(seed)
    segment, x = rng.choice(["a", "b"], n), rng.normal(size=n)
    loss = 1000 * np.exp(0.2 * x) * rng.gamma(2, 0.5, n)
    huge = (segment == "b") & (rng.uniform(size=n) < 0.03)
    loss = np.where(huge, 50_000 * (1 + rng.pareto(3, n)), loss)
    return pl.DataFrame({"loss": loss, "x": x, "segment": segment})


def load(frame: pl.DataFrame):
    return LoadData(frame, "y", exposure="exposure", keep=COLUMNS)


def off(model, frame, mean) -> float:
    """How far the model is from the truth where the bias is."""
    there = ((frame["insured"] > 95) & (frame["segment"] == "a")).to_numpy()
    return abs(np.log(model.predict(frame, per_unit=True).to_numpy() / mean)[there]).mean()


@pytest.mark.parametrize("method", ["auto", *METHODS])
def test_finds_a_segment_that_differs_in_a_tail(method):
    frame, mean = simulate()
    plain = FitModel(load(frame), "glm")
    model = FitModel(load(frame), "glm", params={"tails": method})
    found = model.meta["tails"]["ends"]
    assert (found[0]["feature"], found[0]["side"], found[0]["axis"][0]) == (
        "insured", HIGH, "segment",
    )  # fmt: skip
    assert off(model, frame, mean) < 0.6 * off(plain, frame, mean)
    assert model.metrics["actual_vs_expected"] == pytest.approx(1)


@pytest.mark.parametrize("seed", range(5))
def test_corrects_nothing_when_nothing_is_wrong(seed):
    model = FitModel(load(simulate(4000, bias=0, seed=seed)[0]), "glm + tails")
    assert model.meta["tails"] is None
    assert "No feature needed a correction." in model.meta["notes"]


def test_rows_of_one_customer_do_not_look_like_a_tail():
    """Each customer's five rows share luck that no feature explains, so they are one result."""
    found = {None: 0, "customer": 0}
    for seed in range(6):
        rng, each = np.random.default_rng(seed), np.repeat(np.arange(1200), 5)
        hidden, frame = rng.gamma(1, 1, 1200)[each], simulate(1200, bias=0, seed=seed)[0][each]
        mean = np.exp(0.004 * frame["insured"].to_numpy()) * hidden
        frame = frame.with_columns(y=pl.Series(rng.poisson(mean)), customer=pl.Series(each))
        for group in found:
            data = LoadData(
                frame.drop("exposure"), "y", keep=COLUMNS, group=group,
                exclude=[] if group else ["customer"],
            )  # fmt: skip
            model = FitModel(data, "glm", params={"tails": "features"})
            found[group] += model.meta["tails"] is not None
    assert found["customer"] <= 1 < found[None]


@pytest.mark.parametrize("engine", EXAMPLES)
def test_every_engine_can_have_tails(engine, tmp_path):
    train, test, _ = SplitData(load(simulate(3000, bias=2)[0]))
    params = {**EXAMPLES[engine].quick, "tails": {"features": ["insured"], "share": 0.15}}
    model = FitModel(train, engine, params=params)
    loaded = LoadModel(model.save(tmp_path / "tails.model"))
    raw = test.frame.select("exposure", *COLUMNS)
    assert loaded.predict(raw).to_list() == pytest.approx(model.predict(test).to_list())


def test_terms_and_effects_add_up_to_the_prediction():
    frame, _ = simulate()
    model = FitModel(load(frame), "glm + tails")
    terms = model.terms.filter(pl.col("feature").str.starts_with("insured above"))
    assert terms["feature"].n_unique() == 2  # the tail, and its segments
    shares = terms.group_by("feature").agg(pl.col("exposure_share").sum())["exposure_share"]
    assert shares.to_list() == pytest.approx([1, 1], abs=1e-6)
    check_layout(model.plot_importance())
    check_layout(model.plot_prediction(frame.head(1)))


def test_a_correction_starts_from_nothing_and_is_flat_beyond_the_data():
    tail = Tail("x", HIGH, [10.0, 20.0, 40.0])
    from modelling_toolkit.models.encoding import Inputs

    x = np.array([5, 10, 10.001, 20, 30, 40, 1e9, np.nan])
    rows, stretches = tail.place(Inputs({"x": x}, {}, len(x)))
    assert rows.tolist() == [2, 3, 4, 5, 6]
    assert stretches.sum(1) == pytest.approx([0, 1, 1.5, 2, 2], abs=1e-3)


def test_ends_hold_no_more_than_the_share_asked_for():
    x = np.append(np.arange(1000.0), np.nan)
    weight = np.ones(1001)
    for side in (LOW, HIGH):
        tail = find_end("x", side, x, weight, 0.05)
        beyond = x > tail.knots[0] if side == HIGH else x < tail.knots[0]
        assert 20 <= beyond.sum() <= 50
    assert find_end("x", HIGH, np.repeat([0.0, 1.0], 500), np.ones(1000), 0.05) is None
    assert find_end("x", HIGH, np.arange(50.0), np.ones(50), 0.05) is None  # too few rows


def test_large_losses_are_spread_and_loaded_where_they_are_more_common():
    frame = amounts()
    data = LoadData(frame, "loss", keep=["x", "segment"])
    params = {"tails": {"features": False, "large_from": 20_000}}
    model = FitModel(data, "glm", objective="gamma", params=params)
    large = model.meta["tails"]["large"]
    assert large["from"] == 20_000 and [g["axis"][0] for g in large["groups"]] == ["segment"]
    expected = frame.with_columns(p=model.predict(frame)).group_by("segment").agg(
        ratio=pl.col("loss").mean() / pl.col("p").mean()
    )  # fmt: skip
    assert expected["ratio"].to_list() == pytest.approx([1, 1], abs=0.15)
    assert model.metrics["actual_vs_expected"] == pytest.approx(1)
    assert any(name.startswith("Losses above 20,000") for name in model.terms["feature"])


def test_yes_or_no_and_signed_targets_work():
    frame, _ = simulate(6000, bias=2)
    rng = np.random.default_rng(1)
    signed = 0.05 * frame["insured"].to_numpy() + rng.normal(size=6000)
    signed += 3 * ((frame["insured"] > 93) & (frame["segment"] == "a")).to_numpy()
    for target in ((frame["y"] > 0).cast(pl.Int8), pl.Series(signed)):
        data = LoadData(frame.with_columns(y=target), "y", keep=COLUMNS)
        model = FitModel(data, "glm + tails")
        assert model.meta["tails"]["large"] is None and model.meta["tails"]["ends"]
        assert model.predict(frame).is_finite().all()


def test_combines_with_other_searches_and_new_or_missing_values():
    frame, _ = simulate(5000)
    frame = frame.with_columns(pl.when(pl.int_range(pl.len()) % 9 > 0).then("insured"))
    model = FitModel(load(frame), "glm + interactions + tails")
    new = pl.DataFrame({"exposure": [1.0, 1.0], "insured": [None, 1e6], "age": [40.0, 40.0],
                        "segment": ["never seen", None]})  # fmt: skip
    assert model.predict(new).is_finite().all()


def test_comparison_learns_tails_in_every_fold():
    comparison = CompareModels(load(simulate()[0]), ["glm", "glm + tails"], folds=2)
    assert comparison.best == "glm + tails"


@pytest.mark.parametrize(
    ("wanted", "message"),
    [
        ("nothing", "tails must be"), ({"shares": 0.1}, "no option 'shares'"),
        ({"share": 0.5}, "at most 0.25"), ({"method": "curve"}, "method must be"),
        ({"features": ["segment"]}, "has no tails"), ({"large_from": 5}, "Only amounts"),
    ],
)  # fmt: skip
def test_mistakes_say_what_to_do(wanted, message):
    with pytest.raises(ValueError, match=message):
        FitModel(load(simulate(500)[0]), "glm", params={"tails": wanted})


# --- The tables and the chart ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def results():
    train, test, _ = SplitData(load(simulate(12_000)[0]))
    return [EvaluateModel(FitModel(train, engine), test) for engine in ("glm", "glm + tails")]


def test_the_table_agrees_with_the_rows(results):
    table = results[0].ae_by_tail("insured", "segment")
    assert set(table["group"]) == {"a", "b", "c"} and table["tail"].n_unique() == 2
    high = table.filter(pl.col("tail").str.starts_with("above"))
    start = float(high["tail"][0].split()[1])
    rows = results[0].frame.filter(pl.col("insured") > start)
    assert high["actual"].sum() == rows["actual"].sum()
    assert high["expected"].sum() == pytest.approx(rows["expected"].sum())
    assert "Prediction" in set(results[0].ae_by_tail()["feature"])


def test_charts_look_as_approved(results, request):
    before, after = results
    check_image(before.plot_tails(), "evaluation_tails", request.config)
    chart = after.plot_tails("insured", "segment", before=before)
    assert chart.title.startswith("Clear misses in the tails: 1 of 6 before")
    check_image(chart, "evaluation_tails_before", request.config)


@pytest.mark.parametrize("size", ["page", "slide", "wide", "phone"])
def test_charts_have_room(results, size):
    before, after = results
    check_layout(before.plot_tails(size=size))
    check_layout(after.plot_tails("insured", "segment", before=before, size=size))


def test_corrections_are_set_beside_what_was_needed(results, request):
    model = results[1].model
    chart = results[1].plot_tail_corrections()
    check_image(chart, "evaluation_tail_corrections", request.config)
    row = chart.table.filter(pl.col("correction").str.contains("segment"), segment="a").row(
        0, named=True
    )
    start = model.meta["tails"]["ends"][0]["knots"][0]
    inside = (pl.col("insured") > start) & (pl.col("segment") == "a")
    rows = results[1].frame.filter(inside)
    assert row["rows"] == rows.height and row["actual"] == rows["actual"].sum()
    assert row["applied"] == pytest.approx(row["after"] / row["before"])
    assert row["needed"] / row["applied"] == pytest.approx(row["actual"] / row["after"])
    assert row["applied"] > 1.2 and row["needed_low"] < row["applied"] < row["needed_high"]
    # Taking the correction away leaves what the same engine gives without it
    plain = results[0].frame.filter(inside)["expected"].sum()
    assert row["before"] == pytest.approx(plain, rel=0.05)


@pytest.mark.parametrize("size", ["page", "slide", "wide", "phone"])
def test_corrections_have_room(results, size):
    check_layout(results[1].plot_tail_corrections(size=size))


def test_corrections_to_large_losses_yes_or_no_and_signed_targets_can_be_drawn():
    frame, _ = simulate(6000, bias=2)
    signed = 3 * ((frame["insured"] > 93) & (frame["segment"] == "a")).to_numpy()
    signed = signed + np.random.default_rng(1).normal(size=6000)
    losses = {"tails": {"features": False, "large_from": 20_000}}
    data = [
        (LoadData(amounts(), "loss", keep=["x", "segment"]), {"objective": "gamma"}, losses),
        (LoadData(frame.with_columns(y=(pl.col("y") > 0).cast(pl.Int8)), "y", keep=COLUMNS), {},
         {"tails": "auto"}),
        (LoadData(frame.with_columns(y=pl.Series(signed)), "y", keep=COLUMNS), {},
         {"tails": "auto"}),
    ]  # fmt: skip
    for part, options, params in data:
        results = EvaluateModel(FitModel(part, "glm", params=params, **options), part)
        chart = results.plot_tail_corrections()
        check_layout(chart)
        gap = (chart.table["applied"] - chart.table["needed"]).abs()
        assert gap.max() < 0.6 * (chart.table["needed"] - (0 if results._signed else 1)).abs().max()


def test_corrections_need_some():
    train, test, _ = SplitData(load(simulate(3000, bias=0)[0]))
    with pytest.raises(ValueError, match="has no corrections for tails"):
        EvaluateModel(FitModel(train, "glm"), test).plot_tail_corrections()


def test_chart_mistakes_say_what_to_do(results):
    before, after = results
    with pytest.raises(ValueError, match="not a number"):
        before.plot_tails("segment")
    with pytest.raises(ValueError, match="name that first"):
        before.ae_by_tail(by="segment")
    with pytest.raises(TypeError, match="result of EvaluateModel"):
        after.plot_tails(before="glm")
    train, _, _ = SplitData(load(simulate(3000)[0]))
    with pytest.raises(ValueError, match="on the same data"):
        after.plot_tails(before=EvaluateModel(FitModel(train, "glm"), train))
