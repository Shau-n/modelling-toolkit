import numpy as np
import polars as pl
import pytest

from modelling_toolkit import (
    CleanData,
    EvaluateModel,
    FitModel,
    FitQuantiles,
    LoadData,
    LoadModel,
    MultiplyModels,
    SplitData,
)


def fitted(frame, target, like=None, **options):
    data = CleanData(LoadData(frame, target, group="policy", time=None, **options))
    train, test, _ = SplitData(data) if like is None else SplitData(data, like=like)
    return FitModel(train, "glm"), train, test


@pytest.fixture(scope="module")
def book():
    rng = np.random.default_rng(4)
    rows = 30_000
    age, region = rng.uniform(18, 80, rows), rng.choice(["north", "south"], rows)
    years = rng.uniform(0.2, 1, rows)
    claims = rng.poisson(0.25 * years * np.where(region == "north", 1.6, 1))
    each = 1000 * np.exp(0.01 * (age - 50))
    cost = np.array(
        [rng.gamma(2, size / 2, count).sum() for size, count in zip(each, claims, strict=True)]
    )
    return pl.DataFrame({
        "policy": np.arange(rows), "age": age, "region": region, "years": years, "claims": claims,
        "cost": cost,
    })  # fmt: skip


@pytest.fixture
def parts(book):
    frequency, train, _ = fitted(book, "claims", exposure="years", exclude="cost")
    had = book.filter(pl.col("claims") > 0)
    severity, _, _ = fitted(had, "cost", like=train, exposure="claims", exclude="years")
    _, costs, test = fitted(book, "cost", like=train, exposure="years", exclude="claims")
    return frequency, severity, costs, test


def test_a_price_is_the_product_and_can_be_tested(parts):
    frequency, severity, _, test = parts
    price = MultiplyModels(frequency, severity)
    by_hand = frequency.predict(test) * severity.predict(test, per_unit=True)
    assert price.predict(test).to_list() == pytest.approx(by_hand.to_list())
    rate = price.predict(test, per_unit=True) * test.frame["years"]
    assert rate.to_list() == pytest.approx(by_hand.to_list())
    assert (price.target, price.exposure) == ("cost", "years")

    tested = EvaluateModel(price, test)
    assert tested.overall()["ae"] == pytest.approx(1, abs=0.1)
    assert tested.metrics["deviance_explained"] > 0
    table = price.predict_parts(test)
    assert table.columns == ["frequency", "severity", "expected"]
    assert table["severity"].mean() == pytest.approx(1000, rel=0.1)


def test_charts_of_a_price(parts):
    frequency, severity, train, test = parts
    price = MultiplyModels(frequency, severity)
    tested = EvaluateModel(price, test)
    for chart in (
        tested.plot(), tested.plot_lift(), tested.plot_calibration(), tested.plot_ae("region"),
        price.plot_effect("age", train), price.plot_effect("region", train),
    ):  # fmt: skip
        assert chart.save
    with pytest.raises(ValueError, match="no distribution of its own"):
        tested.plot_residuals()
    with pytest.raises(ValueError, match="Pass data="):
        price.plot_effect("age")
    with pytest.raises(ValueError, match=r"price.parts\[0\]"):
        price.plot()
    with pytest.raises(ValueError, match="Refit the two models"):
        price.refit(train)


def test_it_can_be_saved_and_recorded(parts, tmp_path):
    frequency, severity, _, test = parts
    price = MultiplyModels(frequency, severity)
    loaded = LoadModel(price.save(tmp_path / "price.model"))
    assert loaded.predict(test).equals(price.predict(test))
    assert [part.target for part in loaded.parts] == ["claims", "cost"]
    record = EvaluateModel(price, test).save_record(tmp_path / "price.md").read_text("utf-8")
    assert "severity: data (train)" in record and "earlier version" not in record


def test_a_chance_times_the_loss_for_each_dollar(book):
    loans = book.with_columns(loan=pl.col("age") * 100, failed=pl.col("claims").clip(0, 1))
    loans = loans.with_columns(cost=pl.col("failed") * pl.col("loan") * pl.col("years")).drop(
        "claims", "years"
    )
    chance, train, _ = fitted(loans, "failed", exposure=None, exclude="cost")
    had = loans.filter(pl.col("failed") > 0)
    loss, _, _ = fitted(had, "cost", like=train, exposure="loan", exclude="failed")
    price = MultiplyModels(chance, loss)
    assert price.exposure == "loan"
    _, _, test = fitted(loans, "cost", like=train, exposure="loan", exclude="failed")
    tested = EvaluateModel(price, test)
    assert tested.overall()["ae"] == pytest.approx(1, abs=0.15)
    # The chance is for each loan and the loss for each dollar, so the product of their averages is
    # not the average price. What the price explains is measured against the rows it is tested on.
    actual, loan = test.frame["cost"].to_numpy(), test.frame["loan"].to_numpy()
    average = np.full(len(loan), actual.sum() / loan.sum())
    none = price.objective.deviance(actual / loan, average, loan)
    explained = 1 - tested.metrics["deviance"] / none
    assert tested.metrics["deviance_explained"] == pytest.approx(explained)
    assert any("average of the rows it is tested on" in note for note in price.meta["notes"])
    rate = price.predict(test, per_unit=True) * test.frame["loan"]
    assert rate.to_list() == pytest.approx(price.predict(test).to_list())


def test_mistakes(parts, book):
    frequency, severity, train, _ = parts
    with pytest.raises(ValueError, match=r"The order is MultiplyModels\(frequency"):
        MultiplyModels(severity, frequency)
    with pytest.raises(ValueError, match="model of an amount"):
        MultiplyModels(frequency, frequency)
    with pytest.raises(TypeError, match="severity should be a model from FitModel"):
        MultiplyModels(frequency, train)
    with pytest.raises(TypeError, match="QuantileModel"):
        MultiplyModels(frequency, FitQuantiles(train, 0.9, params={"fits": 1}))
    each_year, _, _ = fitted(book.filter(pl.col("claims") > 0), "cost", exposure="years")
    each_age, _, _ = fitted(book.filter(pl.col("claims") > 0), "cost", exposure="age")
    for model in (each_year, each_age):
        with pytest.raises(ValueError, match="no one exposure"):
            MultiplyModels(frequency, model)
