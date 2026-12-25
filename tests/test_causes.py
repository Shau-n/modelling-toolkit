"""SuggestCauses on data whose true causes are known."""

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import FitModel, LoadData, SplitData, SuggestCauses
from modelling_toolkit.causal.graph import orient, settled_arrows
from modelling_toolkit.causal.suggest import is_fixed

ROWS = 20_000


@pytest.fixture(scope="module")
def motor() -> pl.DataFrame:
    """Claims depend on the driver's age, the car's power and the region, and on nothing else.

    Income follows age and postcode decides the premium band, so both predict claims alone.
    """
    rng = np.random.default_rng(3)
    age = rng.uniform(18, 90, ROWS)
    region = rng.integers(0, 5, ROWS)
    power = rng.gamma(4, 20, ROWS)
    fuel = np.where(power + rng.normal(0, 40, ROWS) > 90, "diesel", "petrol")
    income = 100 - (age - 50) ** 2 / 20 + rng.normal(0, 8, ROWS)
    exposure = rng.uniform(0.2, 1, ROWS)
    young, strong = age < 30, (power - 80) / 40
    rate = 0.15 * np.exp(1.0 * young + 0.4 * strong + np.array([-0.5, 0, 0, 0.3, 0.6])[region])
    return pl.DataFrame({
        "DrivAge": age, "VehPower": power, "Fuel": fuel, "Income": income,
        "Region": np.array(list("ABCDE"))[region],
        "Colour": rng.choice(["red", "blue", "white", "black", "grey"], ROWS),
        "Exposure": exposure, "ClaimNb": rng.poisson(rate * exposure),
    })  # fmt: skip


@pytest.fixture
def causes(motor):
    return SuggestCauses(LoadData(motor, "ClaimNb"))


def role(causes, name: str) -> str:
    return causes.drivers.filter(pl.col("column") == name)["role"][0]


def suggest(**columns):
    return SuggestCauses(LoadData(pl.DataFrame(columns), "y"))


def test_separates_causes_from_columns_that_move_with_them(causes):
    direct = causes.drivers.filter(pl.col("role") == "direct")
    assert set(direct["column"]) == {"DrivAge", "VehPower", "Region"}
    assert direct["stability"].min() >= 0.9
    assert role(causes, "Income") == "related"
    through = causes.drivers.filter(pl.col("column") == "Income")["through"][0]
    assert through.to_list() == ["DrivAge"]
    assert role(causes, "Colour") == "none"


def test_prints_what_it_found_without_calling_it_a_cause(causes):
    text = repr(causes)
    assert "What adds information about ClaimNb" in text
    assert "Income via DrivAge" in text
    assert "not proof" in text and "stand in for" in text
    assert "likely cause" not in text.lower()


def test_two_separate_causes_settle_the_direction():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, ROWS))
    c = a + b + rng.normal(size=ROWS)
    links = suggest(a=a, b=b, c=c, y=rng.normal(size=ROWS)).links
    assert set(links.select("cause", "effect").iter_rows()) == {("a", "c"), ("b", "c")}
    assert links["direction"].to_list() == ["strong", "strong"]


def test_a_chain_has_no_direction_until_you_give_the_order():
    rng = np.random.default_rng(0)
    a = rng.normal(size=ROWS)
    b = a + rng.normal(size=ROWS)
    c = b + rng.normal(size=ROWS)
    data = LoadData(pl.DataFrame({"a": a, "b": b, "c": c, "y": rng.normal(size=ROWS)}), "y")
    unknown = SuggestCauses(data).links
    assert unknown["direction"].to_list() == ["unsettled", "unsettled"]

    known = SuggestCauses(data, order=["c", ["a", "b"]]).links
    assert ("c", "b", "assumed") in known.select("cause", "effect", "direction").rows()
    # c comes before b, and c and a are not linked, so b -> a is the only choice left
    assert ("b", "a", "strong") in known.select("cause", "effect", "direction").rows()


def test_no_direct_cause_when_nothing_matters():
    rng = np.random.default_rng(1)
    noise = {f"x{i}": rng.normal(size=5000) for i in range(12)}
    noise["many"] = rng.choice([f"level {i}" for i in range(30)], 5000)
    causes = suggest(**noise, y=rng.random(5000) < 0.1)
    assert causes.drivers["role"].unique().to_list() == ["none"]
    assert "clearly linked" in repr(causes)
    causes.plot()


@pytest.mark.parametrize("kind", ["yes or no", "amount", "skewed", "with zeros"])
def test_finds_the_cause_of_any_kind_of_target(kind):
    rng = np.random.default_rng(2)
    x, other = rng.normal(size=(2, ROWS))
    cost = np.exp(0.4 * x + rng.normal(size=ROWS))
    y = {
        "yes or no": np.where(rng.random(ROWS) < 0.1 * np.exp(0.5 * x), "yes", "no"),
        "amount": x + rng.normal(size=ROWS) * 5,
        "skewed": cost,
        "with zeros": np.where(rng.random(ROWS) < 0.1, cost * 1000, 0),
    }[kind]
    causes = suggest(x=x, other=other, y=y)
    assert (role(causes, "x"), role(causes, "other")) == ("direct", "none")


def test_a_rating_needs_an_objective():
    rng = np.random.default_rng(7)
    x = rng.normal(size=ROWS)
    rating = np.clip(np.round(3 + x + rng.normal(size=ROWS)), 1, 5).astype(int)
    data = LoadData(pl.DataFrame({"x": x, "rating": rating}), "rating")
    with pytest.raises(ValueError, match="objective="):
        SuggestCauses(data)
    assert role(SuggestCauses(data, objective="gaussian"), "x") == "direct"


def test_a_band_made_from_a_number_is_left_out():
    rng = np.random.default_rng(4)
    age = rng.uniform(20, 80, ROWS).round(1)
    band = (age // 20).astype(int).astype(str)
    causes = suggest(band=band, age=age, y=age / 20 + rng.normal(size=ROWS))
    assert causes.drivers["column"].to_list() == ["age"]
    assert any("band is left out" in note for note in causes.meta["notes"])


def test_missing_values_and_repeated_customers_are_handled():
    rng = np.random.default_rng(5)
    customer = np.repeat(np.arange(1000), 10)
    x = rng.normal(size=1000)[customer]
    luck = rng.normal(size=1000)[customer]  # the same for all rows of a customer
    gaps = pl.Series(rng.normal(size=10_000)).scatter(np.arange(0, 10_000, 7), None)
    frame = pl.DataFrame({
        "customer_id": customer, "x": x, "gaps": gaps,
        "y": 0.5 * x + luck + rng.normal(size=10_000),
    })  # fmt: skip
    data = LoadData(frame, "y")
    assert data.roles.group == "customer_id"
    causes = SuggestCauses(data)
    assert (role(causes, "x"), role(causes, "gaps")) == ("direct", "none")


def test_time_explains_a_shared_trend():
    rng = np.random.default_rng(6)
    year = rng.integers(2015, 2025, ROWS)
    drift = (year - 2020) / 2
    frame = pl.DataFrame({
        "accident_year": year, "a": drift + rng.normal(size=ROWS),
        "b": drift + rng.normal(size=ROWS), "y": rng.normal(size=ROWS),
    })  # fmt: skip
    links = SuggestCauses(LoadData(frame, "y")).links
    assert set(links.select("cause", "effect", "direction").rows()) == {
        ("accident_year", "a", "assumed"), ("accident_year", "b", "assumed"),
    }  # fmt: skip


@pytest.mark.parametrize("seed", range(6))
def test_links_and_edges_are_the_same_graph(seed):
    """Few rows and many links, so that the full data and its halves often disagree."""
    rng = np.random.default_rng(seed)
    table = rng.normal(size=(3000, 9))
    for i in range(1, 9):
        for parent in rng.choice(i, min(i, 2), replace=False):
            table[:, i] += rng.uniform(0.2, 0.8) * table[:, parent]
    causes = suggest(**{f"x{i}": column for i, column in enumerate(table.T)}, y=table.sum(axis=1))
    assert set(causes.edges) == set(causes.links.select("cause", "effect").rows())
    assert_no_cycles(causes.edges)


def test_the_direction_that_most_halves_settled_on_wins():
    nothing = np.zeros((3, 3), dtype=bool)
    arrows = np.zeros((3, 3))
    arrows[1, 0], arrows[2, 1], arrows[0, 2] = 0.9, 0.8, 0.7  # together, these would be a circle
    assert orient([frozenset(), {0}, {0, 1}], arrows, nothing) == [{1, 2}, {2}, set()]
    known = nothing.copy()
    known[0, 1] = True  # timing outranks the data
    assert 0 in orient([frozenset(), {0}, {0, 1}], arrows, known)[1]


def assert_no_cycles(waiting):
    while waiting:
        effects = {effect for _, effect in waiting}
        left = [edge for edge in waiting if edge[0] in effects]
        assert len(left) < len(waiting)
        waiting = left


def test_result_is_cached_and_repeatable(motor, causes, capsys):
    data = LoadData(motor, "ClaimNb")
    again, fresh = SuggestCauses(data), SuggestCauses(data, force=True)
    for other in (again, fresh):
        assert other.links.equals(causes.links)
        assert other.drivers.equals(causes.drivers)


def test_plot_draws_every_linked_column(causes):
    drawn = {text.get_text() for text in causes.plot().figure.axes[0].texts}
    assert {"DrivAge", "VehPower", "Region", "Income", "Fuel"} <= drawn


def test_refuses_unseen_data_and_unknown_columns(motor):
    train, test, _ = SplitData(LoadData(motor, "ClaimNb"))
    with pytest.raises(ValueError, match="test set"):
        SuggestCauses(test)
    with pytest.raises(ValueError, match="not features: Nope"):
        SuggestCauses(train, order=["Nope"])
    with pytest.raises(ValueError, match="more than once"):
        SuggestCauses(train, order=["Fuel", ["Fuel", "Income"]])
    with pytest.raises(ValueError, match="no target"):
        SuggestCauses(LoadData(motor))


@pytest.mark.parametrize(
    ("name", "fixed"),
    [("DrivAge", True), ("age", True), ("Gender", True), ("date_of_birth", True),
     ("VehAge", False), ("roof_age", False), ("mileage", False), ("Sector", False)],
)  # fmt: skip
def test_fixed_attributes_are_known_by_name(name, fixed):
    assert is_fixed(name) == fixed


def test_settled_arrows_follow_from_one_another():
    nothing = np.zeros((4, 4), dtype=bool)
    # 0 -> 2 <- 1, then 2 -> 3: the last arrow must point away, or 3 would be a third cause
    arrows = settled_arrows([frozenset(), frozenset(), {0, 1}, {2}], nothing)
    assert set(zip(*np.nonzero(arrows), strict=True)) == {(0, 2), (1, 2), (2, 3)}
    # Three columns that are all linked fit equally well in any order
    assert not settled_arrows([frozenset(), {0}, {0, 1}], nothing[:3, :3]).any()


def test_bayesian_network_works_with_suggested_causes():
    """``a`` acts through ``b``, so knowing how ``b`` came about should not hide its effect."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=8000)
    b = a + rng.normal(size=8000)
    data = LoadData(pl.DataFrame({"a": a, "b": b, "y": rng.poisson(np.exp(0.5 * b - 1))}), "y")
    causes = SuggestCauses(data)
    assert ("b", "y") in causes.edges
    for edges in (causes.edges, [("a", "b"), ("b", "y")]):
        model = FitModel(data, "bayesian_network", params={"edges": edges})
        found = FitModel(data, "bayesian_network").metrics["deviance_explained"]
        assert model.metrics["deviance_explained"] > 0.9 * found
