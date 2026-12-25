"""The charts for understanding a dataset, and the tables behind them."""

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from modelling_toolkit import CleanData, LoadData, SplitData
from modelling_toolkit.data import summaries

LONG = "A name of forty letters, as some have now"


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def policies(rows=3000):
    """Made-up policies, with gaps that go together, a long tail and a mix that changes in time."""
    rng = np.random.default_rng(3)
    late = np.arange(rows) >= rows * 0.6
    start = [
        dt.date(2021, 1, 1) + dt.timedelta(int(d)) for d in np.sort(rng.integers(0, 1400, rows))
    ]
    age = rng.integers(18, 90, rows)
    region = rng.choice(["North", "South", "East", "West"], rows, p=[0.4, 0.3, 0.2, 0.1])
    exposure = rng.uniform(0.2, 1, rows).round(2)
    known = rng.random(rows) >= np.where(late, 0.3, 0.05)
    claims = rng.poisson(0.3 * exposure * np.where(age < 30, 2.5, 1))
    table = pl.DataFrame({
        "PolicyID": np.arange(rows) + 1000, "Start": start, "Age": age, "Region": region,
        "Channel": np.where(rng.random(rows) < np.where(late, 0.5, 0.25), "Broker", "Direct"),
        "Income": rng.lognormal(11, 0.5, rows).round(0),
        "Occupation": rng.choice(["Manual", "Office"], rows), "known": known,
        "SumInsured": rng.lognormal(12, 1.4, rows).round(0), "Exposure": exposure, "Claims": claims,
        "Area": np.select([region == "North", region == "South"], ["Metro", "Coast"], "Inland"),
    })  # fmt: skip
    gaps = [pl.when("known").then(pl.col(name)).alias(name) for name in ("Income", "Occupation")]
    return table.with_columns(gaps).drop("known")


@pytest.fixture
def data():
    return LoadData(policies(), "Claims", name="policies")


@pytest.fixture
def small():
    """Turns a table into a Dataset. ``claims`` is its target."""

    def make(columns, target="claims", **roles):
        return LoadData(pl.DataFrame(columns), target, name="small", **roles)

    return make


CHARTS = {
    "columns": lambda data, **options: data.plot(**options),
    "numbers": lambda data, **options: data.plot_column("Age", **options),
    "log": lambda data, **options: data.plot_column("SumInsured", **options),
    "dates": lambda data, **options: data.plot_column("Start", **options),
    "groups": lambda data, **options: data.plot_column("Occupation", **options),
    "values": lambda data, **options: data.plot_column("Claims", **options),
    "target_bands": lambda data, **options: data.plot_target("Age", **options),
    "target_groups": lambda data, **options: data.plot_target("Region", **options),
    "missing": lambda data, **options: data.plot_missing(**options),
    "related": lambda data, **options: data.plot_related(**options),
    "mix": lambda data, **options: data.plot_mix(**options),
}


# --- How charts look ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", CHARTS)
def test_looks_as_approved(name, data, request):
    check_image(CHARTS[name](data), f"data_{name}", request.config)


@pytest.mark.parametrize("size", ["page", "slide", "wide", "phone", (6, 6)])
@pytest.mark.parametrize("name", CHARTS)
def test_no_words_overlap_or_are_cut_off(name, size, data):
    check_layout(CHARTS[name](data, size=size))


def groups(names, each=40):
    rng = np.random.default_rng(1)
    values = [name for name in names for _ in range(each)]
    return {"factor": pl.Series(values, dtype=pl.String), "number": rng.normal(0, 1e6, len(values)),
            "claims": rng.poisson(1, len(values))}  # fmt: skip


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize(
    "names",
    [["Yes", "No"], [f"Group {i}" for i in range(12)], [f"G{i}" for i in range(60)],
     [f"{LONG} {i}" for i in range(12)], [LONG.replace(" ", "") + x for x in "ab"],
     ["Cost ($)", None, "$1m to $2m", "a_b^c"], ["Zürich", "Αθήνα", "Москва"], ["one"]],
    ids=["two", "twelve", "sixty", "long", "unbroken", "missing", "symbols", "one"],
)  # fmt: skip
def test_copes_with_awkward_names(names, size, small):
    data = small(groups(names), keep=["factor"])
    check_layout(data.plot(size=size))
    check_layout(data.plot_column("factor", size=size))
    check_layout(data.plot_target("factor", size=size))
    check_layout(data.plot_missing(size=size))
    check_layout(data.plot_mix(data, size=size))
    if len(names) > 1:
        check_layout(data.plot_related(size=size))


_NUMBERS = {
    "one row": [5.0],
    "one value": [7.0] * 50,
    "all missing": [None] * 50,
    "one known": [None] * 49 + [3.0],
    "zeros": [0.0] * 49 + [1e6],
    "negative": [float(-(i**3)) for i in range(50)],
    "huge": [10.0 ** (i / 4) for i in range(50)],
    "tiny": [1e-9 * i for i in range(50)],
    "infinite": [float("inf"), float("nan"), *map(float, range(48))],
    "years": [1990 + i % 35 for i in range(50)],
    "yes or no": [i % 2 == 0 for i in range(50)],
    "one day": [dt.date(2024, 5, 1)] * 50,
    "centuries": [dt.date(1200 + 15 * i, 5, 1) for i in range(50)],
    "minutes": [dt.datetime(2024, 5, 1, 9, i) for i in range(50)],
    "times": [dt.time(i % 24, i) for i in range(50)],
    "durations": [dt.timedelta(hours=i) for i in range(50)],
}


@pytest.mark.parametrize("size", ["page", "phone"])
@pytest.mark.parametrize("case", _NUMBERS)
def test_copes_with_awkward_numbers(case, size, small):
    values = _NUMBERS[case]
    claims = np.random.default_rng(0).poisson(1, len(values))
    data = small({"x": values, "claims": claims}, keep=["x"], time=None)
    check_layout(data.plot(size=size))
    check_layout(data.plot_column("x", size=size))
    check_layout(data.plot_target("x", size=size))
    check_layout(data.plot_missing(size=size))
    check_layout(data.plot_mix(data, size=size))


@pytest.mark.parametrize("claims", ["none", "negative", "one", "share"])
def test_copes_with_awkward_targets(claims, small):
    rng = np.random.default_rng(0)
    target = {"none": np.zeros(200, int), "negative": rng.normal(-50, 9, 200),
              "one": np.eye(1, 200)[0].astype(int),
              "share": rng.random(200) < 0.3}  # fmt: skip
    table = {"x": rng.normal(size=200), "g": rng.choice(list("abc"), 200),
             "claims": target[claims]}  # fmt: skip
    data = small(table, exposure=None)
    for factor in ("x", "g"):
        check_layout(data.plot_target(factor))


def test_lists_are_named_but_not_drawn(small):
    data = small(
        {
            "x": [1, 2, 3, 4] * 10,
            "y": [1] * 20 + [2] * 20,
            "claims": [0, 1] * 20,
            "tags": [["a"], ["b", "c"]] * 20,
        }
    )
    check_layout(data.plot())
    for refused in (data.plot_column, data.plot_target):
        with pytest.raises(ValueError, match="lists"):
            refused("tags")
    data.plot_missing(), data.plot_related(), data.plot_mix(data)


def test_web_pages_show_the_numbers(data, tmp_path):
    for name, draw in CHARTS.items():
        text = draw(data).save(tmp_path / f"{name}.html").read_text(encoding="utf-8")
        assert 'role="img" ' in text and 'class="narrow"' in text


# --- Every column, and one ------------------------------------------------------------------------


def test_every_column_is_described(data):
    chart = data.plot()
    table = {row["column"]: row for row in chart.table.iter_rows(named=True)}
    assert list(table) == data.columns and chart.title == "11 columns and 3,000 rows"
    assert table["PolicyID"]["role"] == "excluded (key)"
    assert table["Region"]["typical"].startswith("North (") and table["Region"]["distinct"] == 4
    assert table["SumInsured"]["log"] and not table["Age"]["log"]
    assert table["Income"]["missing"] == table["Occupation"]["missing"] > 0.1
    assert sum(table["Region"]["shape"]) == pytest.approx(100, abs=0.5)
    assert data.plot(["Age", "Region"]).table.height == 2


def test_flags_that_cleaning_adds_are_left_out(data):
    cleaned = CleanData(data)
    assert "Income__missing" in cleaned.columns
    assert "Income__missing" not in cleaned.plot().table["column"].to_list()
    assert cleaned.plot_missing().table.equals(data.plot_missing().table)
    assert cleaned.plot_column("Income").table.equals(data.plot_column("Income").table)


@pytest.mark.parametrize("log", [None, False, True])
@pytest.mark.parametrize("name", ["Age", "SumInsured", "Income", "Exposure"])
def test_a_histogram_counts_every_row_it_says_it_does(name, log, data):
    values = data.frame[name]
    found = summaries.spread(values, log=log)
    undrawn = sum(int(words.split()[1].replace(",", "")) for words in found.left_out)
    assert found.table["rows"].sum() + undrawn == values.count()
    if (values.drop_nulls() % 1 == 0).all():  # whole numbers never sit on an edge
        assert all(edge % 1 == 0.5 for edge in found.edges)


def test_a_date_histogram_has_a_bar_for_months_with_no_rows(small):
    days = [dt.date(2024, month, 3) for month in (1, 1, 2, 6)] * 10
    found = summaries.spread(pl.Series("day", days))
    assert found.table["rows"].sum() == 40 and (found.table["rows"] == 0).any()


def test_a_log_scale_can_be_chosen_or_refused(data):
    assert "log scale" in data.plot_column("Age", log=True).figure.axes[0].get_xlabel()
    assert "log" not in data.plot_column("SumInsured", log=False).figure.axes[0].get_xlabel()
    with pytest.raises(ValueError, match="needs numbers, and Region holds groups"):
        data.plot_column("Region", log=True)
    profit = LoadData(pl.DataFrame({"profit": np.arange(-50, 50)}), name="p")
    with pytest.raises(ValueError, match="below zero"):
        profit.plot_column("profit", log=True)


# --- The target -----------------------------------------------------------------------------------


def test_the_target_is_averaged_by_exposure(data):
    chart = data.plot_target("Region")
    frame = data.frame.filter(Region="North")
    row = chart.table.row(by_predicate=pl.col("Region") == "North", named=True)
    assert row["rate"] == pytest.approx(frame["Claims"].sum() / frame["Exposure"].sum())
    assert row["low"] < row["rate"] < row["high"] and row["rows"] == frame.height


def test_a_title_names_a_real_difference_and_not_noise(data):
    title = data.plot_target("Age", labels={"Age": "Driver age"}).title
    assert title.startswith("Claims per Exposure is") and "average where Driver age is 18" in title
    assert data.plot_target("Region").title == "Claims per Exposure by Region"
    assert "1 in 20" in data.plot_target("Region").subtitle


@pytest.mark.parametrize("kind", ["count", "rare count", "amount", "share", "any"])
def test_ranges_hold_the_truth_about_19_times_in_20(kind):
    rng = np.random.default_rng(0)
    held = tried = 0
    for _ in range(300):
        rows, bands = 1200, 6
        weight = rng.uniform(0.2, 1, rows) if kind != "share" else np.ones(rows)
        codes = np.arange(rows) % bands
        if kind == "count":
            truth, values = 0.4, rng.poisson(0.4 * weight * rng.gamma(2, 0.5, rows))
        elif kind == "rare count":
            truth, values = 0.02, rng.poisson(0.02 * weight)
        elif kind == "amount":
            truth = 0.3 * 1000
            count = rng.poisson(0.3 * weight)
            values = np.array([rng.gamma(1.5, 1000 / 1.5, n).sum() for n in count])
        elif kind == "share":
            truth, values = 0.04, (rng.random(rows) < 0.04).astype(float)
        else:
            truth, values = 5, weight * 5 + rng.normal(0, 40, rows)
        total, size = (np.bincount(codes, each, bands) for each in (values, weight))
        squares = np.bincount(codes, (values - (total / size)[codes] * weight) ** 2, bands)
        low, high = summaries._ranges(kind.split()[-1], total, size, np.bincount(codes), squares,
                                      np.bincount(codes, values != 0, bands))  # fmt: skip
        held += ((low <= truth) & (truth <= high)).sum()
        tried += np.isfinite(high).sum()
    assert 0.93 <= held / tried <= 0.99


def test_yes_or_no_targets_show_a_share(small):
    table = {"x": ["a", "b"] * 100, "bought": ["yes", "no", "no", "no"] * 50}
    chart = small(table, "bought", keep=["x"]).plot_target("x")
    assert chart.table["rate"].to_list() == [0.5, 0.0]
    assert "Share with bought = yes" in chart.title and chart.table["low"].min() >= 0


def test_the_test_set_cannot_guide_a_choice(data):
    train, test, holdout = SplitData(CleanData(data))
    assert train.plot_target("Age").table.height
    for part in (test, holdout):
        with pytest.raises(ValueError, match="stays a fair test"):
            part.plot_target("Age")


@pytest.mark.parametrize(
    ("column", "words"),
    [("Agee", "Did you mean 'Age'"), ("Claims", "Choose another"), ("Exposure", "Choose another")],
)
def test_mistakes_are_explained(column, words, data):
    with pytest.raises(ValueError, match=words):
        data.plot_target(column)


def test_targets_without_an_average_are_explained(small):
    table = {"x": [1, 2, 3] * 20, "claims": ["low", "mid", "high"] * 20}
    with pytest.raises(ValueError, match="3 classes, which have no average"):
        small(table).plot_target("x")
    with pytest.raises(ValueError, match="no target"):
        LoadData(pl.DataFrame(table), name="t").plot_target("x")


def test_one_wild_band_does_not_flatten_the_rest(small):
    rng = np.random.default_rng(0)
    table = {"g": ["a"] * 500 + ["b"] * 500 + ["c"] * 2, "claims": [*rng.poisson(1, 1000), 0, 2]}
    chart = small(table, keep=["g"]).plot_target("g")
    assert chart.table["high"].max() > chart.figure.axes[0].get_xlim()[1]
    assert "Ranges that reach the edge go further" in chart.subtitle


# --- Missing values, related columns and the mix --------------------------------------------------


def test_missing_values_are_counted_where_they_are(data):
    found = summaries.missing_blocks(data)
    assert found.along == "Start"
    assert found.shares[0, -1] > found.shares[0, 0]  # more of them later
    top = found.table.row(0, named=True)
    assert top["rows"] == data.frame["Income"].null_count()
    assert (top["also_missing"], top["also_share"]) == ("Occupation", 1)
    assert data.plot_missing().title == "Income and Occupation are missing on the same rows"


def test_gaps_that_only_meet_by_chance_are_not_paired(small):
    rng = np.random.default_rng(0)
    shares = {"a": 0.9, "b": 0.5, "c": 0.1}
    table = {name: [None if gap else 1.5 for gap in rng.random(2000) < share]
             for name, share in shares.items()}  # fmt: skip
    chart = small(table | {"claims": rng.poisson(1, 2000)}).plot_missing()
    assert chart.table["also_missing"].null_count() == 3
    assert chart.title == "3 of 4 columns have gaps, led by a at 90%"


def test_no_missing_values_is_an_answer(small):
    chart = small({"x": [1, 2, 3, 4] * 25, "claims": [0, 1] * 50}).plot_missing()
    assert chart.title == "No column has missing values"
    check_layout(chart)


def test_related_columns_are_found_whatever_their_type(data):
    found = summaries.related(data)
    place = {name: i for i, name in enumerate(found.names)}
    strength = found.strength
    assert "Claims" not in place and "PolicyID" not in place
    assert np.allclose(strength, strength.T) and strength.min() >= 0 and strength.max() <= 1
    assert strength[place["Region"], place["Area"]] > 0.99
    assert strength[place["Age"], place["Region"]] < 0.1
    assert "are very closely related" in data.plot_related().title


def test_related_finds_curves_and_matches_a_correlation(small):
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    table = {"x": x, "line": 0.6 * x + 0.8 * rng.normal(size=4000), "curve": x**2,
             "noise": rng.normal(size=4000), "claims": rng.poisson(1, 4000)}  # fmt: skip
    found = summaries.related(small(table))
    assert found.names == ["x", "line", "curve", "noise"]
    assert found.strength[0, 1] == pytest.approx(0.6, abs=0.04)
    assert found.strength[0, 2] > 0.9 and found.strength[0, 3] < 0.06


def test_related_agrees_with_the_ranking_of_features(data):
    """``strongest`` scores each feature against the target in the same way."""
    train, *_ = SplitData(CleanData(data))
    frame = train.frame.select("Region", "Age", "Income", "Claims")
    both = LoadData(frame, None, name="both", exposure=None)
    found = summaries.related(both)
    target = found.names.index("Claims")
    for row in train.strongest.filter(pl.col("column").is_in(frame.columns)).iter_rows(named=True):
        ours = found.strength[target, found.names.index(row["column"])]
        assert ours == pytest.approx(row["association"], abs=0.08)


def test_the_mix_by_period(data):
    chart = data.plot_mix()
    first = chart.table.row(0, named=True)
    assert first["level"] in ("(missing)", "Broker")
    assert chart.title.endswith("in the later rows")
    assert "Start" not in chart.table["column"].to_list()
    one = data.plot_mix(columns="Channel")
    assert one.table["level"].to_list() == ["Broker"]  # Direct falls by the same amount
    frame = data.frame
    late = frame["Start"] > dt.date.fromisoformat(_last_early_day(frame))
    share = frame.filter(late).filter(Channel="Broker")["Exposure"].sum()
    assert one.table["after"][0] == pytest.approx(share / frame.filter(late)["Exposure"].sum())


def _last_early_day(frame):
    counts = frame["Start"].value_counts().sort("Start")
    share = counts["count"].cum_sum() / frame.height
    return str(counts["Start"][int((share - 0.5).abs().arg_min())])


def test_a_random_split_has_no_clear_change():
    named = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        table = pl.DataFrame({"g": rng.choice(list("abcdef"), 4000), "x": rng.normal(size=4000),
                              "Exposure": rng.uniform(0.1, 1, 4000)})  # fmt: skip
        one, two = (LoadData(part, name=n) for n, part in
                    (("one", table[:2500]), ("two", table[2500:])))  # fmt: skip
        named += not one.plot_mix(two).title.startswith("No clear change")
    assert named <= 6


def test_the_mix_needs_something_to_compare(small, data):
    with pytest.raises(ValueError, match="no time column"):
        small({"x": [1, 2, 3, 4] * 25, "claims": [0, 1] * 50}).plot_mix()
    with pytest.raises(ValueError, match="no column 'Colour'"):
        data.plot_mix(columns=["Colour"])


def test_highlight_and_labels(data):
    chart = data.plot_target("Region", highlight="East", labels={"Claims": "Claim count"})
    assert chart.is_lit("East") and not chart.is_lit("North")
    assert chart.title == "Claim count per Exposure by Region"
    assert data.plot(highlight="Age").is_lit("Age")
    panel = data.plot(labels={"Age": "Driver age"}).figure.axes[0]
    assert "Driver age" in [name.get_text() for name in panel.get_yticklabels()]


def test_dates_are_written_in_the_same_way_everywhere():
    def tips(step):
        start = [dt.datetime(2024, 1, 1) + step * i for i in range(200)]
        y = np.arange(200.0) % 7
        found = LoadData(pl.DataFrame({"when": start, "x": y[::-1], "y": y}), "y", time="when")
        return found.plot_column("when").tips

    assert tips(dt.timedelta(days=1))[0].lines[0] == "From 1 Jan 2024"
    assert tips(dt.timedelta(minutes=7))[0].lines[0] == "From 00:00 on 1 Jan 2024"
