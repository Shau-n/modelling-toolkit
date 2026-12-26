import datetime as dt
import re

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import BuildModel
from modelling_toolkit.charts.chart import Chart

ROWS = 1200


@pytest.fixture(autouse=True)
def without_phones(monkeypatch):
    """Skip the narrow version of each chart, which takes as long and which others test."""
    monkeypatch.setattr(Chart, "_narrow", lambda chart: None)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def frame(rng) -> pl.DataFrame:
    """Claims that rise with ``speed``, sold on dates, with a column of names that is left out."""
    speed, other = rng.normal(size=(2, ROWS))
    return pl.DataFrame({
        "speed": speed, "other": other, "region": rng.choice(["North", "South"], ROWS),
        "claims": rng.poisson(np.exp(-0.5 + 0.6 * speed)),
        "holder": ["Jane Citizen"] * 3 + [f"Person {i}" for i in range(ROWS - 3)],
    })  # fmt: skip


def read(path) -> str:
    return path.read_text(encoding="utf-8")


def questions(page: str) -> list[str]:
    return re.findall("<h3>(.*?)</h3>", page)


def between(page: str, question: str) -> str:
    """The part of a page that answers one question."""
    return page.split(f"<h3>{question}</h3>")[1].split('<div class="block">')[0]


def lists(page: str) -> dict[str, list[str]]:
    """What each list offers, by its question."""
    names = {q: re.findall(r'aria-pressed="\w+">(.*?)<(?:span|/button)', between(page, q))
             for q in questions(page)}  # fmt: skip
    return {question: found for question, found in names.items() if found}


def test_a_report_covers_each_part_and_stands_alone(frame, tmp_path):
    build = BuildModel(frame, "claims", models=["glm", "gam"], exclude="holder")
    page = read(build.report(tmp_path / "new" / "claims.html"))
    assert re.findall("<h2 .*?>(.*?)</h2>", page) == [
        "Summary", "Comparison", "Fit", "Where it misses", "What it does", "Data",
    ]  # fmt: skip
    assert "Which is right where they disagree?" in questions(page)
    assert "claims model, tested on data" in page
    for names in lists(page).values():
        assert sorted(names) == ["other", "region", "speed"]
    assert lists(page)["What does each one do?"][0] == "speed"
    ids = re.findall(r'\bid="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    links = re.findall(r'(?:href|src)="([^"]+)"', page)
    assert all(link[0] == "#" and link[1:] in ids for link in links)
    assert set(re.findall(r'data-shows="([^"]+)"', page)) <= set(ids)
    assert "There is no chart here" not in page


def test_each_list_starts_with_one_chart_showing(frame, tmp_path):
    build = BuildModel(frame, "claims", models="glm", exclude="holder")
    page = read(build.report(tmp_path / "a.html"))
    for question, names in lists(page).items():
        sections = re.findall(r'<section id="[^"]+"( hidden)?>', between(page, question))
        assert sections == ["", *[" hidden"] * (len(names) - 1)]
        # Without scripts, the style sheet needs a rule for each name.
        part = between(page, question)
        assert part.count('type="radio"') == part.count("<label for=") == len(names)
        assert f":nth-of-type({len(names)}):checked ~ div" in page
    assert page.index('id="plain"') < page.index("<article")


def test_columns_left_out_show_no_values(frame, tmp_path):
    build = BuildModel(frame, "claims", models="glm", exclude="holder")
    page = read(build.report(tmp_path / "a.html"))
    assert "holder: by choice." in page
    assert "Citizen" not in page and "Person " not in page


def test_readable_names_are_used_everywhere_and_are_safe(frame, tmp_path):
    labels = {"speed": "Top <b>speed</b>", "claims": "Claims & costs", "glm": "Our GLM"}
    build = BuildModel(frame, "claims", models="glm", exclude="holder")
    page = read(build.report(tmp_path / "a.html", labels=labels, title="<i>Mine</i>"))
    assert "<h1>&lt;i&gt;Mine&lt;/i&gt;</h1>" in page and "<b>" not in page
    assert "Our GLM predicts Claims &amp; costs clearly better" in page
    assert lists(page)["What does each one do?"][0] == "Top &lt;b&gt;speed&lt;/b&gt;"
    assert not re.search(r">[^<]*\b(speed|claims|glm)\b[^<]*<", page.replace("speed&lt;/b", ""))


def test_a_title_names_a_miss_only_if_the_summary_does(rng, tmp_path):
    """One feature judged alone can have a clear miss that all features together explain."""
    many = pl.DataFrame({f"f{i}": rng.normal(size=ROWS) for i in range(12)})
    many = many.with_columns(y=pl.Series(rng.poisson(np.exp(0.5 * many["f0"].to_numpy()))))
    build = BuildModel(many, "y", models="glm")
    named = set(build.results.ae_by_feature().filter("stands_out")["feature"])
    page = read(build.report(tmp_path / "a.html"))
    part = between(page, "Where is it too high or too low?")
    titles = re.findall(r'<figure role="group" aria-label="(.*?)\. Dots', part)
    neutral = {title.removeprefix("Actual vs expected y by ") for title in titles
               if title.startswith("Actual vs expected y by ")}  # fmt: skip
    assert len(titles) == 12 and neutral == {f"f{i}" for i in range(12)} - named


def test_a_real_miss_is_in_the_summary_and_the_title(rng, tmp_path):
    x, z = rng.uniform(-1, 1, size=(2, 4000))
    step = 3.0 * ((x > 0.2) & (x < 0.4))  # too narrow for the tree to find, with so few trees
    data = pl.DataFrame({"x": x, "z": z, "y": z + step + rng.normal(size=4000)})
    models = {"stump": ("xgboost", {"max_depth": 1, "n_estimators": 3})}
    build = BuildModel(data, "y", models=models)
    assert build.results.ae_by_feature()["stands_out"].any()
    page = read(build.report(tmp_path / "a.html"))
    assert "It is off by more than chance for" in page
    part = between(page, "Where is it too high or too low?")
    assert re.search(r'aria-label="[^"]*clearly miss', part)


def test_dates_add_a_chart_over_time(frame, rng, tmp_path):
    days = [dt.date(2024, 1, 1) + dt.timedelta(int(day)) for day in rng.integers(0, 700, ROWS)]
    dated = frame.drop("holder").with_columns(sold=pl.Series(days))
    page = read(BuildModel(dated, "claims", models="glm", time="sold").report(tmp_path / "a.html"))
    assert "Does it hold up over time?" in questions(page)


@pytest.mark.parametrize("shared", [True, False])
def test_maps_never_show_homes(frame, rng, tmp_path, shared):
    """A dot for each postcode is fine. A dot for each customer is not."""
    places = rng.integers(0, 20 if shared else 10**9, ROWS)
    spots = np.random.default_rng(1).uniform(size=(2, 20))
    at = spots[:, places] if shared else rng.uniform(size=(2, ROWS))
    claims = rng.poisson(np.exp(3 * at[0]))
    placed = frame.drop("holder").with_columns(
        latitude=-35 + at[0], longitude=149 + at[1], claims=pl.Series(claims)
    )
    build = BuildModel(placed, "claims", models="glm + spatial")
    page = read(build.report(tmp_path / "a.html"))
    assert build.model.meta["spatial"]
    for question in ("Is location missing?", "Where is risk higher?"):
        part = between(page, question)
        assert ("<svg" in part) == shared
        assert ("where someone lives" in part) != shared
    assert "latitude" not in lists(page)["What does each one do?"]


def test_pairs_have_a_list_of_their_own(rng, tmp_path):
    a, b, c = rng.normal(size=(3, 2000))
    data = pl.DataFrame({"a": a, "b": b, "c": c, "y": a * b + b * c + 0.3 * rng.normal(size=2000)})
    build = BuildModel(data, "y", models="glm + interactions")
    assert build.model.interactions.height >= 2
    page = read(build.report(tmp_path / "a.html", labels={"b": "Weight"}))
    names = lists(page)["Which features matter together?"]
    assert len(names) == build.model.interactions.height
    assert all("Weight" in name for name in names[:2])


def test_no_useful_model_is_said_plainly(rng, tmp_path):
    noise = pl.DataFrame(rng.normal(size=(800, 3)), schema=["a", "b", "y"])
    build = BuildModel(noise, "y", models="glm")
    assert build.comparison.best == "mean"
    page = read(build.report(tmp_path / "a.html"))
    assert "<p>Nothing here predicts y clearly better" in page
    assert "What it does" not in page and "Fit</h2>" not in page


def test_wide_data_is_cut_to_the_features_that_matter(rng, tmp_path):
    x = rng.normal(size=(1000, 20))
    wide = pl.DataFrame(x, schema=[f"f{i:02d}" for i in range(20)])
    wide = wide.with_columns(y=x[:, 7] + rng.normal(size=1000))
    page = read(BuildModel(wide, "y", models="glm").report(tmp_path / "a.html"))
    names = lists(page)["What does each one do?"]
    assert len(names) == 12 and names[0] == "f07"
    assert page.count("These are 12 of 20.") == 2


def test_one_missing_chart_does_not_stop_the_page(frame, tmp_path, monkeypatch):
    from modelling_toolkit.evaluation.evaluate import Evaluation

    def refuse(*_, **__):
        raise ValueError("Too few rows & no <luck>.")

    build = BuildModel(frame, "claims", models="glm", exclude="holder")
    monkeypatch.setattr(Evaluation, "plot_calibration", refuse)
    page = read(build.report(tmp_path / "a.html"))
    part = between(page, "Is it right at every level?")
    assert "There is no chart here. Too few rows &amp; no &lt;luck&gt;." in part


def test_open_questions_come_first(rng, tmp_path):
    last = rng.lognormal(6, 0.8, 5000)
    data = pl.DataFrame({"last_year": last, "y": last * rng.normal(1.04, 0.05, 5000)})
    build = BuildModel(
        data.with_columns(age=pl.Series(rng.integers(18, 90, 5000))), "y", models="glm"
    )
    page = read(build.report(tmp_path / "a.html"))
    assert questions(page)[0] == "Questions still open"


def test_the_name_is_checked_before_anything_is_drawn(frame, tmp_path, monkeypatch):
    build = BuildModel(frame, "claims", models="glm", exclude="holder")
    monkeypatch.setattr("modelling_toolkit.report._summary", lambda *_: pytest.fail("too late"))
    with pytest.raises(ValueError, match=r"ends with \.html, not 'a\.pdf'"):
        build.report(tmp_path / "a.pdf")
