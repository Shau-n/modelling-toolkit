"""The chart framework, and how every chart of the toolkit's results looks."""

import json
import re
import subprocess
import sys
import warnings
from html.parser import HTMLParser

import matplotlib
import numpy as np
import polars as pl
import pytest
from PIL import Image

import chart_results
from chart_checks import check_image, check_layout
from chart_results import RESULTS, ae_bands, ae_groups, forecast
from chart_specimens import (
    SPECIMENS,
    bands_with_ranges,
    heatmap_of_amounts,
    map_of_places,
    rows_with_ranges,
)
from modelling_toolkit import settings
from modelling_toolkit.charts.axes import (
    Numbers,
    _ratio_ticks,
    band_positions,
    number_axis,
    ratio_limits,
)
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.html import write_page
from modelling_toolkit.charts.marks import _apart, dots
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import DOT, Palette, colour_problems, palette
from modelling_toolkit.charts.words import find_misses, listed, number, percent, shorten

CHARTS = {name: (lambda draw=draw, **options: draw(options=options))
          for name, draw in SPECIMENS.items()} | RESULTS  # fmt: skip
LONG = "A name of forty letters, as some have now"


@pytest.fixture(autouse=True)
def no_warnings():
    """Matplotlib warns of missing fonts and letters, and of layouts that do not fit."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", DeprecationWarning)
        yield


# --- How charts look ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", CHARTS)
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](), name, request.config)


@pytest.mark.parametrize("size", ["page", "slide", "wide", "phone", (6, 6)])
@pytest.mark.parametrize("name", CHARTS)
def test_no_words_overlap_or_are_cut_off(name, size):
    check_layout(CHARTS[name](size=size))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize(
    "names",
    [["one"], ["Yes", "No"], [f"Group {i}" for i in range(12)], [f"G{i}" for i in range(60)],
     [f"{LONG} {i}" for i in range(12)], [LONG.replace(" ", "")] * 2, ["1 to 2", "(missing)"],
     ["Cost ($)", "$1m to $2m", "a_b^c"], ["Zürich", "Αθήνα", "Москва"]],
    ids=["one", "two", "twelve", "sixty", "long", "unbroken", "missing", "symbols", "alphabets"],
)  # fmt: skip
@pytest.mark.parametrize("draw", [ae_bands, ae_groups])
def test_copes_with_awkward_names(draw, names, size):
    check_layout(draw(names, size=size))


@pytest.mark.parametrize("draw", [ae_bands, ae_groups])
@pytest.mark.parametrize("case", ["zero claims", "nothing expected", "negative", "huge"])
def test_copes_with_awkward_numbers(draw, case, monkeypatch):
    usual = chart_results.rates
    none = pl.lit(None, pl.Float64)
    changes = {
        "zero claims": {"actual": pl.lit(0.0), "actual_rate": pl.lit(0.0), "ae": pl.lit(0.0)},
        "nothing expected": {"expected": pl.lit(0.0), "expected_rate": pl.lit(0.0),
                             "actual_rate": pl.lit(0.0), "ae": none, "ae_low": none,
                             "ae_high": none},
        "negative": {"actual_rate": pl.col("actual_rate") * -1, "ae": pl.col("ae") * -1},
        "huge": {"actual_rate": pl.col("actual_rate") * 1e9,
                 "expected_rate": pl.col("expected_rate") * 1e9},
    }[case]  # fmt: skip
    monkeypatch.setattr(
        chart_results, "rates", lambda *given: usual(*given).with_columns(**changes)
    )
    check_layout(draw())


@pytest.mark.parametrize("size", ["page", "phone"])
def test_a_heatmap_of_groups_names_every_column(size):
    names = [f"A long column name {i}" for i in range(12)]
    chart = heatmap_of_amounts(names=names, options={"size": size})
    check_layout(chart)
    shown = [label.get_text() for label in chart.figure.axes[0].get_xticklabels()]
    assert shown == names


def test_missing_is_never_joined_to_the_last_band():
    names = ["1", "2", "3", "(missing)"]
    places = band_positions(names)
    assert places[3] - places[2] > 1.5
    chart = ae_bands(names)
    joined = [drawn for drawn in chart.figure.axes[0].lines if drawn.get_linestyle() == "-"]
    assert len(joined) == 1
    for drawn in joined:
        x, y = drawn.get_data()
        assert np.isnan(y[x == places[3]]).all()


def test_no_dot_is_cut_off_when_values_are_close_together():
    chart = map_of_places()
    panel = chart._figure.axes[0]
    panel.clear()
    dots(chart, panel, [100, 101], [100, 101], "black")
    number_axis(panel, "x", zero=True)
    number_axis(panel, zero=True)
    for side, spot in zip((panel.get_xlim(), panel.get_ylim()), (101, 101), strict=True):
        assert side[1] < 1.01 * spot  # too little room
    chart._arranged = False
    figure = chart.figure
    middle = panel.transData.transform((101, 101))
    assert (middle + DOT / 2 / 72 * figure.dpi <= np.array(panel.bbox.max)).all()


def test_groups_beyond_the_most_are_left_out_unless_highlighted():
    names = [f"G{i}" for i in range(60)]
    chart = ae_groups(names, highlight="G57")
    assert chart.table.height == 25
    assert chart.table["VehGas"].to_list() == [*names[:24], "G57"]
    assert "groups, 25 of 60" in chart.subtitle


# --- Options --------------------------------------------------------------------------------------


def test_words_can_be_replaced_or_removed():
    chart = ae_bands(title="Older drivers cost less", subtitle="")
    drawn = [text.get_text() for text in chart.figure.texts]
    assert drawn[0] == "Older drivers cost less" and len(drawn) == 2
    assert chart.alt.startswith("Older drivers cost less. Dots")


def test_a_long_title_makes_the_chart_taller_and_not_the_panels_smaller():
    def heights(**options):
        figure = ae_bands(**options).figure
        inches = figure.get_figheight()
        return inches, figure.axes[0].get_position().height * inches

    usual, long = heights(), heights(title=f"{LONG} " * 5, subtitle=f"{LONG} " * 12)
    assert long[0] > usual[0] + 0.5
    assert long[1] >= usual[1] - 0.2  # the usual subtitle has fewer than two lines
    assert heights(title=f"{LONG} " * 5, size=(8, 5))[0] == 5


def test_labels_apply_to_one_chart_or_to_all(monkeypatch):
    assert ae_bands(labels={"DrivAge": "Driver age"}).figure.axes[1].get_xlabel() == "Driver age"
    monkeypatch.setattr(settings, "chart_labels", {"DrivAge": "Age", "VehGas": "Fuel"})
    assert ae_bands().figure.axes[1].get_xlabel() == "Age"
    assert Options.read({"labels": {"DrivAge": "Years"}}).labels == {
        "DrivAge": "Years", "VehGas": "Fuel"
    }  # fmt: skip


def test_highlight_greys_the_rest():
    chart = ae_groups(highlight="Diesel")
    assert chart.colour("Diesel", "red") == "red" != chart.colour("Regular", "red")
    renamed = ae_groups(highlight=["Fuel oil"], labels={"Diesel": "Fuel oil"})
    assert renamed.is_lit("Diesel") and not renamed.is_lit("Regular")


@pytest.mark.parametrize(
    ("options", "error", "words"),
    [({"tittle": "x"}, TypeError, "Did you mean 'title'"),
     ({"size": "huge"}, ValueError, '"slide"'), ({"size": (1, 5)}, ValueError, "2 to 60 inches"),
     ({"size": 7}, ValueError, "width and height"), ({"size": (8, 2)}, ValueError, "no room"),
     ({"highlight": "Nope"}, ValueError, "found no Nope. Choose from 18 to 29")],
)  # fmt: skip
def test_mistakes_are_explained(options, error, words):
    with pytest.raises(error, match=re.escape(words)):
        ae_bands(**options)


def test_highlight_is_refused_where_it_does_nothing():
    with pytest.raises(ValueError, match="no groups"):
        forecast(highlight="2020")


def test_brand_colours_are_used_and_checked(monkeypatch):
    monkeypatch.setattr(settings, "chart_colours", ["#1b4f9c", "#d1601f"])
    assert palette().series[:2] == ("#1b4f9c", "#d1601f")
    assert palette().second == Palette().second
    monkeypatch.setattr(settings, "chart_colours", {"expected": "#ffdd00"})
    with pytest.warns(UserWarning, match="pale on white"):
        palette()
    palette()  # the second time it says nothing
    for wrong, words in (({"main": "red"}, "no 'main'"), (["#12"], "not a colour")):
        monkeypatch.setattr(settings, "chart_colours", wrong)
        with pytest.raises(ValueError, match=words):
            palette()


def test_the_house_colours_can_be_told_apart():
    assert colour_problems(Palette()) == []
    alike = " ".join(colour_problems(Palette(actual="#a03000", expected="#307000")))
    assert "colour-blind" in alike


def test_fonts(monkeypatch):
    def used():
        return ae_bands().figure.texts[0].get_fontproperties()

    find = matplotlib.font_manager.findfont
    assert find(used()).endswith("Inter-SemiBold.ttf")
    monkeypatch.setattr(settings, "chart_font", "STIXGeneral")
    assert "STIX" in find(used())
    monkeypatch.setattr(settings, "chart_font", "Nonsense Sans")
    with pytest.warns(UserWarning, match="not installed"):
        assert find(used()).endswith("Inter-SemiBold.ttf")
    monkeypatch.setattr(settings, "chart_font", "nowhere.ttf")
    with pytest.raises(ValueError, match="no file"):
        ae_bands()


# --- Saving and showing ---------------------------------------------------------------------------


def test_saves_every_format(tmp_path):
    chart = ae_bands()
    for ending, start in ((".png", b"\x89PNG"), (".svg", b"<?xml"), (".pdf", b"%PDF"),
                          (".html", b"<!DOCTYPE html>")):  # fmt: skip
        path = chart.save(tmp_path / "new" / f"chart{ending}")
        assert path.read_bytes().startswith(start)
    picture = Image.open(tmp_path / "new" / "chart.png")
    assert picture.size == (2400, 1500) and round(picture.info["dpi"][0]) == 300
    assert picture.info["Description"] == chart.alt
    svg = (tmp_path / "new" / "chart.svg").read_text(encoding="utf-8")
    assert f"<desc>{chart.title}" in svg
    with pytest.raises(ValueError, match=r"not 'chart.docx'"):
        chart.save(tmp_path / "chart.docx")


def test_slides_are_saved_larger(tmp_path):
    picture = Image.open(ae_bands(size="slide").save(tmp_path / "slide.png"))
    assert picture.size == (3600, 2025) and round(picture.info["dpi"][0]) == 300


def test_savefig_still_works(tmp_path):
    ae_bands().savefig(tmp_path / "a.png")
    assert Image.open(tmp_path / "a.png").size == (2400, 1500)
    ae_bands().savefig(tmp_path / "b.png", dpi=100, bbox_inches="tight")
    ae_bands().savefig(str(tmp_path / "c"))
    assert (tmp_path / "b.png").exists() and (tmp_path / "c.png").exists()


@pytest.mark.parametrize("ending", ["png", "svg", "pdf", "html"])
def test_the_same_chart_gives_the_same_file(tmp_path, ending):
    files = [ae_bands().save(tmp_path / f"{name}.{ending}").read_bytes() for name in "ab"]
    assert files[0] == files[1]


@pytest.mark.parametrize("name", SPECIMENS)
def test_panels_are_always_in_exactly_the_same_place(name):
    """Matplotlib's own layout can differ in the last digit, which changes an SVG now and then."""
    for panel in CHARTS[name]().figure.axes:
        place = panel.get_position(original=True).bounds
        assert place == pytest.approx([round(side, 9) for side in place], abs=1e-14)


def test_shows_itself_in_a_notebook():
    chart = ae_bands()
    data, look = chart._repr_mimebundle_()
    assert data["image/png"] and "Chart:" in data["text/plain"]
    assert look["image/png"] == {"width": 768, "height": 480, "alt": chart.alt}


def test_settings_on_the_computer_do_not_change_a_chart(tmp_path):
    usual = ae_bands().save(tmp_path / "usual.png").read_bytes()
    theirs = {"text.hinting": "default", "axes.grid": True, "axes.facecolor": "black",
              "lines.linestyle": ":", "font.size": 30, "figure.dpi": 50}  # fmt: skip
    with matplotlib.rc_context(theirs):
        assert ae_bands().save(tmp_path / "theirs.png").read_bytes() == usual


def test_leaves_matplotlib_as_it_was(tmp_path):
    before = dict(matplotlib.rcParams)
    ae_bands().save(tmp_path / "a.html")
    assert dict(matplotlib.rcParams) == before


def test_matplotlib_waits_until_a_chart_is_drawn():
    code = "import sys, modelling_toolkit; sys.exit('matplotlib' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# --- Web pages ------------------------------------------------------------------------------------


class _Page(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_startendtag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def named(self, tag: str) -> list[dict]:
        return [attrs for name, attrs in self.tags if name == tag]


def test_a_page_stands_alone_and_has_every_number(tmp_path):
    chart = ae_bands()
    text = chart.save(tmp_path / "a.html").read_text(encoding="utf-8")
    page = _Page(text)
    ids = [attrs["id"] for _, attrs in page.tags if "id" in attrs]
    assert len(ids) == len(set(ids))
    links = [v for _, a in page.tags for k, v in a.items() if k in ("src", "href", "xlink:href")]
    assert all(link.startswith("#") and link[1:] in ids for link in links)
    assert set(re.findall(r"url\(#([^)]+)\)", text)) <= set(ids)
    tips = [a for a in page.named("circle") if a.get("role") == "img"]
    assert len(tips) == 2 * chart.table.height  # once for the full size, and once for a phone
    assert tips[0]["aria-label"].startswith("DrivAge 18 to 29\nActual ")
    assert len(page.named("tr")) == chart.table.height + 1


def test_names_cannot_add_to_the_page(tmp_path):
    nasty = '"><script>alert(1)</script><!-- -->'
    page = write_page(tmp_path / "a.html", {nasty: ae_groups([nasty, "B"]), "B": ae_bands()},
                      title=nasty, intro=nasty, notes={nasty: nasty}, choose=True)  # fmt: skip
    text = page.read_text(encoding="utf-8")
    assert "<script>alert" not in text and len(_Page(text).named("script")) == 1


def test_a_page_can_hold_several_charts(tmp_path):
    charts = {"Age": ae_bands(), "Fuel": ae_groups()}
    chosen = _Page(write_page(tmp_path / "a.html", charts, title="Both", choose=True).read_text(
        encoding="utf-8"))  # fmt: skip
    assert ["hidden" in s for s in chosen.named("section")] == [False, True]
    assert [b["data-shows"] for b in chosen.named("button")] == ["chart-0", "chart-1"]
    assert [o["value"] for o in chosen.named("option")] == ["chart-0", "chart-1"]
    # The same choice for readers who ask for no scripts, made by the style sheet alone.
    picks = [i for i in chosen.named("input") if i["type"] == "radio"]
    assert [("checked" in i, i["value"]) for i in picks] == [(True, "chart-0"), (False, "chart-1")]
    assert {i["id"] for i in picks} <= {label.get("for") for label in chosen.named("label")}
    # A choice made while a large page is still arriving must count.
    order = [tag for tag, _ in chosen.tags]
    assert order.index("script") < order.index("body")
    listed_page = write_page(tmp_path / "b.html", charts, title="Both").read_text(encoding="utf-8")
    assert "<h2>Fuel</h2>" in listed_page and 'id="plain"' not in listed_page
    with pytest.raises(ValueError, match="no charts"):
        write_page(tmp_path / "c.html", {}, title="None")


def test_changes_by_hand_reach_the_page(tmp_path):
    """The phone version is drawn afresh, so it is left out rather than shown without the change."""
    chart = ae_bands()
    chart.figure.axes[0].set_ylabel("Changed")
    text = chart.save(tmp_path / "a.html").read_text(encoding="utf-8")
    assert 'class="narrow"' not in text and 'class="only"' in text


def test_a_page_warns_of_bands_that_could_reveal_a_person(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(settings, "verbose", True)
    chart = ae_bands()
    chart.save(tmp_path / "a.html")
    assert "reveal" not in capsys.readouterr().out
    chart.table = chart.table.with_columns(rows=pl.Series([2, *[90] * (chart.table.height - 1)]))
    chart.save(tmp_path / "a.html")
    assert "1 row made from fewer than 5 records" in capsys.readouterr().out


def test_areas_sit_on_what_they_describe():
    chart = map_of_places()
    chart.svg()
    for tip, (left, top, right, bottom) in chart._placed_tips():
        assert left == right and top == bottom and 0 < left < 1 and 0 < top < 1
        spot = tip.panel.transData.transform((tip.x, tip.y)) / chart._figure.bbox.size
        assert (left, 1 - top) == pytest.approx(tuple(spot))


# --- Words, numbers and scales --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "shown"),
    [(0, "0"), (0.07123, "0.0712"), (1.5, "1.5"), (12, "12"), (1250, "1,250"), (9999, "9,999"),
     (12_500, "12.5k"), (999_950, "1m"), (3_400_000, "3.4m"), (1.2e9, "1.2bn"), (-2500, "−2,500"),
     (None, "none"), (float("nan"), "none"), (float("inf"), "unlimited")],
)  # fmt: skip
def test_numbers(value, shown):
    assert number(value) == shown


def test_ticks_share_a_unit_and_decimals():
    assert Numbers().format_ticks([0, 5000, 10_000]) == ["0", "5k", "10k"]
    assert Numbers().format_ticks([0, 0.05, 0.1]) == ["0", "0.05", "0.10"]
    assert Numbers().format_ticks([-1e6, 0, 5e5]) == ["−1.0m", "0", "0.5m"]
    assert Numbers("%", 100).format_ticks([0, 0.25, 0.5]) == ["0%", "25%", "50%"]


def test_small_words():
    assert listed(["A"]) == "A" and listed("ABC") == "A, B and C"
    assert listed("ABCDEF") == "A, B and 4 others"
    assert shorten("x" * 50 + "end").endswith("end") and len(shorten("x" * 50)) == 40
    assert percent(-0.123, 1) == "−12.3%"


def test_ratio_scale_is_even_about_one():
    low, high = ratio_limits([0.5, 2.0])
    assert low * high == pytest.approx(1)
    assert {0.5, 1.0, 2.0} <= set(_ratio_ticks(low, high))
    assert ratio_limits([1.0, 0.0, np.nan, 1e9])[1] < 40  # one wild group does not flatten the rest


def test_labels_move_apart_and_keep_their_order():
    wanted = np.array([10.0, 11.0, 11.5, 50.0])
    placed = _apart(wanted, [8] * 4, 0, 100)
    assert (np.diff(placed) >= 8 - 1e-9).all() and placed[3] == 50
    assert _apart(np.array([99.0, 98.0]), [10, 10], 0, 100).tolist() == [95, 85]


def test_a_title_names_a_real_miss_and_not_noise():
    ratio = np.ones(20)
    ratio[3], ratio[7] = 1.12, 1.4  # 2.4 and 7.8 standard errors out
    found = find_misses(ratio, ratio - 0.1, ratio + 0.1)
    assert found.outside == [7, 3] and found.clear == [7]
    alone = find_misses([1.12], [1.02], [1.22])
    assert alone.clear == [0]  # with one range there is nothing to allow for
    assert "1 in 20" in found.by_chance


def test_titles_are_rarely_wrong_when_nothing_is():
    """With no real misses, about 5% of charts may name one. Without the rule, 64% of them would."""
    rng = np.random.default_rng(0)
    named = tempted = 0
    for _ in range(2000):
        gap = rng.normal(0, 1, 20)
        found = find_misses(gap, gap - 1.96, gap + 1.96, none=0)
        named += bool(found.clear)
        tempted += bool(found.outside)
    assert 0.035 < named / 2000 < 0.065 and tempted / 2000 > 0.6


@pytest.mark.parametrize("draw", [bands_with_ranges, rows_with_ranges])
def test_ranges_without_values_do_not_stop_a_chart(draw):
    check_layout(draw())
    assert find_misses([np.nan, 1.0], [np.nan, 1.0], [np.nan, 1.0]).count == 0


def test_alt_text_is_plain_json_safe_text():
    for draw in RESULTS.values():
        alt = draw().alt
        assert json.dumps(alt) and "\n" not in alt and alt.endswith(".")


def test_a_chart_grows_until_it_has_room_under_its_words():
    """A short chart with a long source, at phone width, once stopped a whole web page."""

    @draws
    def short(*, options):
        table = pl.DataFrame({"x": [1, 2]})
        chart = Chart(options, title="A title that needs two lines", subtitle="Words " * 30,
                      source="Data: a long name of a data set " * 4, reads="Two dots", table=table,
                      height=1.5)  # fmt: skip
        dots(chart, chart.panels[0], [1, 2], [1, 2], chart.palette.actual)
        return chart

    for size in ("page", "phone"):
        check_layout(short(options={"size": size}))
