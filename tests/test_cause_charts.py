"""Charts of possible causes and of the effect of a change, on results that are written out here."""

import datetime as dt
import warnings

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from modelling_toolkit import LoadData, MeasureChange
from modelling_toolkit.causal.change import ChangeEffect
from modelling_toolkit.causal.effect import METHODS, Panel
from modelling_toolkit.causal.suggest import Causes

SIZES = ["page", "slide", "wide", "phone", (6, 6)]
LONG = "A name of forty letters, as some have now"
ROLES = ["direct"] * 4 + ["indirect", "related", "related", "none"]


@pytest.fixture(autouse=True)
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


def change(
    *, before=24, after=12, effect=-0.2, wide=0.1, check=(-0.03, 0.08), ratio=True, counted=True,
    level=50.0, shares=None, target="Claims", dates=True, binary=False,
) -> ChangeEffect:  # fmt: skip
    """An effect whose size, ranges and check are chosen, with the columns that a real one has.

    ``wide`` is how far a range reaches for all of the time since the change.
    """
    count = before + after
    t, rng = np.arange(count), np.random.default_rng(1)
    since = t >= before
    weight = np.full(count, 1000.0)
    expected = level * (1 + 0.1 * np.sin(t * np.pi / 6))
    moved = expected * (1 + effect) if ratio else expected + effect
    actual = np.where(since, moved, expected) + 0.03 * abs(level) * rng.normal(size=count)
    done = np.maximum(t - before + 1, 1)
    one, so_far = wide * after**0.5, wide * (after / done) ** 0.5
    gone, base = np.cumsum(actual * since), np.cumsum((expected if ratio else 1) * since)
    if ratio:
        share = np.divide(gone, base, out=np.ones(count), where=since)
        ends = expected / np.exp(one), expected * np.exp(one)
        reached = share / np.exp(so_far) - 1, share * np.exp(so_far) - 1
        total = share[-1] - 1
    else:
        gap = np.cumsum((actual - expected) * since) / done
        ends, reached = (expected - one, expected + one), (gap - so_far, gap + so_far)
        total = gap[-1]
    months = [dt.date(2021 + i // 12, i % 12 + 1, 15) for i in range(count)]
    names = ("expected_low", "expected_high", "so_far_low", "so_far_high")
    periods = pl.DataFrame({
        "period": months if dates else t + 1, "after": since, "actual_rate": actual,
        "expected_rate": expected, "weight": weight,
        **{name: np.where(since, end, np.nan)
           for name, end in zip(names, (*ends, *reached), strict=True)},
    }).fill_nan(None)  # fmt: skip
    if check is not None:
        middle, reach = check
        check = {"since": str(periods["period"][before // 2]), "effect": middle,
                 "low": middle - reach, "high": middle + reach}  # fmt: skip
    return ChangeEffect(periods, {
        "effect": total, "low": reached[0][-1], "high": reached[1][-1], "ratio": ratio,
        "binary": binary, "counted": counted, "target": target, "exposure": None,
        "name": "made up", "since": str(periods["period"][before]), "check": check,
        "method": "synthetic_control", "shares": shares, "basis": "", "notes": [],
    })  # fmt: skip


def shares(count: int, steep: float = 0.6) -> dict[str, float]:
    each = steep ** np.arange(count)
    return {f"State {i + 1}": float(share) for i, share in enumerate(each / each.sum())}


def causes(count=8, *, stability=0.95, roles=ROLES, names=None, first=0.03) -> Causes:
    names = names or [f"Column {i + 1}" for i in range(count)]
    drivers = [
        {"column": name, "role": roles[min(i, len(roles) - 1)],
         "stability": stability if roles[min(i, len(roles) - 1)] == "direct" else 0.2,
         "strength": first * 0.6**i, "strength_alone": first * 0.7**i + 0.001,
         "through": names[:2] if i > 3 else []}
        for i, name in enumerate(names)
    ]  # fmt: skip
    links = [
        {"cause": names[i], "effect": names[i + 1], "strength": 0.5 / (i + 1) ** 2,
         "direction": ["strong", "unsettled", "likely"][i % 3]}
        for i in range(min(count, 12) - 1)
    ]  # fmt: skip
    schema = ["cause", "effect", "strength", "direction"]
    table = pl.DataFrame(links, schema=schema if not links else None)
    meta = {"target": "ClaimNb", "drivers": drivers, "name": "made up", "n_rows": 40_000}
    return Causes(table, meta)


CHARTS = {
    "change_plot": lambda **o: change().plot(**o),
    "change_build_up": lambda **o: change().plot_build_up(**o),
    "change_check": lambda **o: change().plot_check(**o),
    "change_comparison": lambda **o: change(shares=shares(9)).plot_comparison(**o),
    "causes_drivers": lambda **o: causes().plot_drivers(**o),
}
OF_CHANGE = ["plot", "plot_build_up", "plot_check"]


# --- How they look --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", CHARTS)
def test_looks_as_approved(name, request):
    check_image(CHARTS[name](), name, request.config)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", CHARTS)
def test_has_room(name, size):
    check_layout(CHARTS[name](size=size))


@pytest.mark.parametrize("size", ["page", "slide", "phone"])
@pytest.mark.parametrize("name", CHARTS)
def test_copes_with_long_names(name, size):
    labels = {"Claims": LONG, "ClaimNb": LONG, "State 1": LONG, "Column 1": f"{LONG} too"}
    check_layout(CHARTS[name](size=size, labels=labels))


@pytest.mark.parametrize("size", ["page", "phone"])
@pytest.mark.parametrize("name", OF_CHANGE)
@pytest.mark.parametrize(
    "case",
    [
        {"after": 1}, {"before": 1, "after": 1, "check": None}, {"before": 90, "after": 90},
        {"dates": False}, {"ratio": False, "counted": False, "effect": -8, "wide": 3},
        {"ratio": False, "counted": False, "level": -40.0, "effect": 0.1, "wide": 20},
        {"level": 4e6}, {"level": 1e-5}, {"wide": 3.0}, {"check": (4.0, 0.5)},
        {"ratio": False, "level": 0.1, "effect": 0.05, "wide": 0.01, "binary": True},
    ],
    ids=str,
)  # fmt: skip
def test_charts_of_a_change_cope_with_awkward_data(name, case, size):
    check_layout(getattr(change(**case), name)(size=size))


@pytest.mark.parametrize("size", ["page", "phone"])
@pytest.mark.parametrize("count", [1, 2, 12, 60])
def test_copes_with_any_number_of_rows(count, size):
    compared = change(shares=shares(count, 0.98)).plot_comparison(size=size)
    drivers = causes(count).plot_drivers(size=size)
    for chart, last in ((compared, "State 60"), (drivers, "Column 60")):
        check_layout(chart)
        assert chart.table.height == min(count, 25)
        if count == 60:
            assert "25 of 60" in chart.subtitle
            assert last not in chart.table.to_series(0)
    if count == 60:
        lit = change(shares=shares(60, 0.98)).plot_comparison(highlight="State 60")
        assert "State 60" in lit.table["group"]


def test_a_driver_chart_copes_when_nothing_is_related():
    chart = causes(4, roles=["none"], first=0.0).plot_drivers()
    check_layout(chart)
    assert chart.title == "No column clearly adds information about ClaimNb"


def test_every_format_works_and_tips_have_no_gaps(tmp_path):
    for name, draw in CHARTS.items():
        chart = draw()
        words = " ".join(line for tip in chart.tips for line in tip.lines)
        assert chart.tips and not {"nan", "None", "none"} & set(words.split())
        for ending in ("png", "svg", "pdf", "html"):
            assert chart.save(tmp_path / f"{name}.{ending}").stat().st_size > 1000


def test_weak_links_are_pale():
    from matplotlib.patches import FancyArrowPatch

    found = causes()
    arrows = [p for p in found.plot().figure.axes[0].patches if isinstance(p, FancyArrowPatch)]
    pale = [arrow.get_alpha() < 1 for arrow in arrows]
    assert pale == [strength < 0.05 for strength in found.links["strength"]]
    assert any(pale) and not all(pale)


# --- What titles claim ----------------------------------------------------------------------------


def test_titles_say_when_an_effect_could_be_chance():
    clear, unclear = change(), change(effect=0.0)
    assert "chance" not in clear.plot().title + clear.plot_build_up().title
    assert "below expected over 12 periods" in clear.plot_build_up().title
    assert unclear.plot().title.endswith("which could be chance")
    assert unclear.plot_build_up().title.endswith("but it could be chance")
    assert unclear.plot_check().title == "No clear effect on Claims"


def test_the_check_supports_an_effect_only_if_it_could_have_noticed_one():
    assert "finds nothing" in change(check=(0.0, 0.1)).plot_check().title
    assert "too uncertain" in change(check=(0.0, 0.5)).plot_check().title
    assert "could not be checked" in change(check=None).plot_check().title


def test_every_chart_warns_when_the_check_failed():
    failed = change(check=(0.3, 0.1))
    assert failed.plot_check().title.startswith("The check failed")
    assert failed.plot_build_up().title.endswith("but the check failed")
    for name in ("plot", "plot_build_up"):
        assert "Do not rely on this" in getattr(failed, name)().subtitle
        assert "Do not rely on this" not in getattr(change(), name)().subtitle


def test_driver_titles_name_only_repeatable_columns():
    names = ["Age", "Brand"]
    title = causes(2, names=names).plot_drivers(labels={"Age": "Driver age"}).title
    assert title == "2 columns clearly add information about ClaimNb, Driver age the most"
    shaky = causes(2, names=names, stability=0.5).plot_drivers().title
    assert shaky.startswith("No column clearly adds")
    one = causes(2, names=names, roles=["direct", "related"]).plot_drivers().title
    assert one == "Only Age clearly adds information about ClaimNb"
    mixed = causes(2, names=names)
    mixed.meta["drivers"][0]["stability"] = 0.5  # the strongest is not repeatable
    assert mixed.plot_drivers().title == "Only Brand clearly adds information about ClaimNb"


def test_comparison_titles_name_groups_that_make_up_most_of_it():
    def title(each):
        return change(shares=each).plot_comparison().title

    assert title({"NSW": 1.0}) == "The comparison is NSW alone"
    assert title({"NSW": 0.7, "VIC": 0.3}) == "NSW makes up 70% of the comparison"
    assert title({"NSW": 0.4, "VIC": 0.3, "SA": 0.3}) == (
        "NSW and VIC make up 70% of the comparison"
    )
    assert title(shares(12, 1.0)) == "The comparison is spread over 12 groups"


def test_only_synthetic_control_has_a_comparison_to_draw():
    with pytest.raises(ValueError, match="synthetic_control"):
        change().plot_comparison()


# --- The numbers ----------------------------------------------------------------------------------


@pytest.mark.parametrize("objective", ["poisson", "gaussian"])
def test_the_gap_so_far_ends_at_the_effect(objective):
    rng = np.random.default_rng(2)
    rows = [{"year": 2000 + year, "state": f"S{state}", "policies": 900 + 10 * state,
             "claims": int(rng.poisson(90 * (0.7 if state == 0 and year > 9 else 1)))}
            for year in range(14) for state in range(8)]  # fmt: skip
    data = LoadData(pl.DataFrame(rows), "claims", exposure="policies", time="year")
    found = MeasureChange(data, 2010, {"state": "S0"}, objective=objective)
    table, last = found.build_up, found.build_up.row(-1, named=True)
    since = found.periods.filter("after")
    if found.meta["counted"]:
        assert last["so_far"] == pytest.approx(found.total)
        assert table.filter("after")["gap"].sum() == pytest.approx(found.total)
        base = (since["expected_rate"] * since["weight"]).sum()
    else:
        base = 1
    ends = [last["so_far_low"] / base, last["so_far"] / base, last["so_far_high"] / base]
    assert ends == pytest.approx([found.low, found.effect, found.high])
    inside = (since["expected_low"] < since["expected_rate"]) & (
        since["expected_rate"] < since["expected_high"]
    )
    assert inside.all()
    assert table.filter(~pl.col("after"))["gap_low"].null_count() == 10
    for name in OF_CHANGE:
        check_layout(getattr(found, name)())


def test_one_total_for_each_side_has_ranges_too():
    rng = np.random.default_rng(5)
    rows = [{"year": 2000 + year, "new": new, "policies": 900,
             "claims": int(rng.poisson(90 * (0.6 if new and year > 11 else 1)))}
            for year in range(18) for new in (True, False)]  # fmt: skip
    data = LoadData(pl.DataFrame(rows), "claims", exposure="policies", time="year")
    found = MeasureChange(data, 2012, {"new": True}, objective="poisson")
    since = found.build_up.filter("after")
    assert since.null_count().sum_horizontal()[0] == 0
    assert since["so_far_high"][-1] < 0
    check_layout(found.plot_build_up())


def test_a_period_without_claims_still_has_a_range():
    rng = np.random.default_rng(4)
    rows = [{"year": 2000 + year, "state": f"S{state}", "policies": 100,
             "claims": 0 if state == 0 and year == 10 else int(rng.poisson(4)) + 1}
            for year in range(14) for state in range(8)]  # fmt: skip
    data = LoadData(pl.DataFrame(rows), "claims", exposure="policies", time="year")
    found = MeasureChange(data, 2010, {"state": "S0"}, objective="poisson")
    first = found.build_up.filter("after").row(0, named=True)
    assert first["gap_low"] < first["gap"] < first["gap_high"]
    assert first["so_far"] < 0 and first["so_far_low"] is None  # nothing has happened yet
    check_layout(found.plot_build_up())
    check_layout(found.plot())


@pytest.mark.parametrize("method", METHODS)
def test_ranges_for_one_period_hold_the_truth_about_as_often_as_they_say(method):
    held = []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        units = 1 if method == "interrupted_time_series" else 8
        weight = np.full((units, 30), 5000.0)
        rate = 0.02 * np.exp(0.1 * rng.normal(size=(units, 30)) + 0.01 * np.arange(30))
        total = rng.poisson(weight * rate).astype(float)
        panel = Panel(total, weight, np.arange(units) == 0, 20, True, np.arange(30.0), total)
        found = METHODS[method](panel)
        for i in range(20, 30):
            gap = abs(np.log(total[0, i] / found.expected[i]))
            held.append(gap <= found.reach(slice(i, i + 1)))
    assert 0.92 <= np.mean(held) <= 0.98
