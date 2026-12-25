"""One small chart for every shared part, on made-up numbers. The image tests draw them all."""

import datetime as dt

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import (
    band_positions,
    bare,
    log_axis,
    name_bands,
    name_rows,
    number_axis,
    panel_title,
    ratio_limits,
    row_positions,
    time_axis,
)
from modelling_toolkit.charts.cells import cells, colour_key, colour_scale, coloured_dots
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    area_look,
    band,
    bars,
    beyond,
    callout,
    diagonal,
    dot_look,
    dots,
    exposure_below,
    exposure_beside,
    histogram,
    key,
    label_ends,
    line,
    line_look,
    mark,
    outcome_dots,
    pairs,
    shade,
    small_histogram,
    steps,
)
from modelling_toolkit.charts.words import find_misses, number, percent

SOURCE = "Data: made up for tests"
AGES = ["18 to 29", "30 to 33", "34 to 37", "38 to 42", "43 to 46", "47 to 50", "51 to 54",
        "55 to 59", "60 to 67", "68 to 99", "(missing)"]  # fmt: skip


@draws
def bands_with_ranges(options, names=AGES):
    rng = np.random.default_rng(1)
    n = len(names)
    expected = 0.07 + 0.04 * np.exp(-np.arange(n))
    ratio = rng.normal(1, 0.05, n)
    ratio[min(5, n - 1)] = 1.2
    low, high = ratio - 0.09, ratio + 0.09
    found = find_misses(ratio, low, high)
    table = pl.DataFrame({"DrivAge": names, "rows": [900] * n, "ae": ratio, "low": low,
                          "high": high})  # fmt: skip
    chart = Chart(
        options, title=f"The model misses at {options.name('DrivAge')} {names[found.outside[0]]}",
        subtitle=f"Claims per year. Bars are 95% ranges. {found.by_chance}", source=SOURCE,
        reads=f"Dots with ranges for {n} bands, above bars of exposure", table=table,
        rows=2, heights=[3.4, 1], share_x=True, groups=names,
    )  # fmt: skip
    top, bottom = chart.panels
    x = band_positions(names)
    colours = [chart.colour(name, chart.palette.actual) for name in names]
    line(chart, top, x, expected, chart.palette.expected, names=names)
    strong = np.isin(np.arange(n), found.outside)
    dots(chart, top, x, ratio * expected, colours, low=low * expected, high=high * expected,
         strong=strong)  # fmt: skip
    for i in found.clear:
        callout(chart, top, x[i], high[i] * expected[i], f"A/E {ratio[i]:.2f}")
    for i, name in enumerate(names):
        chart.tip(top, x[i], ratio[i] * expected[i], [name, f"A/E {ratio[i]:.2f}"])
    top.set_ylabel("Claims per year")
    number_axis(top, zero=True)
    key(chart, top, [("Actual", dot_look(chart.palette.actual)),
                     ("Expected", line_look(chart.palette.expected))])  # fmt: skip
    exposure_below(chart, bottom, x, 9000 - 300 * np.arange(n), "Exposure")
    name_bands(chart, bottom, x, names, options.name("DrivAge"))
    return chart


@draws
def rows_with_ranges(options, names=("B1", "B2", "A name that is far too long for one row", "B10",
                                     "(missing)")):  # fmt: skip
    names = [names[i] for i in options.rows_to_show(names)]
    kept = len(names)
    ratio = np.linspace(0.8, 1.35, kept)
    low, high = ratio * 0.85, ratio * 1.18
    found = find_misses(ratio, low, high)
    chart = Chart(
        options, title="The last group is furthest from expected",
        subtitle=f"Actual ÷ expected. Bars are 95% ranges. {found.by_chance}", source=SOURCE,
        reads=f"One dot with a range for each of {kept} groups, beside bars of exposure",
        table=pl.DataFrame({"brand": names, "ae": ratio}), columns=2, widths=[4, 1], share_y=True,
        height=options.rows_height(kept), groups=names,
    )  # fmt: skip
    left, right = chart.panels
    y = row_positions(names)
    mark(chart, left, 1)
    dots(chart, left, ratio, y, [chart.colour(n, chart.palette.actual) for n in names], low=low,
         high=high, strong=np.isin(np.arange(kept), found.outside), across=True)  # fmt: skip
    log_axis(left, "x", *ratio_limits(ratio, low, high), ratio=True)
    left.set_xlabel("Actual ÷ expected, log scale")
    exposure_beside(chart, right, y, 19000 / np.arange(1, kept + 1) ** 2, "Exposure")
    name_rows(chart, left, y, names)
    for i, name in enumerate(names):
        chart.tip(left, ratio[i], y[i], [name, f"A/E {ratio[i]:.2f}"])
    return chart


@draws
def lines_named_at_their_ends(options):
    months = [dt.date(2020 + i // 12, i % 12 + 1, 1) for i in range(48)]
    t = np.arange(48)
    chart = Chart(
        options, title="Names move apart when lines finish close together",
        subtitle="Four lines, one with a range, and a shaded period", source=SOURCE,
        reads="Four lines over 48 months, the first with a shaded range",
        table=pl.DataFrame({"month": months, "first": 1000 + 20.0 * t}),
    )  # fmt: skip
    panel = chart.panels[0]
    ends = []
    names = ("Actual", "Expected", "Another model", "A fourth")
    for i, (name, colour) in enumerate(zip(names, chart.palette.series, strict=True)):
        y = 1000 + 20.0 * t + 150 * np.sin(t / 5 + i) * (47 - t) / 47 + 4 * i
        line(chart, panel, months, y, colour, dashed=i == 3)
        ends.append((months[-1], y[-1], name, colour))
        if i == 0:
            band(chart, panel, months, y - 200, y + 200, colour)
    label_ends(chart, panel, ends)
    shade(chart, panel, months[36], months[-1], "After the change")
    mark(chart, panel, months[36], dashed=True)
    mark(chart, panel, 1500, "Target", across=True)
    number_axis(panel, zero=True)
    time_axis(panel, months)
    return chart


@draws
def heatmap_of_ratios(options, size=(6, 8)):
    rng = np.random.default_rng(2)
    values = np.exp(rng.normal(0, 0.15, size))
    values[1, 2] = np.nan
    thin = np.zeros(size, bool)
    thin[-1] = True
    chart = Chart(
        options, title="Two factors together", source=SOURCE,
        subtitle="Actual ÷ expected. Pale cells have little data, and hatched ones none",
        reads="A grid of ratios", table=pl.DataFrame({"ae": values.ravel()}),
    )  # fmt: skip
    scale = colour_scale(chart, values, ratio=True)
    cells(chart, chart.panels[0], values, scale, rows=[f"Area {i}" for i in range(size[0])],
          columns=[f"{10 * i} to {10 * i + 9}" for i in range(size[1])], faded=thin,
          show=lambda v: f"{v:.2f}")  # fmt: skip
    colour_key(chart, chart.panels, scale, "Actual ÷ expected")
    chart.tip(chart.panels[0], 0, 0, ["Area 0", "A/E 1"], width=1, height=1)
    return chart


@draws
def heatmap_of_amounts(
    options, names=("DrivAge", "BonusMalus", "VehPower", "VehAge", "Density", "Region")
):
    places = np.arange(len(names))
    values = np.exp(-np.abs(np.subtract.outer(places, places)) / 2)
    chart = Chart(
        options, title="Which columns move together", subtitle="Association, from 0 to 1",
        source=SOURCE, reads="A grid of shares", table=pl.DataFrame({"share": values.ravel()}),
        height=max(5, 0.65 * len(names)),
    )  # fmt: skip
    scale = colour_scale(chart, values, limits=(0, 1))
    cells(chart, chart.panels[0], values, scale, rows=names, columns=names, show=percent,
          ordered=False)  # fmt: skip
    colour_key(chart, chart.panels, scale, "Association", percent=True)
    return chart


@draws
def map_of_places(options):
    rng = np.random.default_rng(3)
    x, y = rng.normal(150, 1.5, 300), rng.normal(-30, 2, 300)
    values = np.exp(0.2 * np.sin(x) + 0.05 * rng.normal(size=300))
    chart = Chart(
        options, title="Risk by place", subtitle="Relativity of each postcode", source=SOURCE,
        reads="A map of 300 dots", table=pl.DataFrame({"relativity": values}), zoom=True, height=6,
    )  # fmt: skip
    panel = chart.panels[0]
    scale = colour_scale(chart, values, ratio=True)
    coloured_dots(chart, panel, x, y, values, scale, sizes=rng.exponential(size=300))
    panel.set_aspect(1 / np.cos(np.radians(30)))
    bare(panel)
    colour_key(chart, panel, scale, "Relativity")
    for i in range(300):
        chart.tip(panel, x[i], y[i], [f"Place {i}", f"Relativity {values[i]:.2f}"])
    return chart


@draws
def waterfall_and_ranked_bars(options):
    chart = Chart(
        options, title="Why the reserve moved", subtitle="A waterfall, then bars in order",
        source=SOURCE, reads="A waterfall of three changes, above four bars",
        table=pl.DataFrame({"step": ["paid"], "change": [-3e6]}), rows=2, height=5.5,
    )  # fmt: skip
    top, bottom = chart.panels
    names = ["Last year", "Paid", "New claims", "Revised", "This year"]
    levels = [18.7e6, 15.7e6, 20.1e6, 19.3e6]
    y = row_positions(names)
    steps(chart, top, y, levels)
    number_axis(top, "x", zero=True)
    name_rows(chart, top, y, names)
    shares = np.array([0.42, 0.3, 0.2, 0.08])
    names = ["BonusMalus", "DrivAge", "VehAge", "Region"]
    y = row_positions(names)
    bars(chart, bottom, y, shares, chart.palette.actual, across=True)
    beyond(chart, bottom, shares, y, [percent(s) for s in shares])
    bare(bottom)
    name_rows(chart, bottom, y, names)
    bottom.tick_params(labelleft=True)
    return chart


@draws
def outcomes_and_histogram(options):
    values = np.random.default_rng(4).lognormal(2.9, 0.15, 4000) * 1e6
    enough = float(np.quantile(values, 0.75))
    chart = Chart(
        options, title=f"Holding {number(enough)} would be enough about 3 times in 4",
        subtitle="Each dot is 1 of 40 equally likely outcomes. Below, all of the simulations",
        source=SOURCE, reads="Forty stacked dots, above a histogram", rows=2, height=5.5,
        table=pl.DataFrame({"total": values[:5]}),
    )  # fmt: skip
    top, bottom = chart.panels
    under, over = outcome_dots(chart, top, values, split=enough)
    assert (under, over) == (30, 10)
    mark(chart, top, enough, f"75%: {number(enough)}")
    number_axis(top, "x")
    top.grid(False)
    counts, edges = np.histogram(values, 40)
    histogram(chart, bottom, edges, counts)
    number_axis(bottom, "x")
    number_axis(bottom, zero=True, ticks=3)
    return chart


@draws
def small_panels(options):
    chart = Chart(
        options, title="Fitted against actual, and shares above each amount", source=SOURCE,
        subtitle="Four panels: agreement, a log scale, before and after, and small histograms",
        reads="Four small panels", table=pl.DataFrame({"x": [1.0]}), rows=2, columns=2, height=6,
    )  # fmt: skip
    one, two, three, four = chart.panels
    x = np.linspace(0, 1, 9)
    diagonal(chart, one)
    line(chart, one, x, x**1.2, chart.palette.actual, marker="o")
    number_axis(one, "x", percent=True)
    number_axis(one, "y", percent=True)
    panel_title(one, "Calibration")
    amounts = np.geomspace(100, 1e6, 50)
    line(chart, two, amounts, (100 / amounts) ** 0.8, chart.palette.expected)
    log_axis(two, "x", 100, 1e6)
    log_axis(two, "y", 1e-4, 1.5, one_in=True)
    panel_title(two, "Share above")
    names = ["Diesel", "Regular"]
    y = row_positions(names)
    pairs(chart, three, y, [0.4, 0.6], [0.5, 0.5], chart.palette.series[:2])
    number_axis(three, "x", percent=True)
    name_rows(chart, three, y, names)
    key(chart, three, [("Training", dot_look(chart.palette.actual)),
                       ("Test", dot_look(chart.palette.expected, "D"))])  # fmt: skip
    rng = np.random.default_rng(5)
    for i in range(4):
        small_histogram(chart, four, (0, i - 0.3), (1, 0.7), rng.poisson(9, 24))
    bare(four)
    key(chart, four, [("Rows", area_look(chart.palette.actual))])
    return chart


SPECIMENS = {
    function.__name__: function
    for function in (
        bands_with_ranges, rows_with_ranges, lines_named_at_their_ends, heatmap_of_ratios,
        heatmap_of_amounts, map_of_places, waterfall_and_ranked_bars, outcomes_and_histogram,
        small_panels,
    )
}  # fmt: skip
