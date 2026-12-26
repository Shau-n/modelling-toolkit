# Charts: design choices, and how to add one

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

## Adding a chart

1. **Write a function with `@draws`** in the plot file of its area, such as `reserving/plot.py`. Take `options`
   by name, and return a `Chart`.
2. **Add a method to the result.** Import the function inside the method, because matplotlib is slow to load.
3. **Add a picture to the tests**, in the area's own test file, such as `tests/test_reserving_charts.py`.
4. **Add a row to [the gallery](../charts.md#every-chart-by-question)**, which shows that picture. A test fails without it.

```python
# reserving/plot.py
@draws
def plot_growth(table: pl.DataFrame, *, options: Options) -> Chart:
    names = table["origin"].to_list()
    chart = Chart(
        options,
        title="Growth by origin year",
        subtitle="Actual ÷ expected growth. Bars are 95% ranges",
        source="Data: claims",
        reads=f"One dot with a range for each of {len(names)} origin years",
        table=table,
        height=options.rows_height(len(names)),
        groups=names,  # what highlight= can name
    )
    panel = chart.panels[0]
    y = row_positions(names)
    colours = [chart.colour(name, chart.palette.actual) for name in names]
    mark(chart, panel, 1)
    dots(chart, panel, table["ae"], y, colours, low=table["low"], high=table["high"], across=True)
    log_axis(panel, "x", *ratio_limits(table["ae"], table["low"], table["high"]), ratio=True)
    name_rows(chart, panel, y, names)
    for name, place, ratio in zip(names, y, table["ae"], strict=True):
        chart.tip(panel, ratio, place, [name, f"A/E {ratio:.2f}"])  # what web pages show
    return chart


# reserving/estimate.py, in the class
def plot_growth(self, **options: Unpack[ChartOptions]) -> Chart:
    """What it shows. ``options`` are those of every chart: see docs/charts.md."""
    from modelling_toolkit.reserving.plot import plot_growth

    return plot_growth(self._growth(), options=options)


# tests/test_reserving_charts.py
def test_growth_chart(request):
    check_image(growth().plot_growth(), "reserving_growth", request.config)


@pytest.mark.parametrize("size", ["page", "slide", "wide", "phone"])
def test_growth_chart_has_room(size):
    check_layout(growth().plot_growth(size=size))
```

`uv run pytest tests/test_reserving_charts.py --update-charts` saves the picture in `tests/images/`. Look at it
before you commit it. Start its name with the area, so that two areas never use the same one. Use a table that
is written out in the test where you can, so that a better model does not change the picture.

Only draw in `plot.py`, `plots.py` and `..._plots.py`. The cache ignores files with these names, so that a
change to a chart does not fit any model again. A calculation there could leave an old result in the cache.

### The parts

`tests/chart_specimens.py` uses every one, and `tests/images/` shows the results.

| File | What it has |
| --- | --- |
| `charts/marks.py` | Points and lines: `dots` (with ranges), `line`, `band`, `pairs` (with `pair_looks` for its key) |
| | Bars: `bars`, `beyond` (a value after each bar), `exposure_below`, `exposure_beside`, `histogram`, `small_histogram`, `steps` (a waterfall), `outcome_dots` |
| | Words and guides: `label_ends`, `callout`, `mark`, `shade`, `diagonal`, and `key` with `dot_look`, `line_look` and `area_look` |
| `charts/cells.py` | `colour_scale`, then `cells` (heatmaps and triangles) or `coloured_dots` (maps), and `colour_key` |
| `charts/axes.py` | Scales: `number_axis`, `log_axis`, `ratio_limits`, `time_axis`. Names: `band_positions` with `name_bands`, `row_positions` with `name_rows`. Also `panel_title` and `bare` |
| `charts/words.py` | `number`, `percent`, `signed`, `listed`, `shorten`, and `find_misses`, the rule for titles |
| `charts/html.py` | `write_page`, for several charts on one page, and `write_report`, for headed parts |

Anything else can be drawn with matplotlib on `chart.panels`. The house style already applies to it. If two
areas would need the same new part, add it to `charts/` in a small pull request of its own.

### What to check

- **The title rule.** A title may name a miss only if it is in `find_misses(...).clear`. Otherwise it says what
  the chart shows. Test it both ways. Every chart with several ranges says how many would miss by chance:
  use `by_chance`.
- **Ranges.** If the result has one, draw it, and print its level. If not, say so in the subtitle. Fade
  those that include "no difference", with `strong=`.
- **Names.** Pass what you print through `options.name(...)` or `chart.name(...)`, so that `labels=` works.
- **Order.** Join points only if they are in order. Pass `names=` to `line`, and it never joins "(missing)".
  Give groups one row each, and choose them with `options.rows_to_show`.
- **Colour.** Use `chart.palette`, never a colour code. Actual is always `actual`, and a model `expected`.
  Colour never works alone: add a label, a marker or a dash.
- **Zero.** Bars start there. So do rates over ordered bands. Ratios and dots in rows need not.
- **Height.** Allow for one line of title and two of subtitle. `Chart` grows by itself if they need more.
- **Phones.** Web pages draw the chart again at 4.2 inches. Stack panels if `options.is_narrow`.
- **Awkward data.** Look at 2, 12 and 60 groups, 40-letter names, missing values, one row, zero claims and
  negative amounts.
- **`table`.** It holds what is drawn. Call the count of records behind each row `rows`, so that web pages
  can warn when it is small.

## Why it is like this

- **Matplotlib draws everything, and web pages use its SVG** with about 130 lines of our own JavaScript. A
  chart then looks the same in every format, with no new package. A Plotly file that works offline is 4.6 MB.
  One of ours is about 130 KB, of which half is the version for phones.
- **Charts are drawn by functions that can run again,** which is what `@draws` remembers. It is how a phone
  gets a chart with readable text rather than a shrunken one.
- **Layout is finished on first use.** Names at line ends, labels under bands and words over a line can only be
  placed once the panels have a size. `before_layout` and `after_layout` hold those steps, so that nobody
  has to remember a last call.
- **Inter is included,** version 4.1 in two weights, with its licence (SIL Open Font License 1.1) beside it. It
  is registered under a name of its own, so another version on the computer is not used. Charts then match
  on Windows and Linux, which the image tests rely on. Letters it lacks come from DejaVu Sans, which matplotlib
  includes. Neither has Chinese, Japanese or Korean: set `chart_font` for those.
- **A `matplotlibrc` file cannot change a chart.** The style starts from matplotlib's own defaults. Without
  that, one container drew text differently from GitHub's machines, and every image test failed.
- **A slide is a page-sized chart saved larger.** Its text grows with everything else, and nothing needs a
  second set of text sizes.
- **Titles allow for how many ranges were looked at.** With 20 bands and no real misses, 64% of charts have a
  band outside its 95% range. The Šidák correction brings that down to 5%, which a test checks by
  simulation. A band outside its range that is not clear is still drawn at full strength.
- **Colours are checked in code** with the contrast that WCAG asks of graphics (3 to 1) and distances in OKLab
  as people with each kind of colour blindness see them (Machado and others, 2009). The four house colours
  pass for every pair.
- **Names never tilt.** They wrap, then some are left out, which is fine for ordered bands. Groups go in rows.
  The one exception is a heatmap of groups, where names stand upright if there is no room.
- **Image tests allow a small difference,** 1.5 out of 255 on average, because fonts are smoothed slightly
  differently from one system to another. One changed label is about 3.
- **There is no dark theme.** It would double the checking for little use in reports.
