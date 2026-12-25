# Charts

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Every result draws itself with `plot()` or a method that starts with `plot_`:

```python
chart = build.results.plot_ae("DrivAge")
chart  # shows itself in a notebook or a VS Code cell
chart.save("age.png")  # 300 dpi. Also .svg, .pdf and .html
```

| To get | Use |
| --- | --- |
| The numbers behind the chart | `chart.table` |
| A description for people who cannot see it | `chart.alt`, which is also saved inside the file |
| The matplotlib figure, to change anything else | `chart.figure` |

## Options

These work on every chart.

| Option | What it does |
| --- | --- |
| `title=`, `subtitle=` | Replace the words. `""` removes them |
| `highlight=` | Keeps the bands, groups, years or methods you name in colour, and turns the rest grey |
| `size=` | `"page"` (the default), `"slide"`, `"wide"`, or a width and height in inches |
| `labels=` | Readable names, such as `{"DrivAge": "Driver age"}` |

```python
build.results.plot_ae("VehBrand", highlight="B10", size="slide", labels={"VehBrand": "Brand"})
```

A few charts have nothing to highlight, and say so.

To set colours, names and a font for every chart in a project:

```python
from modelling_toolkit import settings

settings.chart_colours = ["#1b4f9c", "#d1601f"]  # actual, then expected
settings.chart_labels = {"DrivAge": "Driver age", "ClaimNb": "Claims"}
settings.chart_font = "Arial"  # or the path of a .ttf or .otf file
```

You are warned if your colours are too pale, or hard to tell apart for some colour-blind readers. The
order is actual, expected, second model, fourth series and exposure. To set only some of them, use names:
`{"exposure": "#dddddd"}`.

## Which format to use

- **`.png`** for reports, slides and email.
- **`.svg` or `.pdf`** for print, or to edit the chart in another program.
- **`.html`** to look around. It is one file that opens without the internet. Point at the chart, or use
  the Tab and arrow keys, to see the numbers. The table is underneath, and there is a second version
  for phones, unless you changed the chart through `chart.figure`.

**Check an `.html` file before you share it.** It holds the numbers in `chart.table`, and a band made from
one policy could reveal that policy. You are told if any band has fewer than 5 rows.

To put several charts on one page, with a list to choose from:

```python
from modelling_toolkit.charts.html import write_page

factors = ["DrivAge", "VehBrand", "Region"]
charts = {name: build.results.plot_ae(name) for name in factors}
write_page("factors.html", charts, title="Actual vs expected by factor", choose=True)
```

How charts are designed, and how to add one, is in [design/charts.md](design/charts.md).
