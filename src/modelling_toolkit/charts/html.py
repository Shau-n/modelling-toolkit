"""Web pages that open in any browser without the internet, drawn from the same figures."""

from __future__ import annotations

import datetime as dt
import html
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from modelling_toolkit.core.settings import announce

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart

_HERE = Path(__file__).parent
_FEWEST_ROWS = 5  # a band with fewer could reveal a person
_MOST_TABLE_ROWS = 500
_REACH = 9  # points from the middle of a dot to the edge of the area that shows its tip


def write_page(
    path: str | Path,
    charts: Mapping[str, Chart],
    *,
    title: str,
    intro: str = "",
    notes: Mapping[str, str] | None = None,
    choose: bool = False,
) -> Path:
    """Write one or more charts to a single .html file.

    Args:
        charts: a name for each chart. Names show if there is more than one.
        title: names the browser tab, and heads the page if there is more than one chart.
        intro: a sentence or two under the title.
        notes: a few words about each chart, by name.
        choose: show one chart at a time, picked from a list, instead of all of them.
    """
    path = Path(path)
    if path.suffix.lower() != ".html":
        raise ValueError(f"A page needs a name that ends with .html, not {path.name!r}.")
    if not charts:
        raise ValueError("There are no charts to put on the page.")
    notes, several = notes or {}, len(charts) > 1
    choose = choose and several
    sections, buttons = [], []
    for i, (name, chart) in enumerate(charts.items()):
        shown, note = html.escape(name), html.escape(notes.get(name, ""))
        heading = f"<h2>{shown}</h2>" if several and not choose else ""
        if note and not choose:
            heading += f"<p>{note}</p>"
        hidden = " hidden" if choose and i else ""
        sections.append(
            f'<section id="chart-{i}"{hidden}>{heading}{_figure(chart, f"c{i}")}'
            f"{_table(chart)}</section>"
        )
        pressed = "false" if i else "true"
        buttons.append(
            f'<button type="button" data-shows="chart-{i}" aria-pressed="{pressed}">{shown}'
            f"{f'<span>{note}</span>' if note else ''}</button>"
        )
    hide = "" if several else ' class="unseen"'
    head = f"<header><h1{hide}>{html.escape(title)}</h1>"
    head += f"<p>{html.escape(intro)}</p></header>" if intro else "</header>"
    nav = f'<nav aria-label="Charts">{"".join(buttons)}</nav>' if choose else ""
    style = (_HERE / "page.css").read_text(encoding="utf-8")
    script = (_HERE / "page.js").read_text(encoding="utf-8")
    page = (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(title)}</title>\n"
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<style>\n{style}</style>\n</head>\n<body>\n"
        f"<main{' class=choose' if choose else ''}>{head}{nav}<div>{''.join(sections)}</div>"
        f'</main>\n<div id="tip" hidden></div>\n<script>\n{script}</script>\n</body>\n</html>\n'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8", newline="\n")
    if thin := sum(_thin_rows(chart) for chart in charts.values()):
        announce(
            f"note: {path.name} holds {thin} {'row' if thin == 1 else 'rows'} made from fewer than "
            f"{_FEWEST_ROWS} records, which could reveal a person. Check before you share it."
        )
    return path


def describe_svg(svg: str, title: str, alt: str) -> str:
    """Add the description that screen readers use."""
    words = f"<title>{html.escape(title)}</title><desc>{html.escape(alt)}</desc>"
    return re.sub(r"(<svg[^>]*)>", lambda m: f'{m[1]} role="img">{words}', svg, count=1)


def _figure(chart: Chart, prefix: str) -> str:
    narrow = chart._narrow()
    drawn = f'<div class="full">{_inline(chart, f"{prefix}f")}</div>'
    if narrow is None:
        drawn = drawn.replace('class="full"', 'class="only"')
    else:
        drawn += f'<div class="narrow">{_inline(narrow, f"{prefix}n")}</div>'
    hint = ""
    if chart.tips:
        hint = "Point at the chart for its numbers, or press Tab and then the arrow keys."
    if chart.zoom:
        hint += " Drag to move."
        drawn = (
            '<div class="zoom"><button type="button" data-zoom="0.7">Zoom in</button>'
            '<button type="button" data-zoom="1.43">Zoom out</button>'
            f'<button type="button" data-zoom="0">Reset</button></div>{drawn}'
        )
    caption = f"<figcaption>{hint.strip()}</figcaption>" if hint else ""
    zoom = " data-zooms" if chart.zoom else ""
    return (
        f'<figure role="group" aria-label="{html.escape(chart.alt)}"{zoom}>'
        f"{drawn}{caption}</figure>"
    )


def _inline(chart: Chart, prefix: str) -> str:
    """The SVG made smaller, with names that are unique on the page and an area for each tip."""
    svg = chart.svg()
    svg = svg[svg.index("<svg") :]
    svg = re.sub(r"<!--.*?-->|<metadata>.*?</metadata>|<title>.*?</title>|<desc>.*?</desc>", "",
                 svg, flags=re.S)  # fmt: skip
    svg = re.sub(r'\b(id="|href="#|url\(#)', rf"\g<1>{prefix}-", svg)
    svg = re.sub(r' d="[^"]*"', lambda m: re.sub(r"\d+\.\d{3,}", _two_places, m[0]), svg)
    svg = re.sub(r"\s*\n\s*", " ", svg)
    svg = re.sub(r'(<svg[^>]*?) (?:height|width)="[\d.]+pt"', r"\1", svg, count=1)
    svg = re.sub(r'(<svg[^>]*?) (?:height|width)="[\d.]+pt"', r"\1", svg, count=1)
    if not chart.tips:
        return svg.replace(' role="img"', ' aria-hidden="true"', 1)
    svg = svg.replace(' role="img"', "", 1)
    width, height = (72 * side for side in chart._figure.get_size_inches())
    areas = []
    for i, (tip, (left, top, right, bottom)) in enumerate(chart._placed_tips()):
        x, y = (left + right) / 2 * width, (top + bottom) / 2 * height
        look = f'aria-label="{html.escape(chr(10).join(tip.lines))}" tabindex="{-1 if i else 0}"'
        look = look.replace("\n", "&#10;")
        if tip.width is None and tip.height is None:
            areas.append(f'<circle {look} role="img" cx="{x:.1f}" cy="{y:.1f}" r="{_REACH}"/>')
        else:
            # One side may be left out, for an area as thin as a line that is still easy to hit.
            wide, high = max((right - left) * width, 4), max((bottom - top) * height, 4)
            areas.append(
                f'<rect {look} role="img" x="{x - wide / 2:.1f}" y="{y - high / 2:.1f}" '
                f'width="{wide:.1f}" height="{high:.1f}"/>'
            )
    return svg.replace("</svg>", f'<g class="tips">{"".join(areas)}</g></svg>')


def _two_places(found: re.Match) -> str:
    return f"{float(found[0]):.2f}".rstrip("0").rstrip(".")


def _table(chart: Chart) -> str:
    table = chart.table.head(_MOST_TABLE_ROWS)
    head = "".join(f'<th scope="col">{html.escape(chart.name(n))}</th>' for n in table.columns)
    rows = "".join("<tr>" + "".join(map(_cell, row)) + "</tr>" for row in table.iter_rows())
    cut = ""
    if table.height < chart.table.height:
        cut = f"<p>The first {table.height:,} of {chart.table.height:,} rows.</p>"
    return (
        f'<details><summary>Show the numbers</summary><div class="scroll" tabindex="0">'
        f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>{cut}</details>"
    )


def _cell(value: Any) -> str:
    side = "" if isinstance(value, int | float) else ' class="words"'
    return f"<td{side}>{html.escape(_written(value))}</td>"


def _written(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool | str):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
    if isinstance(value, dt.datetime):
        return value.isoformat(" ", "minutes")
    return ", ".join(map(_written, value)) if isinstance(value, list) else str(value)


def _thin_rows(chart: Chart) -> int:
    if "rows" not in chart.table.columns:
        return 0
    return chart.table.filter(pl.col("rows").is_between(1, _FEWEST_ROWS - 1)).height
