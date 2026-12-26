"""Web pages that open in any browser without the internet, drawn from the same figures."""

from __future__ import annotations

import datetime as dt
import html
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from modelling_toolkit.core.settings import announce

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart

_HERE = Path(__file__).parent
_NO_SCRIPT = (
    '<input type="checkbox" id="plain"><p class="plain">'
    '<label for="plain">Choose charts without scripts</label> '
    "Tick this if choosing a chart changes nothing, as in the file previews on some phones.</p>"
)
_FEWEST_ROWS = 5  # a band with fewer could reveal a person
_MOST_TABLE_ROWS = 500
_HINT = "for its numbers, or press Tab and then the arrow keys."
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
    path = _html_path(path)
    if not charts:
        raise ValueError("There are no charts to put on the page.")
    notes, several = notes or {}, len(charts) > 1
    choose = choose and several
    if choose:
        body = f'<div><div class="choose">{_picker(charts, notes, "chart")}</div></div>'
    else:
        sections = []
        for i, (name, chart) in enumerate(charts.items()):
            heading = f"<h2>{html.escape(name)}</h2>" if several else ""
            if note := notes.get(name):
                heading += f"<p>{html.escape(note)}</p>"
            sections.append(f"<section>{heading}{_figure(chart, f'c{i}')}{_table(chart)}</section>")
        body = f"<div>{''.join(sections)}</div>"
    hide = "" if several else ' class="unseen"'
    head = f"<header><h1{hide}>{html.escape(title)}</h1>"
    head += f"<p>{html.escape(intro)}</p></header>" if intro else "</header>"
    head += _NO_SCRIPT if choose else ""
    _write(path, title, f"<main{' class=wide' if choose else ''}>{head}{body}</main>",
           len(charts) if choose else 0)  # fmt: skip
    _warn_if_thin(path, charts.values())
    return path


@dataclass(frozen=True)
class Block:
    """A question in a report, and what answers it.

    charts: a name for each. If there are several, readers choose one at a time from a list.
    notes: a few words beside each name in that list.
    facts: a table with a name and a value in each row.
    points: a list of sentences.
    words: a sentence under the question.
    """

    question: str = ""
    charts: Mapping[str, Chart] = field(default_factory=dict)
    notes: Mapping[str, str] = field(default_factory=dict)
    facts: Mapping[str, str] = field(default_factory=dict)
    points: Sequence[str] = ()
    words: str = ""


def write_report(
    path: str | Path, parts: Mapping[str, Sequence[Block]], *, title: str, intro: str, foot: str
) -> Path:
    """Write headed parts, each with blocks of charts and words, to a single .html file.

    ``title`` and ``intro`` head the page, above links to each part. ``foot`` ends it.
    """
    path = _html_path(path)
    links, written, charts = [], [], []
    longest = max((len(block.charts) for blocks in parts.values() for block in blocks), default=0)
    for i, (name, blocks) in enumerate(parts.items()):
        links.append(f'<li><a href="#part-{i}">{html.escape(name)}</a></li>')
        inside = "".join(_block(block, f"p{i}b{j}") for j, block in enumerate(blocks))
        written.append(
            f'<article id="part-{i}" aria-labelledby="name-{i}">'
            f'<h2 id="name-{i}">{html.escape(name)}</h2>{inside}</article>'
        )
        charts += [chart for block in blocks for chart in block.charts.values()]
    body = (
        f"<header><h1>{html.escape(title)}</h1><p>{html.escape(intro)}</p>"
        f'<nav aria-label="Parts of this report"><ul>{"".join(links)}</ul></nav></header>'
        f"{_NO_SCRIPT if longest > 1 else ''}"
        f"{''.join(written)}<footer><p>{html.escape(foot)}</p></footer>"
    )
    _write(path, title, f'<main class="report">{body}</main>', longest)
    _warn_if_thin(path, charts)
    return path


def _block(block: Block, prefix: str) -> str:
    parts = [f"<h3>{html.escape(block.question)}</h3>"] if block.question else []
    if block.words:
        parts.append(f"<p>{html.escape(block.words)}</p>")
    if block.points:
        points = "".join(f"<li>{html.escape(point)}</li>" for point in block.points)
        parts.append(f"<ul>{points}</ul>")
    if block.facts:
        rows = (
            f'<tr><th scope="row">{html.escape(name)}</th><td>{html.escape(value)}</td></tr>'
            for name, value in block.facts.items()
        )
        parts.append(f'<table class="facts">{"".join(rows)}</table>')
    if len(block.charts) > 1:
        parts.append(
            f'<div class="choose">{_picker(block.charts, block.notes, prefix, False)}</div>'
        )
    else:
        parts += [
            f"{_figure(chart, prefix, False)}{_table(chart)}" for chart in block.charts.values()
        ]
    return f'<div class="block">{"".join(parts)}</div>'


def _picker(
    charts: Mapping[str, Chart], notes: Mapping[str, str], prefix: str, hint: bool = True
) -> str:
    """A list of names, or a menu on small screens, and the chart of the one that is chosen.

    Both need the script. The inputs and their labels take over when a reader asks for no scripts:
    the style sheet then does the choosing, by each one's place among the inputs.
    """
    sections, buttons, choices, inputs, names = [], [], [], [], []
    for i, (name, chart) in enumerate(charts.items()):
        place, note = f"{prefix}-{i}", html.escape(notes.get(name, ""))
        sections.append(
            f'<section id="{place}"{" hidden" if i else ""}>{_figure(chart, f"{prefix}c{i}", hint)}'
            f"{_table(chart)}</section>"
        )
        buttons.append(
            f'<button type="button" data-shows="{place}" aria-pressed="{"false" if i else "true"}">'
            f"{html.escape(name)}{f'<span>{note}</span>' if note else ''}</button>"
        )
        words = f"{html.escape(name)}: {note}" if note else html.escape(name)
        choices.append(f'<option value="{place}">{words}</option>')
        inputs.append(
            f'<input type="radio" name="{prefix}" id="{prefix}-pick-{i}" value="{place}"'
            f"{'' if i else ' checked'}>"
        )
        names.append(f'<label for="{prefix}-pick-{i}">{html.escape(name)}</label>')
    nav = f'<nav aria-label="Charts">{"".join(buttons)}</nav>'
    menu = (
        f'<label class="menu">Show <select autocomplete="off">{"".join(choices)}</select></label>'
    )
    plain = f'{"".join(inputs)}<div class="names">{"".join(names)}</div>'
    return f"{nav}{menu}{plain}<div>{''.join(sections)}</div>"


def _choosing(longest: int) -> str:
    """The rules that show the chosen chart without a script, for each place in a list."""
    rules = []
    for i in range(1, longest + 1):
        chosen = f"#plain:checked ~ * .choose > input:nth-of-type({i})"
        name = f".names > label:nth-of-type({i})"
        rules.append(
            f"{chosen}:checked ~ div > section:nth-of-type({i}) {{ display: block; }}\n"
            f"{chosen}:checked ~ {name} {{ background: #f3f5f8; border-color: #1a1a1a; }}\n"
            f"{chosen}:focus-visible ~ {name} {{ outline: 2px solid #1a1a1a; }}\n"
        )
    return "".join(rules)


def _html_path(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".html":
        raise ValueError(f"A page needs a name that ends with .html, not {path.name!r}.")
    return path


def _write(path: Path, title: str, body: str, longest: int = 0) -> None:
    """``longest`` is the number of names in the longest list on the page."""
    style = (_HERE / "page.css").read_text(encoding="utf-8")
    script = (_HERE / "page.js").read_text(encoding="utf-8")
    page = (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(title)}</title>\n"
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<style>\n{style}{_choosing(longest)}</style>\n<script>\n{script}</script>\n</head>\n"
        f'<body>\n{body}\n<div id="tip" hidden></div>\n</body>\n</html>\n'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8", newline="\n")


def _warn_if_thin(path: Path, charts: Iterable[Chart]) -> None:
    if thin := sum(_thin_rows(chart) for chart in charts):
        announce(
            f"note: {path.name} holds {thin} {'row' if thin == 1 else 'rows'} made from fewer than "
            f"{_FEWEST_ROWS} records, which could reveal a person. Check before you share it."
        )


def describe_svg(svg: str, title: str, alt: str) -> str:
    """Add the description that screen readers use."""
    words = f"<title>{html.escape(title)}</title><desc>{html.escape(alt)}</desc>"
    return re.sub(r"(<svg[^>]*)>", lambda m: f'{m[1]} role="img">{words}', svg, count=1)


def _figure(chart: Chart, prefix: str, with_hint: bool = True) -> str:
    """``with_hint`` says under the chart how to see its numbers."""
    narrow = chart._narrow()
    drawn = f'<div class="full">{_inline(chart, f"{prefix}f")}</div>'
    if narrow is None:
        drawn = drawn.replace('class="full"', 'class="only"')
    else:
        drawn += f'<div class="narrow">{_inline(narrow, f"{prefix}n")}</div>'
    hint = ""
    if chart.tips and with_hint:
        hint = f"Point at the chart {_HINT}"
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
    rows = "".join(
        "<tr>" + "".join(_cell(chart, value) for value in row) + "</tr>"
        for row in table.iter_rows()
    )
    cut = ""
    if table.height < chart.table.height:
        cut = f"<p>The first {table.height:,} of {chart.table.height:,} rows.</p>"
    return (
        f'<details><summary>Show the numbers</summary><div class="scroll" tabindex="0">'
        f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>{cut}</details>"
    )


def _cell(chart: Chart, value: Any) -> str:
    if isinstance(value, str):
        value = chart.name(value)  # it may be a feature, a model or a group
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
