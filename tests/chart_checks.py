"""Checks for charts, for every test file that draws one.

``check_layout(chart)`` fails if any words overlap or are cut off. ``check_image(chart, name)``
compares a chart with its approved picture in ``tests/images/``. To approve new pictures, run

    uv run pytest tests/test_charts.py --update-charts

then look at each one that changed before you commit it.
"""

import io
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from matplotlib import rc_context
from PIL import Image

IMAGES = Path(__file__).parent / "images"
DPI = 80
_TOLERANCE = 1.5  # root mean square difference, out of 255. One changed label is about 3
_SLACK = 1.0  # pixels by which the boxes around two texts may touch


def check_image(chart, name: str, config: pytest.Config) -> None:
    approved = IMAGES / f"{name}.png"
    out = io.BytesIO()
    chart.savefig(out, dpi=DPI, format="png")
    drawn = Image.open(out).convert("RGB")
    if config.getoption("--update-charts"):
        IMAGES.mkdir(exist_ok=True)
        if not approved.exists() or _difference(approved, drawn) > 0:
            drawn.save(approved, optimize=True)
        return
    assert approved.exists(), f"There is no picture of {name}. Run pytest with --update-charts."
    difference = _difference(approved, drawn)
    if difference > _TOLERANCE:
        failed = IMAGES / "failed" / f"{name}.png"
        failed.parent.mkdir(exist_ok=True)
        drawn.save(failed)
        pytest.fail(
            f"{name} has changed by {difference:.2f}. Compare {failed} with {approved}. If the "
            "change is meant, run pytest with --update-charts."
        )


def _difference(approved: Path, drawn: Image.Image) -> float:
    with Image.open(approved) as opened:  # Windows cannot replace a file that is still open
        if opened.size != drawn.size:
            return np.inf
        first, second = (np.asarray(im.convert("RGB"), dtype=float) for im in (opened, drawn))
    return float(np.sqrt(((first - second) ** 2).mean()))


def check_layout(chart) -> None:
    """No words overlap, and none reach past the edge of the figure."""
    figure = chart.figure
    with rc_context(chart._rules):
        figure.draw_without_rendering()
        boxes = [(text.get_text(), text.get_window_extent()) for text in _words(figure)]
    edge = figure.bbox
    for words, box in boxes:
        inside = (
            box.x0 >= -_SLACK and box.y0 >= -_SLACK
            and box.x1 <= edge.x1 + _SLACK and box.y1 <= edge.y1 + _SLACK
        )  # fmt: skip
        assert inside, f"{words!r} is cut off at the edge"
    for (one, first), (two, second) in combinations(boxes, 2):
        wide = min(first.x1, second.x1) - max(first.x0, second.x0)
        high = min(first.y1, second.y1) - max(first.y0, second.y0)
        assert wide <= _SLACK or high <= _SLACK, (
            f"{one!r} overlaps {two!r} by {wide:.1f} x {high:.1f}"
        )


def _words(figure) -> list:
    texts = [*figure.texts]
    for panel in figure.axes:
        texts += [*panel.texts, panel.xaxis.label, panel.yaxis.label]
        texts += [panel.title, panel._left_title, panel._right_title]
        if (legend := panel.get_legend()) is not None:
            texts += legend.get_texts()
        for axis, limits in ((panel.xaxis, panel.get_xlim()), (panel.yaxis, panel.get_ylim())):
            low, high = sorted(limits)
            reach = 1e-9 * (high - low)
            for tick in axis.get_major_ticks():
                if low - reach <= tick.get_loc() <= high + reach and tick.label1.get_visible():
                    texts.append(tick.label1)
    return [text for text in texts if text.get_visible() and text.get_text().strip()]
