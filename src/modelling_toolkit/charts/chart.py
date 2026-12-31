"""``Chart``: one figure with its words, its table, and every way to save or show it."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.layout_engine import ConstrainedLayoutEngine

from modelling_toolkit.charts.axes import clear_corner, fit_ticks
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import BODY, INK, MUTED, REST, SMALL, TITLE, palette, rules

if TYPE_CHECKING:
    import polars as pl
    from matplotlib.axes import Axes
    from matplotlib.text import Text

_FORMATS = (".png", ".svg", ".pdf", ".html")
_DPI, _NOTEBOOK_DPI = 300, 192  # print needs 300. A notebook shows 96, at twice the detail
_EDGE, _BELOW_TITLE = 0.12, 0.07  # inches
_LEADING = 1.1  # space between lines of text, as a multiple of the font's own
_ABOVE_PANELS = 0.1
_LEAST_ROOM = 1.2  # inches for the panels, below which nothing can be read


def draws(function: Callable[..., Chart]) -> Callable[..., Chart]:
    """Put this on every function that draws a chart.

    It checks ``options``, applies the house style while the function runs, and remembers how to
    draw the chart again at another size, which web pages use for phones.
    """

    @wraps(function)
    def draw(*args: Any, options: Any = None, **kwargs: Any) -> Chart:
        options = options if isinstance(options, Options) else Options.read(options or {})
        with rc_context(rules()):
            chart = function(*args, options=options, **kwargs)
        chart._again = partial(draw, *args, **kwargs)
        return chart

    return draw


@dataclass(frozen=True)
class Tip:
    """What to show for one place on a chart. The size is that of the area it answers to."""

    panel: Axes
    x: Any
    y: Any
    lines: tuple[str, ...]
    width: float | None
    height: float | None


class _Layout(ConstrainedLayoutEngine):
    """Matplotlib's layout, with panels in exactly the same place every time.

    Matplotlib adds numbers up in an order that varies, which changes the last digit of a place. An
    SVG names its parts after those digits, so the same chart could give different files.
    """

    def execute(self, fig: Figure) -> None:
        super().execute(fig)
        for panel in fig.axes:
            laid_out = panel.get_in_layout()
            place = panel.get_position(original=True).bounds
            panel.set_position([round(side, 9) for side in place], which="original")
            panel.set_in_layout(laid_out)  # set_position takes it out


class Chart:
    """A chart that shows itself in a notebook.

    * ``save(path)``: write a .png at 300 dpi, or .svg, .pdf or .html
    * ``table``: the numbers behind it
    * ``alt``: a description for people who cannot see it
    * ``figure``: the matplotlib figure, to change anything else
    """

    def __init__(
        self,
        options: Options,
        *,
        title: str,
        subtitle: str,
        source: str,
        reads: str,
        table: pl.DataFrame,
        height: float = 5,
        width: float = 0,
        rows: int = 1,
        columns: int = 1,
        heights: Sequence[float] | None = None,
        widths: Sequence[float] | None = None,
        share_x: bool | str = False,
        share_y: bool | str = False,
        groups: Sequence[Any] | None = None,
        zoom: bool = False,
    ) -> None:
        """Only functions with ``@draws`` make charts.

        Args:
            title: the finding, or what is shown if there is no clear one. See ``find_misses``.
            subtitle: the measure, the model, and what each range covers.
            source: the data, which goes at the foot.
            reads: the kind of chart and what is on it, for people who cannot see it, such as
                "Dots with ranges for 10 bands of driver age, above bars of exposure".
            table: the numbers drawn. Call the number of rows behind each one ``rows``, and web
                pages warn when it is small enough to reveal a person.
            height: in inches, unless ``size=`` fixes it. Allow for one line of title and two of
                subtitle. The chart grows by itself if they need more.
            width: the least that the chart can be read at. Only for graphs, which cannot reflow.
            rows, columns, heights, widths: the grid of panels. ``panels`` goes across, then down.
            share_x, share_y: as in matplotlib's ``subplots``.
            groups: what ``highlight=`` can name. Without it, the option is refused.
            zoom: let web pages zoom in. Only for maps and large graphs.
        """
        self.options = options
        self.palette = palette()
        self.table = table
        self.title: str = title if options.title is None else options.title
        self.subtitle: str = subtitle if options.subtitle is None else options.subtitle
        self.source = source
        self.zoom = zoom
        self.tips: list[Tip] = []
        self._reads = reads
        self._rules = rules()
        self._again: Callable[..., Chart] | None = None
        self._touched = self._arranged = False
        self._first: list[Callable[[], None]] = []
        self._last: list[Callable[[], None]] = []
        self._lit = self._find_highlighted(groups)

        self._outgrown = options.fixed_height is None and width > options.width
        size = (width if self._outgrown else options.width, options.fixed_height or height)
        self._figure = Figure(figsize=size, layout=_Layout())
        FigureCanvasAgg(self._figure)
        grid = self._figure.subplots(
            rows, columns, squeeze=False, height_ratios=heights, width_ratios=widths,
            sharex=share_x, sharey=share_y,
        )  # fmt: skip
        self.panels: list[Axes] = list(grid.ravel())
        self._write_words()

    # --- What people use ---

    @property
    def alt(self) -> str:
        """A description for people who cannot see the chart."""
        parts = [self.title, self._reads, self.subtitle, self.source]
        return " ".join(part if part[-1] in ".?!" else f"{part}." for part in parts if part)

    @property
    def figure(self) -> Figure:
        """The matplotlib figure, to change anything that has no option."""
        self._arrange()
        self._touched = True
        return self._figure

    def save(self, path: str | Path, *, dpi: float = _DPI) -> Path:
        """Write the chart, in the format that the name ends with.

        ``.png`` suits reports and slides. ``.svg`` and ``.pdf`` stay sharp at any size. ``.html``
        opens in any browser without the internet, and shows the numbers behind each point.
        """
        path = Path(path)
        ending = path.suffix.lower()
        if ending not in _FORMATS:
            raise ValueError(f"Charts save as {', '.join(_FORMATS)}, not {path.name!r}.")
        if ending == ".html":
            from modelling_toolkit.charts.html import write_page

            return write_page(path, {self.title or "Chart": self}, title=self.title or "Chart")
        path.parent.mkdir(parents=True, exist_ok=True)
        if ending == ".png":
            path.write_bytes(self._png(dpi))
        elif ending == ".svg":
            path.write_text(self.svg(), encoding="utf-8", newline="\n")
        else:
            words = {"Title": self.title, "Subject": self.alt, "CreationDate": None}
            self._write(path, format="pdf", metadata=words)
        return path

    def savefig(self, target: Any, **settings: Any) -> None:
        """Like matplotlib's, at 300 dpi unless you say otherwise."""
        if isinstance(target, str | Path) and set(settings) <= {"dpi"}:
            if Path(target).suffix.lower() in _FORMATS:
                self.save(target, **settings)
                return
            if not Path(target).suffix:  # matplotlib would add .png
                self.save(f"{target}.png", **settings)
                return
        self._write(target, **{"dpi": _DPI, **settings})

    def svg(self) -> str:
        """The chart as SVG, with its description inside."""
        from modelling_toolkit.charts.html import describe_svg

        out = io.StringIO()
        self._write(out, format="svg", metadata={"Date": None, "Creator": None})
        return describe_svg(out.getvalue(), self.title, self.alt)

    def __repr__(self) -> str:
        return f"<Chart: {self.title or self._reads}. Use .save(path) to write it to a file.>"

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None):
        image = base64.b64encode(self._png(_NOTEBOOK_DPI)).decode()
        width, height = (round(96 * side) for side in self._figure.get_size_inches())
        look = {"width": width, "height": height, "alt": self.alt}
        return {"image/png": image, "text/plain": repr(self)}, {"image/png": look}

    # --- What functions that draw use ---

    def name(self, column: Any) -> str:
        """The readable name of a column, model, method or group."""
        return self.options.name(column)

    def is_lit(self, name: Any) -> bool:
        """Whether a group keeps its colour. All do unless ``highlight=`` names some."""
        return self._lit is None or str(name) in self._lit

    def colour(self, name: Any, colour: str) -> str:
        """``colour``, or grey if ``highlight=`` names other groups."""
        return colour if self.is_lit(name) else REST

    def tip(
        self,
        panel: Axes,
        x: Any,
        y: Any,
        lines: Sequence[str],
        *,
        width: float | None = None,
        height: float | None = None,
    ) -> None:
        """Say what web pages show at a point, given in the panel's units. The first line is bold.

        Points answer to the nearest pointer. Bars and cells answer over their ``width`` and
        ``height``, which are centred on the point.
        """
        self.tips.append(Tip(panel, x, y, tuple(map(str, lines)), width, height))

    def before_layout(self, step: Callable[[], None]) -> None:
        """Run a step once the panels have a size, before the final layout. For ``axes.py``."""
        self._first.append(step)

    def after_layout(self, step: Callable[[], None]) -> None:
        """Run a step once every panel is in its final place. For ``marks.py``."""
        self._last.append(step)

    def text_width(self, text: str, size: float = BODY, weight: str = "normal") -> float:
        """How wide a line of text will be, in inches."""
        font = FontProperties(family=self._rules["font.family"], size=size, weight=weight)
        renderer = self._figure.canvas.get_renderer()
        return renderer.get_text_width_height_descent(text, font, False)[0] / self._figure.dpi

    def wrap(self, text: str, width: float, size: float = BODY, weight: str = "normal") -> str:
        """Break text into lines no wider than ``width``, in inches."""
        lines = [""]
        for word in text.split():
            longer = f"{lines[-1]} {word}".strip()
            if self.text_width(longer, size, weight) <= width:
                lines[-1] = longer
                continue
            while self.text_width(word, size, weight) > width and len(word) > 1:
                cut = len(word) - 1  # one word that is wider than the chart
                while cut > 1 and self.text_width(word[:cut], size, weight) > width:
                    cut -= 1
                lines.append(word[:cut])
                word = word[cut:]
            lines.append(word)
        return "\n".join(line for line in lines if line)

    # --- Inside ---

    def _find_highlighted(self, groups: Sequence[Any] | None) -> set[str] | None:
        wanted = self.options.highlight
        if not wanted:
            return None
        if groups is None:
            raise ValueError("highlight= does nothing on this chart. It has no groups to choose.")
        known = {str(group): str(group) for group in groups}
        known |= {self.options.name(group): str(group) for group in groups}
        if missing := [name for name in wanted if name not in known]:
            some = ", ".join(list(dict.fromkeys(known.values()))[:12])
            raise ValueError(f"highlight= found no {', '.join(missing)}. Choose from {some}.")
        return {known[name] for name in wanted}

    def _write_words(self) -> None:
        width, height = self._figure.get_size_inches()
        room = width - 2 * _EDGE
        above, extra = [], 0.0
        for text, size, weight, colour, usual in (
            (self.title, TITLE, "semibold", INK, 1),
            (self.subtitle, BODY, "normal", MUTED, 2),
        ):
            if text:
                wrapped = self.wrap(text, room, size, weight)
                written = self._figure.text(
                    _EDGE / width, 1, wrapped, fontsize=size, fontweight=weight, color=colour,
                    va="top", linespacing=_LEADING,
                )  # fmt: skip
                tall = self._text_height(written)
                written.set_text("\n".join(wrapped.split("\n")[:usual]))
                extra += tall - self._text_height(written)
                written.set_text(wrapped)
                above.append((written, tall))
        source = self.wrap(self.source, room, SMALL)
        if self.options.fixed_height is None:
            height += extra
            lines = SMALL / 72 * _LEADING * 1.25 * len(source.split("\n")) if source else 0
            words = sum(tall + _BELOW_TITLE for _, tall in above) + lines + _BELOW_TITLE
            height = max(height, 2 * _EDGE + _ABOVE_PANELS + words + _LEAST_ROOM)
            self._figure.set_size_inches(width, height)
        top = _EDGE
        for written, tall in above:
            written.set_y(1 - top / height)
            top += tall + _BELOW_TITLE
        foot = _EDGE
        if self.source:
            written = self._figure.text(
                _EDGE / width, foot / height, source, fontsize=SMALL, color=MUTED, va="bottom",
                linespacing=_LEADING,
            )  # fmt: skip
            foot += self._text_height(written) + _BELOW_TITLE
        top += _ABOVE_PANELS
        if height - top - foot < _LEAST_ROOM:
            raise ValueError(
                f"A chart {height:g} inches high has no room under its words. Make it taller with "
                'size=, or remove words with subtitle="".'
            )
        inner = (_EDGE / 2 / width, foot / height, 1 - _EDGE / width, 1 - (top + foot) / height)
        self._figure.get_layout_engine().set(rect=inner, h_pad=0.07)

    def _text_height(self, written: Text) -> float:
        return written.get_window_extent().height / self._figure.dpi

    def _arrange(self) -> None:
        if self._arranged:
            return
        self._arranged = True
        for step in (fit_ticks, clear_corner):
            self._first += [partial(step, self, panel) for panel in self.panels]
        with rc_context(self._rules):
            for steps in (self._first, self._last):
                if steps:
                    self._figure.draw_without_rendering()
                    for step in steps:
                        step()
                    steps.clear()

    def _write(self, target: Any, **settings: Any) -> None:
        self._arrange()
        with rc_context(self._rules):
            self._figure.savefig(target, **settings)

    def _png(self, dpi: float) -> bytes:
        out = io.BytesIO()
        self._write(
            out, format="png", dpi=dpi * self.options.enlarged, pil_kwargs={"dpi": (dpi, dpi)},
            metadata={"Title": self.title, "Description": self.alt, "Software": None},
        )  # fmt: skip
        return out.getvalue()

    def _narrow(self) -> Chart | None:
        """The same chart for a phone, or None if it was changed by hand or cannot be narrower."""
        if self._again is None or self._touched or self._outgrown or self.options.is_narrow:
            return None
        return self._again(options=replace(self.options, size="phone"))

    def _placed_tips(self) -> list[tuple[Tip, np.ndarray]]:
        """Each tip with its left, top, right and bottom, as shares of the figure."""
        placed = []
        size = self._figure.bbox.size
        for tip in self.tips:
            x, y = float(tip.panel.convert_xunits(tip.x)), float(tip.panel.convert_yunits(tip.y))
            wide, high = (tip.width or 0) / 2, (tip.height or 0) / 2
            corners = tip.panel.transData.transform([(x - wide, y - high), (x + wide, y + high)])
            corners = corners / size
            if np.isfinite(corners).all():
                (left, right), (bottom, top) = np.sort(corners[:, 0]), np.sort(corners[:, 1])
                placed.append((tip, np.array([left, 1 - top, right, 1 - bottom])))
        return placed
