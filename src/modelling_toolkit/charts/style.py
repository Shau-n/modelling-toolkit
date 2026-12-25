"""The house style: colours, fonts and matplotlib settings."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import font_manager, get_data_path, rcParamsDefault
from matplotlib.colors import LinearSegmentedColormap, is_color_like, to_hex, to_rgb

from modelling_toolkit.core.settings import settings

# Dark enough for text, then lines, and pale enough to sit behind the data.
INK, MUTED, RULE, GRID, REST = "#1a1a1a", "#595959", "#8c8c8c", "#e6e6e6", "#b4bac2"
_NEUTRAL = "#f2f2f2"
TITLE, BODY, SMALL = 13, 9.5, 8.5  # text sizes, in points
LINE, RANGE, DOT = 2.2, 2.4, 7.5  # line widths and the size of a dot, in points
FAINT = 0.38  # ranges that include "no difference"

_FONTS = Path(__file__).parent / "fonts"
_LEAST_CONTRAST = 3.0  # against white, as WCAG asks of graphics
_LEAST_APART, _LEAST_APART_COLOUR_BLIND = 15, 8  # distances in OKLab, times 100


@dataclass(frozen=True)
class Palette:
    """What each colour means. It is the same on every chart.

    ``series`` holds the same first four, in the order to use them for methods or models.
    """

    actual: str = "#1f6fd0"
    expected: str = "#dd5a1c"
    second: str = "#00a07d"  # a second model
    fourth: str = "#a8326f"
    exposure: str = "#cfd4da"

    @property
    def series(self) -> tuple[str, str, str, str]:
        return self.actual, self.expected, self.second, self.fourth

    @property
    def amounts(self) -> LinearSegmentedColormap:
        """From pale to dark, for amounts, and for old to recent."""
        base = np.array(to_rgb(self.actual))
        ends = [1 - (1 - base) * 0.18, base, base * 0.42]
        return LinearSegmentedColormap.from_list("amounts", ends)

    @property
    def differences(self) -> LinearSegmentedColormap:
        """Below, through grey for no difference, to above."""
        ends = [self.actual, _NEUTRAL, self.expected]
        return LinearSegmentedColormap.from_list("differences", ends)

    def shades(self, count: int) -> list[str]:
        """One hue from pale to dark, for lines that go from old to recent."""
        return [to_hex(shade) for shade in self.amounts(np.linspace(0.25, 1, max(count, 1)))]


def palette() -> Palette:
    """The colours in use: the house's, with any from ``settings.chart_colours``."""
    given = settings.chart_colours
    names = list(Palette.__dataclass_fields__)
    if not isinstance(given, dict):
        if isinstance(given, str) or len(given) > len(names):
            raise ValueError(f"chart_colours takes up to {len(names)} colours, in a list.")
        given = dict(zip(names, given, strict=False))
    return _checked_palette(tuple(given.items()))


@lru_cache
def _checked_palette(given: tuple[tuple[str, Any], ...]) -> Palette:
    names = list(Palette.__dataclass_fields__)
    for name, colour in given:
        if name not in names:
            raise ValueError(f"chart_colours has no {name!r}. Use {', '.join(names)}.")
        if not is_color_like(colour):
            raise ValueError(f"chart_colours: {colour!r} is not a colour. Try one like '#1f6fd0'.")
    chosen = replace(Palette(), **{name: to_hex(colour) for name, colour in given})
    if problems := colour_problems(chosen):
        # The cache means that each set of colours is only complained about once.
        warnings.warn("chart_colours: " + " ".join(problems), stacklevel=2)
    return chosen


def colour_problems(colours: Palette) -> list[str]:
    """What would make these colours hard to see or to tell apart, in words."""
    problems = []
    names = ("actual", "expected", "second", "fourth")
    for name, colour in zip(names, colours.series, strict=True):
        contrast = 1.05 / (_luminance(colour) + 0.05)
        if contrast < _LEAST_CONTRAST:
            problems.append(
                f"{name} ({colour}) is pale on white, with a contrast of {contrast:.1f} to 1. "
                f"Aim for {_LEAST_CONTRAST:.0f}."
            )
    for (one, first), (two, second) in combinations(zip(names, colours.series, strict=True), 2):
        if _apart(first, second) < _LEAST_APART:
            problems.append(f"{one} and {two} look alike.")
        elif min(_apart(first, second, m) for m in _BLINDNESS) < _LEAST_APART_COLOUR_BLIND:
            problems.append(f"{one} and {two} look alike to some colour-blind readers.")
    return problems


def _linear(colour: Any) -> np.ndarray:
    rgb = np.array(to_rgb(colour))
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _luminance(colour: Any) -> float:
    return float(_linear(colour) @ (0.2126, 0.7152, 0.0722))


# How full protanopia, deuteranopia and tritanopia change linear RGB (Machado and others, 2009).
_BLINDNESS = np.array([
    [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
     [-0.003882, -0.048116, 1.051998]],
    [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
     [-0.011820, 0.042940, 0.968881]],
    [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
     [0.004733, 0.691367, 0.303900]],
])  # fmt: skip
_TO_CONES = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                      [0.2119034982, 0.6806995451, 0.1073969566],
                      [0.0883024619, 0.2817188376, 0.6299787005]])  # fmt: skip
_TO_OKLAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                      [1.9779984951, -2.4285922050, 0.4505937099],
                      [0.0259040371, 0.7827717662, -0.8086757660]])  # fmt: skip


def _apart(one: Any, two: Any, seen_as: np.ndarray | None = None) -> float:
    places = []
    for colour in (one, two):
        linear = _linear(colour) if seen_as is None else np.clip(seen_as @ _linear(colour), 0, 1)
        places.append(_TO_OKLAB @ np.cbrt(_TO_CONES @ linear))
    return 100 * float(np.linalg.norm(places[0] - places[1]))


def text_on(colour: Any) -> str:
    """White or ink, whichever is easier to read on a colour."""
    brightness = _luminance(colour)
    on_ink = (brightness + 0.05) / (_luminance(INK) + 0.05)
    return "white" if 1.05 / (brightness + 0.05) > on_ink else INK


def rules() -> dict[str, Any]:
    """The matplotlib settings to draw and save with. They are never left changed.

    They start from matplotlib's own defaults, so that a ``matplotlibrc`` file on the computer, or
    settings made in a notebook, cannot change how a chart looks.
    """
    return _defaults() | {
        "font.family": _families(settings.chart_font),
        "font.size": BODY,
        "text.color": INK,
        "text.hinting": "no_hinting",  # keeps the same widths at every size
        "text.parse_math": False,  # a column called "Cost ($)" is not an equation
        "axes.labelcolor": MUTED,
        "axes.labelsize": BODY,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.8,
        "axes.ymargin": 0.08,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.formatter.useoffset": False,
        "axes.unicode_minus": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": BODY,
        "ytick.labelsize": BODY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "lines.linewidth": LINE,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "hatch.color": RULE,
        "hatch.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "path",  # looks the same without the font
        "svg.hashsalt": "modelling-toolkit",  # the same chart gives the same file
        "pdf.fonttype": 42,  # keeps text that can be searched and copied
    }


@lru_cache
def _defaults() -> dict[str, Any]:
    kept = ("backend", "interactive", "toolbar", "datapath")  # how windows open, not how they look
    return {name: value for name, value in rcParamsDefault.items() if not name.startswith(kept)}


@lru_cache
def _families(chosen: str | None) -> list[str]:
    """The font to use, then others for any letters that it lacks."""
    supplied = Path(get_data_path()) / "fonts" / "ttf"  # matplotlib's own, with more alphabets
    families = [
        _family("Inter", _FONTS / "Inter-Regular.ttf", _FONTS / "Inter-SemiBold.ttf"),
        _family("DejaVu", supplied / "DejaVuSans.ttf", supplied / "DejaVuSans-Bold.ttf"),
    ]
    if chosen is None:
        return families
    if Path(chosen).suffix.lower() in (".ttf", ".otf"):
        if not Path(chosen).is_file():
            raise ValueError(f"chart_font: there is no file {chosen}.")
        return [_family(Path(chosen).stem, chosen, chosen), *families]
    found = [font for font in font_manager.fontManager.ttflist
             if font.name.lower() == chosen.lower() and font.style == "normal"]  # fmt: skip
    if not found:
        warnings.warn(
            f"chart_font: {chosen!r} is not installed, so charts use Inter. You can also give the "
            "path of a .ttf or .otf file.", stacklevel=2,
        )  # fmt: skip
        return families
    found.sort(key=lambda font: font.stretch != "normal")
    regular = min(found, key=lambda font: abs(_weight(font) - 400))
    strong = min(found, key=lambda font: (_weight(font) < 600, abs(_weight(font) - 600)))
    return [_family(chosen, regular.fname, strong.fname), *families]


def _weight(font: font_manager.FontEntry) -> int:
    names = font_manager.weight_dict
    return font.weight if isinstance(font.weight, int) else names.get(font.weight, 400)


def _family(name: str, regular: Path | str, semibold: Path | str) -> str:
    """Give two font files a family name of their own, and return it.

    Then another version of Inter on the computer is never used by mistake, and matplotlib does not
    complain about fonts that have no semibold.
    """
    name = f"{name} for modelling-toolkit"
    fonts = font_manager.fontManager.ttflist
    for file, weight in ((regular, 400), (semibold, 600)):
        before = len(fonts)
        font_manager.fontManager.addfont(file)
        entry = replace(fonts[before], name=name, weight=weight, style="normal", stretch="normal")
        del fonts[before:]
        fonts.append(entry)
    return name
