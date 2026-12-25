"""The options that every chart takes. This file does not load matplotlib."""

from __future__ import annotations

import difflib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from modelling_toolkit.core.settings import settings

# Width, and the height if it is fixed, in inches. Other heights suit what is drawn. A slide is
# saved half as large again, so its text can be read from the back of a room.
_SIZES: dict[str, tuple[float, float | None]] = {
    "page": (8, None),
    "wide": (12, None),
    "slide": (8, 4.5),
    "phone": (4.2, None),  # drawn for the narrow version of a web page
}
_ENLARGED = {"slide": 1.5}
_NARROW = 5.5
_SMALLEST, _LARGEST = 2, 60
_ROW, _AROUND_ROWS = 0.3, 1.9  # inches for each row of a chart of rows, and for all else


class ChartOptions(TypedDict, total=False):
    """Options for any chart.

    title, subtitle: replace the words. ``""`` removes them.
    highlight: the bands, groups, years or methods to keep in colour. The rest turn grey.
    size: "page", "slide", "wide", or a width and height in inches.
    labels: readable names, such as ``{"DrivAge": "Driver age"}``.
    """

    title: str
    subtitle: str
    highlight: Any
    size: Literal["page", "slide", "wide"] | tuple[float, float]
    labels: Mapping[str, str]


@dataclass(frozen=True)
class Options:
    """``ChartOptions`` after checking, with the project's own labels added."""

    title: str | None = None
    subtitle: str | None = None
    highlight: tuple[str, ...] = ()
    size: str | tuple[float, float] = "page"
    labels: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def read(cls, given: Mapping[str, Any]) -> Options:
        known = list(ChartOptions.__annotations__)
        for name in given:
            if name not in known:
                close = difflib.get_close_matches(name, known, 1)
                hint = f" Did you mean {close[0]!r}?" if close else ""
                raise TypeError(f"Charts have no option {name!r}.{hint} Use {', '.join(known)}.")
        chosen = {name: value for name, value in given.items() if value is not None}
        highlight = chosen.pop("highlight", ())
        if isinstance(highlight, str) or not isinstance(highlight, Collection):
            highlight = (highlight,)
        labels = {**settings.chart_labels, **chosen.pop("labels", {})}
        size = _check_size(chosen.pop("size", "page"))
        return cls(highlight=tuple(map(str, highlight)), size=size, labels=labels, **chosen)

    def name(self, column: Any) -> str:
        """The readable name of a column, model, method or group."""
        return self.labels.get(str(column), str(column))

    @property
    def width(self) -> float:
        """In inches."""
        return _SIZES[self.size][0] if isinstance(self.size, str) else self.size[0]

    @property
    def fixed_height(self) -> float | None:
        """In inches, or None if the chart can choose its own."""
        return _SIZES[self.size][1] if isinstance(self.size, str) else self.size[1]

    @property
    def is_narrow(self) -> bool:
        """Whether to stack panels that would otherwise sit side by side."""
        return self.width < _NARROW

    @property
    def enlarged(self) -> float:
        """How much larger to save the chart than it was drawn."""
        return _ENLARGED.get(self.size, 1) if isinstance(self.size, str) else 1

    def rows_to_show(self, names: Sequence[Any], most: int = 25) -> list[int]:
        """Which rows a chart with one for each group has room for, in the order given.

        They are the first ones, and any that ``highlight=`` names.
        """
        if self.fixed_height is not None:
            most = min(most, int((self.fixed_height - _AROUND_ROWS) / _ROW))
        wanted = [i for i, name in enumerate(names)
                  if {str(name), self.name(name)} & set(self.highlight)]  # fmt: skip
        others = [i for i in range(len(names)) if i not in set(wanted)]
        return sorted(wanted + others[: max(1 - len(wanted), most - len(wanted), 0)])

    def rows_height(self, rows: int) -> float:
        """A height that suits this many rows, in inches."""
        return max(2.6, _AROUND_ROWS + _ROW * rows)


def _check_size(size: Any) -> str | tuple[float, float]:
    if isinstance(size, str):
        if size not in _SIZES:
            raise ValueError(f'There is no size {size!r}. Use "page", "slide", "wide" or inches.')
        return size
    numbers = isinstance(size, Sequence) and all(isinstance(side, int | float) for side in size)
    if not numbers or len(size) != 2:
        raise ValueError('size must be "page", "slide", "wide", or a width and height in inches.')
    if not all(_SMALLEST <= side <= _LARGEST for side in size):
        raise ValueError(f"A chart must be {_SMALLEST} to {_LARGEST} inches each way, not {size}.")
    return float(size[0]), float(size[1])
