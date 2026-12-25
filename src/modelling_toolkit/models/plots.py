"""Charts of what a model does: its effects, pairs, corrections, and one row's prediction.

The numbers come from ``effects.py``. This file only draws, so changing it keeps saved fits.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from matplotlib.ticker import FixedLocator, FuncFormatter

from modelling_toolkit.charts.axes import (
    bare,
    log_axis,
    name_bands,
    name_rows,
    number_axis,
    panel_title,
    ratio_limits,
    row_positions,
)
from modelling_toolkit.charts.cells import cells, colour_key, colour_scale
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import (
    area_look,
    band,
    bars,
    beyond,
    dot_look,
    dots,
    key,
    line,
    mark,
    pairs,
    steps,
)
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.style import INK, MUTED, SMALL
from modelling_toolkit.charts.words import (
    MISSING,
    find_misses,
    listed,
    number,
    percent,
    shorten,
    signed,
)
from modelling_toolkit.models.effects import FACTORS, FeatureEffect, PairEffect

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from modelling_toolkit.models.model import Model

_BARS = 40  # stretches of a curve to show the exposure of
_MOST_TIPS = 60
_POINTS = 1000  # along a curve
_SKEWED = 8  # how many times further the end of a scale is than its average, to squeeze that end
_SHADE = 0.18
_THIN_END = 0.0025  # the share of exposure at each end of a curve that may run off the chart
_THIN, _THIN_ROWS = 0.001, 50  # a pair's cell with less exposure, or as few rows, is pale
_AROUND_CELLS, _LEAST_CELL = 2.7, 0.22  # inches above and below a heatmap, and for each row
_NAME_ROOM, _LETTER = 2.6, 0.085  # inches for names down the side, and for one letter
_SHORT = 10  # letters of a column's name that are always kept
_MOST_STEPS = 10
_MOST_OF_IT = 0.8

_MEASURES = {
    "factors": "The average size of each feature's effect, as a share of them all",
    "trees": "Share of the improvement in fit that each feature brings",
    "catboost": "How far predictions move with each feature, as a share of the total",
    "shuffled": "How much worse the fit gets when each feature is shuffled, as a share",
    "bayesian_network": "How much each feature says about the target by itself, as a share",
}
_KINDS = {
    **dict.fromkeys(FACTORS, "factors"), "xgboost": "trees", "lightgbm": "trees",
    "catboost": "catboost", "bayesian_network": "bayesian_network",
    **dict.fromkeys(("neural_network", "tabm", "kumo"), "shuffled"),
}  # fmt: skip


@dataclass(frozen=True)
class Words:
    """What the charts of one model call things.

    adds: whether effects are amounts to add, and not multipliers.
    """

    model: str
    target: str
    rate: str
    weight: str
    source: str
    adds: bool = False
    odds: bool = False

    @classmethod
    def of(cls, model: Model, options: Options, data: str = "") -> Words:
        target, link = options.name(model.target), model.objective.link
        exposure = options.name(model.exposure) if model.exposure else None
        if (positive := model.meta["positive_class"]) is not None:
            target += f" = {positive if isinstance(positive, str) else f'{positive:g}'}"
        engine = options.name(model.engine)
        source = f"Model: {engine}, fitted on {model.meta['n_rows']:,} rows"
        return cls(
            engine, target, f"{target} per {exposure}" if exposure else target,
            exposure or "Rows", f"{source}. {data}" if data else source,
            link == "identity", link == "logit",
        )  # fmt: skip

    @property
    def none(self) -> float:
        """The effect that changes nothing."""
        return 0.0 if self.adds else 1.0

    @property
    def axis(self) -> str:
        if self.adds:
            return f"Change in {self.target}"
        return "Relativity of the odds, log scale" if self.odds else "Relativity, log scale"

    def effect(self, value: float | None) -> str:
        if value is None or not np.isfinite(value):
            return "none"
        return signed(number(value)) if self.adds else f"{_times(value)}×"

    def part(self, share: float) -> str:
        """A share of the exposure, for tips."""
        return f"{percent(share, 1)} of {'rows' if self.weight == 'Rows' else self.weight}"

    def against(self, value: float) -> str:
        """A size in a sentence, such as "1.52 times the average Claims"."""
        if self.adds:
            side = "above" if value > 0 else "below"
            return f"{number(abs(value))} {side} the average {self.target}"
        return f"{_times(value)} times the average {'odds of ' if self.odds else ''}{self.target}"

    def limits(self, *values: Any) -> tuple[float, float]:
        if not self.adds:
            return ratio_limits(*values)
        every = np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in values])
        every = np.append(every[np.isfinite(every)], 0)
        space = 0.06 * (np.ptp(every) or 1)
        return float(every.min() - space), float(every.max() + space)

    def scale(self, panel: Axes, axis: str, low: float, high: float) -> None:
        if self.adds:
            number_axis(panel, axis)
            (panel.set_xlim if axis == "x" else panel.set_ylim)(low, high)
        else:
            log_axis(panel, axis, low, high, ratio=True)


def _times(value: float) -> str:
    return f"{value:.2f}" if 0.095 <= value < 10 else number(value)


# --- One feature ----------------------------------------------------------------------------------


def draw_effect(effect: FeatureEffect, words: Words, *, options: Any) -> Chart:
    draw = plot_groups if effect.places is None else plot_curve
    return draw(effect, words, options=options)


@draws
def plot_curve(effect: FeatureEffect, words: Words, *, options: Options) -> Chart:
    """A curve over the feature's own scale, above its exposure. Gaps have a panel at the side."""
    feature, table = options.name(effect.feature), effect.table
    gaps = table.filter(pl.col("level") == MISSING)
    known = table.filter(pl.col("level") != MISSING)
    share = known["exposure_share"].to_numpy()
    scale = _Scale.around(effect.edges, effect.places, share)
    named = _finding(effect, words)
    title, subtitle = _words_for(effect, words, options, named)
    beside = gaps.height > 0
    chart = Chart(
        options,
        title=title or f"Effect of {feature} on {words.target}",
        subtitle=subtitle,
        source=words.source,
        reads=f"A curve over {feature}{' with a shaded range' if effect.has_range else ''}, above "
        f"bars of exposure{', with missing values at the side' if beside else ''}",
        table=table.rename({"level": effect.feature}),
        rows=2,
        columns=1 + beside,
        heights=[3.4, 1],
        widths=[8 if options.is_narrow else 11, 1.7 if options.is_narrow else 1.2][: 1 + beside],
        share_x="col",
        share_y="row",
    )
    top, below = chart.panels[0], chart.panels[1 + beside]
    colour = chart.palette.expected
    values = np.union1d(scale.spread(_POINTS), effect.places)
    height, low, high = effect.curve(values)
    if low is not None:
        band(chart, top, values, low, high, colour, strength=_SHADE)
    line(chart, top, values, height, colour)
    shown = _in_view(effect, values, height, low, high)
    limits = words.limits(*shown, *(gaps[name] for name in _drawn(gaps)))
    words.scale(top, "y", *limits)
    mark(chart, top, words.none, across=True)
    if named is not None and named < len(effect.places):
        dots(chart, top, [effect.places[named]], [table["effect"][named]], colour)
    top.set_ylabel(words.axis)

    ends = scale.spread(_BARS + 1)
    amounts = np.diff(np.interp(scale.along(ends), scale.along(effect.edges), _running(share)))
    below.stairs(amounts, ends, fill=True, color=chart.palette.exposure, linewidth=0, zorder=2)
    below.set_ylim(0, 1.08 * max(amounts.max(), 1e-12))
    below.set_yticks([])
    below.set_ylabel(words.weight)
    scale.draw(below)
    below.set_xlabel(feature + scale.note)

    if len(effect.places) <= _MOST_TIPS:
        at, names, parts = effect.places, [number(x) for x in effect.places], share
    else:
        at = scale.back((scale.along(ends[1:]) + scale.along(ends[:-1])) / 2)
        names = [f"{number(a)} to {number(b)}" for a, b in zip(ends[:-1], ends[1:], strict=True)]
        parts = amounts
    height, low, high = effect.curve(at)
    for i, x in enumerate(at):
        lines = [f"{feature} {names[i]}", words.effect(height[i])]
        if low is not None:
            lines.append(_range(words, low[i], high[i]))
        chart.tip(top, x, height[i], [*lines, words.part(parts[i])])
    if beside:
        _draw_gaps(chart, chart.panels[1], chart.panels[3], gaps, words)
        top.set_ylim(*limits)
    return chart


def _running(share: np.ndarray) -> np.ndarray:
    return np.append(0, share.cumsum())


def _drawn(table: pl.DataFrame) -> list[str]:
    return [name for name in ("effect", "low", "high") if name in table.columns]


def _in_view(effect: FeatureEffect, values: np.ndarray, *heights: Any) -> list[np.ndarray]:
    """The heights that the chart must have room for.

    An end with hardly any exposure may run off it. Its wide range would flatten all of the rest.
    """
    known = effect.table["exposure_share"].to_numpy()[: len(effect.places)]
    running = _running(known) / (known.sum() or 1)
    low, high = np.interp([_THIN_END, 1 - _THIN_END], running, effect.edges)
    near = (values >= low) & (values <= high)
    line, *spread = heights
    return [line, *(part[near] for part in spread if part is not None and near.any())]


def _draw_gaps(chart: Chart, side: Axes, foot: Axes, gaps: pl.DataFrame, words: Words) -> None:
    ranged = {name: gaps[name] for name in ("low", "high") if name in gaps.columns}
    dots(chart, side, [0], gaps["effect"], chart.palette.expected, **ranged)
    mark(chart, side, words.none, across=True)
    share = gaps["exposure_share"][0]
    foot.annotate(_share(share), (0.5, 0), xytext=(0, 4), xycoords="axes fraction", ha="center",
                  textcoords="offset points", fontsize=SMALL, color=MUTED)  # fmt: skip
    side.tick_params(labelleft=False)
    foot.set_xlim(-0.6, 0.6)
    name_bands(chart, foot, [0], [MISSING])
    lines = ["Missing", words.effect(gaps["effect"][0])]
    if ranged:
        lines.append(_range(words, gaps["low"][0], gaps["high"][0]))
    chart.tip(side, 0, gaps["effect"][0], [*lines, words.part(share)])


@draws
def plot_groups(effect: FeatureEffect, words: Words, *, options: Options) -> Chart:
    """One row for each group, from the highest effect to the lowest, beside its exposure."""
    feature, every = options.name(effect.feature), effect.table.height
    table = effect.table.sort("exposure_share", descending=True, maintain_order=True)
    table = table[_rows_to_show(options, table["level"].to_list())]
    table = table.sort(
        pl.col("level") == MISSING, "effect", descending=[False, True], maintain_order=True
    )
    effect = replace(effect, table=table)
    title, subtitle = _words_for(effect, words, options, _finding(effect, words))
    if table.height < every:
        subtitle += f". Largest {table.height} of {every} groups"
    names = table["level"].to_list()
    chart = Chart(
        options,
        title=title or f"Effect of {feature} on {words.target}",
        subtitle=subtitle,
        source=words.source,
        reads=f"One dot{' with a range' if effect.has_range else ''} for each of {len(names)} "
        f"groups of {feature}, beside bars of exposure",
        table=table.rename({"level": effect.feature}),
        columns=2,
        widths=[4.5, 1],
        share_y=True,
        height=_rows_height(options, names),
        groups=names,
    )
    left, right = chart.panels
    y = row_positions(names)
    ranges: dict[str, Any] = {}
    if effect.has_range:
        outside = find_misses(table["effect"], table["low"], table["high"], none=words.none).outside
        ranges = {"low": table["low"], "high": table["high"],
                  "strong": np.isin(np.arange(len(names)), outside)}  # fmt: skip
    colours = [chart.colour(name, chart.palette.expected) for name in names]
    mark(chart, left, words.none)
    dots(chart, left, table["effect"], y, colours, across=True, **ranges)
    words.scale(left, "x", *words.limits(*(table[name] for name in _drawn(table))))
    left.set_xlabel(words.axis)
    _share_beside(chart, right, y, table["exposure_share"], words.weight)
    name_rows(chart, left, y, names)
    for row, place in zip(table.iter_rows(named=True), y, strict=True):
        lines = [f"{feature} {chart.name(row['level'])}", words.effect(row["effect"])]
        if effect.has_range:
            lines.append(_range(words, row["low"], row["high"]))
        lines.append(words.part(row["exposure_share"]))
        chart.tip(left, row["effect"], place, lines)
    return chart


def _finding(effect: FeatureEffect, words: Words) -> int | None:
    """The row of the largest effect that is clearly not chance, or None. See ``find_misses``."""
    if not effect.has_range:
        return None
    table = effect.table
    clear = find_misses(table["effect"], table["low"], table["high"], none=words.none).clear
    sizes = table["effect"].to_numpy()
    sizes = np.abs(sizes if words.adds else np.log(sizes))
    return max(clear, key=lambda row: sizes[row], default=None)


def _words_for(
    effect: FeatureEffect, words: Words, options: Options, named: int | None
) -> tuple[str, str]:
    """The title, if there is a finding, and the subtitle."""
    feature, title = options.name(effect.feature), ""
    if named is not None:
        row = effect.table.row(named, named=True)
        level = options.name(row["level"])
        if effect.places is not None and named < len(effect.places) and "." in level:
            level = f"{effect.places[named]:.4g}"
        title = f"{feature} {level}: {words.against(row['effect'])}"
    compared = effect.compared.replace(effect.feature, feature, 1)
    parts = [f"{words.rate} compared with {compared}, other features equal"]
    if effect.partners:
        parts.append(f"It also varies with {listed([options.name(n) for n in effect.partners])}")
    if effect.worked_out:
        parts.append("Worked out from predictions, by accumulated local effects")
    if not effect.has_range:
        parts.append("There is no range")
    elif effect.places is not None:
        parts.append("Shading is the 95% range, if the other effects are right")
    else:
        table = effect.table
        found = find_misses(table["effect"], table["low"], table["high"], none=words.none)
        parts.append("Bars are 95% ranges, if the other effects are right")
        if table.height > 1:
            parts.append(found.by_chance)
    return title, ". ".join(parts)


def _range(words: Words, low: float, high: float) -> str:
    return f"95% range {words.effect(low)} to {words.effect(high)}"


def _share_beside(chart: Chart, panel: Axes, places: Any, shares: Any, label: str) -> None:
    shares = np.asarray(shares, dtype=float)
    bars(chart, panel, places, shares, chart.palette.exposure, across=True, width=0.5)
    beyond(chart, panel, shares, places, [_share(share) for share in shares])
    bare(panel)
    panel_title(panel, label)


def _wraps(options: Options, names: Any) -> bool:
    """Whether a name down the side is likely to need two lines."""
    room = min(_NAME_ROOM, 0.3 * options.width) / _LETTER
    return any(len(options.name(name)) > room for name in names)


def _extra(options: Options, names: Any) -> float:
    """The height to add to a chart for names on two lines, and for words on narrow ones."""
    return 0.1 * len(names) * _wraps(options, names) + 0.6 * options.is_narrow


def _rows_height(options: Options, names: Any) -> float:
    return options.rows_height(len(names)) + _extra(options, names)


def _rows_to_show(options: Options, names: Any, most: int = 25) -> list[int]:
    if options.fixed_height is not None and _wraps(options, names):
        most = min(most, int((options.fixed_height - 1.9) / 0.4))
    return options.rows_to_show(names, most)


def _share(value: float) -> str:
    return "<1%" if 0 < value < 0.005 else percent(value)


@dataclass(frozen=True)
class _Scale:
    """The feature's own scale. If its values bunch at the low end, the high end is squeezed."""

    low: float
    high: float
    bunched: float | None  # how far the average is above the low end, or None for an even scale

    @classmethod
    def around(cls, edges: np.ndarray, places: np.ndarray, share: np.ndarray) -> _Scale:
        low, high = float(edges[0]), float(edges[-1])
        if high <= low:
            return cls(low - 0.5, low + 0.5, None)
        typical = float(np.average(places, weights=share)) - low if share.sum() > 0 else 0
        squeezed = 0 < typical < (high - low) / _SKEWED
        return cls(low, high, typical if squeezed else None)

    @property
    def note(self) -> str:
        return ", with high values squeezed together" if self.bunched else ""

    def along(self, values: Any) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if self.bunched is None:
            return values
        return np.log1p(np.maximum((values - self.low) / self.bunched, -0.99))

    def back(self, places: Any) -> np.ndarray:
        places = np.asarray(places, dtype=float)
        return places if self.bunched is None else self.low + self.bunched * np.expm1(places)

    def spread(self, count: int) -> np.ndarray:
        """Values that are evenly spaced as drawn."""
        values = self.back(np.linspace(self.along(self.low), self.along(self.high), count))
        values[[0, -1]] = self.low, self.high
        return values

    def draw(self, panel: Axes) -> None:
        if self.bunched is None:
            number_axis(panel, "x")
        else:
            panel.set_xscale("function", functions=(self.along, self.back))
            panel.xaxis.set_major_locator(FixedLocator(self._ticks()))
            panel.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value)))
        panel.grid(False, axis="x")
        first, last = self.along([self.low, self.high])
        space = 0.012 * (last - first)
        panel.set_xlim(*self.back([first - space, last + space]))

    def _ticks(self) -> list[float]:
        """Round numbers, the roundest first, wherever there is room."""
        powers = 10.0 ** np.arange(-6, 13)
        found: list[float] = []
        least = 0.085 * float(self.along(self.high) - self.along(self.low))
        for steps_ in ([0, 1], [5], [2], [3, 7], [4, 6, 8, 9]):
            for tick in np.unique(np.outer(powers, steps_)):
                inside = self.low <= tick <= self.high
                if inside and all(abs(self.along(tick) - self.along(t)) > least for t in found):
                    found.append(float(tick))
        return sorted(found) or [self.low, self.high]


# --- The whole model ------------------------------------------------------------------------------


@draws
def plot_importance(
    table: pl.DataFrame, words: Words, engine: str, *, options: Options, note: str = ""
) -> Chart:
    """Ranked bars. Those that make up most of the total keep their colour."""
    every = table.height
    shares = table["importance"].to_numpy()
    needed = int(np.searchsorted(shares.cumsum(), _MOST_OF_IT - 1e-9)) + 1
    kept = _rows_to_show(options, table["feature"].to_list())
    needed = min(needed, sum(place == row for place, row in enumerate(kept)) or 1)
    title = f"What matters most to the {words.model} model"
    if every > 3 and needed < every:
        covered = percent(shares[:needed].sum())
        what = "features and pairs" if table["feature"].str.contains(" × ").any() else "features"
        make = "makes" if needed == 1 else "make"
        title = f"{needed} of {every} {what} {make} up {covered} of the {words.model} model"
    measure = _MEASURES.get(_KINDS.get(engine, ""), "Share of the total, as the engine measures it")
    subtitle = ". ".join(part for part in (measure, note, "There is no range") if part)
    if len(kept) < every:
        subtitle += f". Largest {len(kept)} of {every}"
    table = table[kept]
    names = [" × ".join(map(options.name, n.split(" × "))) for n in table["feature"]]
    chart = Chart(
        options,
        title=title,
        subtitle=subtitle,
        source=words.source,
        reads=f"{len(names)} bars, longest first",
        table=table,
        height=_rows_height(options, names),
        groups=table["feature"].to_list(),
    )
    panel = chart.panels[0]
    y = row_positions(names)
    main = chart.palette.expected
    faint = main if options.highlight else chart.palette.exposure
    colours = [chart.colour(name, main if place < needed else faint)
               for name, place in zip(table["feature"], kept, strict=True)]  # fmt: skip
    bars(chart, panel, y, table["importance"], colours, across=True)
    texts = [percent(share, 1) if share < 0.095 else percent(share) for share in shares[kept]]
    beyond(chart, panel, table["importance"], y, texts)
    bare(panel)
    name_rows(chart, panel, y, names)
    panel.tick_params(labelleft=True)
    for name, share, place in zip(names, shares[kept], y, strict=True):
        lines = [name, f"{percent(share, 1)} of the total"]
        chart.tip(panel, share / 2, place, lines, width=share, height=0.72)
    return chart


@draws
def plot_pair(pair: PairEffect, words: Words, rows: int, flip: bool, *, options: Options) -> Chart:
    """A heatmap of the extra effect. ``flip`` puts the first feature along the bottom."""
    effects, share = pair.effects, pair.share
    down, across = (pair.first, pair.first_levels), (pair.second, pair.second_levels)
    if flip:
        effects, share, down, across = effects.T, share.T, across, down
    first, second = options.name(pair.first), options.name(pair.second)
    every, cut = len(down[1]), ""
    if options.fixed_height is not None:
        cell = 0.36 if _wraps(options, down[1]) else _LEAST_CELL
        most = max(2, int((options.fixed_height - _AROUND_CELLS) / cell))
        if every > most:
            kept = np.sort(np.argsort(-share.sum(1), kind="stable")[:most])
            effects, share = effects[kept], share[kept]
            down = down[0], [down[1][row] for row in kept]
            cut = f". Largest {most} of {every} rows"
    least = max(_THIN, _THIN_ROWS / max(rows, 1))
    known = np.isfinite(effects)
    thin = known & (share < least)
    subtitle = (
        f"{'Extra amount' if words.adds else 'Extra multiplier'} on {words.rate}, on top of each "
        "feature by itself. "
    )
    if pair.explained is not None:
        gain, low, high = (100 * value for value in pair.explained)
        subtitle += (
            f"The pair explains {signed(number(gain, 2))}% of deviance on unseen rows "
            f"(95% range {number(low, 2)}% to {number(high, 2)}%). "
        )
    subtitle += "Single cells have no range"
    if thin.any():
        subtitle += f". Pale cells have under {number(100 * least, 2)}% of {words.weight}"
    if not known.all():
        subtitle += ". Hatched ones have no data"
    subtitle += cut
    room = 0.65 * options.width / len(across[1])
    letters = room / _LETTER  # that fit on a line below each column
    turned = max(len(options.name(level)) for level in across[1]) > 1.6 * letters
    combined = [(a, b, effects[i, j], share[i, j]) for i, a in enumerate(down[1])
              for j, b in enumerate(across[1])]  # fmt: skip
    schema = [down[0], across[0], "effect", "exposure_share"]
    chart = Chart(
        options,
        title=f"How {first} and {second} change each other's effect",
        subtitle=subtitle,
        source=words.source,
        reads=f"A grid of {len(down[1])} rows of {options.name(down[0])} by {len(across[1])} "
        f"columns of {options.name(across[0])}",
        table=pl.DataFrame(combined, schema=schema, orient="row").with_columns(
            pl.col("effect").fill_nan(None)
        ),
        height=max(
            4.2,
            _AROUND_CELLS + 0.32 * len(down[1]) + _extra(options, down[1]) + 0.9 * turned,
        ),
    )
    panel = chart.panels[0]
    ordered, columns = _in_order(across[1]), [options.name(level) for level in across[1]]
    if not ordered:  # numbers can be left out instead, if there is no room
        columns = [shorten(name, max(_SHORT, int(1.6 * letters))) for name in columns]
        if any(chart.text_width(word) > room for name in columns for word in name.split()):
            columns = [shorten(name, max(_SHORT, int(letters))) for name in columns]
    ranked = effects[known & ~thin] if (known & ~thin).any() else effects[known]
    scale = colour_scale(
        chart, ranked, ratio=not words.adds, centre=0 if words.adds else None
    )  # fmt: skip
    cells(
        chart, panel, effects, scale, rows=down[1], columns=columns, faded=thin,
        show=number if words.adds else lambda value: f"{value:.2f}",
        ordered=ordered,
    )  # fmt: skip
    panel_title(panel, options.name(down[0]), left_of_axis=True)
    panel.set_xlabel(options.name(across[0]))
    label = words.axis.removesuffix(", log scale")
    colour_key(chart, panel, scale, label if words.adds else "Extra multiplier")
    for (one, two, value, part), (i, j) in zip(combined, np.ndindex(effects.shape), strict=True):
        if np.isfinite(value):
            names = [f"{options.name(down[0])} {one}, {options.name(across[0])} {two}"]
            lines = [*names, words.effect(value), words.part(part)]
            chart.tip(panel, j, i, lines, width=1, height=1)
    return chart


def _in_order(names: list[str]) -> bool:
    """Whether columns are numbers, so that some names can be left out."""
    try:
        return all(name == MISSING or [float(part) for part in name.split(" to ")]
                   for name in names)  # fmt: skip
    except ValueError:
        return False


@draws
def plot_corrections(
    feature: str, table: pl.DataFrame, whole: float, words: Words, *, options: Options
) -> Chart:
    """The GLM's effect and the corrected one, over how much the correction differs by row."""
    every, name = table.height, options.name(feature)
    base = table.filter("is_base")["level"]
    # The largest that there is room for, still in the feature's own order
    ranked = table.with_row_index("place").sort("exposure_share", descending=True)
    kept = _rows_to_show(options, ranked["level"].to_list())
    table = table[sorted(ranked["place"][kept].to_list())]
    names = table["level"].to_list()
    compared = f"{name} {options.name(base[0])}" if len(base) else "the most common level"
    subtitle = (
        f"{words.rate} compared with {compared}. Shading is the middle 80% of rows after "
        "each one's own correction, not a confidence range. "
        f"{name} has {percent(whole)} of the whole correction"
    )
    if table.height < every:
        subtitle += f". Largest {table.height} of {every} groups"
    chart = Chart(
        options,
        title=f"What the GLM misses by {name}",
        subtitle=subtitle,
        source=words.source,
        reads=f"Two joined dots, before and after the correction, for each of {len(names)} levels "
        f"of {name}, beside bars of exposure",
        table=table.rename({"level": feature}),
        columns=2,
        widths=[4.5, 1],
        share_y=True,
        height=_rows_height(options, names) + 0.2,
        groups=names,
    )
    left, right = chart.panels
    before, after = chart.palette.expected, chart.palette.second
    y = row_positions(names)
    mark(chart, left, words.none)
    low, high = (table[column].to_numpy() for column in ("varies_from", "varies_to"))
    shades = [(chart.colour(level, after), 0.25) for level in names]
    bars(chart, left, y, high - low, shades, across=True, base=low, width=0.42)
    pairs(chart, left, y, table["glm"], table["corrected"], (before, after))
    words.scale(left, "x", *words.limits(table["glm"], table["corrected"], low, high))
    left.set_xlabel(words.axis)
    marks = [("GLM", dot_look(before)), ("Corrected", dot_look(after, "D"))]
    if not options.is_narrow:  # the subtitle says what the shading is
        marks.append(("Middle 80% of rows", area_look(after, 0.25)))
    key(chart, left, marks)
    _share_beside(chart, right, y, table["exposure_share"], words.weight)
    name_rows(chart, left, y, names, name)
    for row, place in zip(table.iter_rows(named=True), y, strict=True):
        chart.tip(left, row["corrected"], place, [
            f"{name} {chart.name(row['level'])}", f"GLM {words.effect(row['glm'])}",
            f"Corrected {words.effect(row['corrected'])}",
            f"Middle 80% of rows {words.effect(row['varies_from'])} to "
            f"{words.effect(row['varies_to'])}",
            words.part(row["exposure_share"]),
        ])  # fmt: skip
    return chart


# --- One row --------------------------------------------------------------------------------------


@draws
def plot_prediction(
    typical: float, predicted: float, table: pl.DataFrame, words: Words, *, options: Options
) -> Chart:
    """A waterfall from a typical row to this one. ``table`` has feature, value and effect."""
    steps_ = [f"{feature} = {value}" for feature, value, _ in table.iter_rows()]
    most = len(_rows_to_show(options, ["", "", *steps_], _MOST_STEPS + 2)) - 2
    if table.height > most:
        rest = table[most - 1 :]
        joined = rest["effect"].sum() if words.adds else rest["effect"].product()
        others = pl.DataFrame({"feature": [f"{rest.height} others"], "value": [""],
                               "effect": [joined]})  # fmt: skip
        table = pl.concat([table[: most - 1], others])
    change = np.append(words.none, table["effect"].to_numpy())
    levels = np.cumsum(change) if words.adds else np.cumprod(change)
    show = (lambda value: percent(value, 1)) if words.odds else number
    if words.odds:
        title = f"Predicted chance of {words.target}: {show(predicted)}"
    else:
        title = f"Predicted {words.rate}: {show(predicted)}"
    if words.odds or words.adds or typical <= 0:
        title += f", against {show(typical)} for a typical row"
    else:
        title += f", {_times(predicted / typical)} times a typical row"
    names = ["Typical row"]
    for feature, value, _ in table.iter_rows():
        shown = " × ".join(map(options.name, feature.split(" × ")))
        names.append(f"{shown} = {value}" if value else shown)
    names.append("This row")
    kind = "added" if words.adds else "a multiplier of the odds" if words.odds else "a multiplier"
    chart = Chart(
        options,
        title=title,
        subtitle=f"Each step is {kind}, largest first. A typical row has the average "
        "effect of every feature. There is no range",
        source=words.source,
        reads=f"A waterfall of {table.height} steps from a typical row to this one",
        table=table.with_columns(so_far=levels[1:]),
        height=_rows_height(options, names),
    )
    panel = chart.panels[0]
    y = row_positions(names)
    steps(chart, panel, y, levels, base=words.none)
    key(chart, panel, [("Raises it", area_look(chart.palette.expected)),
                       ("Lowers it", area_look(chart.palette.actual))])  # fmt: skip
    mark(chart, panel, words.none)
    low, high = words.limits(levels)
    room = 0.24 if options.is_narrow else 0.13
    high = high + room * (high - low) if words.adds else high * (high / low) ** room
    words.scale(panel, "x", low, high)
    panel.set_xlabel(
        f"Difference from a typical row, {words.target}" if words.adds
        else f"{'Odds compared' if words.odds else 'Compared'} with a typical row, log scale"
    )  # fmt: skip
    name_rows(chart, panel, y, names)
    ends = [*zip(np.append(words.none, levels[:-1]), levels, strict=True), (words.none, levels[-1])]
    texts = [show(typical), *map(words.effect, table["effect"]), show(predicted)]
    for i, ((start, end), text) in enumerate(zip(ends, texts, strict=True)):
        whole = i in (0, len(texts) - 1)
        panel.annotate(
            text, (max(start, end), y[i]), xytext=(5, 0), textcoords="offset points", va="center",
            fontsize=SMALL, color=INK, fontweight="semibold" if whole else "normal", zorder=6,
        )  # fmt: skip
        lines = [names[i], text]
        if not whole:
            lines.append(f"So far {words.effect(end)} a typical row" if not words.adds
                         else f"So far {words.effect(end)}")  # fmt: skip
        chart.tip(panel, (start + end) / 2, y[i], lines, width=abs(end - start), height=0.6)
    return chart


# --- From a model ---------------------------------------------------------------------------------


def draw_importance(model: Model, table: pl.DataFrame, left_out: list[str], options: Any) -> Chart:
    read, note = Options.read(options), ""
    if model.objective.name == "quantile":
        note = f"The average over {', '.join(model.levels)}"
    elif left_out:
        note = f"Not counted: {', '.join(left_out)}"
    words = Words.of(model, read)
    return plot_importance(table, words, model.engine, options=options, note=note)


def draw_pair(model: Model, pair: PairEffect, options: Any) -> Chart:
    # Numbers go along the bottom, where they read from left to right, and long names down the side.
    read, numeric = Options.read(options), model.encoding.numeric
    flip = pair.first in numeric and pair.second not in numeric
    if (pair.first in numeric) == (pair.second in numeric):
        sides = pair.first_levels, pair.second_levels
        first, second = (max(len(read.name(level)) for level in side) for side in sides)
        flip = max(first, second) > _SHORT and second > first
    words = Words.of(model, read)
    return plot_pair(pair, words, model.meta["n_rows"], flip, options=options)


def draw_corrections(
    model: Model, feature: str, table: pl.DataFrame, whole: float, options: Any
) -> Chart:
    words = Words.of(model, Options.read(options))
    return plot_corrections(feature, table, whole, words, options=options)


def draw_prediction(
    model: Model, typical: float, predicted: float, table: pl.DataFrame, options: Any
) -> Chart:
    words = Words.of(model, Options.read(options))
    return plot_prediction(typical, predicted, table, words, options=options)
