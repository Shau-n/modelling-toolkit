"""EvaluateModel: actual vs expected, lift and ranking on data the model has not seen."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.charts.options import ChartOptions, Options
from modelling_toolkit.core.checks import expect_columns, expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.evaluation.bins import equal_bins, range_label
from modelling_toolkit.evaluation.coverage import QuantileEvaluation
from modelling_toolkit.evaluation.curves import calibration, lorenz, quantile_residuals
from modelling_toolkit.evaluation.places import (
    Spots,
    find_coordinates,
    parts_for,
    spots_and_names,
)
from modelling_toolkit.evaluation.ranges import likely_totals, typical_gap
from modelling_toolkit.models.distribution import Distribution
from modelling_toolkit.models.encoding import encode
from modelling_toolkit.models.features import Feature, add_features
from modelling_toolkit.models.metrics import summarise
from modelling_toolkit.models.model import Model, format_metrics
from modelling_toolkit.models.places import Places
from modelling_toolkit.models.quantiles import QuantileModel
from modelling_toolkit.models.tails import HIGH, LOW, find_end, tail_segments

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.evaluation.drift import Drift
    from modelling_toolkit.evaluation.plots import About

HOLDOUT_LOG = "holdout_log.jsonl"
MISSING = "(missing)"
PREDICTED = "Prediction"
_MAX_EXACT_LEVELS = 20
_MOST_PERIODS, _FEWEST_PERIODS = 24, 4
# How to name each period
_PERIODS = {"1d": "%-d %b %Y", "1w": "%-d %b %Y", "1mo": "%b %Y", "1q": "", "1y": "%Y"}
# Columns of the tables that only charts use
_INSIDE = ["total_variance", "actual_rate_low", "actual_rate_high",
           "difference", "difference_low", "difference_high"]  # fmt: skip
_MAX_DATES = 24  # two years of months


def EvaluateModel(
    model: Model, data: Dataset, *, final: bool = False
) -> Evaluation | QuantileEvaluation:
    """Measure a model on a dataset, normally the test set.

    Args:
        model: the result of ``FitModel`` or ``FitQuantiles``.
        data: the test set.
        final: confirm that you mean to use the holdout set. Each use is recorded, because a
            holdout that helps to choose a model no longer gives an unbiased answer.
    """
    if isinstance(model, Dataset):
        raise TypeError("The model comes first: EvaluateModel(model, test).")
    if not isinstance(model, Model):
        raise TypeError(
            f"EvaluateModel takes a model from FitModel or FitQuantiles, not a "
            f"{type(model).__name__}."
        )
    expect_dataset(data, "EvaluateModel")
    if model.target not in data.columns:
        raise ValueError(f"The data has no {model.target} column to compare with.")
    if model.exposure is not None and model.exposure not in data.columns:
        raise ValueError(f"The data has no {model.exposure} column.")
    check_holdout(model, data, final)
    quantiles = isinstance(model, QuantileModel)
    evaluation = QuantileEvaluation(model, data) if quantiles else Evaluation(model, data)
    announce("\n  ".join([repr(evaluation), *seen_in_fitting(model, data)]))
    return evaluation


class Evaluation:
    """Actual and expected values with ways to compare them.

    ``frame`` holds the data plus ``actual``, ``expected`` (both totals) and ``weight``.
    """

    def __init__(self, model: Model, data: Dataset) -> None:
        self.model = model
        self.name: str = f"{data.name} ({data.stage})"
        source = data.frame
        weight = pl.repeat(1.0, source.height)
        if model.exposure is not None:
            weight = pl.col(model.exposure).cast(pl.Float64)
        self._features = [n for n in data.columns if n not in (model.target, model.exposure)]
        clash = [n for n in ("actual", "expected", "weight") if n in source.columns]
        kept = source.drop(clash)
        added = source.select(weight=weight).with_columns(
            model.actual(source).alias("actual"), model.predict(data).alias("expected")
        )
        frame = pl.concat([kept, added], how="horizontal")
        usable = pl.col("actual").is_not_null() & (pl.col("weight") > 0)
        self.frame: pl.DataFrame = frame.filter(usable)
        if self.frame.is_empty():
            raise ValueError("There are no rows with a target (and a positive exposure).")
        self._time = data.roles.time
        group = data.roles.group
        self._customers = self.frame[group] if group in self.frame.columns else None
        self._signed = self.frame["actual"].min() < 0
        actual, expected, weights = (
            self.frame[n].to_numpy() for n in ("actual", "expected", "weight")
        )
        average = model.meta["mean"]
        if average is None:  # some multiplied models cannot know it
            average = actual.sum() / weights.sum()
        self.metrics: dict[str, float | None] = summarise(
            model.objective, actual / weights, expected / weights, weights, average
        )

    def overall(self) -> dict[str, Any]:
        """Actual vs expected for all rows together, with 95% ranges for A/E and the difference."""
        nothing = pl.zeros(self.frame.height, eager=True)
        return self._tabulate({"all": (nothing, nothing)}).row(0, named=True)

    def check_drift(self, earlier: Evaluation, bins: int = 10) -> Drift:
        """Whether the model still works on this newer data, and whether to keep, rescale or refit.

        For example, ``EvaluateModel(build.model, new_period).check_drift(build.results)``.

        Args:
            earlier: results of the same model on data it was not fitted on, such as the test set.
            bins: how many bands to cut each number into.
        """
        from modelling_toolkit.evaluation.drift import check_drift

        return check_drift(self, earlier, bins)

    def ae_by(self, column: str, bins: int = 10) -> pl.DataFrame:
        """Actual vs expected by the values of any column, whether or not the model used it.

        Numeric columns with many values are cut into bins of equal exposure, and dates are
        grouped by month, quarter or year. ``ae_low`` and ``ae_high`` are a 95% range for A/E: what
        the true ratio could be, given how much results vary by chance.
        """
        return self._ae_by(column, bins).drop(_INSIDE)

    def _ae_by(self, column: str, bins: int) -> pl.DataFrame:
        order, labels = self._bands(column, bins)
        return self._tabulate({column: (order, labels)})

    def _bands(
        self, column: str, bins: int, most_levels: int = _MAX_EXACT_LEVELS
    ) -> tuple[pl.Series, pl.Series]:
        """The place and the name of each row's band."""
        expect_columns([column], self._features)
        values = self.frame[column]
        if values.dtype.is_numeric() and values.n_unique() > most_levels:
            return self._cut(values, bins)
        if values.dtype in (pl.Date, pl.Datetime):
            values = _calendar_groups(values)
        if values.dtype.is_numeric() or values.dtype.is_temporal():
            order = values.rank("dense")
        else:
            order = -pl.Series(self.frame["weight"]).to_frame("w").select(
                pl.col("w").sum().over(values.cast(pl.String).alias("level"))
            ).to_series()  # fmt: skip
        labels = values.cast(pl.String).fill_null(MISSING)
        return order.fill_null(np.inf).cast(pl.Float64), labels

    def _cut(self, values: pl.Series, bins: int) -> tuple[pl.Series, pl.Series]:
        """Bins of equal exposure, named by their lowest and highest value."""
        rows = pl.DataFrame({"order": equal_bins(values, self.frame["weight"], bins),
                             "value": values})  # fmt: skip
        ends = pl.struct(low=pl.col("value").min(), high=pl.col("value").max())
        names = rows.group_by("order").agg(ends.alias("ends"))
        names = names.select("order", pl.col("ends").map_elements(range_label, pl.String))
        return rows["order"], rows.join(names, on="order", maintain_order="left")["ends"]

    def ae_by_feature(self, bins: int = 10) -> pl.DataFrame:
        """``ae_by`` for every feature of the model in one table, with their names in ``feature``.

        ``stands_out`` marks a group that is further from what was expected than chance would
        explain, given how many groups there are.
        """
        names = [name for name in self.model.features if name in self._features]
        tables = {name: self._ae_by(name, bins) for name in names}
        clear = set(_clear_misses(tables, ratio=not self._signed))
        parts = [
            table.rename({name: "level"}).with_columns(
                feature=pl.lit(name),
                stands_out=pl.Series([(name, row) in clear for row in range(table.height)]),
            )
            for name, table in tables.items()
        ]
        return pl.concat(parts).select("feature", pl.exclude("feature", *_INSIDE))

    def lift(self, bins: int = 10) -> pl.DataFrame:
        """Actual and expected rates in bins of equal exposure, from lowest to highest prediction.

        Rising actual rates show that the model ranks well. Actual close to expected in every
        bin shows that it is calibrated. ``lift`` is the actual rate over the average, and
        ``ae_low`` to ``ae_high`` is a 95% range for A/E.
        """
        return self._lift(bins).drop(_INSIDE)

    def _lift(self, bins: int) -> pl.DataFrame:
        rate = self.frame["expected"] / self.frame["weight"]
        table = self._tabulate({"bin": self._cut(rate, bins)})
        overall = self.frame["actual"].sum() / self.frame["weight"].sum()
        return table.with_columns(
            pl.int_range(1, table.height + 1).cast(pl.String).alias("bin"),
            lift=pl.col("actual_rate") / overall if overall else None,
        )

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """Chart which features fit worst, as ``plot_ae_by_feature`` does."""
        return self.plot_ae_by_feature(**options)

    def plot_ae_by_feature(
        self, columns: Sequence[str] | None = None, bins: int = 10, **options: Unpack[ChartOptions]
    ) -> Chart:
        """Rank features by how far actual is from expected, beside what chance would give.

        Start here, then look at the worst ones with ``plot_ae``. ``columns`` defaults to the
        features of the model. Name others to see whether it should have used them. ``options``
        are the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.plots import plot_worst_features

        if isinstance(columns, str):
            columns = [columns]
        if columns is None:
            columns = [name for name in self.model.features if name in self._features]
        about = self._about(options)
        tables = {column: self._ae_by(column, bins) for column in columns}
        if about.ratio:
            tables = {name: t.filter(pl.col("expected") > 0) for name, t in tables.items()}
        furthest: dict[str, int] = {}
        for name, row in _clear_misses(tables, about.ratio):
            furthest.setdefault(name, row)
        strays = (_stray(t, name, about.ratio, furthest.get(name)) for name, t in tables.items())
        rows = [row for row in strays if row is not None]
        if not rows:
            raise ValueError("None of these columns has two or more bands to compare.")
        overall = self.metrics["actual_vs_expected"] if about.ratio else None
        table = pl.DataFrame(rows).sort("beyond", "chance", descending=[True, False])
        return plot_worst_features(table, about=about, overall=overall, options=options)

    def plot_ae(self, column: str, bins: int = 10, **options: Unpack[ChartOptions]) -> Chart:
        """Chart ``ae_by``, with exposure.

        Numbers and dates go from left to right. Groups have a row each, largest first. ``options``
        are the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation import plots

        table = self._ae_by(column, bins)
        dtype = self.frame.schema[column]
        ordered = dtype.is_numeric() or dtype.is_temporal()
        draw = plots.plot_actual_expected if ordered else plots.plot_actual_expected_groups
        table = table.drop("total_variance")
        return draw(table, column, about=self._about(options), options=options)

    def plot_ae_pair(
        self, first: str, second: str, bins: int = 6, **options: Unpack[ChartOptions]
    ) -> Chart:
        """Actual vs expected for each pair of values of two columns, to find pairs that fit worst.

        ``first`` goes along the bottom and ``second`` down the side. ``options`` are the same for
        every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.plots import plot_actual_expected_pair

        if first == second:
            raise ValueError("Name two different columns.")
        bands = {name: self._bands(name, bins, most_levels=2 * bins) for name in (first, second)}
        table = self._tabulate(bands).drop("total_variance")
        # Bands in their own order: from low to high, or the largest group first.
        orders = [
            pl.DataFrame({"order": order, "name": names}).unique().sort("order", "name")["name"]
            for order, names in bands.values()
        ]
        return plot_actual_expected_pair(
            table, first, second, orders=[order.to_list() for order in orders],
            about=self._about(options), options=options,
        )  # fmt: skip

    def ae_by_tail(
        self, column: str | None = None, by: str | None = None, share: float = 0.05
    ) -> pl.DataFrame:
        """Actual vs expected at both ends of every number, where models are most often wrong.

        Bins of equal exposure can hide this, because the few largest sums insured share one with
        many ordinary ones. The model's own lowest and highest predictions are listed as well.

        Args:
            column: only this one. The default is every number that the model uses.
            by: a second column, to divide the tails of ``column`` into its groups.
            share: how much of the exposure to take, at most, at each end.
        """
        return self._by_tail(column, by, share).drop(_INSIDE)

    def plot_tails(
        self,
        column: str | None = None,
        by: str | None = None,
        *,
        before: Evaluation | None = None,
        share: float = 0.05,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """Chart ``ae_by_tail``. ``options`` are the same for every chart. See docs/charts.md.

        Pass the results of another model as ``before``, on the same data, to see what changed, such
        as a model without " + tails".
        """
        from modelling_toolkit.evaluation.tail_plots import plot_tails

        about, table = self._about(options), self._by_tail(column, by, share)
        earlier, name = None, None
        if before is not None:
            if not isinstance(before, Evaluation):
                raise TypeError("before= takes the result of EvaluateModel for another model.")
            same = before.frame["actual"].equals(self.frame["actual"])
            if not same or before.model.target != self.model.target:
                raise ValueError("before= must be a model of the same target, on the same data.")
            features = None if column else [n for n in table["feature"].unique() if n != PREDICTED]
            earlier = before._by_tail(column, by, share, features)
            name = before._about(options).model + (" + tails" if before._has_tails else "")
            if self._has_tails:
                about = replace(about, model=f"{about.model} + tails")
            keys = ["feature", "tail", *(["group"] if by else [])]
            # Each model has its own highest predictions, so those cannot be compared row by row
            table = table.filter(pl.col("feature") != PREDICTED)
            earlier = table.select(keys).join(earlier, on=keys, maintain_order="left")
            earlier = earlier.select(table.columns)
        if about.ratio:
            usable = table["expected"] > 0
            table = table.filter(usable)
            earlier = None if earlier is None else earlier.filter(usable)
        return plot_tails(
            table.drop("total_variance"),
            None if earlier is None else earlier.drop("total_variance"),
            about=about, before=name, share=f"{100 * share:g}%", options=options,
        )  # fmt: skip

    def plot_tail_corrections(self, **options: Unpack[ChartOptions]) -> Chart:
        """What " + tails" did to each segment, against what these results needed.

        A segment on the line got the correction it needed. One at the level of "none" needed no
        correction. ``options`` are the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.tail_plots import plot_tail_corrections

        return plot_tail_corrections(
            self._tail_corrections(), about=self._about(options), options=options
        )

    def _tail_corrections(self) -> pl.DataFrame:
        """A row for each segment of each correction.

        ``applied`` is what the correction did to expected, and ``needed`` is what would have made
        it equal to actual, with a 95% range. Both leave every other correction in place. They are
        multipliers, or amounts to add if the target can be negative.
        """
        model, saved = self.model, self.model.meta.get("tails")
        added = [Feature.from_dict(item) for item in model.meta.get("added", [])]
        inputs = encode(add_features(self.frame, added), model.encoding)[0]
        segments = tail_segments(saved, inputs) if saved else []
        if not segments:
            why = "has no corrections for tails"
            if saved:
                why = "only has a loading for large losses, the same for every row"
            raise ValueError(f'This model {why}. Fit one with " + tails" to see what it changes.')
        weight = self.frame["weight"].to_numpy()
        factor = weight * model.meta["scale"] * model.meta["balance"]
        eta = model.objective.link_of(self.frame["expected"].to_numpy() / factor)
        tables = []
        for name, effect, names, place in segments:
            without = model.objective.inverse_link(eta - effect) * factor
            table = self._tabulate({
                "place": (pl.Series(place), pl.Series(place)),
            }).filter(pl.col("place") >= 0)  # fmt: skip
            before = np.bincount(place + 1, without, len(names) + 1)[1:][table["place"].to_numpy()]
            tables.append(table.select(
                correction=pl.lit(name),
                segment=pl.Series([names[i] for i in table["place"]], dtype=pl.String),
                rows="rows", exposure="exposure", actual="actual", before=pl.Series(before),
                after="expected",
                low=pl.col("actual_rate_low") * pl.col("exposure"),
                high=pl.col("actual_rate_high") * pl.col("exposure"),
            ))  # fmt: skip
        table = pl.concat(tables)
        totals = {"applied": "after", "needed": "actual", "needed_low": "low",
                  "needed_high": "high"}  # fmt: skip
        if self._signed:
            size = pl.col("exposure")
            found = {name: (pl.col(of) - pl.col("before")) / size for name, of in totals.items()}
        else:
            table = table.filter(pl.col("before") > 0)
            found = {name: pl.col(of) / pl.col("before") for name, of in totals.items()}
        return table.with_columns(**found).drop("low", "high")

    @property
    def _has_tails(self) -> bool:
        return bool(self.model.meta.get("tails"))

    def _by_tail(
        self, column: str | None, by: str | None, share: float, features: list[str] | None = None
    ) -> pl.DataFrame:
        if not 0 < share <= 0.25:
            raise ValueError(f"share must be above 0 and at most 0.25, not {share!r}.")
        if by is not None and (column is None or by == column):
            raise ValueError("by= divides the tails of one other column, so name that first.")
        if column is not None:
            expect_columns([column], self._features)
            if not self.frame.schema[column].is_numeric():
                raise ValueError(f"{column} is not a number, so it has no tails. Use ae_by.")
        weight, parts = self.frame["weight"].to_numpy(), []
        names = [column] if column else features or [
            n for n in self.model.features
            if n in self._features and self.frame.schema[n].is_numeric()
        ]  # fmt: skip
        columns = {name: self.frame[name] for name in names}
        if column is None:
            columns[PREDICTED] = self.frame["expected"] / self.frame["weight"]
        order = pl.zeros(self.frame.height, eager=True)
        for name, found in columns.items():
            values = found.cast(pl.Float64).fill_null(np.nan).to_numpy()
            for side in (LOW, HIGH):
                tail = find_end(name, side, values, weight, share)
                if tail is None:
                    continue
                start = tail.knots[0]
                inside = pl.Series(values < start if side == LOW else values > start)
                text = f"{'below' if side == LOW else 'above'} {start:.4g}"
                bands = {"tail": (order, pl.Series(np.where(inside, text, "")))}
                if by:
                    bands["group"] = self._bands(by, 4)
                table = self._tabulate(bands).filter(pl.col("tail") != "")
                parts.append(table.select(pl.lit(name).alias("feature"), pl.all()))
        if not parts:
            raise ValueError(
                "No column has enough rows at either end. Numbers that repeat one value at an end "
                "have no tail there, unless share= is larger."
            )
        return pl.concat(parts)

    def ae_by_place(
        self,
        by: str | None = None,
        *,
        areas: Any = None,
        parts: int | None = None,
        columns: Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """Actual vs expected across the map, whether or not the model used location.

        A single place rarely has enough claims to judge. By default, the map is therefore
        cut into parts of neighbouring places, with equal exposure and enough data in each.

        Args:
            by: a column, such as "region", to have one row for each of its values instead. With
                ``areas``, it is their property that names each one.
            areas: shapes to have one row for each of: the path of a GeoJSON file, its contents, or
                a geopandas table.
            parts: how many parts to cut the map into. The default suits the data, up to 40.
            columns: the latitude and longitude, if they are not found by name.
        """
        table, _ = self._by_place(by, areas, parts, columns)
        return table.drop(_INSIDE)

    def plot_places(
        self,
        by: str | None = None,
        *,
        areas: Any = None,
        parts: int | None = None,
        columns: Sequence[str] | None = None,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """Chart ``ae_by_place`` as a map, to see whether location is still missing from the model.

        Places are pale where chance alone could explain the gap. ``options`` are the same for every
        chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.place_plots import plot_places

        about = self._about(options)
        table, spots = self._by_place(by, areas, parts, columns)
        usable = table.filter(pl.col("expected") > 0) if about.ratio else table
        gap = _stray(usable, spots.kind, about.ratio, None)
        table = table.drop("total_variance")
        return plot_places(table, spots, gap, about=about, options=options)

    def _by_place(
        self, by: str | None, areas: Any, parts: int | None, columns: Sequence[str] | None
    ) -> tuple[pl.DataFrame, Spots]:
        if parts is not None and (by is not None or areas is not None):
            raise ValueError("parts= is for a map with neither by= nor areas=.")
        surface = self.model.meta.get("spatial") or {}
        columns = find_coordinates(columns, surface.get("columns"), self._features)
        places = Places.of(self.frame, columns, by, areas)
        height = self.frame.height
        if parts is None:
            whole = self.overall()
            parts = parts_for(whole["expected"], whole["total_variance"], height, self._signed)
        elif parts < 1:
            raise ValueError(f"parts must be at least 1, not {parts}.")
        weight = self.frame["weight"].to_numpy()[places.position]
        spots, found = spots_and_names(places, weight, parts)
        # Rows with no location have no name, but they still say how much results vary.
        named = pl.DataFrame({"row": places.position, "name": found})
        every = pl.DataFrame({"row": pl.int_range(height, eager=True)})
        names = every.join(named, on="row", how="left", maintain_order="left")["name"]
        largest = -self.frame.select(pl.col("weight").sum().over(names)).to_series()
        table = self._tabulate({spots.kind: (largest, names)}).drop_nulls(spots.kind)
        return table.join(spots.middles(), on=spots.kind, maintain_order="left"), spots

    def plot_over_time(self, every: str | None = None, **options: Unpack[ChartOptions]) -> Chart:
        """Actual vs expected by period, to see whether the model is still right.

        Args:
            every: "1d", "1w", "1mo", "1q" or "1y". The default suits the length of the data.
            options: the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.plots import plot_actual_expected_over_time

        if self._time not in self._features:
            raise ValueError(
                "There is no time column. Name one with LoadData(..., time=...), or use plot_ae."
            )
        if not self.frame.schema[self._time].is_temporal():
            if every is not None:
                raise ValueError(f"every= needs dates, and {self._time} does not hold any.")
            table = self._tabulate({self._time: self._bands(self._time, _MOST_PERIODS, 60)})
        else:
            dates = self.frame[self._time].cast(pl.Date)
            every = every or _period_for(dates)
            if every not in _PERIODS:
                raise ValueError(f"every must be one of {', '.join(_PERIODS)}, not {every!r}.")
            periods = dates.dt.truncate(every)
            order = periods.cast(pl.Int32).cast(pl.Float64).fill_null(np.inf)
            names = _name_periods(periods, every).fill_null(MISSING)
            table = self._tabulate({self._time: (order, names)})
        return plot_actual_expected_over_time(
            table.drop("total_variance"), self._time, about=self._about(options), options=options
        )

    def plot_lift(self, bins: int = 10, **options: Unpack[ChartOptions]) -> Chart:
        """Chart ``lift``. ``options`` are the same for every chart. See docs/charts.md."""
        from modelling_toolkit.evaluation.plots import plot_lift

        table = self._lift(bins).drop("total_variance")
        return plot_lift(table, about=self._about(options), options=options)

    def plot_calibration(self, **options: Unpack[ChartOptions]) -> Chart:
        """Actual against predicted at every level, with the spread of predictions below.

        The curve is the best fit that never falls, so it does not depend on a choice of bins. The
        shaded band is where it would be 95% of the time if the model were right. ``options`` are
        the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.curve_plots import plot_calibration

        found = calibration(self._fine_bins(), signed=self._signed)
        return plot_calibration(found, about=self._about(options), options=options)

    def plot_gini(self, **options: Unpack[ChartOptions]) -> Chart:
        """The Lorenz curve: how much of the target falls on the exposure predicted to be riskiest.

        ``options`` are the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.curve_plots import plot_gini

        gini = self.metrics["gini"]
        if gini is None:
            raise ValueError(
                f"A Gini needs a {self.model.target} that is never negative and not always zero."
            )
        rate = self.frame["actual"] / self.frame["weight"]
        found = lorenz(self._fine_bins(), rate.to_numpy(), self.frame["weight"].to_numpy(), gini)
        return plot_gini(found, about=self._about(options), options=options)

    def plot_residuals(self, **options: Unpack[ChartOptions]) -> Chart:
        """Check the distribution that the model assumes, such as Poisson or gamma.

        Each result is placed on the scale of a standard normal, by how unusual the model finds it.
        If the distribution is right, the points follow the line. A model whose distribution
        " + tails" corrected has a panel for before and one for after. ``options`` are the same for
        every chart. See docs/charts.md.
        """
        from modelling_toolkit.evaluation.curve_plots import plot_residuals

        model = self.model
        if model.meta.get("multiplied"):
            raise ValueError(
                "A price from MultiplyModels has no distribution of its own. Test the frequency "
                "and the severity by themselves, and draw this for each."
            )
        columns = [self.frame[n].to_numpy() for n in ("actual", "expected", "weight")]
        found, corrected = quantile_residuals(model.objective, *columns), None
        if saved := model.meta.get("distribution"):
            spread = Distribution.from_dict(model.objective, saved)
            if spread.is_corrected:  # both take the size of the spread from the training data
                usual = Distribution(model.objective, saved["usual_size"])
                found = quantile_residuals(model.objective, *columns, usual)
                corrected = quantile_residuals(model.objective, *columns, spread)
        return plot_residuals(
            found, distribution=model.objective.name, about=self._about(options),
            corrected=corrected, options=options,
        )  # fmt: skip

    def save_record(self, path: str | Path) -> Path:
        """Write a record of the data, the model and these results, for you to complete.

        It is a Markdown file with headings for what only you can say, such as the purpose, the
        limits and who checked it. An existing file is never replaced.
        """
        from modelling_toolkit.evaluation.record import write_record

        return write_record(self, Path(path))

    def _about(self, options: ChartOptions) -> About:
        """What charts call things, using any readable names."""
        from modelling_toolkit.evaluation.plots import About

        names = Options.read(options)
        target, exposure = names.name(self.model.target), self.model.exposure
        return About(
            target=target,
            rate=f"{target} per {names.name(exposure)}" if exposure else f"Mean {target}",
            weight=names.name(exposure) if exposure else "Rows",
            model=names.name(self.model.engine),
            source=f"Data: {self.name}, {self.frame.height:,} rows",
            ratio=not self._signed,
        )

    def _fine_bins(self, bins: int = 200) -> pl.DataFrame:
        """Totals in many bins of equal exposure, from the lowest prediction to the highest.

        ``variance`` is what the model's own distribution gives, at the usual size for this data.
        """
        rate = self.frame["expected"] / self.frame["weight"]
        rows = self._with_noise().with_columns(
            order=equal_bins(rate, self.frame["weight"], bins),
            squares=self._squares([]),
        )
        size = self._usual_size(rows["squares"].sum(), rows["noise"].sum())
        totals = rows.group_by("order").agg(
            pl.len().alias("rows"), pl.col("weight", "actual", "expected", "noise").sum()
        )
        return totals.sort("order").select(
            "rows", "weight", "actual", "expected", variance=size * pl.col("noise")
        )

    def _with_noise(self) -> pl.DataFrame:
        """``noise`` is how the variance of each row compares with the others, by the model."""
        frame = self.frame.select("actual", "expected", "weight")
        weight = frame["weight"].to_numpy()
        noise = weight * self.model.objective.variance(frame["expected"].to_numpy() / weight)
        return frame.with_columns(noise=pl.Series(noise))

    def _squares(self, keys: list[pl.Series]) -> pl.Series:
        """Squared misses, which add up to the variance. A customer's rows in a band count as one.
        """  # fmt: skip
        miss = self.frame.select(miss=pl.col("actual") - pl.col("expected"))
        if self._customers is None:
            return miss["miss"] ** 2
        alone = "row " + pl.int_range(pl.len()).cast(pl.String)
        named = miss.with_columns(
            *(key.alias(f"key {i}") for i, key in enumerate(keys)),
            customer=pl.coalesce(self._customers.cast(pl.String), alone),
        )
        together = pl.col("miss").sum().over(named.columns[1:])
        return named.select(pl.col("miss") * together).to_series()

    def _usual_size(self, squares: float, noise: float) -> float:
        """The variance of the data over that of the model's distribution.

        A count or a yes or no cannot vary less than its distribution, except by chance.
        """
        size = squares / noise if noise > 0 else 1.0
        return max(size, 1.0) if self.model.objective.name in ("poisson", "binary") else size

    def _tabulate(self, bands: dict[str, tuple[pl.Series, pl.Series]]) -> pl.DataFrame:
        """Totals, rates and ranges for each band, or for each pair of bands."""
        orders = [order.alias(f"order {i}") for i, (order, _) in enumerate(bands.values())]
        names = [names.alias(f"name {i}") for i, (_, names) in enumerate(bands.values())]
        rows = self._with_noise().with_columns(squares=self._squares([*orders, *names]))
        keys = [part.name for pair in zip(orders, names, strict=True) for part in pair]
        totals = (
            rows.with_columns(*orders, *names)
            .group_by(keys)
            .agg(pl.len().alias("rows"),
                 pl.col("weight", "actual", "expected", "squares", "noise").sum())
            .sort(keys)
        )  # fmt: skip
        # A band with few large results understates how much it varies, so allow at least what is
        # usual for the data.
        size = self._usual_size(totals["squares"].sum(), totals["noise"].sum())
        totals = totals.with_columns(
            total_variance=pl.max_horizontal("squares", size * pl.col("noise"))
        ).drop("squares", "noise", *(order.name for order in orders))
        shown = zip((name.name for name in names), bands, strict=True)
        totals = totals.rename(dict(shown))
        return self._add_rates(totals)

    def _add_rates(self, totals: pl.DataFrame) -> pl.DataFrame:
        given = (totals[n].to_numpy() for n in ("actual", "expected", "total_variance"))
        low, high = likely_totals(*given, signed=self._signed)
        if self.model.objective.name == "binary":
            high = np.minimum(high, totals["rows"].to_numpy())
        weight, expected = pl.col("weight"), pl.col("expected")
        ends = {"actual_rate_low": pl.Series(low), "actual_rate_high": pl.Series(high)}
        rates = totals.with_columns(**ends).with_columns(
            pl.col("actual_rate_low", "actual_rate_high").fill_nan(None) / weight,
            actual_rate=pl.col("actual") / weight,
            expected_rate=expected / weight,
        )
        ratios = {"ae": "actual_rate", "ae_low": "actual_rate_low", "ae_high": "actual_rate_high"}
        gaps = {"difference": "actual_rate", "difference_low": "actual_rate_low",
                "difference_high": "actual_rate_high"}  # fmt: skip
        rate = pl.col("expected_rate")
        rates = rates.with_columns(
            **{name: pl.when(expected > 0).then(pl.col(of) / rate) for name, of in ratios.items()},
            **{name: pl.col(of) - rate for name, of in gaps.items()},
        ).rename({"weight": "exposure"})
        made = ["exposure", "actual", "expected", "actual_rate", "expected_rate", *ratios]
        inside = pl.col(_INSIDE)
        return rates.select(pl.exclude(*made, *_INSIDE), *made, inside)

    def __repr__(self) -> str:
        summary = f"Tested {self.model.engine} on {self.name}: "
        open_decisions = self.model.meta.get("open_decisions", [])
        return "\n  ".join([summary + format_metrics(self.metrics), *open_decisions])


def _clear_misses(tables: dict[str, pl.DataFrame], ratio: bool) -> list[tuple[str, int]]:
    """The column and row of each clear miss, by the rule for chart titles, furthest first.

    All of the bands are judged together. With ten columns judged one at a time, a model that is
    right would often have a clear miss in one of them.
    """
    from modelling_toolkit.charts.words import find_misses

    value = "ae" if ratio else "difference"
    ranges = [value, f"{value}_low", f"{value}_high"]
    places = [(name, row) for name, table in tables.items() for row in range(table.height)]
    if not places:
        return []
    together = pl.concat([table.select(ranges) for table in tables.values()])
    found = find_misses(*together.get_columns(), none=1 if ratio else 0)
    return [places[i] for i in found.clear]


def _stray(
    table: pl.DataFrame, column: str, ratio: bool, furthest: int | None
) -> dict[str, Any] | None:
    """How far the bands of one column are from expected. ``furthest`` is its worst row."""
    if table.height < 2:
        return None
    variance, weight = table["total_variance"].to_numpy(), table["exposure"].to_numpy()
    if ratio:
        # As shares of what is expected, once the totals match. That error has its own headline.
        expected = table["expected"].to_numpy()
        overall = max(table["actual"].sum() / expected.sum(), 1e-12)
        found = typical_gap(table["ae"].to_numpy() / overall, variance / expected**2, expected)
    else:
        found = typical_gap(table["difference"].to_numpy(), variance / weight**2, weight)
    if found is None:
        return None
    value = "ae" if ratio else "difference"
    worst = {} if furthest is None else table.row(furthest, named=True)
    return {
        "feature": column, "bands": table.height, "typical_gap": found.size,
        "chance_low": found.low, "chance_high": found.high, "beyond": found.beyond,
        "chance": found.chance, "furthest": worst.get(column), value: worst.get(value),
    }  # fmt: skip


def _period_for(dates: pl.Series) -> str:
    """The shortest of month, quarter and year that is not too many, or less for short data."""
    counts = {every: dates.dt.truncate(every).drop_nulls().n_unique() for every in _PERIODS}
    if counts["1mo"] >= _FEWEST_PERIODS:
        return next((e for e in ("1mo", "1q") if counts[e] <= _MOST_PERIODS), "1y")
    return "1w" if counts["1w"] >= _FEWEST_PERIODS else "1d"


def _name_periods(periods: pl.Series, every: str) -> pl.Series:
    if every == "1q":
        quarter = "Q" + periods.dt.quarter().cast(pl.String)
        return quarter + " " + periods.dt.year().cast(pl.String)
    return periods.dt.strftime(_PERIODS[every])


def _calendar_groups(dates: pl.Series) -> pl.Series:
    """The first day of the month, quarter or year, whichever is the finest with few groups."""
    grouped = dates
    for every in ("1mo", "1q", "1y"):
        if grouped.n_unique() <= _MAX_DATES:
            return grouped
        grouped = dates.cast(pl.Date).dt.truncate(every)
    return grouped


def seen_in_fitting(model: Any, data: Dataset) -> list[str]:
    """A note if a model is tested on data it was fitted on, or nothing."""
    record = model.meta.get("record", {})
    if record.get("refit_of") and data.stage in ("train", "test", "holdout"):
        return [
            "note: This model was refitted on all the data. If that includes these rows, the "
            "results are better than new data would give. Quote those of the model before."
        ]
    if record.get("data_fingerprint") != data.fingerprint:
        return []
    return [
        "note: The model was fitted on this data, so these results are better than new data would "
        "give. Pass the test set from SplitData."
    ]


def check_holdout(model: Any, data: Dataset, final: bool) -> None:
    """Stop unless the holdout set is meant to be used, and record each use of it."""
    if data.stage != "holdout":
        return
    if not final:
        raise ValueError(
            "This is the holdout set, meant for one last check. Compare models on the test set, or "
            "pass final=True to go ahead."
        )
    path = settings.cache_dir / HOLDOUT_LOG
    entry = {
        "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "holdout": data.fingerprint,
        "model": model.fingerprint,
        "engine": model.engine,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
        uses = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    except OSError as error:
        announce(f"Could not record this use of the holdout: {error}")
        return
    models = {use["model"] for use in uses if use["holdout"] == data.fingerprint}
    announce(f"Holdout use recorded. It has now been used for {len(models)} model(s).")
