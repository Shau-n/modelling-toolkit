"""EvaluateModel: actual vs expected, lift and ranking on data the model has not seen."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.charts.options import ChartOptions, Options
from modelling_toolkit.core.checks import expect_columns, expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.evaluation.bins import equal_bins, range_label
from modelling_toolkit.evaluation.coverage import QuantileEvaluation
from modelling_toolkit.models.metrics import summarise
from modelling_toolkit.models.model import Model, format_metrics
from modelling_toolkit.models.quantiles import QuantileModel

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart

HOLDOUT_LOG = "holdout_log.jsonl"
_MAX_EXACT_LEVELS = 20
_MAX_DATES = 24  # two years of months
_Z = 1.96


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
    if data.stage == "holdout":
        if not final:
            raise ValueError(
                "This is the holdout set, meant for one last check. Compare models on the test "
                "set, or pass final=True to go ahead."
            )
        _record_holdout_use(model, data)
    quantiles = isinstance(model, QuantileModel)
    evaluation = QuantileEvaluation(model, data) if quantiles else Evaluation(model, data)
    announce(repr(evaluation))
    return evaluation


class Evaluation:
    """Actual and expected values with ways to compare them.

    ``frame`` holds the data plus ``actual``, ``expected`` (both totals) and ``weight``.
    """

    def __init__(self, model: Model, data: Dataset) -> None:
        self.model = model
        self.name = f"{data.name} ({data.stage})"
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
        self.frame = frame.filter(usable)
        if self.frame.is_empty():
            raise ValueError("There are no rows with a target (and a positive exposure).")
        actual, expected, weights = (
            self.frame[n].to_numpy() for n in ("actual", "expected", "weight")
        )
        self.metrics = summarise(
            model.objective, actual / weights, expected / weights, weights, model.meta["mean"]
        )

    def ae_by(self, column: str, bins: int = 10) -> pl.DataFrame:
        """Actual vs expected by the values of any column, whether or not the model used it.

        Numeric columns with many values are cut into bins of equal exposure, and dates are
        grouped by month, quarter or year. The interval is an approximate 95% range for A/E from the
        spread of individual results.
        """
        return self._ae_by(column, bins).drop("squares")

    def _ae_by(self, column: str, bins: int) -> pl.DataFrame:
        expect_columns([column], self._features)
        values = self.frame[column]
        if values.dtype.is_numeric() and values.n_unique() > _MAX_EXACT_LEVELS:
            return self._tabulate(equal_bins(values, self.frame["weight"], bins), column)
        if values.dtype in (pl.Date, pl.Datetime):
            values = _calendar_groups(values)
        if values.dtype.is_numeric() or values.dtype.is_temporal():
            order = values.rank("dense")
        else:
            order = -pl.Series(self.frame["weight"]).to_frame("w").select(
                pl.col("w").sum().over(values.cast(pl.String).alias("level"))
            ).to_series()  # fmt: skip
        labels = values.cast(pl.String).fill_null("(missing)")
        return self._tabulate(order.fill_null(np.inf).cast(pl.Float64), column, labels)

    def ae_by_feature(self, bins: int = 10) -> pl.DataFrame:
        """``ae_by`` for every feature of the model in one table, with their names in ``feature``.

        ``stands_out`` marks a group that is further from what was expected than chance would
        explain, given how many groups there are.
        """
        parts = [
            self._ae_by(name, bins).rename({name: "level"}).with_columns(feature=pl.lit(name))
            for name in self.model.features
            if name in self._features
        ]
        table = pl.concat(parts)
        limit = NormalDist().inv_cdf(1 - 0.025 / table.height)
        # A group with few large results understates its own spread, so allow at least its share of
        # the spread of all rows.
        size = "rows" if self.model.objective.name == "gaussian" else "expected"
        share = pl.col(size) / pl.col(size).sum().over("feature")
        usual = share * pl.col("squares").sum().over("feature")
        margin = limit * pl.max_horizontal("squares", usual).sqrt()
        gap = (pl.col("actual") - pl.col("expected")).abs()
        return table.with_columns(stands_out=gap > margin).select(
            "feature", pl.exclude("feature", "squares")
        )

    def lift(self, bins: int = 10) -> pl.DataFrame:
        """Actual and expected rates in bins of equal exposure, from lowest to highest prediction.

        Rising actual rates show that the model ranks well. Actual close to expected in every
        bin shows that it is calibrated. ``lift`` is the actual rate over the average.
        """
        rate = self.frame["expected"] / self.frame["weight"]
        table = self._tabulate(equal_bins(rate, self.frame["weight"], bins), "bin")
        overall = self.frame["actual"].sum() / self.frame["weight"].sum()
        return table.drop("squares").with_columns(
            pl.int_range(1, table.height + 1).cast(pl.String).alias("bin"),
            lift=pl.col("actual_rate") / overall if overall else None,
        )

    def plot_ae(self, column: str, bins: int = 10, **options: Unpack[ChartOptions]) -> Chart:
        """Chart ``ae_by``, with exposure. ``options`` are those of every chart: see docs/charts.md.

        Numbers and dates go from left to right. Groups have a row each, largest first.
        """
        from modelling_toolkit.evaluation import plots

        table = self.ae_by(column, bins)
        dtype = self.frame.schema[column]
        ordered = dtype.is_numeric() or dtype.is_temporal()
        draw = plots.plot_actual_expected if ordered else plots.plot_actual_expected_groups
        words = self._words(options)
        title = f"Actual vs expected {words.pop('target')} by {words.pop('names').name(column)}"
        return draw(table, column, title=title, options=options, **words)

    def plot_lift(self, bins: int = 10, **options: Unpack[ChartOptions]) -> Chart:
        """Chart ``lift``. ``options`` are those of every chart: see docs/charts.md."""
        from modelling_toolkit.evaluation.plots import plot_actual_expected

        words = self._words(options) | {"weight": None}
        title = f"{words.pop('target')} by predicted level, low to high"
        words.pop("names")
        return plot_actual_expected(self.lift(bins), "bin", title=title, options=options, **words)

    def save_record(self, path: str | Path) -> Path:
        """Write a record of the data, the model and these results, for you to complete.

        It is a Markdown file with headings for what only you can say, such as the purpose, the
        limits and who checked it. An existing file is never replaced.
        """
        from modelling_toolkit.evaluation.record import write_record

        return write_record(self, Path(path))

    def _words(self, options: ChartOptions) -> dict[str, Any]:
        """What charts call things, using any readable names."""
        names = Options.read(options)
        target, exposure = names.name(self.model.target), self.model.exposure
        rate = f"{target} per {names.name(exposure)}" if exposure else f"Mean {target}"
        return {
            "names": names,
            "target": target,
            "rate": rate,
            "weight": names.name(exposure) if exposure else "Rows",
            "subtitle": f"{rate}, by the {names.name(self.model.engine)} model",
            "source": f"Data: {self.name}, {self.frame.height:,} rows",
        }

    def _tabulate(
        self, order: pl.Series, column: str, labels: pl.Series | None = None
    ) -> pl.DataFrame:
        frame = self.frame.select("actual", "expected", "weight").with_columns(
            order=order, squares=(pl.col("actual") - pl.col("expected")) ** 2
        )
        if labels is not None:
            named = pl.col("label").first()
            frame = frame.with_columns(label=labels)
            keys = ["order", "label"]
        else:
            values = self.frame[column] if column in self.frame.columns else frame["expected"]
            frame = frame.with_columns(value=values)
            low, high = pl.col("value").min(), pl.col("value").max()
            named = pl.struct(low=low, high=high).map_elements(range_label, pl.String)
            keys = ["order"]
        rows = pl.len()
        totals = (
            frame.group_by(keys)
            .agg(named.alias("name"), rows.alias("rows"), pl.col("weight").sum(),
                 pl.col("actual").sum(), pl.col("expected").sum(), pl.col("squares").sum())
            .sort(keys)
        )  # fmt: skip
        return _add_ratios(totals.rename({"name": column}).drop(keys), self.model).rename(
            {"weight": "exposure"}
        )

    def __repr__(self) -> str:
        summary = f"Tested {self.model.engine} on {self.name}: "
        open_decisions = self.model.meta.get("open_decisions", [])
        return "\n  ".join([summary + format_metrics(self.metrics), *open_decisions])


def _calendar_groups(dates: pl.Series) -> pl.Series:
    """The first day of the month, quarter or year, whichever is the finest with few groups."""
    grouped = dates
    for every in ("1mo", "1q", "1y"):
        if grouped.n_unique() <= _MAX_DATES:
            return grouped
        grouped = dates.cast(pl.Date).dt.truncate(every)
    return grouped


def _add_ratios(totals: pl.DataFrame, model: Model) -> pl.DataFrame:
    spread = pl.col("squares")
    if model.objective.name == "poisson":
        # A group with few claims understates its own spread, so allow at least Poisson noise.
        spread = pl.max_horizontal("squares", "expected")
    ratio = pl.col("actual") / pl.col("expected")
    margin = _Z * spread.sqrt() / pl.col("expected")
    usable = pl.col("expected") > 0
    return totals.with_columns(
        actual_rate=pl.col("actual") / pl.col("weight"),
        expected_rate=pl.col("expected") / pl.col("weight"),
        ae=pl.when(usable).then(ratio),
        ae_low=pl.when(usable).then(ratio - margin),
        ae_high=pl.when(usable).then(ratio + margin),
        squares=spread,
    )


def _record_holdout_use(model: Model, data: Dataset) -> None:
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
