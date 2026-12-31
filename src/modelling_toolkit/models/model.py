"""The fitted Model: predict on new data, inspect, save and load."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl

from modelling_toolkit.charts.options import ChartOptions, Options
from modelling_toolkit.core.cache import Artefact, read_frame, run_stage, this_system
from modelling_toolkit.core.checks import as_frame
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.models.distribution import Distribution
from modelling_toolkit.models.encoding import Encoding, encode
from modelling_toolkit.models.engines import find_engine
from modelling_toolkit.models.features import WORDS, Feature, add_features
from modelling_toolkit.models.objectives import Objective, as_numbers
from modelling_toolkit.models.parts import open_parts, predict_stages
from modelling_toolkit.models.spatial import surface_effect
from modelling_toolkit.models.tails import predict_corrected
from modelling_toolkit.models.words import describe_words

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart

CODE = ("core", "data", "models", "transforms")
FILE_VERSION = 1


class Model:
    """A fitted model that carries everything it needs to score raw data."""

    def __init__(self, key: str, meta: dict[str, Any], terms: pl.DataFrame, state: bytes) -> None:
        self.fingerprint = key
        self.meta = meta
        self.terms = terms
        self.engine: str = meta["engine"]
        self.target: str = meta["target"]
        self.exposure: str | None = meta["exposure"]
        self.objective = Objective(meta["objective"], meta["power"], meta.get("link"))
        self.encoding = Encoding(meta["numeric"], meta["categorical"])
        self._state = state

    @classmethod
    def from_artefact(cls, artefact: Artefact) -> Model:
        """A model from its saved result."""
        terms = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
        return cls(artefact.key, artefact.meta, terms, artefact.blob)

    @property
    def features(self) -> list[str]:
        """The columns that the model uses."""
        return self.encoding.features

    @property
    def added_features(self) -> list[str]:
        """Features made by ``params={"features": ...}``, which also accepts this list."""
        return [Feature.from_dict(item).name for item in self.meta.get("added", [])]

    @property
    def words(self) -> pl.DataFrame:
        """The effect of each word in features such as "words of notes", largest first.

        Effects are before the link: with a log link, 0.1 adds about 10%. They were learned from the
        text alone, so they do not allow for other features.
        """
        return describe_words(self.meta.get("added", []), WORDS)

    @property
    def parts(self) -> list[Model]:
        """The models inside one such as "glm then xgboost", in order. Empty if it is one model.

        Each has its own ``terms`` and charts. The first in a chain is a complete model. A later one
        is a correction, so its predictions are multipliers for counts and amounts.
        """
        return open_parts(self)

    @property
    def tuned(self) -> dict[str, Any]:
        """Settings chosen by ``+ tuning``, to pass back as ``params``. Empty if none were."""
        return (self.meta.get("tuning") or {}).get("params", {})

    @property
    def monotone(self) -> dict[str, str]:
        """The features held to one direction, to pass back as ``monotone``."""
        return self.meta.get("monotone") or {}

    def plot_tuning(self, **options: Unpack[ChartOptions]) -> Chart:
        """Whether ``+ tuning`` helped: each trial beside the defaults, and the second check.

        ``options`` are the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.models.tuning import list_trials
        from modelling_toolkit.models.tuning_plots import plot_trials

        names = Options.read(options)
        engine, tuning = names.name(self.engine), self.meta.get("tuning")
        return plot_trials(
            list_trials(tuning), tuning["check"], kept=not tuning["params"], engine=engine,
            target=names.name(self.target), options=options,
            source=f"Model: {engine}, tuned on {self.meta['n_rows']:,} rows",
        )  # fmt: skip

    @property
    def metrics(self) -> dict[str, float | None]:
        """Statistics on the training data. Use ``EvaluateModel`` for unseen data."""
        return self.meta["training_metrics"]

    @property
    def interactions(self) -> pl.DataFrame:
        """The two-way interactions added to the model, in order.

        ``explained`` is the share of deviance each one adds on rows it was not learned from, with
        an approximate 95% range. ``terms`` has their relativities.
        EBM finds pairs in its own way, and does not say how much each one explains.
        """
        schema = {"first": pl.String, "second": pl.String, **dict.fromkeys(
            ("explained", "low", "high"), pl.Float64)}  # fmt: skip
        return pl.DataFrame(self.meta["info"].get("interactions", []), schema)

    def predict(self, data: Dataset | pl.DataFrame | Any, *, per_unit: bool = False) -> pl.Series:
        """Expected target for each row.

        The data can be a Dataset or a raw polars or pandas frame. Absent columns, missing values
        and unseen categories are handled and announced.

        Args:
            data: rows to score.
            per_unit: return the rate per unit of exposure, not the expected total.
        """
        if not isinstance(data, Dataset):
            expected, notes = self.score(as_frame(data), per_unit)
        else:

            def compute() -> tuple[pl.DataFrame, dict[str, Any]]:
                values, notes = self.score(data.frame, per_unit)
                return values.to_frame(), {"notes": notes}

            wrapper = find_engine(self.engine)
            libraries = wrapper.depends_on
            inputs = [self.fingerprint, data.fingerprint, per_unit, wrapper.source]
            artefact = run_stage("predict", inputs, compute, code=CODE, libraries=libraries)
            frame = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
            expected, notes = frame["expected"], artefact.meta["notes"]
        for note in notes:
            announce(f"Scoring: {note}")
        return expected

    def refit(self, data: Dataset, *, force: bool = False) -> Model:
        """This model fitted again on all of the data, for use once testing is finished.

        It keeps the engine, settings and seed, and the features, pairs and tuning that were found,
        so it is the model you tested, fitted on more data. Engines combined with "then" or "and"
        search for pairs inside them again.

        Args:
            data: the data before it was split, such as ``build.data``, or a newer extract.
            force: ignore the cache.
        """
        from modelling_toolkit.models.refit import refit

        return refit(self, data, force)

    def predict_parts(
        self, data: Dataset | pl.DataFrame | Any, *, per_unit: bool = False
    ) -> pl.DataFrame:
        """What each model inside this one expects, and the final prediction, for each row.

        For a chain, a column such as "then xgboost" is the prediction after that correction, so the
        correction is its ratio to the column before. Any limit shows only in ``expected``.

        Args:
            data: rows to score.
            per_unit: return rates per unit of exposure, not expected totals.
        """
        frame = data.frame if isinstance(data, Dataset) else as_frame(data)
        stages = predict_stages(self, frame)
        if not per_unit and self.exposure in frame.columns:
            exposure = frame[self.exposure].cast(pl.Float64, strict=False)
            stages = stages.with_columns(pl.all() * exposure)
        return stages.with_columns(expected=self.predict(data, per_unit=per_unit))

    def chance_above(self, data: Dataset | pl.DataFrame | Any, amount: float) -> pl.Series:
        """The chance that each row's total is more than ``amount``, such as more than 1 claim.

        It needs a model with " + tails", which checks the distribution and corrects it if needed.
        Rows with no exposure have no chance.
        """
        saved = self.meta.get("distribution")
        if not saved:
            raise ValueError(
                "The distribution of this model was not checked. Fit it with ' + tails'."
            )
        frame = data.frame if isinstance(data, Dataset) else as_frame(data)
        mean = self.predict(data, per_unit=True).to_numpy()
        weight = np.ones(len(mean))
        if self.exposure in frame.columns:
            weight = frame[self.exposure].cast(pl.Float64, strict=False).fill_null(0).to_numpy()
        chance, some = np.full(len(mean), float(amount < 0)), weight > 0
        spread = Distribution.from_dict(self.objective, saved)
        chance[some] = spread.chances(amount / weight[some], mean[some], weight[some])[2]
        return pl.Series("chance_above", chance)

    def place_effect(self, frame: pl.DataFrame) -> pl.Series:
        """What ``+ spatial`` adds at each row's location, such as one row for each postcode.

        It is a relativity to the average place, or an amount to add if the target can be negative.
        """
        saved = self.meta.get("spatial")
        if not saved:
            raise ValueError("This model has no surface. Fit it with ' + spatial'.")
        inputs, _ = encode(frame.select(saved["columns"]), self.encoding)
        effect = surface_effect(saved, inputs.numeric)
        if self.objective.link == "identity":
            effect = effect * self.meta["scale"]
        else:
            effect = np.exp(effect)
        return pl.Series("place_effect", effect)

    def plot_places(
        self,
        data: Dataset | pl.DataFrame | Any = None,
        *,
        by: str | None = None,
        areas: Any = None,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """A map of what ``+ spatial`` adds at each place. Save it as .html to search and zoom.

        Args:
            data: rows with a location, such as the training set or a list of postcodes. Without
                it, the map shows the places that the surface was built on, up to 200.
            by: the column that names each place, such as "postcode". With ``areas``, it is their
                property that does.
            areas: shapes to shade instead of dots: the path of a GeoJSON file, its contents, or a
                geopandas table. Each takes the average of the places inside it.
            options: the same for every chart. See docs/charts.md.
        """
        from modelling_toolkit.models import place_plots
        from modelling_toolkit.models.places import place_effects

        table, places = place_effects(self, data, by, areas)
        source = f". Data: {data.name}" if isinstance(data, Dataset) else ""
        return place_plots.plot_places(self, table, places, source, options=options)

    def score(self, frame: pl.DataFrame, per_unit: bool = False) -> tuple[pl.Series, list[str]]:
        """``predict`` for a table, without the cache. Returns the notes, not announcing them."""
        added = [Feature.from_dict(item) for item in self.meta.get("added", [])]
        inputs, notes = encode(add_features(frame, added), self.encoding)
        rate = predict_corrected(
            self.meta.get("tails"), self.meta.get("spatial"), find_engine(self.engine),
            self._state, inputs, self.encoding, self.objective,
        )  # fmt: skip
        expected = pl.Series("expected", rate * self.meta["scale"] * self.meta["balance"])
        if per_unit or self.exposure is None:
            return expected, notes
        if self.exposure not in frame.columns:
            return expected, [*notes, f"No {self.exposure} column, so 1 was assumed for each row."]
        exposure = frame[self.exposure].cast(pl.Float64, strict=False)
        return (expected * exposure).alias("expected"), notes

    # --- Charts. ``options`` are the same for every chart. See docs/charts.md ---

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """The same as ``plot_importance``."""
        return self.plot_importance(**options)

    def plot_importance(self, **options: Unpack[ChartOptions]) -> Chart:
        """Which features matter most, as ranked bars."""
        from modelling_toolkit.models import effects, plots

        return plots.draw_importance(self, *effects.importance(self), options)

    def plot_effect(
        self,
        feature: str,
        data: Dataset | pl.DataFrame | Any = None,
        **options: Unpack[ChartOptions],
    ) -> Chart:
        """What a feature does to the prediction, with other features equal.

        Models made of factors ("glm", "gam", "ebm" and "iblm") draw their own relativities. For any
        other engine, pass ``data``, such as the training set. The effect is then worked out from
        predictions on it (accumulated local effects), which also lets you compare engines.
        """
        from modelling_toolkit.models import effects, plots

        effects.check_feature(self, feature)
        read = Options.read(options)
        if data is None:
            if self.engine == "iblm":
                return self.plot_corrections(feature, **options)
            found, source = effects.own_effect(self, feature), ""
        else:
            data, source = effects.read_data(data)
            found = effects.local_effect(self, feature, data, read.highlight)
        return plots.draw_effect(found, plots.Words.of(self, read, source), options=options)

    def plot_interaction(
        self, first: str | None = None, second: str | None = None, **options: Unpack[ChartOptions]
    ) -> Chart:
        """The extra effect of two features together, as a heatmap. The default is the strongest."""
        from modelling_toolkit.models import effects, plots

        return plots.draw_pair(self, effects.pair_effect(self, first, second), options)

    def plot_corrections(
        self, feature: str | None = None, **options: Unpack[ChartOptions]
    ) -> Chart:
        """What the GLM inside an "iblm" model misses. The default is the feature it misses most."""
        from modelling_toolkit.models import effects, plots

        return plots.draw_corrections(self, *effects.corrections(self, feature), options)

    def plot_prediction(
        self, row: pl.DataFrame | dict[str, Any] | Any, **options: Unpack[ChartOptions]
    ) -> Chart:
        """Why one row got its prediction, step by step from a typical row.

        Works for models made of factors: "glm", "gam", "ebm" and "iblm". Pass one row, such as
        ``test.frame[0]``, or a dictionary of its values.
        """
        from modelling_toolkit.models import effects, plots

        return plots.draw_prediction(self, *effects.explain_row(self, row), options)

    def actual(self, frame: pl.DataFrame) -> pl.Series:
        """The target as numbers, with the class being predicted as 1."""
        return as_numbers(frame[self.target], self.meta["positive_class"])

    def save(self, path: str | Path) -> Path:
        """Write the model to a single file that ``LoadModel`` reads on any machine."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_bytes())
        return path

    def to_bytes(self) -> bytes:
        """What ``save`` writes."""
        terms, file = io.BytesIO(), io.BytesIO()
        self.terms.write_parquet(terms)
        header = {"version": FILE_VERSION, "fingerprint": self.fingerprint, "meta": self.meta}
        with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("model.json", json.dumps(header))
            archive.writestr("terms.parquet", terms.getvalue())
            archive.writestr("state.bin", self._state)
        return file.getvalue()

    def __repr__(self) -> str:
        meta = self.meta
        per = f" per unit of {self.exposure}" if self.exposure else ""
        settings = ", ".join(
            f"{name}={value:.4g}" for name, value in meta["info"].items() if np.isscalar(value)
        )
        lines = [
            f"Model {self.engine} ({self.objective.name}): {self.target}{per}, "
            f"{len(self.features)} features, {meta['n_rows']:,} rows",
            *([f"  {settings}"] if settings else []),
            f"  on its own training rows: {format_metrics(self.metrics)}",
        ]
        return "\n".join([*lines, *(f"  note: {note}" for note in meta["notes"])])


def LoadModel(path: str | Path) -> Model:
    """Read a model written by ``save``, such as one from ``FitModel`` or ``MultiplyModels``."""
    model = read_model(Path(path).read_bytes(), str(path))
    fitted_on = model.meta.get("system")
    if fitted_on not in (None, this_system()):
        announce(
            f"{Path(path).name} was fitted on {fitted_on}. It predicts the same here, but fitting "
            f"it again on {this_system()} may give a slightly different model."
        )
    return model


def read_model(content: bytes, name: str) -> Model:
    """The model in the bytes that ``to_bytes`` gave. ``name`` is for messages."""
    from modelling_toolkit.models.multiply import PriceModel
    from modelling_toolkit.models.quantiles import QuantileModel

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        header = json.loads(archive.read("model.json"))
        if header["version"] != FILE_VERSION:
            raise ValueError(f"{name} uses model file version {header['version']}, not supported.")
        terms = pl.read_parquet(io.BytesIO(archive.read("terms.parquet")))
        meta = header["meta"]
        kind = QuantileModel if meta["objective"] == "quantile" else Model
        kind = PriceModel if meta.get("multiplied") else kind
        return kind(header["fingerprint"], meta, terms, archive.read("state.bin"))


def format_metrics(metrics: dict[str, float | None]) -> str:
    """The three statistics to read first. The ``metrics`` attribute has them all."""
    shown = {
        "explains {:.1%}": metrics["deviance_explained"],
        "A/E {:.3f}": metrics["actual_vs_expected"],
        "normalised Gini {:.3f}": metrics["gini_normalised"],
    }
    return ", ".join(text.format(value) for text, value in shown.items() if value is not None)
