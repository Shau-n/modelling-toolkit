"""CompareLinks: which link function suits a GLM of this target."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Unpack

import numpy as np
import polars as pl
from scipy.interpolate import CubicSpline

from modelling_toolkit.core.checks import expect_dataset
from modelling_toolkit.core.dataset import Dataset
from modelling_toolkit.core.settings import announce
from modelling_toolkit.models.fit import FitModel, usable_rows
from modelling_toolkit.models.links import SHARES, power_of
from modelling_toolkit.models.model import Model

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.charts.options import ChartOptions

POWERS = (-0.5, -0.25, "log", 0.25, "root", 0.75, "identity")
CLOSE = 3.841  # the 95% point of chi-squared with one degree of freedom
_FEWEST_FOR_RANGE = 4  # powers that a curve needs


def CompareLinks(
    train: Dataset,
    links: Sequence[str | float] | None = None,
    *,
    objective: str = "auto",
    tweedie_power: float = 1.5,
    params: dict[str, Any] | None = None,
) -> LinkComparison:
    """Fit the same GLM with several links, and see which one the data prefers.

    The link is the scale on which effects add up. With "log" they multiply, and with "identity"
    they add. Powers of the mean lie between and beyond the two, as Box-Cox powers do for a
    transform.

    Args:
        train: the training set from ``SplitData``.
        links: the default is seven powers from -0.5 to "identity", or "logit", "probit" and
            "cloglog" for a yes or no.
        objective, tweedie_power, params: as in ``FitModel``.
    """
    expect_dataset(train, "CompareLinks")
    options = {"objective": objective, "tweedie_power": tweedie_power}
    fit = _quietly(FitModel)
    usual = fit(train, "glm", params=params, **options)
    if links is None:
        links = SHARES if usual.objective.name == "binary" else POWERS
    models, failed = {}, {}
    for link in links:
        chosen = usual.objective.with_link(link).link
        try:
            models[chosen] = fit(train, "glm", params={**(params or {}), "link": link}, **options)
        except FloatingPointError as error:
            failed[chosen] = str(error)
    models.setdefault(usual.objective.link, usual)
    compared = LinkComparison(train, models, failed)
    announce(repr(compared))
    return compared


class LinkComparison:
    """How well each link fits, on the rows that the models were fitted to.

    * ``table``: ``behind`` is how much worse each link fits than the best, in units of chance: a
      gap under about 4 is not clear. ``explained`` is the share of deviance removed
    * ``best_power``, ``low`` and ``high``: the power that fits best, with its 95% range
    * ``models``: the fitted model for each link
    * ``plot()`` draws the comparison

    All links have the same number of effects, so the training rows are a fair test.
    """

    def __init__(self, train: Dataset, models: dict[Any, Model], failed: dict[Any, str]) -> None:
        self.models = models
        self.name, self.target = train.name, next(iter(models.values())).target
        self.objective = next(iter(models.values())).objective.with_link(None)
        self.n_rows = next(iter(models.values())).meta["n_rows"]
        explained = {link: model.metrics["deviance_explained"] for link, model in models.items()}
        self.best = max(explained, key=explained.get)
        frame = usable_rows(train)
        model = models[self.best]
        weight = np.ones(frame.height)
        if model.exposure is not None:
            weight = frame[model.exposure].cast(pl.Float64).to_numpy()
        actual = model.actual(frame).to_numpy() / weight
        expected = model.score(frame, per_unit=True)[0].to_numpy()
        noise = 1.0
        if self.objective.name != "binary":
            squares = weight * (actual - expected) ** 2 / self.objective.variance(expected)
            noise = float(squares.sum() / max(frame.height - model.terms.height, 1))
        deviance = {
            link: model.metrics["deviance"] * weight.sum() / noise for link, model in models.items()
        }
        least = min(deviance.values())
        is_power = self.objective.name != "binary"
        self.table = pl.DataFrame({
            "link": [str(link) for link in models],
            "power": [float(power_of(link)) if is_power else None for link in models],
            "explained": list(explained.values()),
            "behind": [found - least for found in deviance.values()],
            "usual": [link == self.objective.link for link in models],
        }, schema_overrides={"power": pl.Float64}).sort("behind", maintain_order=True)  # fmt: skip
        self.best_power, self.low, self.high = self._find_power()
        self.notes = [f"{link} was left out. {reason}" for link, reason in failed.items()]

    def curve(self) -> pl.DataFrame | None:
        """``behind`` for every power between those tried, or None if there are too few."""
        known = self.table.drop_nulls("power").sort("power")
        if known.height < _FEWEST_FOR_RANGE:
            return None
        power = np.linspace(known["power"][0], known["power"][-1], 601)
        behind = CubicSpline(known["power"], known["behind"])(power)
        return pl.DataFrame({"power": power, "behind": behind - behind.min()})

    def _find_power(self) -> tuple[float | None, float | None, float | None]:
        """The best power, and those the data cannot tell from it. None is beyond those tried."""
        curve = self.curve()
        if curve is None:
            return None, None, None
        power, behind = curve["power"].to_numpy(), curve["behind"].to_numpy()
        inside = np.flatnonzero(behind <= CLOSE)
        low = None if inside[0] == 0 else float(power[inside[0]])
        high = None if inside[-1] == len(power) - 1 else float(power[inside[-1]])
        return float(power[behind.argmin()]), low, high

    @property
    def usual_is_fine(self) -> bool:
        """Whether the usual link fits about as well as any."""
        return bool(self.table.filter("usual")["behind"][0] <= CLOSE)

    def plot(self, **options: Unpack[ChartOptions]) -> Chart:
        """How far each link is behind the best. The options are in docs/charts.md."""
        from modelling_toolkit.models.link_plots import plot_links

        return plot_links(self, options=options)

    def __repr__(self) -> str:
        lines = [f"Links for a {self.objective.name} GLM of {self.target}, {self.n_rows:,} rows"]
        for row in self.table.iter_rows(named=True):
            gap = "best of these" if row["behind"] == 0 else f"{row['behind']:,.1f} behind"
            usual = ", the usual link" if row["usual"] else ""
            lines.append(f"  {row['link']}: explains {row['explained']:.2%}, {gap}{usual}")
        if self.best_power is not None:
            low = "below those tried" if self.low is None else f"{self.low:.2f}"
            high = "above those tried" if self.high is None else f"{self.high:.2f}"
            lines.append(f"  best power {self.best_power:.2f} ({low} to {high})")
        table = self.table
        usual = table.filter("usual").row(0, named=True)
        if self.usual_is_fine:
            lines.append(f"  {usual['link']} fits about as well as any, so keep it.")
        else:
            gain = table["explained"].max() - usual["explained"]
            lines.append(
                f"  {self.best} fits clearly better than {usual['link']}, and explains "
                f"{100 * gain:.2f} points more. Check that it holds on the test set."
            )
        return "\n".join([*lines, *(f"  note: {note}" for note in self.notes)])


def _quietly(function: Any) -> Any:
    """Run a step without its messages, because it is one of many."""
    from modelling_toolkit.core.settings import settings

    def run(*args: Any, **kwargs: Any) -> Any:
        said, settings.verbose = settings.verbose, False
        try:
            return function(*args, **kwargs)
        finally:
            settings.verbose = said

    return run
