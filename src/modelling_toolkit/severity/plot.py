"""Draw the share of claims above each amount, with the fitted curve and its range."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from modelling_toolkit.charts.axes import log_axis
from modelling_toolkit.charts.chart import Chart, draws
from modelling_toolkit.charts.marks import area_look, band, dot_look, dots, key, line, line_look
from modelling_toolkit.charts.marks import mark as reference
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.words import number

if TYPE_CHECKING:
    from modelling_toolkit.severity.fit import Severity

_POINTS = 200
_FURTHER = 10  # draw the curve to amounts ten times rarer than the largest claim
_SHADE = 0.18


@draws
def plot_severity(severity: Severity, *, options: Options) -> Chart:
    """Both scales are logs, so that large claims show and a heavy tail is a straight line."""
    meta = severity.meta
    seen = severity.observed.filter(pl.col("share_above") > 0)
    rarest = 1 / (meta["n_claims"] * _FURTHER)
    # The smallest 1% of claims would stretch the chart and say little about cost.
    low = max(severity.quantile(0.01), float(seen["amount"].min()))
    amounts = np.geomspace(low, severity.quantile(1 - rarest), _POINTS)
    fitted = np.array([severity.share_above(amount) for amount in amounts])
    bottom, top = severity.range_above(amounts)
    seen = seen.filter(seen["amount"] >= low)
    # Points evenly spread along the scale, so that a large file stays quick to draw.
    picked = np.unique(np.searchsorted(seen["amount"], np.geomspace(low, seen["amount"].max(), 80)))
    seen = seen[picked[picked < seen.height].tolist()]

    target = options.name(meta["target"])
    chart = Chart(
        options,
        title=f"How often {target} is above each amount",
        subtitle="Share of claims above, both scales log. The shaded range is 95%",
        source=f"Data: {meta['name']}, {meta['n_claims']:,} claims",
        reads="A falling curve with a shaded range, over dots for the claims in the data",
        table=pl.DataFrame({"amount": amounts, "share_above": fitted, "low": bottom, "high": top}),
    )
    panel, colours = chart.panels[0], chart.palette
    band(chart, panel, amounts, np.maximum(bottom, rarest / 10), top, colours.expected,
         strength=_SHADE)  # fmt: skip
    line(chart, panel, amounts, fitted, colours.expected)
    dots(chart, panel, seen["amount"], seen["share_above"], colours.actual, size=5)
    log_axis(panel, "x", low, amounts[-1])
    log_axis(panel, "y", rarest, 1.5, one_in=True)
    if meta["large_from"] is not None:
        reference(chart, panel, meta["large_from"], f"Large, above {number(meta['large_from'])}")
    key(chart, panel, [("Claims", dot_look(colours.actual)),
                       ("Fitted", line_look(colours.expected)),
                       ("95% range", area_look(colours.expected, _SHADE))])  # fmt: skip
    for amount, share in seen.select("amount", "share_above").iter_rows():
        curve = max(severity.share_above(amount), 1e-300)
        chart.tip(
            panel, amount, share, [f"Above {number(amount)}",
            f"Claims in the data: 1 in {number(1 / share)}", f"Fitted: 1 in {number(1 / curve)}"],
        )  # fmt: skip
    panel.set_xlabel(target)
    panel.set_ylabel("Share of claims above")
    return chart
