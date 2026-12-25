"""Did a law work? Measure one change in three ways.

    uv run python examples/seat_belt_law.py

Britain made front seat belts compulsory on 31 January 1983. The rear seats were not covered. The
same steps suit a new price or claims rule.
"""

# %% Setup
import polars as pl
from example_data import british_road_casualties, save_chart

from modelling_toolkit import ForecastSeries, LoadData, MeasureChange, show

LAW = "1983-02-01"
casualties = british_road_casualties()
data = LoadData(casualties, "casualties", time="month", name="casualties")

# %% 1. The front seats alone: their trend and seasons before the law, carried on
front = casualties.filter(pl.col("seat") == "front").select("month", "casualties")
front_data = LoadData(front, "casualties", time="month", name="front seats")
alone = MeasureChange(front_data, LAW, objective="tweedie")  # "tweedie" gives a percentage
save_chart(alone.plot(), "seat_belts_effect")

# %% 2. A second opinion: the front seats against the rear
against_rear = MeasureChange(data, LAW, affected={"seat": "front"}, objective="tweedie")

# %% 3. A third: would a forecast made just before the law have seen it coming?
before = front.filter(pl.col("month") < pl.lit(LAW).str.to_date())
expected = ForecastSeries(LoadData(before, "casualties", time="month", name="before the law"))
compared = expected.table.join(front, left_on="period", right_on="month")
show(compared)
save_chart(expected.plot(), "seat_belts_forecast")
total = compared["casualties"].sum() / compared["forecast"].sum() - 1

# %% All three find a clear fall. They differ in size, and the reason matters
for name, found in {"front seats alone": alone, "against the rear": against_rear}.items():
    print(f"{name}: {found.effect:+.0%} ({found.low:+.0%} to {found.high:+.0%})")
print(f"against the forecast: {total:+.0%} in the first year")
# Casualties in the rear rose after the law. If some people moved to the back to avoid the belt, the
# law changed the comparison group too, and the second answer is too large. No method can see that.
# Someone who knows the subject has to ask.
