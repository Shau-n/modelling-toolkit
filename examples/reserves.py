"""Estimate what is still to be paid on past claims, by two methods, and explain the answer.

    uv run python examples/reserves.py

Data: a triangle used in many papers (Taylor and Ashe, 1983), typed in below. Mack (1993) gives a
chain ladder reserve of 18,680,856 and a standard error of 2,447,095, so you can check the answer.
"""

# %% Setup
import polars as pl
from example_data import save_chart

from modelling_toolkit import EstimateReserves, MakeTriangles, show

# Total paid so far. The years are labels, because the paper does not give them.
PAID = {
    2001: [357848, 1124788, 1735330, 2218270, 2745596, 3319994, 3466336, 3606286, 3833515, 3901463],
    2002: [352118, 1236139, 2170033, 3353322, 3799067, 4120063, 4647867, 4914039, 5339085],
    2003: [290507, 1292306, 2218525, 3235179, 3985995, 4132918, 4628910, 4909315],
    2004: [310608, 1418858, 2195047, 3757447, 4029929, 4381982, 4588268],
    2005: [443160, 1136350, 2128333, 2897821, 3402672, 3873311],
    2006: [396132, 1333217, 2180715, 2985752, 3691712],
    2007: [440832, 1288463, 2419861, 3483130],
    2008: [359480, 1421128, 2864498],
    2009: [376686, 1363294],
    2010: [344014],
}

rows = [
    {"year": year, "age": age, "paid": paid}
    for year, amounts in PAID.items()
    for age, paid in enumerate(amounts, start=1)
]
triangles = MakeTriangles(pl.DataFrame(rows), origin="year", age="age", paid="paid", name="claims")

# %% Every method that the data allows, checked against what happened in recent years
# With exposure= or a count of claims, there would be two more.
reserves = EstimateReserves(triangles)
show(reserves.summary)

# %% What each method did, why they differ, and what the range means
print(reserves.explain())
show(reserves.by_origin)

# %% An amount that would be enough three times in four
print(f"Enough 75% of the time: {reserves.percentile(75):,.0f}")
save_chart(reserves.plot(), "reserves")
save_chart(reserves.plot_development(), "reserves_development")
