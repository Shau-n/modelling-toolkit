"""How much capital a book of large fire risks needs, and what reinsurance would save.

    uv run python examples/fire_capital.py

Data: 2,167 Danish fire losses above 1 million kroner over 11 years. Amounts are in millions.
"""

# %% Setup
from example_data import danish_fires, save_chart

from modelling_toolkit import EstimateRuin, FitSeverity, LoadData, show

# These covers only pay for fires above 1 million, so smaller ones are not missing from the data
losses = LoadData(danish_fires(), "loss", name="fires")
severity = FitSeverity(losses)

# %% Capital for a 1 in 200 chance of ruin, if no fire can cost more than 500 million
book = {"claims_per_year": 2167 / 11, "loading": 0.2, "limit": 500}
ruin = EstimateRuin(severity, **book)
save_chart(ruin.plot(), "fire_ruin")

# %% A hundred futures. The sudden drops show that one or two large fires do the damage
save_chart(ruin.plot_paths(), "fire_futures")

# %% Reinsurance above each retention, if it costs 40% more than the claims it covers
options = {"retentions": [None, 100, 50, 25, 10], "reinsurance_loading": 0.4}
show(ruin.compare_retentions(**options))
save_chart(ruin.plot_retentions(**options), "fire_reinsurance")

# %% A harsher year for everyone, such as a drought. The claim rate then moves by 20%
EstimateRuin(severity, **book, years=1, variation=0.2)
