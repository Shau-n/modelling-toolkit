"""Price a limit, a deductible and a large loss loading from a list of losses.

    uv run python examples/large_losses.py

Data: 2,167 Danish fire losses above 1 million kroner. Amounts are in millions.
"""

# %% Setup
from example_data import danish_fires, save_chart

from modelling_toolkit import FitSeverity, LoadData, show

# Losses below 1 million were never recorded. Saying so stops the fit from treating them as absent.
losses = LoadData(danish_fires(), "loss", name="fires")
severity = FitSeverity(losses, deductible=1)

# %% How large could one loss be? "claims_above" shows how much data is behind each answer
show(severity.large_claims())
save_chart(severity.plot(), "fire_losses")

# %% Factors for each limit and deductible, against a limit of 5 million with a deductible of 1
show(severity.factors([5, 10, 25, 50], deductibles=[1, 2, 5]))

# %% If you model losses capped at 10 million, multiply by this to put the rest back
show(severity.factors([None], base_limit=10, deductibles=[1]))
