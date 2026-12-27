"""Price reinsurance when large losses come with large expenses.

    uv run python examples/loss_and_expenses.py

Data: 1,500 US liability claims with their loss, claims expenses and policy limit (Frees and Valdez,
1998). The reinsurer pays losses from 250,000 to 1 million, and the same share of the expenses.
"""

# %% Setup
import polars as pl
from example_data import loss_and_expenses, save_chart

from modelling_toolkit import FitCopula, FitSeverity, LoadData, show

frame = loss_and_expenses()
claims = LoadData(frame, "Loss", name="liability claims")

# %% How do the two move together? 34 losses reached their limit, so could have been larger
copula = FitCopula(claims, ["Loss", "Expenses"], limits={"Loss": "Limit"})
show(copula.families)
save_chart(copula.plot(), "loss_and_expenses")
save_chart(copula.plot_spaces(), "loss_and_expenses_spaces")

# %% Does it fit where it matters, among the largest?
save_chart(copula.plot_tails(), "loss_and_expenses_tails")
show(copula.large_together())

# %% A curve for each on its own, so that simulated claims can be larger than any seen
spread = {
    "Loss": FitSeverity(claims, limit="Limit"),
    "Expenses": FitSeverity(LoadData(frame, "Expenses", name="expenses")),
}

# %% What the reinsurer pays for each claim
layer = (pl.col("Loss") - 250_000).clip(0, 750_000)
cost = {"loss": layer.mean(), "expenses": (layer / pl.col("Loss") * pl.col("Expenses")).mean()}
together = copula.simulate(1_000_000, spread)
apart = together.with_columns(pl.col("Expenses").shuffle(seed=1))
answers = [rows.select(**cost) for rows in (together, apart)]
show(pl.concat(answers).with_columns(claims=pl.Series(["with the copula", "if unrelated"])))
