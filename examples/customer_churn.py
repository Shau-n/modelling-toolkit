"""How long customers stay, who leaves sooner, and how sure the answer is.

    uv run python examples/customer_churn.py

Data: 7,032 customers of a telephone company, 73% of whom had not left when it was taken.
"""

# %% Setup
from example_data import save_chart, telephone_customers

from modelling_toolkit import (
    CleanData,
    CompareSurvival,
    EstimateSurvival,
    EvaluateSurvival,
    FitSurvival,
    MakeLifetimes,
    SplitData,
    show,
)

customers = MakeLifetimes(telephone_customers(), time="tenure", ended="churn", name="customers")

# %% Look first, with no model. An average of the months so far would be far too short
curve = EstimateSurvival(customers, by="contract")
show(curve.mean_time())
save_chart(curve.plot(), "churn_curves")

# %% Which model predicts customers it has not seen?
train, test, holdout = SplitData(CleanData(customers))
comparison = CompareSurvival(train, ["cox", "weibull", "xgboost"])

# %% Hazard ratios are the easiest to explain
cox = FitSurvival(train)
save_chart(cox.plot(), "churn_effects")

# %% It says that some effects change. Customers who pay more leave less at first, and more later
save_chart(cox.plot_over_time("monthly_charges"), "churn_charges_over_time")

# %% Test the best model on new customers. Each group should follow its dashed line
best = comparison.fit()
results = EvaluateSurvival(best, test)
save_chart(results.plot(), "churn_test")

# %% What to expect from customers who are still here, given the months they have stayed
staying = test.frame.filter(test.frame["ended"] == "ongoing").head(5)
show(best.predict(staying, at=12, passed="time"))
