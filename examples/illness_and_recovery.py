"""Follow patients who get worse, recover and die, and see what a Markov chain misses.

    uv run python examples/illness_and_recovery.py

Data: a Danish trial of prednisone against a placebo for cirrhosis of the liver, from 1962 to 1974
(Andersen and others, 1993). A disability claim, or a loan in arrears, has the same shape.
"""

# %% Setup
from example_data import liver_trial, save_chart

from modelling_toolkit import FitMarkov, MakeTransitions, show

stretches = liver_trial()  # a row for each stretch of time in one state, in years

# %% Rates of each move, and what follows from them
moves = MakeTransitions(
    stretches, subject="patient", time="start", stop="stop", state="clotting", next="next",
    period="year", states=["normal", "low", "died"], name="cirrhosis trial",
)  # fmt: skip
chain = FitMarkov(moves)
show(chain.moves)
show(chain.matrix(5))
save_chart(chain.plot_moves(), "illness_moves")

# %% Does it depend on more than the present state?
print(chain.explain())

# %% Allow for rates that change with time since the trial began
timed = FitMarkov(moves, changes_at=[0.25, 1, 3])
save_chart(timed.plot_rates(), "illness_rates_by_time")

# %% What happened next to those with low clotting after a year, against both chains
# What happened needs no assumption that only the present state matters. The chains do, and expect
# far more of them to have recovered by year 4. Those who were ill longest recover least.
show(chain.past_from("low", at=1).tail(3))
show(timed.past_from("low", at=1).tail(3))
save_chart(timed.plot_past("low", at=1), "illness_from_low")

# %% Did the treatment matter?
show(chain.check_by("treatment"))

# %% What a year with low clotting costs, for 100 new patients over 10 years
show(timed.value({"low": 1_000}, {("low", "died"): 5_000}, yields=0.04, periods=10,
                 start={"normal": 50, "low": 50}))  # fmt: skip
