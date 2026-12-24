"""Predict who will take up a bank's offer, and find out why the first answer is too good.

    uv run python examples/bank_marketing.py

The same model is fitted three times. Each time, it is told something that the data cannot show.
Results are printed, and charts go to examples/output/.
"""

# %% Setup
import polars as pl
from example_data import bank_marketing, save_chart

from modelling_toolkit import BuildModel

calls = bank_marketing()
summary = []


def run(label, frame, **known):
    """Build a model with whatever is known about the columns, and note how it did."""
    print(f"\n=== {label} ===")
    build = BuildModel(frame, "subscribed", name="bank", **known)
    metrics = build.results.metrics
    scores = {name: metrics[name] for name in ("deviance_explained", "actual_vs_expected")}
    summary.append({"version": label, "model": build.comparison.best, **scores})
    return build.results


# %% 1. No help. Read the "strongest alone" line: how long the call lasted comes first
run("Defaults", calls)

# %% 2. The length of a call is only known once it is over, so it cannot help choose whom to call
random_split = run("Without call length", calls, exclude="call_seconds")
save_chart(random_split.plot_lift(), "bank_lift_random_split")

# %% 3. The bank says the calls are in date order. A random split mixes past and future calls
# Numbering the rows and naming that as the time column makes the test set the later calls, which is
# how the model would be used.
in_order = calls.with_row_index("call_number")
by_date = run("Tested on later calls", in_order, exclude="call_seconds", time="call_number")
save_chart(by_date.plot_lift(), "bank_lift_later_calls")
print(by_date.ae_by("month"))

# %% What each piece of knowledge changed
# The last row is the one to believe. The bank's campaigns changed over time, so patterns from
# earlier calls carry over poorly, and no choice of model fixes that.
print("\nTest results:")
with pl.Config(fmt_str_lengths=40, tbl_width_chars=100):
    print(pl.DataFrame(summary))
