# Worked examples

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Each is a full analysis of public data in one short file. Run one from the main folder, or a cell at a time
in VS Code:

```bash
uv sync --all-extras  # once, for everything the examples use
uv run python examples/first_model.py
```

Data is downloaded once to `audit/data/`, and charts go to `examples/output/`. Each takes about a minute
or less the first time, except `motor_pricing.py`, which takes a few, and the notebook, which takes about 25. After that, results come from the cache.

## Start here

| Example | What it shows |
| --- | --- |
| [`first_model.py`](first_model.py) | One call from raw data to a tested model, and three things to do with it |
| [`defaults_or_more.py`](defaults_or_more.py) | **When the defaults are enough.** Six kinds of extra effort did not beat the default GLM |
| [`toolkit_tour.ipynb`](toolkit_tour.ipynb) | **Everything, on one dataset.** A notebook that uses every engine, response and chart on 1.6 million US loan guarantees. Its results are saved in it, so you can read it without running it |

## One area

| Example | Guide | What it shows |
| --- | --- | --- |
| [`reserves.py`](reserves.py) | [Reserving](../docs/reserving.md) | Two methods on a famous triangle, matching the published answer |
| [`large_losses.py`](large_losses.py) | [Claim sizes](../docs/claim_sizes.md) | Prices for limits and deductibles, and a large loss loading |
| [`loss_and_expenses.py`](loss_and_expenses.py) | [How risks move together](../docs/dependence.md) | Reinsurance of expenses that rise with the loss, which costs seven times what it would if they were unrelated |
| [`fire_capital.py`](fire_capital.py) | [Capital and ruin](../docs/ruin.md) | How much capital a book of large fires needs, and which reinsurance is worth its cost |
| [`customer_churn.py`](customer_churn.py) | [Survival](../docs/survival.md) | How long customers stay, and a model whose average hid an effect that turned around |
| [`illness_and_recovery.py`](illness_and_recovery.py) | [Moves between states](../docs/markov.md) | What a Markov chain gets right for ill patients, and where it expects twice as many to recover |
| [`house_prices.py`](house_prices.py) | [Location](../docs/spatial.md) | How much of XGBoost's lead a GLM recovers with a map |
| [`bank_marketing.py`](bank_marketing.py) | [Data](../docs/data.md) | How one leaked column makes a poor model look excellent |

## Several methods together

| Example | What it combines | What it shows |
| --- | --- | --- |
| [`motor_pricing.py`](motor_pricing.py) | Frequency, claim cost, large loss loading | A price for each policy, checked on unseen ones |
| [`choosing_factors.py`](choosing_factors.py) | [Possible causes](../docs/causes.md), models without each column, A/E | Two factors that can each be dropped, but not both |
| [`claim_triage.py`](claim_triage.py) | Average cost, [quantiles](../docs/quantiles.md), [claim sizes](../docs/claim_sizes.md) | What a claim will cost, how bad it could be, and a date that made the first answer 17% too low |
| [`seat_belt_law.py`](seat_belt_law.py) | [Measure a change](../docs/change.md) in two ways, and a [forecast](../docs/forecasting.md) | Three answers to one question, and why they differ |

## What they have in common

These habits gave the best results, and apply to your own data too:

1. **Start with the defaults,** and read what they print. A note or a "Decision needed" is usually worth more
   than a better model.
2. **Compare everything with the simplest option.** `mean` is in every comparison for this reason.
3. **Add one thing at a time,** and keep it only if the gap is clear.
4. **Ask an important question in two ways.** Where the answers differ, find out why before you use either.
5. **Look at groups and dates, not only the total.** A total can be right because two errors cancel.
