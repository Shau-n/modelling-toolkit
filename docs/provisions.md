# Provisions

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Turn a [reserve](reserving.md) into a provision, test its assumptions, and explain what moved since the last valuation.

## From a reserve to a provision

```python
reserves.provision(yields=[0.040, 0.041, 0.042], expenses=0.05)  # one yield for each year ahead
reserves.sensitivity(yields=0.04)  # each reserve after one change at a time
```

`provision` discounts each year's payments, adds claims handling expenses and a margin. The margin is the
larger of what is enough 75% of the time and half a standard deviation, as APRA's GPS 340 sets for the minimum.

- **The margin only knows this triangle.** Pass `variation=0.15` to use your own standard deviation, as a share
  of the reserve, that allows for the model being wrong or the world changing.
- **It is for one class, before reinsurance and diversification.**
- **Discounting needs a paid triangle.** A tail is taken as paid in the year after the oldest age.
- **Write percentages as 0.04,** except `level`, which is 75. Values that look typed the wrong way are refused.
- **Sensitivities are examples, not limits.** Without `yields`, they are not discounted.

## Since the last valuation

```python
# The reserves you kept, or an estimate from the data without its latest period
previous = EstimateReserves(triangles.before(1))
reserves.reconcile(previous, yields=0.045, previous_yields=0.040)
```

For each method this splits the change into interest, expected payments, experience, basis, discount rates and
new periods. `shortfall` is how far the last estimate now looks too low.

- **`experience`** keeps the last assumptions and changes only the data. **`basis`** is the effect of new
  assumptions, including factors that moved because the data did.
- **Payments that differ from plan are separate:** compare `actual_payments` with `expected_payments`.
- **`reserves.plot_reconciliation(previous)`** draws one method's change as a waterfall. It calls `basis` "New
  assumptions".
- **`before(1)` uses today's data,** so it misses corrections to past payments. Reserves you kept do not.
- **Both need paid triangles.** The Bayesian model gives experience and basis together.

[Australian guidance](professional_guidance.md) says which standards may apply, and what is left to you.
