# Provisions

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

A [reserve](reserving.md) is an estimate of what is still to be paid on past claims. A provision is the amount an insurer
holds for it. The provision allows for investment returns before the money is paid (discounting), the cost of handling
claims, and a margin for risk. This guide covers three tasks:

- turn a reserve into a provision
- test its assumptions
- explain what changed since the last valuation.

## From a reserve to a provision

```python
reserves.provision(yields=[0.040, 0.041, 0.042], expenses=0.05)  # zero-coupon yields, by year ahead
reserves.sensitivity(yields=0.04)  # each reserve after one change at a time
```

`provision` discounts each year's payments, then adds claims handling expenses and a risk margin. The margin is the larger
of two amounts:

- the amount that makes the provision enough 75% of the time
- half a standard deviation.

This is the minimum in GPS 340, a prudential standard of the Australian regulator, APRA.

**Before you use it:**

- **The margin covers only the risk that this triangle shows.** A triangle is the table of past claims behind the
  reserve. To allow for the model being wrong or the world changing, pass your own standard deviation. `variation=0.15` is
  15% of the reserve.
- **It is for one class of business, before reinsurance and diversification.**
- **Discounting needs a triangle of paid claims.** Any tail (payments after the oldest age in the data) is taken as paid in
  the year after that age.
- **Write percentages as decimals, such as 0.04.** The exception is `level`, which is 75. Values that look mistyped are
  refused.
- **Sensitivities are examples, not limits.** They are not discounted unless you pass `yields`.

## What changed since the last valuation

```python
# The reserves you kept, or an estimate from the data without its latest period
previous = EstimateReserves(triangles.before(1))
reserves.reconcile(previous, yields=0.045, previous_yields=0.040)
```

For each method, `reconcile` splits the change into interest, expected payments, experience, basis, discount rates and new
periods. `shortfall` is how far the last estimate now looks too low.

- **`experience`** is the effect of new data, with the last assumptions kept.
- **`basis`** is the effect of new assumptions. It includes factors that moved because the data did.
- **Payments that differ from what was expected are shown separately.** Compare `actual_payments` with
  `expected_payments`.
- **`reserves.plot_reconciliation(previous)`** draws one method's change as a waterfall chart. The chart calls `basis` "New
  assumptions".
- **`before(1)` uses today's data,** so it misses corrections to past payments. Reserves that you kept do not.
- **Both sets of reserves need paid triangles.** The Bayesian method gives experience and basis as one figure.

[Australian guidance](professional_guidance.md) says which standards may apply, and what is left to you.
