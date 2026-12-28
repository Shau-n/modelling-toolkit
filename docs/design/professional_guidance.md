# Australian professional guidance: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [guide](../professional_guidance.md) explains the terms.

- **The toolkit supports, and never claims, compliance.** Whether a standard applies depends on who is asking and why,
  which it cannot know. Every row of the guide's tables says what is left to the user.
- **Provisions keep one row for each method,** because no reserving method is called the best. The risk margin is
  worked out as a share from one set of simulations, then applied to each method.
- **`variation=` lets the user enter their own standard deviation.** A triangle cannot show the risk that the model is
  wrong or that the world changes, and the chain ladder's range is known to be too narrow. The total is then
  lognormal.
- **Discounting needs paid triangles.** Incurred cost does not say when money leaves. Payments fall in the middle of a
  period. A tail is taken as paid in the period after the oldest age. For a long tail, this discounts too little.
- **Sensitivities are few and fixed.** They change inflation, the tail, the averaging and the expected cost. The
  Bayesian model is not fitted again, because each fit takes seconds, and its own range covers more than these changes
  do.
- **Protected attributes are noted, not removed.** Those without an insurance exemption get a stronger note, which
  never says that evidence is enough. Using age can be lawful, and removing a column does not remove other columns
  that carry the same information. It is a note and not a "Decision needed", because no option in the code could
  settle it.
- **A model record never replaces a file,** because the user writes in it.
- **A reconciliation applies the last valuation's assumptions to today's data.** The difference that this leaves is
  called experience, and the rest of the change is called basis. New factors that only follow new data count as basis,
  as PS 302 (13.3) says. For Bornhuetter-Ferguson, experience is therefore only in the payments. The Bayesian model
  cannot hold its assumptions fixed, so its two parts stay together.
- **Left out:** an automatic test for columns that stand in for a protected one, because people would read a pass as
  proof. Existing functions show the figures.
