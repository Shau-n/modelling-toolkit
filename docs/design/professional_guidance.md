# Australian professional guidance: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **The toolkit supports, and never claims, compliance.** Whether a standard applies depends on who is asking and
  why, which it cannot know. The guide says what is left to the user in every row.
- **Provisions keep one row for each method,** because no reserving method is called the best. The margin is a share
  taken from one set of simulations and applied to each.
- **`variation=` takes the user's own spread.** A triangle cannot show the risk that the model is wrong or that the
  world changes, and the chain ladder's range is known to be too narrow. The total is then lognormal.
- **Discounting needs paid triangles.** Incurred cost does not say when money leaves. Payments fall in the middle of a
  period. A tail goes in the period after the oldest age, which discounts a long one too little.
- **Sensitivities are few and fixed.** They change inflation, the tail, the averaging and the expected cost. The
  Bayesian model is not fitted again, because each fit takes seconds and its own range covers more.
- **Protected attributes are noted, not removed.** Using age can be lawful, and removing a column
  does not remove what stands in for it. It is a note and not a "Decision needed", because no argument settles it.
- **A model record never replaces a file,** because the user writes in it.
- **Left out:** reconciling two valuations, which needs the last one's basis, and an automatic test for stand-ins,
  because a pass would be read as proof. Existing functions show the figures.
