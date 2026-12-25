# Reserving: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

- **Reserving is not an engine and is not cached.** It works on triangles, not rows, and takes under
  five seconds. Its results match the published ones for the RAA and Taylor-Ashe triangles, and those of the
  `chainladder` package, which is not a dependency because it brings pandas and scikit-learn.
- **Dated periods count back from the valuation date,** so years end in June for data to June. Calendar
  years would leave the last one part-complete, which the chain ladder reads as low cost.
- **No reserving method is called the best.** On 173 US triangles, Bornhuetter-Ferguson with the data's
  own average was closer than the chain ladder half the time, on paid and on incurred cost.
- **The Bayesian reserving model joins two by Meyers** (CAS monographs 1 and 8): a change in settlement
  speed, and a link between neighbouring years. On older paid data, the link alone left 13% of
  outcomes below its 5% level, and the two together left 3%. It is sampled
  here in NumPy, with the linear terms integrated out, so it needs no PyMC or Stan. He developed his on data from 1988 to
  1997, and the results for 1998 to 2007 are from data he did not use.
- **It needs nine periods.** With seven or fewer, a few extreme simulations pulled its average to 1.3 times
  the outcome or more. With 20 it takes 20 seconds and had not settled.
- **Reserving ideas tried and left out,** in December 2026:
  - *Claim-by-claim reserving* (Richman and Wüthrich, 2026, arXiv 2603.11660). On 168,000 French fire and damage claims valued
    in 6 to 8 different years, linear models of each claim were hardly closer than the incurred chain ladder (1.4% average error against 1.5%), and
    XGBoost was worse (5.4%).
  - *Averaged factors on a log scale* and *blends of the chain ladder with Cape Cod* moved the typical error by at most 0.3
    points on 348 US triangles, in either direction.
  - *Neural networks* need many insurers' triangles to train on, and tuning mattered more than their design
    (Risks 14(7), 162).
