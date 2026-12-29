# Preparing policies and claims: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

For contributors. The [guide](../preparing.md) explains how to use what is described here.

These steps were chosen from the code that the [tour](../../examples/toolkit_tour.ipynb) had to write by hand.

## Claims and time covered

- **An event belongs to the period with its date.** The time covered includes the first day and not the day that cover
  stops. An event on that last day goes to the last period, because that is how a loan that ends by default is recorded.
  An early version counted events at both ends of a period, and found 42,719 claims on the loans in place of 42,350.
- **`as_at` has no default.** Policies often end in the future, so the latest date in the data is not when it was extracted.
- **Late reports reduce exposure, and do not increase claims.** The number of claims reported so far then still follows a
  Poisson distribution, with the right weight. Scaled-up claims would look more certain than they are.
- **The share reported comes from Lynden-Bell (1971).** Each day of delay is judged only on claims that had time to show
  it. This is the chain ladder by day, without a triangle.
- **It is learned before the split, and that is safe.** It uses how long reports take, given that there was a claim. It
  does not use how many claims there were, or any feature.
- **A delay is used only if 30 claims had time to show it.** One very late report among the oldest claims would otherwise move every share.

## Outcomes within a fixed time

- **Recent rows are left out by their start date alone.** Keeping those that had already ended would add only positives.
- **Another kind of ending counts as 0,** because the question is whether this ending came within the time.
- **Years are calendar years,** so 5 years from 1 July 2020 is 1 July 2025. Dividing days by 365.25 moved 7 of 550,333
  loans across the line.

## One split for several tables

- **Membership comes first, then dates.** Dates alone would fail if the second table has its own dates, such as the date
  of a claim. An identifier is used only if each value is in one part, so a policy with a row for each year falls back to
  dates.
- **Rows that the first table does not have** go by date, or else by the same hash of the identifier.
- **It wins over keeping repeats together,** because the first table has already settled where each policy is.

## Features that shift

When a split is by date, `SplitData` names features where more than 25% of rows have moved between training and test.

- **The measure is a share of rows:** the least that would have to change for one set to look like the other. For numbers
  it is the Kolmogorov-Smirnov distance, and for groups half of the total change in shares. The gap that chance would
  give is subtracted.
- **How the limit was chosen.** On three datasets with dates, a GLM was fitted with and without each feature. The table
  shows how far the test A/E moved without it:

  | Dataset | Features above 25% | Change in A/E | Largest change from any other feature |
  | --- | --- | --- | --- |
  | SBA loans | Interest rate (38%) | 0.25 | 0.07 |
  | Workers compensation | First estimate (32%), weekly pay (27%) | 0.71, 0.06 | 0.04 |
  | Bank marketing | Month (72%), contact type (47%), day (26%), three others (31%) | 1.62, 0.95, 0.39, up to 0.04 | 0.02 |

  So it finds the features that matter, and some that do not. On six random splits of public data the largest move was
  3%, so chance does not trigger it.
- **It is only a message, and nothing is dropped.** The interest rate was the best single feature of the loans. The answer was to
  use the margin over the market rate.
- **The target is not used,** so this gives nothing away about the test results.

## Amounts

- **Inflation is never estimated.** A trend in the average claim mixes prices with a changing mix of claims. The CAS
  monograph on GLMs (Goldburd, Khare and others, 2020) also treats trend and development as steps before the model.
- **The target is scaled, and not the exposure.** For the average claim, the exposure is the number of claims, and that
  sets how much each row counts. A cost of $5,000 in old money is no less certain than one in new money.
- **Real costs rise by more than prices.** On 100,000 simulated workers compensation claims from 1988 to 2006, A/E on the
  later years was 1.53. Allowing for 4% a year in cost and pay made it 1.42. The rest was not inflation at that rate.
- **It runs before `CleanData`,** so that every part and every fold has amounts in the same money.

## One price from two models

- **It holds the two models, and not a new fit.** The price is exactly their product.
- **What a price explains needs the right average.** On the business loans, the average chance for each loan times the
  average loss for each dollar was 2.7%, but the true average price was 1.2%, because large loans claim less often.
  Measured against the wrong one, the price seemed to explain 26%. The correct figure is 21%, about the same as the single model.
- **A GLM for each part and one GLM of the cost did equally well** on French motor claims. They explained 5.4% and 5.5% of
  the variation, and both had an A/E of 0.927. The two parts say why a price is high.
- **Deviance uses a Tweedie distribution with power 1.5,** as `FitModel` does for costs, so that it can be compared with a
  single model.
- **Two exposures are refused.** Claims for each year times loss for each dollar has no single unit.
- **`plot_residuals` is refused.** The product does not assume a distribution, so there is nothing to check.
