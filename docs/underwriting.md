# Underwriting referrals and limits

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

`RecommendTerms` says which cases an underwriter should look at and why, and can suggest a limit for each.
**It never recommends declining a case.** That decision, and what to do with a referral, stay with a person.

```python
from modelling_toolkit import FitModel, RecommendTerms

model = FitModel(train)  # as in the README
terms = RecommendTerms(model, train, new_policies)

terms.table  # a row for each case: refer, reasons, expected, second_opinion and gap
terms.summary  # how many cases each reason refers
RecommendTerms(model, train, test).stability()  # where predictions are least reliable
```

On 135,603 French motor policies:

```
Recommendations for 135,603 cases: refer 6,840 (5.0%), comparing xgboost with gam
  models disagree if one says 2.09 times the other or more
  models disagree: 6,750 (5.0%)
  unlike the training data: 105 (0.1%)
  The rest passed these checks, which is not a decision to accept them.
```

## Why a case is referred

| Reason | Example | Change it with |
| --- | --- | --- |
| Another kind of model disagrees, by 1.5 times or more | `gam says 0.44 times the expected` | `max_gap`, `second` |
| Few training rows are like it, in any one feature | `only 21 training rows have VehAge near 38` | `min_alike` |
| It costs more than you allow | `expected 5,200 is above 5,000` | `max_expected` |
| The premium is too low for it | `expected cost is 83% of premium` | `premium`, `max_loss_ratio` |
| The exposure or premium is missing | `Premium is missing or not above zero` | |

The last three only apply if you set them or the data needs them. A cost or loss ratio is where many insurers
would decline. Here it is a referral with the numbers beside it.

The second model is a GAM, or XGBoost if yours is a GLM or GAM. It is fitted for you and cached. If over 5% of
training rows are 1.5 times apart, the gap that counts as disagreeing rises until 5% are, as it did here.
"Few" is under 30 training rows, or under 0.2% of a training set smaller than 15,000.

## Limits

With a model of the **number** of claims and a [severity curve](claim_sizes.md), each case also gets a limit:

```python
severity = FitSeverity(claims)
terms = RecommendTerms(
    frequency,
    train,
    new_policies,
    severity=severity,
    limits=[50_000, 100_000, 250_000, 1_000_000],
    premium="Premium",
    max_loss_ratio=0.7,
)
```

- **Each case gets the highest limit its premium supports:** the one where expected claims times the average
  claim up to that limit stay within `max_loss_ratio`, and within `max_expected` if you set it. If even the
  lowest limit costs too much, there is none, and the case is referred.
- **A limit needs at least 10 larger claims in your data** (`min_claims_above`). Beyond that, its cost comes
  from the shape of the curve and not from claims.
- **The premium is taken as fixed.** If yours rises with the limit, compare limits with
  [`severity.factors`](claim_sizes.md#factors) instead.
- **Claim sizes are the same for everyone.** Limits differ only by claim frequency and premium. For how claim
  sizes differ, see [Quantiles](quantiles.md).

## Where predictions stop being reliable

`stability()` lists the values of each feature where the models disagree most. For French motor, brand new
cars come first:

| Feature | Value | Training rows | Models disagree | Typical gap |
| --- | --- | --- | --- | --- |
| `VehAge` | 0 | 34,681 | 39% | 1.87 |
| `Region` | R43 | 810 | 11% | 1.39 |
| `BonusMalus` | 61 to 71 | 35,369 | 10% | 1.36 |

Plenty of rows does not mean reliable: there are 34,681 new cars. New petrol cars of one
brand (B12) claim about three times as often as its new diesels, and five times as often as other new cars.
XGBoost finds that, and a GAM without interactions cannot.

## How far to trust it

We simulated claims on four public portfolios, so that the true cost was known, and trained on 15,000 rows.
"Badly wrong" means more than 1.5 times too high or too low:

| XGBoost's prediction is | Share of cases | Badly wrong |
| --- | --- | --- |
| Referred, because the GAM disagrees | 3% | 45% |
| Referred, because few rows are like it | 6% | 24% |
| Not referred | 91% | 8% |

- **Most bad predictions are not referred.** These two checks caught 26% of them. The rest look like any other.
- **It says less with more data.** With 200,000 training rows from French motor, 8% to 13% of cases where the models disagreed
  most were badly wrong, against about 2% to 5% of the others.
- **A disagreement does not say which model is right.** On the French policies above, where they disagreed,
  actual claims were 10% to 21% above XGBoost's and far from the GAM's. `CompareModels` shows the same for
  your data, as double lift.
- **It only sees your data.** Fraud, or a hazard that none of your columns describe, will pass every check.
- **Reasons can point to sensitive features,** such as age, sex or postcode. Check that you may act on them.
