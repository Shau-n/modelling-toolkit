# Australian professional guidance

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

This page lists the Australian rules and guidance that may apply to work done with the toolkit, and the parts of the
toolkit that help. **Using it does not make work compliant.** You decide what applies, and you sign the work. This is
not legal advice.

Read on 25 and 26 December 2026, by AI, and checked by a second AI review. The clauses cited from PS 302, PG 1,
GPS 340, the new CPS 320 and the Privacy Principles were matched to the documents, and the insurance sections of
the Sex, Age and Disability Discrimination Acts were read in the compilations linked below. **The Racial
Discrimination Act was read only through the Institute's guidance.** Check a clause at its source before you cite it.

PS and PG are the Actuaries Institute's professional standards and practice guidelines. APRA is the Australian Prudential
Regulation Authority, and GPS and CPS are its prudential standards. ASIC is the Australian Securities and Investments
Commission.

## What applies

**Mandatory, where it applies to you:**

| Source | Applies to | Matters here because |
| --- | --- | --- |
| [Code of Conduct](https://content.actuaries.asn.au/resources/resource-ce6yyqn64sx3-2093352434-60195), 1 July 2025 | All Institute members | Work must be competent and careful, and communicated appropriately |
| [PS 302](https://content.actuaries.asn.au/resources/resource-ce6yyqn64sx3-2093352434-55724), October 2024 | Members valuing general insurance claims for regulators or accounts. Internal valuations only if agreed with the client (1.1.9) | Inflation, discounting, expenses, experience, uncertainty and documentation |
| [GPS 340](https://www.apra.gov.au/standards/gps-340), 1 July 2023 | APRA-regulated general insurers | How insurance liabilities are valued, and the smallest risk margin |
| [CPS 320](https://www.apra.gov.au/standards/cps-320), 1 July 2026. [New version](https://www.apra.gov.au/system/files/2026-07/Prudential%20Standard%20CPS%20320%20Actuarial%20and%20Related%20Matters%20-%20clean%20%282%29.pdf) from 1 January 2027 | APRA-regulated insurers and their Appointed Actuary | Reports cover data, methods, key limits, experience and whether premiums are adequate |
| Age, Disability, Racial and Sex Discrimination Acts, and state laws | Anyone who prices or decides | See [pricing](#pricing-and-protected-attributes) |
| [Australian Privacy Principles 1.7 to 1.9](https://www.oaic.gov.au/__data/assets/pdf_file/0021/269013/APP-1.7-1.9-Transparency-Obligation-Fact-Sheet.PDF), 10 December 2026 | Organisations under the Privacy Act | Privacy policies must describe automated decisions that significantly affect people. Assessing eligibility for insurance is an example. The fact sheet does not say whether setting a premium is |

**Good practice, not binding in itself:**

| Source | Matters here because |
| --- | --- |
| [PG 1, General Actuarial Practice](https://content.actuaries.asn.au/resources/resource-ce6yyqn64sx3-2093352434-59455), March 2020 | Model governance, sensitivity and documentation, for pricing as well as reserving. Consider explaining significant departures (1.2.3) |
| [AI and discrimination in pricing and underwriting](https://content.actuaries.asn.au/resources/resource-ce6yyqn64sx3-2093352434-17914), December 2022, with the Human Rights Commission | Evidence for protected attributes, other columns that can reveal them (proxies), and testing |
| [Considerations for AI adoption](https://content.actuaries.asn.au/resources/resource-ce6yyqn64sx3-2093352434-61449), August 2026 | Testing extremes and not only averages, monitoring, and human control |
| [APRA letter on AI](https://www.apra.gov.au/apra-letter-to-industry-on-artificial-intelligence-ai), 30 April 2026 | APRA expects an inventory of AI uses, monitoring, and people involved in high-risk decisions. It rests on standards that do bind |
| [ASIC REP 838](https://download.asic.gov.au/media/ntqd1uth/rep838-published-11-august-2026.pdf), August 2026 | None of the five insurers explained the key factors behind a car premium in quotes or renewal notices. Four did so in a separate guide |

The Institute lists no standard for general insurance pricing, so the Code and PG 1 are the starting point.
A [revised General Insurance Code of Practice](https://www.clydeco.com/en/insights/2026/11/beyond-compliance)
went to ASIC in October 2026, and we found no approval yet.

## Reserving

| Guidance | In the toolkit | Left to you |
| --- | --- | --- |
| Allow for claims inflation, even without discounting (PS 302, 10.2.1 and 10.2.4) | `inflation=` for `average_cost`, with a note if it is zero. The other methods continue past inflation without showing it | The rate, and whether the past is a fair guide |
| Record the discounting approach (PS 302, 10.2.2). Use Commonwealth Government yields that match the payments (GPS 340, 30) | `provision(yields=)` | The yields, and claims reported only as incurred cost |
| Include claims handling expenses (GPS 340, 9), or say if indirect ones are left out (PS 302, 10.4.1) | `provision(expenses=)` | The rate |
| Hold the greater of 75% sufficiency and half a standard deviation above the mean (GPS 340, 15 and 23) | `provision()` takes the larger of the two | Risks the triangle does not show, through `variation=`, and diversification between classes |
| Test key assumptions, and say that the tests are not limits (PS 302, 12.1.4 and 12.1.5) | `sensitivity()`, with `yields=` for the discount rate | Whether these are reasonable changes for your class |
| Compare actual with expected (PS 302, 8.1) | `check`, and A/E in the summary. They compare with what each method would have said, not your last report | Your previous basis, and the reasons |
| Reconcile to the previous valuation, by cause (PS 302, 13.2.1 and 13.3) | `reconcile(previous)` splits the change into payments, experience, basis and discount rates | Why they changed, reserves from incurred cost, and a hindsight review of premium liabilities (13.2.3) |
| Results gross and net of recoveries, by class (PS 302, 11.2.1). Premium liabilities (GPS 340, 8) | One set of triangles at a time | Recoveries, reinsurance and premium liabilities |

The margin is not an AASB 17 risk adjustment, which rests on what the insurer requires for bearing the risk.

## Pricing and protected attributes

`LoadData` notes features whose names suggest one of these. It goes by name only, so it misses codes, other
names and other attributes, such as those in state laws.

- **No insurance exemption in federal law:** race and national origin, marital or relationship status, pregnancy,
  breastfeeding, sexual orientation, gender identity, intersex status and family responsibilities. **Data that
  shows a difference does not make their use lawful.** Superannuation has rules of its own.
- **Sex** has a limited exemption ([section
  41](https://www.legislation.gov.au/C2004A02868/2025-11-01/2025-11-01/text/original/epub/OEBPS/document_1/document_1.html),
  November 2025). The terms must rest on actuarial or statistical data that is reasonable to rely on, and be reasonable
  given that data. **If a client asks in writing, the insurer must give them the data or let them inspect and copy it.**
  Keep it in a form that you can hand over.
- **Age** has one too ([section
  37](https://www.legislation.gov.au/C2004A01302/2026-07-01/2026-07-01/text/original/epub/OEBPS/document_1/document_1.html),
  July 2026), and so does **disability** ([section
  46](https://www.legislation.gov.au/C2004A04426/2026-10-08/2026-10-08/text/original/epub/OEBPS/document_1/document_1.html),
  October 2026). Without such data, and if none can reasonably be obtained, other relevant factors may be enough. For
  age, the Human Rights Commission can require the source of the data (section 54).
- **Leaving a column out may not be enough,** because other columns can act as a proxy for it. A postcode or a map
  surface might do so. Keep the column in the file but out of the model, and look:

```python
build = BuildModel("motor.csv", target="Claims", exclude=["Cost", "Sex"])
build.results.ae_by("Sex")  # expected_rate: do prices differ? ae: do claims support the difference?

BuildModel("motor.csv", target="Sex", exclude=["Claims", "Cost"])  # can the other columns tell?
```

A difference is not proof of discrimination, and no difference is not proof of its absence. Take advice.

**To explain a premium,** `glm` and `gam` give a relativity for each factor in `model.terms`. For boosted
models, `terms` holds importance, which does not explain one customer's price.

## Records and checks

```python
build.results.save_record("motor_record.md")
```

This writes the data, what was left out and why, settings, versions, results and any
protected columns to one file. Headings marked "To complete" are for the purpose, limits, monitoring and
sign-off. It helps with PG 1, 2.10 and 2.14, which look for enough detail for another actuary to follow the work, and a
check by someone who did not build the model. It covers one model from `FitModel`, not reserves or quantiles.

## Other areas

| Area | What to watch |
| --- | --- |
| [Large losses](claim_sizes.md) | Its ranges cover the fit only. It is not a catastrophe model, and does not allow for events that affect many policies |
| [Copulas and totals](dependence.md) | There is rarely enough data to show how risks move together at the 1 in 200 level. Report the answer under more than one copula |
| [Forecasting](forecasting.md) | It continues the past. State what you assume about price, mix and inflation |
| [Possible causes](causes.md) and [changes](change.md) | Suggestions are not evidence of a cause. Do not use them alone to justify a rating factor |
| [Private engines](engines.md), `kumo`, `tabicl` and `tabfm` | You are responsible for understanding a model someone else trained, and its limits. The licence of `tabfm` rules out commercial decisions and client work |
| Monitoring | Run [`check_drift`](testing.md#checking-a-new-period) on each new period. Nothing runs by itself or raises an alert |
