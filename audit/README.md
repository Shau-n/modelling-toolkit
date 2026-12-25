# Public dataset audit

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Runs the toolkit with no overrides on 104 public datasets, so that its automatic decisions are
tested on data its builders did not choose. The datasets are the OpenML
[regression](https://www.openml.org/s/353) and [classification](https://www.openml.org/s/99)
benchmark suites, less five files over 45 MB, plus French motor claims.

```bash
uv run python audit/public_data.py
```

The first run downloads the data to `audit/data/`, which git ignores. On GitHub, the
audit runs when the toolkit's code or package versions change, and is not a required check. GitHub
keeps a copy of the data, so OpenML is contacted again only after about a week without a run.

## What fails it

| Check | Passes when |
| --- | --- |
| Crashes | None. A `ValueError` from `FitModel` counts as a clear refusal, not a crash |
| Classes | No classification dataset is modelled as an amount |
| Decisions | Exposure, time, group, exclusions, objective and misread columns match `baseline.json` |
| Scores | Test deviance explained is within 0.02 of `baseline.json` |
| Downloads | At least 90% of the datasets are available, with the expected checksums |

The report also counts the columns that OpenML's curators marked as not for modelling. Many are
alternative targets that no statistic would reveal, so compare that count over time instead of
expecting zero.

## When it fails

If a change is a mistake, fix the toolkit. If it is an improvement, run the audit with
`--update-baseline` and commit `baseline.json` in the same pull request, saying why each decision
changed. Shaun approves baseline changes. Broken rules fail whatever the baseline says.
