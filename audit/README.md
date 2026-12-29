# Public dataset audit

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

The audit runs the toolkit on 104 public datasets, with no settings changed. It tests the toolkit's automatic decisions on
data that its builders did not choose. The datasets are French motor claims, plus two benchmark collections from OpenML:
[regression](https://www.openml.org/s/353) and [classification](https://www.openml.org/s/99). Five files over 45 MB are left
out.

**Run the audit before you merge a change to automatic decisions or defaults.** You can run it on GitHub or on your computer.

- **On GitHub,** choose Actions > Public dataset audit > Run workflow, then choose your branch.
- **On your computer,** run this command. The first run downloads the data to `audit/data/`, which git ignores:

  ```bash
  uv run python audit/public_data.py
  ```

The audit also runs on GitHub every Monday, and opens an issue if it fails. It does not run on pull requests. There, the
reference tests compare small models instead.

## What fails it

| Check | Passes when |
| --- | --- |
| Crashes | None. A `ValueError` from `FitModel` counts as a clear refusal, not a crash |
| Classes | No classification dataset is modelled as an amount |
| Decisions | Exposure, time, group, exclusions, objective and misread columns match `baseline.json` |
| Scores | Test deviance explained is within 0.02 of `baseline.json` |
| Downloads | At least 90% of the datasets are available, with the expected checksums |

The report also counts the columns that OpenML's curators marked as not for modelling. Many are alternative targets, and no
statistic would reveal that. So compare the count over time, and do not expect zero.

## When it fails

The cause is one of the changes merged since the last run that passed.

- **If the change is a mistake,** fix the toolkit.
- **If it is an improvement,** run the audit with `--update-baseline`. Then open a pull request with the new `baseline.json`,
  and say why each decision changed. Shaun approves changes to the baseline.
- **If a rule is broken,** such as a crash, the audit fails whatever the baseline says.
