# The report: design choices

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../../README.md).

These notes record why this part works as it does, for people who change the code. You do not need them to use the
toolkit. The [chart guide](../charts.md) shows how to make a report.

`build.report(path)` is in `report.py`, which chooses what to show. `write_report` in `charts/html.py` lays it out.

- **The report answers questions in the order a reader asks them:** is the model any good, is it right, where is it
  wrong, what does it do, and what is it built on. Every chart sits under its question.
- **The summary and the charts use one rule for misses.** `explain`, the ranking of features and the report judge
  the bands of all features together. `plot_ae` on its own judges only the bands it draws, so with nine
  features it can name a miss that the summary says is chance. In a report, such a chart gets a plain title.
  On French motor data this happened for drivers aged 47 to 50 (A/E 1.15).
- **It has no options for what to include.** To choose the charts yourself, use `write_page`.
- **Lists stop at 12 features and 6 pairs.** Each chart is about 150 KB with its version for phones, so 40
  features would make a page of about 13 MB. French motor data, with 9 features, gives 4 MB.
- **A chart that cannot be drawn leaves its reason on the page,** instead of stopping the report or leaving a gap that
  nobody notices. Only `ValueError` is caught, which is how charts say that data does not suit them.
- **It shows no code and no next steps.** Its readers may not use the toolkit. `build.explain()` has both.
- **Columns left out of the model show no values.** The most common value of a name or an email address would
  otherwise be printed in the data overview.
- **Maps need at least 5 rows at a typical place.** Locations with fewer are likely to be addresses, and each dot
  would be someone's home. `results.plot_places()` still draws them for your own use.
- **Left out:** the Gini curve, the check of the distribution, gaps by fold and price differences. They suit
  whoever builds the model more than whoever reads about it, and each has its own `plot_` method.
- **Small screens show the features in the device's own menu** instead of a list. A row of buttons that scrolls
  sideways hid all but two or three features.
- **The script comes before the charts.** A page of 4 MB can take seconds to arrive on a phone, and a choice made
  meanwhile was lost when the script came last.
- **A box near the top makes the lists work without scripts.** File previews on phones often do not run scripts. A
  menu then opens but changes nothing. With the box ticked, each list becomes radio buttons and the style sheet shows
  the chosen chart. The box is not ticked automatically, so the page looks the same everywhere.
