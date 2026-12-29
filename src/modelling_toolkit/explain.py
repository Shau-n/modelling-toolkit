"""The result of ``BuildModel`` in plain language, and its tables in a workbook."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from modelling_toolkit.evaluation.compare import BASELINE
from modelling_toolkit.models.effects import importance
from modelling_toolkit.models.engines import find_engine

if TYPE_CHECKING:
    from modelling_toolkit.evaluation.evaluate import Evaluation
    from modelling_toolkit.models.model import Model
    from modelling_toolkit.workflow import Build

_ENOUGH_FOR_TENTHS = 500  # rows
_MOST_GAPS = 3
_MOST_FEATURES = 5
_WORTH_NAMING = 0.05  # of the strongest feature

_Names = Callable[[str], str]  # a readable name for a column, model or group


def explain_build(build: Build) -> str:
    model, results = build.model, build.results
    parts = [
        f"In short: {verdict(build)}",
        "",
        f"On {results.frame.height:,} rows it had not seen:",
        *(f"- {finding}" for finding in findings(build)),
    ]
    if build.comparison.best != BASELINE and (top := _what_matters(model)):
        parts.append(f"- What matters most to it: {', '.join(top)}.")
    parts += ["", "Next:", *(f"{i}. {step}" for i, step in enumerate(_next_steps(build), 1))]
    return "\n".join(parts)


def findings(build: Build, name: _Names = str) -> list[str]:
    """How the model did on the test set, a sentence or two for each question."""
    if build.comparison.best == BASELINE:
        return [_total(build.results)]
    return [_total(build.results), _ranking(build.results), _gaps(build.results, name)]


def verdict(build: Build, name: _Names = str, code: bool = True) -> str:
    """Whether the model is worth using. ``code`` says how to switch to a simpler one."""
    comparison, target = build.comparison, name(build.model.target)
    table = comparison.table
    best = comparison.best
    level = table.filter(pl.col("verdict") == "no clear difference")["model"].to_list()
    if best == BASELINE or BASELINE in level:
        return (
            f"nothing here predicts {target} clearly better than giving everyone the average. "
            "Look for more rows or better columns before you use a model."
        )
    text = f"{name(best)} predicts {target} clearly better than giving everyone the average"
    if simpler := [other for other in level if _is_simpler(comparison, other, best)]:
        use = f' To use it: build.comparison.fit("{simpler[0]}").' if code else ""
        return f"{text}, but {name(simpler[0])} is about as good and easier to explain.{use}"
    if level:
        return f"{text}. {' and '.join(map(name, level))} did about as well."
    others = [name(other) for other in table["model"] if other not in (best, BASELINE)]
    return f"{text}{f', and than {_join(others)}' if others else ''}."


def _is_simpler(comparison, name: str, best: str) -> bool:
    engines = [comparison.specifications[each][0] for each in (name, best)]
    return find_engine(engines[0]).readable and not find_engine(engines[1]).readable


def _level_is_off(results: Evaluation) -> bool:
    """Whether the 95% range of the total leaves out what was expected."""
    whole = results.overall()
    signed = whole["ae"] is None or results.model.objective.name == "gaussian"
    value, none = ("difference", 0) if signed else ("ae", 1)
    return not whole[f"{value}_low"] <= none <= whole[f"{value}_high"]


def _total(results: Evaluation) -> str:
    whole = results.overall()
    signed = whole["ae"] is None or results.model.objective.name == "gaussian"
    judged = "within chance"
    if _level_is_off(results):
        judged = "more than chance would explain, so its level is off"
    if signed:
        average, mean = _number(whole["actual_rate"]), _number(whole["expected_rate"])
        return f"The average was {average} and it expected {mean}. The gap is {judged}."
    way = "above" if whole["ae"] >= 1 else "below"
    return (
        f"The total was {_number(whole['actual'])} and it expected {_number(whole['expected'])}. "
        f"Actual is {abs(whole['ae'] - 1):.1%} {way}, which is {judged}."
    )


def _number(value: float) -> str:
    """Three or more figures, and never in the form 1.2e+06."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _ranking(results: Evaluation) -> str:
    rows = results.frame.height
    lift = results.lift(10 if rows >= _ENOUGH_FOR_TENTHS else 4)
    low, high = lift["actual_rate"][0], lift["actual_rate"][-1]
    share = {10: "tenth", 4: "quarter"}.get(lift.height, "group")
    text = f"The {share} it rated highest had an actual average of {_number(high)}, against "
    text += f"{_number(low)} for the {share} it rated lowest"
    if low > 0 and high > low:
        text += f", or {high / low:.1f} times as much"
    return f"{text}."


def _gaps(results: Evaluation, name: _Names) -> str:
    table = results.ae_by_feature().filter("stands_out")
    if table.is_empty():
        return "No group of any feature is further from what it expected than chance would explain."
    table = table.with_columns(size=(pl.col("actual") - pl.col("expected")).abs())
    worst = table.sort("size", descending=True).head(_MOST_GAPS)
    named = [
        f"{name(row['feature'])} {name(row['level'])} (actual {_number(row['actual_rate'])}, "
        f"expected {_number(row['expected_rate'])})"
        for row in worst.iter_rows(named=True)
    ]
    return f"It is off by more than chance for {_join(named)}."


def _what_matters(model: Model) -> list[str]:
    """The features that move predictions most, with the parts of a combination taken together."""
    return _strongest_features(importance(model)[0] if model.parts else model.terms)


def _strongest_features(terms: pl.DataFrame) -> list[str]:
    """The features that move predictions most."""
    if {"exposure_share", "coefficient"} <= set(terms.columns):
        # A rating table. Its importance, if any, is not comparable: some engines repeat it on every
        # level, others divide it up, and for iblm it is only what the GLM misses.
        share = pl.col("exposure_share")
        average = (share * pl.col("coefficient")).sum() / share.sum()
        strength = (share * (pl.col("coefficient") - average) ** 2).sum()
    elif "importance" in terms.columns:
        strength = pl.col("importance").sum()
    else:
        return []
    ranked = terms.drop_nulls("feature").group_by("feature").agg(strength=strength)
    ranked = ranked.filter(pl.col("strength") > _WORTH_NAMING * pl.col("strength").max())
    return ranked.sort("strength", descending=True)["feature"].head(_MOST_FEATURES).to_list()


def _next_steps(build: Build) -> list[str]:
    model, train, results = build.model, build.train, build.results
    steps = list(train.open_decisions)
    if build.comparison.best == BASELINE:
        return [*steps, "See what each column says alone: build.train.strongest."]
    if (time := train.roles.time) in results.frame.columns and _level_is_off(results):
        steps.append(
            f'Find out when its level went off: show(build.results.ae_by("{time}")). If amounts '
            "have risen since the training period, use AdjustAmounts on the loaded data first."
        )
    if train.strongest is not None and train.strongest.height and not steps:
        top = train.strongest["column"].head(3).to_list()
        steps.append(
            f"Check that {_join(top)} would be known in time to use. "
            f"Leave out any that would not, with exclude=."
        )
    named = [name for name in _what_matters(model) if name in train.features]
    feature = next(iter(named), train.features[0])
    steps.append(f'See how it does by group: show(build.results.ae_by("{feature}")).')
    steps.append(
        'Take the results with you: build.report("results.html") for charts, and '
        'build.save_tables("results.xlsx") for the numbers.'
    )
    steps.append(
        "When you have finished choosing, check it once on the holdout: "
        "EvaluateModel(build.model, build.holdout, final=True). Then fit it on all the data for "
        "use: build.model.refit(build.data)."
    )
    return steps


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def save_tables(build: Build, path: Path) -> Path:
    import xlsxwriter

    path.parent.mkdir(parents=True, exist_ok=True)
    summary = pl.DataFrame({"Summary": build.explain().splitlines()})
    metrics = build.results.metrics
    sheets = {
        "Summary": summary,
        "Comparison": build.comparison.table,
        "Test results": pl.DataFrame({"measure": list(metrics), "value": list(metrics.values())}),
        "Lift": build.results.lift(),
        "Model terms": build.model.terms,
        "Columns": build.train.profile,
    }
    if build.model.features:
        sheets["Actual vs expected"] = build.results.ae_by_feature()
    with xlsxwriter.Workbook(path) as book:
        for name, table in sheets.items():
            table.write_excel(book, name, autofit=True, autofilter=name != "Summary")
    return path
