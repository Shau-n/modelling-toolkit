"""The result of ``BuildModel`` as one web page: a summary, then the charts behind it."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from modelling_toolkit.charts.html import Block, write_report
from modelling_toolkit.charts.options import Options
from modelling_toolkit.charts.words import number, percent
from modelling_toolkit.core.settings import announce
from modelling_toolkit.evaluation.compare import BASELINE
from modelling_toolkit.explain import findings, verdict
from modelling_toolkit.models.effects import FACTORS, importance, pairs_of
from modelling_toolkit.models.interactions import label
from modelling_toolkit.models.spatial import coordinate_columns

if TYPE_CHECKING:
    from modelling_toolkit.charts.chart import Chart
    from modelling_toolkit.workflow import Build

_MOST_FEATURES = 12  # in each list. More would make a large page that few read to the end
_MOST_PAIRS = 6
_FEWEST_ROWS = 5  # at a typical place on a map
_FOOT = (
    "Made by modelling-toolkit, which is experimental. This page shows what was measured. It does "
    "not show that the model is right for a purpose, or that it meets any standard."
)


def write_build_report(
    build: Build, path: Path, title: str | None, labels: Mapping[str, str]
) -> Path:
    if path.suffix.lower() != ".html":  # before the charts, which take a while
        raise ValueError(f"A report needs a name that ends with .html, not {path.name!r}.")
    given = {"labels": dict(labels)}
    name = Options.read(given).name
    parts = {"Summary": _summary(build, name), "Comparison": _comparison(build, given)}
    if build.comparison.best == BASELINE:
        parts["Fit"] = _over_time(build, given)
    else:
        parts["Fit"] = _fit(build, given)
        parts["Where it misses"] = _misses(build, given, name)
        parts["What it does"] = _effects(build, given, name)
    parts["Data"] = _data(build, given, name)
    words = verdict(build, name, code=False)
    write_report(
        path, {part: blocks for part, blocks in parts.items() if blocks},
        title=title or f"{name(build.model.target)} model, tested on {build.data.name}",
        intro=words[0].upper() + words[1:] if words.startswith("nothing") else words, foot=_FOOT,
    )  # fmt: skip
    announce(f"Saved the report: {path}, {path.stat().st_size / 1e6:.1f} MB")
    return path


# --- The parts ------------------------------------------------------------------------------------


def _summary(build: Build, name: Callable[[Any], str]) -> list[Block]:
    model, results = build.model, build.results
    whole, metrics = results.overall(), results.metrics
    unit = f" for each unit of {name(model.exposure)}" if model.exposure else ""
    facts = {
        "Model": name(build.comparison.best),
        "Distribution": model.objective.name.capitalize(),
        "Predicts": f"{name(model.target)}{unit}",
        "Fitted on": f"{model.meta['n_rows']:,} rows",
        "Tested on": f"{results.frame.height:,} other rows",
    }
    if results.frame["actual"].min() >= 0 and whole["ae"] is not None:
        ends = f"{whole['ae_low']:.3f} to {whole['ae_high']:.3f}"
        facts["Actual ÷ expected"] = f"{whole['ae']:.3f} (95% range {ends})"
    if metrics["deviance_explained"] is not None:
        facts["Explains"] = (
            f"{metrics['deviance_explained']:.1%} of deviance, where the average explains 0%"
        )
    if metrics["gini_normalised"] is not None:
        facts["Normalised Gini"] = (
            f"{metrics['gini_normalised']:.3f}, where 0 ranks at random and 1 is perfect"
        )
    blocks = [Block("How did it do on rows it had not seen?", points=findings(build, name)),
              Block(facts=facts)]  # fmt: skip
    if questions := build.train.open_decisions:
        # Before the results, because an answer could change them all.
        blocks.insert(0, Block("Questions still open", points=questions))
    return blocks


def _comparison(build: Build, given: dict[str, Any]) -> list[Block]:
    comparison = build.comparison
    blocks = [_block("Which model is best, and is it clear?", lambda: comparison.plot(**given))]
    models = [model for model in comparison.table["model"] if model != BASELINE]
    if len(models) > 1 and comparison.best != BASELINE:
        blocks.append(_block(
            "Which is right where they disagree?",
            lambda: comparison.plot_double_lift(*models[:2], **given),
        ))  # fmt: skip
    if build.model.meta.get("tuning"):
        blocks.append(_block("Did tuning help?", lambda: build.model.plot_tuning(**given)))
    return blocks


def _fit(build: Build, given: dict[str, Any]) -> list[Block]:
    results = build.results
    return [
        _block("Does it rank risks well?", lambda: results.plot_lift(**given)),
        _block("Is it right at every level?", lambda: results.plot_calibration(**given)),
        *_over_time(build, given),
    ]


def _over_time(build: Build, given: dict[str, Any]) -> list[Block]:
    if build.test.roles.time is None:
        return []
    return [_block("Does it hold up over time?", lambda: build.results.plot_over_time(**given))]


def _beside_chance(row: dict[str, Any]) -> str:
    if row["typical_gap"] > row["chance_high"]:
        return ""
    return f", {'less than' if row['typical_gap'] < row['chance_low'] else 'within'} chance"


def _misses(build: Build, given: dict[str, Any], name: Callable[[Any], str]) -> list[Block]:
    results, blocks = build.results, []
    ranking, why_not = _try(lambda: results.plot_ae_by_feature(**given))
    if ranking is None:
        return [Block("Which features fit worst?", words=why_not)]
    blocks.append(Block("Which features fit worst?", {"": ranking}))
    show = number if "difference" in ranking.table.columns else percent
    notes = {
        row["feature"]: f"Typical gap {show(row['typical_gap'])}{_beside_chance(row)}"
        for row in ranking.table.iter_rows(named=True)
    }
    # The summary judges the bands of all features together, so the title of one chart must too.
    clear = set(ranking.table.filter(pl.col("furthest").is_not_null())["feature"])

    def draw(feature: str) -> Chart:
        plain = f"Actual vs expected {name(build.model.target)} by {name(feature)}"
        words = {} if feature in clear else {"title": plain}
        return results.plot_ae(feature, **words, **given)

    blocks.append(_choice(
        "Where is it too high or too low?", list(notes), name, notes, draw,
        "Those furthest beyond what chance gives come first.", len(build.model.features),
    ))  # fmt: skip
    ends, _ = _try(lambda: results.plot_tails(**given))
    if ends is not None:  # without numbers, or with few rows, there are none
        blocks.append(Block("Does it hold at the extremes?", {"": ends}))
    if columns := _surface(build) or coordinate_columns(results.frame.columns):
        blocks.append(_map("Is location missing?", results.frame, columns,
                           lambda: results.plot_places(**given)))  # fmt: skip
    return blocks


def _effects(build: Build, given: dict[str, Any], name: Callable[[Any], str]) -> list[Block]:
    model = build.model
    readable = model.engine in FACTORS
    blocks, notes = [], {}
    chart, why_not = _try(lambda: model.plot_importance(**given))
    if chart is None:
        blocks.append(Block("Which features matter most?", words=why_not))
    else:
        blocks.append(Block("Which features matter most?", {"": chart}))
        notes = {feature: f"{percent(share)} of importance"
                 for feature, share in _shares(importance(model)[0])}  # fmt: skip
    # Others are worked out from predictions, so they need a column in the data to change.
    surface = _surface(build)  # which has a map instead
    known = [feature for feature in model.features if feature not in surface]
    if not readable:
        known = [feature for feature in known if feature in build.train.columns]
    ranked = [feature for feature in notes if feature in known]
    ranked += [feature for feature in known if feature not in notes]
    data = () if readable else (build.train,)
    blocks.append(_choice(
        "What does each one do?", ranked, name, notes,
        lambda feature: model.plot_effect(feature, *data, **given),
        "Features that matter most come first.", len(known),
    ))  # fmt: skip
    if pairs := {label(*pair): pair for pair in pairs_of(model)}:
        blocks.append(_choice(
            "Which features matter together?", list(pairs),
            lambda pair: label(*map(name, pairs[pair])), {},
            lambda pair: model.plot_interaction(*pairs[pair], **given),
            "The strongest pairs come first.", len(pairs), _MOST_PAIRS,
        ))  # fmt: skip
    if surface:
        blocks.append(_map("Where is risk higher?", build.train.frame, surface,
                           lambda: model.plot_places(build.train, **given)))  # fmt: skip
    return blocks


def _data(build: Build, given: dict[str, Any], name: Callable[[Any], str]) -> list[Block]:
    train, test, holdout = build.train, build.test, build.holdout
    # Not those left out: their most common value could be someone's name.
    used = [column for column in train.columns if column not in train.roles.excluded]
    left_out = [
        f"{name(column)}: {'by choice' if why.kind == 'user' else why.reason}."
        for column, why in train.roles.excluded.items()
    ]
    facts = {
        "Training": f"{len(train):,} rows, used to compare and fit the models",
        "Test": f"{len(test):,} rows, used for the results on this page",
        "Holdout": f"{len(holdout):,} rows, kept for a last check and not used on this page",
        "Written": f"{dt.date.today():%d %B %Y}, with modelling-toolkit "
        f"{version('modelling-toolkit')}",
    }
    blocks = [
        Block("Which rows were used?", facts=facts),
        _block("What is in the training data?", lambda: train.plot(used, **given)),
        _block("Do the test rows look like the training rows?",
               lambda: train.plot_mix(test, **given)),
    ]  # fmt: skip
    if left_out:
        blocks.append(Block("Which columns were left out?", points=left_out))
    return blocks


# --- Maps ---------------------------------------------------------------------------------------


def _surface(build: Build) -> list[str]:
    """The latitude and longitude that ``+ spatial`` used, if any."""
    return (build.model.meta.get("spatial") or {}).get("columns", [])


def _map(
    question: str, frame: pl.DataFrame, columns: list[str], draw: Callable[[], Chart]
) -> Block:
    """A map, unless its dots could be people's homes."""
    rows = frame.drop_nulls(columns).group_by(columns).len()["len"]
    if len(rows) and rows.median() < _FEWEST_ROWS:
        return Block(question, words=(
            f"The map is left out, because most places have fewer than {_FEWEST_ROWS} rows. A dot "
            "could show where someone lives."
        ))  # fmt: skip
    return _block(question, draw)


# --- Shared ---------------------------------------------------------------------------------------


def _try(draw: Callable[[], Chart]) -> tuple[Chart | None, str]:
    """A chart, or why there is none. Charts say so with a ValueError, such as for too few rows."""
    try:
        return draw(), ""
    except ValueError as problem:
        return None, f"There is no chart here. {problem}"


def _block(question: str, draw: Callable[[], Chart]) -> Block:
    chart, why_not = _try(draw)
    return Block(question, {} if chart is None else {"": chart}, words=why_not)


def _choice(
    question: str, names: list[str], name: Callable[[Any], str], notes: Mapping[str, str],
    draw: Callable[[str], Chart], order: str, total: int, most: int = _MOST_FEATURES,
) -> Block:  # fmt: skip
    """A list to choose from, with a chart for each of the first few names."""
    charts, shown, missing = {}, {}, []
    for each in names[:most]:
        chart, why_not = _try(lambda each=each: draw(each))
        if chart is None:
            missing.append(f"{name(each)}: {why_not}")
            continue
        # Two columns may have been given the same readable name.
        title = name(each) if name(each) not in charts else f"{name(each)} ({each})"
        charts[title], shown[title] = chart, notes.get(each, "")
    words = [order] if len(charts) > 1 else []
    if len(names) > most:
        words.append(f"These are {most} of {total}.")
    return Block(question, charts, shown, words=" ".join([*words, *missing]))


def _shares(table: pl.DataFrame) -> list[tuple[str, float]]:
    total = table["importance"].sum()
    return [(row[0], row[1] / total) for row in table.iter_rows()] if total > 0 else []
