"""FitSurvival: how fast things end for each row, by a Cox model, a curve or any engine."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import polars as pl
from scipy import sparse
from scipy.stats import chi2

from modelling_toolkit.core.cache import read_frame, run_stage
from modelling_toolkit.core.checks import did_you_mean, expect_columns, expect_dataset
from modelling_toolkit.core.dataset import Dataset, Exclusion, Roles
from modelling_toolkit.core.settings import announce, settings
from modelling_toolkit.models.engines import libraries_for, read_specification
from modelling_toolkit.models.fit import choose_columns, describe_fit, fit_dataset
from modelling_toolkit.models.model import Model
from modelling_toolkit.models.monotone import check_directions
from modelling_toolkit.survival.accelerated import CURVES, fit_accelerated
from modelling_toolkit.survival.cox import (
    RiskSets,
    fit_cox,
    fit_frailty,
    robust_covariance,
    test_changes,
)
from modelling_toolkit.survival.design import Design
from modelling_toolkit.survival.hazards import PASSED, Hazard, Smooth, Stepped, Steps, strata_names
from modelling_toolkit.survival.lives import Lives, cut_evenly, cut_lives, read_lives
from modelling_toolkit.survival.model import SurvivalModel

CODE = ("core", "data", "models", "survival")
LIBRARIES = ("polars", "numpy", "scipy")
COX, NONE = "cox", "mean"
OWN = (COX, *CURVES, NONE)  # the methods that are not engines
SETTINGS = {
    COX: ("prior_sd", "straight", "strata", "varies", "frailty"),
    **dict.fromkeys(CURVES, ("prior_sd", "straight")),
    NONE: (),
}
PRIOR_SD = 0.5  # tighter than the GLM's, because endings are often few. See the design notes
_BANDS = 20  # of time, for an engine
_PERIODS = 4  # for effects that change with time
_ENDS_IN_PERIOD = 20
_FEWEST_ENDS = 10
_NOTABLE = 0.05
_LEAST_KEPT = 0.9  # of the effects, after the shrinkage that new rows will show


def FitSurvival(
    train: Dataset,
    engine: str = COX,
    *,
    params: dict[str, Any] | None = None,
    seed: int | None = None,
    force: bool = False,
) -> SurvivalModel:
    """Fit how fast things end for each row, or reload the fit if nothing has changed.

    With several kinds of ending, each has a model of its own, and predictions allow for the others.

    Args:
        train: the training set. Its target says how each row ended and its exposure is its time,
            as in the result of ``MakeLifetimes``.
        engine: "cox" for hazard ratios, with no assumption about how risk moves over time.
            "weibull", "lognormal" or "loglogistic" for a curve that goes on past the data. Any
            engine of ``FitModel``, such as "xgboost" or "glm + interactions", which is told the
            time passed and so can find effects that change with it. "mean" has no factors.
        params: ``only`` and ``without`` choose the features. "cox" and the curves take
            ``prior_sd`` (0.5 by default, None for no prior) and ``straight``, which lists numeric
            features to keep as straight lines, or True for all. "cox" also takes ``strata``
            (columns whose values each have a baseline of their own), ``varies`` (features whose
            effect may change over time) and ``frailty`` (a column whose groups share a risk that
            the features do not explain). Other engines take their usual settings.
        seed: the default is ``settings.seed``. "cox" and the curves do not use it.
        force: ignore the cache.
    """
    expect_dataset(train, "FitSurvival")
    if train.stage in ("test", "holdout"):
        raise ValueError(f"This is the {train.stage} set. Fit on the training set.")
    engine, params = read_engine(engine, params, train)
    seed = settings.seed if seed is None else seed

    def compute() -> tuple[pl.DataFrame, dict[str, Any], bytes]:
        lives, frame = read_lives(train, "FitSurvival")
        terms, meta, hazards = fit_lives(train, lives, frame, engine, params, seed)
        meta["record"] = describe_fit(train, params, seed, libraries)
        return terms, meta, json.dumps([hazard.to_dict() for hazard in hazards]).encode()

    libraries = LIBRARIES if engine in OWN else (*LIBRARIES, *libraries_for(engine, params))
    inputs = [train.fingerprint, engine, params, seed, _source(engine)]
    artefact = run_stage(
        "survival", inputs, compute, code=CODE, libraries=libraries,
        per_system=engine not in OWN, force=force,
    )  # fmt: skip
    terms = artefact.frame if artefact.frame is not None else read_frame(artefact.path)
    model = SurvivalModel(artefact.key, artefact.meta, terms, artefact.blob, train)
    model.meta["record"]["data"] = f"{train.name} ({train.stage})"
    announce(f"{'Reloaded from cache' if artefact.hit else 'Fitted'}: {model!r}")
    return model


def read_engine(
    engine: str, params: dict[str, Any] | None, data: Dataset
) -> tuple[str, dict[str, Any]]:
    """Check the name of a method and its settings before anything is fitted."""
    params = dict(params or {})
    choose_columns(data, params)
    if engine not in OWN:
        if engine.split("+")[0].strip() in OWN:
            raise ValueError(f"Nothing can be added to {engine.split('+')[0].strip()!r}.")
        close = did_you_mean(engine, OWN)
        if close and "+" not in engine:
            raise ValueError(f"No method called {engine!r}.{close}")
        engine, params = read_specification(engine, params)
        check_directions(params, data.columns, choose_columns(data, params))
        return engine, params
    allowed = (*SETTINGS[engine], *(("only", "without") if engine != NONE else ()))
    if unknown := [name for name in params if name not in allowed]:
        raise ValueError(
            f"{engine} has no setting called {', '.join(map(repr, unknown))}."
            f"{did_you_mean(unknown, allowed)} It has: {', '.join(allowed) or 'none'}."
        )
    for name in ("strata", "varies", "straight"):
        if isinstance(value := params.get(name), str):
            params[name] = [value]
        if isinstance(value := params.get(name), (list, tuple)):
            params[name] = list(value)
            expect_columns(value, data.columns)
    if params.get("frailty") is not None:
        expect_columns([params["frailty"]], data.columns)
        if params.get("strata") or params.get("varies"):
            raise ValueError("frailty= cannot be combined with strata= or varies=.")
    prior = params.get("prior_sd", PRIOR_SD)
    if prior is not None and not prior > 0:
        raise ValueError("prior_sd must be above zero, or None for no prior.")
    return engine, params


def _source(engine: str) -> str:
    from modelling_toolkit.models.engines import find_engine

    return "" if engine in OWN else find_engine(engine).source


def fit_lives(
    data: Dataset, lives: Lives, frame: pl.DataFrame, engine: str, params: dict[str, Any], seed: int
) -> tuple[pl.DataFrame, dict[str, Any], list[Hazard]]:
    """Fit without the cache. Returns the terms, the metadata and a hazard for each ending."""
    counts = [int((lives.cause == k + 1).sum()) for k in range(len(lives.causes))]
    if not lives.causes or max(counts) == 0:
        raise ValueError("Nothing has ended yet, so there is nothing to fit.")
    for name, count in zip(lives.causes, counts, strict=True):
        if count < _FEWEST_ENDS and engine != NONE:
            raise ValueError(
                f"Only {count} rows end with {name!r}, and at least {_FEWEST_ENDS} are needed. "
                "Group it with another ending, or make it ongoing."
            )
    notes: list[str] = []
    fits = [
        _fit_cause(data, lives, frame, k + 1, engine, params, seed, notes)
        for k in range(len(lives.causes))
    ]
    tables = [fit[0].select(pl.lit(name).alias("cause"), pl.all())
              for fit, name in zip(fits, lives.causes, strict=True)]  # fmt: skip
    roles = data.roles
    meta = {
        "name": data.name, "stage": data.stage, "engine": engine, "causes": lives.causes,
        "target": roles.target, "time": roles.exposure, "n_rows": len(lives.stop),
        "counts": counts, "watched": float((lives.stop - lives.entry).sum()),
        # Beyond the last time that anyone was watched, a baseline would only be a guess.
        "last": float(lives.stop.max()),
        "features": [] if engine == NONE else choose_columns(data, params),
        "params": params, "notes": list(dict.fromkeys(notes)),
        "details": {name: fit[2] for name, fit in zip(lives.causes, fits, strict=True)},
        "baseline": [Stepped(np.zeros(0), _steps(_risk_sets(lives, k + 1), None)).to_dict()
                     for k in range(len(lives.causes))],
        "open_decisions": data.open_decisions,
    }  # fmt: skip
    return pl.concat(tables, how="diagonal"), meta, [fit[1] for fit in fits]


def _fit_cause(
    data: Dataset, lives: Lives, frame: pl.DataFrame, cause: int, engine: str,
    params: dict[str, Any], seed: int, notes: list[str],
) -> tuple[pl.DataFrame, Hazard, dict[str, Any]]:  # fmt: skip
    if engine == NONE:
        steps = _steps(_risk_sets(lives, cause), None)
        return pl.DataFrame({"feature": ["none"]}), Stepped(np.zeros(0), steps), {}
    if engine == COX:
        return _fit_cox(data, lives, frame, cause, params, notes)
    if engine in CURVES:
        return _fit_curve(data, lives, frame, cause, engine, params, notes)
    return _fit_engine(data, lives, frame, cause, engine, params, seed, notes)


# --- The Cox model --------------------------------------------------------------------------------


def _fit_cox(
    data: Dataset, lives: Lives, frame: pl.DataFrame, cause: int, params: dict[str, Any],
    notes: list[str],
) -> tuple[pl.DataFrame, Hazard, dict[str, Any]]:  # fmt: skip
    strata, varies = params.get("strata") or [], params.get("varies") or []
    column = params.get("frailty")
    design, x = _design(data, lives, frame, params, notes, without=[*strata, column])
    prior = _precision(params)
    layers = names = None
    if strata:
        found = pl.Series("name", strata_names(frame, strata))
        names = found.value_counts().sort(["count", "name"], descending=[True, False])
        names = names["name"].to_list()
        layers = found.replace_strict(names, list(range(len(names)))).to_numpy()
    if varies:
        if unknown := [name for name in varies if name not in design.owners]:
            raise ValueError(f"varies= names {', '.join(unknown)}, which the model does not use.")
        return _fit_varying(lives, frame, cause, design, x, layers, names, strata, varies, params)
    sets = _risk_sets(lives, cause, layers)
    nothing = np.zeros(len(lives.stop))
    details: dict[str, Any] = {}
    shared = None
    if column is not None:
        labels = frame[column].cast(pl.String).fill_null("(missing)")
        groups = labels.unique().sort().to_list()
        group = labels.replace_strict(groups, list(range(len(groups)))).to_numpy()
        fit, shared = fit_frailty(sets, x, prior, group)
        details["frailty"] = {"column": column, "groups": len(groups),
                              "variance": shared.variance if shared else 0.0,
                              "gain": shared.gain if shared else 0.0}  # fmt: skip
        covariance = fit.covariance
        offset = nothing if shared is None else np.log(shared.level)[group]
        if shared is None:
            notes.append(f"{column} shows no clear effect beyond the features, so it is left out.")
    else:
        fit, offset = fit_cox(sets, x, prior), nothing
        covariance = fit.covariance
        if lives.subject is not None:
            covariance = robust_covariance(sets, x, fit, nothing, lives.subject)
            notes.append(
                f"Ranges allow for rows of the same {data.roles.group or 'subject'} going together."
            )
    details |= {
        "log_likelihood": fit.log_likelihood, "without_factors": fit.without,
        "steps": fit.steps,
    }  # fmt: skip
    # The prior makes each effect count as less than one.
    size = len(design.owners) - prior * float(np.trace(fit.covariance))
    _note_size(size, fit.log_likelihood - fit.without, notes)
    trend = _trend(sets)
    if np.ptp(trend) > 0:
        tests = test_changes(sets, x, fit, offset, design.owners, trend, prior)
        rows = [{"feature": name, "statistic": s, "freedom": k,
                 "p_value": float(chi2.sf(s, k)) if k else None}
                for name, s, k in tests]  # fmt: skip
        details["changes"] = rows
        _note_changes(rows[1:], varies, notes)
    details["effects"] = _compare(design, frame, fit.effects, covariance)
    weight = np.exp(x @ fit.effects)
    steps = _steps(sets, weight * np.exp(offset))
    saved = None
    if shared is not None:
        saved = {"column": column, "variance": shared.variance,
                 "groups": {name: (float(e), float(h)) for name, e, h in
                            zip(groups, shared.ended, shared.hazard, strict=True)}}  # fmt: skip
    hazard = Stepped(np.zeros(0), steps, design, fit.effects[None, :],
                     strata=(strata, names) if strata else None, frailty=saved)  # fmt: skip
    return design.table(fit.effects, covariance, "hazard_ratio"), hazard, details


def _trend(sets: RiskSets) -> np.ndarray:
    """How far through the endings each time is, by the Kaplan-Meier estimate, around zero."""
    at_risk = sets.at_risk(np.ones(len(sets.ended)))
    # Strata are pooled, because one with few rows would give a coarse scale.
    times, place = np.unique(sets.times, return_inverse=True)
    share = np.bincount(place, sets.count) / np.bincount(place, at_risk)
    gone = 1 - np.concatenate([[1.0], np.cumprod(1 - share)[:-1]])
    trend = gone[place]
    return trend - np.average(trend, weights=sets.count)


def _note_size(size: float, gain: float, notes: list[str]) -> None:
    """Say if there is too little data for the number of effects (Riley and others, 2019)."""
    kept = 1 - size / (2 * gain) if gain > 0 else 0.0
    if kept < _LEAST_KEPT:
        notes.append(
            f"There are few endings for {size:.0f} effects, so about {min(1 - kept, 1):.0%} of "
            "what they explain may be noise. Use fewer features, or a smaller prior_sd."
        )


def _note_changes(rows: list[dict[str, Any]], varies: list[str], notes: list[str]) -> None:
    level = 1 - (1 - _NOTABLE) ** (1 / max(len(rows), 1))
    clear = [
        row["feature"] for row in rows if row["p_value"] is not None and row["p_value"] < level
    ]
    if clear:
        notes.append(
            f"The effect of {', '.join(clear[:4])}{' and others' if len(clear) > 4 else ''} "
            f"changes over time, so its hazard ratio is only an average. See "
            f"plot_over_time({clear[0]!r}). "
            f'If it matters, pass params={{"varies": {clear[:4]}}}, or strata= to drop the ratio.'
        )


def _fit_varying(
    lives: Lives, frame: pl.DataFrame, cause: int, design: Design, x: sparse.csr_matrix,
    layers: np.ndarray | None, names: list[str] | None, strata: list[str],
    varies: list[str], params: dict[str, Any],
) -> tuple[pl.DataFrame, Hazard, dict[str, Any]]:  # fmt: skip
    """Give each feature in ``varies`` an effect of its own in each period."""
    times = lives.stop[lives.cause == cause]
    periods = min(_PERIODS, max(1, len(times) // _ENDS_IN_PERIOD))
    cuts = cut_evenly(times, periods)
    if not len(cuts):
        raise ValueError("There are too few different times for an effect to change between them.")
    pieces = cut_lives(lives, cuts)
    bands = len(cuts) + 1
    moves = np.isin(design.owners.astype(str), varies)
    size = len(moves)
    wide = x[pieces.row]
    parts = [wide @ sparse.diags((~moves).astype(float))]
    parts += [sparse.diags((pieces.band == b).astype(float)) @ wide[:, moves] for b in range(bands)]
    columns = sparse.hstack(parts).tocsr()
    sets = RiskSets(pieces.start, pieces.stop, pieces.cause == cause,
                    None if layers is None else layers[pieces.row])  # fmt: skip
    fit = fit_cox(sets, columns, _precision(params))
    subject = pieces.row if lives.subject is None else lives.subject[pieces.row]
    covariance = fit.covariance
    if lives.subject is not None:
        covariance = robust_covariance(sets, columns, fit, np.zeros(len(pieces.row)), subject)
    effects = np.zeros((bands, size))
    tables, compared = [], []
    edges = [0.0, *cuts, float(lives.stop.max())]
    for b in range(bands):
        back = np.zeros((size, columns.shape[1]))
        back[np.arange(size), np.arange(size)] = ~moves
        back[np.flatnonzero(moves), size + b * moves.sum() + np.arange(moves.sum())] = 1
        effects[b] = back @ fit.effects
        spread = back @ covariance @ back.T
        table = design.table(effects[b], spread, "hazard_ratio")
        for row in _compare(design, frame, effects[b], spread):
            if row["feature"] in varies:
                compared.append(row | {"from": edges[b], "to": edges[b + 1]})
            elif b == 0:
                compared.append(row)
        period = f"{edges[b]:.4g} to {edges[b + 1]:.4g}"
        changes = pl.col("feature").is_in(varies)
        if b == 0:
            tables.append(table.filter(~changes).with_columns(period=pl.lit(None, pl.String)))
        tables.append(table.filter(changes).with_columns(period=pl.lit(period)))
    weight = np.exp(columns @ fit.effects)
    hazard = Stepped(cuts, _steps(sets, weight), design, effects,
                     strata=(strata, names) if strata else None)  # fmt: skip
    details = {"log_likelihood": fit.log_likelihood, "without_factors": fit.without,
               "steps": fit.steps, "effects": compared}  # fmt: skip
    order = {name: i for i, name in enumerate(dict.fromkeys(design.owners))}
    terms = pl.concat(tables).sort(
        pl.col("feature").replace_strict(order, return_dtype=pl.Int64), maintain_order=True
    )
    return terms, hazard, details


def _compare(
    design: Design, frame: pl.DataFrame, effects: np.ndarray, covariance: np.ndarray
) -> list[dict[str, Any]]:
    """``Design.compare`` as rows, with the period that each holds for if it is not all of them."""
    table = design.compare(frame, effects, covariance)
    return [row | {"from": None, "to": None} for row in table.iter_rows(named=True)]


def _design(
    data: Dataset, lives: Lives, frame: pl.DataFrame, params: dict[str, Any], notes: list[str],
    without: list[str | None] = (),
) -> tuple[Design, sparse.csr_matrix]:  # fmt: skip
    features = [name for name in choose_columns(data, params) if name not in without]
    straight = params.get("straight") or []
    if straight is True:
        straight = [n for n in features if frame[n].dtype.is_numeric()]
    if lost := [name for name in straight if name not in features]:
        raise ValueError(f"straight= names {', '.join(lost)}, which the model does not use.")
    design, inputs, extra = Design.learn(frame, features, straight, lives.stop - lives.entry)
    notes += extra
    return design, design.columns(inputs)


def _precision(params: dict[str, Any]) -> float:
    prior = params.get("prior_sd", PRIOR_SD)
    return 0.0 if prior is None else 1 / prior**2


def _risk_sets(lives: Lives, cause: int, layers: np.ndarray | None = None) -> RiskSets:
    return RiskSets(lives.entry, lives.stop, lives.cause == cause, layers)


def _steps(sets: RiskSets, weight: np.ndarray | None) -> list[Steps]:
    """The baseline in each stratum."""
    weight = np.ones(len(sets.ended)) if weight is None else weight
    rises, counted = sets.baseline(weight), sets.counted(weight)
    found = []
    for s in range(int(sets.strata.max(initial=0)) + 1):
        inside = sets.strata == s
        found.append(Steps(sets.times[inside], np.cumsum(rises[inside]),
                           np.cumsum(counted[inside])))  # fmt: skip
    return found


# --- Curves that go on past the data --------------------------------------------------------------


def _fit_curve(
    data: Dataset, lives: Lives, frame: pl.DataFrame, cause: int, curve: str,
    params: dict[str, Any], notes: list[str],
) -> tuple[pl.DataFrame, Hazard, dict[str, Any]]:  # fmt: skip
    design, x = _design(data, lives, frame, params, notes)
    fit = fit_accelerated(
        curve, x, lives.entry, lives.stop, lives.cause == cause, _precision(params)
    )
    effects = fit.effects[1:]
    sigma = float(np.exp(fit.log_sigma))
    size = np.linalg.matrix_rank(fit.covariance) + 2
    details = {"log_likelihood": fit.log_likelihood, "sigma": sigma,
               "aic": 2 * size - 2 * fit.log_likelihood}  # fmt: skip
    details["effects"] = _compare(design, frame, effects, fit.covariance)
    hazard = Smooth(curve, design, fit.effects, sigma)
    return design.table(effects, fit.covariance, "time_ratio"), hazard, details


# --- Any engine -----------------------------------------------------------------------------------


def _fit_engine(
    data: Dataset, lives: Lives, frame: pl.DataFrame, cause: int, engine: str,
    params: dict[str, Any], seed: int, notes: list[str],
) -> tuple[pl.DataFrame, Hazard, dict[str, Any]]:  # fmt: skip
    """Give the engine a row for each band of time that each life passes through.

    The number of endings, 0 or 1, is then a Poisson count with the time in the band as exposure
    (Holford, 1980). The engine only decides who is at more risk in each band. The level at each
    time comes from the data, as in a Cox model, so that it need not be smooth.
    """
    if PASSED in frame.columns:
        raise ValueError(f"The data has a column called {PASSED}. Rename it, because it is needed.")
    cuts = cut_evenly(lives.stop[lives.cause == cause], _BANDS)
    pieces = cut_lives(lives, cuts)
    ended = pieces.cause == cause
    empty = Stepped(cuts, _steps(_risk_sets(lives, cause), None))
    target, exposure = data.roles.target, data.roles.exposure
    subject = pieces.row if lives.subject is None else lives.subject[pieces.row]
    features = choose_columns(data, params)
    wide = frame.select(features)[pieces.row].with_columns(
        pl.Series(PASSED, empty.middles[pieces.band]),
        pl.Series(target, ended.astype(float)),
        pl.Series(exposure, pieces.stop - pieces.start),
        pl.Series("_subject", subject),
    )
    roles = Roles(target=target, exposure=exposure, group="_subject")
    roles = roles.excluding({"_subject": Exclusion("key", "names the row")})
    train = Dataset(
        name=data.name, stage="train", fingerprint="", roles=roles, n_rows=wide.height,
        columns=wide.columns, frame=wide,
    )  # fmt: skip
    inner = {name: value for name, value in params.items() if name not in ("only", "without")}
    terms, meta, state = fit_dataset(train, engine, "poisson", params=inner, seed=seed)
    meta = json.loads(json.dumps(meta, default=str))
    notes += [n for n in meta["notes"] if not n.startswith("Objective ")]
    rates = Model("", meta, terms, state).score(wide, per_unit=True)[0].to_numpy()
    sets = RiskSets(pieces.start, pieces.stop, ended)
    hazard = Stepped(cuts, _steps(sets, np.maximum(rates, 1e-300)), engine=(meta, state))
    return terms, hazard, {"bands": len(cuts) + 1, "rows": wide.height}
