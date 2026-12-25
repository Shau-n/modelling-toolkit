"""The chart of a search for settings."""

import numpy as np
import polars as pl
import pytest

from chart_checks import check_image, check_layout
from modelling_toolkit import FitModel, LoadData, LoadModel
from modelling_toolkit.models import tuning
from modelling_toolkit.models.tuning import _share_gained, list_trials
from modelling_toolkit.models.tuning_plots import plot_trials

SIZES = ["page", "slide", "wide", "phone", (6, 5)]
CHECK = {"gain": 0.012, "low": 0.004, "high": 0.02, "new_folds": True}


def saved(count=25, failed=(), far=(), seed=2):
    rng = np.random.default_rng(seed)
    score = 1 - 0.016 * (1 - np.exp(-np.arange(count) / 8)) + rng.normal(0, 0.004, count)
    score[list(far)] = 1.4
    trials = [
        {"params": {"max_depth": int(rng.integers(2, 9)), "learning_rate": 0.05},
         "deviance": None if i in failed else 0.6 * score[i]}
        for i in range(count)
    ]  # fmt: skip
    return {"params": {}, "trials": trials, "default": 0.6, "check": CHECK}


def chart(found=None, check=CHECK, kept=False, **options):
    table = list_trials(found or saved(far=[3]))
    return plot_trials(table, check, kept=kept, engine="xgboost", target="Claims",
                       source="Model: xgboost, tuned on 12,345 rows", options=options)  # fmt: skip


def test_trials_chart(request):
    check_image(chart(), "tuning_trials", request.config)


@pytest.mark.parametrize("size", SIZES)
def test_trials_chart_has_room(size):
    check_layout(chart(size=size))
    check_layout(chart(saved(1), size=size))
    check_layout(chart(saved(200, failed=[4, 9], far=[7]), size=size))
    check_layout(chart(saved(12), check=None, kept=True, size=size))
    nothing = {**CHECK, "gain": 0.0, "low": -0.0002, "high": 0.0002}
    check_layout(chart(saved(10), nothing, kept=True, size=size))


def test_title_only_claims_a_gain_that_is_clear():
    assert chart().title == "Tuning cut the deviance of unseen rows by 1.2%"
    unsure = chart(check={**CHECK, "low": -0.001})
    assert unsure.title == "Tuning changed the settings, but the gain could be chance"
    assert chart(kept=True).title.startswith("Tuning kept the defaults")
    # Even a range above zero is not a gain if the settings were not used.
    assert "cut" not in chart(kept=True).title


def test_words_say_how_the_check_was_made():
    assert "again on new folds" in chart().subtitle
    dated = chart(check={**CHECK, "new_folds": False})
    assert "on the same folds, with every fit" in dated.subtitle
    assert "2 of 25 trials failed" in chart(saved(failed=[1, 2])).subtitle
    every = chart(saved(5, failed=range(5)), check=None, kept=True)
    check_layout(every)
    assert len(chart().tips) == 26


def test_table_compares_each_trial_with_the_defaults():
    found = saved(4, failed=[2])
    table = list_trials(found)
    assert table.columns == ["trial", "deviance", "change", "max_depth", "learning_rate"]
    assert table["change"][0] == pytest.approx(found["trials"][0]["deviance"] / 0.6 - 1)
    assert table["change"][2] is None
    with pytest.raises(ValueError, match="was not tuned"):
        list_trials(None)
    with pytest.raises(ValueError, match="Fit it again"):
        list_trials({"params": {}, "trials": found["trials"]})  # saved before this was kept


def load(n=800, **options):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    frame = pl.DataFrame({
        "y": rng.poisson(np.exp(0.4 * x)), "x": x, "customer": rng.integers(0, 200, n),
        "date": pl.Series(rng.integers(0, 700, n)).cast(pl.Date),
    })  # fmt: skip
    kept = ["y", "x", *options.values()]
    return LoadData(frame.select(kept), "y", **options)


def test_defaults_are_scored_like_the_trials(monkeypatch, tmp_path):
    seen = []
    fit = tuning.predict_unseen

    def spy(frame, data, folds, engine, objective, params, seed):
        seen.append((params, folds.scored))
        return fit(frame, data, folds, engine, objective, params, seed)

    monkeypatch.setattr(tuning, "predict_unseen", spy)
    model = FitModel(load(), "xgboost", params={"n_estimators": 5, "tuning": 3})
    *trials, usual, default, best = seen
    assert len(trials) == 3
    names = set(trials[0][0]) - set(usual[0])
    assert names and {**trials[0][0], **dict.fromkeys(names)} == {
        **usual[0],
        **dict.fromkeys(names),
    }
    assert (usual[1] == trials[0][1]).all() and (default[1] == best[1]).all()
    assert (usual[1] != default[1]).any()
    found = model.meta["tuning"]
    assert found["default"] > 0 and found["check"]["low"] <= found["check"]["high"]
    drawn = model.plot_tuning()
    assert drawn.table.height == 3
    again = LoadModel(model.save(tmp_path / "tuned.model"))
    assert again.plot_tuning().subtitle == drawn.subtitle
    with pytest.raises(ValueError, match="was not tuned"):
        FitModel(load(), "glm").plot_tuning()


def test_dated_folds_are_the_same_and_say_so():
    model = FitModel(load(time="date"), "glm", params={"tuning": 1})
    assert model.meta["tuning"]["check"]["new_folds"] is False


def test_range_of_the_gain_counts_each_customer_once():
    train = load(group="customer")
    each = train.frame.unique("customer")
    gain = np.random.default_rng(0).normal(0.1, 1, each.height)
    one = _share_gained(gain, 100.0, train, each)
    twice = _share_gained(np.tile(gain, 2) / 2, 100.0, train, pl.concat([each, each]))
    assert twice == pytest.approx(one)
    assert one["gain"] == pytest.approx(gain.sum() / 100)
