"""Cases where an automatic choice once gave a wrong model that looked fine."""

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import CleanData, EvaluateModel, FitModel, LoadData, SplitData
from modelling_toolkit.data.association import TargetViews, _auc, is_copy, strength


def rng():
    return np.random.default_rng(1)


def train_of(frame, target, **options):
    return SplitData(CleanData(LoadData(frame, target, **options)))[0]


# --- Repeated identifiers -----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["customer_id", "PolicyNumber", "id", "policy_no"])
@pytest.mark.parametrize("rows_each", [10, 20, 30, 200])
def test_repeated_identifier_is_found_at_any_rate(name, rows_each):
    r = rng()
    ids = np.repeat(np.arange(20_000 // rows_each) + 5000, rows_each)
    frame = pl.DataFrame({name: ids, "z": r.normal(size=len(ids)), "y": r.poisson(0.1, len(ids))})
    train, test, holdout = SplitData(CleanData(LoadData(frame, "y")))
    assert train.roles.group == name
    assert name not in train.features
    seen = [set(part.frame[name]) for part in (train, test, holdout)]
    assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])


def test_test_set_no_longer_flatters_a_model_on_policy_snapshots():
    """3,000 policies over 24 months, with real differences between policies."""
    r = rng()

    def book(first_id):
        level, age = r.gamma(1.5, 1 / 1.5, 3000), r.integers(18, 85, 3000)
        rate = np.repeat(0.05 * np.exp(0.6 * (age < 25)) * level, 24)
        ids = np.repeat(np.arange(3000) + first_id, 24)
        return pl.DataFrame(
            {"policy_id": ids, "age": np.repeat(age, 24), "claims": r.poisson(rate)}
        )

    train, test, _ = SplitData(CleanData(LoadData(book(0), "claims")))
    model = FitModel(train, "xgboost", params={"n_estimators": 100})
    on_test = EvaluateModel(model, test).metrics["gini_normalised"]
    on_new = EvaluateModel(model, LoadData(book(10_000), "claims")).metrics["gini_normalised"]
    assert on_test == pytest.approx(on_new, abs=0.06)


def test_identifier_that_may_be_a_factor_needs_a_decision():
    r = rng()
    broker = r.integers(1000, 1200, 20_000)
    y = r.normal(size=200)[broker - 1000] + r.normal(size=20_000)
    frame = pl.DataFrame({"broker_id": broker, "y": y, "x": r.normal(size=20_000)})
    data = LoadData(frame, "y")
    assert data.roles.excluded["broker_id"].kind == "undecided"
    assert data.roles.group is None
    assert any(note.startswith("Decision needed on broker_id") for note in data.notes)

    grouped = LoadData(frame, "y", group="broker_id")
    settled = LoadData(frame, "y", exclude="broker_id")
    kept = LoadData(frame, "y", keep="broker_id")
    for answered in (grouped, settled, kept):
        assert not any("Decision needed" in note for note in answered.notes)
    assert grouped.roles.group == "broker_id" and "broker_id" not in grouped.features

    clean = CleanData(kept)
    assert clean.frame["broker_id"].dtype == pl.Categorical, "never a number"
    model = FitModel(clean, "glm")
    as_float = frame.with_columns(pl.col("broker_id").cast(pl.Float64))
    assert model.predict(as_float).to_list() == model.predict(frame).to_list()


def test_quantities_that_sound_like_identifiers_stay():
    r = rng()
    frame = pl.DataFrame(
        {"claims_no": r.integers(0, 5, 5000), "price_index": r.integers(90, 130, 5000),
            "ancurl.id": r.integers(0, 2, 5000),
         "y": r.normal(size=5000)}
    )  # fmt: skip
    assert LoadData(frame, "y").features == ["claims_no", "price_index", "ancurl.id"]


def test_customers_are_grouped_above_policies():
    r = rng()
    customer = r.integers(0, 300, 9000)
    policy = customer * 10 + r.integers(0, 3, 9000)
    frame = pl.DataFrame({"policy_id": policy, "customer_id": customer, "y": r.normal(size=9000)})
    assert LoadData(frame, "y").roles.group == "customer_id"


# --- Leakage ------------------------------------------------------------------------------------


def test_legitimate_strong_predictor_is_kept_and_asked_about():
    r = rng()
    last = r.lognormal(6, 0.8, 20_000)
    premium = last * r.normal(1.04, 0.05, 20_000)
    frame = pl.DataFrame(
        {"last_year_premium": last, "premium": premium, "age": r.integers(18, 90, 20_000)}
    )
    train = train_of(frame, "premium")
    assert "last_year_premium" in train.features
    assert train.strongest["column"][0] == "last_year_premium"
    assert any("Decision needed" in n and "last_year_premium" in n for n in train.notes)
    settled = train_of(frame, "premium", keep="last_year_premium")
    assert not any("Decision needed" in note for note in settled.notes)


def test_leaked_score_on_a_rare_target_is_asked_about():
    """It separates a 2% target with an AUC of 0.994, yet its correlation is only about 0.4."""
    r = rng()
    fraud = (r.random(20_000) < 0.02).astype(int)
    score = r.normal(3.5 * fraud, 1)
    train = train_of(
        pl.DataFrame({"fraud": fraud, "score": score, "x": r.normal(size=20_000)}), "fraud"
    )
    assert train.strongest.row(0, named=True)["auc"] == pytest.approx(0.994, abs=0.005)
    (question,) = [note for note in train.notes if "Decision needed" in note]
    assert "score (AUC 0.99" in question and "x (" not in question


def test_amount_filled_in_for_most_events_is_asked_about():
    r = rng()
    fraud = r.random(20_000) < 0.02
    recovered = np.where(fraud & (r.random(20_000) < 0.85), r.gamma(2, 1000, 20_000), 0.0)
    train = train_of(pl.DataFrame({"fraud": fraud, "recovered": recovered}), "fraud")
    assert any("recovered (AUC" in note for note in train.notes)


def test_strength_only_looks_at_training_rows():
    r = rng()
    frame = pl.DataFrame({"y": r.normal(size=3000), "x": r.normal(size=3000)})
    train, test, holdout = SplitData(LoadData(frame, "y"))
    assert test.strongest is None and holdout.strongest is None
    expected = abs(np.corrcoef(train.frame["x"], train.frame["y"])[0, 1])
    assert train.strongest["association"][0] >= expected - 1e-9
    assert train.strongest["association"][0] < 0.2


@pytest.mark.parametrize("share", [0.004, 0.02, 0.3])
def test_noise_raises_no_questions(share):
    r = rng()
    n = 6000
    frame = pl.DataFrame(
        {"y": (r.random(n) < share) * 1, "broker": [f"b{i}" for i in r.integers(0, 900, n)],
         "noise": r.normal(size=n), "small": r.integers(0, 3, n),
         "gaps": pl.Series(r.normal(size=n)).set(pl.Series(r.random(n) < 0.5), None)}
    )  # fmt: skip
    train = train_of(frame, "y")
    assert not any("Decision needed" in note for note in train.notes)
    assert train.strongest["auc"].max() < 0.75
    assert not [i for i in train.roles.excluded.values() if i.kind == "leakage"]


def test_what_counts_as_a_copy():
    r = rng()
    count = pl.Series("y", r.poisson(0.2, 30_000))
    amount = pl.Series(np.where(count > 0, r.gamma(2, 500, 30_000), 0.0))
    copies = {
        "scaled": count * 100, "words": count.cast(pl.String) + " claims", "flag": count > 0,
        "amount": amount, "blank unless claim": amount.set(amount == 0, None), "minus": -count,
    }  # fmt: skip
    for name, column in copies.items():
        assert is_copy(column, count), name
    one_wrong = (count > 0).to_numpy().copy()
    one_wrong[-1] = not one_wrong[-1]
    different = {
        "one row differs": pl.Series(one_wrong),
        "unrelated": pl.Series(r.normal(size=30_000)), "constant": pl.Series([1] * 30_000),
    }  # fmt: skip
    for name, column in different.items():
        assert not is_copy(column, count), name
    size = pl.Series("y", r.normal(size=5000))
    assert is_copy(size.exp(), size)
    assert not is_copy(pl.Series(r.normal(size=5000)), size), "all distinct, but unrelated"


def test_auc_matches_scikit_learn():
    from sklearn.metrics import roc_auc_score

    r = rng()
    event = r.random(2000) < 0.1
    score = np.round(event + r.normal(size=2000), 1)
    assert _auc(score, event) == pytest.approx(roc_auc_score(event, score))
    _, auc = strength(pl.Series(-score), TargetViews.of(pl.Series(event)), r)
    assert auc == pytest.approx(roc_auc_score(event, score), abs=0.02)
