"""Results that must, or must not, carry over between Windows and Linux.

``saved_models/`` holds one small model for each engine, fitted on Linux, and its predictions. The
checks also run on Windows. To make them again after changing the file format, on Linux:

    uv run python tests/test_systems.py

Name an engine to make only its model, and leave the others as older versions saved them.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from engine_examples import EXAMPLES
from modelling_toolkit import CompareModels, FitModel, LoadData, LoadModel, SplitData, settings
from modelling_toolkit.core import cache
from modelling_toolkit.evaluation import compare
from modelling_toolkit.models import fit, model

FOLDER = Path(__file__).parent / "saved_models"
ENGINES = [engine for engine, example in EXAMPLES.items() if example.saved]


def claims(rows: int = 2000) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    age = rng.integers(18, 90, rows)
    return pl.DataFrame(
        {
            "age": pl.Series(np.where(rng.random(rows) < 0.05, np.nan, age)).fill_nan(None),
            "region": rng.choice(["North", "South", "Ōtautahi"], rows),
            "exposure": rng.uniform(0.1, 1, rows).round(3),
            "claims": rng.poisson(0.2 * (1 + (age < 30))),
        }
    )


def pretend(monkeypatch, system):
    for module in (cache, fit, model, compare):
        monkeypatch.setattr(module, "this_system", lambda: system)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_model_saved_on_linux_predicts_the_same_here(engine):
    saved = LoadModel(FOLDER / f"{engine}.model")
    assert saved.meta["system"] == "Linux"
    expected = json.loads((FOLDER / "predictions.json").read_text(encoding="utf-8"))[engine]
    rows = pl.read_json(FOLDER / "rows.json")
    assert saved.predict(rows).to_list() == pytest.approx(expected, rel=1e-6)


def test_fits_are_kept_for_each_system_but_data_is_shared(monkeypatch):
    frame = claims()
    keys = {}
    for system in ("Linux", "Windows"):
        pretend(monkeypatch, system)
        train = SplitData(LoadData(frame, "claims"))[0]
        keys[system] = train.fingerprint, FitModel(train, "glm").fingerprint
        assert f"fitted on {system}" in repr(CompareModels(train, ["glm"], folds=2))
    assert keys["Linux"][0] == keys["Windows"][0]
    assert keys["Linux"][1] != keys["Windows"][1]
    stages = [folder.name for folder in settings.cache_dir.iterdir() if folder.is_dir()]
    kept = {name: len(list((settings.cache_dir / name).iterdir())) for name in stages}
    assert (kept["load"], kept["split"], kept["folds"]) == (1, 1, 1)
    assert (kept["fit"], kept["crossfit"]) == (2, 4)


def test_loading_a_model_from_another_system_says_so(tmp_path, monkeypatch, capsys):
    pretend(monkeypatch, "Linux")
    path = FitModel(LoadData(claims(), "claims"), "glm").save(tmp_path / "a.model")
    monkeypatch.setattr(settings, "verbose", True)
    LoadModel(path)
    assert "was fitted on" not in "".join(capsys.readouterr())
    pretend(monkeypatch, "Windows")
    LoadModel(path)
    assert "a.model was fitted on Linux" in "".join(capsys.readouterr())


def test_line_endings_do_not_change_cache_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_PACKAGE_ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    keys = []
    for source in (b"x = 1\ny = 2\n", b"x = 1\r\ny = 2\r\n", b"x = 1\ny = 3\n"):
        (tmp_path / "data" / "a.py").write_bytes(source)
        keys.append(cache.code_fingerprint.__wrapped__(("data",)))
    assert keys[0] == keys[1] != keys[2]


def make(engines: list[str]) -> None:
    if cache.this_system() != "Linux":
        sys.exit("Make these on Linux, so that the checks on Windows mean something.")
    settings.cache_dir = Path(tempfile.mkdtemp())
    FOLDER.mkdir(exist_ok=True)
    data = LoadData(claims(), "claims")
    rows = claims(60).drop("claims").with_columns(
        region=pl.when(pl.int_range(60) == 0).then(pl.lit("Unseen")).otherwise("region")
    )  # fmt: skip
    rows.write_json(FOLDER / "rows.json")
    kept = FOLDER / "predictions.json"
    predictions = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else {}
    for engine in engines:
        fitted = FitModel(data, engine, params=EXAMPLES[engine].tiny)
        fitted.save(FOLDER / f"{engine}.model")
        predictions[engine] = fitted.predict(rows).to_list()
    kept.write_text(json.dumps(predictions), encoding="utf-8")


if __name__ == "__main__":
    make(sys.argv[1:] or ENGINES)
