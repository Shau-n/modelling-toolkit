import datetime as dt
import json
import os
from decimal import Decimal

import polars as pl
import pytest

from modelling_toolkit import CleanData, LoadData, SplitData, cache_info, clear_cache, settings
from modelling_toolkit.core import cache
from modelling_toolkit.data import readers


@pytest.fixture
def csv(tmp_path, policies):
    path = tmp_path / "policies.csv"
    policies.write_csv(path)
    return path


def count_reads(monkeypatch):
    calls = []
    original = readers.READERS[".csv"]

    def read(path, sheet):
        calls.append(path)
        return original.read(path, sheet)

    monkeypatch.setitem(readers.READERS, ".csv", readers.Reader(read, typed=False))
    return calls


def test_second_load_reuses_the_cache(csv, monkeypatch):
    calls = count_reads(monkeypatch)
    first = LoadData(csv, "ClaimNb")
    second = LoadData(csv, "ClaimNb")
    assert len(calls) == 1
    assert first.fingerprint == second.fingerprint
    assert first.frame.equals(second.frame)
    assert repr(first) == repr(second)
    assert first.profile.equals(second.profile)


def test_force_reads_again(csv, monkeypatch):
    calls = count_reads(monkeypatch)
    LoadData(csv)
    LoadData(csv, force=True)
    assert len(calls) == 2


def test_changed_contents_and_changed_options_miss(csv, policies):
    first = LoadData(csv, "ClaimNb")
    assert LoadData(csv, "ClaimNb", exclude="Region").fingerprint != first.fingerprint
    policies.head(3000).write_csv(csv)
    changed = LoadData(csv, "ClaimNb")
    assert changed.fingerprint != first.fingerprint
    assert len(changed) == 3000


def test_touching_a_file_without_changing_it_still_hits(csv, monkeypatch):
    calls = count_reads(monkeypatch)
    LoadData(csv)
    os.utime(csv, (1, 1))
    LoadData(csv)
    assert len(calls) == 1


def test_editing_the_code_misses(csv, monkeypatch):
    first = LoadData(csv)
    monkeypatch.setattr(cache, "code_fingerprint", lambda subpackages: "edited")
    assert LoadData(csv).fingerprint != first.fingerprint


def test_editing_a_chart_does_not_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_PACKAGE_ROOT", tmp_path)
    (tmp_path / "models").mkdir()

    def key_after_editing(name):
        (tmp_path / "models" / name).write_text("x = 1")
        return cache.code_fingerprint.__wrapped__(("models",))

    before = key_after_editing("fit.py")
    for name in ("plot.py", "plots.py", "effect_plots.py"):
        assert key_after_editing(name) == before
    assert key_after_editing("plot_data.py") != before


def test_whole_pipeline_is_restored_without_reading_data(csv, monkeypatch):
    def run():
        return SplitData(CleanData(LoadData(csv, "ClaimNb")))

    before = run()
    monkeypatch.setattr(pl, "read_csv", None)
    monkeypatch.setattr(pl, "read_parquet", None)
    after = run()
    assert [part.fingerprint for part in before] == [part.fingerprint for part in after]
    monkeypatch.undo()


def test_restored_splits_equal_the_originals(csv):
    before = SplitData(CleanData(LoadData(csv, "ClaimNb")))
    after = SplitData(CleanData(LoadData(csv, "ClaimNb")))
    for old, new in zip(before, after, strict=True):
        assert old.frame.equals(new.frame)
        assert old.frame.schema == new.frame.schema


def test_damaged_entry_is_rebuilt(csv):
    first = LoadData(csv)
    (settings.cache_dir / "load" / first.fingerprint / "meta.json").write_text("{")
    assert LoadData(csv).frame.equals(first.frame)


def test_truncated_data_is_rebuilt(csv):
    first = LoadData(csv)
    path = settings.cache_dir / "load" / first.fingerprint / "data.parquet"
    path.write_bytes(path.read_bytes()[:500])
    assert LoadData(csv).frame.equals(first.frame)


def test_data_damaged_in_place_gives_a_clear_error(csv):
    first = LoadData(csv)
    path = settings.cache_dir / "load" / first.fingerprint / "data.parquet"
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(OSError, match="force=True"):
        _ = LoadData(csv).frame


@pytest.mark.parametrize(
    ("suffix", "library"), [("xlsx", "fastexcel"), ("dta", "pyreadstat"), ("csv", "polars")]
)
def test_upgrading_the_parser_misses(tmp_path, monkeypatch, suffix, library):
    path = tmp_path / f"data.{suffix}"
    frame = pl.DataFrame({"x": [1.0, 2.0]})
    if suffix == "xlsx":
        frame.write_excel(path)
    elif suffix == "csv":
        frame.write_csv(path)
    else:
        pytest.importorskip("pyreadstat").write_dta(frame.to_pandas(), str(path))
    first = LoadData(path)
    original = cache.version
    monkeypatch.setattr(cache, "version", lambda n: "999" if n == library else original(n))
    assert LoadData(path).fingerprint != first.fingerprint


def test_unwritable_cache_does_not_stop_the_run(csv, tmp_path, monkeypatch):
    blocked = tmp_path / "a_file"
    blocked.write_text("")
    monkeypatch.setattr(settings, "cache_dir", blocked)
    data = CleanData(LoadData(csv, "ClaimNb"))
    assert data.frame.height == 4000


def test_changing_a_returned_frame_does_not_change_the_dataset(csv):
    data = LoadData(csv)
    frame = data.frame
    frame[0, "DrivAge"] = 999
    frame.insert_column(0, pl.Series("extra", [0] * len(frame)))
    assert "extra" not in data.frame.columns
    assert data.frame[0, "DrivAge"] != 999


def test_housekeeping(csv):
    CleanData(LoadData(csv))
    assert set(cache_info()["stage"]) == {"load", "clean"}
    assert (settings.cache_dir / ".gitignore").read_text() == "*\n"
    assert clear_cache(older_than_days=1) == 0
    assert clear_cache("clean") == 1
    assert clear_cache() == 1
    assert cache_info().is_empty()


def test_interrupted_writes_are_listed_and_cleared(csv):
    LoadData(csv)
    remains = settings.cache_dir / ".partial-abc"
    remains.mkdir()
    (remains / "data.parquet").write_bytes(b"x" * 100)
    assert "(interrupted)" in cache_info()["stage"].to_list()
    assert clear_cache("load") == 1
    assert remains.exists()
    assert clear_cache() == 1
    assert not remains.exists()


def test_equal_frames_have_equal_fingerprints(csv):
    """Including after a trip through Parquet, which changes the bytes stored beneath nulls."""
    fresh = CleanData(LoadData(csv, "ClaimNb"))
    reloaded = CleanData(LoadData(csv, "ClaimNb"))
    frame = fresh.frame
    assert frame["Density"].null_count() and frame["Region"].dtype == pl.Categorical
    extra = pl.col("DrivAge") * 2
    first, second = (d.with_frame(d.frame.with_columns(twice=extra)) for d in (fresh, reloaded))
    assert first.fingerprint == second.fingerprint

    digest = cache.fingerprint_frame(frame)
    assert cache.fingerprint_frame(pl.concat([frame.head(9), frame.slice(9)])) == digest
    moved_null = frame.with_columns(pl.col("Density").shift(1))
    for other in (moved_null, frame.rename({"Region": "Area"}), frame.reverse(), frame.head(9)):
        assert cache.fingerprint_frame(other) != digest


def test_every_column_type_has_a_fingerprint():
    start = dt.datetime(2024, 1, 1)
    frame = pl.DataFrame(
        {
            "flag": [True, None], "day": [start.date(), None],
            "small": pl.Series([1, None], dtype=pl.Int8),
            "stamp": [start, None], "gap": [dt.timedelta(1), None], "text": ["é", None],
            "money": [Decimal("1.50"), None], "list": [[1, 2], None], "bytes": [b"a", None],
            "level": pl.Series(["a", None], dtype=pl.Enum(["a", "b"])), "nothing": [None, None],
        }
    )  # fmt: skip
    digests = {cache.fingerprint_frame(frame.select(name)) for name in frame.columns}
    assert len(digests) == len(frame.columns)
    for name in frame.columns[:-1]:
        assert cache.fingerprint_frame(frame.select(name).reverse()) not in digests


def test_text_boundaries_matter():
    first, second = pl.DataFrame({"x": ["ab", "c"]}), pl.DataFrame({"x": ["a", "bc"]})
    assert cache.fingerprint_frame(first) != cache.fingerprint_frame(second)


def test_metadata_is_valid_json(csv):
    data = LoadData(csv, "ClaimNb")
    folder = settings.cache_dir / "load" / data.fingerprint
    assert json.loads((folder / "meta.json").read_text())["meta"]["n_rows"] == 4000
