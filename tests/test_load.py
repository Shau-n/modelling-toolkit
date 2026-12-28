import datetime as dt
import gzip

import numpy as np
import polars as pl
import pytest

from modelling_toolkit import LoadData
from modelling_toolkit.data.roles import normalise


def write_and_load(tmp_path, text, name="data.csv", **options):
    path = tmp_path / name
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    return LoadData(path, **options)


@pytest.mark.parametrize(
    ("suffix", "write"),
    [
        ("csv", lambda f, p: f.write_csv(p)),
        ("tsv", lambda f, p: f.write_csv(p, separator="\t")),
        ("txt", lambda f, p: f.write_csv(p, separator="|")),
        ("csv.gz", lambda f, p: p.write_bytes(gzip.compress(f.write_csv().encode()))),
        ("parquet", lambda f, p: f.write_parquet(p)),
        ("feather", lambda f, p: f.write_ipc(p)),
        ("json", lambda f, p: f.write_json(p)),
        ("jsonl", lambda f, p: f.write_ndjson(p)),
        ("xlsx", lambda f, p: f.write_excel(p)),
    ],
)
def test_formats_agree(tmp_path, suffix, write):
    frame = pl.DataFrame(
        {
            "number": [1, 2, None],
            "decimal": [1.5, None, 2.25],
            "text": ["a, b", "c", None],
            "day": [dt.date(2024, 1, 31), dt.date(2024, 2, 1), None],
        }
    )
    path = tmp_path / f"data.{suffix}"
    write(frame, path)
    loaded = LoadData(path).frame
    assert loaded.equals(frame), loaded


@pytest.mark.parametrize("suffix", ["dta", "sav", "xpt"])
def test_statistical_formats(tmp_path, suffix):
    pyreadstat = pytest.importorskip("pyreadstat")
    import pandas as pd

    write = {
        "dta": pyreadstat.write_dta, "sav": pyreadstat.write_sav, "xpt": pyreadstat.write_xport
    }[suffix]  # fmt: skip
    path = tmp_path / f"data.{suffix}"
    write(pd.DataFrame({"x": [1.0, np.nan, 3.0], "g": ["a", "b", "c"]}), str(path))
    loaded = LoadData(path).frame
    assert loaded["x"].to_list() == [1.0, None, 3.0]
    assert loaded["g"].to_list() == ["a", "b", "c"]


def test_pandas_frame():
    pd = pytest.importorskip("pandas")
    data = LoadData(pd.DataFrame({"x": [1.0, None], "s": ["a", "b"]}))
    assert data.frame["x"].to_list() == [1.0, None]


def test_text_types(tmp_path):
    frame = write_and_load(
        tmp_path,
        "postcode,big,money,flag,na_count,iso,stamp,previous\n"
        '0800,12345678901234567890,"$1,234.50",TRUE,1,2024-01-31,2024-01-31 10:15:00,None\n'
        '2000,12345678901234567891,"$20.00",False,NA,2024-02-29,2024-01-31 10:15:01,Some\n',
    ).frame
    assert frame["postcode"].to_list() == ["0800", "2000"]
    assert frame["big"].dtype == pl.String
    assert frame["money"].to_list() == [1234.5, 20.0]
    assert frame["flag"].to_list() == [True, False]
    assert frame["na_count"].to_list() == [1, None]
    assert frame["iso"].dtype == pl.Date
    assert frame["stamp"].dtype == pl.Datetime
    assert frame["previous"].to_list() == ["None", "Some"]


def test_money_without_commas(tmp_path):
    rows = 'x\n$1234.50\n"$1,234.50"\n$950\n'
    assert write_and_load(tmp_path, rows).frame["x"].to_list() == [1234.5, 1234.5, 950.0]


def test_says_why_an_exposure_was_not_used():
    frame = pl.DataFrame({"y": [0, 1, 0, 2], "Exposure": [1.0, -0.5, 1.0, 0.5]})
    data = LoadData(frame, "y")
    assert data.roles.exposure is None
    assert any("below 0 on 1 rows" in note for note in data.notes)


def test_late_decimal_is_not_missed(tmp_path):
    rows = "\n".join(["1"] * 20_000 + ["2.5"])
    assert write_and_load(tmp_path, f"x\n{rows}\n").frame["x"][-1] == 2.5


@pytest.mark.parametrize(
    ("values", "options", "expected", "noted"),
    [
        (["01/02/2024", "03/04/2024"], {}, dt.date(2024, 2, 1), True),
        (["01/02/2024", "03/04/2024"], {"day_first": False}, dt.date(2024, 1, 2), True),
        (["01/02/2024", "28/04/2024"], {}, dt.date(2024, 2, 1), False),
        (["01/02/2024", "04/28/2024"], {}, dt.date(2024, 1, 2), False),
    ],
)
def test_date_order(tmp_path, values, options, expected, noted):
    data = write_and_load(tmp_path, "day\n" + "\n".join(values) + "\n", **options)
    assert data.frame["day"][0] == expected
    assert any("parse the other way" in note for note in data.notes) == noted


@pytest.mark.parametrize(
    "values",
    [
        ["1.2.131", "1.1.97"],
        ["31.0.101", "30.1.12"],
        ["1.02.2024"] * 150 + ["1.2.131"],
        ["2024-01-02"] * 150 + ["131-01-02"],
        ["24-01-31", "23-02-28"],
    ],
)
def test_versions_and_unclear_years_stay_text(tmp_path, values):
    data = write_and_load(tmp_path, "driver\n" + "\n".join(values) + "\n")
    assert data.frame["driver"].to_list() == values
    assert data.roles.time is None


@pytest.mark.parametrize(
    ("values", "options"),
    [
        (["01/02/24", "13/02/24"], {}),
        (["2/1/24", "2/13/24"], {"day_first": False}),
        (["1-Feb-24", "13-Feb-24"], {}),
    ],
)
def test_two_digit_years_are_recent(tmp_path, values, options):
    data = write_and_load(tmp_path, "day\n" + "\n".join(values) + "\n", **options)
    assert data.frame["day"].to_list() == [dt.date(2024, 2, 1), dt.date(2024, 2, 13)]
    assert any("two-digit years" in note for note in data.notes)


def test_mostly_numeric_column_is_pointed_out(tmp_path):
    text = "x\n" + "\n".join(["5"] * 99 + ["unknown"]) + "\n"
    data = write_and_load(tmp_path, text)
    assert data.frame["x"].dtype == pl.String
    assert any("unknown" in note for note in data.notes)
    fixed = write_and_load(tmp_path, text, null_values="unknown")
    assert fixed.frame["x"].dtype == pl.Int64


def test_windows_encoding(tmp_path):
    data = write_and_load(tmp_path, "name;n\nCafé;1\nZoë;2\n".encode("cp1252"))
    assert data.frame["name"].to_list() == ["Café", "Zoë"]


def test_helpful_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        LoadData(tmp_path / "missing.csv")
    with pytest.raises(ValueError, match="No reader"):
        write_and_load(tmp_path, "x", name="data.docx")
    with pytest.raises(ValueError, match="Not in the data"):
        write_and_load(tmp_path, "a\n1\n", target="b")


def test_insurance_roles(policies):
    data = LoadData(policies, "ClaimNb")
    assert data.roles.exposure == "Exposure"
    kinds = {name: item.kind for name, item in data.roles.excluded.items()}
    assert kinds == {
        "IDpol": "key", "ClaimCost": "leakage", "ClaimStatus": "leakage", "SettledDays": "leakage"
    }  # fmt: skip
    assert data.features == ["DrivAge", "Region", "Density", "Country"]


def test_keys_stored_as_floats_are_found(tmp_path, policies):
    """The published French motor data writes some policy numbers as 1e+05."""
    path = tmp_path / "policies.csv"
    ids = [f"{i}" if i != 5 else "1e+05" for i in range(len(policies))]
    policies.with_columns(IDpol=pl.Series(ids)).write_csv(path)
    assert LoadData(path, "ClaimNb").roles.excluded["IDpol"].kind == "key"


def test_keep_overrides_the_checks(policies):
    data = LoadData(policies, "ClaimNb", keep=["IDpol", "ClaimCost"])
    assert {"IDpol", "ClaimCost"} <= set(data.features)


@pytest.mark.parametrize("role", ["exposure", "time"])
def test_keep_does_not_ignore_a_column_with_a_role(policies, role):
    name = {"exposure": "Exposure", "time": "StartDate"}[role]
    frame = policies.with_columns(StartDate=pl.date(2024, 1, 1), Exposure=pl.lit(0.5))
    with pytest.raises(ValueError, match=f"{name} is the {role} column"):
        LoadData(frame, "ClaimNb", **{role: name}, keep=name)


def test_no_false_leaks_on_noise():
    """Rare events and high-cardinality categories must not look predictive by chance."""
    rng = np.random.default_rng(0)
    n = 2000
    frame = pl.DataFrame(
        {
            "y": (rng.random(n) < 0.004).astype(int),
            "broker": [f"b{i}" for i in rng.integers(0, 900, n)],
            "noise": rng.normal(size=n),
            "small": rng.integers(0, 3, n),
        }
    )
    assert LoadData(frame, "y").features == ["broker", "noise", "small"]


@pytest.mark.parametrize("target_type", ["number", "class", "flag"])
def test_leaks_for_each_target_type(target_type):
    rng = np.random.default_rng(0)
    x = rng.normal(size=3000)
    y = {"number": x, "class": np.where(x > 0, "yes", "no"), "flag": x > 0}[target_type]
    copy = {"number": np.exp(x), "class": (x > 0) * 1, "flag": np.where(x > 0, "A", "B")}
    frame = pl.DataFrame({"y": y, "copy": copy[target_type], "honest": x + rng.normal(size=3000)})
    data = LoadData(frame, "y")
    assert data.roles.excluded["copy"].kind == "leakage"
    assert "honest" in data.features


def test_time_column_choice():
    days = [dt.date(2024, 1, 1) + dt.timedelta(days=i % 90) for i in range(100)]
    frame = pl.DataFrame(
        {"date_of_birth": days, "report_date": days, "loss_date": days, "x": [1.0, 2.0] * 50}
    )
    assert LoadData(frame).roles.time == "loss_date"
    assert LoadData(frame, time=None).roles.time is None


def test_with_frame_checks_new_columns(policies):
    data = LoadData(policies, "ClaimNb")
    changed = data.with_frame(
        data.frame.with_columns(
            leaked=pl.col("ClaimNb") * 2,
            Density=pl.col("ClaimNb") + 1.5,
            young=pl.col("DrivAge") < 25,
        ).drop("Region")
    )
    assert changed.roles.excluded["leaked"].kind == "leakage"
    assert changed.roles.excluded["Density"].kind == "leakage", "overwritten columns are checked"
    assert "young" in changed.features and "Region" not in changed.features
    assert changed.fingerprint != data.fingerprint
    assert changed.profile.height == len(changed.columns)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("PolicyID", "policy_id"), ("IDpol", "id_pol"), ("Policy Number", "policy_number"),
     ("Exposure", "exposure"), ("ID", "id")],
)  # fmt: skip
def test_normalise(name, expected):
    assert normalise(name) == expected


def test_points_out_a_second_date():
    days = pl.date_range(pl.date(2020, 1, 1), pl.date(2021, 1, 1), eager=True)
    frame = pl.DataFrame(
        {
            "accident_date": days,
            "report_date": days.dt.offset_by("9d"),
            "birth_date": days,
        }
    ).with_columns(y=pl.int_range(pl.len()) % 7 + 0.5)
    notes = [note for note in LoadData(frame, "y").notes if "second date" in note]
    assert len(notes) == 1
    assert notes[0].startswith("report_date: a second date.")
    assert "days since accident_date" in notes[0]
    for choice in ("keep", "exclude"):
        data = LoadData(frame, "y", **{choice: "report_date"})
        assert not any("second date" in note for note in data.notes)
