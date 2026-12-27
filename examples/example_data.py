"""Public data for the examples, downloaded once to ``audit/data/``, and a folder for charts."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "examples" / "output"
sys.path.insert(0, str(ROOT))

from audit.public_data import MANIFEST, download, parse_arff  # noqa: E402

# Datasets that come with R packages, at one fixed version, with the MD5 of each file
R_DATASETS = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv"
)
CHECKSUMS = {
    "datasets/Seatbelts": "9cc573b318b60395d6d4479ee86780d4",
    "evir/danish": "f2a7122e57b7e0623924dd3385d441b8",
    "insuranceData/dataCar": "32c27697a04ddaf8b88004a63b33e018",
    "insuranceData/dataOhlsson": "9b85b1da1f592b49fde706f78cbf582a",
    "loss_and_expenses": "f820aa3e3cac31f14587dee23905e821",
    "modeldata/wa_churn": "ed798dfc31425867acce2ac459f16f3d",
    "mstate/prothr": "db3eaef3bedc0c3f0c19c91baf665f71",
}
LOSS_AND_EXPENSES = (
    "https://raw.githubusercontent.com/vincenzocoia/CopulaModel/"
    "d038c360f898ffcaaf54404376afc7c28638444f/data/ALAEloss.tab"
)
BANK_COLUMNS = (
    "age", "job", "marital", "education", "in_default", "balance", "housing_loan", "personal_loan",
    "contact_type", "day", "month", "call_seconds", "contacts_this_campaign",
    "days_since_last_campaign", "contacts_before", "last_outcome", "subscribed",
)  # fmt: skip


def french_motor() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Policies, and individual claims with their cost. Both have ``IDpol``."""
    policies = _read(41214).drop("ClaimNb")  # it includes claims with no recorded cost
    claims = _read(41215)
    return tuple(frame.with_columns(pl.col("IDpol").cast(pl.Int64)) for frame in (policies, claims))


def bank_marketing() -> pl.DataFrame:
    """Phone calls offering a term deposit, in date order, and whether each led to a sale."""
    frame = _read(1461)
    frame = frame.rename(dict(zip(frame.columns, BANK_COLUMNS, strict=True)))
    return frame.with_columns(pl.col("subscribed").replace({"1": "no", "2": "yes"}))


def australian_motor() -> pl.DataFrame:
    """One-year motor policies from 2004 or 2005, with claims (de Jong and Heller, 2008)."""
    frame = _read_r("insuranceData/dataCar").drop("X_OBSTAT_")
    return frame.rename({"numclaims": "claims", "claimcst0": "cost", "clm": "has_claim"})


def swedish_motorcycles() -> pl.DataFrame:
    """Motorcycle policies from 1994 to 1998, with claims (Ohlsson and Johansson, 2010)."""
    frame = _read_r("insuranceData/dataOhlsson")
    frame.columns = [
        "rider_age", "sex", "zone", "power_class", "bike_age", "bonus_class", "years", "claims",
        "cost",
    ]  # fmt: skip
    return frame.filter(pl.col("years") > 0)


def workers_compensation() -> pl.DataFrame:
    """Injury claims reported from 1988 to 2006, simulated to look real (Colin Priest, CC0)."""
    frame = _read(42876, md5="96c58ad3dd50c2c72d96961d6728b017")
    names = {"UltimateIncurredClaimCost": "Cost", "InitialCaseEstimate": "FirstEstimate"}
    dates = pl.col("DateTimeOfAccident", "DateReported").str.head(10).str.to_date()
    return frame.with_columns(dates).rename({"DateTimeOfAccident": "DateOfAccident", **names})


def danish_fires() -> pl.DataFrame:
    """Fire losses above 1 million kroner from 1980 to 1990, in millions (McNeil, 1997)."""
    return _read_r("evir/danish").rename({"dat": "loss"})


def loss_and_expenses() -> pl.DataFrame:
    """Liability claims with their loss, claims expenses and policy limit (Frees and Valdez, 1998).

    A loss at its limit may have been larger. Where no limit was recorded, it is missing.
    """
    frame = _checked("loss_and_expenses", LOSS_AND_EXPENSES, separator="\t")
    limit = pl.when(pl.col("limit") > 0).then("limit")
    return frame.select(Loss="loss", Expenses="alae", Limit=limit)


def british_road_casualties() -> pl.DataFrame:
    """People killed or seriously injured in cars each month, by seat, from 1969 to 1984."""
    frame = _read_r("datasets/Seatbelts").select("front", "rear")
    months = pl.date_range(pl.date(1969, 1, 1), pl.date(1984, 12, 1), "1mo", eager=True)
    return frame.with_columns(month=months).unpivot(
        index="month", variable_name="seat", value_name="casualties"
    )


def telephone_customers() -> pl.DataFrame:
    """Customers of a telephone company, with their months so far and whether they left (IBM)."""
    # The total charged is close to months x charge, so it would say how long each one lasted.
    return _read_r("modeldata/wa_churn").drop("total_charges").filter(pl.col("tenure") > 0)


def liver_trial() -> pl.DataFrame:
    """Stretches of time with normal or low blood clotting in 488 patients, and what came next.

    They had cirrhosis of the liver, and got prednisone or a placebo (Andersen and others, 1993).
    """
    rows = _read_r("mstate/prothr")  # a row for each move that could have come next
    names = {1: "normal", 2: "low", 3: "died"}
    came = pl.col("to").filter(pl.col("status") == 1).first()
    frame = rows.group_by("id", "Tstart", "Tstop", "from", "treat", maintain_order=True).agg(came)
    return frame.select(
        patient="id", treatment=pl.col("treat").str.to_lowercase(),
        start=pl.col("Tstart") / 365.25, stop=pl.col("Tstop") / 365.25,
        clotting=pl.col("from").replace_strict(names),
        next=pl.col("to").replace_strict(names, default=None),
    )  # fmt: skip


def miami_houses() -> pl.DataFrame:
    """Houses sold in Miami in 2016, with their price and where they are (Bourassa, 2021)."""
    frame = _read(44983).drop("PARCELNO")  # it is damaged in this copy
    return frame.rename({name: name.lower() for name in frame.columns})


def save_chart(chart, name: str) -> None:
    chart.save(OUTPUT / f"{name}.png")


def _read_r(name: str) -> pl.DataFrame:
    return _checked(name, f"{R_DATASETS}/{name}.csv").drop("rownames")


def _checked(name: str, address: str, separator: str = ",") -> pl.DataFrame:
    """Download a table once, and stop if it is not the file that was expected."""
    folder = ROOT / "audit" / "data"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name.split('/')[-1]}.csv"
    if not path.exists():
        with urllib.request.urlopen(address, timeout=90) as response:
            path.write_bytes(response.read())
    if hashlib.md5(path.read_bytes()).hexdigest() != CHECKSUMS[name]:
        path.unlink()
        raise ValueError(f"{name} is not the file that was expected. Run it again to retry.")
    return pl.read_csv(path, separator=separator, null_values="NA", infer_schema_length=None)


def _read(number: int, md5: str | None = None) -> pl.DataFrame:
    folder = ROOT / "audit" / "data"
    folder.mkdir(exist_ok=True)
    if md5 is None:
        datasets = json.loads(MANIFEST.read_text(encoding="utf-8"))
        md5 = next(item["md5"] for item in datasets if item["id"] == number)
    path = download({"id": number, "md5": md5}, folder)
    if path is None:
        raise ConnectionError(f"Could not download dataset {number} from www.openml.org.")
    table = parse_arff(path.read_text(encoding="utf-8"))
    frame = pl.DataFrame(table.rows, schema=dict.fromkeys(table.types, pl.String), orient="row")
    numbers = [name for name, kind in table.types.items() if kind == "number"]
    return frame.with_columns(pl.col(numbers).replace("", None).cast(pl.Float64))
