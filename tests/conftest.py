import numpy as np
import polars as pl
import pytest

from modelling_toolkit import settings


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cache_dir", tmp_path / "cache")
    monkeypatch.setattr(settings, "verbose", False)


@pytest.fixture
def policies() -> pl.DataFrame:
    """Claim frequency data with a key, exposure, gaps, and three leaked columns."""
    rng = np.random.default_rng(1)
    n = 4000
    age = rng.integers(18, 90, n)
    exposure = rng.uniform(0.1, 1, n).round(3)
    claims = rng.poisson(0.15 * exposure * (1 + (age < 25)))
    cost = np.where(claims > 0, rng.lognormal(7, 1.5, n), 0).round(2)
    return pl.DataFrame(
        {
            "IDpol": rng.permutation(n * 3)[:n],
            "ClaimNb": claims,
            "Exposure": exposure,
            "DrivAge": age,
            "Region": rng.choice(["North", "South", "East"], n),
            "Density": np.where(rng.random(n) < 0.1, np.nan, rng.lognormal(5, 1, n)),
            "ClaimCost": cost,
            "ClaimStatus": np.where(claims > 0, "open", "none"),
            "SettledDays": pl.Series(np.where(claims > 0, rng.integers(1, 400, n), -1)).replace(
                -1, None
            ),
            "Country": ["AU"] * n,
        }
    ).with_columns(pl.col("Density").fill_nan(None))
