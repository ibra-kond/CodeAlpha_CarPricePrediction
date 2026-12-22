"""Shared fixtures. ARTIFICIAL data: used only to test the code, never to publish a result."""

import numpy as np
import pandas as pd
import pytest

from car_price import train
from car_price.config import Settings


@pytest.fixture
def valid_record() -> dict:
    return {
        "Car_Name": "swift",
        "Year": 2014,
        "Present_Price": 6.87,
        "Driven_kms": 42450,
        "Fuel_Type": "Diesel",
        "Selling_type": "Dealer",
        "Transmission": "Manual",
        "Owner": 0,
    }


def make_artificial_vehicles(rows: int = 120, seed: int = 0) -> pd.DataFrame:
    """Artificial listings following the documented schema."""
    rng = np.random.default_rng(seed)
    car = rng.random(rows) < 0.6
    year = rng.integers(2005, 2019, rows)
    new = np.where(car, rng.uniform(4, 20, rows), rng.uniform(0.5, 2, rows)).round(2)
    price = new * 0.88 ** (2018 - year) * np.exp(rng.normal(0, 0.1, rows))
    return pd.DataFrame(
        {
            "Car_Name": np.where(
                car,
                rng.choice(["city", "swift", "i20", "brio"], rows),
                rng.choice(["Bajaj Pulsar 150", "TVS Wego", "Hero Hunk"], rows),
            ),
            "Year": year,
            "Selling_Price": price.clip(0.05).round(3),
            "Present_Price": new,
            "Driven_kms": rng.integers(500, 90_000, rows),
            "Fuel_Type": np.where(car, rng.choice(["Petrol", "Diesel"], rows), "Petrol"),
            "Selling_type": np.where(car, "Dealer", "Individual"),
            "Transmission": rng.choice(["Manual", "Automatic"], rows),
            "Owner": 0,
        }
    )


@pytest.fixture(scope="session")
def artificial_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "artificial.csv"
    make_artificial_vehicles().to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained(artificial_csv, tmp_path_factory):
    """Quick training on the artificial data."""
    out = tmp_path_factory.mktemp("trained")
    outcome = train.run(artificial_csv, out / "models", out / "reports", Settings.fast())
    return out, outcome
