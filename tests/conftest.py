"""A small invented portfolio with the same columns as the real files. Used by tests only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphacare.data.portfolio import CLASS_ORDER


def make_premiums(contracts: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cars = rng.integers(1, 4, contracts)
    contract = np.repeat(np.arange(contracts), cars)
    n = len(contract)
    region = rng.choice(["Center", "Headquarters", "Paris area", "South West"], contracts)
    area = rng.choice(["A2", "A3", "A5"], contracts)
    held = {c: rng.random(n) < p for c, p in [("windscreen", 0.85), ("damage", 0.5)]}
    frame = pd.DataFrame(
        {
            "car_id": [f"{c}.{i}a" for c, i in zip(contract, range(n), strict=True)],
            "year": 2003,
            "driver_age": rng.integers(18, 85, n),
            "gender": rng.choice(["F", "M"], n),
            "marital_status": rng.choice(["Single", None], n),
            "bonus_malus": rng.integers(50, 110, n).astype(float),
            "drivers": rng.integers(1, 4, n),
            "pay_frequency": rng.choice(["Annual", "Monthly"], n),
            "job": None,
            "vehicle_age": rng.integers(0, 25, n),
            "vehicle_class": rng.choice(CLASS_ORDER[:5], n),
            "vehicle_power": rng.choice(["P8", "P10", "P12"], n),
            "fuel": rng.choice(["Regular", "Diesel"], n),
            "usage": "Private+trip to office",
            "garage": rng.choice(["Street", "Closed zbox"], n),
            "area": area[contract],
            "region": region[contract],
            "channel": rng.choice(["A", "B"], n),
            "marketing": "M1",
            "premium_windscreen": np.where(held["windscreen"], 20.0, 0.0),
            "premium_damage": np.where(held["damage"], 120.0, 0.0),
            "premium_fire": rng.choice([0.0, 5.0], n),
            "premium_accident_1": rng.choice([0.0, 30.0], n),
            "premium_accident_2": rng.choice([0.0, 40.0], n),
            "premium_legal": 10.0,
            "premium_liability": rng.uniform(80, 250, n).round(1),
            "premium_liability_extra": 5.0,
            "premium_service": 50.0,
            "premium_theft": rng.choice([0.0, 45.0], n),
        }
    )
    frame["premium"] = frame.filter(regex="^premium_").sum(axis=1)
    return frame


def make_claims(premiums: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    count = rng.poisson(0.25, len(premiums))
    car = np.repeat(premiums["car_id"].to_numpy(), count)
    return pd.DataFrame(
        {
            "car_id": car,
            "date": pd.Timestamp("2003-01-01")
            + pd.to_timedelta(rng.integers(0, 365, len(car)), "D"),
            "payment": rng.lognormal(6, 1, len(car)).round(),
            "claim_id": np.arange(len(car)) + 1,
            "cover": rng.choice(["TPL", "Windscreen"], len(car)),
        }
    )


@pytest.fixture(scope="session")
def premiums() -> pd.DataFrame:
    return make_premiums()


@pytest.fixture(scope="session")
def claims(premiums: pd.DataFrame) -> pd.DataFrame:
    return make_claims(premiums)
