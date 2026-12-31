"""Score new cars with the saved models."""

from __future__ import annotations

import joblib
import pandas as pd

from alphacare.config import Config
from alphacare.data.portfolio import CLASS_ORDER, COVERS, add_features
from alphacare.data.validate import RANGES
from alphacare.models.claims import CATEGORIES, FEATURES
from alphacare.models.pricing import assign_band

NUMBERS = ["driver_age", "bonus_malus", "drivers", "vehicle_age", "premium"]
INPUT_COLUMNS = [
    "car_id",
    *NUMBERS,
    "vehicle_class",
    "vehicle_power",
    *CATEGORIES,
    *[f"premium_{cover}" for cover in COVERS],
]


class InputError(ValueError):
    """A scoring file cannot be used; the message says why."""


def check_input(cars: pd.DataFrame) -> pd.DataFrame:
    if missing := [c for c in INPUT_COLUMNS if c not in cars]:
        raise InputError(f"Missing columns: {', '.join(missing)}")
    if cars.empty:
        raise InputError("The file has no rows")
    cars = cars.copy()
    if cars[INPUT_COLUMNS].isna().any(axis=None):
        empty = cars[INPUT_COLUMNS].isna().any()
        raise InputError(f"Empty values in: {', '.join(empty[empty].index)}")
    for column in [*NUMBERS, *[f"premium_{cover}" for cover in COVERS]]:
        cars[column] = pd.to_numeric(cars[column], errors="coerce")
        low, high = RANGES.get(column, (0, 50_000))
        if (bad := ~cars[column].between(low, high)).any():
            ids = cars.loc[bad, "car_id"].astype(str).head(3).tolist()
            raise InputError(f"{column} must be {low} to {high}. Check {', '.join(ids)}")
    if unknown := set(cars["vehicle_class"]) - set(CLASS_ORDER):
        raise InputError(f"Unknown vehicle_class: {', '.join(sorted(map(str, unknown)))}")
    if not cars["vehicle_power"].astype(str).str.fullmatch(r"P\d{1,2}").all():
        raise InputError("vehicle_power must look like P10")
    return cars


def score(cars: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Return expected claims and the price band for each car.

    A region or area the model has never seen is scored as an average one and flagged.
    """
    for name in ("claims", "price"):
        if not (config.models / f"{name}.joblib").exists():
            raise FileNotFoundError("No saved models. Run `alphacare run` first.")
    data = add_features(check_input(cars))
    claims = joblib.load(config.models / "claims.joblib")
    bundle = joblib.load(config.models / "price.joblib")
    # The encoder stores the categories it was trained on, in CATEGORIES order.
    encoder = claims["prepare"].named_transformers_["categories"]
    known = dict(zip(CATEGORIES, encoder.categories_, strict=True))
    unseen = pd.concat([~data[c].isin(known[c]) for c in CATEGORIES], axis=1)
    relative = bundle["model"].predict(data[FEATURES])
    return pd.DataFrame(
        {
            "car_id": data["car_id"],
            "premium": data["premium"],
            "expected_claims_per_100": 100 * claims.predict(data[FEATURES]),
            "claims_for_price_paid": relative,
            "price_band": assign_band(relative, bundle["edges"]),
            "unknown_category": unseen.any(axis=1),
        }
    )
