"""Build the analysis table: one row per insured car in the chosen year."""

from __future__ import annotations

import pandas as pd

CLASS_ORDER = [
    "Cheapest",
    "Cheaper",
    "Cheap",
    "Medium low",
    "Medium",
    "Medium high",
    "Expensive",
    "More expensive",
    "Most expensive",
]
COVERS = ["windscreen", "damage", "fire", "accident_1", "accident_2", "theft"]


def add_features(cars: pd.DataFrame, min_group_size: int = 0) -> pd.DataFrame:
    """Add model features. Uses only what the insurer knows before any claim."""
    out = cars.copy()
    out["power"] = out["vehicle_power"].str.removeprefix("P").astype(int)
    rank = {name: i for i, name in enumerate(CLASS_ORDER)}
    out["class_rank"] = out["vehicle_class"].map(rank)
    if out["class_rank"].isna().any():
        unknown = sorted(set(out["vehicle_class"]) - set(rank))
        raise ValueError(f"Unknown vehicle classes: {unknown}")
    for cover in COVERS:
        out[f"has_{cover}"] = (out[f"premium_{cover}"] > 0).astype(int)
    if min_group_size:
        sizes = out["area"].map(out["area"].value_counts())
        out["area"] = out["area"].where(sizes >= min_group_size, "Other")
    return out


def build_portfolio(
    premiums: pd.DataFrame,
    claims: pd.DataFrame,
    year: int = 2003,
    cap: float = 20_000,
    min_group_size: int = 500,
) -> pd.DataFrame:
    # Three cars have two 2003 records that differ by one year's price rise and small details.
    # The cheaper one matches the 2003 price list.
    cars = (
        premiums[premiums["year"] == year]
        .sort_values(["car_id", "premium"])
        .drop_duplicates("car_id")
        .reset_index(drop=True)
    )
    if cars.empty:
        raise ValueError(f"No premium records for {year}")
    in_year = claims[claims["date"].dt.year == year]
    totals = in_year.groupby("car_id")["payment"].agg(claim_count="size", claim_cost="sum")
    cars = cars.join(totals, on="car_id").fillna({"claim_count": 0, "claim_cost": 0.0})
    cars["claim_count"] = cars["claim_count"].astype(int)
    if cars["claim_count"].sum() != len(in_year):
        raise ValueError("Some claims were lost when joining them to cars")
    # One customer can insure several cars, so rows with the same contract are not independent.
    cars["contract_id"] = cars["car_id"].str.split(".").str[0]
    cars["capped_cost"] = cars["claim_cost"].clip(upper=cap)
    cars["margin"] = cars["premium"] - cars["claim_cost"]
    # Marketing repeats Garage under other names, so it adds nothing.
    return add_features(cars, min_group_size).drop(columns=["marketing", "year"])
