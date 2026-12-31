"""Data quality checks. An `error` stops the pipeline; a `warning` is reported."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

ALLOWED = {
    "gender": {"F", "M"},
    "region": {"Center", "Headquarters", "Paris area", "South West"},
    "fuel": {"Regular", "Diesel"},
}
RANGES = {
    "driver_age": (18, 110),
    "bonus_malus": (50, 350),
    "drivers": (1, 20),
    "vehicle_age": (0, 100),
    "premium": (1, 50_000),
}
MAY_BE_MISSING = {"marital_status", "job"}


class DataQualityError(ValueError):
    """The input breaks a rule that the analysis depends on."""


@dataclass(frozen=True)
class Check:
    name: str
    level: str
    failures: int
    detail: str

    @property
    def passed(self) -> bool:
        return self.failures == 0


def check_portfolio(premiums: pd.DataFrame, claims: pd.DataFrame) -> list[Check]:
    checks = []

    def add(name: str, level: str, failures: int, detail: str) -> None:
        checks.append(Check(name, level, int(failures), detail))

    required = premiums.drop(columns=list(MAY_BE_MISSING))
    add("required fields present", "error", required.isna().any(axis=1).sum(), "premium rows")
    for column, allowed in ALLOWED.items():
        add(f"{column} is known", "error", (~premiums[column].isin(allowed)).sum(), "premium rows")
    for column, (low, high) in RANGES.items():
        bad = ~premiums[column].between(low, high)
        add(f"{column} within {low} to {high}", "error", bad.sum(), "premium rows")
    parts = premiums.filter(regex="^premium_").sum(axis=1)
    add(
        "cover premiums add up to the total",
        "error",
        ((parts - premiums["premium"]).abs() > 0.05).sum(),
        "premium rows",
    )
    add("claim payments are not negative", "error", (claims["payment"] < 0).sum(), "claims")
    orphans = ~claims["car_id"].isin(premiums["car_id"])
    add("every claim belongs to an insured car", "error", orphans.sum(), "claims")
    repeats = premiums.duplicated(["car_id", "year"]).sum()
    add("one premium record per car and year", "warning", repeats, "extra premium rows")
    for column in sorted(MAY_BE_MISSING):
        add(f"{column} is recorded", "warning", premiums[column].isna().sum(), "premium rows")
    add("cars are at most 40 years old", "warning", (premiums["vehicle_age"] > 40).sum(), "rows")
    add("claims have a payment", "warning", (claims["payment"] == 0).sum(), "closed at zero")
    return checks


def enforce(checks: list[Check]) -> pd.DataFrame:
    """Raise if an error-level check failed; otherwise return the report."""
    failed = [c for c in checks if c.level == "error" and not c.passed]
    if failed:
        raise DataQualityError("; ".join(f"{c.name}: {c.failures} {c.detail}" for c in failed))
    return pd.DataFrame([{**asdict(c), "passed": c.passed} for c in checks])
