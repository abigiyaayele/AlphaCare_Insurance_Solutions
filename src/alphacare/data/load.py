"""Read the R files into tidy frames with plain names and types."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyreadr

CLAIM_COLUMNS = {
    "IDpol": "car_id",
    "OccurDate": "date",
    "Payment": "payment",
    "IDclaim": "claim_id",
    "Guarantee": "cover",
}
PREMIUM_COLUMNS = {
    "IDpol": "car_id",
    "Year": "year",
    "DrivAge": "driver_age",
    "DrivGender": "gender",
    "MaritalStatus": "marital_status",
    "BonusMalus": "bonus_malus",
    "LicenceNb": "drivers",
    "PayFreq": "pay_frequency",
    "JobCode": "job",
    "VehAge": "vehicle_age",
    "VehClass": "vehicle_class",
    "VehPower": "vehicle_power",
    "VehGas": "fuel",
    "VehUsage": "usage",
    "Garage": "garage",
    "Area": "area",
    "Region": "region",
    "Channel": "channel",
    "Marketing": "marketing",
    "PremWindscreen": "premium_windscreen",
    "PremDamAll": "premium_damage",
    "PremFire": "premium_fire",
    "PremAcc1": "premium_accident_1",
    "PremAcc2": "premium_accident_2",
    "PremLegal": "premium_legal",
    "PremTPLM": "premium_liability",
    "PremTPLV": "premium_liability_extra",
    "PremServ": "premium_service",
    "PremTheft": "premium_theft",
    "PremTot": "premium",
}


def _read(path: Path, columns: dict[str, str]) -> pd.DataFrame:
    frame = next(iter(pyreadr.read_r(str(path)).values()))
    if missing := set(columns) - set(frame.columns):
        raise ValueError(f"{path.name} lacks columns {sorted(missing)}")
    frame = frame[list(columns)].rename(columns=columns)
    for column in frame.select_dtypes("category"):
        frame[column] = frame[column].astype(object)
    return frame


def read_premiums(path: Path) -> pd.DataFrame:
    frame = _read(path, PREMIUM_COLUMNS)
    whole = ["year", "driver_age", "drivers", "vehicle_age"]
    return frame.astype(dict.fromkeys(whole, "int64"))


def read_claims(path: Path) -> pd.DataFrame:
    frame = _read(path, CLAIM_COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"].astype(str))
    frame["claim_id"] = frame["claim_id"].astype("int64")
    frame["payment"] = frame["payment"].astype("float64")
    return frame
