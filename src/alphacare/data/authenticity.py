"""Decide which year of claims was really observed.

The files are described as claims from 2003 and 2004. Two checks show that 2004 is not usable:

1. Copies. Most 2004 claims are numbered 1,000,000 plus another claim's number. Where that other
   claim is in the file, the pair has the same cover, a new date and a payment about 2% higher,
   and 93% of the originals are 2003 claims.
2. Random links. A damage claim should belong to a car insured for damage. If claims were attached
   to cars at random, the share without the cover would equal the share in the whole portfolio.

A model trained on 2003 and tested on 2004 would be scored on its own training claims.
"""

from __future__ import annotations

import pandas as pd

COPY_OFFSET = 1_000_000
COVER_PREMIUM = {
    "Damage": "premium_damage",
    "Theft": "premium_theft",
    "Windscreen": "premium_windscreen",
}


def label_origin(claims: pd.DataFrame) -> pd.Series:
    """Label each claim `2003`, `2004 numbered as a copy` or `2004 other`."""
    origin = claims["date"].dt.year.astype(str)
    is_2004 = claims["date"].dt.year.eq(2004)
    is_copy = is_2004 & claims["claim_id"].ge(COPY_OFFSET)
    return origin.mask(is_copy, "2004 numbered as a copy").mask(is_2004 & ~is_copy, "2004 other")


def match_copies(claims: pd.DataFrame) -> pd.DataFrame:
    """Pair each renumbered claim with the claim it repeats, where that claim is in the file."""
    copies = claims[claims["claim_id"] >= COPY_OFFSET]
    copies = copies.assign(original_id=copies["claim_id"] - COPY_OFFSET)
    originals = claims[claims["claim_id"] < COPY_OFFSET].drop_duplicates("claim_id")
    return copies.merge(
        originals, left_on="original_id", right_on="claim_id", suffixes=("", "_original")
    )


def cover_consistency(claims: pd.DataFrame, premiums: pd.DataFrame) -> pd.DataFrame:
    """Share of claims on cars that never bought the cover, next to the random-link share."""
    cars = premiums[premiums["year"] == 2003].drop_duplicates("car_id").set_index("car_id")
    origin = label_origin(claims)
    rows = []
    for name, group in claims.groupby(origin):
        for cover, column in COVER_PREMIUM.items():
            subset = group[group["cover"] == cover]
            uninsured = subset["car_id"].map(cars[column]).eq(0)
            rows.append(
                {
                    "claims_from": name,
                    "cover": cover,
                    "claims": len(subset),
                    "share_without_cover": uninsured.mean(),
                    "share_if_random": cars[column].eq(0).mean(),
                }
            )
    return pd.DataFrame(rows)


def assess(claims: pd.DataFrame, premiums: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    in_2004 = claims["date"].dt.year.eq(2004)
    renumbered = claims["claim_id"].ge(COPY_OFFSET)
    matched = match_copies(claims)
    paid = matched[matched["payment_original"] > 0]
    summary = {
        "claims_2003": int((~in_2004).sum()),
        "claims_2004": int(in_2004.sum()),
        "claims_2004_numbered_as_copies": int(renumbered.sum()),
        "share_2004_numbered_as_copies": float(renumbered.sum() / max(in_2004.sum(), 1)),
        "copies_matched": int(matched["claim_id"].nunique()),
        "copies_matched_same_cover": float((matched["cover"] == matched["cover_original"]).mean()),
        "copies_matched_original_in_2003": float(matched["date_original"].dt.year.eq(2003).mean()),
        "median_payment_ratio": float((paid["payment"] / paid["payment_original"]).median()),
        "other_2004_claims_before_july": int(
            (in_2004 & ~renumbered & claims["date"].dt.month.lt(7)).sum()
        ),
    }
    return summary, cover_consistency(claims, premiums)
