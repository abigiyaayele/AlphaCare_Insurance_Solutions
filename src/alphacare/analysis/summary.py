"""Business figures per group, with bootstrap intervals that resample whole contracts."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def contract_bootstrap(
    data: pd.DataFrame,
    columns: list[str],
    statistic: Callable[[np.ndarray], np.ndarray],
    draws: int,
    seed: int,
) -> np.ndarray:
    """Recompute a statistic of column totals after resampling contracts.

    `statistic` receives an array of totals (draws x columns).
    """
    totals = data.groupby("contract_id")[columns].sum().to_numpy(float)
    rng = np.random.default_rng(seed)
    n = len(totals)
    out = np.empty((draws, len(columns)))
    for i in range(draws):
        out[i] = totals[rng.integers(0, n, n)].sum(axis=0)
    return statistic(out)


def loss_ratio(cost: float, premium: float) -> float:
    return cost / premium if premium else float("nan")


def summarise(data: pd.DataFrame, by: str, draws: int = 500, seed: int = 42) -> pd.DataFrame:
    rows = []
    for name, group in data.groupby(by):
        ratios = contract_bootstrap(
            group, ["capped_cost", "premium"], lambda t: t[:, 0] / t[:, 1], draws, seed
        )
        premium = group["premium"].sum()
        rows.append(
            {
                by: name,
                "cars": len(group),
                "claims_per_100_cars": 100 * group["claim_count"].mean(),
                "average_premium": group["premium"].mean(),
                "average_claim": loss_ratio(group["claim_cost"].sum(), group["claim_count"].sum()),
                "loss_ratio": loss_ratio(group["claim_cost"].sum(), premium),
                "loss_ratio_capped": loss_ratio(group["capped_cost"].sum(), premium),
                "capped_low": np.quantile(ratios, 0.025),
                "capped_high": np.quantile(ratios, 0.975),
            }
        )
    return pd.DataFrame(rows)
