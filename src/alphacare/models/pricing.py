"""Find customers whose price is out of line with their claims.

The insurer's price already ranks risk well, so the question is not "what should the premium be"
but "where is the current premium too high or too low". The model predicts each car's loss ratio
(claims divided by premium) relative to the portfolio. Cars are then put in five bands, and each
band is judged on what it really claimed, with predictions made only for unseen customers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from alphacare.analysis.summary import contract_bootstrap
from alphacare.models.claims import COST_GRID, FEATURES, glm, tune

POWER = 1.5
BANDS = 5


def fit_price_model(data: pd.DataFrame) -> Pipeline:
    """Tweedie model of cost with premium as the exposure.

    Dividing cost by premium and weighting by premium^(2 - power) is the same model as an offset
    of log(premium), which scikit-learn does not offer.
    """
    target = data["capped_cost"] / data["premium"]
    target = target / (data["capped_cost"].sum() / data["premium"].sum())
    weight = data["premium"] ** (2 - POWER)
    return tune(
        glm(power=POWER),
        COST_GRID,
        data[FEATURES],
        target,
        data["contract_id"],
        model__sample_weight=(weight / weight.mean()).to_numpy(),
    )


def out_of_fold_relative_loss(data: pd.DataFrame, folds: int) -> pd.Series:
    relative = pd.Series(index=data.index, dtype=float)
    for train, test in GroupKFold(folds).split(data, groups=data["contract_id"]):
        model = fit_price_model(data.iloc[train])
        relative.iloc[test] = model.predict(data[FEATURES].iloc[test])
    return relative


def band_edges(relative: pd.Series) -> list[float]:
    return relative.quantile(np.linspace(0, 1, BANDS + 1)[1:-1]).tolist()


def assign_band(relative: pd.Series | np.ndarray, edges: list[float]) -> np.ndarray:
    """1 is the lowest claims for the price paid, 5 the highest."""
    return np.searchsorted(edges, np.asarray(relative), side="left") + 1


def break_even_growth(cut: float, loss_ratio: float) -> float:
    """Extra customers needed for a price cut to keep the same margin in money.

    Costs other than claims are not in the data, so the true figure is higher.
    """
    before, after = 1 - loss_ratio, 1 - cut - loss_ratio
    if after <= 0:
        raise ValueError("The cut leaves no margin")
    return before / after - 1


def supported_change(low: float, high: float, target: float, limit: float) -> float:
    """The change that the evidence supports, not the most likely one.

    A cut uses the top of the loss-ratio interval and a rise uses the bottom. If the portfolio's
    loss ratio lies inside the interval, the price stays as it is.
    """
    if high < target:
        return max(high / target - 1, -limit)
    if low > target:
        return min(low / target - 1, limit)
    return 0.0


def review_groups(
    data: pd.DataFrame, label: pd.Series, limit: float, draws: int, seed: int
) -> pd.DataFrame:
    """Compare each group's loss ratio with the portfolio's and say what change is supported.

    Two safeguards apply. The intervals are widened for the number of groups looked at
    (Bonferroni). And a change must also hold when the flat service fee is left out of the
    premium: the claims file has no service claims, so that fee makes small policies look
    more profitable than they may be.
    """
    data = data.assign(net_premium=data["premium"] - data["premium_service"])
    cost = data["capped_cost"].sum()
    targets = {c: cost / data[c].sum() for c in ("premium", "net_premium")}
    tail = 0.05 / label.nunique() / 2
    rows = []
    for name, group in data.groupby(label):
        row: dict = {
            "group": name,
            "cars": len(group),
            "average_premium": group["premium"].mean(),
            "claims_per_100_cars": 100 * group["claim_count"].mean(),
            "loss_ratio": group["capped_cost"].sum() / group["premium"].sum(),
            "uncapped_loss_ratio": group["claim_cost"].sum() / group["premium"].sum(),
        }
        changes = []
        for column, target in targets.items():
            ratios = contract_bootstrap(
                group, ["capped_cost", column], lambda t: t[:, 0] / t[:, 1], draws, seed
            )
            low, high = np.quantile(ratios, [tail, 1 - tail])
            changes.append(supported_change(low, high, target, limit))
            if column == "premium":
                row |= {"low": low, "high": high}
            else:
                row["loss_ratio_without_fee"] = group["capped_cost"].sum() / group[column].sum()
        agree = changes[0] * changes[1] > 0
        change = min(changes, key=abs) if agree else 0.0
        row |= {
            "supported_change": change,
            "premium_effect": change * group["premium"].sum(),
            "break_even_growth": (
                break_even_growth(-change, row["loss_ratio"]) if change < 0 else np.nan
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def test_candidate(
    data: pd.DataFrame,
    segment: pd.Series,
    learn: np.ndarray,
    limit: float,
    draws: int,
    seed: int,
) -> dict:
    """Test one segment chosen in advance: the one with the fewest claims in the learning half.

    Choosing on one half and testing once on the other needs no correction for many looks.
    """
    rates = data.loc[learn, "claim_count"].groupby(segment[learn]).mean()
    chosen = rates.idxmin()
    unseen = data[~learn].assign(net_premium=lambda d: d["premium"] - d["premium_service"])
    group = unseen[segment[~learn] == chosen]
    result: dict = {
        "segment": chosen,
        "cars_unseen": len(group),
        "cars_all": int((segment == chosen).sum()),
        "average_premium": group["premium"].mean(),
    }
    changes = []
    for key, column in {"with_fee": "premium", "without_fee": "net_premium"}.items():
        target = unseen["capped_cost"].sum() / unseen[column].sum()
        ratios = contract_bootstrap(
            group, ["capped_cost", column], lambda t: t[:, 0] / t[:, 1], draws, seed
        )
        low, high = np.quantile(ratios, [0.025, 0.975])
        changes.append(supported_change(low, high, target, limit))
        actual = group["capped_cost"].sum() / group[column].sum()
        result[key] = {"loss_ratio": actual, "low": low, "high": high, "portfolio": target}
    change = min(changes, key=abs) if changes[0] * changes[1] > 0 else 0.0
    result["largest_supported_change"] = change
    if change < 0:
        loss_ratio = result["with_fee"]["loss_ratio"]
        result["break_even_growth"] = break_even_growth(-change, loss_ratio)
    return result


test_candidate.__test__ = False  # type: ignore[attr-defined]  # not a pytest test


def lowest_band_gap(data: pd.DataFrame, band: np.ndarray, draws: int, seed: int) -> dict:
    """Loss ratio of band 1 divided by that of all other bands, resampling whole contracts."""
    first = band == 1
    columns = {
        "cost_1": data["capped_cost"].where(first, 0),
        "premium_1": data["premium"].where(first, 0),
        "cost_rest": data["capped_cost"].where(~first, 0),
        "premium_rest": data["premium"].where(~first, 0),
    }
    frame = data[["contract_id"]].assign(**columns)

    def ratio(t: np.ndarray) -> np.ndarray:
        return (t[:, 0] / t[:, 1]) / (t[:, 2] / t[:, 3])

    totals = frame[list(columns)].sum().to_numpy()[None, :]
    draws_ratio = contract_bootstrap(frame, list(columns), ratio, draws, seed)
    low, high = np.quantile(draws_ratio, [0.025, 0.975])
    return {"ratio": float(ratio(totals)[0]), "low": float(low), "high": float(high)}


def profile(data: pd.DataFrame, band: np.ndarray) -> pd.DataFrame:
    """What the cars in each band look like, for people who will act on it."""
    frame = pd.DataFrame(
        {
            "driver age": data["driver_age"],
            "bonus-malus": data["bonus_malus"],
            "car age": data["vehicle_age"],
            "engine power class": data["power"],
            "optional covers held": data.filter(regex="^has_").sum(axis=1),
            "% with damage cover": 100 * data["has_damage"],
            "% diesel": 100 * (data["fuel"] == "Diesel"),
            "% parked in a closed box": 100 * (data["garage"] == "Closed zbox"),
            "% paying yearly": 100 * (data["pay_frequency"] == "Annual"),
            "% in Center region": 100 * (data["region"] == "Center"),
        }
    )
    table = frame.groupby(band).mean().T
    table.columns = [f"band_{c}" for c in table.columns]
    table.insert(0, "all", frame.mean())
    return table.rename_axis("trait").reset_index()
