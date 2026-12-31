"""Split customers into a few plain-language risk segments.

A shallow tree finds the segments on one half of the contracts. The other half, which had no part
in choosing them, shows how they really behave.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from alphacare.analysis.hypothesis import split_half
from alphacare.analysis.summary import summarise

TRAITS = {
    "covers": "optional covers",
    "bonus_malus": "bonus-malus",
    "driver_age": "driver age",
    "vehicle_age": "car age",
    "power": "power class",
    "class_rank": "price class",
    "diesel": "diesel",
}


def traits(data: pd.DataFrame) -> pd.DataFrame:
    return data.assign(
        covers=data.filter(regex="^has_").sum(axis=1), diesel=(data["fuel"] == "Diesel").astype(int)
    )[list(TRAITS)]


def describe_leaves(tree: DecisionTreeRegressor) -> dict[int, str]:
    """Turn each path through the tree into words. All traits are whole numbers."""
    t = tree.tree_
    names: dict[int, str] = {}

    def walk(node: int, bounds: dict[str, tuple[float, float]]) -> None:
        if t.children_left[node] == -1:
            names[node] = ", ".join(_phrase(k, *v) for k, v in bounds.items()) or "everyone"
            return
        trait = list(TRAITS)[t.feature[node]]
        low, high = bounds.get(trait, (-np.inf, np.inf))
        cut = t.threshold[node]
        walk(t.children_left[node], {**bounds, trait: (low, min(high, cut))})
        walk(t.children_right[node], {**bounds, trait: (max(low, cut), high)})

    walk(0, {})
    return names


def _phrase(trait: str, low: float, high: float) -> str:
    label = TRAITS[trait]
    if trait == "diesel":
        return "diesel" if low >= 0 else "not diesel"
    if np.isinf(low):
        return f"{label} up to {int(np.floor(high))}"
    if np.isinf(high):
        return f"{label} {int(np.floor(low)) + 1} or more"
    return f"{label} {int(np.floor(low)) + 1} to {int(np.floor(high))}"


def assign_segments(data: pd.DataFrame, leaves: int, seed: int) -> tuple[pd.Series, np.ndarray]:
    """Return every car's segment, and which cars were used to find the segments."""
    X = traits(data)
    learn = split_half(data["contract_id"]).to_numpy() == 0
    tree = DecisionTreeRegressor(
        criterion="poisson", max_leaf_nodes=leaves, min_samples_leaf=1000, random_state=seed
    ).fit(X[learn], data.loc[learn, "claim_count"])
    names = describe_leaves(tree)
    segment = pd.Series(tree.apply(X), index=data.index).map(names)
    return segment, learn


def segment_table(data: pd.DataFrame, leaves: int, draws: int, seed: int) -> pd.DataFrame:
    segment, learn = assign_segments(data, leaves, seed)
    table = summarise(data[~learn].assign(segment=segment[~learn]), "segment", draws, seed)
    learned = 100 * data.loc[learn, "claim_count"].groupby(segment[learn]).mean()
    table.insert(2, "claims_per_100_when_learned", table["segment"].map(learned))
    return table.sort_values("claims_per_100_cars", ignore_index=True)
