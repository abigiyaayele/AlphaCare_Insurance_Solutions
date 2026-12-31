"""Test whether risk and profit differ between groups of customers.

"Risk" is claim frequency and claim severity. "Profit" is the margin in money per car, and the loss
ratio (claims divided by premium), which asks whether the price already reflects the risk.

Three choices matter here:

* One contract can hold several cars, so standard errors are clustered by contract.
* Twelve tests are run, so p-values are adjusted with Holm's method.
* Claim costs are extremely skewed, so the margin and frequency results are repeated with a
  permutation test, which does not rely on a normal approximation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

CONTROLS = [
    "has_windscreen",
    "has_damage",
    "has_fire",
    "has_accident_1",
    "has_accident_2",
    "has_theft",
    "bonus_malus",
    "driver_age",
    "vehicle_age",
    "power",
    "class_rank",
    "drivers",
    "C(fuel)",
    "C(garage)",
]


@dataclass(frozen=True)
class Fit:
    p_value: float
    effects: pd.DataFrame  # one row per non-reference group: effect, low, high


def _clustered(formula: str, data: pd.DataFrame, group: str, family, per: str | None = None) -> Fit:
    """Fit a GLM with standard errors clustered by contract. `per` names a size to divide by."""
    codes = pd.factorize(data["contract_id"])[0]
    offset = np.log(data[per]) if per else None
    model = smf.glm(formula, data, family=family, offset=offset)
    result = model.fit(cov_type="cluster", cov_kwds={"groups": codes})
    index = [i for i, name in enumerate(result.params.index) if name.startswith(f"C({group}")]
    contrast = np.eye(len(result.params))[index]
    names = [result.params.index[i].split("[T.")[1].rstrip("]") for i in index]
    interval = result.conf_int().iloc[index].to_numpy()
    effects = pd.DataFrame(
        {
            "group": names,
            "effect": result.params.iloc[index].to_numpy(),
            "low": interval[:, 0],
            "high": interval[:, 1],
        }
    )
    return Fit(float(result.wald_test(contrast, scalar=True).pvalue), effects)


def _term(data: pd.DataFrame, group: str) -> str:
    reference = data[group].value_counts().idxmax()
    return f"C({group}, Treatment({reference!r}))"


def test_frequency(data: pd.DataFrame, group: str, controls: list[str] | None = None) -> Fit:
    """Poisson model of claims per car. Effects are rate ratios against the largest group."""
    formula = " + ".join([f"claim_count ~ {_term(data, group)}", *(controls or [])])
    fit = _clustered(formula, data, group, sm.families.Poisson())
    fit.effects[["effect", "low", "high"]] = np.exp(fit.effects[["effect", "low", "high"]])
    return fit


def test_severity(data: pd.DataFrame, group: str) -> Fit:
    """Typical cost per claim among cars with a paid claim, as a ratio of geometric means."""
    paid = data[data["claim_cost"] > 0]
    paid = paid.assign(log_cost=np.log(paid["claim_cost"] / paid["claim_count"]))
    fit = _clustered(f"log_cost ~ {_term(paid, group)}", paid, group, sm.families.Gaussian())
    fit.effects[["effect", "low", "high"]] = np.exp(fit.effects[["effect", "low", "high"]])
    return fit


def test_margin(data: pd.DataFrame, group: str, column: str = "capped_margin") -> Fit:
    """Premium minus claims per car. Effects are differences in currency units."""
    return _clustered(f"{column} ~ {_term(data, group)}", data, group, sm.families.Gaussian())


def test_loss_ratio(data: pd.DataFrame, group: str) -> Fit:
    """Claims per unit of premium. Effects are loss-ratio multiples of the largest group."""
    formula = f"capped_cost ~ {_term(data, group)}"
    fit = _clustered(formula, data, group, sm.families.Poisson(), "premium")
    fit.effects[["effect", "low", "high"]] = np.exp(fit.effects[["effect", "low", "high"]])
    return fit


def permutation_p_value(
    data: pd.DataFrame, group: str, column: str, permutations: int, seed: int
) -> float:
    """Shuffle group labels between contracts and count how often the spread is as large."""
    contracts = data.groupby("contract_id").agg(
        total=(column, "sum"),
        cars=(column, "size"),
        label=(group, "first"),
        labels=(group, "nunique"),
    )
    contracts = contracts[contracts["labels"] == 1]  # a contract that spans groups has no label
    labels = pd.factorize(contracts["label"])[0]
    total = contracts["total"].to_numpy(float)
    cars = contracts["cars"].to_numpy(float)
    overall = total.sum() / cars.sum()

    def spread(codes: np.ndarray) -> float:
        n = np.bincount(codes, weights=cars)
        mean = np.bincount(codes, weights=total) / n
        return float((n * (mean - overall) ** 2).sum())

    rng = np.random.default_rng(seed)
    observed = spread(labels)
    hits = sum(spread(rng.permutation(labels)) >= observed for _ in range(permutations))
    return (hits + 1) / (permutations + 1)


def split_half(contract_ids: pd.Series) -> pd.Series:
    """Assign each contract to one of two halves, the same way on every machine."""
    unique = contract_ids.unique()
    half = {c: hashlib.md5(str(c).encode()).digest()[0] % 2 for c in unique}
    return contract_ids.map(half)


def detectable_rate_ratio(data: pd.DataFrame, group: str) -> float:
    """Smallest rate ratio between two groups that this sample finds 80% of the time."""
    claims = data.groupby(group)["claim_count"].sum()
    if len(claims) != 2:
        raise ValueError("Defined for two groups only")
    return float(np.exp((1.959964 + 0.841621) * np.sqrt((1 / claims).sum())))


def run_tests(
    data: pd.DataFrame,
    groups: list[str],
    alpha: float,
    permutations: int,
    seed: int,
    controls: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one row per test, and the size of every group's effect."""
    halves = split_half(data["contract_id"])
    tests, effects = [], []
    for group in groups:
        for metric, function, column in [
            ("frequency", test_frequency, "claim_count"),
            ("severity", test_severity, None),
            ("margin", test_margin, "capped_margin"),
            ("loss_ratio", test_loss_ratio, None),
        ]:
            fit = function(data, group)
            row = {"group_by": group, "metric": metric, "p_value": fit.p_value}
            if column:
                row["p_permutation"] = permutation_p_value(data, group, column, permutations, seed)
            row["p_first_half"] = function(data[halves == 0], group).p_value
            row["p_second_half"] = function(data[halves == 1], group).p_value
            if metric == "frequency" and controls:
                row["p_like_for_like"] = test_frequency(data, group, controls).p_value
            if metric == "margin" and "margin" in data:
                row["p_without_cap"] = test_margin(data, group, "margin").p_value
            tests.append(row)
            effects.append(fit.effects.assign(group_by=group, metric=metric))
    table = pd.DataFrame(tests)
    table["p_holm"] = multipletests(table["p_value"], method="holm")[1]
    # A result counts only if it survives Holm and, where one exists, the permutation test.
    permutation_agrees = table["p_permutation"].isna() | (table["p_permutation"] < alpha)
    table["supported"] = (table["p_holm"] < alpha) & permutation_agrees
    table["holds_in_both_halves"] = table[["p_first_half", "p_second_half"]].max(axis=1) < alpha
    return table, pd.concat(effects, ignore_index=True)


# These are analysis functions, not pytest tests, although their names start with "test_".
for _function in (test_frequency, test_severity, test_margin, test_loss_ratio):
    _function.__test__ = False  # type: ignore[attr-defined]
