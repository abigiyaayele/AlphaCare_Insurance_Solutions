"""Predict claims per car and compare the models with the insurer's own price.

Every prediction is out of fold, and folds are split by contract, so no model is scored on a
customer it has seen. Gender is left out on purpose: EU law has barred it from pricing since
December 2012 (Court of Justice case C-236/09). Marital status and job are left out because
two thirds of cars have none recorded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import TweedieRegressor
from sklearn.metrics import d2_tweedie_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)

from alphacare.analysis.summary import contract_bootstrap
from alphacare.data.portfolio import COVERS

CURVED = ["bonus_malus", "driver_age", "vehicle_age"]
LINEAR = ["power", "class_rank", "drivers"]
FLAGS = [f"has_{cover}" for cover in COVERS]
CATEGORIES = ["region", "area", "fuel", "garage", "channel", "pay_frequency", "usage"]
FEATURES = [*CURVED, *LINEAR, *FLAGS, *CATEGORIES]
COST_GRID = {"model__alpha": [0.001, 0.01, 0.1, 0.3]}
LIMITS = {"bonus_malus": (50, 120), "driver_age": (18, 80), "vehicle_age": (0, 25)}


def _limit(frame: pd.DataFrame) -> pd.DataFrame:
    """Stop a few extreme values from bending the curves."""
    return frame.assign(**{c: frame[c].clip(*LIMITS[c]) for c in frame.columns})


class CoverRates(RegressorMixin, BaseEstimator):
    """Baseline: a claim rate for each number of optional covers held."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> CoverRates:
        held = X[FLAGS].sum(axis=1)
        self.mean_ = float(np.mean(y))
        self.rates_ = pd.Series(np.asarray(y), index=held.to_numpy()).groupby(level=0).mean()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        rates = X[FLAGS].sum(axis=1).map(self.rates_).fillna(self.mean_)
        return rates.clip(lower=1e-6).to_numpy(float)


def glm(alpha: float = 0.01, power: float = 1) -> Pipeline:
    """Poisson model of claims (power 1), or Tweedie model of cost (power between 1 and 2)."""
    curves = Pipeline(
        [
            ("limit", FunctionTransformer(_limit, feature_names_out="one-to-one")),
            ("spline", SplineTransformer(n_knots=4, degree=3, include_bias=False)),
        ]
    )
    prepare = ColumnTransformer(
        [
            ("curved", curves, CURVED),
            ("linear", StandardScaler(), LINEAR),
            ("flags", "passthrough", FLAGS),
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        ]
    )
    model = TweedieRegressor(power=power, alpha=alpha, link="log", solver="newton-cholesky")
    return Pipeline([("prepare", prepare), ("model", model)])


def boosted_trees(seed: int = 42) -> Pipeline:
    prepare = ColumnTransformer(
        [
            ("numbers", "passthrough", [*CURVED, *LINEAR, *FLAGS]),
            ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
        ]
    ).set_output(transform="pandas")
    trees = LGBMRegressor(
        objective="poisson",
        learning_rate=0.04,
        min_child_samples=300,
        random_state=seed,
        n_jobs=2,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    return Pipeline([("prepare", prepare), ("model", trees)])


def candidates(seed: int) -> dict[str, tuple[BaseEstimator, dict]]:
    return {
        "Covers held (baseline)": (CoverRates(), {}),
        "Poisson GLM": (glm(), {"model__alpha": [0.0003, 0.001, 0.01, 0.1]}),
        "Boosted trees": (
            boosted_trees(seed),
            {"model__n_estimators": [60, 120, 200], "model__num_leaves": [4, 8]},
        ),
    }


def tweedie_score(estimator: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """Deviance explained, using the power that the model was built with."""
    return d2_tweedie_score(y, estimator.predict(X), power=estimator["model"].power)


def tune(
    estimator: BaseEstimator, grid: dict, X: pd.DataFrame, y: pd.Series, groups: pd.Series, **fit
) -> BaseEstimator:
    """Choose settings with folds inside the training data only."""
    if not grid:
        return clone(estimator).fit(X, y)
    is_glm = isinstance(estimator["model"], TweedieRegressor)
    scoring = tweedie_score if is_glm else "neg_mean_poisson_deviance"
    search = GridSearchCV(estimator, grid, scoring=scoring, cv=GroupKFold(3), n_jobs=2)
    return search.fit(X, y, groups=groups, **fit).best_estimator_


def out_of_fold(data: pd.DataFrame, folds: int, seed: int) -> pd.DataFrame:
    """Predicted claims per car from each model, plus two references."""
    X, y, groups = data[FEATURES], data["claim_count"], data["contract_id"]
    names = [*candidates(seed), "Cost model (Tweedie GLM)", "Insurer's price"]
    result = pd.DataFrame(index=data.index, columns=["Average", *names])
    result["Average"] = y.mean()  # a constant ranks nothing, whichever fold it comes from
    for train, test in GroupKFold(folds).split(X, y, groups):
        rows = data.index[test]
        rate = y.iloc[train].sum() / data["premium"].iloc[train].sum()
        result.loc[rows, "Insurer's price"] = data["premium"].iloc[test] * rate
        for name, (estimator, grid) in candidates(seed).items():
            model = tune(estimator, grid, X.iloc[train], y.iloc[train], groups.iloc[train])
            result.loc[rows, name] = model.predict(X.iloc[test])
        # Trained on cost instead of claims, then rescaled so that it predicts the same total.
        spend = data["capped_cost"].iloc[train]
        cost_model = tune(
            glm(power=1.5), COST_GRID, X.iloc[train], spend / spend.mean(), groups.iloc[train]
        )
        result.loc[rows, "Cost model (Tweedie GLM)"] = (
            cost_model.predict(X.iloc[test]) * y.iloc[train].mean()
        )
    return result.astype(float)


def poisson_deviance(y: np.ndarray, predicted: np.ndarray) -> float:
    ratio = np.where(y > 0, y / predicted, 1.0)
    return float(2 * np.mean(y * np.log(ratio) - (y - predicted)))


def gini(outcome: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None) -> float:
    """How well a score ranks cost: 0 is random, higher is better.

    Cars with equal scores share their outcome, so ties cannot be ranked by accident.
    """
    weight = np.ones(len(outcome)) if weight is None else weight
    _, tied = np.unique(-np.asarray(score), return_inverse=True)
    cost = np.bincount(tied, weights=outcome * weight)
    size = np.bincount(tied, weights=weight)
    captured = np.concatenate([[0], np.cumsum(cost) / cost.sum()])
    covered = np.concatenate([[0], np.cumsum(size) / size.sum()])
    return float(2 * np.trapezoid(captured, covered) - 1)


def compare(data: pd.DataFrame, predictions: pd.DataFrame, draws: int, seed: int) -> pd.DataFrame:
    """Score each model, with intervals from resampling contracts."""
    y = data["claim_count"].to_numpy(float)
    cost = data["capped_cost"].to_numpy(float)
    base = poisson_deviance(y, predictions["Average"].to_numpy())
    contract = pd.factorize(data["contract_id"])[0]
    rng = np.random.default_rng(seed)
    n = int(np.max(contract)) + 1
    weights = [np.bincount(rng.integers(0, n, n), minlength=n)[contract] for _ in range(draws)]
    reference = predictions["Insurer's price"].to_numpy()
    reference_draws = np.array([gini(cost, reference, w) for w in weights])
    rows = []
    for name, column in predictions.items():
        score = column.to_numpy()
        draws_cost = np.array([gini(cost, score, w) for w in weights])
        gap = draws_cost - reference_draws
        rows.append(
            {
                "model": name,
                "deviance_explained": 1 - poisson_deviance(y, score) / base,
                "predicted_to_actual": score.sum() / y.sum(),
                "gini_claims": gini(y, score),
                "gini_cost": gini(cost, score),
                "gini_cost_low": np.quantile(draws_cost, 0.025),
                "gini_cost_high": np.quantile(draws_cost, 0.975),
                "gap_to_price": gini(cost, score) - gini(cost, reference),
                "gap_low": np.quantile(gap, 0.025),
                "gap_high": np.quantile(gap, 0.975),
            }
        )
    return pd.DataFrame(rows)


def calibration(data: pd.DataFrame, predicted: pd.Series, bins: int = 10) -> pd.DataFrame:
    band = pd.qcut(predicted.rank(method="first"), bins, labels=False) + 1
    frame = data.assign(predicted=predicted, band=band)
    table = frame.groupby("band", as_index=False).agg(
        cars=("predicted", "size"), predicted=("predicted", "mean"), actual=("claim_count", "mean")
    )
    spread = []
    for _, group in frame.groupby("band"):
        rates = contract_bootstrap(
            group.assign(cars=1), ["claim_count", "cars"], lambda t: t[:, 0] / t[:, 1], 300, 0
        )
        spread.append(np.quantile(rates, [0.025, 0.975]))
    table[["low", "high"]] = np.array(spread)
    return table


def relativities(data: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    """Average predicted rate when every car is given one value, against the first value.

    This explains the model in the unit an underwriter uses: "times the rate of ...".
    """
    probes = {
        "bonus_malus": [50, 60, 76, 95, 110],
        "driver_age": [38, 20, 28, 50, 65],
        "vehicle_age": [7, 0, 3, 12, 18],
        **{flag: [0, 1] for flag in FLAGS},
        **{c: data[c].value_counts().index.tolist() for c in CATEGORIES},
    }
    sample = data[FEATURES].sample(min(len(data), 4000), random_state=0)
    rows = []
    for feature, values in probes.items():
        rates = [model.predict(sample.assign(**{feature: value})).mean() for value in values]
        rows += [
            {"feature": feature, "value": str(value), "relative_rate": rate / rates[0]}
            for value, rate in zip(values, rates, strict=True)
        ]
    return pd.DataFrame(rows)
