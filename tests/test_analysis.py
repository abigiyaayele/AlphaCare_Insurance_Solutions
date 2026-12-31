import numpy as np
import pandas as pd
import pytest

from alphacare.analysis.hypothesis import (
    permutation_p_value,
    run_tests,
    split_half,
    test_frequency,
    test_loss_ratio,
)
from alphacare.analysis.segments import assign_segments, segment_table
from alphacare.analysis.summary import contract_bootstrap, summarise
from alphacare.data.portfolio import build_portfolio


def two_groups(rate_b: float, contracts: int = 2500, cars: int = 2, seed: int = 0) -> pd.DataFrame:
    """Group B claims `rate_b` times as often. Both groups pay in proportion to their risk."""
    rng = np.random.default_rng(seed)
    contract = np.repeat(np.arange(contracts), cars)
    is_b = np.repeat(rng.random(contracts) < 0.4, cars)
    count = rng.poisson(0.15 * np.where(is_b, rate_b, 1))
    cost = count * rng.gamma(2, 400, len(contract))
    premium = 400.0 * np.where(is_b, rate_b, 1)
    return pd.DataFrame(
        {
            "contract_id": contract,
            "group": np.where(is_b, "B", "A"),
            "claim_count": count,
            "claim_cost": cost,
            "capped_cost": cost,
            "premium": premium,
            "capped_margin": premium - cost,
        }
    )


def test_a_real_difference_is_found_with_the_right_size():
    fit = test_frequency(two_groups(1.6), "group")
    effect = fit.effects.iloc[0]
    assert fit.p_value < 0.001
    assert effect["group"] == "B"
    assert effect["low"] < 1.6 < effect["high"]


def test_fair_prices_give_equal_loss_ratios_although_risk_differs():
    assert test_loss_ratio(two_groups(1.6), "group").p_value > 0.05


def test_false_alarms_are_rare_when_cars_in_a_contract_behave_alike():
    """Clustering matters: without it, copies of the same car would look like more evidence."""
    alarms = 0
    for seed in range(60):
        single = two_groups(1.0, contracts=500, cars=1, seed=seed)
        copied = pd.concat([single] * 4)
        alarms += test_frequency(copied, "group").p_value < 0.05
    assert alarms <= 8


def test_permutation_test_agrees():
    assert permutation_p_value(two_groups(1.6), "group", "claim_count", 200, 1) < 0.02
    assert permutation_p_value(two_groups(1.0), "group", "claim_count", 200, 1) > 0.05


def test_halves_never_split_a_contract_and_do_not_change():
    ids = pd.Series(np.repeat(np.arange(1000), 3).astype(str))
    half = split_half(ids)
    assert half.groupby(ids).nunique().max() == 1
    assert 0.4 < half.mean() < 0.6
    assert half.equals(split_half(ids))


def test_run_tests_corrects_for_many_tests():
    table, effects = run_tests(two_groups(1.0), ["group"], 0.05, 100, 1)
    assert set(table["metric"]) == {"frequency", "severity", "margin", "loss_ratio"}
    assert (table["p_holm"] >= table["p_value"]).all()
    assert len(effects) == 4


def test_bootstrap_interval_covers_the_estimate():
    data = two_groups(1.0)
    ratio = contract_bootstrap(
        data, ["capped_cost", "premium"], lambda t: t[:, 0] / t[:, 1], 300, 0
    )
    actual = data["capped_cost"].sum() / data["premium"].sum()
    assert np.quantile(ratio, 0.025) < actual < np.quantile(ratio, 0.975)


def test_summary_adds_up(premiums, claims):
    data = build_portfolio(premiums, claims, min_group_size=0)
    table = summarise(data, "region", 50)
    assert table["cars"].sum() == len(data)
    total = (table["loss_ratio"] * table["average_premium"] * table["cars"]).sum()
    assert total == pytest.approx(data["claim_cost"].sum())


def test_segments_are_readable_and_measured_on_unseen_customers():
    from conftest import make_claims, make_premiums

    premiums = make_premiums(5000)
    data = build_portfolio(premiums, make_claims(premiums), min_group_size=0)
    segment, learn = assign_segments(data, 4, 0)
    table = segment_table(data, 4, 50, 0)
    assert segment.notna().all()
    assert table["cars"].sum() == (~learn).sum()
    assert not set(data.loc[learn, "contract_id"]) & set(data.loc[~learn, "contract_id"])
