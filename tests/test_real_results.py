"""Facts about the real files that the conclusions rest on. Skipped until the pipeline has run."""

from pathlib import Path

import pandas as pd
import pytest

from alphacare.reporting import read_json

ROOT = Path(__file__).parents[1]
PORTFOLIO = ROOT / "data" / "processed" / "portfolio.parquet"
pytestmark = [
    pytest.mark.real_data,
    pytest.mark.skipif(not PORTFOLIO.exists(), reason="run the pipeline first"),
]


def test_portfolio_totals():
    data = pd.read_parquet(PORTFOLIO)
    assert len(data) == 32_114
    assert data["contract_id"].nunique() == 17_155
    assert data["claim_count"].sum() == 4_534


def test_2004_claims_are_not_usable():
    summary = read_json(ROOT / "reports" / "authenticity.json")
    assert summary["share_2004_numbered_as_copies"] > 0.6
    assert summary["copies_matched_same_cover"] == 1


def test_headline_conclusions_still_hold():
    tests = pd.read_csv(ROOT / "reports" / "hypothesis_tests.csv").set_index(["group_by", "metric"])
    assert tests.loc[("region", "frequency"), "supported"]
    assert tests.loc[("area", "frequency"), "supported"]
    assert not tests.loc["gender", "supported"].any()
    assert not tests.xs("loss_ratio", level="metric")["supported"].any()
    models = pd.read_csv(ROOT / "reports" / "model_comparison.csv").set_index("model")
    assert models["gini_cost"].idxmax() == "Insurer's price"
