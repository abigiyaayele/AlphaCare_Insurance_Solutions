import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import make_claims, make_premiums

from alphacare.data.portfolio import build_portfolio
from alphacare.models import claims as m
from alphacare.models import pricing


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    premiums = make_premiums(1500, seed=3)
    return build_portfolio(premiums, make_claims(premiums, seed=3), min_group_size=0)


def test_gini_is_zero_for_a_constant_and_positive_for_a_good_ranking():
    outcome = np.array([0.0, 0.0, 0.0, 10.0])
    assert m.gini(outcome, np.ones(4)) == pytest.approx(0)
    assert m.gini(outcome, np.array([1, 2, 3, 4])) == pytest.approx(0.75)
    assert m.gini(outcome, np.array([4, 3, 2, 1])) == pytest.approx(-0.75)


def test_gini_weights_match_repeated_rows():
    outcome, score = np.array([1.0, 5.0, 0.0]), np.array([1.0, 3.0, 2.0])
    repeated = m.gini(np.repeat(outcome, [2, 1, 3]), np.repeat(score, [2, 1, 3]))
    assert m.gini(outcome, score, np.array([2, 1, 3])) == pytest.approx(repeated)


def test_no_model_uses_gender_or_the_outcome():
    banned = {"gender", "marital_status", "job", "claim_count", "claim_cost", "capped_cost"}
    assert not banned & set(m.FEATURES)


def test_every_car_is_predicted_by_a_model_that_never_saw_its_contract(data, monkeypatch):
    seen: list[set] = []
    original = m.tune

    def spy(estimator, grid, X, y, groups, **fit):
        seen.append(set(groups))
        return original(estimator, {}, X, y, groups)

    monkeypatch.setattr(m, "tune", spy)
    predictions = m.out_of_fold(data, 3, 0)
    assert predictions.notna().all(axis=None)
    assert (predictions > 0).all(axis=None)
    assert len(seen) == 3 * 4
    assert all(len(s) < data["contract_id"].nunique() for s in seen)
    # Each contract is missing from exactly one of the three folds.
    absent = sum(~data["contract_id"].isin(s) for s in seen[::4])
    assert (absent == 1).all()


def test_saved_model_gives_the_same_predictions(data, tmp_path):
    model = m.glm().fit(data[m.FEATURES], data["claim_count"])
    joblib.dump(model, tmp_path / "m.joblib")
    again = joblib.load(tmp_path / "m.joblib").predict(data[m.FEATURES])
    np.testing.assert_allclose(again, model.predict(data[m.FEATURES]))


def test_price_model_equals_a_model_with_a_premium_offset(data):
    """Doubling every premium must not change who is over- or underpriced."""
    first = pricing.fit_price_model(data).predict(data[m.FEATURES])
    doubled = data.assign(premium=2 * data["premium"])
    second = pricing.fit_price_model(doubled).predict(data[m.FEATURES])
    np.testing.assert_allclose(first, second, rtol=1e-3)


def test_supported_change_uses_the_cautious_end_of_the_interval():
    assert pricing.supported_change(0.10, 0.30, 0.33, 0.15) == pytest.approx(0.30 / 0.33 - 1)
    assert pricing.supported_change(0.10, 0.20, 0.33, 0.15) == -0.15
    assert pricing.supported_change(0.30, 0.40, 0.33, 0.15) == 0
    assert pricing.supported_change(0.36, 0.50, 0.33, 0.15) == pytest.approx(0.36 / 0.33 - 1)


def test_break_even_growth():
    # A 10% cut on a margin of 80 leaves 70, so 80 / 70 as many customers are needed.
    assert pricing.break_even_growth(0.10, 0.20) == pytest.approx(80 / 70 - 1)
    with pytest.raises(ValueError, match="no margin"):
        pricing.break_even_growth(0.5, 0.6)


def test_band_1_holds_the_lowest_values():
    values = pd.Series(np.linspace(0.5, 1.5, 100))
    band = pricing.assign_band(values, pricing.band_edges(values))
    assert np.bincount(band).tolist() == [0, 20, 20, 20, 20, 20]
    assert band[0] == 1
    assert band[-1] == 5


def test_review_flags_a_group_that_overpays(data):
    data = data.copy()
    group = pd.Series(np.where(np.arange(len(data)) % 2, "over", "fair"), index=data.index)
    data.loc[group == "over", "capped_cost"] *= 0.2
    review = pricing.review_groups(data, group, 0.15, 200, 0).set_index("group")
    assert review.loc["over", "supported_change"] < 0
    assert review.loc["over", "break_even_growth"] > 0


def test_candidate_is_chosen_only_on_the_learning_half(data):
    learn = np.arange(len(data)) % 2 == 0
    segment = pd.Series(np.where(data["driver_age"] < 40, "young", "old"), index=data.index)
    data = data.copy()
    data["claim_count"] = np.where(learn == (segment == "young"), 0, 1)
    result = pricing.test_candidate(data, segment, learn, 0.15, 50, 0)
    assert result["segment"] == "young"
