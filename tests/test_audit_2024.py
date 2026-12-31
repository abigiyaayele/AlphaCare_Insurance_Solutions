from pathlib import Path

import pytest

from alphacare.audit_2024 import audit, saved_mean

ARCHIVE = Path(__file__).parents[1] / "notebooks" / "archive_2024"


def test_every_finding_is_confirmed_by_the_archived_notebooks():
    result = audit(ARCHIVE)
    assert len(result["findings"]) == 4
    assert all(f["confirmed"] for f in result["findings"])


def test_loss_ratio_comes_from_the_saved_averages():
    result = audit(ARCHIVE)
    assert result["saved_loss_ratio"] == pytest.approx(64.86119 / 61.9055, abs=1e-3)


def test_missing_summary_is_an_error():
    with pytest.raises(ValueError, match="TotalPremium"):
        saved_mean("nothing here", "TotalPremium")
