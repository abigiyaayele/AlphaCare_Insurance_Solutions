"""End to end on an invented portfolio: files in, reports, models and scores out."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml
from conftest import make_claims, make_premiums

from alphacare import pipeline
from alphacare.cli import main
from alphacare.config import load_config

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("project")
    settings = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    settings["portfolio"]["min_group_size"] = 0
    settings["tests"]["permutations"] = 50
    settings["model"] = {"folds": 2, "bootstrap": 20}
    (root / "configs").mkdir()
    path = root / "configs" / "default.yaml"
    path.write_text(yaml.safe_dump(settings))
    premiums = make_premiums(4500)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "download", lambda c: {"premiums": Path(), "claims": Path()})
        patch.setattr(pipeline, "read_premiums", lambda p: premiums)
        patch.setattr(pipeline, "read_claims", lambda p: with_2004(make_claims(premiums)))
        assert main(["--config", str(path), "run"]) == 0
    return root


def with_2004(claims: pd.DataFrame) -> pd.DataFrame:
    """Add renumbered copies and unrelated claims, as in the real file."""
    later = claims["date"] + pd.DateOffset(years=1)
    copies = claims.assign(claim_id=claims["claim_id"] + 1_000_000, date=later)
    other = claims.assign(claim_id=claims["claim_id"] + 500_000, date=later)
    other["cover"] = "Damage"
    theft = other.assign(cover="Theft", claim_id=other["claim_id"] + 100_000)
    copies = pd.concat([copies, copies.assign(cover="Damage"), copies.assign(cover="Theft")])
    first = claims.head(20)
    extra = pd.concat([first.assign(cover="Damage"), first.assign(cover="Theft")])
    return pd.concat([claims, extra, copies, other, theft], ignore_index=True)


def cli(project: Path, *args: str) -> int:
    return main(["--config", str(project / "configs" / "default.yaml"), *args])


def test_every_report_and_model_is_written(project):
    config = load_config(project / "configs" / "default.yaml")
    committed = {p.name for p in (ROOT / "reports").glob("*.csv")} - {"scores.csv"}
    committed |= {p.name for p in (ROOT / "reports").glob("*.json")} - {"audit_2024.json"}
    assert committed <= {p.name for p in config.reports.iterdir()}
    assert {p.name for p in config.models.iterdir()} == {"claims.joblib", "price.joblib"}
    assert len(list(config.figures.glob("*.png"))) == 7


def test_only_2003_claims_are_used(project):
    portfolio = json.loads((project / "reports" / "portfolio.json").read_text())
    authenticity = json.loads((project / "reports" / "authenticity.json").read_text())
    assert portfolio["claims"] == authenticity["claims_2003"]
    assert authenticity["claims_2004"] > 0


def test_score_command(project, tmp_path):
    output = tmp_path / "scores.csv"
    example = str(ROOT / "examples" / "new_cars.csv")
    assert cli(project, "score", example, "--output", str(output)) == 0
    scores = pd.read_csv(output)
    assert len(scores) == 3
    assert scores["expected_claims_per_100"].between(0, 100).all()
    assert scores["price_band"].between(1, 5).all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.drop(columns="premium"), "Missing columns: premium"),
        (lambda d: d.head(0), "no rows"),
        (lambda d: d.assign(driver_age=7), "driver_age must be 18 to 110"),
        (lambda d: d.assign(driver_age="old"), "driver_age must be"),
        (lambda d: d.assign(region=None), "Empty values in: region"),
        (lambda d: d.assign(vehicle_class="Rocket"), "Unknown vehicle_class: Rocket"),
        (lambda d: d.assign(vehicle_power="strong"), "must look like P10"),
    ],
)
def test_bad_scoring_files_are_explained(project, tmp_path, capsys, change, message):
    path = tmp_path / "cars.csv"
    change(pd.read_csv(ROOT / "examples" / "new_cars.csv")).to_csv(path, index=False)
    assert cli(project, "score", str(path), "--output", str(tmp_path / "o.csv")) == 1
    assert message in capsys.readouterr().err


def test_unknown_region_is_flagged_not_hidden(project, tmp_path):
    cars = pd.read_csv(ROOT / "examples" / "new_cars.csv")
    cars.loc[0, "region"] = "Atlantis"
    # The invented training data has fewer categories, so use only ones it knows elsewhere.
    cars = cars.assign(area="A3", garage="Street", pay_frequency="Annual", channel="A")
    cars.to_csv(tmp_path / "cars.csv", index=False)
    output = tmp_path / "o.csv"
    assert cli(project, "score", str(tmp_path / "cars.csv"), "--output", str(output)) == 0
    assert pd.read_csv(output)["unknown_category"].tolist() == [True, False, False]


def test_stages_say_what_to_run_first(tmp_path, capsys):
    (tmp_path / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "default.yaml", tmp_path / "configs")
    assert cli(tmp_path, "model") == 1
    assert "alphacare build" in capsys.readouterr().err
    assert cli(tmp_path, "score", str(ROOT / "examples" / "new_cars.csv")) == 1
    assert "alphacare run" in capsys.readouterr().err
