import hashlib

import numpy as np
import pandas as pd
import pytest
from conftest import make_claims, make_premiums

from alphacare.config import Config, load_config
from alphacare.data.authenticity import assess, label_origin
from alphacare.data.download import download
from alphacare.data.load import read_claims
from alphacare.data.portfolio import add_features, build_portfolio
from alphacare.data.validate import DataQualityError, check_portfolio, enforce


def config_for(tmp_path, content: bytes, digest: str) -> Config:
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "a.rda").write_bytes(content)
    files = {"premiums": {"name": "a.rda", "sha256": digest}}
    return Config(tmp_path, {"source": {"base_url": remote.as_uri(), "files": files}})


def test_download_keeps_a_file_with_the_right_checksum(tmp_path):
    config = config_for(tmp_path, b"data", hashlib.sha256(b"data").hexdigest())
    assert download(config)["premiums"].read_bytes() == b"data"


def test_download_refuses_a_changed_file(tmp_path):
    config = config_for(tmp_path, b"changed", hashlib.sha256(b"data").hexdigest())
    with pytest.raises(ValueError, match="checksum"):
        download(config)
    assert not list(config.raw.glob("*"))


def test_config_must_exist_and_be_complete(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run from the repository folder"):
        load_config(tmp_path / "none.yaml")
    (tmp_path / "bad.yaml").write_text("seed: 1\n")
    with pytest.raises(ValueError, match="pricing"):
        load_config(tmp_path / "bad.yaml")


def test_loading_a_file_with_other_columns_fails_clearly(tmp_path):
    import pyreadr

    path = tmp_path / "x.rda"
    pyreadr.write_rdata(str(path), pd.DataFrame({"a": [1]}), df_name="x")
    with pytest.raises(ValueError, match="lacks columns"):
        read_claims(path)


def test_clean_data_passes(premiums, claims):
    report = enforce(check_portfolio(premiums, claims))
    assert report.loc[report["level"] == "error", "passed"].all()


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("gender", "X", "gender is known"),
        ("driver_age", 12, "driver_age within"),
        ("premium", 9_999.0, "add up to the total"),
        ("region", None, "required fields"),
    ],
)
def test_bad_premium_rows_stop_the_pipeline(premiums, claims, column, value, message):
    broken = premiums.copy()
    broken.loc[0, column] = value
    with pytest.raises(DataQualityError, match=message):
        enforce(check_portfolio(broken, claims))


def test_negative_payment_and_orphan_claims_stop_the_pipeline(premiums, claims):
    broken = claims.copy()
    broken.loc[0, "payment"] = -5
    broken.loc[1, "car_id"] = "nobody.1a"
    with pytest.raises(DataQualityError, match=r"negative.*insured car"):
        enforce(check_portfolio(premiums, broken))


def test_portfolio_keeps_every_car_and_every_claim(premiums, claims):
    data = build_portfolio(premiums, claims, min_group_size=0)
    assert len(data) == len(premiums)
    assert data["claim_count"].sum() == len(claims)
    assert data["claim_cost"].sum() == pytest.approx(claims["payment"].sum())
    assert (data["margin"] == data["premium"] - data["claim_cost"]).all()


def test_large_claims_are_capped_but_kept(premiums, claims):
    big = claims.copy()
    big.loc[0, "payment"] = 600_000
    data = build_portfolio(premiums, big, cap=20_000, min_group_size=0)
    car = data.set_index("car_id").loc[big.loc[0, "car_id"]]
    assert car["capped_cost"] == 20_000
    assert car["claim_cost"] >= 600_000


def test_repeated_car_keeps_the_cheaper_record(premiums, claims):
    repeat = premiums.iloc[[0]].assign(premium=premiums.loc[0, "premium"] * 1.09)
    data = build_portfolio(pd.concat([premiums, repeat]), claims, min_group_size=0)
    assert len(data) == len(premiums)
    kept = data.set_index("car_id").loc[premiums.loc[0, "car_id"], "premium"]
    assert kept == premiums.loc[0, "premium"]


def test_claims_from_another_year_are_left_out(premiums, claims):
    later = claims.assign(date=pd.Timestamp("2004-03-01"))
    data = build_portfolio(premiums, pd.concat([claims, later]), min_group_size=0)
    assert data["claim_count"].sum() == len(claims)


def test_small_areas_are_pooled_and_unknown_classes_rejected(premiums, claims):
    data = build_portfolio(premiums, claims, min_group_size=0)
    data.loc[:3, "area"] = "A99"
    assert "A99" not in set(add_features(data, 50)["area"])
    with pytest.raises(ValueError, match="Unknown vehicle classes"):
        add_features(data.assign(vehicle_class="Rocket"))


def test_authenticity_finds_copied_claims_and_random_links():
    premiums = make_premiums(3000)
    insured = premiums[premiums["premium_damage"] > 0]
    real = make_claims(insured).assign(cover="Damage")
    copied = real.assign(
        claim_id=real["claim_id"] + 1_000_000,
        payment=real["payment"] * 1.02,
        date=real["date"] + pd.DateOffset(years=1),
    )
    rng = np.random.default_rng(1)
    random = real.assign(
        claim_id=real["claim_id"] + 500_000,
        car_id=rng.choice(premiums["car_id"], len(real)),
        date=pd.Timestamp("2004-08-01"),
    )
    claims = pd.concat([real, copied, random], ignore_index=True)
    summary, covers = assess(claims, premiums)
    assert summary["share_2004_numbered_as_copies"] == pytest.approx(0.5)
    assert summary["copies_matched"] == len(real)
    assert summary["median_payment_ratio"] == pytest.approx(1.02, abs=1e-3)
    damage = covers[covers["cover"] == "Damage"].set_index("claims_from")
    assert damage.loc["2003", "share_without_cover"] == 0
    other = damage.loc["2004 other"]
    assert other["share_without_cover"] == pytest.approx(other["share_if_random"], abs=0.06)


def test_a_2003_claim_is_never_labelled_a_copy():
    claims = pd.DataFrame({"date": [pd.Timestamp("2003-05-01")], "claim_id": [1_000_001]})
    assert label_origin(claims).tolist() == ["2003"]
