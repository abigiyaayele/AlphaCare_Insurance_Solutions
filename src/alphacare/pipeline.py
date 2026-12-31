"""The four stages, in order. Each reads files the previous one wrote."""

from __future__ import annotations

import logging

import joblib
import pandas as pd

from alphacare import figures
from alphacare.analysis.hypothesis import CONTROLS, detectable_rate_ratio, run_tests
from alphacare.analysis.segments import assign_segments, segment_table
from alphacare.analysis.summary import summarise
from alphacare.config import Config
from alphacare.data import authenticity
from alphacare.data.download import download
from alphacare.data.load import read_claims, read_premiums
from alphacare.data.portfolio import build_portfolio
from alphacare.data.validate import check_portfolio, enforce
from alphacare.models import claims as claim_models
from alphacare.models import pricing
from alphacare.reporting import write_json, write_table

log = logging.getLogger(__name__)
GROUPS = ["region", "area", "gender"]
SEGMENTS = 6


def _portfolio(config: Config) -> pd.DataFrame:
    path = config.processed / "portfolio.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `alphacare build` first.")
    return pd.read_parquet(path)


def build(config: Config) -> None:
    """Download, check and join the source files."""
    paths = download(config)
    premiums, claims = read_premiums(paths["premiums"]), read_claims(paths["claims"])
    write_table(enforce(check_portfolio(premiums, claims)), config.reports / "data_quality.csv")

    summary, consistency = authenticity.assess(claims, premiums)
    write_json(summary, config.reports / "authenticity.json")
    write_table(consistency, config.reports / "authenticity_covers.csv")
    figures.authenticity(consistency, config.figures / "authenticity.png")

    rules = config["portfolio"]
    data = build_portfolio(
        premiums, claims, rules["year"], rules["large_claim_cap"], rules["min_group_size"]
    )
    config.processed.mkdir(parents=True, exist_ok=True)
    data.to_parquet(config.processed / "portfolio.parquet", index=False)
    log.info("Built %s cars and %s claims", len(data), data["claim_count"].sum())


def analyse(config: Config) -> None:
    """Describe the portfolio and run the hypothesis tests."""
    data, seed = _portfolio(config), config["seed"]
    draws = config["model"]["bootstrap"]
    premium = data["premium"].sum()
    portfolio = {
        "cars": len(data),
        "contracts": data["contract_id"].nunique(),
        "claims": data["claim_count"].sum(),
        "premium": premium,
        "claim_cost": data["claim_cost"].sum(),
        "claims_per_100_cars": 100 * data["claim_count"].mean(),
        "average_premium": data["premium"].mean(),
        "loss_ratio": data["claim_cost"].sum() / premium,
        "loss_ratio_capped": data["capped_cost"].sum() / premium,
        "largest_claim_cost": data["claim_cost"].max(),
        "largest_share_of_cost": data["claim_cost"].max() / data["claim_cost"].sum(),
        "cars_above_cap": (data["claim_cost"] > config["portfolio"]["large_claim_cap"]).sum(),
        "detectable_rate_ratio_gender": detectable_rate_ratio(data, "gender"),
    }
    write_json(portfolio, config.reports / "portfolio.json")
    for group in GROUPS:
        table = summarise(data, group, draws, seed)
        write_table(table, config.reports / f"by_{group}.csv")
        if group != "gender":
            path = config.figures / f"risk_by_{group}.png"
            figures.risk_and_price(table, group, portfolio, path)

    data["capped_margin"] = data["premium"] - data["capped_cost"]
    rules = config["tests"]
    tests, effects = run_tests(data, GROUPS, rules["alpha"], rules["permutations"], seed, CONTROLS)
    write_table(tests, config.reports / "hypothesis_tests.csv", digits=5)
    write_table(effects, config.reports / "hypothesis_effects.csv")
    log.info("%s of %s tests are supported", tests["supported"].sum(), len(tests))


def model(config: Config) -> None:
    """Compare claim models on unseen customers, then save the chosen one."""
    data, seed, rules = _portfolio(config), config["seed"], config["model"]
    predictions = claim_models.out_of_fold(data, rules["folds"], seed)
    table = claim_models.compare(data, predictions, rules["bootstrap"], seed)
    write_table(table, config.reports / "model_comparison.csv")
    figures.model_comparison(table, config.figures / "model_comparison.png")
    calibration = claim_models.calibration(data, predictions["Poisson GLM"])
    write_table(calibration, config.reports / "calibration.csv")
    figures.calibration(calibration, config.figures / "calibration.png")

    estimator, grid = claim_models.candidates(seed)["Poisson GLM"]
    final = claim_models.tune(
        estimator, grid, data[claim_models.FEATURES], data["claim_count"], data["contract_id"]
    )
    effects = claim_models.relativities(data, final)
    write_table(effects, config.reports / "relativities.csv")
    figures.relativities(effects, config.figures / "relativities.png")
    config.models.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, config.models / "claims.joblib")


def price(config: Config) -> None:
    """Look for groups whose price is out of line with their claims."""
    data, seed = _portfolio(config), config["seed"]
    draws, limit = config["model"]["bootstrap"] * 4, config["pricing"]["max_change"]

    segment, learn = assign_segments(data, SEGMENTS, seed)
    table = segment_table(data, SEGMENTS, draws, seed)
    write_table(table, config.reports / "segments.csv")
    unseen = data[~learn]
    target = unseen["capped_cost"].sum() / unseen["premium"].sum()
    figures.segments(table, target, config.figures / "segments.png")
    review = pricing.review_groups(unseen, segment[~learn], limit, draws, seed)
    write_table(review, config.reports / "price_review_segments.csv")
    candidate = pricing.test_candidate(data, segment, learn, limit, draws, seed)
    write_json(candidate, config.reports / "price_candidate.json")

    relative = pricing.out_of_fold_relative_loss(data, config["model"]["folds"])
    edges = pricing.band_edges(relative)
    band = pd.Series(pricing.assign_band(relative, edges), index=data.index)
    review = pricing.review_groups(data, band, limit, draws, seed)
    write_table(review, config.reports / "price_review_bands.csv")
    write_table(pricing.profile(data, band.to_numpy()), config.reports / "band_profile.csv", 1)
    gap = pricing.lowest_band_gap(data, band.to_numpy(), draws, seed)
    write_json(gap, config.reports / "lowest_band_gap.json")

    config.models.mkdir(parents=True, exist_ok=True)
    bundle = {"model": pricing.fit_price_model(data), "edges": edges}
    joblib.dump(bundle, config.models / "price.joblib")
    log.info("Pilot segment: %s", candidate["segment"])


STAGES = {"build": build, "analyse": analyse, "model": model, "price": price}


def run_all(config: Config) -> None:
    for name, stage in STAGES.items():
        log.info("Stage: %s", name)
        stage(config)
