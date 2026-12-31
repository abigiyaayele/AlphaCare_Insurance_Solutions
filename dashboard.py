"""Streamlit dashboard. Start it with `make dashboard` after `make pipeline`."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from alphacare.config import load_config
from alphacare.reporting import read_json
from alphacare.scoring import InputError, score

CONFIG = load_config()
METRICS = {
    "frequency": "How often they claim",
    "severity": "Cost of a typical claim",
    "margin": "Premium minus claims, in euros",
    "loss_ratio": "Claims as a share of premium",
}


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(CONFIG.reports / f"{name}.csv").round(3)


def answer(row: pd.Series) -> str:
    if not row["supported"]:
        return "Not shown"
    return "Yes" if row["holds_in_both_halves"] else "Likely, but weak in half of the customers"


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


st.set_page_config(page_title="Motor insurance risk and pricing", layout="wide")
st.title("Motor insurance risk and pricing")
st.caption("A French insurer's private cars, 2003. Public data, not AlphaCare's own customers.")

if not (CONFIG.reports / "price_candidate.json").exists():
    st.error("No results yet. Run `make pipeline`, then reload this page.")
    st.stop()

portfolio = read_json(CONFIG.reports / "portfolio.json")
candidate = read_json(CONFIG.reports / "price_candidate.json")
columns = st.columns(4)
columns[0].metric("Cars insured", f"{portfolio['cars']:,}")
columns[1].metric("Claims per 100 cars", f"{portfolio['claims_per_100_cars']:.1f}")
columns[2].metric("Average premium", f"€{portfolio['average_premium']:,.0f}")
columns[3].metric("Claims paid / premium", percent(portfolio["loss_ratio"]))

risk, prices, model, data, scoring = st.tabs(
    ["Risk by group", "Price review", "Claim model", "Data check", "Score cars"]
)

with risk:
    group = st.selectbox("Compare customers by", ["region", "area", "gender"])
    st.dataframe(
        table(f"by_{group}").rename(
            columns={
                "claims_per_100_cars": "claims per 100 cars",
                "average_premium": "average premium (€)",
                "average_claim": "average claim (€)",
                "loss_ratio": "claims / premium",
                "loss_ratio_capped": "claims / premium, large claims capped",
                "capped_low": "95% low",
                "capped_high": "95% high",
            }
        ),
        hide_index=True,
    )
    tests = table("hypothesis_tests").query("group_by == @group")
    st.subheader("Are the differences real?")
    st.dataframe(
        pd.DataFrame(
            {
                "question": tests["metric"].map(METRICS),
                "answer": tests.apply(answer, axis=1),
                "p-value, corrected for 12 tests": tests["p_holm"],
            }
        ),
        hide_index=True,
    )
    if group == "gender":
        st.info("Gender is checked for fairness only. EU law bars using it to set prices.")
    else:
        st.image(str(CONFIG.figures / f"risk_by_{group}.png"))

with prices:
    st.subheader("Best candidate for a lower premium")
    st.write(
        f"**{candidate['segment'].capitalize()}**: claims took "
        f"{percent(candidate['with_fee']['loss_ratio'])} of premium, against "
        f"{percent(candidate['with_fee']['portfolio'])} for all customers. "
        f"Try a cut of up to {percent(-candidate['largest_supported_change'])} as a pilot."
    )
    st.image(str(CONFIG.figures / "segments.png"))
    st.dataframe(table("segments"), hide_index=True)

with model:
    left, right = st.columns(2)
    left.image(str(CONFIG.figures / "model_comparison.png"))
    right.image(str(CONFIG.figures / "calibration.png"))
    st.image(str(CONFIG.figures / "relativities.png"))

with data:
    st.write("Why only 2003 is used: most 2004 claims are copies, and the rest fit no customer.")
    st.image(str(CONFIG.figures / "authenticity.png"))
    st.dataframe(table("data_quality"), hide_index=True)

with scoring:
    example = CONFIG.root / "examples" / "new_cars.csv"
    st.download_button("Download an example file", example.read_bytes(), "new_cars.csv")
    upload = st.file_uploader("Cars to score (CSV)", type="csv")
    try:
        cars = pd.read_csv(upload or example, dtype={"car_id": str})
        result = score(cars, CONFIG)
        st.caption("Your file" if upload else "Showing the example file")
        st.dataframe(result.round(2), hide_index=True)
        st.caption("Price band 1 has the lowest claims for the price paid, band 5 the highest.")
    except (InputError, FileNotFoundError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(str(error))
