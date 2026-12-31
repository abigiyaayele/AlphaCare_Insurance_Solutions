"""Static charts for the README and the dashboard."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def _intervals(ax: Axes, labels, value, low, high, reference: float, unit: str) -> None:
    y = np.arange(len(labels))[::-1]
    ax.axvline(reference, color=MUTED, lw=1, ls="--")
    ax.hlines(y, low, high, color=BLUE, lw=2)
    ax.plot(value, y, "o", color=BLUE, ms=8, mec="white", mew=1.5)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlabel(unit)
    ax.grid(axis="x")


def authenticity(table: pd.DataFrame, path: Path) -> None:
    """Dot plot: claims without the matching cover, against the random-link share."""
    figure, axes = plt.subplots(1, 3, figsize=(9, 2.6), sharey=True)
    order = ["2003", "2004 numbered as a copy", "2004 other"]
    for ax, cover in zip(axes, ["Damage", "Theft", "Windscreen"], strict=True):
        part = table[table["cover"] == cover].set_index("claims_from").loc[order]
        y = np.arange(3)[::-1]
        random = 100 * part["share_if_random"].iloc[0]
        value = 100 * part["share_without_cover"]
        ax.axvline(random, color=ORANGE, lw=2)
        ax.barh(y, value, height=0.45, color=BLUE)
        for yi, v in zip(y, value, strict=True):
            ax.text(
                max(v, random if v > random - 8 else 0) + 1.5,
                yi,
                f"{v:.0f}%",
                va="center",
                fontsize=9,
            )
        ax.set(title=cover, xlim=(0, 62), yticks=y, yticklabels=order)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
    axes[1].set_xlabel("% of claims on cars that never bought the cover (orange: if random)")
    _save(figure, path)


def risk_and_price(summary: pd.DataFrame, name: str, portfolio: dict, path: Path) -> None:
    """Claims differ by group; claims per unit of premium do not."""
    table = summary.sort_values("claims_per_100_cars", ascending=False)
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 0.38 * len(table) + 1.3), sharey=True)
    y = np.arange(len(table))[::-1]
    left.barh(y, table["claims_per_100_cars"], height=0.5, color=BLUE)
    for yi, v in zip(y, table["claims_per_100_cars"], strict=True):
        left.text(v + 0.3, yi, f"{v:.1f}", va="center", fontsize=9)
    left.set(title=f"Claims per 100 cars, by {name}", xlabel="claims in 2003")
    _intervals(
        right,
        table[name],
        100 * table["loss_ratio_capped"],
        100 * table["capped_low"],
        100 * table["capped_high"],
        100 * portfolio["loss_ratio_capped"],
        "% of premium, with 95% interval (dashed: whole portfolio)",
    )
    right.set_title("Claims paid as a share of premium")
    left.tick_params(axis="y", length=0, labelcolor=INK)
    _save(figure, path)


def model_comparison(table: pd.DataFrame, path: Path) -> None:
    table = table[table["model"] != "Average"].sort_values("gini_cost", ascending=False)
    figure, ax = plt.subplots(figsize=(7.5, 2.6))
    _intervals(
        ax,
        table["model"],
        table["gini_cost"],
        table["gini_cost_low"],
        table["gini_cost_high"],
        0,
        "Gini for claim cost on unseen customers, with 95% interval (0 is random)",
    )
    ax.set_title("How well each method ranks customers by cost")
    _save(figure, path)


def calibration(table: pd.DataFrame, path: Path) -> None:
    figure, ax = plt.subplots(figsize=(5.2, 4.2))
    limit = 100 * table["high"].max() * 1.05
    ax.plot([0, limit], [0, limit], color=MUTED, lw=1, ls="--", label="perfect prediction")
    ax.vlines(100 * table["predicted"], 100 * table["low"], 100 * table["high"], color=BLUE, lw=2)
    ax.plot(
        100 * table["predicted"], 100 * table["actual"], "o", color=BLUE, ms=8, mec="white",
        label="tenth of cars, with 95% interval",
    )  # fmt: skip
    ax.set(
        title="Predicted and actual claims, unseen customers",
        xlabel="predicted claims per 100 cars",
        ylabel="actual claims per 100 cars",
        xlim=(0, limit),
        ylim=(0, limit),
    )
    ax.grid()
    ax.legend(loc="upper left", fontsize=9)
    _save(figure, path)


def segments(table: pd.DataFrame, portfolio: float, path: Path) -> None:
    figure, ax = plt.subplots(figsize=(7.5, 3))
    _intervals(
        ax,
        table["segment"],
        100 * table["loss_ratio_capped"],
        100 * table["capped_low"],
        100 * table["capped_high"],
        100 * portfolio,
        "claims as % of premium, with 95% interval (dashed: whole portfolio)",
    )
    ax.set_title("Segments, measured on customers not used to find them")
    _save(figure, path)


def relativities(table: pd.DataFrame, path: Path, top: int = 12) -> None:
    """The largest effects in the claim model."""
    table = table.assign(size=np.log(table["relative_rate"]).abs())
    table = table[table["size"] > 0].nlargest(top, "size").sort_values("relative_rate")
    labels = (table["feature"].str.replace("_", " ") + " = " + table["value"]).tolist()
    figure, ax = plt.subplots(figsize=(7.5, 4))
    y = list(range(len(table)))
    ax.barh(y, table["relative_rate"] - 1, left=1, height=0.5, color=BLUE)
    ax.axvline(1, color=MUTED, lw=1)
    for yi, v in zip(y, table["relative_rate"], strict=True):
        side = 0.01 if v >= 1 else -0.01
        ax.text(v + side, yi, f"{v:.2f}", va="center", ha="left" if v >= 1 else "right", fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlim(table["relative_rate"].min() - 0.12, table["relative_rate"].max() + 0.12)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set(title="Largest effects in the claim model", xlabel="claim rate against the usual value")
    _save(figure, path)
