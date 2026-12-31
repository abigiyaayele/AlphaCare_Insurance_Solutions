"""Show, from the archived 2024 notebooks themselves, what they did and did not establish.

The original data file is not in the repository, so nothing here re-runs the analysis. Each
finding is read from the code and the saved outputs, which anybody can check.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

DESCRIBE_MEAN = r"Descriptive statistics for '{column}':.*?mean\s+(\S+)"


@dataclass(frozen=True)
class Finding:
    question: str
    claimed: str
    problem: str
    confirmed: bool


def _load(path: Path) -> tuple[str, str]:
    """Return a notebook's code and its saved text outputs."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    code, outputs = [], []
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        code.append("".join(cell["source"]))
        for output in cell["outputs"]:
            text = output.get("text") or output.get("data", {}).get("text/plain") or []
            outputs.append("".join(text) + f"{output.get('ename', '')} {output.get('evalue', '')}")
    return "\n".join(code), "\n".join(outputs)


def saved_mean(outputs: str, column: str) -> float:
    match = re.search(DESCRIBE_MEAN.format(column=column), outputs, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"No saved summary for {column}")
    return float(match.group(1))


def audit(archive: Path) -> dict:
    test_code, test_out = _load(archive / "ab_test.ipynb")
    model_code, model_out = _load(archive / "Statistical.ipynb")
    _, summary_out = _load(archive / "task_1.ipynb")

    premium = saved_mean(summary_out, "TotalPremium")
    claims = saved_mean(summary_out, "TotalClaims")
    findings = [
        Finding(
            "Do claims risks differ between provinces?",
            "Reject: risk differences exist across provinces",
            "The test crosses Province with CoverCategory, so it compares which covers people "
            "buy. No claim enters it.",
            "crosstab(data['Province'], data['CoverCategory'])" in test_code,
        ),
        Finding(
            "Does profit differ between zip codes?",
            "Fail to reject: no significant differences",
            "The groups are MaritalStatus 'A' and 'B', and the measure is TotalPremium. Neither "
            "zip codes nor claims are used.",
            'data["MaritalStatus"] == "A"' in test_code and "PostalCode" not in test_code,
        ),
        Finding(
            "Do women and men differ in risk?",
            "None: the cell stopped with an error",
            "The cell crosses two groups that share no rows, so the table is empty.",
            "ValueError No data" in test_out,
        ),
        Finding(
            "What should the premium be?",
            "None: no model was trained",
            "The code encodes columns named smoker, region and children, which are not in the "
            "data. No fit() call follows.",
            "'smoker'" in model_code
            and "smoker" not in model_out
            and not re.search(r"(Regress\w*\(\)|model\w*)\.fit\(", model_code),
        ),
    ]
    return {
        "findings": [asdict(f) for f in findings],
        "saved_mean_premium": premium,
        "saved_mean_claims": claims,
        "saved_loss_ratio": round(claims / premium, 4),
    }
