"""Supplement table of E28: the two rank correlations of the diagnosis with the radius R halved and doubled (post hoc).

Reads evidence/E28_rsens.csv (code/e28_report.py) and writes paper/tables/v3/tab_rsens.tex: per radius factor, the
range over the Class I rows of the rank correlation between the combination-mean density deficit and the coverage
loss on the 15 environmental combinations (item (i) of plan/E28_E30_design.md 1), and the rank correlation between
the predicted and the realized coverage of split conformal prediction over the held-out states of AQS 2024 and 2022,
kriging / linear predictor (item (ii)).

Run from the project root:
    .venv/bin/python -I code/e28_table.py
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger(__name__)
FACTORS = ((0.5, r"$R/2$"), (1.0, r"$R$"), (2.0, r"$2R$"))
YEARS = ("2024", "2022")
BASES = ("krg", "lr")


def value(d: pd.DataFrame, section: str, factor: float, item: str, base: str, metric: str) -> float:
    """The one value of the report CSV with these keys.

    Raises:
        ValueError: If there is not exactly one.
    """
    sel = d[(d["section"] == section) & (d["factor"] == factor) & (d["item"] == item) & (d["base"] == base)
            & (d["metric"] == metric)]
    if len(sel) != 1:
        raise ValueError(f"{section} {factor} {item} {base} {metric}: {len(sel)} rows")
    return float(sel["value"].iloc[0])


def build(d: pd.DataFrame) -> str:
    """The tabular: one row per radius factor."""
    lines = [
        f"% generated {time.strftime('%Y-%m-%d %H:%M:%S')} by: code/e28_table.py",
        "% evidence/E28_rsens.csv (code/e28_report.py, all 660 E12 deployments); added after the confirmation",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        r" & 15 combinations & \multicolumn{2}{c}{States of AQS} \\",
        r"\cmidrule(lr){3-4}",
        r"Radius & Class I, range & 2024 & 2022 \\",
        r"\midrule",
    ]
    for f, label in FACTORS:
        lo = value(d, "i", f, "min", "all", "rho_cell_env")
        hi = value(d, "i", f, "max", "all", "rho_cell_env")
        cells = [f"{lo:.2f} to {hi:.2f}"]
        for y in YEARS:
            cells.append(" / ".join(f"{value(d, 'ii', f, y, b, 'rho'):.2f}" for b in BASES))
        lines.append(f"{label} & " + " & ".join(cells) + rf" \\ % factor {f}")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main() -> None:
    """Write the table."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=ROOT / "evidence/E28_rsens.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "paper/tables/v3/tab_rsens.tex")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    d = pd.read_csv(args.csv)
    d["factor"] = pd.to_numeric(d["factor"], errors="coerce")
    args.out.write_text(build(d))
    LOG.info("e28_table: wrote %s", args.out)


if __name__ == "__main__":
    main()
