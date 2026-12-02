"""Supplement table of E30: KITS as the predictor on the regions of AURN 2024 (post hoc).

Reads evidence/E30_kits_conf.csv (code/e30_report.py) and writes paper/tables/v3/tab_kits_conf.tex with the marks of
the IGNNK table of the supplement (code/e29_table.py): Cov. = deployment-mean coverage (%), bold when nominal and
comparable; <85 = share of deployments below 85% (%); Ratio = interval score / GapCal, geometric mean over
deployments, with a circle when its 95% interval contains 1 and -- when more than 5% of the pairs are unbounded.
Rows as the last block of the IGNNK table: Split CP, then HCP-R, Split CP with the learned scale (loo_t_sc, labelled
"Split CP (scaled)" in the report) and the three GapCal rules. Refuses an incomplete report.

Run from the project root:
    .venv/bin/python -I code/e30_table.py
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger(__name__)

SET_KEY = "aurn2024"
INF_SHARE_MAX = 0.05  # e11_vs_opponents.INF_SHARE_MAX (checked below against the report's "judged" column)
REF_VARIANT = "gam_t_global_f01"
GROUPS: tuple[tuple[tuple[str, str], ...], ...] = (
    (("loo_global_sc", "Split CP"),),
    (("hcp_jk", r"HCP-R$^{\dagger}$"), ("loo_t_sc", "Split CP, learned scale"), ("gam_t_global_f01", r"\GapCal{}"),
     ("gam_t_global_f01_gw", r"\GapCal{}-RW"), ("fam_pac_t", r"\GapCal{}-R")),
)


def load_rows(csv: Path) -> pd.DataFrame:
    """Rows of the E30 report, one per variant, checked for completeness and consistent marks.

    Args:
        csv: evidence/E30_kits_conf.csv.

    Returns:
        pd.DataFrame: the report's rows of set aurn2024, indexed by variant.

    Raises:
        ValueError: If the report is incomplete, a row is missing or duplicated, or the comparability marks disagree.
    """
    t = pd.read_csv(csv)
    t = t[t["set"] == SET_KEY]
    if not len(t) or not t["complete"].astype(bool).all():
        raise ValueError(f"{csv}: incomplete or empty report")
    want = {v for g in GROUPS for v, _ in g}
    if t["variant"].duplicated().any() or set(t["variant"]) != want:
        raise ValueError(f"{csv}: variants {sorted(set(t['variant']) ^ want)} missing or extra")
    bad = t[(t["inf_share"] <= INF_SHARE_MAX) != (t["judged"] == 1.0)]
    if len(bad):
        raise ValueError(f"comparability marks disagree with inf_share <= {INF_SHARE_MAX}: {list(bad['variant'])}")
    if t["n_deploy"].nunique() != 1:
        raise ValueError(f"{csv}: rows over different numbers of deployments")
    return t.set_index("variant")


def cell(r: pd.Series, variant: str) -> list[str]:
    """Cov., <85 and Ratio of one row, with the marks of the IGNNK table."""
    comparable = r["inf_share"] <= INF_SHARE_MAX and (variant == REF_VARIANT or math.isfinite(r["ratio_gm"]))
    cov = f"{100 * r['cov_mean']:.1f}"
    if r["nominal"] == 1.0 and comparable:
        cov = rf"\textbf{{{cov}}}"
    below = f"{100 * r['below85']:.0f}"
    if variant == REF_VARIANT:
        ratio = "1.00"
    elif not comparable:
        ratio = "--"
    else:
        ratio = f"{r['ratio_gm']:.2f}"
        if r["ratio_lo"] <= 1.0 <= r["ratio_hi"]:
            ratio += r"$^{\circ}$"
    return [cov, below, ratio]


def build(rows: pd.DataFrame) -> str:
    """The tabular of the table (one set, three columns)."""
    n = int(rows["n_deploy"].iloc[0])
    lines = [
        f"% generated {time.strftime('%Y-%m-%d %H:%M:%S')} by: code/e30_table.py",
        f"% evidence/E30_kits_conf.csv (code/e30_report.py), {n} deployments; added after the confirmation",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Method & Cov. & $<$85 & Ratio \\",
    ]
    for group in GROUPS:
        lines.append(r"\midrule")
        for var, label in group:
            lines.append(f"{label} & " + " & ".join(cell(rows.loc[var], var)) + rf" \\ % {var}")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main() -> None:
    """Write the table."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--csv", type=Path, default=ROOT / "evidence/E30_kits_conf.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "paper/tables/v3/tab_kits_conf.tex")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.write_text(build(load_rows(args.csv)))
    LOG.info("e30_table: wrote %s", args.out)


if __name__ == "__main__":
    main()
