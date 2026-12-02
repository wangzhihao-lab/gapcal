"""Supplement table of E29: IGNNK with every competitor that calibrates its residuals (post hoc).

Reads evidence/E29_ignnk_opp.csv (code/e29_report.py) and the "Split CP, learned scale" rows of
evidence/E22_ignnk_conf.csv (code/e22_report.py), and writes paper/tables/v3/tab_ignnk_opp.tex with the marks of the
supplement's administrative tables: Cov. = deployment-mean coverage (%), bold when nominal and comparable; <85 = share
of deployments below 85% (%); Ratio = interval score / GapCal, geometric mean over deployments, with a circle when its
95% interval contains 1 and -- when more than 5% of the pairs are unbounded. Rows in the order of Table I of the paper
(Class I, II, III), then HCP-R, Split CP with the learned scale and the three GapCal rules.

Run from the project root:
    .venv/bin/python -I code/e29_table.py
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

SETS = (("y2024", "AQS 2024"), ("aurn2024", "AURN 2024"))
INF_SHARE_MAX = 0.05  # e11_vs_opponents.INF_SHARE_MAX (checked below against the report's "judged" column)
GROUPS: tuple[tuple[tuple[str, str], ...], ...] = (
    (("loo_global_sc", "Split CP"), ("scp_a_norm", "Split CP (scaled)"), ("scp_a", "Split CP, random masks"),
     ("scp_c", "Split CP, masks of the gap's share"), ("geocp_alg1", "GeoCP"),
     ("geocp_atom", r"GeoCP, weight at $+\infty$"), ("clustercp", "Cluster-aware CP"),
     ("clustercp_norm", "Cluster-aware CP (scaled)")),
    (("omnist", "OmniST-M"), ("omnist_norm", "OmniST-M (scaled)"), ("condconf", "Conditional CP"),
     ("condconf_norm", "Conditional CP (scaled)"), ("lscp_jx_dist", r"LSCP-QR-D$^{\dagger}$")),
    (("cpmda_radius", r"DM-Mask$^{\dagger}$"),),
    (("hcp_jk", r"HCP-R$^{\dagger}$"), ("loo_t_sc", "Split CP, learned scale"), ("gam_t_global_f01", r"\GapCal{}"),
     ("gam_t_global_f01_gw", r"\GapCal{}-RW"), ("fam_pac_t", r"\GapCal{}-R")),
)


def load_rows(e29_csv: Path, e22_csv: Path) -> pd.DataFrame:
    """E29 rows plus E22's IGNNK rows of Split CP with the learned scale, one row per set and variant.

    Args:
        e29_csv: evidence/E29_ignnk_opp.csv.
        e22_csv: evidence/E22_ignnk_conf.csv.

    Returns:
        pd.DataFrame: columns set, variant, n_deploy, cov_mean, nominal, below85, inf_share, ratio_gm, ratio_lo,
        ratio_hi.

    Raises:
        ValueError: If a row is missing, duplicated or incomplete, or the comparability marks disagree.
    """
    keep = ["set", "variant", "n_deploy", "cov_mean", "nominal", "below85", "inf_share", "ratio_gm", "ratio_lo",
            "ratio_hi"]
    e29 = pd.read_csv(e29_csv)
    if not e29["complete"].all():
        raise ValueError(f"{e29_csv}: incomplete rows")
    bad = e29[(e29["inf_share"] <= INF_SHARE_MAX) != e29["judged"].astype(bool)]
    if len(bad):
        raise ValueError(f"comparability marks disagree with inf_share <= {INF_SHARE_MAX}: {bad[['set', 'variant']]}")
    e22 = pd.read_csv(e22_csv)
    e22 = e22[(e22["base"] == "ignnk") & (e22["variant"] == "loo_t_sc")].rename(columns={"is_mean": "is"})
    if not e22["complete"].all() or len(e22) != len(SETS):
        raise ValueError(f"{e22_csv}: expected one complete IGNNK loo_t_sc row per set")
    rows = pd.concat([e29[keep], e22[keep]], ignore_index=True)
    want = {v for g in GROUPS for v, _ in g}
    for s, _ in SETS:
        got = rows[rows["set"] == s]["variant"]
        if got.duplicated().any() or set(got) != want:
            raise ValueError(f"{s}: variants {sorted(set(got) ^ want)} missing or extra")
    return rows


def cell(r: pd.Series) -> list[str]:
    """Cov., <85 and Ratio of one set and row, with the marks of the supplement's tables."""
    comparable = r["inf_share"] <= INF_SHARE_MAX and math.isfinite(r["ratio_gm"])
    cov = f"{100 * r['cov_mean']:.1f}"
    if r["nominal"] and comparable:
        cov = rf"\textbf{{{cov}}}"
    below = f"{100 * r['below85']:.0f}"
    if r["variant"] == "gam_t_global_f01":
        ratio = "1.00"
    elif not comparable:
        ratio = "--"
    else:
        ratio = f"{r['ratio_gm']:.2f}"
        if r["ratio_lo"] <= 1.0 <= r["ratio_hi"]:
            ratio += r"$^{\circ}$"
    return [cov, below, ratio]


def build(rows: pd.DataFrame) -> str:
    """The tabular of the table (two sets, three columns each)."""
    n = {s: int(rows[rows["set"] == s]["n_deploy"].iloc[0]) for s, _ in SETS}
    head = " & ".join(rf"\multicolumn{{3}}{{c}}{{{name} ({n[s]})}}" for s, name in SETS)
    lines = [
        f"% generated {time.strftime('%Y-%m-%d %H:%M:%S')} by: code/e29_table.py",
        ("% evidence/E29_ignnk_opp.csv (code/e29_report.py) and the IGNNK loo_t_sc rows of evidence/E22_ignnk_conf.csv;"
         " added after the confirmation"),
        r"\begin{tabular}{@{}l*{6}{r}@{}}",
        r"\toprule",
        rf" & {head} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Method & Cov. & $<$85 & Ratio & Cov. & $<$85 & Ratio \\",
    ]
    for group in GROUPS:
        lines.append(r"\midrule")
        for var, label in group:
            cells: list[str] = []
            for s, _ in SETS:
                cells += cell(rows[(rows["set"] == s) & (rows["variant"] == var)].iloc[0])
            lines.append(f"{label} & " + " & ".join(cells) + rf" \\ % {var}")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main() -> None:
    """Write the table."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--e29", type=Path, default=ROOT / "evidence/E29_ignnk_opp.csv")
    ap.add_argument("--e22", type=Path, default=ROOT / "evidence/E22_ignnk_conf.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "paper/tables/v3/tab_ignnk_opp.tex")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.write_text(build(load_rows(args.e29, args.e22)))
    LOG.info("e29_table: wrote %s", args.out)


if __name__ == "__main__":
    main()
