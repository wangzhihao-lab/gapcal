"""E31 report: EEA 2025 under rule R, GapCal-RW, GapCal, HCP-R and Split CP (plan/E31_design.md sections 4 and 5).

Uses the code path of Table III's Roll. column for EEA 2024 (code/paper_tables_v46.py: e17_conf_report.load_year with
per-tag overrides, e23_conf_report.rule_r_analysis under rows_switched), restricted to the e17fam group, whose rows
are the four methods of the predictions. Q3's ratio GapCal-RW / HCP-R uses the per-deployment rows pooled over the
blocks exactly as analyse pools them (e20_report.line_rows, pool_blocks on the deployments analyse used) and the
frozen statistics functions (e11_vs_opponents.paired_ratio on "is", e13_admin_report.geo_interval).

Subcommands:
  validate  EEA 2024 from runs/e23_eea (R_b2..R_b6): must reproduce the Roll. numbers of the paper (EXPECTED of
            paper_tables_v46 for EEA 2024 under rule R, and the printed 90.3 / 1.04 / 1.28 of tab_eea_rolling.tex);
            exit 1 if not. Run before reading EEA 2025 (design section 4, check 3).
  report    EEA 2025 from runs/e31_eea2025_R; judges Q1-Q3 with evidence/E31_frozen.json's metrics; writes
            evidence/E31_eea2025_R.md and .csv.

Run (project root): .venv/bin/python -I code/e31_report.py validate
                    .venv/bin/python -I code/e31_report.py report
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "code", ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_vs_opponents as evo  # noqa: E402
import e13_admin_report as ear  # noqa: E402
import e17_conf_report as cr  # noqa: E402
import e20_report as e20r  # noqa: E402
import e23_conf_report as e23  # noqa: E402
import paper_tables_v3 as v3  # noqa: E402
import paper_tables_v46 as pt  # noqa: E402

logger = logging.getLogger(__name__)

GROUPS = ("e17fam",)
SCP = v3.AdminRow("scp_e17fam", "Split CP", 1, "e17fam", "loo_global_sc", "abs", "base", False)
ROWS = (pt.ROW[pt.GW], pt.ROW[pt.REF], pt.ROW["hcp"], SCP)
NAMES = {pt.GW: "GapCal-RW", pt.REF: "GapCal", "hcp": "HCP-R", SCP.key: "Split CP"}
OUT = ROOT / "evidence" / "E31_eea2025_R"


def load(year: str, r_root: Path) -> tuple[e23.EeaYear, e20r.Analysis]:
    """Frozen-rule outputs of the year from runs/e23_eea, rule-R blocks from r_root, and analyse's result."""
    frozen23 = json.loads((ROOT / "evidence" / "E23_frozen.json").read_text(encoding="utf-8"))
    spec = {**next(y for y in frozen23["years"] if y["year"] == year), "rule_r": True}
    y = e23.year_dict(spec)
    runs = ROOT / "runs" / "e23_eea"
    yd = cr.load_year(y, GROUPS, e23.GAPCAL, runs, {})
    ey = e23.EeaYear(spec, yd, e23.load_family(ROOT / "runs" / "e23_eea_family" / year, spec))
    for tag in pt.R_TAGS:
        ov = {(year, g): [r_root / tag / year / g] for g in GROUPS}
        ey.r[tag] = cr.load_year(y, GROUPS, e23.GAPCAL, runs, ov)
    with pt.rows_switched(ROWS):
        an = e23.rule_r_analysis(ey)
    if an is None:
        raise RuntimeError(f"{year}: rule R outputs not read")
    return ey, an


def pooled(ey: e23.EeaYear, an: e20r.Analysis, row: v3.AdminRow, base: str) -> pd.DataFrame:
    """Per-deployment rows of one method pooled over blocks 2-6 (as analyse pools them)."""
    keep = an.used.get(pt.ROLL, [])
    parts = [e20r.line_rows(ey.r[t].frame, row, base) for t in an.r_tags]
    return e20r.pool_blocks(parts, keep)


def per_block(ey: e23.EeaYear, row: v3.AdminRow, base: str) -> list[float]:
    """Deployment-mean coverage (%) of one method in each block."""
    out = []
    for t in pt.R_TAGS:
        r = e20r.line_rows(ey.r[t].frame, row, base)
        out.append(100.0 * float(r["cov"].mean()) if len(r) else math.nan)
    return out


def cell(an: e20r.Analysis, key: str, base: str, kind: str) -> dict[str, Any]:
    """analyse's record of (row, base, protocol); raises if missing."""
    rec = an.cells.get((key, base, kind))
    if rec is None:
        raise RuntimeError(f"no analyse record for {key} {base} {kind}")
    return rec


def validate() -> int:
    """Rebuild EEA 2024's rule-R numbers and compare with the paper; 0 if all agree."""
    ey, an = load("eea2024", ROOT / "runs" / "e23_eea")
    bad = []
    for ds, key, prot, stat, val, nd in pt.EXPECTED:
        if ds != "eea2024" or prot != pt.ROLL or key not in {pt.GW, pt.REF, "hcp"}:
            continue
        got = cell(an, key, "krg", pt.ROLL)[stat]
        got = 100.0 * got if stat.startswith("cov") else got
        ok = round(got, nd) == round(val, nd)
        logger.info("EXPECTED %s %s %s: %.4f vs %s -> %s", key, prot, stat, got, val, "ok" if ok else "DIFF")
        bad += [] if ok else [(key, stat)]
    printed = {(pt.GW, "cov_mean"): 92.6, ("hcp", "cov_mean"): 90.3, (pt.REF, "cov_mean"): 87.6,
               (pt.GW, "ratio_gm"): 1.04, ("hcp", "ratio_gm"): 1.28}
    for (key, stat), val in printed.items():
        got = cell(an, key, "krg", pt.ROLL)[stat]
        got = 100.0 * got if stat.startswith("cov") else got
        nd = 1 if stat.startswith("cov") else 2
        ok = round(got, nd) == val
        logger.info("printed %s %s: %.4f vs %s -> %s", key, stat, got, val, "ok" if ok else "DIFF")
        bad += [] if ok else [(key, stat)]
    blocks = [round(v, 1) for v in per_block(ey, pt.ROW[pt.GW], "krg")]
    ok = blocks == [94.3, 93.4, 92.5, 89.5, 93.4]
    logger.info("GapCal-RW blocks 2024: %s -> %s", blocks, "ok" if ok else "DIFF")
    bad += [] if ok else [("gw", "blocks")]
    logger.info("validate: %s", "PASSED" if not bad else f"FAILED {bad}")
    return 0 if not bad else 1


def report() -> int:
    """Judge Q1-Q3 on EEA 2025 and write evidence/E31_eea2025_R.md/.csv."""
    frozen = json.loads((ROOT / "evidence" / "E31_frozen.json").read_text(encoding="utf-8"))
    ey, an = load("eea2025", ROOT / "runs" / "e31_eea2025_R")
    rows: list[dict[str, Any]] = []
    for row in ROWS:
        for base in pt.BASES:
            r, f = cell(an, row.key, base, pt.ROLL), cell(an, row.key, base, "frozen")
            rows.append({"method": NAMES[row.key], "base": base, "n_deploy": r["n_deploy"],
                         "cov_R": 100 * r["cov_mean"], "cov_R_lo": 100 * r["cov_lo"], "cov_R_hi": 100 * r["cov_hi"],
                         "nominal_R": r["nominal"], "judged_R": r.get("judged"), "inf_share_R": r.get("inf_share"),
                         "below85_R": r.get("below85"), "ratio_R_to_GapCal": r["ratio_gm"],
                         "ratio_R_lo": r["ratio_lo"], "ratio_R_hi": r["ratio_hi"], "cov_frozen": 100 * f["cov_mean"],
                         **{f"cov_b{b}": v for b, v in zip(range(2, 7), per_block(ey, row, base))}})
    df = pd.DataFrame(rows)
    q3 = ear.geo_interval(evo.paired_ratio(pooled(ey, an, pt.ROW[pt.GW], "krg"), pooled(ey, an, pt.ROW["hcp"], "krg")))
    gw = {b: df[(df["method"] == "GapCal-RW") & (df["base"] == b)].iloc[0] for b in pt.BASES}
    q = {"Q1": bool(gw["krg"]["nominal_R"]) and bool(gw["krg"]["judged_R"]),
         "Q2": bool(gw["lr"]["nominal_R"]) and bool(gw["lr"]["judged_R"]),
         "Q3": bool(math.isfinite(q3.hi) and q3.hi < 1.0)}
    countries = pooled(ey, an, pt.ROW[pt.GW], "krg")[["deploy", "cov", "n_pairs"]].assign(
        cov=lambda d: 100 * d["cov"])
    lines = ["# E31: EEA 2025 under rule R (third prespecified test; plan/E31_design.md)", "",
             f"Frozen record evidence/E31_frozen.json (created {frozen['created']}); judged with its metrics "
             "(nominal: deployment mean >= 89% and t 95% upper >= 90%; judged: unbounded share <= 5%).", "",
             "## Predictions", "",
             f"- Q1 (GapCal-RW, kriging, nominal and judged): **{'holds' if q['Q1'] else 'fails'}**",
             f"- Q2 (GapCal-RW, linear, nominal and judged): **{'holds' if q['Q2'] else 'fails'}**",
             f"- Q3 (GapCal-RW / HCP-R interval-score ratio, kriging, upper end < 1): "
             f"**{'holds' if q['Q3'] else 'fails'}** — {q3.mean:.3f} [{q3.lo:.3f}, {q3.hi:.3f}], n = {q3.n}", "",
             "## Methods under rule R (blocks 2-6 pooled per country) and the frozen (interleaved) protocol", "",
             "| Method | Base | Cov. R [95% CI] | Nominal | Judged | <85 | Ratio to GapCal [95% CI] | Cov. interleaved | "
             "Aug. | Sep. | Oct. | Nov. | Dec. |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['method']} | {r['base']} | {r['cov_R']:.1f} [{r['cov_R_lo']:.1f}, {r['cov_R_hi']:.1f}] | "
                     f"{r['nominal_R']} | {r['judged_R']} | {r['below85_R']} | {r['ratio_R_to_GapCal']:.3f} "
                     f"[{r['ratio_R_lo']:.3f}, {r['ratio_R_hi']:.3f}] | {r['cov_frozen']:.1f} | "
                     + " | ".join(f"{r[f'cov_b{b}']:.1f}" for b in range(2, 7)) + " |")
    lines += ["", "## GapCal-RW per country (kriging, rule R)", "",
              "| Deployment | Coverage | Pairs |", "|---|---|---|"]
    lines += [f"| {int(r.deploy)} | {r.cov:.1f} | {int(r.n_pairs)} |" for r in countries.itertuples()]
    OUT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.assign(q1=q["Q1"], q2=q["Q2"], q3=q["Q3"], q3_gm=q3.mean, q3_lo=q3.lo, q3_hi=q3.hi).to_csv(
        OUT.with_suffix(".csv"), index=False, float_format="%.6f")
    logger.info("wrote %s.md/.csv", OUT.relative_to(ROOT))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line: validate | report."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=("validate", "report"))
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return validate() if a.cmd == "validate" else report()


if __name__ == "__main__":
    sys.exit(main())
