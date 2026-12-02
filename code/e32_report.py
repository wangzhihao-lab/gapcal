"""E32 report: the dissimilarity-conditioned methods of Mustafa (2026) next to GapCal. Read only; nothing is run.

plan/E32_design.md sections 3, 4 and 6. The three methods were added after the confirmations.

Acceptance first (nothing else is read unless every item passes; exit 3 otherwise):
 a. every job of cloud_status/jobs_e32_dicp.txt ended "attempt 1 exit 0" in logs/pool_local_e32_dicp.out;
 b. the three deployments chosen before the run (AQS 2024 #1000, AURN 2024 #1006, EEA 2025 #1011) reproduce byte for
    byte: metrics.csv, sites.csv and deploy.csv of runs/e32_dicp/<set>/dicp/<chunk> equal those of
    runs/_e32_accept_v2/<set>/dicp/<chunk> (computed by the same code before the batch; read only for this
    comparison);
 c. every deploy.csv under runs/e32_dicp: loo_check and pred_check "identical", no failures.csv; the number of empty
    DI-CQR intervals (n_inverted_cqr) is reported.

Numbers (five settings, frozen protocol, kriging): AQS 2024 and AQS 2022 states, AURN 2024 regions, EEA 2024 and
EEA 2025 countries. For each method in turn, code/e25_report.py's own functions with its module constants switched to
the dicp group and that method (load_frozen, frozen_rows, record: e20_report.summarize with e17_conf_report.stats and
ratio, paper_tables_v3 shares and judged rule, e19_weighted_coverage pooled coverage): deployment-mean coverage and t
95% interval, nominal, judged, share below 85%, paired interval-score ratio to GapCal with its t 95% interval, and
nominal_and_sharper (nominal, judged, ratio upper end < 1). GapCal's numbers are checked against the stored ones with
e25_report.check_gapcal restricted to these settings.

Beyond the calibration range (design section 3): per setting, the deployment mean of share_beyond (test pairs whose
DI exceeds the largest calibration DI) and, over all targets of the setting, the pair-weighted coverage of each
method and of GapCal on the targets beyond the range and on the others (targets from sites.csv; GapCal's
per-target coverage from the e17fam targets.csv rows of the same deployments).

Outputs: evidence/E32_di_opp.md and evidence/E32_di_opp.csv. Numbers only, no reading.

Run (project root): .venv/bin/python -I code/e32_report.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "code", ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e25_report as e25r  # noqa: E402
import paper_tables_v3 as v3  # noqa: E402

logger = logging.getLogger(__name__)

GROUP = "dicp"
METHODS = (("di_norm", "DI-normalized"), ("di_mondrian", "DI-Mondrian"), ("di_cqr", "DI-CQR"))
KEYS = ("aqs_2024", "aqs_2022", "aurn_2024", "eea2024", "eea2025")
RUNS = ROOT / "runs" / "e32_dicp"
ACCEPT = ROOT / "runs" / "_e32_accept_v2"
JOBS = ROOT / "cloud_status" / "jobs_e32_dicp.txt"
POOL_LOG = ROOT / "logs" / "pool_local_e32_dicp.out"
REPRO = (("y2024", "aqs_pm25_cluster_1000_1001"), ("aurn2024", "aurn_pm25_cluster_1006_1007"),
         ("eea2025", "aqs_pm25_cluster_1011_1012"))
OUT = ROOT / "evidence" / "E32_di_opp"
SHOW = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "judged", "below85", "inf_share", "ratio_gm", "ratio_lo",
        "ratio_hi", "nominal_and_sharper", "cov_pooled", "n_pairs")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def accept() -> tuple[list[str], list[str]]:
    """Acceptance items a-c; returns (lines, problems)."""
    lines, probs = [], []
    ids = [ln.split("\t")[0] for ln in JOBS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    log = POOL_LOG.read_text(encoding="utf-8")
    ok = [i for i in ids if re.search(rf"\b{re.escape(i)} attempt 1 exit 0\b", log)]
    bad_exit = [i for i in ids if re.search(rf"\b{re.escape(i)} attempt \d+ exit [1-9]", log)]
    lines.append(f"a. {len(ok)} of {len(ids)} jobs ended 'attempt 1 exit 0'; other exits: {len(bad_exit)}")
    if len(ok) != len(ids) or bad_exit:
        probs.append("a: not every job ended attempt 1 exit 0")
    for data, chunk in REPRO:
        for f in ("metrics.csv", "sites.csv", "deploy.csv"):
            a, b = RUNS / data / GROUP / chunk / f, ACCEPT / data / GROUP / chunk / f
            same = a.is_file() and b.is_file() and _sha(a) == _sha(b)
            lines.append(f"b. {data}/{chunk}/{f}: {'identical' if same else 'DIFFERENT'}")
            if not same:
                probs.append(f"b: {data}/{chunk}/{f} differs")
    deps = sorted(RUNS.glob(f"*/{GROUP}/*/deploy.csv"))
    fails = sorted(RUNS.glob(f"*/{GROUP}/*/failures.csv"))
    d = pd.concat([pd.read_csv(p) for p in deps], ignore_index=True) if deps else pd.DataFrame()
    n_bad = int(((d["loo_check"] != "identical") | (d["pred_check"] != "identical")).sum()) if len(d) else -1
    lines.append(f"c. {len(d)} deployments; loo_check / pred_check not identical: {n_bad}; failures.csv: {len(fails)}; "
                 f"deployments with empty DI-CQR intervals: {int((d['n_inverted_cqr'] > 0).sum()) if len(d) else -1} "
                 f"(pairs {int(d['n_inverted_cqr'].sum()) if len(d) else -1})")
    if len(d) != len(ids) or n_bad != 0 or fails:
        probs.append("c: deployment checks")
    return lines, probs


def beyond(s: e25r.Setting) -> dict[str, float]:
    """Share of test pairs beyond the calibration DI range and coverage beyond / within, per method and GapCal."""
    sites = pd.concat([pd.read_csv(p) for p in sorted((RUNS / s.data / GROUP).glob("*/sites.csv"))], ignore_index=True)
    deps = pd.concat([pd.read_csv(p) for p in sorted((RUNS / s.data / GROUP).glob("*/deploy.csv"))], ignore_index=True)
    sites = sites[sites["deploy"] >= 1000]
    out: dict[str, float] = {"share_beyond_mean": float(deps["share_beyond"].mean())}
    if s.data.startswith("eea"):
        tdir = ROOT / "runs" / "e23_eea" / s.data / "e17fam"
    else:
        tdir = ROOT / "runs" / "e17_conf" / s.data / "e17fam"
    t = pd.concat([pd.read_csv(p) for p in sorted(tdir.glob("*/targets.csv"))], ignore_index=True)
    t = t[(t["deploy"] >= 1000) & (t["base"] == "krg") & (t["variant"] == "gam_t_global_f01")]  # admin chunks
    g = sites.merge(t[["deploy", "sensor", "cov", "n_pairs"]].rename(columns={"cov": "cov_g", "n_pairs": "n_g"}),
                    on=["deploy", "sensor"], how="left")
    if g["cov_g"].isna().any() or not np.array_equal(g["n_g"].to_numpy(), g["n_pairs"].to_numpy()):
        raise e25r.SelfCheckError(f"{s.key}: GapCal targets do not match the dicp targets")
    cols = {m: f"cov__krg__{m}__abs" for m, _ in METHODS} | {"gapcal": "cov_g"}
    for side, sel in (("beyond", g["beyond"].astype(bool)), ("within", ~g["beyond"].astype(bool))):
        n = g.loc[sel, "n_pairs"].to_numpy(dtype=float)
        out[f"pairs_{side}"] = float(n.sum())
        for m, c in cols.items():
            v = g.loc[sel, c].to_numpy(dtype=float)
            out[f"cov_{side}_{m}"] = float((v * n).sum() / n.sum()) if n.sum() > 0 else math.nan
    return out


def main(argv: list[str] | None = None) -> int:
    """Acceptance, then the numbers (see the module docstring)."""
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    acc_lines, probs = accept()
    for ln in acc_lines:
        logger.info(ln)
    if probs:
        logger.error("acceptance failed: %s", probs)
        return 3
    frozen17 = json.loads((ROOT / "evidence" / "E17_frozen.json").read_text(encoding="utf-8"))
    frozen23 = json.loads((ROOT / "evidence" / "E23_frozen.json").read_text(encoding="utf-8"))
    settings = [s for s in e25r.SETTINGS if s.key in KEYS]
    paths = e25r.Paths(krigvar=Path("runs/e32_dicp")).resolved()
    e25r.K_GROUP = GROUP
    rows: list[dict[str, Any]] = []
    gapcal: dict[str, dict[str, float]] = {}
    problems: list[str] = []
    for s in settings:
        for method, label in METHODS:
            e25r.K_ROW = v3.AdminRow(f"dicp_{method}", label, 0, GROUP, method, "abs", "base")
            ld = e25r.load_frozen(s, paths, frozen17, frozen23)
            rec, g, pr = e25r.record(s, e25r.frozen_rows(s, ld))
            problems += pr
            rows.append({"setting": s.key, "name": s.name, "method": label, **{k: rec.get(k, math.nan) for k in SHOW}})
            gapcal[s.key] = g
        rows.append({"setting": s.key, "name": s.name, "method": "GapCal",
                     **{k: gapcal[s.key].get(k, math.nan) for k in SHOW}})
    e25r.SETTINGS = tuple(settings)
    chk_lines, chk_probs = e25r.check_gapcal(gapcal, paths)
    problems += chk_probs
    if problems:
        for p in problems:
            logger.error(p)
        return 3
    df = pd.DataFrame(rows)
    bey = {s.key: beyond(s) for s in settings}
    lines = ["# E32: dissimilarity-conditioned conformal prediction (Mustafa 2026) next to GapCal", "",
             "plan/E32_design.md; added after the confirmations; kriging predictor, frozen (interleaved) protocol, "
             "whole areas held out. Statistics of Table III (code/e25_report.py's functions).", "", "## Acceptance", ""]
    lines += [f"- {ln}" for ln in acc_lines] + [f"- GapCal against stored numbers: {ln}" for ln in chk_lines] + [""]
    for s in settings:
        b = bey[s.key]
        lines += [f"## {s.name}", "",
                  "| Method | Cov. [95% CI] | Nominal | Judged | <85 | Ratio to GapCal [95% CI] | Nominal and sharper |"
                  " Cov. beyond | Cov. within |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in df[df["setting"] == s.key].iterrows():
            m = next((k for k, lab in METHODS if lab == r["method"]), "gapcal")
            lines.append(f"| {r['method']} | {100 * r['cov_mean']:.1f} [{100 * r['cov_lo']:.1f}, {100 * r['cov_hi']:.1f}]"
                         f" | {r['nominal']:.0f} | {r['judged']:.0f} | {100 * r['below85']:.0f}% | "
                         f"{r['ratio_gm']:.3f} [{r['ratio_lo']:.3f}, {r['ratio_hi']:.3f}] | "
                         f"{r['nominal_and_sharper'] if r['method'] != 'GapCal' else '--'} | "
                         f"{100 * b[f'cov_beyond_{m}']:.1f} | {100 * b[f'cov_within_{m}']:.1f} |")
        lines += ["", f"Test pairs beyond the largest calibration DI: {100 * b['share_beyond_mean']:.1f}% (deployment "
                  f"mean); pairs beyond / within {b['pairs_beyond']:.0f} / {b['pairs_within']:.0f}.", ""]
    OUT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.merge(pd.DataFrame(bey).T.rename_axis("setting").reset_index(), on="setting").to_csv(
        OUT.with_suffix(".csv"), index=False, float_format="%.10g")
    logger.info("wrote %s.md/.csv", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
