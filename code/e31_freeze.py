"""Freeze record of E31 (EEA 2025 under rule R; plan/E31_design.md section 6).

Writes evidence/E31_frozen.json before any E31 job has run. The record holds the predictions Q1-Q3 and the verdict
rule verbatim, what was known when they were written, the four jobs recomputed before reading, and the SHA-256 of:
the design file, the job list, the EEA 2025 data and split files, and every script under code/ and cloud/ (so any
later change to the code that produced the numbers is visible). The verdict-rule parameters are copied from
evidence/E23_frozen.json ("metrics"), so E31 is judged exactly as the second confirmation was.

Refuses (exit 2, nothing written) if: the record exists; any E31 output directory exists; the job list is not the
115-line list written by code/e31_jobs.py.

Run (project root): .venv/bin/python -I code/e31_freeze.py
Then: .venv/bin/python -I code/tsa_stamp.py stamp evidence/E31_frozen.json --out-dir evidence/E31_timestamps \
        --tsa digicert=http://timestamp.digicert.com --tsa sectigo=http://timestamp.sectigo.com
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "E31_frozen.json"
DESIGN = ROOT / "plan" / "E31_design.md"
JOBS = ROOT / "cloud_status" / "jobs_e31_eea2025_R.txt"
E23 = ROOT / "evidence" / "E23_frozen.json"
RUNS_ROOT = "runs/e31_eea2025_R"
DATA_FILES = ("data_e23/eea2025/clean/aqs_pm25.npz", "data_e23/eea2025/clean/aqs_pm25.meta.json")
SPLITS_DIR = "splits/e23_eea2025_fam"
REPRO = ("R_b2/eea2025/e17fam/aqs_pm25_cluster_1000_1001", "R_b3/eea2025/e17fam/aqs_pm25_cluster_1007_1008",
         "R_b5/eea2025/e17fam/aqs_pm25_cluster_1015_1016", "R_b6/eea2025/e17fam/aqs_pm25_cluster_1022_1023")

PREDICTIONS = {
    "Q1": "EEA 2025, rule R (blocks 2-6, test pairs pooled per deployment), kriging predictor: GapCal-RW "
          "(e17fam gam_t_global_f01_gw, score abs) is nominal (deployment mean >= 89% and t 95% upper end >= 90%) "
          "and judged (deployment mean of the unbounded-pair share <= 5%). Primary prediction.",
    "Q2": "As Q1, linear predictor.",
    "Q3": "EEA 2025, rule R, kriging predictor: the paired per-deployment interval-score ratio GapCal-RW / HCP-R "
          "(e17fam hcp_jk, score abs), geometric mean with its 95% interval, has an upper end below 1.",
}
REPORT_ONLY = ("GapCal (gam_t_global_f01), HCP-R (hcp_jk), Split CP (loo_global_sc) under rule R on EEA 2025: "
               "coverage, nominal or not, ratio to GapCal; coverage per block (2-6) of all four methods, both "
               "predictors; coverage per country; share of countries below 85%. No prediction for single blocks.")
KNOWN = {
    "eea2024_rule_r_krg": {"GapCal-RW": 92.6, "HCP-R": 90.3, "GapCal": 87.6, "ratio_to_GapCal": {"GapCal-RW": 1.04,
                           "HCP-R": 1.28}},
    "eea2024_rule_r_blocks_krg": {"GapCal-RW": [94.3, 93.4, 92.5, 89.5, 93.4], "HCP-R": [93.1, 92.2, 88.8, 84.3, 93.0],
                                  "GapCal": [91.6, 90.5, 87.5, 82.0, 86.2], "Split CP": [76.8, 76.0, 68.9, 60.4, 69.5]},
    "eea2024_rule_r_blocks_lr": {"GapCal-RW": [94.2, 93.5, 93.0, 90.1, 93.7], "GapCal": [91.2, 90.4, 88.1, 83.5, 87.3]},
    "eea2025_interleaved_krg": {"GapCal": 90.0, "GapCal-RW": 94.4, "HCP-R": 93.9, "ratio_to_GapCal": {"GapCal-RW": 1.09,
                                "HCP-R": 1.48}},
    "stations": {"eea2024": 1520, "eea2025": 1569, "shared": 1448},
    "sources": ["paper/tables/v3/tab_eea_rolling.tex", "paper/tables/v3/tab_eea_months.tex",
                "paper/tables/v3/tab_confirm.tex", "evidence/E23_conf_report.md"],
}
READING = [
    "Q1 holds: Section VII-E says GapCal-RW was nominal under rule R on four sets post hoc and then, as a third "
    "prespecified test frozen and time-stamped before running, on EEA 2025 (x%); the abstract states the interleaved "
    "condition and this result. Q2 and Q3 are reported as they come out.",
    "Q1 fails: the failure is reported with its numbers; the conclusion only recommends keeping calibration recent and "
    "does not say GapCal-RW is usable under the real protocol; the abstract states the interleaved condition; the 2024 "
    "GapCal-RW results stay marked post hoc; this is reported the same day.",
    "Either way: the paper says how many of Q1-Q3 hold; block and country tables go to the supplement.",
    "After the results are seen: no change of variant, threshold, verdict rule, job list or block division.",
    "The paper says this is the next year of the same network (1,448 of 1,569 stations shared with 2024) and that "
    "the interleaved 2025 results were known; it is not called a confirmation on a new network.",
]


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entries(paths: list[Path]) -> list[dict[str, str]]:
    """Return [{path, sha256}] for files, paths relative to the project root, sorted."""
    return [{"path": str(p.relative_to(ROOT)), "sha256": sha256(p)} for p in sorted(paths)]


def build(created: datetime) -> dict[str, Any]:
    """Assemble the freeze record.

    Args:
        created: UTC time written into the record.

    Returns:
        The record as a JSON-serialisable dict.
    """
    metrics = json.loads(E23.read_text(encoding="utf-8"))["metrics"]
    code = [p for p in (ROOT / "code").glob("*.py")] + [p for p in (ROOT / "cloud").glob("*.py")] + \
        [p for p in (ROOT / "cloud").glob("*.sh")]
    return {
        "schema": "e31_frozen/1",
        "created": created.isoformat(timespec="seconds"),
        "created_epoch": created.timestamp(),
        "command": "code/e31_freeze.py",
        "design": {"path": str(DESIGN.relative_to(ROOT)), "sha256": sha256(DESIGN)},
        "question": "W67: is GapCal-RW nominal under rule R (calibration on the block before, test on the block) on "
                    "EEA 2025, which was never run under this protocol?",
        "methods": {"GapCal-RW": "e17fam gam_t_global_f01_gw abs", "GapCal": "e17fam gam_t_global_f01 abs",
                    "HCP-R": "e17fam hcp_jk abs", "Split CP": "e17fam loo_global_sc abs"},
        "predictors": {"krg": "kriging (primary)", "lr": "linear"},
        "rule": "R, blocks 2-6 (code/e20_timeorder.py run --rule R --block <b>), test pairs pooled per deployment",
        "deployments": "23 country hold-outs, deploy 1000-1022 of splits/e23_eea2025_fam",
        "predictions": PREDICTIONS,
        "report_only": REPORT_ONLY,
        "metrics": metrics,
        "known_at_freeze": KNOWN,
        "reading": READING,
        "layout": {"runs_root": RUNS_ROOT, "rule_r": "<runs_root>/<R_b2..R_b6>/eea2025/e17fam/<chunk>/"},
        "repro_jobs": [f"{RUNS_ROOT}/{r}" for r in REPRO],
        "files": {
            "jobs": {"path": str(JOBS.relative_to(ROOT)), "sha256": sha256(JOBS),
                     "n_lines": len(JOBS.read_text(encoding="utf-8").splitlines())},
            "data": entries([ROOT / p for p in DATA_FILES]),
            "splits": entries([p for p in (ROOT / SPLITS_DIR).iterdir() if p.is_file()]),
            "code": entries(code),
            "e23_frozen": {"path": str(E23.relative_to(ROOT)), "sha256": sha256(E23)},
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Write evidence/E31_frozen.json after the refusals in the module docstring.

    Args:
        argv: command-line arguments (none besides --help).

    Returns:
        0 on success, 2 if refused.
    """
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    problems = []
    if OUT.exists():
        problems.append(f"{OUT.relative_to(ROOT)} exists; not overwritten")
    if (ROOT / RUNS_ROOT).exists():
        problems.append(f"{RUNS_ROOT} exists: E31 must be frozen before any job runs")
    n = len(JOBS.read_text(encoding="utf-8").splitlines()) if JOBS.exists() else 0
    if n != 115:
        problems.append(f"{JOBS.relative_to(ROOT)}: {n} lines, expected 115")
    if problems:
        for p in problems:
            logger.error(p)
        return 2
    rec = build(datetime.now(UTC))
    OUT.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    logger.info("wrote %s (%d code files hashed), sha256 %s", OUT.relative_to(ROOT), len(rec["files"]["code"]),
                sha256(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
