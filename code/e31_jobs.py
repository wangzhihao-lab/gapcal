"""Job list of E31 (EEA 2025 under rule R, e17fam group; plan/E31_design.md section 3).

Takes the 115 lines ``e23_R_b<b>_eea2024_e17fam_*`` of cloud_status/jobs_e23_eea.txt (the EEA 2024 rule R jobs as
they ran) and replaces only the year-dependent options: splits dir, data dir, output dir, log file, job id and class.
Everything else (driver, rule, block, deployments, checks, ${POOL_RESUME:-}) is the 2024 line unchanged.

Checks before writing (exit 2, nothing written, if one fails):
- exactly 5 blocks x 23 deployments; no "eea2024" left in a new line; every option replaced exactly as planned;
- the splits dir, data dir and every script named by a command exist;
- no output directory of the new list exists yet (E31 has not run);
- the output file does not exist yet.

Run (project root): .venv/bin/python -I code/e31_jobs.py
"""

from __future__ import annotations

import argparse
import logging
import re
import shlex
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "cloud_status" / "jobs_e23_eea.txt"
OUT = ROOT / "cloud_status" / "jobs_e31_eea2025_R.txt"
BLOCKS = (2, 3, 4, 5, 6)
N_DEPLOY = 23
OLD_SPLITS = "splits/e23_eea2024_fam"
NEW_SPLITS = "splits/e23_eea2025_fam"
OLD_DATA = "data_e23/eea2024"
NEW_DATA = "data_e23/eea2025"


def transform(line: str) -> tuple[str, list[str]]:
    """Turn one EEA 2024 rule R e17fam job line into the EEA 2025 line.

    Args:
        line: "<id>\\t<class>\\t<command>" from jobs_e23_eea.txt.

    Returns:
        The new line and a list of problems (empty if the line was transformed as planned).
    """
    problems: list[str] = []
    jid, cls, cmd = line.rstrip("\n").split("\t")
    m = re.fullmatch(r"e23_R_b(\d)_eea2024_e17fam_(aqs_pm25_cluster_\d+_\d+)", jid)
    if not m:
        return line, [f"unexpected id {jid}"]
    block, chunk = m.group(1), m.group(2)
    new_id = f"e31_R_b{block}_eea2025_e17fam_{chunk}"
    new_cls = "e31re17fam_eea2025"
    old_out = f"runs/e23_eea/R_b{block}/eea2024/e17fam/{chunk}"
    new_out = f"runs/e31_eea2025_R/R_b{block}/eea2025/e17fam/{chunk}"
    old_log = f"logs/e23_eea_R_b{block}_eea2024_e17fam_{chunk}.log"
    new_log = f"logs/e31_eea2025_R_b{block}_e17fam_{chunk}.log"
    expected = {OLD_SPLITS: 1, OLD_DATA: 1, old_out: 3, old_log: 1}
    for s, n in expected.items():
        k = cmd.count(s)
        if k != n:
            problems.append(f"{jid}: '{s}' occurs {k} times, expected {n}")
    new_cmd = (cmd.replace(old_out, new_out).replace(old_log, new_log)
               .replace(OLD_SPLITS + " ", NEW_SPLITS + " ").replace(OLD_DATA + " ", NEW_DATA + " "))
    if "eea2024" in new_cmd:
        problems.append(f"{jid}: 'eea2024' left in the command")
    return "\t".join((new_id, new_cls, new_cmd)) + "\n", problems


def main(argv: list[str] | None = None) -> int:
    """Write cloud_status/jobs_e31_eea2025_R.txt after the checks in the module docstring.

    Args:
        argv: command-line arguments (none are used besides --help).

    Returns:
        0 on success, 2 if a check failed (nothing written).
    """
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    src = [ln for ln in SRC.read_text(encoding="utf-8").splitlines(keepends=True)
           if re.match(r"e23_R_b\d_eea2024_e17fam_", ln)]
    problems: list[str] = []
    out: list[str] = []
    for ln in src:
        new, p = transform(ln)
        problems += p
        out.append(new)
    ids = [ln.split("\t")[0] for ln in out]
    want = {f"e31_R_b{b}_eea2025_e17fam_aqs_pm25_cluster_{d}_{d + 1}" for b in BLOCKS for d in range(1000, 1000 + N_DEPLOY)}
    if set(ids) != want or len(ids) != len(want):
        problems.append(f"job ids: {len(ids)} lines, {len(set(ids) ^ want)} differ from the planned 115")
    for path in (NEW_SPLITS, NEW_DATA):
        if not (ROOT / path).is_dir():
            problems.append(f"missing directory {path}")
    for ln in out:
        cmd = ln.split("\t")[2]
        for tok in shlex.split(cmd.replace("${POOL_RESUME:-}", "")):
            if tok.endswith(".py") and not (ROOT / tok).is_file():
                problems.append(f"missing script {tok}")
        od = re.search(r"--out-dir (\S+)", cmd)
        if od and (ROOT / od.group(1)).exists():
            problems.append(f"output exists already: {od.group(1)}")
    if OUT.exists():
        problems.append(f"{OUT.relative_to(ROOT)} exists; not overwritten")
    if problems:
        for p in sorted(set(problems)):
            logger.error(p)
        return 2
    OUT.write_text("".join(out), encoding="utf-8")
    logger.info("wrote %s: %d jobs", OUT.relative_to(ROOT), len(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
