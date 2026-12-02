"""Check the time-order record of one E20 chunk; exit 1 with one reason per line on standard error otherwise.

cloud/make_jobs_e20.py appends this after cloud/check_chunk.py (which checks the entry's own outputs: deployments,
methods or variants, failures.csv) to every job of cloud_status/jobs_e20_time.txt. It reads only the chunk's output
directory and checks what check_chunk.py does not see (code/e20_timeorder.py writes e20_time.json):

* e20_time.json exists, names the rule and block of the job, records the replaced attributes, and its check of the 7
  frozen code files against evidence/E17_frozen.json passed (when the record was available to the run);
* every deployment of the chunk has a record with times and no error, and no other deployment has one;
* per deployment: the order check passed (max calibration / validation time < min test time, disjoint); the
  calibration and test blocks are those of the rule (R block b: b - 1 and b; L block b: 1 and b); the counts equal
  e20_timeorder.r_counts of the recorded eligible counts and frozen counts, and the arrays have those sizes; the
  train times are the frozen ones; every call drew the same times (the driver raises otherwise);
* e20_timeorder.check_dirs on the directory alone: deploy.csv n_cal / n_test equal the recorded counts and the
  valid test pairs are one number per deployment.

The cross-entry check (the same calibration, validation and test times in the e17fam, heavy and cheap directories of
one deployment, rule and block) needs all three chunks and is run after the pull with `e20_timeorder.py check`.

Run (from the project root):
    .venv/bin/python -I cloud/check_chunk_e20.py --rule R --block 2 \
    --out-dir runs/e20_time/R_b2/aurn2024/cheap/aurn_pm25_cluster_1000_1001 --dataset aurn_pm25 --scheme cluster \
    --deploy-start 1000 --deploy-end 1001
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e20_timeorder as et

__all__ = ["check_e20_chunk", "main"]

logger = logging.getLogger(__name__)


def _record_problems(key: str, rec: dict[str, Any], rule: str, block: int) -> list[str]:
    """Problems of one deployment record of e20_time.json."""
    if "error" in rec:
        return [f"{key}: error {rec['error']}"]
    if "times" not in rec:
        return [f"{key}: no times recorded"]
    out: list[str] = []
    order = rec.get("order", {})
    if not order.get("ok", False):
        out.append(f"{key}: order check failed {order}")
    if rec.get("rule") != rule or rec.get("block") != block:
        out.append(f"{key}: recorded rule {rec.get('rule')} block {rec.get('block')}")
    det = rec.get("rule_detail", {})
    c, b = et.cal_test_blocks(rule, block)
    if (det.get("cal_block_index"), det.get("test_block_index")) != (c, b):
        out.append(f"{key}: blocks {det.get('cal_block_index')} -> {det.get('test_block_index')}, rule wants {c} -> {b}")
    fc = rec.get("frozen_counts", {})
    try:
        want = et.r_counts(int(det["n_eligible_cal_block"]), int(det["n_eligible_test_block"]), int(fc["cal"]),
                           int(fc["val"]), int(fc["test"]))
    except (KeyError, TypeError, ValueError) as exc:
        return [*out, f"{key}: counts not recorded ({exc!r})"]
    got_rule = (det.get("n_cal_b"), det.get("n_val_b"), det.get("n_test_b"))
    t = rec["times"]
    got_arr = (t["cal"]["n"], t["val"]["n"], t["test"]["n"])
    if got_rule != want or got_arr != want:
        out.append(f"{key}: counts rule {got_rule}, arrays {got_arr}, r_counts {want}")
    if t["train"] != rec.get("frozen_times", {}).get("train"):
        out.append(f"{key}: train times differ from the frozen draw")
    if int(rec.get("calls", 0)) < 1:
        out.append(f"{key}: no call recorded")
    return out


def check_e20_chunk(out_dir: Path, rule: str, block: int, dataset: str, scheme: str, start: int, end: int
                    ) -> list[str]:
    """Problems of one E20 chunk directory (empty when it passes).

    Args:
        out_dir: Output directory of the job.
        rule: "R" or "L".
        block: The job's block.
        dataset: Dataset name.
        scheme: Hold-out scheme.
        start: First deployment.
        end: One past the last deployment.

    Returns:
        Problems.
    """
    path = out_dir / et.INFO_NAME
    if not path.exists():
        return [f"{path} missing"]
    try:
        info = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return [f"{path} unreadable: {exc}"]
    problems: list[str] = []
    if info.get("rule") != rule or info.get("block") != block:
        problems.append(f"{path}: rule {info.get('rule')} block {info.get('block')}, job {rule} {block}")
    if not info.get("changed") or not info.get("changes"):
        problems.append(f"{path}: no replaced attribute recorded")
    fcc = info.get("frozen_code_check", {})
    if fcc.get("available") and not fcc.get("all_match"):
        bad = sorted(p for p, ok in fcc.get("match", {}).items() if not ok)
        problems.append(f"{path}: frozen code files differ from evidence/E17_frozen.json: {bad}")
    deps = info.get("deployments", {})
    want = {f"{dataset}|{scheme}|{i}" for i in range(start, end)}
    missing = sorted(want - set(deps))
    if missing:
        problems.append(f"deployments without a record: {missing[:10]}")
    extra = sorted(set(deps) - want)
    if extra:
        problems.append(f"records outside the chunk: {extra[:10]}")
    for key in sorted(want & set(deps)):
        problems += _record_problems(key, deps[key], rule, block)
    res = et.check_dirs([out_dir])
    problems += [f"check_dirs: {p}" for p in res["problems"]]
    return problems


def main(argv: list[str] | None = None) -> int:
    """Check one chunk; log the problems (one per line) on standard error.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0 when the chunk passes, 1 otherwise.
    """
    logging.basicConfig(level=logging.INFO, format="check_chunk_e20: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--rule", choices=("R", "L"), required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--scheme", required=True)
    p.add_argument("--deploy-start", type=int, required=True)
    p.add_argument("--deploy-end", type=int, required=True)
    a = p.parse_args(argv)
    try:
        et.cal_test_blocks(a.rule, a.block)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    problems = check_e20_chunk(a.out_dir, a.rule, a.block, a.dataset, a.scheme, a.deploy_start, a.deploy_end)
    for msg in problems:
        logger.error("%s", msg)
    if not problems:
        logger.info("%s time order complete (%d deployments, rule %s block %d)", a.out_dir,
                    a.deploy_end - a.deploy_start, a.rule, a.block)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
