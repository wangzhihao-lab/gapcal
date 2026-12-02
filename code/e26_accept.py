"""E26 acceptance checks (plan/E26_eea_ablation_design.md, section 2), run before any new coverage is read.

Parts:
* ``chunks``: cloud/check_chunk.py --kind ours on each of the 23 chunks of runs/e26_eea_ours/eea2024/ours.
* ``scpb``: per sensor, the coverage of loo_global_sc (SCP-b on the driver's scores, see the docstring of
  code/e12_ours.py) equals the coverage of scp_b / abs of the cloud run runs/e23_eea/eea2024/cheap (sites.csv), for
  both predictors, within 1e-6; the sensor sets and n_pairs are equal.
* ``recheck``: the chunks recomputed into runs/_e26_recheck/eea2024/ours (deployments 1003, 1011, 1019, chosen
  before the batch started): targets.csv byte-identical; deploy.csv identical as strings in every column except
  load1 and sec_* (machine load and timings); failures.csv equal or absent on both sides; the ``config`` and ``e12``
  blocks of config.json equal.

Only differences and counts are printed, no coverage value. Every invocation appends its lines to
evidence/E26_acceptance_checks.txt; the line ``ACCEPTANCE: PASS`` is written only when all three parts ran in the
same invocation and passed.

Run (from the project root): .venv/bin/python -I code/e26_accept.py chunks scpb recheck
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)

RUN = Path("runs/e26_eea_ours/eea2024/ours")
CHEAP = Path("runs/e23_eea/eea2024/cheap")
RECHECK = Path("runs/_e26_recheck/eea2024/ours")
OUT = Path("evidence/E26_acceptance_checks.txt")
DEPLOYS: tuple[int, ...] = tuple(range(1000, 1023))
RECHECK_DEPLOYS: tuple[int, ...] = (1003, 1011, 1019)
BASES: tuple[str, ...] = ("krg", "lr")
SCPB_VARIANT = "loo_global_sc"
TOL = 1e-6
PARTS: tuple[str, ...] = ("chunks", "scpb", "recheck")


def chunk(i: int) -> str:
    """Folder name of the chunk that holds deployment ``i``."""
    return f"aqs_pm25_cluster_{i}_{i + 1}"


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_chunks() -> tuple[bool, list[str]]:
    """Run the chunk check of the pool on every chunk again.

    Returns:
        (all passed, report lines).
    """
    bad: list[str] = []
    for i in DEPLOYS:
        cmd = [sys.executable, "-I", "cloud/check_chunk.py", "--kind", "ours", "--out-dir", str(RUN / chunk(i)),
               "--dataset", "aqs_pm25", "--scheme", "cluster", "--deploy-start", str(i), "--deploy-end", str(i + 1)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            bad.append(f"  {chunk(i)}: exit {res.returncode}: {res.stderr.strip()[:300]}")
    lines = [f"chunks: check_chunk.py --kind ours on {len(DEPLOYS)} chunks, failed {len(bad)}"] + bad
    return not bad, lines


def check_scpb() -> tuple[bool, list[str]]:
    """Compare loo_global_sc of the new run with scp_b / abs of the cloud run, sensor by sensor.

    Returns:
        (all within TOL, report lines).
    """
    worst = {b: 0.0 for b in BASES}
    n_sensors = 0
    problems: list[str] = []
    for i in DEPLOYS:
        ours = pd.read_csv(RUN / chunk(i) / "targets.csv", usecols=["sensor", "base", "variant", "cov", "n_pairs"])
        ours = ours[ours["variant"] == SCPB_VARIANT]
        cols = ["sensor", "n_pairs"] + [f"cov__{b}__scp_b__abs" for b in BASES]
        cloud = pd.read_csv(CHEAP / chunk(i) / "sites.csv", usecols=cols).set_index("sensor")
        for b in BASES:
            o = ours[ours["base"] == b].set_index("sensor")
            if o.index.has_duplicates or set(o.index) != set(cloud.index):
                problems.append(f"  deployment {i} {b}: sensor sets differ ({len(o)} against {len(cloud)})")
                continue
            c = cloud.loc[o.index]
            if not np.array_equal(o["n_pairs"].to_numpy(), c["n_pairs"].to_numpy()):
                problems.append(f"  deployment {i} {b}: n_pairs differ")
            x, y = o["cov"].to_numpy(float), c[f"cov__{b}__scp_b__abs"].to_numpy(float)
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                problems.append(f"  deployment {i} {b}: missing values at different sensors")
                continue
            ok = ~np.isnan(x)
            d = float(np.max(np.abs(x[ok] - y[ok]))) if ok.any() else 0.0
            worst[b] = max(worst[b], d)
            if d > TOL:
                problems.append(f"  deployment {i} {b}: max |difference| {d:.3e} > {TOL:g}")
            n_sensors += len(o) if b == BASES[0] else 0
    lines = [f"scpb: {SCPB_VARIANT} against cloud scp_b/abs, {len(DEPLOYS)} deployments, {n_sensors} sensors; "
             + "; ".join(f"max |difference| {b} {worst[b]:.3e}" for b in BASES) + f"; tolerance {TOL:g}; "
             f"problems {len(problems)}"] + problems
    return not problems, lines


def check_recheck() -> tuple[bool, list[str]]:
    """Compare the recomputed chunks with the chunks of the batch.

    Returns:
        (all equal, report lines).
    """
    problems: list[str] = []
    lines: list[str] = []
    for i in RECHECK_DEPLOYS:
        a, b = RUN / chunk(i), RECHECK / chunk(i)
        if not (b / "targets.csv").exists():
            problems.append(f"  deployment {i}: no recomputed targets.csv")
            continue
        ha, hb = sha256(a / "targets.csv"), sha256(b / "targets.csv")
        if ha != hb:
            problems.append(f"  deployment {i}: targets.csv differs")
        da, db = (pd.read_csv(p / "deploy.csv", dtype=str, keep_default_na=False) for p in (a, b))
        keep = [c for c in da.columns if c != "load1" and not c.startswith("sec_")]
        if list(da.columns) != list(db.columns) or not da[keep].equals(db[keep]):
            problems.append(f"  deployment {i}: deploy.csv differs outside load1 and sec_*")
        fa, fb = a / "failures.csv", b / "failures.csv"
        if fa.exists() != fb.exists() or (fa.exists() and fa.read_bytes() != fb.read_bytes()):
            problems.append(f"  deployment {i}: failures.csv differs")
        ca, cb = (json.loads((p / "config.json").read_text(encoding="utf-8")) for p in (a, b))
        if any(ca.get(k) != cb.get(k) for k in ("config", "e12")):
            problems.append(f"  deployment {i}: config.json differs in config or e12")
        lines.append(f"  deployment {i}: targets.csv sha256 {ha[:16]} (batch) {hb[:16]} (recomputed); deploy.csv "
                     f"{len(keep)} of {len(da.columns)} columns compared")
    head = f"recheck: {len(RECHECK_DEPLOYS)} recomputed chunks against the batch, problems {len(problems)}"
    return not problems, [head] + lines + problems


def main() -> int:
    """Run the requested parts, print and append the report; exit 0 when every requested part passed."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("parts", nargs="+", choices=PARTS)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    funcs = {"chunks": check_chunks, "scpb": check_scpb, "recheck": check_recheck}
    report = [f"== {datetime.now().astimezone().isoformat(timespec='seconds')} parts: {' '.join(args.parts)}"]
    passed: dict[str, bool] = {}
    for part in PARTS:
        if part in args.parts:
            passed[part], lines = funcs[part]()
            report += lines + [f"PART {part}: {'PASS' if passed[part] else 'FAIL'}"]
    if set(passed) == set(PARTS):
        report.append(f"ACCEPTANCE: {'PASS' if all(passed.values()) else 'FAIL'}")
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    for line in report:
        LOG.info(line)
    return 0 if all(passed.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
