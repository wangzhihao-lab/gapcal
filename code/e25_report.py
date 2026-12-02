"""E25 report: the kriging variance interval (code/e25_krigvar.py) next to GapCal. Read only; nothing is run.

plan/E25_krigvar_design.md sections 1-3 and 6. The baseline was added after the confirmations (it is not in E5's
list of opponents). No directory whose name starts with an underscore is read.

Acceptance first (design section 6; nothing else is read unless every item passes, exit 3 otherwise):
0a. every job of cloud_status/jobs_e25_krigvar.txt ran once in the pool log and ended "attempt 1 exit 0", and the
    log's last line counts all of them as succeeded;
0b. evidence/E25_repro_compare.txt: the four jobs chosen in design section 5 reproduce byte for byte;
0c. evidence/E25_acceptance_checks.txt: every required check (e25_krigvar.py xcheck per data group and protocol
    segment with the gates of design section 6 on its command line, e20_timeorder.py check per rule-R segment) ended
    with exit 0;
0d. every deploy.csv under runs/e25_krigvar: pred_check identical, n_var_negative 0, cov_source a reference file (not
    local), no failures.csv.

Settings (17, kriging predictor): frozen protocol: development data (AQI-437 cities, AQS 2023 states, AURN 2023
regions); the eight kriging settings of the first confirmation (AQS 2024 and AQS 2022 states, AURN 2024 regions; AQS
2024 cluster and isolated gaps; AURN 2024 random, cluster and isolated gaps); EEA 2024 and EEA 2025 countries. Rule R
(calibration on the previous block, test on the block, blocks 2-6 pooled per deployment): AQS 2024, AQS 2022, AURN
2024, EEA 2024.

Inputs: runs/e25_krigvar/<set>/krigvar and runs/e25_krigvar/R_b<k>/<set>/krigvar, read with
e17_conf_report.load_group("cheap", ...) (the cheap layout; the source is renamed krigvar). GapCal as in
paper_tables_v3 / paper_tables_v46: administrative hold-outs gam_t_global_f01 of e17fam (runs/e17_dev/fam,
runs/e17_conf/<set>/e17fam, runs/e23_eea/<year>/e17fam, runs/e20_time/R_b<k>/<set>/e17fam,
runs/e23_eea/R_b<k>/eea2024/e17fam); synthetic gaps gam_t_global of the ours group (runs/e17_conf/<set>/ours).

Numbers per setting, by the functions of the frozen scripts:
* e20_report.summarize (e17_conf_report.stats and ratio, paper_tables_v3.rule_stats): deployments, deployment-mean
  coverage and t 95% interval, nominal (mean >= 89% and upper end >= 90%), share below 85%, unbounded share and
  judged, paired interval-score ratio to GapCal (geometric mean, t 95% interval, pairs); deployments whose target set
  differs from GapCal's are left out of the pairing (e17_conf_report.load_year / target_set_check);
  paper_tables_v3._shares_of: shares >= 90% and >= 89%.
* Rule R: per block the rows of e20_report.line_rows, the deployments both methods have in all five blocks,
  e20_report.pool_blocks, then summarize; the paired difference rule R - frozen of the per-deployment coverage (t 95%,
  percentage points) as e20_report.analyse.
* Coverage of all readings (e19_weighted_coverage.analyse): sum n cov / sum n with its paired deployment-bootstrap
  95% percentile interval (B 10000, GapCal's deployments as units, seed crc32("<label>|krg")); label = the block
  name of E19 for the six administrative blocks under the frozen protocol (GapCal's numbers then equal
  evidence/E19_weighted_coverage.csv), the setting key otherwise.
* GapCal's own numbers in the same setting; nominal_and_sharper = nominal and judged and ratio upper end < 1.

Checks (exit 3, nothing written): GapCal's numbers here equal those already stored (cells_admin.csv, cells_v46.csv:
difference <= 1e-9 once written %.10g; cells_conf.csv, E19_weighted_coverage.csv: full precision, <= 1e-9); K and
GapCal have the expected deployments in every setting; the pooled coverage of e19 equals summarize's.

Outputs: evidence/E25_krigvar.csv (one line per setting, fractions, %.10g) and evidence/E25_krigvar.md (acceptance,
one line per setting, the settings where nominal_and_sharper holds, the checks). Numbers only, no reading.

Run (from the project root):
    .venv/bin/python -I code/e25_report.py

"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shlex
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e17_conf_report as cr
import e19_weighted_coverage as e19
import e20_report as e20r
import e23_conf_report as e23
import paper_tables_v3 as v3

__all__ = ["FROZEN", "GAPCAL_ROW", "K_ROW", "ROLL", "SETTINGS", "Acceptance", "Paths", "Report", "Rows",
           "SelfCheckError", "Setting", "accept", "compute", "csv_frame", "main", "record", "report_md"]

logger = logging.getLogger(__name__)

vo = v3.vo
er = cr.er
NAN = float("nan")
FROZEN, ROLL = "frozen", "R"
BASE = "krg"
ADMIN = "admin"
B_BOOT = e19.B_DEFAULT  # 10000
TOL = 1e-9
FMT = "%.10g"
R_TAGS: tuple[str, ...] = tuple(e20r.tag_of("R", b) for b in e20r.R_BLOCKS_DEFAULT)  # R_b2 .. R_b6
K_GROUP = "krigvar"
K_ROW = v3.AdminRow("krigvar", "Kriging interval", 0, K_GROUP, "krig_int", "abs", "base")
GAPCAL_ROW = next(r for r in v3.ADMIN_ROWS if r.key == "gapcal")  # e17fam gam_t_global_f01
REPRO_JOBS: tuple[str, ...] = (  # design section 5, chosen before any batch output
    "e25_eea2024_aqs_pm25_cluster_1004_1005", "e25_y2024_aqs_pm25_cluster_1002_1003",
    "e25_R_b4_eea2024_aqs_pm25_cluster_1017_1018", "e25_aurn2024_aurn_pm25_cluster_1005_1006")


class SelfCheckError(RuntimeError):
    """An acceptance item or a check failed; nothing is written."""


# ----------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class Setting:
    """One line of the report.

    Attributes:
        key: Key (csv, md, tables).
        name: Display name.
        section: dev, confirm, eea or rule_r.
        protocol: frozen or R.
        data: Data group under runs/e25_krigvar (dev, y2024, y2022, aurn2024, eea2024, eea2025).
        dataset: Dataset name in the outputs.
        split: admin, cluster, isolated or random.
        n_expected: Deployments.
        table_set: Key of the data set in paper_tables_v46.DATASETS / paper_tables_v3.BLOCKS ("" for synthetic gaps).
        e19_label: Bootstrap label (block name of E19 for its six blocks under the frozen protocol, else key).
    """

    key: str
    name: str
    section: str
    protocol: str
    data: str
    dataset: str
    split: str
    n_expected: int
    table_set: str
    e19_label: str

    @property
    def year(self) -> str:
        """Year label of the frozen files (2024, 2022, aurn2024, eea2024, eea2025; dev: the table set)."""
        return {"y2024": "2024", "y2022": "2022"}.get(self.data, self.data if self.data != "dev" else self.table_set)


AQS, AURN = "aqs_pm25", "aurn_pm25"
SETTINGS: tuple[Setting, ...] = (
    Setting("aqi437_2023", "AQI-437 (cities)", "dev", FROZEN, "dev", "aqi437", ADMIN, 40, "aqi437_2023", "AQI-437"),
    Setting("aqs_2023", "AQS 2023 (states)", "dev", FROZEN, "dev", AQS, ADMIN, 44, "aqs_2023", "AQS 2023"),
    Setting("aurn_2023", "AURN 2023 (regions)", "dev", FROZEN, "dev", AURN, ADMIN, 12, "aurn_2023", "AURN 2023"),
    Setting("aqs_2024", "AQS 2024 (states)", "confirm", FROZEN, "y2024", AQS, ADMIN, 46, "aqs_2024", "AQS 2024"),
    Setting("aqs_2022", "AQS 2022 (states)", "confirm", FROZEN, "y2022", AQS, ADMIN, 42, "aqs_2022", "AQS 2022"),
    Setting("aurn_2024", "AURN 2024 (regions)", "confirm", FROZEN, "aurn2024", AURN, ADMIN, 12, "aurn_2024",
            "AURN 2024"),
    Setting("aqs_2024_cluster", "AQS 2024 cluster", "confirm", FROZEN, "y2024", AQS, "cluster", 10, "",
            "aqs_2024_cluster"),
    Setting("aqs_2024_isolated", "AQS 2024 isolated", "confirm", FROZEN, "y2024", AQS, "isolated", 10, "",
            "aqs_2024_isolated"),
    Setting("aurn_2024_random", "AURN 2024 random", "confirm", FROZEN, "aurn2024", AURN, "random", 10, "",
            "aurn_2024_random"),
    Setting("aurn_2024_cluster", "AURN 2024 cluster", "confirm", FROZEN, "aurn2024", AURN, "cluster", 10, "",
            "aurn_2024_cluster"),
    Setting("aurn_2024_isolated", "AURN 2024 isolated", "confirm", FROZEN, "aurn2024", AURN, "isolated", 10, "",
            "aurn_2024_isolated"),
    Setting("eea2024", "EEA 2024 (countries)", "eea", FROZEN, "eea2024", AQS, ADMIN, 23, "eea2024", "eea2024"),
    Setting("eea2025", "EEA 2025 (countries)", "eea", FROZEN, "eea2025", AQS, ADMIN, 23, "eea2025", "eea2025"),
    Setting("aqs_2024_R", "AQS 2024 (states)", "rule_r", ROLL, "y2024", AQS, ADMIN, 46, "aqs_2024", "aqs_2024_R"),
    Setting("aqs_2022_R", "AQS 2022 (states)", "rule_r", ROLL, "y2022", AQS, ADMIN, 42, "aqs_2022", "aqs_2022_R"),
    Setting("aurn_2024_R", "AURN 2024 (regions)", "rule_r", ROLL, "aurn2024", AURN, ADMIN, 12, "aurn_2024",
            "aurn_2024_R"),
    Setting("eea2024_R", "EEA 2024 (countries)", "rule_r", ROLL, "eea2024", AQS, ADMIN, 23, "eea2024", "eea2024_R"),
)
SECTION_NAMES = {"dev": "frozen protocol · development data", "confirm": "frozen protocol · first confirmation", "eea": "frozen protocol · European network",
                 "rule_r": "rule R"}


@dataclass(frozen=True)
class Paths:
    """Every input (relative paths are taken from the project root)."""

    frozen17: Path = Path("evidence/E17_frozen.json")
    frozen23: Path = Path("evidence/E23_frozen.json")
    krigvar: Path = Path("runs/e25_krigvar")
    conf_runs: Path = Path("runs/e17_conf")
    e20_runs: Path = Path("runs/e20_time")
    e23_runs: Path = Path("runs/e23_eea")
    dev_fam: Path = Path("runs/e17_dev/fam")
    cells_admin: Path = Path("paper/tables/v3/cells_admin.csv")
    cells_conf: Path = Path("paper/tables/v3/cells_conf.csv")
    cells_v46: Path = Path("paper/tables/v3/cells_v46.csv")
    e19_csv: Path = Path("evidence/E19_weighted_coverage.csv")
    jobs: Path = Path("cloud_status/jobs_e25_krigvar.txt")
    pool_log: Path = Path("logs/pool_local_e25_krigvar.out")
    repro: Path = Path("evidence/E25_repro_compare.txt")
    xchecks: Path = Path("evidence/E25_acceptance_checks.txt")

    def resolved(self) -> Paths:
        """The same paths made absolute against the project root."""
        return Paths(**{k: (v if v.is_absolute() else ROOT / v) for k, v in self.__dict__.items()})


def forbidden_inputs(paths: Paths) -> list[str]:
    """Inputs inside the project under a directory whose name starts with an underscore."""
    bad = []
    for name, p in paths.__dict__.items():
        r = p.resolve()
        if r.is_relative_to(ROOT) and any(x.startswith("_") for x in r.relative_to(ROOT).parts):
            bad.append(f"--{name.replace('_', '-')} {p}")
    return bad


# ----------------------------------------------------------------------------- acceptance (design section 6)


@dataclass
class Acceptance:
    """Acceptance items 0a-0d: lines for the md per item, and the problems (any problem fails)."""

    lines: dict[str, list[str]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


POOL_END = re.compile(r"total (\d+) succeeded (\d+) failed (\d+) not finished (\d+)\s*$")
POOL_EXIT = re.compile(r"^\S+ (\S+) attempt (\d+) exit (\S+) ")
POOL_START = re.compile(r"^\S+ start (\S+) class \S+ attempt (\d+)")
OUT_DIR = re.compile(r"--out-dir (\S+)")


def job_ids(jobs: Path) -> list[str]:
    """Job ids of a job list (first tab-separated field of every non-empty line)."""
    return [ln.split("\t")[0] for ln in jobs.read_text(encoding="utf-8").splitlines() if ln.strip()]


def accept_pool(jobs: Path, log: Path) -> tuple[list[str], list[str]]:
    """0a: every job started once (attempt 1) and ended "attempt 1 exit 0"; the log's last count has all succeeded.

    Returns:
        (md lines, problems).
    """
    ids = job_ids(jobs)
    ends: dict[str, list[tuple[int, str]]] = {}
    starts: dict[str, list[int]] = {}
    last: tuple[int, ...] | None = None
    for ln in log.read_text(encoding="utf-8").splitlines():
        m = POOL_EXIT.match(ln)
        if m:
            ends.setdefault(m.group(1), []).append((int(m.group(2)), m.group(3)))
            continue
        m = POOL_START.match(ln)
        if m:
            starts.setdefault(m.group(1), []).append(int(m.group(2)))
            continue
        e = POOL_END.search(ln)
        if e:
            last = tuple(int(x) for x in e.groups())
    probs: list[str] = []
    if len(set(ids)) != len(ids):
        probs.append(f"0a: {len(ids) - len(set(ids))} repeated job ids in {jobs.name}")
    bad = [j for j in ids if ends.get(j) != [(1, "0")] or starts.get(j) != [1]]
    extra = sorted((set(ends) | set(starts)) - set(ids))
    probs += [f"0a: {j}: starts {starts.get(j)}, ends {ends.get(j)}" for j in bad[:20]]
    probs += [f"0a: {j} in the log, not in the job list" for j in extra[:20]]
    if last != (len(ids), len(ids), 0, 0):
        probs.append(f"0a: last count of the log {last}, expected ({len(ids)}, {len(ids)}, 0, 0)")
    lines = [(f"Job list `{cr.rel(jobs)}` {len(ids)} entries ({len(set(ids))} distinct); in the pool log `{cr.rel(log)}`, {len(ids) - len(bad)} "
              f"entries are started exactly once and end with `attempt 1 exit 0`, {len(bad)} do not, {len(extra)} are in the log but not in the "
              f"job list; counts on the last line total / succeeded / failed / not finished = {' / '.join(map(str, last or ()))}.")]
    return lines, probs


def accept_repro(path: Path, jobs: Sequence[str] = REPRO_JOBS) -> tuple[list[str], list[str]]:
    """0b: the jobs chosen beforehand reproduce byte for byte (e23_repro_check.py compare, then cmp).

    Returns:
        (md lines, problems).
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    probs: list[str] = []
    for j in jobs:
        hit = [x for x in lines if f"\t{j}\t" in x]
        if len(hit) != 1 or not hit[0].startswith("SAME") or \
                "3 files byte-identical (deploy.csv, metrics.csv, sites.csv)" not in hit[0]:
            probs.append(f"0b: {j}: {hit}")
    summary = f"{len(jobs)} of {len(jobs)} jobs reproduce; 0 do not"
    if summary not in lines:
        probs.append(f"0b: no line {summary!r} in {path.name}")
    n_cmp = sum(x.startswith("cmp identical ") for x in lines)
    if any(x.startswith("cmp DIFFER") for x in lines) or n_cmp != 3 * len(jobs):
        probs.append(f"0b: cmp lines: {n_cmp} identical of {3 * len(jobs)}, or a difference")
    return [(f"The {len(jobs)} jobs chosen beforehand ({', '.join(f'`{j}`' for j in jobs)}) were recomputed in "
             "`runs/_e25_repro_20261118b`; `metrics.csv`, `sites.csv`, `deploy.csv` byte for byte identical: `e23_repro_check.py "
             f"compare` reports '{summary}', and `cmp` finds all {n_cmp} files identical (`{cr.rel(path)}`).")], probs


XCHECK_SUMMARY = re.compile(r"^(\d+) deployments; largest q0 rel diff (\S+); largest \|mae_krg diff\| (\S+) -> (OK|FAIL)$")
COMBINED_FAIL = re.compile(r"^\S+ cluster #10\d\d: targets same, pairs per target same, n_test DIFFER, q0 max rel diff "
                           r"(\S+); cheap targets same, n_test_pairs same, \|mae_krg diff\| (\S+) -> FAIL$")


def required_checks() -> list[tuple[str, str, float | None, int]]:
    """(label, kind, q0 gate, deployments) of every check 0c requires (kind xcheck or e20; gate None for e20)."""
    out: list[tuple[str, str, float | None, int]] = [
        ("xcheck frozen y2024 administrative vs e17fam", "xcheck", 1e-9, 46),
        ("xcheck frozen y2024 synthetic vs ours", "xcheck", 1e-9, 20),
        ("xcheck frozen y2022", "xcheck", 1e-9, 42),
        ("xcheck frozen aurn2024 administrative vs e17fam", "xcheck", 1e-9, 12),
        ("xcheck frozen aurn2024 synthetic vs ours", "xcheck", 1e-9, 30),
        ("xcheck frozen eea2024", "xcheck", 1e-9, 23),
        ("xcheck frozen eea2025", "xcheck", 1e-9, 23),
        ("xcheck frozen dev", "xcheck", 1e-5, 96)]
    for b in e20r.R_BLOCKS_DEFAULT:
        for g, n in (("y2024", 46), ("y2022", 42), ("aurn2024", 12), ("eea2024", 23)):
            out += [(f"xcheck R_b{b} {g}", "xcheck", 1e-9, n), (f"e20 check R_b{b} {g}", "e20", None, n)]
    return out


GATE_TEXT = {1e-9: "1e-9", 1e-5: "1e-5"}  # as written on the command lines
SUPERSEDED = ("xcheck frozen y2024", "xcheck frozen aurn2024")  # one --ref for e17fam and ours (see accept_xchecks)


def _sections(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    cur: list[str] | None = None
    for ln in text.splitlines():
        if ln.startswith("=== "):
            cur = out.setdefault(ln[4:].strip(), [])
            continue
        if cur is not None:
            cur.append(ln)
    return out


def _exit(sec: Sequence[str]) -> int | None:
    ex = [x for x in sec if re.fullmatch(r"exit \d+", x)]
    return int(ex[-1].split()[1]) if len(ex) == 1 else None


def accept_xchecks(path: Path) -> tuple[list[str], list[str]]:
    """0c: every required check passed with the gates of design section 6 on its command line.

    xcheck: exit 0, --mae-atol 1e-12, --q0-rtol at the setting's gate, --cheap given, summary "-> OK" over the
    expected deployments. e20_timeorder.py check: exit 0, "OK", one line per expected deployment, no PROBLEM. The
    first pass of y2024 and aurn2024 (SUPERSEDED: e17fam and ours in one --ref; the ours group also holds the
    administrative deployments, so xcheck found two reference rows for them and reported n_test DIFFER) is accepted
    as superseded only if every FAIL line is an administrative deployment with nothing else differing and both gates
    met.

    Returns:
        (md lines, problems).
    """
    secs = _sections(path.read_text(encoding="utf-8"))
    probs: list[str] = []
    worst_q0 = {1e-9: 0.0, 1e-5: 0.0}
    worst_mae = 0.0
    n_dep = {"xcheck": 0, "e20": 0}
    for label, kind, gate, n in required_checks():
        sec = secs.get(label)
        if sec is None:
            probs.append(f"0c: {label}: missing")
            continue
        cmd = next((x for x in sec if x.startswith("$ ")), "")
        if _exit(sec) != 0:
            probs.append(f"0c: {label}: exit {_exit(sec)}")
            continue
        if kind == "xcheck":
            m = XCHECK_SUMMARY.match(next((x for x in sec if XCHECK_SUMMARY.match(x)), ""))
            gates = f"--q0-rtol {GATE_TEXT[gate]} " in cmd + " " and "--mae-atol 1e-12" in cmd and " --cheap " in cmd
            if not gates or m is None or m.group(4) != "OK" or int(m.group(1)) != n:
                probs.append(f"0c: {label}: gates {gates}, summary {m.group(0) if m else None}, expected {n}")
                continue
            assert gate is not None
            worst_q0[gate] = max(worst_q0[gate], float(m.group(2)))
            worst_mae = max(worst_mae, float(m.group(3)))
        else:
            deps = [x for x in sec if re.match(r"^\S+\|\S+\|\d+: n_cal ", x)]
            if "OK" not in sec or any(x.startswith("PROBLEM") for x in sec) or len(deps) != n:
                probs.append(f"0c: {label}: {len(deps)} deployments of {n}, OK {'OK' in sec}")
                continue
        n_dep[kind] += n
    sup = []
    for label in SUPERSEDED:
        sec = secs.get(label, [])
        fails = [x for x in sec if x.endswith("-> FAIL") and not XCHECK_SUMMARY.match(x)]
        okf = [COMBINED_FAIL.match(x) for x in fails]
        if not sec or not all(okf) or any(float(f.group(1)) > 1e-9 or float(f.group(2)) > 1e-12 for f in okf if f):
            probs.append(f"0c: {label}: first pass has failures other than the duplicated reference rows")
        sup.append(f"`{label}` first pass exit {_exit(sec)}: all {len(fails)} FAIL rows are `n_test DIFFER` of deployments "
                   "with administrative hold-outs (target sets, pairs per target, q0 and the three cheap items all identical)")
    lines = [
        (f"`{cr.rel(path)}`: all {len(required_checks())} items of the required checks exit 0: `e25_krigvar.py xcheck` covers frozen protocol "
         f"{sum(n for lb, k, _g, n in required_checks() if k == 'xcheck' and 'frozen' in lb)} deployments, rule R "
         f"{sum(n for lb, k, _g, n in required_checks() if k == 'xcheck' and 'R_b' in lb)} deployments (each segment and group once); the thresholds on the "
         "command line are those of design section 6: `--mae-atol 1e-12`; `--q0-rtol 1e-9` (confirmation data, EEA, rule R), `1e-5` (development data)."),
        (f"Largest differences: `mae_krg` against the cheap group {worst_mae:.2e}; relative q0 difference against the GapCal group {worst_q0[1e-9]:.2e} (groups "
         f"with threshold 1e-9), {worst_q0[1e-5]:.2e} (development data, threshold 1e-5). Target sets, valid pairs per target and n_test all identical."),
        (f"Times of rule R: `e20_timeorder.py check <krigvar directory> <e17fam directory of the same segment and group>` all 20 OK ({n_dep['e20']} "
         "deployments: sha256 of the training, calibration, validation and test times and the numbers of valid test pairs identical, all order checks passed)."),
        ("In the first pass for AQS 2024 and AURN 2024, e17fam and ours were put into the "
         "same `--ref`: group ours also has deployments with administrative hold-outs, so for "
         "these deployments xcheck read two reference rows of `deploy.csv` and reported "
         "`n_test DIFFER`. After that the checks were split by the source of GapCal "
         "(administrative hold-outs against e17fam, synthetic gaps against ours), with "
         "unchanged thresholds, and all passed; the record of the first pass stays in the "
         "same file. " + "; ".join(sup) + "."),
    ]
    return lines, probs


def accept_deploys(root: Path, jobs: Path, project: Path = ROOT) -> tuple[list[str], list[str]]:
    """0d: every deploy.csv of the job list's output directories: pred_check identical, no negative variance,
    cov_source a reference file; no failures.csv anywhere under root.

    Args:
        root: runs/e25_krigvar.
        jobs: The job list (its --out-dir paths are relative to project).
        project: Project root.

    Returns:
        (md lines, problems).
    """
    outs = [m.group(1) for ln in jobs.read_text(encoding="utf-8").splitlines() if (m := OUT_DIR.search(ln))]
    probs: list[str] = []
    parts = []
    for o in outs:
        p = project / o / "deploy.csv"
        if not p.is_file():
            probs.append(f"0d: {o}: no deploy.csv")
            continue
        parts.append(pd.read_csv(p, dtype={"cov_source": str, "pred_check": str}))
    fails = sorted(root.rglob("failures.csv"))
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["pred_check", "n_var_negative", "cov_source"])
    src = d["cov_source"].fillna("").astype(str) if "cov_source" in d.columns else pd.Series([], dtype=str)
    n_pred = int((d["pred_check"].astype(str) == "identical").sum())
    n_neg = int((pd.to_numeric(d["n_var_negative"], errors="coerce").fillna(-1) != 0).sum())
    n_loc = int(src.isin(["", "local", "nan"]).sum())
    if n_pred != len(d) or n_neg or n_loc or fails or not len(d):
        probs.append(f"0d: {len(d)} rows, pred_check identical {n_pred}, n_var_negative != 0 {n_neg}, cov_source "
                     f"local or missing {n_loc}, failures.csv {len(fails)}")
    return [(f"All {len(outs)} output directories listed in the job list have `deploy.csv`, {len(d)} deployments in "
             f"all: `pred_check` identical for {n_pred}, `n_var_negative` not 0 for {n_neg}, `cov_source` local or "
             f"missing for {n_loc}; `failures.csv` under `runs/e25_krigvar`: {len(fails)}.")], probs


def accept(paths: Paths) -> Acceptance:
    """Items 0a-0d (lines and problems)."""
    acc = Acceptance()
    for key, (lines, probs) in (("0a", accept_pool(paths.jobs, paths.pool_log)), ("0b", accept_repro(paths.repro)),
                                ("0c", accept_xchecks(paths.xchecks)),
                                ("0d", accept_deploys(paths.krigvar, paths.jobs))):
        acc.lines[key] = lines
        acc.problems += probs
    return acc


# ----------------------------------------------------------------------------- reading


@dataclass
class Loaded:
    """One data group under the frozen protocol, read by e17_conf_report's loaders.

    Attributes:
        frame: Per-deployment rows (vo.COLUMNS + split); the krigvar rows have source K_GROUP.
        excluded: (split, deployment) whose target set differs between GapCal and the kriging interval.
        admin: Administrative deployments expected.
        synth: Synthetic deployments of the data group (empty without synthetic gaps).
        m: GapCal's sources (MStar).
        reads: What was read.
    """

    frame: pd.DataFrame
    excluded: set[tuple[str, int]]
    admin: list[int]
    synth: tuple[int, ...]
    m: cr.MStar
    reads: list[str] = field(default_factory=list)


def _renamed(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with the source of the krigvar rows (read as the cheap layout) set to K_GROUP."""
    if frame.empty:
        return frame
    return frame.assign(source=np.where(frame["source"].astype(str) == "cheap", K_GROUP, frame["source"].astype(str)))


def _group_reads(name: str, groups: Mapping[str, cr.GroupRuns]) -> str:
    def root(gr: cr.GroupRuns) -> str:
        return cr.rel(os.path.commonpath([str(p) for p in gr.paths])) if gr.paths else ""
    return f"- {name}: " + "; ".join(f"{'krigvar' if g == 'cheap' else g} {len(gr.dirs)} blocks (`{root(gr)}`)"
                                    for g, gr in groups.items())


def _year(frozen: dict[str, Any], label: str) -> dict[str, Any]:
    ys = [y for y in frozen["years"] if str(y["year"]) == label]
    if len(ys) != 1:
        raise SelfCheckError(f"the frozen file has {len(ys)} entries for {label}")
    return ys[0]


def load_frozen(s: Setting, paths: Paths, frozen17: dict[str, Any], frozen23: dict[str, Any]) -> Loaded:
    """The frozen-protocol outputs of a setting's data group (GapCal's groups and the kriging interval).

    AQS / AURN: e17_conf_report.load_year with the year's entry of E17_frozen.json (synthetic gaps as frozen), groups
    e17fam (+ ours with synthetic gaps) and cheap = runs/e25_krigvar/<set>/krigvar. EEA: the same with
    e23_conf_report.year_dict and GAPCAL. Development data: load_group of runs/e17_dev/fam (e17fam) and of
    runs/e25_krigvar/dev/krigvar, pairing exclusions as paper_tables_v3.load_dev_block (target_set_check).
    """
    kdir = paths.krigvar / s.data / K_GROUP
    if s.section == "dev":
        block = next(b for b in v3.BLOCKS if b.key == s.table_set)
        prof = cr.Profile(block.name, block.dataset, ADMIN, block.unit, (), ())
        gs = {"e17fam": cr.load_group("e17fam", v3._blocks_of(paths.dev_fam, s.dataset) or [paths.dev_fam], False,
                                      prof),
              "cheap": cr.load_group("cheap", v3._blocks_of(kdir, s.dataset) or [kdir], False, prof)}
        tt = gs["e17fam"].targets
        tt = tt[tt["split"] == ADMIN] if len(tt) else tt
        ex: set[tuple[str, int]] = set()
        if len(tt) and len(gs["cheap"].sites):
            ts = vo.target_set_check(tt, [gs["cheap"].sites])
            ex = {(ADMIN, int(d)) for d, ok in zip(ts["deploy"], ts["same"], strict=True)
                  if not ok and int(d) >= cr.ADMIN_BASE}
        frame = pd.concat([g.frame for g in gs.values() if len(g.frame)], ignore_index=True)
        return Loaded(_renamed(frame), ex, list(range(cr.ADMIN_BASE, cr.ADMIN_BASE + s.n_expected)), (), v3.MSTAR,
                      [_group_reads(s.name, gs)])
    if s.section == "eea" or s.data.startswith("eea"):
        y = e23.year_dict(_year(frozen23, s.data))
        groups, m, runs = ("e17fam", "cheap"), e23.GAPCAL, paths.e23_runs
    else:
        y = dict(_year(frozen17, s.year))
        groups = ("e17fam", "ours", "cheap") if y["synth"] else ("e17fam", "cheap")
        m, runs = v3.MSTAR, paths.conf_runs
    yd = cr.load_year(y, groups, m, runs, {(str(y["year"]), "cheap"): [kdir]})
    prof = cr.year_profile(y)
    return Loaded(_renamed(yd.frame), set(yd.excluded), sorted(int(d) for d in yd.units["deploy"]),
                  tuple(prof.synth_deploys) if y["synth"] else (), m,
                  [_group_reads(f"{e23.year_label(s.data) if s.data.startswith('eea') else cr.year_display(s.year)} "
                                "frozen protocol", yd.groups)])


@dataclass
class Rows:
    """Per-deployment rows of one setting (vo.COLUMNS + split; rule R: pooled over blocks 2-6).

    Attributes:
        k: The kriging interval.
        g: GapCal.
        drop: Deployments left out of the pairing of the ratio.
        expected: Deployments the setting must have.
        k_frozen: Rule R: the kriging interval's frozen-protocol rows (paired difference).
        g_frozen: Rule R: GapCal's frozen-protocol rows.
        keep: Rule R: deployments pooled.
        reads: What was read.
    """

    k: pd.DataFrame
    g: pd.DataFrame
    drop: set[int]
    expected: list[int]
    k_frozen: pd.DataFrame | None = None
    g_frozen: pd.DataFrame | None = None
    keep: list[int] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)


def frozen_rows(s: Setting, ld: Loaded) -> Rows:
    """Rows of a frozen-protocol setting: e17_conf_report.rows_of (no validity filter, as paper_tables_v46's frozen
    cells); GapCal = mstar_rows' sources (administrative: e17fam variant; synthetic: ours synth_variant)."""
    k = cr.rows_of(ld.frame, s.split, BASE, K_GROUP, K_ROW.method, K_ROW.score, BASE)
    if s.split == ADMIN:
        g = cr.rows_of(ld.frame, ADMIN, BASE, ld.m.admin_group, ld.m.variant)
        expected = ld.admin
    else:
        g = cr.rows_of(ld.frame, s.split, BASE, ld.m.synth_source, ld.m.synth_variant)
        expected = list(ld.synth)
    return Rows(k, g, {d for sp, d in ld.excluded if sp == s.split}, expected, reads=list(ld.reads))


def rule_r_rows(s: Setting, paths: Paths, frozen17: dict[str, Any], frozen23: dict[str, Any], ld: Loaded) -> Rows:
    """Rows of a rule-R setting, pooled over R_b2..R_b6 as e20_report.analyse does.

    Per block: load_year of e17fam (runs/e20_time/<tag>/<set>/e17fam, EEA runs/e23_eea/<tag>/eea2024/e17fam) and the
    kriging interval (runs/e25_krigvar/<tag>/<set>/krigvar), administrative split; e20_report.line_rows (finite
    coverage, pairs > 0); deployments common to both methods and expected (common_deploys), intersected over the
    blocks; pool_blocks of each method on them. The pairing exclusions of the five blocks are united.
    """
    if s.data.startswith("eea"):
        y, m, runs = e23.year_dict(_year(frozen23, s.data)), e23.GAPCAL, paths.e23_runs
    else:
        block = next(b for b in v3.BLOCKS if b.key == s.table_set)
        y, m, runs = e20r.year_spec(frozen17, block), v3.MSTAR, paths.e20_runs
    parts_k, parts_g, keep_sets, drop = [], [], [], set()
    reads = []
    for tag in R_TAGS:
        ov = {(str(y["year"]), "e17fam"): [runs / tag / s.data / "e17fam"],
              (str(y["year"]), "cheap"): [paths.krigvar / tag / s.data / K_GROUP]}
        yd = cr.load_year(y, ("e17fam", "cheap"), m, runs, ov)
        frame = _renamed(yd.frame)
        k, g = e20r.line_rows(frame, K_ROW, BASE), e20r.line_rows(frame, GAPCAL_ROW, BASE)
        parts_k.append(k)
        parts_g.append(g)
        keep_sets.append(set(e20r.common_deploys({"k": k, "g": g}, ld.admin)))
        drop |= {int(d) for sp, d in yd.excluded if sp == ADMIN}
        reads.append(_group_reads(f"{s.name} {tag}", yd.groups))
    keep = sorted(set.intersection(*keep_sets)) if keep_sets else []
    return Rows(e20r.pool_blocks(parts_k, keep), e20r.pool_blocks(parts_g, keep), drop, ld.admin,
                cr.rows_of(ld.frame, ADMIN, BASE, K_GROUP, K_ROW.method, K_ROW.score, BASE),
                cr.rows_of(ld.frame, ADMIN, BASE, ld.m.admin_group, ld.m.variant), keep, reads)


# ----------------------------------------------------------------------------- numbers


def e19_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Per-deployment rows in the layout of e19_weighted_coverage.per_deploy: index deploy, columns n, cov, is, inf."""
    if rows.empty:
        return pd.DataFrame(columns=["n", "cov", "is", "inf"], index=pd.Index([], name="deploy", dtype=np.int64))
    r = rows.drop_duplicates("deploy").sort_values("deploy")
    return pd.DataFrame({"n": r["n_pairs"].to_numpy(dtype=np.float64), "cov": r["cov"].to_numpy(dtype=np.float64),
                         "is": r["is"].to_numpy(dtype=np.float64), "inf": r["inf_pairs"].to_numpy(dtype=np.float64)},
                        index=pd.Index(r["deploy"].to_numpy(dtype=np.int64), name="deploy"))


def _diff(rows: pd.DataFrame, frozen: pd.DataFrame | None) -> dict[str, float]:
    """Paired difference rule R - frozen of the per-deployment coverage (percentage points), as e20_report.analyse."""
    if frozen is None:
        return {}
    iv = er.t_interval(vo.paired_diff(rows, frozen, "cov") if len(rows) else [])
    return {"diff_pp": 100.0 * iv.mean, "diff_lo_pp": 100.0 * iv.lo, "diff_hi_pp": 100.0 * iv.hi,
            "diff_n": float(iv.n)}


def record(s: Setting, rows: Rows, b: int = B_BOOT) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """Numbers of the kriging interval and of GapCal in one setting.

    Returns:
        (kriging interval, GapCal, problems). Both records: e20_report.summarize keys, share_ge90 / share_ge89,
        cov_pooled_lo / cov_pooled_hi (e19 bootstrap, fractions), rule R diff_*; the kriging interval also
        pooled_diff_pp / _lo_pp / _hi_pp (e19: its pooled coverage minus GapCal's, percentage points),
        nominal_and_sharper (1.0 / 0.0), boot_b, boot_seed.
    """
    probs: list[str] = []
    rec = e20r.summarize(rows.k, rows.g, False, rows.drop, None)
    rec["share_ge90"], rec["share_ge89"] = v3._shares_of(rows.k)
    g = e20r.summarize(rows.g, rows.g, True, set(), None)
    g["share_ge90"], g["share_ge89"] = v3._shares_of(rows.g)
    rec |= _diff(rows.k, rows.k_frozen)
    g |= _diff(rows.g, rows.g_frozen)
    seed, _idx, out = e19.analyse(s.e19_label, BASE, {"gapcal": e19_frame(rows.g), K_ROW.key: e19_frame(rows.k)},
                                  "gapcal", b)
    for r, o in ((rec, out[K_ROW.key]), (g, out["gapcal"])):
        if o.get("status") != "ok":
            probs.append(f"{s.key}: e19_weighted_coverage.analyse status {o.get('status')} (missing "
                         f"{o.get('missing')}, extra {o.get('extra')})")
            r["cov_pooled_lo"] = r["cov_pooled_hi"] = NAN
            continue
        d = abs(float(o["cov_pooled"]) - r["cov_pooled"])  # type: ignore[arg-type]
        if not d <= 1e-12:
            probs.append(f"{s.key}: pooled coverage of e19 {o['cov_pooled']!r} and of summarize {r['cov_pooled']!r}")
        r["cov_pooled_lo"], r["cov_pooled_hi"] = float(o["cov_lo"]) / 100.0, float(o["cov_hi"]) / 100.0  # type: ignore[arg-type]
    ok = out[K_ROW.key].get("status") == "ok"
    rec["pooled_diff_pp"] = float(out[K_ROW.key]["diff_pp"]) if ok else NAN  # type: ignore[arg-type]
    rec["pooled_diff_lo_pp"] = float(out[K_ROW.key]["diff_lo"]) if ok else NAN  # type: ignore[arg-type]
    rec["pooled_diff_hi_pp"] = float(out[K_ROW.key]["diff_hi"]) if ok else NAN  # type: ignore[arg-type]
    hi = rec["ratio_hi"]
    rec["nominal_and_sharper"] = float(rec["nominal"] == 1.0 and rec["judged"] == 1.0 and math.isfinite(hi)
                                       and hi < 1.0)
    rec["boot_b"], rec["boot_seed"] = float(b), float(seed)
    want = set(rows.expected)
    for name, r0 in (("kriging interval", rows.k), ("GapCal", rows.g)):
        have = {int(d) for d in r0["deploy"]} if len(r0) else set()
        if have != want:
            probs.append(f"{s.key}: {name} has deployments {sorted(have ^ want)} off the {len(want)} expected")
    if s.protocol == ROLL and set(rows.keep) != want:
        probs.append(f"{s.key}: rule R pooled {len(rows.keep)} of {len(want)} deployments")
    return rec, g, probs


# ----------------------------------------------------------------------------- checks against stored numbers


def _num(x: object) -> float:
    """float of a stored value ("True" / "False" as 1 / 0; NaN for blanks and text)."""
    if isinstance(x, str):
        s = x.strip().lower()
        if s in ("true", "false"):
            return 1.0 if s == "true" else 0.0
        try:
            return float(s)
        except ValueError:
            return NAN
    if x is None:
        return NAN
    try:
        return float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return NAN


def same_written(mine: object, theirs: object, tol: float = TOL, fmt: str | None = FMT) -> bool:
    """mine written as the file writes it (fmt; None: full precision) equals theirs within tol (both NaN: equal)."""
    a, o = _num(mine), _num(theirs)
    if math.isnan(a) or math.isnan(o):
        return math.isnan(a) and math.isnan(o)
    w = float(fmt % a) if fmt and math.isfinite(a) else a
    return w == o or abs(w - o) <= tol


FILE_FMT: dict[str, str | None] = {"cells_admin.csv": FMT, "cells_v46.csv": FMT, "cells_conf.csv": None,
                                   "E19_weighted_coverage.csv": None}  # float format the file was written with
GAPCAL_STATS: tuple[str, ...] = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "share_ge90",
                                 "share_ge89")


def _one_line(df: pd.DataFrame, **eq: str) -> pd.Series | None:
    sel = np.ones(len(df), dtype=bool)
    for k, v in eq.items():
        sel &= (df[k].astype(str) == v).to_numpy()
    return df[sel].iloc[0] if int(sel.sum()) == 1 else None


def check_gapcal(gapcal: Mapping[str, Mapping[str, float]], paths: Paths) -> tuple[list[str], list[str]]:
    """GapCal's numbers of every setting against the stored ones.

    Six administrative blocks (frozen): cells_admin.csv (GAPCAL_STATS) and E19_weighted_coverage.csv (pooled coverage,
    its bootstrap interval, pairs). Synthetic gaps: cells_conf.csv (ours gam_t_global). EEA (frozen) and rule R:
    cells_v46.csv (GAPCAL_STATS, pairs, pooled coverage; rule R also the paired difference R - frozen).

    Returns:
        (one line per file, problems).
    """
    ca, cc = pd.read_csv(paths.cells_admin), pd.read_csv(paths.cells_conf, dtype={"year": str})
    c46, w19 = pd.read_csv(paths.cells_v46), pd.read_csv(paths.e19_csv)
    n = {"cells_admin.csv": 0, "E19_weighted_coverage.csv": 0, "cells_conf.csv": 0, "cells_v46.csv": 0}
    probs: list[str] = []

    def cmp(file: str, what: str, line: pd.Series | None, pairs: Sequence[tuple[str, object]]) -> None:
        if line is None:
            probs.append(f"{file}: no single line for {what}")
            return
        for col, mine in pairs:
            n[file] += 1
            if not same_written(mine, line[col], TOL, FILE_FMT[file]):
                probs.append(f"{file} {what} {col}: here {mine!r}, there {line[col]!r}")

    for s in SETTINGS:
        g = gapcal[s.key]
        base_pairs = [(k, g[k]) for k in GAPCAL_STATS]
        if s.protocol == FROZEN and s.split == ADMIN and not s.data.startswith("eea"):
            cmp("cells_admin.csv", s.key, _one_line(ca, block=s.table_set, base=BASE, row="gapcal"), base_pairs)
            cmp("E19_weighted_coverage.csv", s.key, _one_line(w19, block=s.table_set, base=BASE, row="gapcal"),
                [("n_deploy", g["n_deploy"]), ("n_pairs", g["n_pairs"]), ("cov_pooled", g["cov_pooled"]),
                 ("cov_lo_pct", 100.0 * g["cov_pooled_lo"]), ("cov_hi_pct", 100.0 * g["cov_pooled_hi"])])
        elif s.protocol == FROZEN and s.split != ADMIN:
            cmp("cells_conf.csv", s.key, _one_line(cc, year=s.year, split=s.split, base=BASE, source="ours",
                                                   method=v3.MSTAR.synth_variant, score="abs", predictor=BASE),
                base_pairs)
        else:
            extra = [("n_pairs", g["n_pairs"]), ("cov_pooled", g["cov_pooled"])]
            if s.protocol == ROLL:
                extra += [(k, g[k]) for k in ("diff_pp", "diff_lo_pp", "diff_hi_pp")]
            cmp("cells_v46.csv", s.key, _one_line(c46, set=s.table_set, base=BASE, row="gapcal",
                                                  protocol=s.protocol), [*base_pairs, *extra])
    lines = [f"`{f}`: {k} GapCal values compared; written in the format of that file ({FILE_FMT[f] or 'full precision'}), differences ≤ 1e-9, all consistent"
             for f, k in n.items()]
    return lines, probs


# ----------------------------------------------------------------------------- compute


@dataclass
class Report:
    """Everything the outputs need.

    Attributes:
        acceptance: Items 0a-0d.
        records: Setting key -> numbers of the kriging interval (record()).
        gapcal: Setting key -> GapCal's numbers.
        keep: Setting key -> deployments pooled under rule R.
        n_excluded: Setting key -> deployments left out of the pairing.
        checks: Lines of the passed checks.
        problems: Failures (fatal).
        reads: What was read.
    """

    acceptance: Acceptance
    records: dict[str, dict[str, float]] = field(default_factory=dict)
    gapcal: dict[str, dict[str, float]] = field(default_factory=dict)
    keep: dict[str, list[int]] = field(default_factory=dict)
    n_excluded: dict[str, int] = field(default_factory=dict)
    checks: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)


def compute(paths: Paths, b: int = B_BOOT) -> Report:
    """Acceptance, then every setting's numbers, then the checks.

    Args:
        paths: Inputs (absolute).
        b: Bootstrap resamples of the pooled coverage.

    Returns:
        The numbers.

    Raises:
        SelfCheckError: An acceptance item or a check failed (no coverage is read when the acceptance fails).
    """
    acc = accept(paths)
    if acc.problems:
        raise SelfCheckError(f"acceptance failed ({len(acc.problems)}): " + "; ".join(acc.problems[:10]))
    rep = Report(acc)
    for _record in (paths.frozen17, paths.frozen23):
        if not _record.is_file():
            raise SelfCheckError(
                f"freeze record not distributed: {_record.name} is not in this repository (README.md, Frozen records)")
    frozen17 = json.loads(paths.frozen17.read_text(encoding="utf-8"))
    frozen23 = json.loads(paths.frozen23.read_text(encoding="utf-8"))
    cache: dict[str, Loaded] = {}
    for s in SETTINGS:
        logger.info("setting %s", s.key)
        ck = f"dev|{s.dataset}" if s.section == "dev" else s.data
        if ck not in cache:
            cache[ck] = load_frozen(s, paths, frozen17, frozen23)
            rep.reads += cache[ck].reads
        ld = cache[ck]
        rows = frozen_rows(s, ld) if s.protocol == FROZEN else rule_r_rows(s, paths, frozen17, frozen23, ld)
        if s.protocol == ROLL:
            rep.reads += rows.reads
        rec, g, probs = record(s, rows, b)
        rep.records[s.key], rep.gapcal[s.key], rep.keep[s.key] = rec, g, list(rows.keep)
        rep.n_excluded[s.key] = len(rows.drop)
        rep.problems += probs
    lines, probs = check_gapcal(rep.gapcal, paths)
    rep.checks += lines
    rep.problems += probs
    if rep.problems:
        raise SelfCheckError(f"{len(rep.problems)} check failures: " + "; ".join(rep.problems[:10]))
    rep.checks.append("In every setting, the deployment sets of the kriging variance interval and of GapCal equal the expected deployments ("
                      + ", ".join(f"{s.key} {s.n_expected}" for s in SETTINGS) + "); the deployments of rule R with the five segments pooled are also complete.")
    rep.checks.append("Coverage pooled over all readings: the values of `e19_weighted_coverage.analyse` "
                      "and `e20_report.summarize`'s `cov_pooled` differ by ≤ 1e-12, one by one.")
    return rep


# ----------------------------------------------------------------------------- outputs

CSV_COLUMNS = ["setting", "name", "section", "protocol", "data", "dataset", "split", "n_expected", "n_deploy",
               "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "share_ge90", "share_ge89", "inf_share", "judged",
               "width_mean", "is_mean", "ratio_gm", "ratio_lo", "ratio_hi", "ratio_n", "ratio_excluded", "n_pairs",
               "cov_pooled", "cov_pooled_lo", "cov_pooled_hi", "pooled_diff_pp", "pooled_diff_lo_pp",
               "pooled_diff_hi_pp", "diff_pp", "diff_lo_pp", "diff_hi_pp", "diff_n", "nominal_and_sharper",
               "gapcal_source", "gapcal_n_deploy", "gapcal_cov_mean", "gapcal_cov_lo", "gapcal_cov_hi",
               "gapcal_nominal", "gapcal_below85", "gapcal_share_ge90", "gapcal_cov_pooled", "gapcal_cov_pooled_lo",
               "gapcal_cov_pooled_hi", "gapcal_diff_pp", "boot_b", "boot_seed"]
_RENAME = {"width_mean": "width", "is_mean": "is"}


def gapcal_source(s: Setting) -> str:
    """Group and variant of GapCal in a setting."""
    m = e23.GAPCAL if s.data.startswith("eea") else v3.MSTAR
    return f"{m.admin_group}/{m.variant}" if s.split == ADMIN else f"{m.synth_source}/{m.synth_variant}"


def csv_frame(rep: Report) -> pd.DataFrame:
    """evidence/E25_krigvar.csv: one line per setting (coverages and shares as fractions)."""
    out = []
    for s in SETTINGS:
        r, g = rep.records[s.key], rep.gapcal[s.key]
        line: dict[str, object] = {"setting": s.key, "name": s.name, "section": s.section, "protocol": s.protocol,
                                   "data": s.data, "dataset": s.dataset, "split": s.split, "n_expected": s.n_expected}
        line |= {c: r.get(_RENAME.get(c, c), NAN) for c in CSV_COLUMNS[8:36]}
        line["nominal_and_sharper"] = bool(r["nominal_and_sharper"] == 1.0)
        line["gapcal_source"] = gapcal_source(s)
        line |= {c: g.get(c.removeprefix("gapcal_"), NAN) for c in CSV_COLUMNS[38:49]}
        line["boot_b"], line["boot_seed"] = int(r["boot_b"]), int(r["boot_seed"])
        out.append(line)
    return pd.DataFrame(out, columns=CSV_COLUMNS)


def _p(x: object, nd: int = 2) -> str:
    v = _num(x)
    return f"{100.0 * v:.{nd}f}" if math.isfinite(v) else "—"


def _civ(r: Mapping[str, float], m: str, lo: str, hi: str, scale: float = 100.0, nd: int = 2) -> str:
    def f(x: float) -> str:
        return f"{scale * x:.{nd}f}" if math.isfinite(x) else "—"
    s = f(_num(r.get(m, NAN)))
    a, b = _num(r.get(lo, NAN)), _num(r.get(hi, NAN))
    return s + (f" [{f(a)}, {f(b)}]" if math.isfinite(a) and math.isfinite(b) else "")


def _yn(x: object) -> str:
    v = _num(x)
    return "—" if math.isnan(v) else ("yes" if v == 1.0 else "no")


def md_line(s: Setting, r: Mapping[str, float], g: Mapping[str, float], n_ex: int) -> str:
    """One line of the md table."""
    ratio = _civ(r, "ratio_gm", "ratio_lo", "ratio_hi", 1.0, 3) + f" ({int(_num(r['ratio_n']))}; excluded {n_ex})"
    diff = _civ(r, "diff_pp", "diff_lo_pp", "diff_hi_pp", 1.0, 2) if s.protocol == ROLL else ""
    return (f"| {SECTION_NAMES[s.section]} | {s.name} | {int(_num(r['n_deploy']))} | "
            f"{_civ(r, 'cov_mean', 'cov_lo', 'cov_hi')} | {_yn(r['nominal'])} | {_p(r['below85'])} | "
            f"{_p(r['share_ge90'])} | {_p(r['inf_share'])} | {_yn(r['judged'])} | {ratio} | "
            f"{_civ(r, 'cov_pooled', 'cov_pooled_lo', 'cov_pooled_hi')} | {diff} | "
            f"{_civ(g, 'cov_mean', 'cov_lo', 'cov_hi')} ({_yn(g['nominal'])}) | "
            f"{_civ(g, 'cov_pooled', 'cov_pooled_lo', 'cov_pooled_hi')} | "
            f"{'True' if r['nominal_and_sharper'] == 1.0 else 'False'} |")


MD_HEAD = ("| section | setting | deployments | coverage % [t 95%] | nominal | <85% | ≥90% | unbounded "
           "% | judged | ratio ÷ GapCal [95%] (pairs; excluded) | coverage pooled over all readings % "
           "[95%] | R − frozen, percentage points [95%] | GapCal coverage % [t 95%] (nominal) | GapCal "
           "coverage pooled over all readings % [95%] | nominal_and_sharper |")


def report_md(rep: Report, command: str, stamp: str) -> str:
    """evidence/E25_krigvar.md: acceptance, one line per setting, nominal_and_sharper, checks, reads."""
    L = [f"# E25 kriging variance interval (Kriging interval, `krig_int`): the numbers ({stamp})", "",
         (f"Generating command: `{command}`. Numbers only, no interpretation. Design: `plan/E25_krigvar_design.md` (sections 1–3, "
          "section 6); driver `code/e25_krigvar.py`, output `runs/e25_krigvar/` (the batch rerun with the covariance parameters "
          "recorded by the cheap group). A competitor added after the confirmation, not in the competitor list of E5."), "",
         ("Convention: kriging predictor (`krg`). Coverages, shares and unbounded shares are % (two decimals); coverage [t 95%] is the deployment mean and t interval; nominal = "
          "deployment mean ≥ 89% and upper end of the interval ≥ 90%; judged = deployment mean of the share of unbounded pairs ≤ 5% and finite interval score; ratio = geometric "
          "mean of the per-deployment interval-score ratios kriging variance interval ÷ GapCal [t 95%] (pairs; deployments excluded because the target sets differ); coverage "
          f"pooled over all readings = Σn·cov / Σn, the interval is the deployment bootstrap of `e19_weighted_coverage` (B {B_BOOT}, with the deployments of GapCal as units); R − "
          "frozen = deployment mean [t 95%] of the difference between the coverage under rule R and under the frozen protocol on the same deployment. nominal_and_sharper = nominal "
          "and judged and upper end of the ratio interval < 1. Source of GapCal: administrative hold-outs `e17fam/gam_t_global_f01`, synthetic gaps `ours/gam_t_global` (convention "
          "of `paper_tables_v3`, `paper_tables_v46`); under rule R both pool segments 2–6. All numbers are also in `E25_krigvar.csv` (decimals) in the same directory."), "",
         "## 0. Acceptance (design section 6; coverage is read only after all four items pass)", ""]
    names = {"0a": "0a pool logs", "0b": "0b sampled recomputation", "0c": "0c check against existing outputs", "0d": "0d deploy.csv"}
    for k, lines in rep.acceptance.lines.items():
        L += [f"### {names[k]}", "", *[f"- {x}" for x in lines], ""]
    L += ["Conclusion: all four items passed.", "", "## 1. One row per setting", "", MD_HEAD, "|" + "---|" * 15]
    for s in SETTINGS:
        L.append(md_line(s, rep.records[s.key], rep.gapcal[s.key], rep.n_excluded[s.key]))
    hits = [s for s in SETTINGS if rep.records[s.key]["nominal_and_sharper"] == 1.0]
    L += ["", "## 2. Settings with nominal_and_sharper true", ""]
    L += [f"- {SECTION_NAMES[s.section]} · {s.name}" for s in hits] or ["none"]
    L += ["", "## 3. Checks (all passed; if any item fails, the script ends with exit code 3 and writes nothing)", "", *[f"- {x}" for x in rep.checks],
          "", "## 4. Inputs read", "", *rep.reads, ""]
    return "\n".join(L)


def write(rep: Report, out_dir: Path, command: str, stamp: str) -> list[Path]:
    """Write E25_krigvar.csv and E25_krigvar.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p, md_p = out_dir / "E25_krigvar.csv", out_dir / "E25_krigvar.md"
    csv_frame(rep).to_csv(csv_p, index=False, float_format=FMT)
    md_p.write_text(report_md(rep, command, stamp), encoding="utf-8")
    return [csv_p, md_p]


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 2 a forbidden input; 3 an acceptance item or a check failed (nothing written).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    d = Paths()
    for name, val in d.__dict__.items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=Path, default=val)
    ap.add_argument("--b", type=int, default=B_BOOT, help="bootstrap resamples of the pooled coverage")
    ap.add_argument("--out-dir", type=Path, default=Path("evidence"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/e25_report.py", *(argv if argv is not None else sys.argv[1:])])
    paths = Paths(**{k: getattr(args, k) for k in d.__dict__}).resolved()
    bad = forbidden_inputs(paths)
    if bad:
        logger.error("forbidden inputs (underscore directories): %s", "; ".join(bad))
        return 2
    try:
        rep = compute(paths, args.b)
    except SelfCheckError as exc:
        logger.error("nothing written: %s", exc)
        return 3
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    for p in write(rep, out, command, time.strftime("%Y-%m-%d %H:%M:%S")):
        logger.info("wrote %s", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
