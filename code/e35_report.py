"""E35 report: HCP-R with scores scaled by the kriging standard error, next to GapCal, GapCal-RW and HCP-R.

Read only (plan/E35_hcp_scaled_design.md sections 1-3, 6, 7). The only program run is the reproducibility comparison
code/e23_repro_check.py compare (section 0b), which reads its scratch directory runs/_e35_repro_20261201; this script
itself reads no directory whose name starts with an underscore.

Methods (group e35 of code/e35_hcp_scaled.py, kriging predictor only, targets.csv layout of the e17fam group, read
with the e17fam loaders and renamed e35): hcp_ks = V1 "HCP-R (scaled)" (HCP-R's mask weights on |y - f| / sigma_OK),
reg_ks = V2 "regions, kriging SE" (GapCal's per-unit weights on the same scores). References, e17fam group, kriging
base: GapCal (gam_t_global_f01), GapCal-RW (gam_t_global_f01_gw), HCP-R (hcp_jk); Split CP as in the paper's tables:
scp_b of the cheap group on EEA 2024 under the frozen protocol, loo_global_sc of the e17fam group (E31's Split CP) on
EEA 2025 under rule R.

Section 0, acceptance (nothing else is read unless every item passes; exit 3 otherwise):
0a every job of cloud_status/jobs_e35.txt started once in logs/pool_local_e35.out and ended "attempt 1 exit 0"
   (e25_report.accept_pool; the job's command is run && check && xcheck [&& e20_timeorder.py check]);
0b code/e23_repro_check.py compare of the four jobs of plan/E35_repro_jobs.txt, run here, prints
   "4 of 4 jobs reproduce; 0 do not" and exits 0;
0c every output directory of the job list: deploy.csv with pred_check_units and pred_check_targets identical and
   n_var_negative 0; failures.csv without data rows; targets.csv and selfcheck.csv present; cov_source counted.

Numbers (kriging predictor), by the functions of the frozen scripts (imported, not changed):
1. Frozen protocol, administrative hold-outs: AQS 2024, AQS 2022, AURN 2024, EEA 2024, EEA 2025 and the development
   sets AQI-437, AQS 2023, AURN 2023. Rows: e17_conf_report.load_year / load_group, e20_report.line_rows without the
   validity filter (paper_tables_v46.frozen_records); e20_report.summarize (deployments, deployment-mean coverage with
   t 95% interval, nominal, share below 85%, unbounded share, judged, ratio to GapCal), paper_tables_v3._shares_of;
   coverage of all readings by e19_weighted_coverage.analyse (B 10000, GapCal's deployments as units, seed of the
   E25 label of the setting), as e25_report.
2. Paired interval-score ratios, e17_conf_report.ratio (geometric mean, t 95% interval of the logs), to GapCal,
   GapCal-RW and HCP-R. Pairing exclusions: e35 deployments whose target set differs from GapCal's
   (e11_vs_opponents.target_set_check, as load_year does for the cheap and heavy groups); the cheap rows keep
   load_year's exclusions; e17fam rows none.
3. Rule R (AQS 2024, AQS 2022, AURN 2024, EEA 2024: blocks R_b2..R_b6 as E25; EEA 2025 as E31): e20_report.analyse on
   the e17fam rows plus the e35 rows under paper_tables_v46.rows_switched, the code path of Table IV's Roll. column
   (paper_tables_v46.load_e17_set / load_e23_set, e31_report.load); Roll. = analyse's R record cov_mean. Ratios on
   the rows pooled by e20_report.pool_blocks over analyse's deployments (e31_report.pooled), e17_conf_report.ratio.
   Per block: EEA 2024 as tab_eea_months.tex (paper_tables_e24.check_block_dirs, read_variants,
   e23_indep_check.t_interval, fmt_cov's nominal rule); EEA 2025 as e31_report.per_block.
4. EEA 2024 (frozen protocol) and EEA 2025 (rule R): Split CP, HCP-R, GapCal-RW, GapCal, hcp_ks, reg_ks with nominal,
   judged and the ratios to GapCal and HCP-R.

Checks (exit 3, nothing written): the reference rows equal the stored numbers (paper/tables/v3/cells_v46.csv frozen
and R, cells_admin.csv, evidence/E31_eea2025_R.csv including GapCal-RW / HCP-R = 0.83, evidence/E25_krigvar.csv for
GapCal's coverage of all readings, tab_eea_months.tex for the per-block cells); analyse's frozen numbers equal the
frozen-protocol summaries; every method has every expected deployment; rule R pools every deployment; e19's pooled
coverage equals summarize's.

Outputs: evidence/E35_hcp_scaled.csv (long: setting x method x statistic; coverages and shares as fractions, %.10g)
and evidence/E35_hcp_scaled.md (acceptance, numbers, checks, inputs with sha256). Numbers only, no reading.

Run (from the project root):
    .venv/bin/python -I code/e35_report.py

"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_vs_opponents as vo
import e17_conf_report as cr
import e19_weighted_coverage as e19
import e20_report as e20r
import e23_conf_report as e23
import e23_indep_check as ic
import e25_report as e25r
import e31_report as e31r
import paper_tables_e24 as pe24
import paper_tables_v3 as v3
import paper_tables_v46 as pt

__all__ = ["FROZEN_SETTINGS", "NEW", "ROLL_SETTINGS", "Paths", "Report", "SelfCheckError", "accept", "compute",
           "csv_frame", "main", "report_md"]

logger = logging.getLogger(__name__)

Rec = dict[str, float]
NAN = float("nan")
BASE = "krg"
ADMIN = "admin"
FROZEN, ROLL = "frozen", "R"
B_BOOT = e19.B_DEFAULT  # 10000
FMT = "%.10g"
TOL = 1e-9
R_TAGS: tuple[str, ...] = pt.R_TAGS  # R_b2 .. R_b6
GROUP = "e35"
V1 = v3.AdminRow("hcp_ks", "HCP-R (scaled)", 4, GROUP, "hcp_ks", "abs", "base", False)
V2 = v3.AdminRow("reg_ks", "regions, kriging SE", 4, GROUP, "reg_ks", "abs", "base", False)
NEW: tuple[v3.AdminRow, ...] = (V1, V2)
G_ROW, W_ROW, H_ROW = pt.ROW[pt.REF], pt.ROW[pt.GW], pt.ROW["hcp"]  # e17fam gapcal, gam_t_global_f01_gw, hcp_jk
REFS: tuple[v3.AdminRow, ...] = (G_ROW, W_ROW, H_ROW)
SCP_CHEAP = pt.ROW["scp_b"]  # Split CP of Table IV (cheap group)
SCP_FAM = e31r.SCP  # Split CP of E31 (loo_global_sc, e17fam group)
DENOMS: tuple[tuple[str, v3.AdminRow], ...] = (("G", G_ROW), ("W", W_ROW), ("H", H_ROW))
NAMES = {G_ROW.key: "GapCal", W_ROW.key: "GapCal-RW", H_ROW.key: "HCP-R", SCP_CHEAP.key: "Split CP",
         SCP_FAM.key: "Split CP", V1.key: "HCP-R (scaled) [hcp_ks]", V2.key: "regions, kriging SE [reg_ks]"}

_E25 = {s.key: s for s in e25r.SETTINGS}
EEA2025_R = e25r.Setting("eea2025_R", "EEA 2025 (countries)", "rule_r", ROLL, "eea2025", "aqs_pm25", ADMIN, 23,
                         "eea2025", "eea2025_R")
FROZEN_SETTINGS: tuple[e25r.Setting, ...] = tuple(_E25[k] for k in (
    "aqs_2024", "aqs_2022", "aurn_2024", "eea2024", "eea2025", "aqi437_2023", "aqs_2023", "aurn_2023"))
ROLL_SETTINGS: tuple[e25r.Setting, ...] = (*(_E25[k] for k in ("aqs_2024_R", "aqs_2022_R", "aurn_2024_R",
                                                                 "eea2024_R")), EEA2025_R)
SECTION_NAMES = {**e25r.SECTION_NAMES, "rule_r": "rule R"}


def frozen_specs(s: e25r.Setting) -> tuple[v3.AdminRow, ...]:
    """Rows computed in a frozen-protocol setting (Split CP of the cheap group on EEA 2024 only)."""
    return (*((SCP_CHEAP,) if s.key == "eea2024" else ()), *REFS, *NEW)


def roll_specs(s: e25r.Setting) -> tuple[v3.AdminRow, ...]:
    """Rows of the rule-R analysis of a setting (E31's Split CP on EEA 2025 only)."""
    return (*((SCP_FAM,) if s.key == EEA2025_R.key else ()), *REFS, *NEW)


class SelfCheckError(RuntimeError):
    """An acceptance item or a check failed; nothing is written."""


@dataclass(frozen=True)
class Paths:
    """Every input (relative paths are taken from the project root)."""

    frozen17: Path = Path("evidence/E17_frozen.json")
    frozen23: Path = Path("evidence/E23_frozen.json")
    e35: Path = Path("runs/e35_hcp_scaled")
    conf_runs: Path = Path("runs/e17_conf")
    e20_runs: Path = Path("runs/e20_time")
    e23_runs: Path = Path("runs/e23_eea")
    e31_runs: Path = Path("runs/e31_eea2025_R")
    dev_fam: Path = Path("runs/e17_dev/fam")
    cells_admin: Path = Path("paper/tables/v3/cells_admin.csv")
    cells_v46: Path = Path("paper/tables/v3/cells_v46.csv")
    months_tex: Path = Path("paper/tables/v3/tab_eea_months.tex")
    e25_csv: Path = Path("evidence/E25_krigvar.csv")
    e31_csv: Path = Path("evidence/E31_eea2025_R.csv")
    jobs: Path = Path("cloud_status/jobs_e35.txt")
    pool_log: Path = Path("logs/pool_local_e35.out")
    repro_jobs: Path = Path("plan/E35_repro_jobs.txt")
    repro_log: Path = Path("logs/e35_repro_run_20261201.log")
    repro_scratch: Path = Path("runs/_e35_repro_20261201")  # read by e23_repro_check.py compare only

    def resolved(self) -> Paths:
        """The same paths made absolute against the project root."""
        return Paths(**{k: (v if v.is_absolute() else ROOT / v) for k, v in self.__dict__.items()})


def forbidden_inputs(paths: Paths) -> list[str]:
    """Inputs read by this script under a directory whose name starts with an underscore (repro_scratch exempt)."""
    bad = []
    for name, p in paths.__dict__.items():
        r = p.resolve()
        if name != "repro_scratch" and r.is_relative_to(ROOT) and any(
                x.startswith("_") for x in r.relative_to(ROOT).parts):
            bad.append(f"--{name.replace('_', '-')} {p}")
    return bad


# ----------------------------------------------------------------------------- inputs read (for the sha256 list)


@dataclass
class Reads:
    """What was read: block directories of the run groups, single files, and lines for the md."""

    dirs: dict[Path, None] = field(default_factory=dict)
    files: dict[Path, None] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)

    def group(self, label: str, groups: Mapping[str, cr.GroupRuns]) -> None:
        """Record the block directories of every group and one md line."""
        parts = []
        for g, gr in groups.items():
            self.dirs.update(dict.fromkeys(gr.dirs))
            root = cr.rel(Path(gr.dirs[0]).parent) if gr.dirs else "—"
            parts.append(f"{g} {len(gr.dirs)} blocks (`{root}`)")
        self.lines.append(f"- {label}: " + "; ".join(parts))

    def file(self, *ps: Path | str) -> None:
        """Record single files."""
        for p in ps:
            self.files[cr.resolve(str(p)) if not Path(p).is_absolute() else Path(p)] = None


BLOCK_FILES = ("targets.csv", "deploy.csv", "metrics.csv", "sites.csv", "failures.csv", "e20_time.json")


def dir_digests(dirs: Sequence[Path]) -> list[tuple[str, int, int, str]]:
    """Per parent directory: (path, blocks, files, sha256 of the lines "relpath<TAB>sha256" of BLOCK_FILES, sorted)."""
    by_parent: dict[Path, list[Path]] = {}
    for d in dirs:
        by_parent.setdefault(Path(d).parent, []).append(Path(d))
    out = []
    for parent in sorted(by_parent):
        h, n = hashlib.sha256(), 0
        for d in sorted(set(by_parent[parent])):
            for name in BLOCK_FILES:
                f = d / name
                if f.is_file():
                    h.update(f"{cr.rel(f)}\t{cr.sha256_file(f)}\n".encode())
                    n += 1
        out.append((cr.rel(parent), len(set(by_parent[parent])), n, h.hexdigest()))
    return out


# ----------------------------------------------------------------------------- section 0: acceptance


@dataclass
class Acceptance:
    """Items 0a-0c: md lines per item, counts for the csv, and the problems (any problem fails)."""

    lines: dict[str, list[str]] = field(default_factory=dict)
    counts: dict[str, float] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


REPRO_LINE = re.compile(r"^(SAME(?: \(see notes\))?|DIFFER\S*|MISSING\S*)\t(\S+)\t(\d+) files byte-identical "
                        r"\(([^)]*)\)")


def accept_repro(paths: Paths) -> tuple[list[str], dict[str, float], list[str]]:
    """0b: run e23_repro_check.py compare on the jobs of plan/E35_repro_jobs.txt (scratch runs/_e35_repro_20261201).

    Returns:
        (md lines, counts, problems).
    """
    ids = [ln.strip() for ln in paths.repro_jobs.read_text(encoding="utf-8").splitlines()
           if ln.strip() and not ln.startswith("#")]
    cmd = [sys.executable, "-I", "code/e23_repro_check.py", "compare", *ids, "--jobs", cr.rel(paths.jobs),
           "--official-root", cr.rel(paths.e35) + "/", "--official-log", "logs/e35_", "--scratch",
           cr.rel(paths.repro_scratch)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    out = p.stdout.splitlines()
    summary = f"{len(ids)} of {len(ids)} jobs reproduce; 0 do not"
    probs: list[str] = []
    if p.returncode != 0:
        probs.append(f"0b: compare exit {p.returncode}: {p.stderr[-300:]}")
    if summary not in out:
        probs.append(f"0b: no line {summary!r} in the compare output")
    per = []
    for j in ids:
        hit = [m for ln in out if (m := REPRO_LINE.match(ln)) and m.group(2) == j]
        if len(hit) != 1 or not hit[0].group(1).startswith("SAME"):
            probs.append(f"0b: {j}: {[h.group(0) for h in hit]}")
            continue
        per.append(f"`{j}`: {hit[0].group(1)}, {hit[0].group(3)} files identical byte for byte ({hit[0].group(4)})")
    notes = [ln.strip() for ln in out if ln.startswith("    note ")]
    runlog = paths.repro_log.read_text(encoding="utf-8").splitlines() if paths.repro_log.is_file() else []
    n_run0 = sum(bool(re.match(rf"^{re.escape(j)}\texit 0\t", ln)) for j in ids for ln in runlog)
    if n_run0 != len(ids):
        probs.append(f"0b: run log {cr.rel(paths.repro_log)}: {n_run0} of {len(ids)} jobs with exit 0")
    lines = [(f"The {len(ids)} jobs chosen beforehand (`{cr.rel(paths.repro_jobs)}`, written before the batch run) were recomputed in `{cr.rel(paths.repro_scratch)}`"
              f"; the run log `{cr.rel(paths.repro_log)}` has {n_run0} lines `exit 0`. This script repeats the comparison when it runs: "
              f"`{shlex.join(['.venv/bin/python', *cmd[1:]])}`, exit code {p.returncode}, last line “{out[-1] if out else ''}”."),
             *per, *(f"note of compare: {n} (not counted as a difference)" for n in notes)]
    counts = {"repro_jobs": float(len(ids)), "repro_same": float(len(per)), "repro_exit": float(p.returncode)}
    return lines, counts, probs


def accept_outputs(paths: Paths) -> tuple[list[str], dict[str, float], list[str]]:
    """0c: deploy.csv, failures.csv, targets.csv and selfcheck.csv of every output directory of the job list.

    Returns:
        (md lines, counts, problems).
    """
    outs = [m.group(1) for ln in paths.jobs.read_text(encoding="utf-8").splitlines()
            if (m := e25r.OUT_DIR.search(ln))]
    probs: list[str] = []
    parts, n_fail_rows, n_missing = [], 0, 0
    for o in outs:
        d = ROOT / o
        if not all((d / f).is_file() for f in ("deploy.csv", "failures.csv", "targets.csv", "selfcheck.csv")):
            n_missing += 1
            probs.append(f"0c: {o}: a file is missing")
            continue
        parts.append(pd.read_csv(d / "deploy.csv", dtype={"cov_source": str}))
        n_fail_rows += len(pd.read_csv(d / "failures.csv"))
    dep = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    ok_u = int((dep.get("pred_check_units", pd.Series(dtype=str)).astype(str) == "identical").sum())
    ok_t = int((dep.get("pred_check_targets", pd.Series(dtype=str)).astype(str) == "identical").sum())
    neg = int((pd.to_numeric(dep.get("n_var_negative", pd.Series(dtype=float)), errors="coerce").fillna(-1) != 0).sum())
    src = dep.get("cov_source", pd.Series(dtype=str)).fillna("").astype(str)
    n_local = int((src == "local").sum())
    n_ref = int(src.str.endswith("deploy.csv").sum())
    local_r25 = int(((src == "local") & (dep.get("rule", pd.Series(dtype=str)).astype(str) == "R")).sum())
    if ok_u != len(dep) or ok_t != len(dep) or neg or n_fail_rows or n_missing or not len(dep):
        probs.append(f"0c: {len(dep)} deployments, pred_check_units identical {ok_u}, pred_check_targets identical "
                     f"{ok_t}, n_var_negative != 0 {neg}, failures rows {n_fail_rows}, directories missing a file "
                     f"{n_missing}")
    if n_local + n_ref != len(dep):
        probs.append(f"0c: cov_source neither local nor a reference deploy.csv: {len(dep) - n_local - n_ref}")
    lines = [(f"The {len(outs)} output directories of the job list have `deploy.csv`, `failures.csv`, `targets.csv` and `selfcheck.csv` "
              f"({n_missing} with a file missing); {len(dep)} deployments in all: `pred_check_units` identical in {ok_u}, `pred_check_targets` "
              f"identical in {ok_t}, `n_var_negative` not 0 in {neg}; {n_fail_rows} data rows in the `failures.csv` files together."),
             (f"Source of the covariance `cov_source`: the record of the cheap group (a reference `deploy.csv`) in {n_ref} deployments, fitted locally (`local`) in {n_local} "
              f"(of them {local_r25} under rule R; the departure recorded in design section 7: EEA 2025 under rule R has no cheap group and is fitted locally, as the e17fam group of E31).")]
    counts = {"outputs_dirs": float(len(outs)), "outputs_deployments": float(len(dep)),
              "pred_check_units_identical": float(ok_u), "pred_check_targets_identical": float(ok_t),
              "n_var_negative_nonzero": float(neg), "failures_rows": float(n_fail_rows),
              "cov_source_reference": float(n_ref), "cov_source_local": float(n_local)}
    return lines, counts, probs


def accept(paths: Paths) -> Acceptance:
    """Items 0a-0c (lines, counts and problems)."""
    acc = Acceptance()
    lines, probs = e25r.accept_pool(paths.jobs, paths.pool_log)
    text = paths.jobs.read_text(encoding="utf-8")
    n_chain = {k: text.count(k) for k in ("e35_hcp_scaled.py run ", "e35_hcp_scaled.py check ",
                                          "e35_hcp_scaled.py xcheck ", "e20_timeorder.py check ")}
    lines.append(f"The command of each job is a chain (joined by `&&`); `exit 0` means that every step of the chain passed. In the job list: `run` {n_chain['e35_hcp_scaled.py run ']} "
                 f"times, `check` {n_chain['e35_hcp_scaled.py check ']} times, `xcheck` (against the e17fam group of the same deployment, and against E25 where it exists) "
                 f"{n_chain['e35_hcp_scaled.py xcheck ']} times, `e20_timeorder.py check` of rule R "
                 f"{n_chain['e20_timeorder.py check ']} times.")
    acc.lines["0a"] = lines
    acc.problems += probs
    acc.counts |= dict(zip(("chain_run", "chain_check", "chain_xcheck", "chain_e20_check"),
                           map(float, n_chain.values()), strict=True))
    ends = [m for ln in paths.pool_log.read_text(encoding="utf-8").splitlines() if (m := e25r.POOL_END.search(ln))]
    if ends:
        acc.counts |= dict(zip(("pool_total", "pool_succeeded", "pool_failed", "pool_not_finished"),
                               map(float, ends[-1].groups()), strict=True))
    for key, fn in (("0b", accept_repro), ("0c", accept_outputs)):
        lines, counts, probs = fn(paths)
        acc.lines[key] = lines
        acc.counts |= counts
        acc.problems += probs
    return acc


# ----------------------------------------------------------------------------- reading


@dataclass
class SetFrames:
    """Frozen-protocol per-deployment rows of one setting (vo.COLUMNS + split).

    Attributes:
        frame: Rows of the e17fam group (and of the cheap group on EEA 2024) and of the e35 group (source e35).
        excluded_opp: Deployments left out of the pairing of the cheap rows (load_year).
        excluded_new: e35 deployments whose target set differs from GapCal's.
        n_checked_new: e35 deployments whose target set was compared with GapCal's.
        expected: Deployments of the setting.
    """

    frame: pd.DataFrame
    excluded_opp: set[int]
    excluded_new: set[int]
    n_checked_new: int
    expected: list[int]


def load_new(paths: Sequence[Path], prof: cr.Profile) -> cr.GroupRuns:
    """The e35 outputs read with the e17fam (targets.csv) loader of e17_conf_report; frame source set to e35."""
    gr = cr.load_group("e17fam", list(paths), False, prof)
    if len(gr.frame):
        gr.frame = gr.frame.assign(source=GROUP)
    return gr


def new_exclusions(ref: cr.GroupRuns, new: cr.GroupRuns) -> tuple[set[int], int]:
    """e35 deployments whose target set differs from GapCal's e17fam targets, and the number compared.

    Uses e11_vs_opponents.target_set_check, the function load_year applies to the cheap and heavy groups.
    """
    def admin(t: pd.DataFrame) -> pd.DataFrame:
        return t[t["split"] == ADMIN] if len(t) else t
    rt, nt = admin(ref.targets), admin(new.targets)
    if rt.empty or nt.empty:
        return set(), 0
    ts = vo.target_set_check(rt, [nt])
    return {int(d) for d, ok in zip(ts["deploy"], ts["same"], strict=True) if not ok}, len(ts)


def _concat(*frames: pd.DataFrame) -> pd.DataFrame:
    parts = [f for f in frames if len(f)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=e20r.FRAME_COLS)


def _block(key: str) -> v3.Block:
    return next(b for b in v3.BLOCKS if b.key == key)


def load_frozen(s: e25r.Setting, paths: Paths, frozen17: dict[str, Any], frozen23: dict[str, Any],
                reads: Reads) -> SetFrames:
    """Frozen-protocol rows of a setting: e17fam (+ cheap on EEA 2024) and e35 (runs/e35_hcp_scaled/<data>/e35).

    AQS / AURN: e17_conf_report.load_year with e20_report.year_spec (administrative split, runs/e17_conf); EEA:
    load_year with e23_conf_report.year_dict and GAPCAL (runs/e23_eea); development data: load_group of
    runs/e17_dev/fam per dataset, as e25_report.load_frozen.
    """
    new_root = paths.e35 / s.data / GROUP
    if s.section == "dev":
        block = _block(s.table_set)
        prof = cr.Profile(block.name, block.dataset, ADMIN, block.unit, (), ())
        fam = cr.load_group("e17fam", v3._blocks_of(paths.dev_fam, s.dataset) or [paths.dev_fam], False, prof)
        new = load_new(v3._blocks_of(new_root, s.dataset) or [new_root], prof)
        ex, n = new_exclusions(fam, new)
        reads.group(f"{s.name} frozen protocol", {"e17fam": fam, GROUP: new})
        return SetFrames(_concat(fam.frame, new.frame), set(), ex, n,
                         list(range(cr.ADMIN_BASE, cr.ADMIN_BASE + s.n_expected)))
    groups: tuple[str, ...] = ("e17fam",)
    if s.data.startswith("eea"):
        y, m, runs = e23.year_dict(e25r._year(frozen23, s.data)), e23.GAPCAL, paths.e23_runs
        groups = ("e17fam", "cheap") if s.key == "eea2024" else groups
    else:
        y, m, runs = e20r.year_spec(frozen17, _block(s.table_set)), v3.MSTAR, paths.conf_runs
    yd = cr.load_year(y, groups, m, runs, {})
    new = load_new([new_root], cr.year_profile(y))
    ex, n = new_exclusions(yd.groups["e17fam"], new)
    reads.group(f"{s.name} frozen protocol", {**yd.groups, GROUP: new})
    reads.file(y["units"], y["predictions"])
    return SetFrames(_concat(yd.frame, new.frame), {int(d) for sp, d in yd.excluded if sp == ADMIN}, ex, n,
                     sorted(int(d) for d in yd.units["deploy"]))


# ----------------------------------------------------------------------------- numbers


def drop_of(spec: v3.AdminRow, opp: set[int], new: set[int]) -> set[int]:
    """Pairing exclusions of a row: load_year's for the cheap / heavy rows, the e35 ones for e35, none otherwise."""
    if spec.group in cr.OPP_SOURCE:
        return set(opp)
    return set(new) if spec.group == GROUP else set()


def add_ratios(rec: Rec, key: str, rows: Mapping[str, pd.DataFrame], drop: set[int]) -> None:
    """ratio_<G|W|H>_{gm,lo,hi,n,excluded}: e17_conf_report.ratio of the row over GapCal, GapCal-RW, HCP-R."""
    for tag, den in DENOMS:
        if key == den.key:
            rec |= {f"ratio_{tag}_gm": 1.0, f"ratio_{tag}_lo": NAN, f"ratio_{tag}_hi": NAN, f"ratio_{tag}_n": 0.0,
                    f"ratio_{tag}_excluded": 0.0}
            continue
        iv, n_ex = cr.ratio(rows[key], rows[den.key], drop)
        rec |= {f"ratio_{tag}_gm": float(iv.mean), f"ratio_{tag}_lo": float(iv.lo), f"ratio_{tag}_hi": float(iv.hi),
                f"ratio_{tag}_n": float(iv.n), f"ratio_{tag}_excluded": float(n_ex)}


def frozen_records(s: e25r.Setting, sf: SetFrames) -> tuple[dict[str, Rec], dict[str, pd.DataFrame]]:
    """Frozen-protocol numbers of every row of a setting (as paper_tables_v46.frozen_records) and its rows."""
    specs = frozen_specs(s)
    rows = {sp.key: e20r.line_rows(sf.frame, sp, BASE, valid=False) for sp in specs}
    recs: dict[str, Rec] = {}
    for sp in specs:
        drop = drop_of(sp, sf.excluded_opp, sf.excluded_new)
        rec = e20r.summarize(rows[sp.key], rows[G_ROW.key], sp.key == G_ROW.key, drop, None)
        rec["share_ge90"], rec["share_ge89"] = v3._shares_of(rows[sp.key])
        add_ratios(rec, sp.key, rows, drop)
        recs[sp.key] = rec
    return recs, rows


def add_pooled(label: str, recs: dict[str, Rec], rows: Mapping[str, pd.DataFrame], b: int) -> list[str]:
    """Coverage of all readings with e19_weighted_coverage.analyse (GapCal's deployments as units), as e25_report.

    Sets cov_pooled_lo / cov_pooled_hi (fractions), boot_b and boot_seed of every record; returns the problems
    (e19's point value must equal summarize's cov_pooled within 1e-12).
    """
    per = {k: e25r.e19_frame(rows[k]) for k in recs}
    seed, _idx, out = e19.analyse(label, BASE, per, G_ROW.key, b)
    probs: list[str] = []
    for k, rec in recs.items():
        o = out[k]
        rec["boot_b"], rec["boot_seed"] = float(b), float(seed)
        if o.get("status") != "ok":
            probs.append(f"{label} {k}: e19 status {o.get('status')} (missing {o.get('missing')}, extra "
                         f"{o.get('extra')})")
            rec["cov_pooled_lo"] = rec["cov_pooled_hi"] = NAN
            continue
        if not abs(float(o["cov_pooled"]) - rec["cov_pooled"]) <= 1e-12:  # type: ignore[arg-type]
            probs.append(f"{label} {k}: pooled coverage of e19 {o['cov_pooled']!r}, of summarize {rec['cov_pooled']!r}")
        rec["cov_pooled_lo"] = float(o["cov_lo"]) / 100.0  # type: ignore[arg-type]
        rec["cov_pooled_hi"] = float(o["cov_hi"]) / 100.0  # type: ignore[arg-type]
    return probs


def deploy_problems(label: str, rows: Mapping[str, pd.DataFrame], expected: Sequence[int]) -> list[str]:
    """Rows whose deployment set is not the expected one."""
    want = {int(d) for d in expected}
    out = []
    for k, r in rows.items():
        have = {int(d) for d in r["deploy"]} if len(r) else set()
        if have != want:
            out.append(f"{label} {k}: deployments {sorted(have ^ want)} off the {len(want)} expected")
    return out


def roll_inputs(s: e25r.Setting, paths: Paths, frozen17: dict[str, Any], frozen23: dict[str, Any], sf: SetFrames,
                reads: Reads) -> tuple[e20r.Inputs, v3.Block, set[int], int]:
    """Rule-R inputs of e20_report.analyse: the frozen rows of the setting and, per block, e17fam + e35 rows.

    e17fam per block: runs/e20_time/<tag>/<set>/e17fam (AQS, AURN; e20_report.load_inputs), runs/e23_eea/<tag>/eea2024
    /e17fam (EEA 2024; paper_tables_v46.load_e23_set), runs/e31_eea2025_R/<tag>/eea2025/e17fam (EEA 2025;
    e31_report.load), each read with e17_conf_report.load_year. e35: runs/e35_hcp_scaled/<tag>/<data>/e35.

    Returns:
        (inputs, block of analyse, e35 pairing exclusions united over the blocks, deployments compared).
    """
    if s.data.startswith("eea"):
        spec = {**e25r._year(frozen23, s.data), "rule_r": True}
        y, m, runs, block = e23.year_dict(spec), e23.GAPCAL, paths.e23_runs, e23.block_of(spec)
        r_root, sub = (paths.e23_runs if s.data == "eea2024" else paths.e31_runs), s.data
    else:
        block = _block(s.table_set)
        y, m, runs = e20r.year_spec(frozen17, block), v3.MSTAR, paths.conf_runs
        r_root, sub = paths.e20_runs, cr.run_tag(block.year)
    tags: dict[str, pd.DataFrame] = {}
    excl: dict[str, set[int]] = {}
    ex_new: set[int] = set()
    n_chk = 0
    for t in R_TAGS:
        yd = cr.load_year(y, ("e17fam",), m, runs, {(str(y["year"]), "e17fam"): [r_root / t / sub / "e17fam"]})
        new = load_new([paths.e35 / t / s.data / GROUP], cr.year_profile(y))
        tags[t] = _concat(yd.frame, new.frame)
        excl[t] = {int(d) for sp, d in yd.excluded if sp == ADMIN}
        ex, n = new_exclusions(yd.groups["e17fam"], new)
        ex_new |= ex
        n_chk += n
        reads.group(f"{s.name} {t}", {"e17fam": yd.groups["e17fam"], GROUP: new})
    return e20r.Inputs(sf.frame, set(sf.excluded_opp), pd.DataFrame(), tags, excl, list(sf.expected)), block, ex_new, \
        n_chk


def _same_exact(x: float, y: float) -> bool:
    return (math.isnan(x) and math.isnan(y)) or x == y


def roll_records(s: e25r.Setting, inp: e20r.Inputs, block: v3.Block, ex_new: set[int],
                 frozen: Mapping[str, Rec], b: int) -> tuple[dict[str, Rec], list[str], int]:
    """Rule-R numbers of every row: e20_report.analyse under rows_switched (Table IV's Roll. code path), shares and
    ratios on the rows pool_blocks gives on analyse's deployments, coverage of all readings by e19.

    Records hold analyse's R keys (cov_pooled_lo / hi of analyse renamed e20_cov_pooled_lo / hi), frozen_cov_mean
    (analyse's frozen record), share_ge90 / 89, ratio_<G|W|H>_*, and e19's cov_pooled_lo / hi.

    Returns:
        (row key -> record, problems, frozen values compared with the frozen-protocol summaries).
    """
    specs = roll_specs(s)
    with pt.rows_switched(specs):
        an = e20r.analyse(block, inp, R_TAGS, b)
    probs: list[str] = []
    keep = an.used.get(ROLL, [])
    if [int(d) for d in keep] != sorted(int(d) for d in inp.expected):
        probs.append(f"{s.key}: rule R pools {len(keep)} of {len(inp.expected)} deployments")
    pooled = {sp.key: e20r.pool_blocks([e20r.line_rows(inp.tags[t], sp, BASE) for t in an.r_tags], keep)
              for sp in specs}
    recs: dict[str, Rec] = {}
    n_cmp = 0
    for sp in specs:
        a = an.cells.get((sp.key, BASE, ROLL))
        fa = an.cells.get((sp.key, BASE, FROZEN))
        if not a or not fa:
            probs.append(f"{s.key} {sp.key}: no analyse record")
            continue
        rec = dict(a)
        rec["e20_cov_pooled_lo"], rec["e20_cov_pooled_hi"] = rec.pop("cov_pooled_lo"), rec.pop("cov_pooled_hi")
        rec["frozen_cov_mean"] = float(fa["cov_mean"])
        st = cr.stats(pooled[sp.key])
        if int(st["n_deploy"]) != int(rec["n_deploy"]) or not abs(float(st["cov_mean"]) - rec["cov_mean"]) <= 1e-12:
            probs.append(f"{s.key} {sp.key}: pooled rows n {st['n_deploy']} cov {st['cov_mean']!r}; analyse "
                         f"{rec['n_deploy']} {rec['cov_mean']!r}")
        rec["share_ge90"], rec["share_ge89"] = v3._shares_of(pooled[sp.key])
        drop = set(ex_new) if sp.group == GROUP else set()
        add_ratios(rec, sp.key, pooled, drop)
        if sp.key != G_ROW.key and not all(_same_exact(rec[f"ratio_G_{k}"], rec[f"ratio_{k}"]) for k in ("gm", "lo", "hi")):
            probs.append(f"{s.key} {sp.key}: ratio to GapCal here {rec['ratio_G_gm']!r}, analyse {rec['ratio_gm']!r}")
        f = frozen.get(sp.key)
        if f is not None:
            for k in e20r.SUMMARY_KEYS:
                n_cmp += 1
                if not _same_exact(float(fa[k]), float(f[k])):
                    probs.append(f"{s.key} {sp.key} {k}: analyse frozen {fa[k]!r}, frozen summary {f[k]!r}")
        recs[sp.key] = rec
    probs += add_pooled(s.e19_label, recs, pooled, b)
    if s.key == EEA2025_R.key:
        for sp in specs:  # e31_report.per_block (mean of line_rows per block), kept as fractions
            for t in R_TAGS:
                r = e20r.line_rows(inp.tags[t], sp, BASE)
                recs[sp.key][f"block{e20r.parse_tag(t)[1]}_cov_mean"] = float(r["cov"].mean()) if len(r) else NAN
    return recs, probs, n_cmp


VARIANT_KEY = {"loo_global_sc": SCP_FAM.key, "hcp_jk": H_ROW.key, pe24.GW_VARIANT: W_ROW.key,
               "gam_t_global_f01": G_ROW.key}


def months_tex_cells(path: Path) -> dict[str, list[str]]:
    """Kriging rows of tab_eea_months.tex: variant -> cell strings after the label."""
    out: dict[str, list[str]] = {}
    section = ""
    for ln in path.read_text(encoding="utf-8").splitlines():
        if "Kriging predictor" in ln or "Linear predictor" in ln:
            section = "krg" if "Kriging" in ln else "lr"
            continue
        m = re.match(r"^(.*?) \\\\ % (\S+)\s*$", ln)
        if section == "krg" and m and not ln.startswith("%"):
            out[m.group(2)] = [c.strip() for c in m.group(1).split(" & ")[1:]]
    return out


def months_eea2024(paths: Paths) -> tuple[dict[str, list[tuple[float, float, float]]], list[str], int]:
    """Per-block coverage on EEA 2024 under rule R as tab_eea_months.tex computes it (kriging predictor).

    e35: paper_tables_e24.check_block_dirs and read_variants on runs/e35_hcp_scaled/R_b<k>/eea2024/e35,
    e23_indep_check.t_interval over the 23 countries. References: paper_tables_e24.column_stats on
    runs/e23_eea/R_b<k>/eea2024/e17fam, compared with the cells of tab_eea_months.tex (fmt_cov strings).

    Returns:
        (row key -> [(mean, lo, hi) per block 2..6], problems, cells compared with the table).
    """
    out: dict[str, list[tuple[float, float, float]]] = {}
    probs: list[str] = []
    tex = months_tex_cells(paths.months_tex)
    n_cmp = 0
    for b, header, month in pe24.MONTHS:
        col = pe24.Column("R", b, header, paths.e35 / f"R_b{b}" / "eea2024" / GROUP, month)
        ref = pe24.Column("R", b, header, paths.e23_runs / f"R_b{b}" / "eea2024" / "e17fam", month)
        try:
            pe24.check_block_dirs(col, pe24.N_COUNTRIES)
            st = pe24.column_stats(ref, pe24.N_COUNTRIES)
        except pe24.SelfCheckError as exc:
            probs.append(f"months EEA 2024 block {b}: {exc}")
            continue
        data = pe24.read_variants(col.root, tuple(sp.method for sp in NEW))
        for sp in NEW:
            cell = data.get((BASE, sp.method), {})
            if len(cell) != pe24.N_COUNTRIES:
                probs.append(f"months EEA 2024 block {b} {sp.method}: {len(cell)} deployments")
                continue
            out.setdefault(sp.key, []).append(ic.t_interval([cell[d]["cov"] for d in sorted(cell)]))
        for variant, _name in pe24.METHODS:
            mean, lo, hi = st[(BASE, variant)]
            out.setdefault(VARIANT_KEY[variant], []).append((mean, lo, hi))
            want = tex.get(variant, [""] * 5)[b - 2]
            n_cmp += 1
            if pe24.fmt_cov(mean, hi) != want:
                probs.append(f"months EEA 2024 block {b} {variant}: here {pe24.fmt_cov(mean, hi)!r}, table {want!r}")
    return out, probs, n_cmp


# ----------------------------------------------------------------------------- checks against stored numbers

STORED: tuple[str, ...] = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "share_ge90",
                           "share_ge89", "inf_share", "judged", "width", "is", "ratio_gm", "ratio_lo", "ratio_hi",
                           "ratio_n", "ratio_excluded", "n_pairs", "cov_pooled")
STORED_COL = {"width": "width_mean", "is": "is_mean"}
ROLL_STORED: tuple[tuple[str, str], ...] = (("diff_pp", "diff_pp"), ("diff_lo_pp", "diff_lo_pp"),
                                            ("diff_hi_pp", "diff_hi_pp"), ("diff_n", "diff_n"),
                                            ("e20_cov_pooled_lo", "cov_pooled_lo"),
                                            ("e20_cov_pooled_hi", "cov_pooled_hi"))
E31_FMT = "%.6f"  # float_format of evidence/E31_eea2025_R.csv


@dataclass
class Checker:
    """Value-by-value comparison with stored files: counts and largest raw difference per file, problems."""

    n: dict[str, int] = field(default_factory=dict)
    worst: dict[str, float] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def cmp(self, file: str, fmt: str, what: str, line: pd.Series | None,
            pairs: Sequence[tuple[str, float]]) -> None:
        """Compare (column, value) pairs with one stored line (value written with fmt, then within TOL)."""
        if line is None:
            self.problems.append(f"{file}: no single line for {what}")
            return
        for col, mine in pairs:
            self.n[file] = self.n.get(file, 0) + 1
            if not e25r.same_written(mine, line[col], TOL, fmt):
                self.problems.append(f"{file} {what} {col}: here {mine!r}, there {line[col]!r}")
                continue
            a, o = e25r._num(mine), e25r._num(line[col])
            if math.isfinite(a) and math.isfinite(o):
                self.worst[file] = max(self.worst.get(file, 0.0), abs(a - o))


def _pairs(rec: Mapping[str, float], cols: Sequence[str]) -> list[tuple[str, float]]:
    return [(STORED_COL.get(k, k), rec[k]) for k in STORED if STORED_COL.get(k, k) in cols]


def check_stored(rep: Report, paths: Paths) -> tuple[list[str], list[str]]:
    """The reference rows against the stored numbers.

    Frozen protocol: cells_v46.csv (confirmations, EEA) and cells_admin.csv (development data), STORED; rule R
    (AQS 2024, AQS 2022, AURN 2024, EEA 2024): cells_v46.csv protocol R, STORED plus R - frozen and analyse's bootstrap
    of the coverage of all readings; EEA 2025 rule R: E31_eea2025_R.csv (written %.6f) including per-block coverage
    and Q3 (GapCal-RW / HCP-R); GapCal's coverage of all readings and its e19 interval: E25_krigvar.csv.

    Returns:
        (one line per file, problems).
    """
    ch = Checker()
    c46, ca = pd.read_csv(paths.cells_v46), pd.read_csv(paths.cells_admin)
    k25, e31 = pd.read_csv(paths.e25_csv), pd.read_csv(paths.e31_csv)
    for s in FROZEN_SETTINGS:
        recs = rep.frozen[s.key]
        for sp in frozen_specs(s):
            if sp.group == GROUP:
                continue
            if s.section == "dev":
                ch.cmp("cells_admin.csv", FMT, f"{s.key} {sp.key}",
                       e25r._one_line(ca, block=s.table_set, base=BASE, row=sp.key), _pairs(recs[sp.key], ca.columns))
            else:
                ch.cmp("cells_v46.csv", FMT, f"{s.key} {sp.key} frozen",
                       e25r._one_line(c46, set=s.table_set, base=BASE, row=sp.key, protocol=FROZEN),
                       _pairs(recs[sp.key], c46.columns))
        g = recs[G_ROW.key]
        ch.cmp("E25_krigvar.csv", FMT, s.key, e25r._one_line(k25, setting=s.key),
               [("gapcal_n_deploy", g["n_deploy"]), ("gapcal_cov_mean", g["cov_mean"]),
                ("gapcal_cov_pooled", g["cov_pooled"]), ("gapcal_cov_pooled_lo", g["cov_pooled_lo"]),
                ("gapcal_cov_pooled_hi", g["cov_pooled_hi"])])
    for s in ROLL_SETTINGS:
        recs = rep.roll[s.key]
        if s.key == EEA2025_R.key:
            for sp in (W_ROW, G_ROW, H_ROW, SCP_FAM):
                r = recs[sp.key]
                pairs = [("n_deploy", r["n_deploy"]), ("cov_R", 100 * r["cov_mean"]), ("cov_R_lo", 100 * r["cov_lo"]),
                         ("cov_R_hi", 100 * r["cov_hi"]), ("nominal_R", r["nominal"]), ("judged_R", r["judged"]),
                         ("inf_share_R", r["inf_share"]), ("below85_R", r["below85"]),
                         ("ratio_R_to_GapCal", r["ratio_G_gm"]), ("ratio_R_lo", r["ratio_G_lo"]),
                         ("ratio_R_hi", r["ratio_G_hi"]), ("cov_frozen", 100 * r["frozen_cov_mean"])]
                pairs += [(f"cov_b{b}", 100 * r[f"block{b}_cov_mean"]) for b in e20r.R_BLOCKS_DEFAULT]
                ch.cmp("E31_eea2025_R.csv", E31_FMT, sp.key, e25r._one_line(e31, method=NAMES[sp.key], base=BASE),
                       pairs)
            w = recs[W_ROW.key]
            ch.cmp("E31_eea2025_R.csv", E31_FMT, "Q3 GapCal-RW / HCP-R",
                   e25r._one_line(e31, method=NAMES[W_ROW.key], base=BASE),
                   [("q3_gm", w["ratio_H_gm"]), ("q3_lo", w["ratio_H_lo"]), ("q3_hi", w["ratio_H_hi"])])
            continue
        for sp in REFS:
            r = recs[sp.key]
            ch.cmp("cells_v46.csv", FMT, f"{s.key} {sp.key} R",
                   e25r._one_line(c46, set=s.table_set, base=BASE, row=sp.key, protocol=ROLL),
                   [*_pairs(r, c46.columns), *((col, r[k]) for k, col in ROLL_STORED)])
        g = recs[G_ROW.key]
        ch.cmp("E25_krigvar.csv", FMT, s.key, e25r._one_line(k25, setting=s.key),
               [("gapcal_n_deploy", g["n_deploy"]), ("gapcal_cov_mean", g["cov_mean"]),
                ("gapcal_cov_pooled", g["cov_pooled"]), ("gapcal_cov_pooled_lo", g["cov_pooled_lo"]),
                ("gapcal_cov_pooled_hi", g["cov_pooled_hi"]), ("gapcal_diff_pp", g["diff_pp"])])
    fmts = {"cells_v46.csv": FMT, "cells_admin.csv": FMT, "E25_krigvar.csv": FMT, "E31_eea2025_R.csv": E31_FMT}
    what = {"cells_v46.csv": "GapCal, GapCal-RW and HCP-R on the five data sets under the frozen protocol "
                             "(on EEA 2024 also Split CP), the same three rows on the four sets under rule "
                             "R (with R − frozen and the interval of the pooled coverage that analyse "
                             "computes)",
            "cells_admin.csv": "GapCal, GapCal-RW and HCP-R on the three development data sets",
            "E25_krigvar.csv": "deployments, coverage, coverage of all readings and its e19 interval of GapCal in the 12 administrative hold-out settings of E25 (under rule R also R − frozen)",
            "E31_eea2025_R.csv": "GapCal-RW, GapCal, HCP-R and Split CP on EEA 2025 under rule R (coverage, "
                                 "nominal, comparable, ratio to GapCal, coverage under the frozen protocol, "
                                 "coverage per block) and Q3 (GapCal-RW ÷ HCP-R)"}
    lines = [f"`{f}`: {what[f]}, {k} values in all; written in the format of that file ({fmts[f]}), every value agrees "
             f"within 1e-9; largest difference from the file value before rounding {ch.worst.get(f, 0.0):.1e}." for f, k in ch.n.items()]
    return lines, ch.problems


# ----------------------------------------------------------------------------- compute


@dataclass
class Report:
    """Everything the outputs need.

    Attributes:
        acceptance: Items 0a-0c.
        reads: What was read.
        frozen: Setting key -> row key -> frozen-protocol record.
        roll: Setting key -> row key -> rule-R record.
        excluded: Setting key -> (e35 deployments left out of the pairing, e35 deployments whose target set was
            compared; rule R: summed over the five blocks).
        excluded_opp: Frozen setting key -> deployments left out of the pairing of the cheap rows.
        months24: Row key -> per-block (mean, lo, hi) on EEA 2024 (tab_eea_months.tex computation).
        checks: Lines of the passed checks.
        problems: Failures (fatal).
    """

    acceptance: Acceptance
    reads: Reads = field(default_factory=Reads)
    frozen: dict[str, dict[str, Rec]] = field(default_factory=dict)
    roll: dict[str, dict[str, Rec]] = field(default_factory=dict)
    excluded: dict[str, tuple[int, int]] = field(default_factory=dict)
    excluded_opp: dict[str, int] = field(default_factory=dict)
    months24: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    checks: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def compute(paths: Paths, b: int = B_BOOT) -> Report:
    """Acceptance, then every setting's numbers, then the checks.

    Args:
        paths: Inputs (absolute).
        b: Bootstrap resamples of the coverage of all readings and of analyse.

    Returns:
        The numbers.

    Raises:
        SelfCheckError: An acceptance item or a check failed (no coverage is read when the acceptance fails).
    """
    acc = accept(paths)
    if acc.problems:
        raise SelfCheckError(f"acceptance failed ({len(acc.problems)}): " + "; ".join(acc.problems[:10]))
    rep = Report(acc)
    rep.reads.file(paths.frozen17, paths.frozen23, paths.jobs, paths.pool_log, paths.repro_jobs, paths.repro_log,
                   paths.cells_v46, paths.cells_admin, paths.e25_csv, paths.e31_csv, paths.months_tex)
    frozen17 = json.loads(paths.frozen17.read_text(encoding="utf-8"))
    frozen23 = json.loads(paths.frozen23.read_text(encoding="utf-8"))
    sfs: dict[str, SetFrames] = {}
    for s in FROZEN_SETTINGS:
        logger.info("frozen protocol: %s", s.key)
        sf = sfs[s.key] = load_frozen(s, paths, frozen17, frozen23, rep.reads)
        recs, rows = frozen_records(s, sf)
        rep.problems += add_pooled(s.e19_label, recs, rows, b) + deploy_problems(s.key, rows, sf.expected)
        rep.frozen[s.key] = recs
        rep.excluded[s.key] = (len(sf.excluded_new), sf.n_checked_new)
        rep.excluded_opp[s.key] = len(sf.excluded_opp)
    n_froz = 0
    for s in ROLL_SETTINGS:
        logger.info("rule R: %s", s.key)
        inp, block, ex_new, n_chk = roll_inputs(s, paths, frozen17, frozen23, sfs[s.table_set], rep.reads)
        recs, probs, n = roll_records(s, inp, block, ex_new, rep.frozen[s.table_set], b)
        rep.roll[s.key], rep.excluded[s.key] = recs, (len(ex_new), n_chk)
        rep.problems += probs
        n_froz += n
    rep.months24, probs, n_months = months_eea2024(paths)
    rep.problems += probs
    lines, probs = check_stored(rep, paths)
    rep.checks += lines
    rep.problems += probs
    for recs in (*rep.frozen.values(), *rep.roll.values()):
        for rec in recs.values():
            rec["nominal_and_judged"] = float(rec.get("nominal") == 1.0 and rec.get("judged") == 1.0)
    if rep.problems:
        raise SelfCheckError(f"{len(rep.problems)} check failures: " + "; ".join(rep.problems[:10]))
    roll_n = ", ".join(f"{s.key} {s.n_expected}/{s.n_expected}" for s in ROLL_SETTINGS)
    frozen_n = ", ".join(f"{s.key} {s.n_expected}" for s in FROZEN_SETTINGS)
    rep.checks += [
        (f"`tab_eea_months.tex`: the {n_months} kriging cells of the four reference methods in blocks 2–6 of EEA 2024, recomputed with the same algorithm and written as "
         "that table writes them (one decimal, nominal in bold), are identical character for character."),
        f"Frozen-protocol numbers of rule R: the frozen records of `e20_report.analyse` equal the row summaries (`e20_report.summarize`) value by value ({n_froz} values).",
        (f"Deployments pooled over the five blocks under rule R: every setting pools all its deployments ({roll_n}); the rows joined by `pool_blocks` have the deployments of analyse "
         "and deployment-mean coverages within 1e-12; the ratio of each row to GapCal (`e17_conf_report.ratio`) equals that of analyse value by value."),
        f"Frozen protocol: in every setting the deployments of every row (hcp_ks and reg_ks included) are the expected deployments ({frozen_n}).",
        "Coverage of all readings: the point values of `e19_weighted_coverage.analyse` and `cov_pooled` of `e20_report.summarize` differ by at most 1e-12, one by one.",
    ]
    return rep


# ----------------------------------------------------------------------------- outputs

RATIO_STATS: tuple[str, ...] = tuple(f"ratio_{t}_{k}" for t, _d in DENOMS for k in ("gm", "lo", "hi", "n", "excluded"))
OUT_STATS: tuple[str, ...] = ("n_deploy", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "share_ge90",
                              "share_ge89", "inf_share", "judged", "nominal_and_judged", "width", "is", *RATIO_STATS,
                              "n_pairs", "cov_pooled", "cov_pooled_lo", "cov_pooled_hi", "boot_b", "boot_seed")
ROLL_OUT: tuple[str, ...] = (*OUT_STATS, "frozen_cov_mean", "diff_pp", "diff_lo_pp", "diff_hi_pp", "diff_n",
                             *(f"block{b}_cov_mean" for b in e20r.R_BLOCKS_DEFAULT))
CSV_COLUMNS = ["setting", "setting_name", "section", "protocol", "method_key", "method", "group", "variant",
               "statistic", "value"]


def _spec_of(key: str) -> v3.AdminRow:
    return {sp.key: sp for sp in (*REFS, *NEW, SCP_CHEAP, SCP_FAM)}[key]


def csv_frame(rep: Report) -> pd.DataFrame:
    """evidence/E35_hcp_scaled.csv: one line per setting x method x statistic (coverages and shares as fractions)."""
    out: list[dict[str, object]] = []

    def put(s: e25r.Setting | None, key: str, stat: str, value: float) -> None:
        sp = _spec_of(key) if key else None
        out.append({"setting": s.key if s else "acceptance", "setting_name": s.name if s else "",
                    "section": s.section if s else "", "protocol": s.protocol if s else "",
                    "method_key": key, "method": NAMES.get(key, ""), "group": sp.group if sp else "",
                    "variant": sp.method if sp else "", "statistic": stat, "value": value})

    for stat, v in rep.acceptance.counts.items():
        put(None, "", stat, v)
    for settings, table, stats in ((FROZEN_SETTINGS, rep.frozen, OUT_STATS), (ROLL_SETTINGS, rep.roll, ROLL_OUT)):
        for s in settings:
            for key, rec in table[s.key].items():
                for stat in stats:
                    if stat in rec:
                        put(s, key, stat, rec[stat])
            ex, n = rep.excluded[s.key]
            for sp in NEW:
                put(s, sp.key, "target_sets_compared", float(n))
                put(s, sp.key, "target_sets_differ", float(ex))
    s24 = next(s for s in ROLL_SETTINGS if s.key == "eea2024_R")
    for key, vals in rep.months24.items():
        for b, (mean, lo, hi) in zip(e20r.R_BLOCKS_DEFAULT, vals, strict=True):
            for stat, v in (("cov_mean", mean), ("cov_lo", lo), ("cov_hi", hi),
                            ("nominal", float(pe24.is_nominal(mean, hi)))):
                put(s24, key, f"months_block{b}_{stat}", v)
    return pd.DataFrame(out, columns=CSV_COLUMNS)


_p, _civ, _yn = e25r._p, e25r._civ, e25r._yn


def _ratio(r: Mapping[str, float], tag: str, key: str) -> str:
    den = dict(DENOMS)[tag]
    if key == den.key:
        return "— (itself)"
    return (_civ(r, f"ratio_{tag}_gm", f"ratio_{tag}_lo", f"ratio_{tag}_hi", 1.0, 3)
            + f" ({int(r[f'ratio_{tag}_n'])}; {int(r[f'ratio_{tag}_excluded'])})")


def _cov_cells(r: Mapping[str, float]) -> str:
    return (f"{int(r['n_deploy'])} | {_civ(r, 'cov_mean', 'cov_lo', 'cov_hi')} | {_yn(r['nominal'])} | {_p(r['below85'])} | "
            f"{_p(r['share_ge90'])} | {_p(r['inf_share'])} | {_yn(r['judged'])}")


def section_frozen(rep: Report) -> list[str]:
    """Sections 1 and 2 of the md: frozen-protocol coverage and ratios."""
    L = ["## 1. Frozen protocol: coverage", "",
         "| Part | Setting | Method | Deployments | Coverage % [t 95%] | Nominal | <85% | ≥90% | Unbounded % | Comparable | Coverage of all readings % [95%] |",
         "|" + "---|" * 11]
    for s in FROZEN_SETTINGS:
        for key, r in rep.frozen[s.key].items():
            L.append(f"| {SECTION_NAMES[s.section]} | {s.name} | {NAMES[key]} | {_cov_cells(r)} | "
                     f"{_civ(r, 'cov_pooled', 'cov_pooled_lo', 'cov_pooled_hi')} |")
    L += ["", "## 2. Frozen protocol: interval-score ratios (paired by deployment; in parentheses the pairs and the deployments excluded)", "",
          "| Part | Setting | Method | ÷ GapCal [95%] | ÷ GapCal-RW [95%] | ÷ HCP-R [95%] |", "|" + "---|" * 6]
    for s in FROZEN_SETTINGS:
        for key, r in rep.frozen[s.key].items():
            L.append(f"| {SECTION_NAMES[s.section]} | {s.name} | {NAMES[key]} | {_ratio(r, 'G', key)} | "
                     f"{_ratio(r, 'W', key)} | {_ratio(r, 'H', key)} |")
    return L


def section_roll(rep: Report) -> list[str]:
    """Sections 3 and 4 of the md: rule-R coverage (Table IV's Roll.) and ratios."""
    L = ["## 3. Rule R: coverage (the algorithm of the column Roll. of Table IV)", "",
         ("| Setting | Method | Pooled deployments | Roll. coverage % [t 95%] | Nominal | <85% | ≥90% | "
          "Unbounded % | Comparable | Roll. (one decimal, bold when nominal and comparable) | R − "
          "frozen, percentage points [t 95%] | Coverage of all readings % [95%] |"), "|" + "---|" * 12]
    for s in ROLL_SETTINGS:
        for key, r in rep.roll[s.key].items():
            one = f"{100 * r['cov_mean']:.1f}"
            one = f"**{one}**" if r["nominal_and_judged"] == 1.0 else one
            L.append(f"| {s.name} | {NAMES[key]} | {_cov_cells(r)} | {one} | "
                     f"{_civ(r, 'diff_pp', 'diff_lo_pp', 'diff_hi_pp', 1.0, 2)} | "
                     f"{_civ(r, 'cov_pooled', 'cov_pooled_lo', 'cov_pooled_hi')} |")
    L += ["", "## 4. Rule R: interval-score ratios (blocks 2–6 pooled by deployment, then paired by deployment; in parentheses the pairs and the deployments excluded)", "",
          "| Setting | Method | ÷ GapCal [95%] | ÷ GapCal-RW [95%] | ÷ HCP-R [95%] |", "|" + "---|" * 5]
    for s in ROLL_SETTINGS:
        for key, r in rep.roll[s.key].items():
            L.append(f"| {s.name} | {NAMES[key]} | {_ratio(r, 'G', key)} | {_ratio(r, 'W', key)} | "
                     f"{_ratio(r, 'H', key)} |")
    return L


def section_blocks(rep: Report) -> list[str]:
    """Section 5 of the md: per-block coverage under rule R (EEA 2024 as tab_eea_months, EEA 2025 as E31)."""
    heads = " | ".join(f"{h} (block {b})" for b, h, _m in pe24.MONTHS)
    L = ["## 5. Rule R: coverage per block", "", "### 5a EEA 2024 (the algorithm of `tab_eea_months.tex`)", "",
         "Cell = deployment-mean coverage % [t 95%]; “nominal” by the rule of that table (mean ≥ 89% and upper end ≥ 90%).", "",
         f"| Method | {heads} |", "|" + "---|" * 6]
    order = (SCP_FAM.key, H_ROW.key, W_ROW.key, G_ROW.key, V1.key, V2.key)
    for key in order:
        cells = [f"{100 * m:.2f} [{100 * lo:.2f}, {100 * hi:.2f}]" + (" (nominal)" if pe24.is_nominal(m, hi) else "")
                 for m, lo, hi in rep.months24.get(key, [])]
        L.append(f"| {NAMES[key]} | " + " | ".join(cells) + " |")
    L += ["", "### 5b EEA 2025 (the algorithm of `e31_report.per_block`, the month columns of `tab_eea2025_rolling.tex`)", "",
          "Cell = deployment-mean coverage % of the block (the table of E31 gives the mean only).", "", f"| Method | {heads} |", "|" + "---|" * 6]
    for key, r in rep.roll[EEA2025_R.key].items():
        L.append(f"| {NAMES[key]} | " + " | ".join(_p(r[f'block{b}_cov_mean']) for b in e20r.R_BLOCKS_DEFAULT) + " |")
    return L


def section_six(rep: Report) -> list[str]:
    """Section 6 of the md: the six methods on EEA 2024 (frozen) and EEA 2025 (rule R)."""
    L = ["## 6. The six methods on EEA 2024 (frozen protocol) and EEA 2025 (rule R)", ""]
    for title, recs in (("EEA 2024, frozen protocol (Split CP = `scp_b` of the cheap group, the row of Table IV)", rep.frozen["eea2024"]),
                        ("EEA 2025, rule R (Split CP = `loo_global_sc` of the e17fam group, the row of E31)", rep.roll[EEA2025_R.key])):
        L += [f"### {title}", "", "| Method | Coverage % [t 95%] | Nominal | Comparable | Nominal and comparable | ÷ GapCal [95%] | ÷ HCP-R [95%] |",
              "|" + "---|" * 7]
        for key, r in recs.items():
            L.append(f"| {NAMES[key]} | {_civ(r, 'cov_mean', 'cov_lo', 'cov_hi')} | {_yn(r['nominal'])} | "
                     f"{_yn(r['judged'])} | {_yn(r['nominal_and_judged'])} | {_ratio(r, 'G', key)} | "
                     f"{_ratio(r, 'H', key)} |")
        hits = [NAMES[k] for k, r in recs.items() if r["nominal_and_judged"] == 1.0]
        L += ["", "Methods that are nominal and comparable: " + (", ".join(hits) if hits else "none") + ".", ""]
    return L


def section_notes(rep: Report) -> list[str]:
    """Section 8 of the md: pairing exclusions and what is not computed as the paper's tables compute it."""
    L = ["## 8. Pairing exclusions and notes on the computation", "",
         "| Setting | Protocol | Deployments whose target sets of e35 and GapCal were compared (rule R: five blocks together) | Excluded from the pairing for different target sets | Excluded from the pairing in the cheap group |",
         "|---|---|---|---|---|"]
    for s in (*FROZEN_SETTINGS, *ROLL_SETTINGS):
        ex, n = rep.excluded[s.key]
        opp = str(rep.excluded_opp[s.key]) if s.key == "eea2024" else "—"
        L.append(f"| {s.name} | {'frozen' if s.protocol == FROZEN else 'rule R'} | {n} | {ex} | {opp} |")
    L += ["",
          "- Every statistic is computed by the specified frozen functions, without approximation; the reference rows equal the stored numbers value by value (section 7).",
          ("- Rule R reads only the e17fam and e35 groups. On AQS, AURN and EEA 2024 the column "
          "Roll. of Table IV is computed by `e20_report.analyse` from the three groups e17fam, "
          "cheap and heavy, and it pools the deployments that have all five blocks in every row. "
          "Here each of the five settings pools all its deployments, as 46/42/12/23 in Table IV, "
          "so every row has the numbers it has when the three groups are read together; that the "
          "Roll. numbers of GapCal, GapCal-RW and HCP-R equal `cells_v46.csv` value by value is "
          "the check."),
          ("- The interval of the coverage of all readings follows E25 and uses "
          "`e19_weighted_coverage.analyse` (seed from the E25 label of the same setting), not the "
          "bootstrap of analyse itself in `cells_v46.csv`, the source of Table IV; the intervals of "
          "GapCal equal `E25_krigvar.csv` value by value. EEA 2025 under rule R is not in E25: its seed "
          "label `eea2025_R` is new, and the interval of GapCal in this cell has no stored number to be "
          "checked against."),
          "- Coverage per block is computed for EEA 2024 (the algorithm of `tab_eea_months.tex`) and EEA 2025 (the algorithm of E31) only, as specified; the per-block numbers of AQS and AURN are not computed.",
          ("- The e35 jobs of EEA 2025 under rule R use the covariance fitted locally "
          "(`--cov-local`), as the e17fam group of E31 does; this is the departure recorded "
          "in design section 7, not a convention of this report."), ""]
    return L


def section_inputs(rep: Report) -> list[str]:
    """Section 9 of the md: inputs with sha256 (directories: digest of the files read, see dir_digests)."""
    L = ["## 9. Inputs and sha256", "",
         ("sha256 of a directory = the sha256 of the list, sorted by path, of the files read in every block of the directory ("
          + ", ".join(f"`{f}`" for f in BLOCK_FILES) + ", where present), one line “relative path<TAB>sha256 of the file” per file."),
         "", "| Directory | Blocks | Files | sha256 |", "|---|---|---|---|"]
    L += [f"| `{p}` | {nb} | {nf} | `{h}` |" for p, nb, nf, h in dir_digests(list(rep.reads.dirs))]
    L += ["", "| File | sha256 |", "|---|---|"]
    L += [f"| `{cr.rel(f)}` | `{cr.sha256_file(f)}` |" for f in sorted(rep.reads.files)]
    me = Path(__file__).resolve()
    L += [f"| `{cr.rel(me)}` (this script) | `{cr.sha256_file(me)}` |", "", "### Groups read", "", *rep.reads.lines, ""]
    return L


def report_md(rep: Report, command: str, stamp: str) -> str:
    """evidence/E35_hcp_scaled.md: acceptance, numbers, checks, notes, inputs."""
    L = [f"# E35: numbers of HCP-R with scores scaled by the kriging standard error (hcp_ks, reg_ks) ({stamp})", "",
         (f"Generating command: `{command}`. Numbers only, no interpretation; the reading is in section 4 of `plan/E35_hcp_scaled_design.md`, by which the authors read the numbers. "
          "Design: sections 1–3, 6 and 7 of the same file; driver `code/e35_hcp_scaled.py`, output `runs/e35_hcp_scaled/` (group e35). A competitor added after the "
          "confirmations, run with the kriging predictor only."), "",
         ("Methods: hcp_ks = V1 “HCP-R (scaled)” (the mask weights of HCP-R, score |y − f| / σ_OK); reg_ks = "
          "V2 “regions, kriging SE” (the weight of GapCal per pseudo-unit, the same score). References "
          "(e17fam group, kriging): GapCal `gam_t_global_f01`, GapCal-RW `gam_t_global_f01_gw`, HCP-R "
          "`hcp_jk`; Split CP as in the paper's tables: `scp_b` of the cheap group on EEA 2024 under the "
          "frozen protocol (Table IV), `loo_global_sc` of the e17fam group on EEA 2025 under rule R (E31). "
          "The numbers of the reference rows equal the stored numbers value by value (section 7); they are "
          "listed for comparison in the same table."), "",
         "Conventions:",
         "- Coverages, shares and unbounded shares are % (two decimals); coverage [t 95%] = deployment-mean coverage and t 95% interval (`e17_conf_report.stats`).",
         ("- Nominal = deployment mean ≥ 89% and upper end of the t interval ≥ 90%; "
         "comparable = deployment mean of the share of unbounded pairs ≤ 5% and "
         "finite interval score (`paper_tables_v3.rule_stats`); nominal and "
         "comparable = both (the rule of the bold cells of Table IV)."),
         "- <85% / ≥90% = share of deployments with coverage below 85% / at least 90%; unbounded % = deployment mean of the share of unbounded pairs.",
         ("- Coverage of all readings = Σn·cov / Σn; its interval is the 95% percentile interval of the deployment bootstrap of `e19_weighted_coverage.analyse` (B "
          f"{B_BOOT}, the deployments of GapCal as the resampling units, seed from the E25 label of the same setting), the convention of `E25_krigvar.md`."),
         ("- ÷ X = geometric mean of the per-deployment ratios of interval scores [t 95% "
          "interval of the logs] (`e17_conf_report.ratio`), in parentheses (pairs; "
          "deployments excluded from the pairing for different target sets); interval "
          "scores count bounded pairs only. X = GapCal, GapCal-RW, HCP-R."),
         ("- Rule R: each block is calibrated on the block before it and tested on itself; the test "
          "pairs of blocks 2–6 are pooled by deployment (`e20_report.pool_blocks`) and averaged over "
          "deployments, which is the column Roll. of Table IV (`e20_report.analyse` under "
          "`paper_tables_v46.rows_switched`); ratios are paired on the pooled rows, as E31 computes "
          "GapCal-RW ÷ HCP-R. R − frozen = deployment mean of the difference between the coverage "
          "under rule R and under the frozen protocol on the same deployment [t 95%], in percentage "
          "points."),
         "- All numbers are also written to `E35_hcp_scaled.csv` in the same directory (long table: setting × method × statistic; coverages and shares as fractions).", "",
         "## 0. Acceptance (coverage is read only after all items pass)", ""]
    names = {"0a": "0a pool log and the check chain of every job", "0b": "0b sampled recomputation (byte for byte)", "0c": "0c every output directory"}
    for k, lines in rep.acceptance.lines.items():
        L += [f"### {names[k]}", "", *[f"- {x}" for x in lines], ""]
    L += ["Conclusion: all three items passed.", "", *section_frozen(rep), "", *section_roll(rep), "", *section_blocks(rep), "",
          *section_six(rep), "## 7. Checks (all passed; if any item fails, the script ends with exit code 3 and writes nothing)", "",
          *[f"- {x}" for x in rep.checks], "", *section_notes(rep), *section_inputs(rep)]
    return "\n".join(L)


def write(rep: Report, out_dir: Path, command: str, stamp: str) -> list[Path]:
    """Write E35_hcp_scaled.csv and E35_hcp_scaled.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_p, md_p = out_dir / "E35_hcp_scaled.csv", out_dir / "E35_hcp_scaled.md"
    md = report_md(rep, command, stamp)
    csv_frame(rep).to_csv(csv_p, index=False, float_format=FMT)
    md_p.write_text(md, encoding="utf-8")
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
    ap.add_argument("--b", type=int, default=B_BOOT, help="bootstrap resamples")
    ap.add_argument("--out-dir", type=Path, default=Path("evidence"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/e35_report.py", *(argv if argv is not None else sys.argv[1:])])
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
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    stamp = f"UTC+8 {now:%Y-%m-%d %H:%M:%S}"
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    for p in write(rep, out, command, stamp):
        logger.info("wrote %s", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())

