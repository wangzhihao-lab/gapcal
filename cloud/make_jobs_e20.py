"""Cloud job lists of E20 (calibration before test) and E21 (hyperparameter sensitivity), plan/E20_design.md 1.2-1.5, 2.

Writes two lists in the format of cloud/run_pool_mem.py ("<id><TAB><class><TAB><command>"); cloud/make_jobs.py is not
changed (its PYTHON constant is used).

* cloud_status/jobs_e20_time.txt: rules R_b2..R_b6, L_b4, L_b6 x confirmation set (y2024, y2022, aurn2024) x group
  (e17fam, heavy, cheap) x chunk. The chunks and the entry's arguments are those of the administrative rows
  (deployment >= 1000) of cloud_status/jobs_e17_session.txt, each line checked against the layout of
  make_jobs.E17ConfJob; the entry runs through `code/e20_timeorder.py run --rule <R|L> --block <b> --`, the output
  directory is runs/e20_time/<rule_block>/<set>/<group>/<chunk>/ and the log logs/e20_time_<rule_block>_<set>_<group>_
  <chunk>.log. After the entry: cloud/check_chunk.py with the kind and options of the original line (it checks
  deployments, methods or variants and failures.csv, no counts of times, so it applies unchanged), then
  cloud/check_chunk_e20.py (the time-order record). A (deployment, rule, block) that evidence/E20_precheck.csv marks
  as not runnable is left out: its chunk is split into the runs of runnable deployments around it, so the other
  deployments of the chunk still run (uk_e7_heavy would stop the whole process on it). The CSV is recomputed from
  the data first (code/e20_precheck.py) and must be equal.
* cloud_status/jobs_e21_sens.txt: the ten one-at-a-time settings of code/e21_sens.py (one_at_a_time()[1:]) x the
  rows of cloud_status/jobs_e17_dev_fam.txt (aqi437 1000-1039, aqs_pm25 1000-1043, aurn_pm25 1000-1011; splits
  splits/admin_fam_20261112, --data-dir data, --fold-by mask; one deployment per chunk), without (aurn_pm25, fam025)
  (design 2.1 item 1). Command `code/e21_sens.py run <option> <the arguments of e17_dev.py run>`, output
  runs/e21_sens/<setting>/<chunk>/, log logs/e21_sens_<setting>_<chunk>.log, then cloud/check_chunk.py --kind e17
  (the outputs of e21_sens are those of e17_dev.py run plus e21_sens.json; the driver checks the quantities it
  changed itself and refuses a resume with another setting).

Classes (memory admission of run_pool_mem.py): e20<group>_<set> (9) and e21<setting>_<dataset> (29). Their peaks
are unknown to the pool until a job of the class has finished (run_pool_mem.py --default-mem-gb, --probe-jobs);
the summary gives a conservative estimate per class: SAFETY x the largest peak in cloud_status/mem.tsv of the same
group and set in the confirmation stage (class c17<group>_<set>: all its chunks, admin and synthetic, whose peaks
are at least those of the admin chunks; class e17fam_<dataset> of the development family pool for E21).
Order: two probe jobs per class first (R_b2 deployments 1000 and 1001; E21 deployments 1000 and 1001), then the
rest, longest estimate first. Estimated seconds: the cloud seconds of the same chunk in mem.tsv x a factor per group
(E20) or setting (E21), measured on this machine (SEC_FACTOR_E20, SEC_FACTOR_E21). The summary simulates the pool
(list order, a free core and the memory estimate within the budget) for the wall clock.

Run (from the project root):
    .venv/bin/python -I cloud/make_jobs_e20.py
    (--skip-data-check: do not recompute evidence/E20_precheck.csv from the data; --cores 64 --mem-budget-gb 105)
"""

from __future__ import annotations

import argparse
import dataclasses
import heapq
import logging
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "cloud", ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import make_jobs
import run_pool_mem

__all__ = ["E20_GROUPS", "E20_TAGS", "E21_SKIP", "SEC_FACTOR_E20", "SEC_FACTOR_E21", "BaseJob", "NewJob",
           "e20_bases", "e21_bases", "main", "make_e20", "make_e21", "mem_table", "read_list", "runnable_ranges",
           "setting_flags", "simulate", "split_cmd"]

logger = logging.getLogger(__name__)

PY = make_jobs.PYTHON
RESUME = "${POOL_RESUME:-}"
SESSION_LIST = "cloud_status/jobs_e17_session.txt"
DEV_FAM_LIST = "cloud_status/jobs_e17_dev_fam.txt"
MEM_TSV = "cloud_status/mem.tsv"
PRECHECK_CSV = "evidence/E20_precheck.csv"
E20_OUT = "cloud_status/jobs_e20_time.txt"
E21_OUT = "cloud_status/jobs_e21_sens.txt"
E20_GROUPS: tuple[str, ...] = ("e17fam", "heavy", "cheap")
E20_TAGS: tuple[str, ...] = ("y2024", "y2022", "aurn2024")
E20_ROOT, E20_LOG = "runs/e20_time", "e20_time"
E21_ROOT, E21_LOG = "runs/e21_sens", "e21_sens"
E21_DATASETS: tuple[str, ...] = ("aqi437", "aqs_pm25", "aurn_pm25")
E21_SKIP: frozenset[tuple[str, str]] = frozenset({("aurn_pm25", "fam025")})  # design 2.1 item 1
E21_FLAGS: tuple[tuple[str, str, float], ...] = (
    ("--cal-frac", "cal_frac", 1.0), ("--fam-frac", "fam_frac", 1.0), ("--gbm-iter-mult", "gbm_iter_mult", 1.0),
    ("--gbm-depth-shift", "gbm_depth_shift", 0), ("--nbr-mult", "nbr_mult", 1.0))
SAFETY = 1.25  # run_pool_mem.py --safety (RUNBOOK 19.5)
# Wall seconds of one job under rule R block 2 / of the same job run directly, measured on this machine (M5, 2026-11-13,
# runs/_e20_dryrun_20261113_171235/aqs_timing: AQS 2024, admin deployment 1000, the two runs of a group side by side).
# Measured: e17fam 57.9 / 68.4 s, heavy 64.2 / 104.6 s, cheap 59.4 / 78.3 s (rounded up below). The other blocks and
# rule L draw the same counts (precheck: 730 or 732 calibration, 400 test times everywhere), so one factor per group.
SEC_FACTOR_E20: dict[str, float] = {"e17fam": 0.85, "heavy": 0.62, "cheap": 0.76}
# E21: one run per setting on this machine (runs/_e20_dryrun_20261113_171235/e21_timing/timing1.sh: AQS 2023, development
# deployment 1000, one after another on one core under the shared load) did not resolve the settings: the frozen run
# took 55.5 s of compute, iter200 60.7, depthm1 38.5, nbr200 37.6, depthp1 55.0 (nbr200 cannot be cheaper than the frozen
# setting; the load moved by more than the differences). So every factor is 1.0 except iter200 (1.1: the frozen GBM
# reaches its cap of 200 iterations on AQS and AQI-437, internal notes 6.2; the measured ratio was 1.09).
# Used for all three datasets. The cheaper settings (cal050, cal025, fam050, fam025, iter050) are over-estimated.
SEC_FACTOR_E21: dict[str, float] = {"cal050": 1.0, "cal025": 1.0, "fam050": 1.0, "fam025": 1.0, "iter050": 1.0,
                                    "iter200": 1.1, "depthm1": 1.0, "depthp1": 1.0, "nbr050": 1.0, "nbr200": 1.0}
PROBES_PER_CLASS = 2


# ----------------------------------------------------------------------------- reading the base lists


def read_list(path: Path) -> list[run_pool_mem.Job]:
    """Jobs of a list (run_pool_mem.parse_list: id, class, command)."""
    return run_pool_mem.parse_list(run_pool_mem.filtered_lines(path.read_text()))


def split_cmd(cmd: str) -> tuple[list[str], list[str]]:
    """(driver tokens, check tokens) of "<driver> ${POOL_RESUME:-} && <check>"; both must round-trip through shlex.

    Raises:
        ValueError: For another layout.
    """
    sep = f" {RESUME} && "
    if cmd.count(sep) != 1:
        raise ValueError(f"command is not '<driver> {RESUME} && <check>': {cmd[:120]}")
    a, b = cmd.split(sep)
    ta, tb = shlex.split(a), shlex.split(b)
    if shlex.join(ta) != a or shlex.join(tb) != b:
        raise ValueError(f"command does not round-trip through shlex: {cmd[:120]}")
    return ta, tb


def _opt(tokens: Sequence[str], name: str) -> str:
    """The value of `name value` (exactly once)."""
    idx = [k for k, t in enumerate(tokens) if t == name]
    if len(idx) != 1 or idx[0] + 1 >= len(tokens):
        raise ValueError(f"{name} must appear once with a value in {' '.join(tokens)[:120]}")
    return tokens[idx[0] + 1]


def _set_opts(tokens: Sequence[str], values: dict[str, str]) -> list[str]:
    """A copy of tokens with the values of the given options (each present once) replaced."""
    out = list(tokens)
    for name, v in values.items():
        _opt(out, name)
        out[out.index(name) + 1] = v
    return out


@dataclass(frozen=True)
class BaseJob:
    """One line of a base list, parsed: driver and check tokens, the chunk, the set (E20) and the group."""

    id: str
    cls: str
    run: tuple[str, ...]
    check: tuple[str, ...]
    dataset: str
    scheme: str
    start: int
    end: int
    tag: str
    group: str

    @property
    def block(self) -> str:
        """<dataset>_<scheme>_<start>_<end>."""
        return f"{self.dataset}_{self.scheme}_{self.start}_{self.end}"


def _base(job: run_pool_mem.Job, tag: str, group: str) -> BaseJob:
    run, check = split_cmd(job.cmd)
    ds, sch = _opt(run, "--datasets"), _opt(run, "--schemes")
    a, b = int(_opt(run, "--deploy-start")), int(_opt(run, "--deploy-end"))
    if (_opt(check, "--dataset"), _opt(check, "--scheme"), _opt(check, "--deploy-start"),
            _opt(check, "--deploy-end"), _opt(check, "--out-dir")) != (ds, sch, str(a), str(b), _opt(run, "--out-dir")):
        raise ValueError(f"{job.id}: check and driver disagree")
    if run[:2] != [PY, "-I"] or check[:3] != [PY, "-I", "cloud/check_chunk.py"]:
        raise ValueError(f"{job.id}: unexpected interpreter or check")
    return BaseJob(id=job.id, cls=job.cls, run=tuple(run), check=tuple(check), dataset=ds, scheme=sch, start=a,
                   end=b, tag=tag, group=group)


def e20_bases(jobs: Sequence[run_pool_mem.Job]) -> list[BaseJob]:
    """The administrative rows (deployment >= 1000) of groups e17fam, heavy, cheap of the confirmation session list.

    Every line is checked against the layout of make_jobs.E17ConfJob (id, class, script, splits and data directory,
    output directory, log, check kind).

    Raises:
        ValueError: On a line that does not match.
    """
    out: list[BaseJob] = []
    for j in jobs:
        hit = [(g, t) for g in E20_GROUPS for t in E20_TAGS if j.cls == f"c17{g}_{t}"]
        if not hit:
            continue
        g, t = hit[0]
        b = _base(j, t, g)
        if b.start < 1000:
            continue
        script, sub, kind = make_jobs.E17C_SCRIPT[g]
        if g == "heavy":
            script, sub = make_jobs.E13_ADMIN_SCRIPT["heavy"]
        split = "fam" if g == "e17fam" else "admin"
        want = {"id": f"c17_{t}_{g}_{b.block}", "script": [script, sub], "kind": kind,
                "splits": make_jobs.e17c_splits_dir(make_jobs.E17C_AURN if t == "aurn2024" else int(t[1:]), split),
                "data": f"data_e17/{t}", "out": f"runs/e17_conf/{t}/{g}/{b.block}",
                "log": f"logs/e17_conf_{t}_{g}_{b.block}.log"}
        have = {"id": b.id, "script": list(b.run[2:4]), "kind": _opt(b.check, "--kind"),
                "splits": _opt(b.run, "--splits-dir"), "data": _opt(b.run, "--data-dir"),
                "out": _opt(b.run, "--out-dir"), "log": _opt(b.run, "--log-file")}
        if have != want or b.scheme != "cluster" or (("--fold-by" in b.run) != (g == "e17fam")):
            raise ValueError(f"{j.id}: layout {have} != {want}")
        out.append(b)
    return out


def e21_bases(jobs: Sequence[run_pool_mem.Job]) -> list[BaseJob]:
    """The rows of the E17 development family list (classes e17fam_<dataset>), checked against their layout.

    Raises:
        ValueError: On a line that does not match.
    """
    out: list[BaseJob] = []
    for j in jobs:
        ds = j.cls.removeprefix("e17fam_")
        if j.cls == ds or ds not in E21_DATASETS:
            raise ValueError(f"{j.id}: unexpected class {j.cls}")
        b = _base(j, "dev", "e17fam")
        want = {"id": f"e17_fam_{b.block}", "script": ["code/e17_dev.py", "run"], "kind": "e17",
                "splits": "splits/admin_fam_20261112", "data": "data", "fold": "mask",
                "out": f"runs/e17_dev/fam/{b.block}", "log": f"logs/e17_dev_fam_{b.block}.log", "ds": ds}
        have = {"id": b.id, "script": list(b.run[2:4]), "kind": _opt(b.check, "--kind"),
                "splits": _opt(b.run, "--splits-dir"), "data": _opt(b.run, "--data-dir"),
                "fold": _opt(b.run, "--fold-by"), "out": _opt(b.run, "--out-dir"), "log": _opt(b.run, "--log-file"),
                "ds": b.dataset}
        if have != want or b.scheme != "cluster" or b.end - b.start != 1:
            raise ValueError(f"{j.id}: layout {have} != {want}")
        out.append(b)
    return out


def coverage_problems(bases: Sequence[BaseJob], deploys: dict[tuple[str, str], set[int]]) -> list[str]:
    """The chunks of every (set, group) cover its deployments exactly once.

    Args:
        bases: Base jobs.
        deploys: {(tag, dataset): the deployments that must be covered}.
    """
    problems: list[str] = []
    for (tag, ds), want in sorted(deploys.items()):
        for g in sorted({b.group for b in bases if b.tag == tag and b.dataset == ds}):
            seen = [i for b in bases if b.tag == tag and b.dataset == ds and b.group == g
                    for i in range(b.start, b.end)]
            if sorted(seen) != sorted(want):
                problems.append(f"{tag} {ds} {g}: chunks cover {len(seen)} deployments ({len(set(seen))} distinct), "
                                f"want {len(want)}")
    return problems


# ----------------------------------------------------------------------------- the new jobs


@dataclass(frozen=True)
class NewJob:
    """One line of a new list, with its estimate (seconds on one cloud core, memory class estimate in GB)."""

    id: str
    cls: str
    cmd: str
    label: str
    tag: str
    group: str
    dataset: str
    start: int
    end: int
    est_sec: float
    est_mem_gb: float
    probe: bool = False

    def line(self) -> str:
        """The job-list line."""
        return f"{self.id}\t{self.cls}\t{self.cmd}"


def runnable_ranges(start: int, end: int, ok: set[int]) -> list[tuple[int, int]]:
    """The maximal runs [lo, hi) of consecutive deployments of [start, end) that are in ok."""
    out: list[tuple[int, int]] = []
    lo = None
    for i in range(start, end + 1):
        if i < end and i in ok:
            lo = i if lo is None else lo
        elif lo is not None:
            out.append((lo, i))
            lo = None
    return out


def measured(mem_tsv: Path) -> tuple[dict[str, float], dict[str, float]]:
    """From run_pool_mem's mem.tsv: ({job id: seconds of its last successful attempt}, {class: largest peak MB of
    its successful attempts}). A class of the confirmation stage holds all its chunks (admin, fam and the synthetic
    schemes), so its peak is at least that of the administrative chunks (conservative)."""
    secs: dict[str, float] = {}
    peak: dict[str, float] = {}
    for line in mem_tsv.read_text().splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 5 and f[4] == "0":
            secs[f[0]] = float(f[3])
            peak[f[1]] = max(peak.get(f[1], 0.0), float(f[2]))
    return secs, peak


def _order(jobs: list[NewJob]) -> list[NewJob]:
    """Probe jobs first (interleaved over the classes, the class with the longest probe first), then longest first."""
    probes: dict[str, list[NewJob]] = {}
    for j in jobs:
        if j.probe:
            probes.setdefault(j.cls, []).append(j)
    groups = sorted(probes.values(), key=lambda p: -max(x.est_sec for x in p))
    head = [p[r] for r in range(PROBES_PER_CLASS) for p in groups if r < len(p)]
    rest = sorted((j for j in jobs if not j.probe), key=lambda j: (-j.est_sec, j.id))
    return head + rest


def make_e20(bases: Sequence[BaseJob], ok: dict[tuple[str, int, str], bool], secs: dict[str, float],
             peak: dict[str, float], rule_blocks: Sequence[tuple[str, int]]) -> list[NewJob]:
    """The E20 jobs (module docstring), ordered.

    Args:
        bases: e20_bases of the session list.
        ok: {(tag, deployment, rule_block): runnable} from the pre-check.
        secs: Measured seconds per base job id.
        peak: Largest measured peak MB per class of the base list (c17<group>_<set>).
        rule_blocks: (rule, block) pairs.

    Raises:
        KeyError: When a base job has no measured seconds, its class no peak, or a deployment no pre-check row.
    """
    jobs: list[NewJob] = []
    for rule, blk in rule_blocks:
        rb = f"{rule}_b{blk}"
        for b in bases:
            good = {i for i in range(b.start, b.end) if ok[(b.tag, i, rb)]}
            for lo, hi in runnable_ranges(b.start, b.end, good):
                block = f"{b.dataset}_{b.scheme}_{lo}_{hi}"
                out = f"{E20_ROOT}/{rb}/{b.tag}/{b.group}/{block}"
                rng = {"--deploy-start": str(lo), "--deploy-end": str(hi)}
                entry = _set_opts(b.run[2:], {"--out-dir": out, "--log-file": f"logs/{E20_LOG}_{rb}_{b.tag}_{b.group}_"
                                              f"{block}.log", **rng})
                run = [PY, "-I", "code/e20_timeorder.py", "run", "--rule", rule, "--block", str(blk), "--", *entry]
                check = _set_opts(b.check, {"--out-dir": out, **rng})
                chk20 = [PY, "-I", "cloud/check_chunk_e20.py", "--rule", rule, "--block", str(blk), "--out-dir", out,
                         "--dataset", b.dataset, "--scheme", b.scheme, "--deploy-start", str(lo),
                         "--deploy-end", str(hi)]
                cls = f"e20{b.group}_{b.tag}"
                jobs.append(NewJob(
                    id=f"e20_{rb}_{b.tag}_{b.group}_{block}", cls=cls,
                    cmd=f"{shlex.join(run)} {RESUME} && {shlex.join(check)} && {shlex.join(chk20)}",
                    label=rb, tag=b.tag, group=b.group, dataset=b.dataset, start=lo, end=hi,
                    est_sec=secs[b.id] * (hi - lo) / (b.end - b.start) * SEC_FACTOR_E20[b.group],
                    est_mem_gb=SAFETY * peak[b.cls] / 1024))
    # probes: per class, the single-deployment jobs of the first rule-block with the lowest deployments
    first = f"{rule_blocks[0][0]}_b{rule_blocks[0][1]}"
    singles = sorted((j.start, j.id, j.cls) for j in jobs if j.label == first and j.end - j.start == 1)
    per_cls: dict[str, list[str]] = {}
    for _, jid, c in singles:
        per_cls.setdefault(c, []).append(jid)
    probe_ids = {jid for ids in per_cls.values() for jid in ids[:PROBES_PER_CLASS]}
    return _order([dataclasses.replace(j, probe=j.id in probe_ids) for j in jobs])


def setting_flags(setting: Any) -> list[str]:
    """The e21_sens.py options of a setting (its non-default quantities; `--x v`), checked by parse_setting.

    Raises:
        ValueError: If the options do not parse back to the setting.
    """
    import e21_sens

    out: list[str] = []
    for opt, attr, default in E21_FLAGS:
        v = getattr(setting, attr)
        if v != default:
            out += [opt, f"{v:g}"]
    if setting.fam_min_keep != e21_sens.FAM_MIN_KEEP:
        out += ["--fam-min-keep", str(setting.fam_min_keep)]
    back, rest = e21_sens.parse_setting([*out, "--datasets", "x"])
    if back != setting or rest != ["--datasets", "x"]:
        raise ValueError(f"options {out} do not parse back to {setting}")
    return out


def make_e21(bases: Sequence[BaseJob], secs: dict[str, float], peak: dict[str, float]) -> list[NewJob]:
    """The E21 jobs (module docstring), ordered.

    Raises:
        KeyError: When a base job has no measured seconds.
    """
    import e21_sens

    jobs: list[NewJob] = []
    for s in e21_sens.one_at_a_time()[1:]:
        tag = s.tag()
        flags = setting_flags(s)
        for b in bases:
            if (b.dataset, tag) in E21_SKIP:
                continue
            out = f"{E21_ROOT}/{tag}/{b.block}"
            entry = _set_opts(b.run[4:], {"--out-dir": out, "--log-file": f"logs/{E21_LOG}_{tag}_{b.block}.log"})
            run = [PY, "-I", "code/e21_sens.py", "run", *flags, *entry]
            check = _set_opts(b.check, {"--out-dir": out})
            jobs.append(NewJob(
                id=f"e21_{tag}_{b.block}", cls=f"e21{tag}_{b.dataset}",
                cmd=f"{shlex.join(run)} {RESUME} && {shlex.join(check)}", label=tag, tag="dev", group="e17fam",
                dataset=b.dataset, start=b.start, end=b.end, est_sec=secs[b.id] * SEC_FACTOR_E21[tag],
                est_mem_gb=SAFETY * peak[b.cls] / 1024, probe=b.start in (1000, 1001)))
    return _order(jobs)


# ----------------------------------------------------------------------------- estimates


def simulate(jobs: Sequence[NewJob], cores: int, mem_gb: float) -> float:
    """Wall seconds of the pool on the list: list order, a job starts when a core is free and its class estimate fits
    beside the running ones (later jobs that fit may pass a blocked head; when nothing runs, the head starts)."""
    pending = list(jobs)
    running: list[tuple[float, float]] = []  # (end time, memory)
    t = 0.0
    while pending or running:
        used = sum(m for _, m in running)
        k = 0
        while k < len(pending) and len(running) < cores:
            j = pending[k]
            if used + j.est_mem_gb <= mem_gb or not running:
                heapq.heappush(running, (t + j.est_sec, j.est_mem_gb))
                used += j.est_mem_gb
                pending.pop(k)
            else:
                k += 1
        t, _ = heapq.heappop(running)
    return t


def mem_table(jobs: Sequence[NewJob]) -> list[str]:
    """One line per class: jobs, deployments, estimated CPU hours, longest job, memory estimate."""
    lines = []
    for c in dict.fromkeys(j.cls for j in sorted(jobs, key=lambda j: j.cls)):
        sub = [j for j in jobs if j.cls == c]
        lines.append(f"  {c}: jobs {len(sub)}, deployments {sum(j.end - j.start for j in sub)}, CPU hours "
                     f"{sum(j.est_sec for j in sub) / 3600:.2f}, longest {max(j.est_sec for j in sub) / 60:.1f} min, "
                     f"memory estimate {sub[0].est_mem_gb:.2f} GB")
    return lines


def summary(name: str, jobs: Sequence[NewJob], cores: int, mem_gb: float) -> list[str]:
    """Totals per label (rule_block or setting) and per set or dataset, classes, and the simulated wall clock."""
    out = [(f"{name}: jobs {len(jobs)}, classes {len({j.cls for j in jobs})}, deployment runs "
           f"{sum(j.end - j.start for j in jobs)}, CPU hours {sum(j.est_sec for j in jobs) / 3600:.2f}, longest job "
           f"{max(j.est_sec for j in jobs) / 60:.1f} min ({max(jobs, key=lambda j: j.est_sec).id}), probe jobs "
           f"{sum(j.probe for j in jobs)}")]
    for key, fld in (("label", "label"), ("set", "tag" if jobs[0].tag != "dev" else "dataset"), ("group", "group")):
        vals = dict.fromkeys(getattr(j, fld) for j in jobs)
        if len(vals) > 1:
            out.append(f"  per {key}: " + ", ".join(
                f"{v} {sum(j.est_sec for j in jobs if getattr(j, fld) == v) / 3600:.2f} h" for v in vals))
    out += mem_table(jobs)
    out.append(f"  simulated wall clock, {cores} cores, memory budget {mem_gb:g} GB: "
               f"{simulate(jobs, cores, mem_gb) / 60:.1f} min")
    return out


# ----------------------------------------------------------------------------- main


def _precheck(skip_data: bool) -> tuple[dict[tuple[str, int, str], bool], dict[tuple[str, str], set[int]], list[str]]:
    """({(tag, deployment, rule_block): ok}, {(tag, dataset): deployments}, problems) from evidence/E20_precheck.csv,
    recomputed from the data unless skip_data."""
    import e20_precheck as pc

    rows = pc.read_csv(ROOT / PRECHECK_CSV)
    problems: list[str] = []
    if not skip_data:
        fresh = [r for cell in pc.CELLS for r in pc.compute_rows(cell, ROOT)]
        if not pc.rows_equal(fresh, rows):
            problems.append(f"{PRECHECK_CSV} differs from the rows recomputed from the data: rerun code/e20_precheck.py")
    ok = {(r["tag"], r["deploy"], pc.rb_tag(rule, b)): r[f"ok_{pc.rb_tag(rule, b)}"]
          for r in rows for rule, b in pc.ALL_RULE_BLOCKS}
    deploys: dict[tuple[str, str], set[int]] = {}
    for r in rows:
        deploys.setdefault((r["tag"], r["dataset"]), set()).add(r["deploy"])
    return ok, deploys, problems


def _inputs_problems(jobs: Sequence[NewJob]) -> list[str]:
    """Scripts, splits and data directories named by the commands exist (nothing is opened)."""
    problems = []
    names: set[str] = set()
    for j in jobs:
        tok = shlex.split(j.cmd.replace(RESUME, ""))
        names |= {t for t in tok if t.startswith(("code/", "cloud/")) and t.endswith(".py")}
        names |= {tok[k + 1] for k, t in enumerate(tok) if t in ("--splits-dir", "--data-dir")}
    for n in sorted(names):
        if not (ROOT / n).exists():
            problems.append(f"{n} missing")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Write both lists and print the summary.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0, or 2 when an input is missing or inconsistent (nothing is written then).
    """
    logging.basicConfig(level=logging.INFO, format="make_jobs_e20: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--skip-data-check", action="store_true", help="do not recompute the pre-check from the data")
    p.add_argument("--cores", type=int, default=64)
    p.add_argument("--mem-budget-gb", type=float, default=105.0)
    p.add_argument("--e20-out", default=E20_OUT)
    p.add_argument("--e21-out", default=E21_OUT)
    a = p.parse_args(argv)
    import e20_precheck as pc

    ok, deploys, problems = _precheck(a.skip_data_check)
    b20 = e20_bases(read_list(ROOT / SESSION_LIST))
    b21 = e21_bases(read_list(ROOT / DEV_FAM_LIST))
    problems += coverage_problems(b20, deploys)
    secs, peak = measured(ROOT / MEM_TSV)
    missing = sorted(b.id for b in [*b20, *b21] if b.id not in secs)
    if missing:
        problems.append(f"no successful attempt in {MEM_TSV} for {len(missing)} base jobs: {missing[:5]}")
    if problems:
        for msg in problems:
            logger.error("%s", msg)
        return 2
    j20 = make_e20(b20, ok, secs, peak, pc.JOB_RULE_BLOCKS)
    j21 = make_e21(b21, secs, peak)
    problems = _inputs_problems([*j20, *j21])
    ids = [j.id for j in [*j20, *j21]]
    if len(set(ids)) != len(ids):
        problems.append("duplicate job ids")
    if problems:
        for msg in problems:
            logger.error("%s", msg)
        return 2
    for path, jobs in ((a.e20_out, j20), (a.e21_out, j21)):
        out = ROOT / path
        out.write_text("".join(j.line() + "\n" for j in jobs))
        if run_pool_mem.parse_list(run_pool_mem.filtered_lines(out.read_text())) != [
                run_pool_mem.Job(j.id, j.cls, j.cmd) for j in jobs]:
            raise RuntimeError(f"{out} does not read back as written")
    skipped = pc.skipped(pc.read_csv(ROOT / PRECHECK_CSV), pc.JOB_RULE_BLOCKS)
    lines = [f"base rows: {len(b20)} administrative chunks of {SESSION_LIST} (e17fam, heavy, cheap), {len(b21)} chunks "
             f"of {DEV_FAM_LIST}; (deployment, rule, block) left out by the pre-check: {len(skipped)}"
             + (f" {skipped}" if skipped else ""),
             *summary(f"E20 {a.e20_out}", j20, a.cores, a.mem_budget_gb),
             *summary(f"E21 {a.e21_out}", j21, a.cores, a.mem_budget_gb),
             (f"both lists in one pool (E20 then E21): simulated wall clock "
             f"{simulate([*j20, *j21], a.cores, a.mem_budget_gb) / 60:.1f} min, CPU hours "
             f"{sum(j.est_sec for j in [*j20, *j21]) / 3600:.2f}"),
             ("(ESTIMATED seconds: cloud seconds of the same chunk in cloud_status/mem.tsv x SEC_FACTOR_E20 / "
             "SEC_FACTOR_E21, measured on this machine; memory: 1.25 x the largest measured peak of the group and set)")]
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
