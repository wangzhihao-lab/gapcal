"""Cloud job list of E23 (EEA network, country hold-outs; plan/E23_design.md section 2) for cloud/run_pool_mem.py.

Writes cloud_status/jobs_e23_eea.txt ("<id><TAB><class><TAB><command>"). Nothing existing is changed: the entry
commands are taken from the AQS 2024 administrative rows of cloud_status/jobs_e17_session.txt (deployment 1000 of the
classes c17e17fam_y2024, c17heavy_y2024, c17cheap_y2024, each line checked by cloud/make_jobs_e20.e20_bases against the
layout of make_jobs.E17ConfJob) with only these options replaced: --splits-dir splits/e23_<year>_fam (e17fam) or
splits/e23_<year>_admin (heavy, cheap), --data-dir data_e23/<year>, --out-dir, --log-file, --deploy-start/-end.
Everything else (--datasets aqs_pm25 --schemes cluster, e17fam's --fold-by mask, heavy's --method-set snap condconf jx
jx_dist, ${POOL_RESUME:-}, the cloud/check_chunk.py part with its kind) is the AQS line as it ran in E17.

* Frozen rule (both years): eea2024, eea2025 x e17fam, heavy, cheap x the 23 country deployments 1000-1022 (one
  deployment per job). Id e23_<year>_<group>_aqs_pm25_cluster_<a>_<b>, class e23<group>_<year>, output
  runs/e23_eea/<year>/<group>/aqs_pm25_cluster_<a>_<b>/, log logs/e23_eea_<year>_<group>_aqs_pm25_cluster_<a>_<b>.log.
  Command: entry ${POOL_RESUME:-} && cloud/check_chunk.py --kind e17|heavy|cheap.
* Rule R (2024 only, blocks 2..6, plan/E20_design.md 1.2): the same entries through `code/e20_timeorder.py run --rule R
  --block <b> --`. Id e23_R_b<b>_eea2024_<group>_..., class e23r<group>_eea2024, output
  runs/e23_eea/R_b<b>/eea2024/<group>/aqs_pm25_cluster_<a>_<b>/, log logs/e23_eea_R_b<b>_eea2024_<group>_....log.
  Command: driver ${POOL_RESUME:-} && cloud/check_chunk.py (as above) && cloud/check_chunk_e20.py --rule R --block <b>
  (the time-order record; the same three parts as cloud/make_jobs_e20.py writes for E20).
  A (deployment, block) that evidence/E23_precheck.csv marks as not runnable is left out (none is: every block of
  every country has eligible times; block 6 has 707 instead of 732 because the last 25 UTC hours of the year have no
  reading, which leaves n_test_b = min(400, 707) = 400).
* The output layout is the one code/e23_conf_report.py reads (frozen rule <root>/<year>/<group>/<block>/, rule R
  <root>/<R_bk>/<year>/<group>/<block>/), the e17fam chunks are those the local GapCal-R step (code/e18_family.py,
  internal notes 1.2) loops over.

Chunking: one deployment per job. The probes on fake readings (runs/_e23_probe_20261117_074037; LV 5, SE 40, DE 325
target sensors) took nearly the same time for every country (the predictor is fitted on the ~1,500 observed sensors,
whatever the size of the held-out country), so a job is one deployment: the longest estimate is heavy, about 12 min on
the cloud, below the 15 min aimed at, and two deployments would exceed it.

Estimates (ESTIMATED, printed by the summary; they only order the list and feed the simulation): per deployment, the
largest wall seconds this machine measured for the group (LOCAL_SEC) x CLOUD_FACTOR 2 (the cloud machine taken as
twice as slow per job as this one: plan/E23_design.md section 5; not measured for EEA) x, for rule R, the ratio rule R
block 2 / frozen rule measured on DE (R_FACTOR). Memory class estimate = SAFETY 1.25 x LINUX_RATIO 0.7 x the largest
peak this machine measured for the group (macOS peaks are higher: the same code on the cloud machine peaked at about
0.7 of this machine's, internal notes). Order: per class two probe jobs first (deployments 1000 and 1001; rule
R block 2), then longest first, ties by id (cloud/make_jobs_e20._order, the convention of the E20 lists).

Before writing, the script checks: the three template lines (above); evidence/E23_precheck.csv equals the rows
recomputed from data_e23/<year> (code/e23_precheck.py; --skip-data-check skips the recomputation); the precheck's
deployments equal those of splits/e23_<year>_admin/admin_units.csv and splits/e23_<year>_fam/admin_units.csv; every
script, split and data directory named by a command exists. Exit 2 (nothing written) otherwise.

Run (from the project root; ~1 min, ~1 GB, reads the data only to count eligible times):
    .venv/bin/python -I cloud/make_jobs_e23.py
    .venv/bin/python -I cloud/make_jobs_e23.py --skip-data-check --merged cloud_status/jobs_e20e23_session.txt
      (--merged LIST: also simulate the pool on a merged list of E20, E21 and E23 jobs, in its order, with the E20/E21
       estimates of cloud/make_jobs_e20.py; nothing is written for it)
"""

from __future__ import annotations

import argparse
import csv
import logging
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "cloud", ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import make_jobs_e20 as mj20
import run_pool_mem

__all__ = ["CLOUD_FACTOR", "GROUPS", "LOCAL_PEAK_GB", "LOCAL_SEC", "R_BLOCKS", "R_FACTOR", "YEARS", "est_mem_gb",
           "est_sec", "main", "make_e23", "merged_estimates", "templates"]

logger = logging.getLogger(__name__)

PY = mj20.PY
RESUME = mj20.RESUME
OUT_LIST = "cloud_status/jobs_e23_eea.txt"
PRECHECK_CSV = "evidence/E23_precheck.csv"
YEARS: tuple[str, ...] = ("eea2024", "eea2025")
R_YEAR = "eea2024"  # rule R only in 2024 (plan/E23_design.md section 2)
R_BLOCKS: tuple[int, ...] = (2, 3, 4, 5, 6)
GROUPS: tuple[str, ...] = ("e17fam", "heavy", "cheap")
DATASET, SCHEME = "aqs_pm25", "cluster"
RUNS_ROOT, LOG_STEM = "runs/e23_eea", "e23_eea"
TEMPLATE_TAG, TEMPLATE_DEPLOY = "y2024", 1000  # the AQS 2024 administrative rows of jobs_e17_session.txt
PROBES_PER_CLASS = mj20.PROBES_PER_CLASS
# Largest wall seconds per deployment on this machine (M5, single core, fake readings data_e23/dry2024, 2026-11-17,
# runs/_e23_probe_20261117_074037): e17fam LV 139 / SE 135 / DE 150 s; heavy 327 / 330 / 360 s; cheap 193 (252 in the
# --short rerun short_LV/) / 183 / 206 s.
LOCAL_SEC: dict[str, float] = {"e17fam": 150.0, "heavy": 361.0, "cheap": 252.0}
# Rule R block 2 / frozen rule, same deployment (DE 1004) on this machine: e17fam 121.6 / 149.7, heavy 192.5 / 360.3,
# cheap 181.8 / 205.9 (rounded up). One deployment, measured under the shared load: about +-15 %.
R_FACTOR: dict[str, float] = {"e17fam": 0.82, "heavy": 0.54, "cheap": 0.89}
CLOUD_FACTOR = 2.0  # cloud seconds / seconds here, taken from plan/E23_design.md section 5 (estimated, not measured)
# Largest peak RSS (GB) per group on this machine, frozen rule and rule R: e17fam LV 1.94 (SE 1.56, DE 1.49, R DE 1.62);
# heavy SE 2.46 (LV 2.24, DE 2.27, R DE 1.76); cheap LV 2.66 in short_LV/ (chain 2.52; SE 2.49, DE 2.07, R DE 2.03).
LOCAL_PEAK_GB: dict[str, float] = {"e17fam": 1.94, "heavy": 2.46, "cheap": 2.66}
LINUX_RATIO = 0.7  # cloud (Linux) peak / macOS peak of the same code (internal notes: E13-C 0.69-0.72)
SAFETY = mj20.SAFETY  # 1.25, run_pool_mem.py --safety


def est_sec(group: str, rule_r: bool) -> float:
    """Estimated cloud seconds of one deployment of a group (frozen rule, or rule R with rule_r)."""
    return LOCAL_SEC[group] * CLOUD_FACTOR * (R_FACTOR[group] if rule_r else 1.0)


def est_mem_gb(group: str) -> float:
    """Estimated memory class of a group as the pool will hold it: SAFETY x LINUX_RATIO x the local peak."""
    return SAFETY * LINUX_RATIO * LOCAL_PEAK_GB[group]


def templates(session_list: Path) -> dict[str, mj20.BaseJob]:
    """The AQS 2024 administrative row of deployment 1000 per group (checked by make_jobs_e20.e20_bases).

    Raises:
        ValueError: If a group has not exactly one such row or its options are not the expected ones.
    """
    bases = mj20.e20_bases(mj20.read_list(session_list))
    out: dict[str, mj20.BaseJob] = {}
    for g in GROUPS:
        hit = [b for b in bases if b.tag == TEMPLATE_TAG and b.group == g and b.start == TEMPLATE_DEPLOY
               and b.end == TEMPLATE_DEPLOY + 1]
        if len(hit) != 1:
            raise ValueError(f"{session_list}: {len(hit)} rows for {g} {TEMPLATE_TAG} {TEMPLATE_DEPLOY}, want 1")
        b = hit[0]
        if (b.dataset, b.scheme) != (DATASET, SCHEME):
            raise ValueError(f"{b.id}: dataset {b.dataset} scheme {b.scheme}")
        out[g] = b
    return out


def _entry(t: mj20.BaseJob, year: str, a: int, b: int, out: str, log: str) -> tuple[list[str], list[str]]:
    """(entry tokens without the interpreter, check tokens) of a template for one year, chunk, output and log."""
    split = f"splits/e23_{year}_{'fam' if t.group == 'e17fam' else 'admin'}"
    rng = {"--deploy-start": str(a), "--deploy-end": str(b)}
    entry = mj20._set_opts(t.run[2:], {"--splits-dir": split, "--data-dir": f"data_e23/{year}", "--out-dir": out,
                                       "--log-file": log, **rng})
    check = mj20._set_opts(t.check, {"--out-dir": out, **rng})
    return entry, check


def make_e23(tmpl: dict[str, mj20.BaseJob], deploys: dict[str, list[int]], ok_r: dict[tuple[int, int], bool]
             ) -> list[mj20.NewJob]:
    """The E23 jobs (module docstring), ordered.

    Args:
        tmpl: templates() per group.
        deploys: Year -> its deployments (ascending).
        ok_r: (deployment, block) -> runnable under rule R in R_YEAR (pre-check).

    Raises:
        KeyError: When a rule-R (deployment, block) has no pre-check entry.
    """
    jobs: list[mj20.NewJob] = []
    for year in YEARS:
        for g in GROUPS:
            for i in deploys[year]:
                block = f"{DATASET}_{SCHEME}_{i}_{i + 1}"
                out = f"{RUNS_ROOT}/{year}/{g}/{block}"
                entry, check = _entry(tmpl[g], year, i, i + 1, out, f"logs/{LOG_STEM}_{year}_{g}_{block}.log")
                cmd = f"{shlex.join([PY, '-I', *entry])} {RESUME} && {shlex.join(check)}"
                jobs.append(mj20.NewJob(
                    id=f"e23_{year}_{g}_{block}", cls=f"e23{g}_{year}", cmd=cmd, label="frozen", tag=year, group=g,
                    dataset=DATASET, start=i, end=i + 1, est_sec=est_sec(g, False), est_mem_gb=est_mem_gb(g),
                    probe=i in (deploys[year][0], deploys[year][1])))
    for blk in R_BLOCKS:
        rb = f"R_b{blk}"
        for g in GROUPS:
            for i in deploys[R_YEAR]:
                if not ok_r[(i, blk)]:
                    continue
                block = f"{DATASET}_{SCHEME}_{i}_{i + 1}"
                out = f"{RUNS_ROOT}/{rb}/{R_YEAR}/{g}/{block}"
                entry, check = _entry(tmpl[g], R_YEAR, i, i + 1, out, f"logs/{LOG_STEM}_{rb}_{R_YEAR}_{g}_{block}.log")
                run = [PY, "-I", "code/e20_timeorder.py", "run", "--rule", "R", "--block", str(blk), "--", *entry]
                chk20 = [PY, "-I", "cloud/check_chunk_e20.py", "--rule", "R", "--block", str(blk), "--out-dir", out,
                         "--dataset", DATASET, "--scheme", SCHEME, "--deploy-start", str(i), "--deploy-end", str(i + 1)]
                cmd = f"{shlex.join(run)} {RESUME} && {shlex.join(check)} && {shlex.join(chk20)}"
                jobs.append(mj20.NewJob(
                    id=f"e23_{rb}_{R_YEAR}_{g}_{block}", cls=f"e23r{g}_{R_YEAR}", cmd=cmd, label=rb, tag=R_YEAR,
                    group=g, dataset=DATASET, start=i, end=i + 1, est_sec=est_sec(g, True), est_mem_gb=est_mem_gb(g),
                    probe=blk == R_BLOCKS[0] and i in (deploys[R_YEAR][0], deploys[R_YEAR][1])))
    return mj20._order(jobs)


def _units_deploys(path: Path) -> list[int]:
    with path.open(newline="") as fh:
        return sorted(int(r["deploy"]) for r in csv.DictReader(fh))


def _precheck(skip_data: bool) -> tuple[dict[str, list[int]], dict[tuple[int, int], bool], list[str]]:
    """(year -> deployments, (deployment, block) -> rule R runnable in R_YEAR, problems)."""
    import e20_precheck as pc
    import e23_precheck as p23

    problems: list[str] = []
    path = ROOT / PRECHECK_CSV
    if not path.is_file():
        return {}, {}, [f"{PRECHECK_CSV} missing (code/e23_precheck.py writes it)"]
    rows = pc.read_csv(path)
    if not skip_data and not pc.rows_equal(p23.compute(p23.cells(), ROOT), rows):
        problems.append(f"{PRECHECK_CSV} differs from the rows recomputed from data_e23/: rerun code/e23_precheck.py")
    deploys: dict[str, list[int]] = {}
    for y in YEARS:
        dep = sorted(int(r["deploy"]) for r in rows if r["tag"] == y)
        for kind in ("admin", "fam"):
            u = _units_deploys(ROOT / f"splits/e23_{y}_{kind}/admin_units.csv")
            if u != dep:
                problems.append(f"{y}: pre-check deployments {dep[:3]}.. ({len(dep)}) != splits/e23_{y}_{kind} "
                                f"admin_units.csv {u[:3]}.. ({len(u)})")
        if len(dep) < PROBES_PER_CLASS:
            problems.append(f"{y}: {len(dep)} deployments")
        deploys[y] = dep
    ok = {(int(r["deploy"]), b): bool(r[f"ok_{pc.rb_tag('R', b)}"]) for r in rows if r["tag"] == R_YEAR
          for b in R_BLOCKS}
    return deploys, ok, problems


def merged_estimates(path: Path, e23: Sequence[mj20.NewJob]) -> list[mj20.NewJob]:
    """The jobs of a merged list (E20, E21, E23 lines) in its order, with their estimates.

    E20 and E21 estimates as cloud/make_jobs_e20.py computes them (from cloud_status/mem.tsv and
    evidence/E20_precheck.csv without the data recomputation); E23 from make_e23.

    Raises:
        KeyError: For a line whose id none of the three generators makes.
        ValueError: For a line whose command differs from the generated one.
    """
    import e20_precheck as pc

    ok, _deploys, _ = mj20._precheck(True)
    b20 = mj20.e20_bases(mj20.read_list(ROOT / mj20.SESSION_LIST))
    b21 = mj20.e21_bases(mj20.read_list(ROOT / mj20.DEV_FAM_LIST))
    secs, peak = mj20.measured(ROOT / mj20.MEM_TSV)
    known = {j.id: j for j in [*mj20.make_e20(b20, ok, secs, peak, pc.JOB_RULE_BLOCKS), *mj20.make_e21(b21, secs, peak),
                               *e23]}
    out = []
    for j in mj20.read_list(path):
        k = known[j.id]
        if (k.cls, k.cmd) != (j.cls, j.cmd):
            raise ValueError(f"{path}: {j.id} differs from the generated line")
        out.append(k)
    return out


def main(argv: list[str] | None = None) -> int:
    """Write the E23 list and print the summary.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0, or 2 when an input is missing or inconsistent (nothing is written then).
    """
    logging.basicConfig(level=logging.INFO, format="make_jobs_e23: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--skip-data-check", action="store_true", help="do not recompute the pre-check from the data")
    p.add_argument("--cores", type=int, default=64)
    p.add_argument("--mem-budget-gb", type=float, default=105.0)
    p.add_argument("--out", default=OUT_LIST)
    p.add_argument("--merged", default=None, help="also simulate this merged list (E20 + E21 + E23), in its order")
    a = p.parse_args(argv)
    deploys, ok_r, problems = _precheck(a.skip_data_check)
    try:
        tmpl = templates(ROOT / mj20.SESSION_LIST)
    except (OSError, ValueError) as exc:
        problems.append(f"templates: {exc}")
    if problems:
        for msg in problems:
            logger.error("%s", msg)
        return 2
    jobs = make_e23(tmpl, deploys, ok_r)
    problems = mj20._inputs_problems(jobs)
    ids = [j.id for j in jobs]
    if len(set(ids)) != len(ids):
        problems.append("duplicate job ids")
    if problems:
        for msg in problems:
            logger.error("%s", msg)
        return 2
    out = ROOT / a.out
    out.write_text("".join(j.line() + "\n" for j in jobs))
    if run_pool_mem.parse_list(run_pool_mem.filtered_lines(out.read_text())) != [
            run_pool_mem.Job(j.id, j.cls, j.cmd) for j in jobs]:
        raise RuntimeError(f"{out} does not read back as written")
    n_r = sum(j.label != "frozen" for j in jobs)
    left = sum(not v for v in ok_r.values()) * len(GROUPS)
    lines = [f"templates: {', '.join(t.id for t in tmpl.values())} (cloud_status/jobs_e17_session.txt)",
             "deployments: " + ", ".join(f"{y} {len(d)} ({d[0]}-{d[-1]})" for y, d in deploys.items())
             + f"; rule-R jobs left out by the pre-check: {left}",
             *mj20.summary(f"E23 {a.out}", jobs, a.cores, a.mem_budget_gb),
             f"  frozen rule {len(jobs) - n_r} jobs, rule R {n_r} jobs",
             ("(ESTIMATED: largest local seconds per deployment x CLOUD_FACTOR 2 x R_FACTOR for rule R; memory 1.25 x "
              "0.7 x the largest local peak; module docstring)")]
    if a.merged:
        try:
            mjobs = merged_estimates(ROOT / a.merged, jobs)
        except (KeyError, ValueError, OSError) as exc:
            logger.error("--merged %s: %r", a.merged, exc)
            return 2
        lines.append(f"merged {a.merged}: jobs {len(mjobs)}, classes {len({j.cls for j in mjobs})}, CPU hours "
                     f"{sum(j.est_sec for j in mjobs) / 3600:.2f}, longest {max(j.est_sec for j in mjobs) / 60:.1f} min, "
                     f"simulated wall clock ({a.cores} cores, {a.mem_budget_gb:g} GB) "
                     f"{mj20.simulate(mjobs, a.cores, a.mem_budget_gb) / 60:.1f} min")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
