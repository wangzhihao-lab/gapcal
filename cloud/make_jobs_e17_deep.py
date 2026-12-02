"""Write the job list of E17 on the IGNNK base (code/e17_deep.py run) for cloud/run_pool_mem.py.

plan/E17_design.md section 3 ("IGNNK supplementary run"): the deployments of E13-C (cloud/make_jobs.py E13_DEEP_CELLS) plus the
administrative pool of the same AQI-437 deployments. Stand-alone file: cloud/make_jobs.py is imported (constants,
E12Job, chunk_ranges, check_e13_deep_admin, e13_deep_summary), not changed.

Cells (split, dataset, scheme, [start, end)), CELLS: E13_DEEP_CELLS (``frozen`` = E12_SPLITS_DIR: aqi437 cluster and
random 30-49, aqi36 cluster, isolated and random 30-49; ``admin`` = E13_ADMIN_SPLITS_DIR: aqi437 1000-1039, the
geometric pool, hold-out name ``cluster``) and ``fam`` = E17_FAM_SPLITS_DIR (aqi437 1000-1039, the pool of the other
administrative units, command with ``--fold-by mask``). The admin and fam ranges are checked against the
admin_units.csv of their split directory.

Each line is ``<job id><TAB><class><TAB><command>`` as the e13_deep phase of cloud/make_jobs.py: class
``e17deep_<dataset>`` (frozen and admin share it) or ``e17deepfam_<dataset>`` (fam: 39 masks instead of 250, a lighter
memory class); job id ``e17deep_<split>_<block>``, block ``<dataset>_<scheme>_<a>_<b>`` (b exclusive); output
``<out root>/<split>/<block>`` (default ``runs/e17_deep``), log ``logs/<log stem>_<split>_<block>.log`` (default
``e17_deep``). Chunks of PER_CHUNK (2) deployments; the first two deployments of the first cluster cell of every
class are probe chunks (one deployment each), interleaved over the classes, then the rest, longest estimate first.
Every command ends with ``&& cloud/check_chunk_e17deep.py ...`` (with ``--fold-by mask`` for fam). One thread per
process: run_pool_mem.py sets the BLAS variables to 1, e17_deep.py (through e13_deep) sets torch to 1 thread and runs
under threadpool_limits(1). The external IGNNK file must be on the machine (cloud/push.sh with PUSH_IGNNK=1).

Estimates SEC_PER_DEPLOY (seconds per deployment on one core, only chunk order and the summary depend on them): the
medians of sec_total of the E13-C cloud run (runs/e13_deep, 140 deployments, c9i at 1-minute load about 47) plus its
sec_gbm median for the extra raw-score GBM, rounded up: aqi36 frozen 134 + 16 -> 150 (the largest of the three
schemes); aqi437 frozen 998 + 62 -> 1060; aqi437 admin 1250 + 62 -> 1320; fam not measured, taken as admin (training,
the leave-one-out passes and the GBMs do not shrink; only the Gamma passes, about 97 s, do).

``--splits`` keeps only some splits; ``--schemes``, ``--only-datasets``, ``--limit-per-cell`` (first N deployments of
every cell) as the e13_deep phase. The summary (per class and split: chunks, deployments, CPU hours) goes to standard
output.

Run (from the project root):
    .venv/bin/python -I cloud/make_jobs_e17_deep.py \
    --out cloud_status/jobs_e17_deep.txt
    (local dry run: --out cloud_status/jobs_e17_deep_dry.txt --only-datasets aqi36 --limit-per-cell 1
    --out-root runs/_e17_deep_dryrun --log-stem e17_deep_dryrun)
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_CLOUD_DIR = Path(__file__).resolve().parent
if str(_CLOUD_DIR) not in sys.path:
    sys.path.insert(0, str(_CLOUD_DIR))

import make_jobs as mj

__all__ = ["CELLS", "SEC_PER_DEPLOY", "SPLITS", "E17DeepJob", "check_admin", "main", "make_jobs", "summary"]

logger = logging.getLogger(__name__)

SCRIPT = "code/e17_deep.py"
CHECK = "cloud/check_chunk_e17deep.py"
ID_PREFIX = "e17deep_"
DRIVER = "e17deep"
# split -> --splits-dir of code/e17_deep.py
SPLITS: dict[str, str] = {"frozen": mj.E12_SPLITS_DIR, "admin": mj.E13_ADMIN_SPLITS_DIR, "fam": mj.E17_FAM_SPLITS_DIR}
# split -> --fold-by (None: the driver's default, sensor; the command does not carry the flag)
FOLD_BY: dict[str, str | None] = {"frozen": None, "admin": None, "fam": "mask"}
CLASS_PREFIX: dict[str, str] = {"frozen": "e17deep_", "admin": "e17deep_", "fam": "e17deepfam_"}
CELLS: tuple[tuple[str, str, str, int, int], ...] = (
    *mj.E13_DEEP_CELLS, ("fam", "aqi437", mj.E13_ADMIN_SCHEME, 1000, 1040))
SEC_PER_DEPLOY: dict[tuple[str, str], float] = {
    ("frozen", "aqi36"): 150.0, ("frozen", "aqi437"): 1060.0, ("admin", "aqi437"): 1320.0,
    ("fam", "aqi437"): 1320.0}
PER_CHUNK = 2
PROBES_PER_CLASS = mj.E12_PROBES_PER_CLASS
PROBE_SCHEME = mj.E12_PROBE_SCHEME


@dataclass(frozen=True)
class E17DeepJob(mj.E12Job):
    """One chunk: code/e17_deep.py run on one cell (split, dataset, scheme) and a run of deployments.

    Attributes:
        split: "frozen", "admin" or "fam".
    """

    split: str = "frozen"

    @property
    def name(self) -> str:
        """Job id: ``e17deep_<split>_<block>``."""
        return f"{ID_PREFIX}{self.split}_{self.block}"

    @property
    def cls(self) -> str:
        """Memory class of the pool: ``e17deep_<dataset>`` or ``e17deepfam_<dataset>``."""
        return f"{CLASS_PREFIX[self.split]}{self.dataset}"

    @property
    def splits_dir(self) -> str:
        """--splits-dir of the driver."""
        return SPLITS[self.split]

    def command(self) -> str:
        """The shell command (from the project root): e17_deep.py run, then cloud/check_chunk_e17deep.py."""
        rng = ["--deploy-start", str(self.start), "--deploy-end", str(self.end)]
        fold = FOLD_BY[self.split]
        fold_args = ["--fold-by", fold] if fold else []
        run = [mj.PYTHON, "-I", SCRIPT, "run", "--splits-dir", self.splits_dir, "--data-dir", "data", *fold_args,
               "--out-dir", self.out_dir, "--log-file", self.log_file, "--datasets", self.dataset, "--schemes",
               self.scheme, *rng]
        check = [mj.PYTHON, "-I", CHECK, "--out-dir", self.out_dir, "--dataset", self.dataset, "--scheme",
                 self.scheme, *rng, *fold_args]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)}"


def make_jobs(datasets: Sequence[str] | None = None, schemes: Sequence[str] = mj.SCHEMES,
              splits: Sequence[str] = tuple(SPLITS), limit_per_cell: int | None = None,
              out_root: str = "runs/e17_deep", log_stem: str = "e17_deep",
              cells: Sequence[tuple[str, str, str, int, int]] = CELLS) -> list[E17DeepJob]:
    """All chunks: probe chunks first (interleaved over the classes), then the rest, longest first.

    Args:
        datasets: Only the cells of these datasets (default all of cells).
        schemes: Only the cells of these hold-out schemes.
        splits: Only the cells of these splits.
        limit_per_cell: Only the first N deployments of every cell.
        out_root: Chunk directories are <out_root>/<split>/<block>.
        log_stem: Log files are logs/<log_stem>_<split>_<block>.log.
        cells: (split, dataset, scheme, start, end) cells.

    Returns:
        The jobs in list order.

    Raises:
        ValueError: For an unknown dataset, scheme or split, a cell without estimate, an empty range, no cell left,
            or limit_per_cell < 1.
    """
    names = list(dict.fromkeys(c[1] for c in cells)) if datasets is None else list(datasets)
    bad = ([d for d in names if d not in {c[1] for c in cells}] + [s for s in schemes if s not in mj.SCHEMES]
           + [s for s in splits if s not in SPLITS] + [c[0] for c in cells if c[0] not in SPLITS]
           + [f"{c[0]}/{c[1]}" for c in cells if (c[0], c[1]) not in SEC_PER_DEPLOY])
    if bad:
        raise ValueError(f"unknown dataset, scheme or split, or cell without estimate: {bad}")
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    chosen = [c for c in cells if c[1] in names and c[2] in schemes and c[0] in splits]
    if not chosen:
        raise ValueError("no cell left after --only-datasets / --schemes / --splits")
    root = out_root.rstrip("/")
    probes: list[list[E17DeepJob]] = []
    rest: list[E17DeepJob] = []
    for cls in dict.fromkeys(f"{CLASS_PREFIX[c[0]]}{c[1]}" for c in chosen):
        mine = [c for c in chosen if f"{CLASS_PREFIX[c[0]]}{c[1]}" == cls]
        probe_cell = next((c for c in mine if c[2] == PROBE_SCHEME), mine[0])
        cls_probes: list[E17DeepJob] = []
        for cell in mine:
            split, ds, scheme, a, b = cell
            if b <= a:
                raise ValueError(f"empty deployment range in cell {cell}")
            if limit_per_cell is not None:
                b = min(b, a + limit_per_cell)
            sec = SEC_PER_DEPLOY[(split, ds)]

            def job(lo: int, hi: int, probe: bool, split: str = split, scheme: str = scheme, ds: str = ds,
                    sec: float = sec) -> E17DeepJob:
                block = f"{ds}_{scheme}_{lo}_{hi}"
                return E17DeepJob(driver=DRIVER, dataset=ds, scheme=scheme, start=lo, end=hi,
                                  out_dir=f"{root}/{split}/{block}", log_file=f"logs/{log_stem}_{split}_{block}.log",
                                  est_sec=(hi - lo) * sec, probe=probe, split=split)

            lo = a
            if cell == probe_cell:
                n_probe = min(PROBES_PER_CLASS, b - a)
                cls_probes = [job(a + k, a + k + 1, True) for k in range(n_probe)]
                lo = a + n_probe
            if lo < b:
                rest.extend(job(x, y, False) for x, y in mj.chunk_ranges(lo, b, sec, per_chunk=PER_CHUNK))
        probes.append(cls_probes)
    probes.sort(key=lambda p: -p[0].est_sec if p else 0.0)
    ordered = [p[r] for r in range(PROBES_PER_CLASS) for p in probes if r < len(p)]
    rest.sort(key=lambda j: (-j.est_sec, j.name))
    return ordered + rest


def check_admin(cells: Sequence[tuple[str, str, str, int, int]], root: Path = mj.PROJECT_ROOT) -> list[str]:
    """The admin and fam cells must name exactly the deployments of their dataset in their admin_units.csv."""
    problems: list[str] = []
    for split in ("admin", "fam"):
        mine = [("admin", *c[1:]) for c in cells if c[0] == split]  # check_e13_deep_admin checks split "admin"
        problems += mj.check_e13_deep_admin(root / SPLITS[split] / "admin_units.csv", mine)
    return problems


def summary(jobs: Sequence[E17DeepJob]) -> str:
    """Chunks, deployments and estimated CPU hours per class and split and in total (e13_deep_summary)."""
    return mj.e13_deep_summary(jobs) + ("\n(estimates: E13-C cloud medians plus the raw-score GBM; fam taken as admin, "
                                        "not measured)")


def main(argv: list[str] | None = None) -> int:
    """Write the job list and print its summary.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0 on success, 2 on a bad argument or an admin range that differs from admin_units.csv.
    """
    logging.basicConfig(level=logging.INFO, format="make_jobs_e17_deep: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only-datasets", nargs="+", default=None)
    p.add_argument("--schemes", nargs="+", default=list(mj.SCHEMES))
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--limit-per-cell", type=int, default=None)
    p.add_argument("--out-root", default="runs/e17_deep")
    p.add_argument("--log-stem", default="e17_deep")
    args = p.parse_args(argv)
    try:
        jobs = make_jobs(args.only_datasets, args.schemes, args.splits, args.limit_per_cell, args.out_root,
                         args.log_stem)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    used = [c for c in CELLS if any((j.split, j.dataset, j.scheme) == c[:3] for j in jobs)]
    problems = check_admin(used)
    if problems:
        for msg in problems:
            logger.error("%s", msg)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{summary(jobs)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
