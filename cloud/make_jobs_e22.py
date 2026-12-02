"""Write the job list of E22 (IGNNK base on the AQS 2024 and AURN 2024 confirmation data) for cloud/run_pool_mem.py.

plan/E20_design.md section 3.1: AQS 2024, every whole-state deployment of the family pool (splits/e17_conf_y2024_fam),
and AURN 2024, every whole-region deployment (splits/e17_conf_aurn2024_fam); driver code/e22_deep_conf.py run
(code/e17_deep.py run with the IGNNK set-up of the confirmation data: AQI setting, W = exp(-d / 100 km)), --fold-by
mask, scheme ``cluster`` (the family pool stores its whole-unit hold-outs under that name). Stand-alone file; no
existing script is imported or changed.

The deployments are counted from the split directory, not typed in: meta.json datasets.<name> (deploy_start,
deploy_end, n_kept) must agree with each other and with the rows of admin_units.csv for the dataset (one row per
deployment, consecutive from deploy_start); otherwise exit 2.

One deployment per job. Each line is ``<job id><TAB><class><TAB><command>`` (as cloud_status/jobs_e17_session.txt):
job id ``e22deep_<year>_<block>``, class ``e22deep_<dataset>`` (one memory class per dataset: the pool estimates it
from the first two jobs of the class, then 1.25 x the measured peak), block ``<dataset>_cluster_<a>_<b>`` (b
exclusive), output ``runs/e22_deep/<year>/<block>/``, log ``logs/e22_deep_<year>_<block>.log``; year ``y2024`` or
``aurn2024``. Order: the first two jobs of every class (probes; AQS first), then the remaining AQS jobs, then the
remaining AURN jobs (the pool starts later jobs that fit while the head waits for memory).

A job succeeds when all three parts exit 0: the run (with ``${POOL_RESUME:-}``: --resume after an interrupted
attempt), cloud/check_chunk_e17deep.py --fold-by mask (deploy.csv holds exactly the deployment, base ignnk with the
fourteen e17_deep variants, failures.csv empty, pinned IGNNK sha256 and one torch thread in every config*.json,
floors, O family not narrower; it is dataset-agnostic, so it is used unchanged), and code/e22_deep_conf.py
check-graph (every config*.json records the graph rule, L = 100 km, no threshold and the sha256 of the driver on the
machine).

Run (from the project root):
    .venv/bin/python -I cloud/make_jobs_e22.py \
    --out cloud_status/jobs_e22_deep.txt
    (local dry run: --out cloud_status/jobs_e22_deep_dry.txt --limit-per-cell 1 --out-root runs/_e22_deep_dryrun
    --log-stem e22_deep_dryrun)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ["CELLS", "SEC_PER_DEPLOY", "E22Job", "cell_range", "main", "make_jobs", "summary"]

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = ".venv/bin/python"
DRIVER = "code/e22_deep_conf.py"
CHECK = "cloud/check_chunk_e17deep.py"
SCHEME = "cluster"
FOLD_BY = "mask"
PROBES_PER_CLASS = 2
# year label -> (dataset, --data-dir, --splits-dir)
CELLS: dict[str, tuple[str, str, str]] = {
    "y2024": ("aqs_pm25", "data_e17/y2024", "splits/e17_conf_y2024_fam"),
    "aurn2024": ("aurn_pm25", "data_e17/aurn2024", "splits/e17_conf_aurn2024_fam"),
}
# seconds per deployment on one local M5 core, 750 epochs (internal notes): order and summary only
SEC_PER_DEPLOY: dict[str, float] = {"y2024": 1500.0, "aurn2024": 280.0}


@dataclass(frozen=True)
class E22Job:
    """One job: one deployment of one cell.

    Attributes:
        year: Cell label (key of CELLS).
        deploy: Deployment index.
        out_root: Root of the output directories.
        log_stem: Stem of the log files.
        probe: One of the first PROBES_PER_CLASS jobs of its class.
    """

    year: str
    deploy: int
    out_root: str = "runs/e22_deep"
    log_stem: str = "e22_deep"
    probe: bool = False

    @property
    def dataset(self) -> str:
        """Dataset name."""
        return CELLS[self.year][0]

    @property
    def block(self) -> str:
        """``<dataset>_cluster_<a>_<b>``."""
        return f"{self.dataset}_{SCHEME}_{self.deploy}_{self.deploy + 1}"

    @property
    def name(self) -> str:
        """Job id."""
        return f"e22deep_{self.year}_{self.block}"

    @property
    def cls(self) -> str:
        """Memory class of the pool."""
        return f"e22deep_{self.dataset}"

    @property
    def out_dir(self) -> str:
        """Output directory."""
        return f"{self.out_root.rstrip('/')}/{self.year}/{self.block}"

    @property
    def log_file(self) -> str:
        """Log file of the driver."""
        return f"logs/{self.log_stem}_{self.year}_{self.block}.log"

    @property
    def est_sec(self) -> float:
        """Estimated seconds on one local core."""
        return SEC_PER_DEPLOY[self.year]

    def command(self) -> str:
        """Run, chunk check, graph check (from the project root)."""
        ds, data_dir, splits_dir = CELLS[self.year]
        rng = ["--deploy-start", str(self.deploy), "--deploy-end", str(self.deploy + 1)]
        run = [PYTHON, "-I", DRIVER, "run", "--splits-dir", splits_dir, "--data-dir", data_dir, "--fold-by", FOLD_BY,
               "--out-dir", self.out_dir, "--log-file", self.log_file, "--datasets", ds, "--schemes", SCHEME, *rng]
        check = [PYTHON, "-I", CHECK, "--out-dir", self.out_dir, "--dataset", ds, "--scheme", SCHEME, *rng,
                 "--fold-by", FOLD_BY]
        graph = [PYTHON, "-I", DRIVER, "check-graph", "--out-dir", self.out_dir, "--dataset", ds]
        return f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)} && {shlex.join(graph)}"

    def line(self) -> str:
        """Job-list line: id, TAB, class, TAB, command."""
        return f"{self.name}\t{self.cls}\t{self.command()}"


def cell_range(year: str, root: Path = PROJECT_ROOT) -> tuple[int, int]:
    """[deploy_start, deploy_end) of a cell, from its split directory, cross-checked.

    Args:
        year: Cell label.
        root: Project root.

    Returns:
        (start, end), end exclusive.

    Raises:
        ValueError: If meta.json and admin_units.csv disagree or the deployments are not consecutive.
    """
    ds, _, splits_dir = CELLS[year]
    sdir = root / splits_dir
    meta = json.loads((sdir / "meta.json").read_text())["datasets"][ds]
    a, b, n = int(meta["deploy_start"]), int(meta["deploy_end"]), int(meta["n_kept"])
    with (sdir / "admin_units.csv").open(newline="") as fh:
        deps = sorted(int(r["deploy"]) for r in csv.DictReader(fh) if r["dataset"] == ds)
    if b - a != n or deps != list(range(a, b)) or not (sdir / str(meta["npz"])).is_file():
        raise ValueError(f"{splits_dir}: meta.json {ds} [{a}, {b}) n_kept {n} vs admin_units.csv deployments "
                         f"{deps[:3]}..{deps[-3:]} ({len(deps)}), or split file {meta.get('npz')} missing")
    return a, b


def make_jobs(years: Sequence[str] = tuple(CELLS), limit_per_cell: int | None = None,
              out_root: str = "runs/e22_deep", log_stem: str = "e22_deep", root: Path = PROJECT_ROOT
              ) -> list[E22Job]:
    """All jobs in list order.

    Args:
        years: Cells to include.
        limit_per_cell: Only the first N deployments of every cell.
        out_root: Output root.
        log_stem: Log stem.
        root: Project root (split directories).

    Returns:
        Probe jobs (first PROBES_PER_CLASS of every cell, AQS first), then the rest cell by cell.

    Raises:
        ValueError: For an unknown cell, limit_per_cell < 1 or a split directory that does not check.
    """
    bad = [y for y in years if y not in CELLS]
    if bad or not years:
        raise ValueError(f"unknown or no cells: {bad}")
    if limit_per_cell is not None and limit_per_cell < 1:
        raise ValueError("limit_per_cell must be >= 1")
    probes: list[E22Job] = []
    rest: list[E22Job] = []
    for year in sorted(years, key=lambda y: -SEC_PER_DEPLOY[y]):
        a, b = cell_range(year, root)
        if limit_per_cell is not None:
            b = min(b, a + limit_per_cell)
        for i in range(a, b):
            is_probe = i - a < PROBES_PER_CLASS
            (probes if is_probe else rest).append(E22Job(year, i, out_root, log_stem, is_probe))
    return probes + rest


def summary(jobs: Sequence[E22Job]) -> str:
    """Jobs and estimated local core hours per class and in total."""
    lines = []
    for cls in dict.fromkeys(j.cls for j in jobs):
        mine = [j for j in jobs if j.cls == cls]
        lines.append(f"  {cls}: jobs {len(mine)} (probes {sum(j.probe for j in mine)}), deployments "
                     f"{mine[0].deploy}..{mine[-1].deploy if len(mine) == 1 else max(j.deploy for j in mine)}, "
                     f"local core hours {sum(j.est_sec for j in mine) / 3600:.1f}")
    lines.append(f"total: jobs {len(jobs)}, local core hours {sum(j.est_sec for j in jobs) / 3600:.1f} "
                 "(estimate on one local M5 core; the cloud core was 3.8-4.9x slower for IGNNK in E13-C)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Write the job list and print its summary.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0 on success, 2 on a bad argument or a split directory that does not check.
    """
    logging.basicConfig(level=logging.INFO, format="make_jobs_e22: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--years", nargs="+", default=list(CELLS), choices=list(CELLS))
    p.add_argument("--limit-per-cell", type=int, default=None)
    p.add_argument("--out-root", default="runs/e22_deep")
    p.add_argument("--log-stem", default="e22_deep")
    args = p.parse_args(argv)
    try:
        jobs = make_jobs(args.years, args.limit_per_cell, args.out_root, args.log_stem)
    except (ValueError, OSError, KeyError) as exc:
        logger.error("%s", exc)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(j.line() + "\n" for j in jobs))
    sys.stdout.write(f"wrote {args.out}\n{summary(jobs)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
