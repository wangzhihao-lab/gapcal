"""Merge the job lists of several phases into one list for cloud/run_pool_mem.py, probes of every class first.

A plain ``cat`` of the phase lists puts the first jobs of the later phases hundreds of lines down, so the pool
reaches them late: a phase that cannot run on the machine at all (a missing package, a wrong path) would be noticed
only near the end of a paid session, and its memory class would be measured late. This script keeps every line as it
is and only changes the order:

1. the first ``--probe`` jobs (default 2, the pool's ``--probe-jobs``) of every class, round-robin over the classes
   in order of first appearance;
2. all remaining jobs, round-robin over the input files, each file in its own order (every phase list is sorted from
   long to short, so the merged list stays roughly long to short and all phases advance together).

Job line: ``<name>\\t<class>\\t<command>`` (three tab-separated columns). Empty lines and lines starting with ``#``
are dropped. The script exits with status 2 if a line has fewer than three columns or a job name occurs twice.

Run (on the cloud machine or locally, from the project root):
    python3 -I cloud/merge_jobs.py cloud_status/jobs_e13_admin.txt cloud_status/jobs_e13_alpha.txt \\
        cloud_status/jobs_e14_sens.txt cloud_status/jobs_e13_deep.txt --out cloud_status/jobs_e13.txt
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main", "merge", "read_jobs"]

logger = logging.getLogger(__name__)

Job = tuple[str, str, str]  # (name, class, full line without the newline)


def read_jobs(path: Path) -> list[Job]:
    """Read one job list.

    Args:
        path: File with one ``name<TAB>class<TAB>command`` job per line.

    Returns:
        The jobs in file order as (name, class, line).

    Raises:
        ValueError: If a line has fewer than three tab-separated columns.
    """
    jobs: list[Job] = []
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.rstrip("\r")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t", 2)
        if len(parts) < 3 or not parts[0] or not parts[1] or not parts[2].strip():
            raise ValueError(f"{path}:{no}: expected name<TAB>class<TAB>command")
        jobs.append((parts[0], parts[1], line))
    return jobs


def merge(lists: Sequence[Sequence[Job]], probe: int = 2) -> list[Job]:
    """Order the jobs of several lists: probes of every class first, then round-robin over the lists.

    Args:
        lists: The job lists, one per phase, each in its own order.
        probe: Number of leading jobs of every class that go to the front.

    Returns:
        All jobs, each exactly once.

    Raises:
        ValueError: If a job name occurs more than once or ``probe`` is negative.
    """
    if probe < 0:
        raise ValueError("probe must be >= 0")
    names = Counter(name for jobs in lists for name, _, _ in jobs)
    dup = sorted(n for n, c in names.items() if c > 1)
    if dup:
        raise ValueError(f"duplicate job names: {', '.join(dup[:10])}")

    seen: Counter[str] = Counter()
    by_class: dict[str, list[Job]] = {}
    rest: list[list[Job]] = []
    for jobs in lists:
        tail: list[Job] = []
        for job in jobs:
            cls = job[1]
            if seen[cls] < probe:
                seen[cls] += 1
                by_class.setdefault(cls, []).append(job)
            else:
                tail.append(job)
        rest.append(tail)

    out: list[Job] = []
    for i in range(probe):
        for cls_jobs in by_class.values():
            if i < len(cls_jobs):
                out.append(cls_jobs[i])
    longest = max((len(t) for t in rest), default=0)
    for i in range(longest):
        for tail in rest:
            if i < len(tail):
                out.append(tail[i])
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lists", nargs="+", type=Path, help="job lists, one per phase")
    parser.add_argument("--out", type=Path, required=True, help="merged job list to write")
    parser.add_argument("--probe", type=int, default=2, help="leading jobs of every class moved to the front")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        lists = [read_jobs(p) for p in args.lists]
        merged = merge(lists, args.probe)
    except (OSError, ValueError) as err:
        logger.error("merge_jobs: %s", err)
        return 2
    total = sum(len(jobs) for jobs in lists)
    if len(merged) != total or Counter(j[2] for j in merged) != Counter(j[2] for jobs in lists for j in jobs):
        logger.error("merge_jobs: internal error, the merged list is not a reordering of the inputs")
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(line + "\n" for _, _, line in merged), encoding="utf-8")
    classes = list(dict.fromkeys(cls for _, cls, _ in merged))
    n_front = sum(min(args.probe, sum(1 for j in merged if j[1] == c)) for c in classes)
    logger.info("merged %d jobs of %d lists into %s: %d classes, %d probe jobs first", total, len(lists), args.out,
                len(classes), n_front)
    for path, jobs in zip(args.lists, lists):
        logger.info("  %s: %d jobs, %d classes", path, len(jobs), len({j[1] for j in jobs}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
