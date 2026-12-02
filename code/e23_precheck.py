"""E23 pre-check: eligible times per block of every country hold-out of the EEA data (counts only, no prediction).

A thin wrapper around code/e20_precheck.py (imported, not changed): its compute_rows takes any object with the
attributes tag, dataset, data_dir, admin_dir and fam_dir, so the EEA years are passed as EeaCell (data_e23/<year>,
splits/e23_<year>_admin, splits/e23_<year>_fam; dataset name aqs_pm25, plan/E23_design.md section 1). Per country
deployment (>= 1000): O = all sensors minus the stored hold-out T; E = the eligible times of the evaluation window
(e20_timeorder.eval_pool, the driver's own function: at least half of O reporting); the 6 blocks of rule R, the
eligible times of each, the frozen counts and the calibration / validation / test counts of rules R and L. Only the
validity of the readings is used, so the fake-readings copies data_e23/dry<year> (same validity) give the same rows
(--data-dir YEAR=DIR, used to show it).

Why: the EEA files have no reading in the last 25 UTC hours of each year (the download service drops the last day,
plan/E23_design.md 1.1 item 3); those hours fall in block 6, so rule R block 6 has fewer eligible test times. The
pre-check shows whether every (deployment, rule, block) of the job list can run; cloud/make_jobs_e23.py reads the CSV
(and recomputes it from the data unless --skip-data-check) and leaves out a rule-R job that cannot run.

Outputs: CSV with the columns of e20_precheck.COLUMNS (tag = eea2024 / eea2025), and a Markdown summary.

Run (from the project root; about 20 s and 1 GB per year):
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONHASHSEED=0 .venv/bin/python -I code/e23_precheck.py --out-csv evidence/E23_precheck.csv \
    --out-md evidence/E23_precheck.md

"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import logging
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e20_precheck as pc
import e20_timeorder as et

__all__ = ["DATASET", "YEARS", "EeaCell", "cells", "compute", "main", "summary_md"]

logger = logging.getLogger(__name__)

DATASET = "aqs_pm25"  # the EEA data keep the AQS dataset name (plan/E23_design.md section 1)
YEARS: tuple[str, ...] = ("eea2024", "eea2025")


@dataclass(frozen=True)
class EeaCell:
    """One EEA year in the shape e20_precheck.compute_rows reads (paths relative to the project root)."""

    tag: str
    data_dir: str
    dataset: str = DATASET

    @property
    def admin_dir(self) -> str:
        """splits/e23_<tag>_admin."""
        return f"splits/e23_{self.tag}_admin"

    @property
    def fam_dir(self) -> str:
        """splits/e23_<tag>_fam."""
        return f"splits/e23_{self.tag}_fam"


def cells(overrides: dict[str, str] | None = None, years: Sequence[str] = YEARS) -> list[EeaCell]:
    """The EEA years, data_e23/<year> unless overridden (e.g. eea2024=data_e23/dry2024).

    Raises:
        ValueError: For an override of an unknown year.
    """
    over = dict(overrides or {})
    bad = sorted(set(over) - set(years))
    if bad:
        raise ValueError(f"unknown years in --data-dir: {bad}")
    return [EeaCell(tag=y, data_dir=over.get(y, f"data_e23/{y}")) for y in years]


def compute(cs: Sequence[EeaCell], root: Path = _ROOT) -> list[dict[str, Any]]:
    """Rows of every year (e20_precheck.compute_rows; one row per country deployment)."""
    rows: list[dict[str, Any]] = []
    for c in cs:
        rows += pc.compute_rows(c, root)  # type: ignore[arg-type]  # duck-typed Cell
    return rows


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stat(vals: Sequence[int]) -> str:
    return f"{min(vals)} / {statistics.median(vals):g} / {max(vals)}"


def summary_md(rows: Sequence[dict[str, Any]], cs: Sequence[EeaCell], csv_path: Path,
               inputs: dict[str, str]) -> str:
    """Markdown summary: per year min / median / max of |E| and per block; the (deployment, rule, block) that cannot
    run; the blocks with eligible times but fewer than their length; input sha256."""
    stamp = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    out = [
        "# E23 pre-check: eligible times per block (country hold-outs of the EEA data)", "",
        (f"Written by `code/e23_precheck.py` ({stamp}; the rows are `code/e20_precheck.py` compute_rows on the EEA "
         "directories). Only the validity of the readings was read and times counted; no prediction, calibration or "
         "coverage was computed. Eligible: at least half of the observed sensors O of the deployment report; "
         "evaluation window: time >= floor(TRAIN_FRAC n_steps); 6 blocks by time index. A (deployment, rule, block) "
         "can run when its calibration block and its test block each hold at least one eligible time."), "",
        f"Rows: `{csv_path.as_posix()}` (one per deployment; sha256 `{_sha256(csv_path)}`).", "",
        "Data directories read: " + ", ".join(f"`{c.tag}` = `{c.data_dir}`" for c in cs) + ".", "",
        "## Per year: minimum / median / maximum over the 23 deployments", "",
        ("| year | deployments | n_steps | split | block length (h) | eligible in the window | frozen n_cal / n_val / "
         "n_test (min) | " + " | ".join(f"block {k}" for k in range(1, et.N_BLOCKS + 1)) + " |"),
        "|---|---|---|---|---|---|---|" + "---|" * et.N_BLOCKS,
    ]
    for c in cs:
        sub = [r for r in rows if r["tag"] == c.tag]
        if not sub:
            continue
        lens = sorted({r[k] for r in sub for k in pc.LEN_COLS})
        out.append(f"| {c.tag} | {len(sub)} ({sub[0]['deploy']}–{sub[-1]['deploy']}) | "
                   f"{', '.join(str(v) for v in sorted({r['n_steps'] for r in sub}))} | "
                   f"{', '.join(str(v) for v in sorted({r['split'] for r in sub}))} | {', '.join(map(str, lens))} | "
                   f"{_stat([r['n_eval_eligible'] for r in sub])} | {min(r['frozen_n_cal'] for r in sub)} / "
                   f"{min(r['frozen_n_val'] for r in sub)} / {min(r['frozen_n_test'] for r in sub)} | "
                   + " | ".join(_stat([r[k] for r in sub]) for k in pc.BLOCK_COLS) + " |")
    out += ["", "## Rule R (blocks 2–6): calibration / validation / test counts (minimum over the deployments)", "",
            "| year | " + " | ".join(pc.rb_tag("R", b) for b in et.R_BLOCKS) + " |",
            "|---|" + "---|" * len(et.R_BLOCKS)]
    for c in cs:
        sub = [r for r in rows if r["tag"] == c.tag]
        cellv = []
        for b in et.R_BLOCKS:
            t = pc.rb_tag("R", b)
            ok = [r for r in sub if r[f"ok_{t}"]]
            cellv.append(f"{min(r[f'ncal_{t}'] for r in ok)} / {min(r[f'nval_{t}'] for r in ok)} / "
                         f"{min(r[f'ntest_{t}'] for r in ok)}, {len(ok)}/{len(sub)} run" if ok else f"0/{len(sub)} run")
        out.append(f"| {c.tag} | " + " | ".join(cellv) + " |")
    bad = pc.skipped(rows)
    out += ["", "## (deployment, rule, block) that cannot run", ""]
    out.append("None: every block of every deployment holds eligible times." if not bad else
               ", ".join(f"{t} {i} {pc.rb_tag(rule, b)}" for t, i, rule, b in bad))
    short = [(r["tag"], r["deploy"], k, r[f"elig_b{k}"], r[f"len_b{k}"]) for r in rows
             for k in range(1, et.N_BLOCKS + 1) if r[f"elig_b{k}"] < r[f"len_b{k}"]]
    out += ["", "## Blocks with fewer eligible times than hours", ""]
    if not short:
        out.append("None.")
    else:
        by_block: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
        for t, i, k, e, n in short:
            by_block.setdefault((t, k), []).append((i, e, n))
        for (t, k), v in sorted(by_block.items()):
            out.append(f"- {t} block {k}: {len(v)} deployments, eligible {min(x[1] for x in v)}–"
                       f"{max(x[1] for x in v)} of {v[0][2]} hours")
    out += ["", "## Inputs (sha256)", ""] + [f"- `{p}` `{h}`" for p, h in inputs.items()] + [""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Compute the rows of both years, write the CSV and the summary.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0, or 2 for a bad --data-dir.
    """
    logging.basicConfig(level=logging.INFO, format="e23_precheck: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out-csv", type=Path, default=Path("evidence/E23_precheck.csv"))
    p.add_argument("--out-md", type=Path, default=Path("evidence/E23_precheck.md"))
    p.add_argument("--data-dir", action="append", default=[], metavar="YEAR=DIR",
                   help="read YEAR from DIR instead of data_e23/YEAR (e.g. the fake copy data_e23/dry2024)")
    a = p.parse_args(argv)
    try:
        cs = cells({k: v for k, _s, v in (s.partition("=") for s in a.data_dir)})
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    rows = compute(cs)
    inputs: dict[str, str] = {}
    for c in cs:
        for f in pc.input_files(c):  # type: ignore[arg-type]  # duck-typed Cell
            inputs[f.relative_to(_ROOT).as_posix()] = _sha256(f)
        logger.info("%s (%s): %d deployments", c.tag, c.data_dir, sum(r["tag"] == c.tag for r in rows))
    pc.write_csv(rows, a.out_csv)
    if not pc.rows_equal(pc.read_csv(a.out_csv), rows):
        raise RuntimeError("the CSV does not read back as written")
    a.out_md.parent.mkdir(parents=True, exist_ok=True)
    a.out_md.write_text(summary_md(rows, cs, a.out_csv, inputs))
    logger.info("%d rows, %d (deployment, rule, block) cannot run", len(rows), len(pc.skipped(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
