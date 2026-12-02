"""E20 pre-check: eligible times per block of every administrative hold-out deployment of the confirmation data.

Only the data and the splits are read and times are counted; nothing is predicted, calibrated or covered. For each of
the three confirmation sets (AQS 2024, AQS 2022, AURN 2024; data_e17/<tag>, splits/e17_conf_<tag>_admin) and every
stored administrative deployment (scheme "cluster", deployment >= 1000):

* O = all sensors minus the stored hold-out T (e12_splits.load_splits, as the readers that e12_splits.install puts
  in e7_common); the fam splits (splits/e17_conf_<tag>_fam, used by the e17fam group) must store the same T.
* E = the eligible times of the evaluation window, exactly as uk_gate1.sample_times (uk_gate1.py:226-230): at least
  min_valid_frac (0.5) of O reporting, time >= floor(TRAIN_FRAC n_steps). The code is e20_timeorder.eval_pool, the
  function the driver itself uses, with the gate-1 settings of every entry (E7Config().gate1).
* The 6 blocks of e20_timeorder.block_edges, the eligible times of each, the frozen counts (e20_timeorder.
  frozen_counts) and, for rule R (blocks 2..6) and rule L (blocks 3..6), the calibration, validation and test counts
  of e20_timeorder.r_counts. A (deployment, rule, block) can run when both its calibration block and its test block
  hold at least one eligible time (R block b: blocks b-1 and b; L block b: blocks 1 and b).

Outputs: a CSV with one row per deployment (counts per block, counts and an ok flag per rule and block) and a Markdown
summary (per set: minimum and median of |E| and of every block; the (deployment, rule, block) that cannot run; sha256
of the inputs and of the CSV). cloud/make_jobs_e20.py recomputes the rows from the data and requires them to equal
the CSV.

Run (from the project root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .venv/bin/python -I code/e20_precheck.py \
    --out-csv evidence/E20_precheck.csv --out-md evidence/E20_precheck.md
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import logging
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_common as ec
import e10_local as e10
import e12_splits
import e20_timeorder as et

__all__ = ["ALL_RULE_BLOCKS", "CELLS", "COLUMNS", "JOB_RULE_BLOCKS", "Cell", "compute_rows", "input_files",
           "main", "rb_tag", "read_csv", "rows_equal", "skipped", "summary_md", "write_csv"]

logger = logging.getLogger(__name__)

SCHEME = "cluster"  # the administrative deployments are stored under the hold-out name "cluster"
MIN_DEPLOY = 1000


@dataclass(frozen=True)
class Cell:
    """One confirmation set: tag and dataset name; data and split directories relative to the project root."""

    tag: str
    dataset: str

    @property
    def data_dir(self) -> str:
        """data_e17/<tag>."""
        return f"data_e17/{self.tag}"

    @property
    def admin_dir(self) -> str:
        """splits/e17_conf_<tag>_admin."""
        return f"splits/e17_conf_{self.tag}_admin"

    @property
    def fam_dir(self) -> str:
        """splits/e17_conf_<tag>_fam."""
        return f"splits/e17_conf_{self.tag}_fam"


CELLS: tuple[Cell, ...] = (Cell("y2024", "aqs_pm25"), Cell("y2022", "aqs_pm25"), Cell("aurn2024", "aurn_pm25"))
ALL_RULE_BLOCKS: tuple[tuple[str, int], ...] = (*[("R", b) for b in et.R_BLOCKS], *[("L", b) for b in et.L_BLOCKS])
# the rule-blocks of the cloud job list (plan/E20_design.md 1.2: R 2..6, L 4 and 6)
JOB_RULE_BLOCKS: tuple[tuple[str, int], ...] = (*[("R", b) for b in et.R_BLOCKS], ("L", 4), ("L", 6))
BLOCK_COLS = [f"elig_b{k}" for k in range(1, et.N_BLOCKS + 1)]
LEN_COLS = [f"len_b{k}" for k in range(1, et.N_BLOCKS + 1)]


def rb_tag(rule: str, block: int) -> str:
    """R_b2 ... R_b6, L_b3 ... L_b6 (directory names of the job list)."""
    return f"{rule}_b{block}"


RB_COLS = [c for r, b in ALL_RULE_BLOCKS for c in (f"ncal_{rb_tag(r, b)}", f"nval_{rb_tag(r, b)}",
                                                     f"ntest_{rb_tag(r, b)}", f"ok_{rb_tag(r, b)}")]
COLUMNS = ["tag", "dataset", "deploy", "unit_type", "unit_id", "n_targets", "n_observed", "n_steps", "split",
           "n_eval_eligible", "frozen_n_cal", "frozen_n_val", "frozen_n_test", *LEN_COLS, *BLOCK_COLS, *RB_COLS]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_files(cell: Cell, root: Path = _ROOT) -> list[Path]:
    """The data file and the admin and fam splits files of a set."""
    return [root / cell.data_dir / "clean" / f"{cell.dataset}.npz",
            *sorted((root / cell.admin_dir).glob(f"splits_{cell.dataset}_{SCHEME}_*.npz")),
            root / cell.admin_dir / "admin_units.csv",
            *sorted((root / cell.fam_dir).glob(f"splits_{cell.dataset}_{SCHEME}_*.npz"))]


def _units(path: Path) -> dict[int, dict[str, str]]:
    with path.open(newline="") as fh:
        return {int(r["deploy"]): r for r in csv.DictReader(fh)}


def compute_rows(cell: Cell, root: Path = _ROOT) -> list[dict[str, Any]]:
    """One row per stored administrative deployment of a set (see the module docstring).

    Args:
        cell: The set.
        root: Project root.

    Returns:
        Rows with the keys COLUMNS (integers, strings and booleans).

    Raises:
        RuntimeError: If the fam splits store another T, or admin_units.csv disagrees with the splits.
    """
    cfg = ec.E7Config()
    gcfg = cfg.gate1
    ds = e10.load_dataset(root / cell.data_dir, cell.dataset, cfg)
    n_sensors = int(ds.values.shape[1])
    admin = e12_splits.load_splits(root / cell.admin_dir, [cell.dataset])[(cell.dataset, SCHEME)]
    fam = e12_splits.load_splits(root / cell.fam_dir, [cell.dataset])[(cell.dataset, SCHEME)]
    units = _units(root / cell.admin_dir / "admin_units.csv")
    deps = sorted(i for i in admin if i >= MIN_DEPLOY)
    if sorted(i for i in fam if i >= MIN_DEPLOY) != deps or sorted(units) != deps:
        raise RuntimeError(f"{cell.tag}: deployments of admin splits, fam splits and admin_units.csv differ")
    rows: list[dict[str, Any]] = []
    for i in deps:
        t_set = admin[i]["T"]
        if not np.array_equal(t_set, fam[i]["T"]):
            raise RuntimeError(f"{cell.tag} #{i}: fam splits store another hold-out T")
        obs = np.setdiff1d(np.arange(n_sensors), t_set, assume_unique=True)
        u = units[i]
        if int(u["n_targets"]) != t_set.size or int(u["n_observed"]) != obs.size:
            raise RuntimeError(f"{cell.tag} #{i}: admin_units.csv counts {u['n_targets']}/{u['n_observed']} != "
                               f"{t_set.size}/{obs.size}")
        pool = et.eval_pool(ds, obs, gcfg)
        e = pool.eligible
        edges = et.block_edges(pool.split, pool.n_steps)
        n_b = np.diff(np.searchsorted(e, edges, side="left"))
        n_cal, n_val, n_test = et.frozen_counts(e.size, gcfg)
        row: dict[str, Any] = {
            "tag": cell.tag, "dataset": cell.dataset, "deploy": i, "unit_type": u["unit_type"],
            "unit_id": u["unit_id"], "n_targets": int(t_set.size), "n_observed": int(obs.size),
            "n_steps": pool.n_steps, "split": pool.split, "n_eval_eligible": int(e.size), "frozen_n_cal": n_cal,
            "frozen_n_val": n_val, "frozen_n_test": n_test,
            **{c: int(v) for c, v in zip(LEN_COLS, np.diff(edges), strict=True)},
            **{c: int(v) for c, v in zip(BLOCK_COLS, n_b, strict=True)},
        }
        for rule, b in ALL_RULE_BLOCKS:
            c, t = et.cal_test_blocks(rule, b)
            nc, nv, nt = et.r_counts(int(n_b[c - 1]), int(n_b[t - 1]), n_cal, n_val, n_test)
            tag = rb_tag(rule, b)
            row.update({f"ncal_{tag}": nc, f"nval_{tag}": nv, f"ntest_{tag}": nt, f"ok_{tag}": nc > 0 and nt > 0})
        rows.append(row)
    return rows


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write the rows (booleans as 1 / 0)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: int(v) if isinstance(v, bool) else v for k, v in r.items()})


def read_csv(path: Path) -> list[dict[str, Any]]:
    """Rows of a pre-check CSV, typed as compute_rows returns them."""
    text_cols = {"tag", "dataset", "unit_type", "unit_id"}
    out = []
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out.append({k: (v if k in text_cols else bool(int(v)) if k.startswith("ok_") else int(v))
                        for k, v in r.items()})
    return out


def rows_equal(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> bool:
    """Same rows in the same order, value by value over COLUMNS."""
    return len(a) == len(b) and all(all(x[c] == y[c] for c in COLUMNS) for x, y in zip(a, b, strict=True))


def skipped(rows: Sequence[dict[str, Any]], rule_blocks: Sequence[tuple[str, int]] = ALL_RULE_BLOCKS
            ) -> list[tuple[str, int, str, int]]:
    """(tag, deploy, rule, block) that cannot run (no eligible time in the calibration or the test block)."""
    return [(r["tag"], r["deploy"], rule, b) for r in rows for rule, b in rule_blocks if not r[f"ok_{rb_tag(rule, b)}"]]


def _stat(vals: Sequence[int]) -> str:
    return f"{min(vals)} / {statistics.median(vals):g}"


def summary_md(rows: Sequence[dict[str, Any]], csv_path: Path, inputs: dict[str, str]) -> str:
    """The Markdown summary (no prediction, no coverage)."""
    stamp = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    out = [
        "# E20 pre-check: eligible times per block (administrative hold-outs of the confirmation data)", "",
        (f"Written by `code/e20_precheck.py` ({stamp}). Only data and splits were read and times counted; no "
        "prediction, calibration or coverage was computed. Eligible: at least half of the observed sensors O of the "
        "deployment report (`uk_gate1.py:226-230`, via `e20_timeorder.eval_pool`); evaluation window: time >= "
        "floor(TRAIN_FRAC n_steps); 6 blocks by time index (`e20_timeorder.block_edges`). A (deployment, rule, "
        "block) can run when its calibration block and its test block each hold at least one eligible time (R "
        "block b: blocks b-1 and b; L block b: blocks 1 and b)."), "",
        f"Rows: `{csv_path.as_posix()}` (one per deployment; sha256 `{_sha256(csv_path)}`).", "",
        "## Per set: minimum / median over the deployments", "",
        "| set | deployments | block length (h) | eligible in the window | frozen n_cal / n_val / n_test (min) | "
        + " | ".join(f"block {k}" for k in range(1, et.N_BLOCKS + 1)) + " |",
        "|---|---|---|---|---|" + "---|" * et.N_BLOCKS,
    ]
    for cell in CELLS:
        sub = [r for r in rows if r["tag"] == cell.tag]
        if not sub:
            continue
        lens = sorted({r[c] for r in sub for c in LEN_COLS})
        out.append(f"| {cell.tag} ({cell.dataset}) | {len(sub)} ({sub[0]['deploy']}–{sub[-1]['deploy']}) | "
                   f"{', '.join(map(str, lens))} | {_stat([r['n_eval_eligible'] for r in sub])} | "
                   f"{min(r['frozen_n_cal'] for r in sub)} / {min(r['frozen_n_val'] for r in sub)} / "
                   f"{min(r['frozen_n_test'] for r in sub)} | "
                   + " | ".join(_stat([r[c] for r in sub]) for c in BLOCK_COLS) + " |")
    out += ["", ("## Calibration and test counts per rule and block (minimum / median over the deployments that can "
            "run; the job list runs R_b2…R_b6, L_b4, L_b6)"), "",
            "| set | " + " | ".join(rb_tag(r, b) for r, b in ALL_RULE_BLOCKS) + " |",
            "|---|" + "---|" * len(ALL_RULE_BLOCKS)]
    for cell in CELLS:
        sub = [r for r in rows if r["tag"] == cell.tag]
        cells = []
        for rule, b in ALL_RULE_BLOCKS:
            t = rb_tag(rule, b)
            ok = [r for r in sub if r[f"ok_{t}"]]
            cells.append(f"cal {_stat([r[f'ncal_{t}'] for r in ok])}, test {_stat([r[f'ntest_{t}'] for r in ok])}, "
                         f"{len(ok)}/{len(sub)} run" if ok else f"0/{len(sub)} run")
        out.append(f"| {cell.tag} | " + " | ".join(cells) + " |")
    bad = skipped(rows)
    out += ["", "## (deployment, rule, block) that cannot run", ""]
    if not bad:
        out.append("None: every block of every deployment holds eligible times.")
    else:
        out += [("| set | deployment | unit | rule, block | eligible in the calibration block | eligible in the test "
                "block | in the job list |"), "|---|---|---|---|---|---|---|"]
        by_key = {(r["tag"], r["deploy"]): r for r in rows}
        for tag, i, rule, b in bad:
            r = by_key[(tag, i)]
            c, t = et.cal_test_blocks(rule, b)
            out.append(f"| {tag} | {i} | {r['unit_type']} {r['unit_id']} | {rb_tag(rule, b)} | {r[f'elig_b{c}']} "
                       f"(block {c}) | {r[f'elig_b{t}']} (block {t}) | "
                       f"{'yes: left out' if (rule, b) in JOB_RULE_BLOCKS else 'no'} |")
    low = [(r["tag"], r["deploy"], k) for r in rows for k in range(1, et.N_BLOCKS + 1)
           if 0 < r[f"elig_b{k}"] < r[f"len_b{k}"] // 2]
    out += ["", "## Blocks with eligible times but fewer than half of their hours (they run, with fewer times)", ""]
    out.append(", ".join(f"{t} {i} block {k} ({next(r for r in rows if r['tag'] == t and r['deploy'] == i)[f'elig_b{k}']})"
                         for t, i, k in low) or "None.")
    out += ["", "## Inputs (sha256)", ""] + [f"- `{p}` `{h}`" for p, h in inputs.items()] + [""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Compute the rows of every set, write the CSV and the summary.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        0.
    """
    logging.basicConfig(level=logging.INFO, format="e20_precheck: %(message)s", stream=sys.stderr)
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out-csv", type=Path, default=Path("evidence/E20_precheck.csv"))
    p.add_argument("--out-md", type=Path, default=Path("evidence/E20_precheck.md"))
    a = p.parse_args(argv)
    rows: list[dict[str, Any]] = []
    inputs: dict[str, str] = {}
    for cell in CELLS:
        rows += compute_rows(cell)
        for f in input_files(cell):
            inputs[f.relative_to(_ROOT).as_posix()] = _sha256(f)
        logger.info("%s: %d deployments", cell.tag, sum(r["tag"] == cell.tag for r in rows))
    write_csv(rows, a.out_csv)
    if not rows_equal(read_csv(a.out_csv), rows):
        raise RuntimeError("the CSV does not read back as written")
    a.out_md.parent.mkdir(parents=True, exist_ok=True)
    a.out_md.write_text(summary_md(rows, a.out_csv, inputs))
    logger.info("%d rows, %d (deployment, rule, block) cannot run (%d of them in the job list)", len(rows),
                len(skipped(rows)), len(skipped(rows, JOB_RULE_BLOCKS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
