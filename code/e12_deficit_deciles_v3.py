"""E12 deficit tables for the v3 main method: add gam_t_global to the decile table and to the cell table of ours.

The main method of the paper (GapCal) is gam_t_global on the synthetic gaps (runs/e12_ours); the stored tables
evidence/E12_deficit_index_deciles.csv (code/e12_deficit_index.py) and evidence/E12_deficit_opponents_cells.csv
(code/e12_deficit_opponents.py) hold the old main method gam_nt_global instead. This script reads the same stored
outputs with the same functions and adds gam_t_global; nothing is run, the two frozen scripts are only imported.

* Deciles: the geometry cache of e12_deficit_index (runs/_e12_deficit_20261111_224951, the cache its report names),
  the slopes of runs/e12_ours/*/deploy.csv (e12_deficit_index.read_deploy), the targets of runs/e12_ours/*/targets.csv
  (e12_density.read_targets), e12_deficit_index.add_indices and outcomes; the deciles of delta_loo and delta_gam per
  base over the environment networks, cut by e12_deficit_index.decile_labels on the same targets, with the
  per-variant columns of e12_deficit_index.decile_table for VARIANTS_V3 (its four variants plus gam_t_global).
  Every column of the four old variants must equal the stored table (max |diff| <= TOL), else exit 3.
* Cells: deployment coverage of OURS_V3 by e11_dev.per_deploy_metrics (as e12_deficit_opponents.read_ours), the
  deployment index of e12_deficit_opponents.deploy_delta, attach_delta and cell_table. The recomputed rows of the
  four old variants must equal the stored table, else exit 3. Output: the stored table with the gam_t_global rows
  appended (opponent rows untouched).

Outputs: evidence/E12_deficit_index_deciles_v3.csv and evidence/E12_deficit_opponents_cells_v3.csv.

Run (from the project root; one process):
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    MKL_NUM_THREADS=1 .venv/bin/python -I code/e12_deficit_deciles_v3.py

"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
for _p in (_CODE_DIR, _ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_dev as e11
import e12_deficit_index as edi
import e12_deficit_opponents as edo
import e12_density as ed

__all__ = ["NEW", "OURS_V3", "VARIANTS_V3", "compare_frames", "decile_table_v", "main"]

logger = logging.getLogger(__name__)

NEW = "gam_t_global"
VARIANTS_V3: tuple[str, ...] = (*edi.VARIANTS, NEW)
OURS_V3: tuple[str, ...] = (*edo.OURS, NEW)
CACHE = Path("runs/_e12_deficit_20261111_224951")
TOL = 1e-12


def decile_table_v(t: pd.DataFrame, index: str, variants: Sequence[str]) -> pd.DataFrame:
    """e12_deficit_index.decile_table with the variants as an argument (same cut, same per-variant columns).

    Args:
        t: Long target table (add_indices merged with outcomes), environment networks only.
        index: delta_loo or delta_gam.
        variants: Variants whose columns are written.

    Returns:
        One row per base x decile: index, base, decile, n_tgt, lo, hi, mean, then logk_med_, cov_, loc_ per variant.
    """
    rows = []
    for base in edi.BASES:
        g = t[t["base"] == base]
        lab, edges = edi.decile_labels(g[index].to_numpy())
        for k in range(edi.N_DECILES):
            s = g[lab == k]
            row: dict[str, Any] = {"index": index, "base": base, "decile": k + 1, "n_tgt": len(s),
                                   "lo": edges[k], "hi": edges[k + 1], "mean": float(s[index].mean())}
            for v in variants:
                has = s[f"n_pairs_{v}"] > 0
                n = s.loc[has, f"n_pairs_{v}"].to_numpy(dtype=np.float64)
                c = s.loc[has, f"cov_{v}"].to_numpy(dtype=np.float64)
                row[f"logk_med_{v}"] = float(np.median(s.loc[has, f"logk_{v}"])) if has.any() else float("nan")
                row[f"cov_{v}"] = float((c * n).sum() / n.sum()) if n.sum() else float("nan")
                row[f"loc_{v}"] = float(np.mean(c >= edi.LOC_THRESH)) if has.any() else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def compare_frames(new: pd.DataFrame, old: pd.DataFrame, key: Sequence[str], cols: Sequence[str]) -> tuple[int, float]:
    """Join two tables on key and return (rows matched, max |diff| over the numeric columns; NaN pairs count as equal).

    Raises:
        ValueError: If the keys do not match one to one.
    """
    j = old.merge(new, on=list(key), how="outer", suffixes=("_old", "_new"), indicator=True)
    if (j["_merge"] != "both").any():
        raise ValueError(f"keys differ: {int((j['_merge'] != 'both').sum())} rows on one side only")
    worst = 0.0
    for c in cols:
        a = j[f"{c}_old"].to_numpy(dtype=np.float64)
        b = j[f"{c}_new"].to_numpy(dtype=np.float64)
        both_nan = np.isnan(a) & np.isnan(b)
        if (np.isnan(a) ^ np.isnan(b)).any():
            return len(j), float("inf")
        d = np.abs(a - b)[~both_nan]
        worst = max(worst, float(d.max()) if d.size else 0.0)
    return len(j), worst


def deciles(cache: Path, e12_dir: Path) -> pd.DataFrame:
    """Decile table of delta_loo and delta_gam over the environment networks for VARIANTS_V3."""
    geo = pd.read_csv(cache / "geometry_targets.csv")
    gdep = pd.read_csv(cache / "geometry_deploy.csv")
    datasets = sorted(set(geo["dataset"]), key=list(edo.DATASETS).index)
    slopes = edi.read_deploy(e12_dir, datasets)
    res = ed.read_targets(e12_dir, datasets, list(e11.TARGET_COLUMNS), VARIANTS_V3)
    res = res.merge(gdep[edi.DKEY], on=edi.DKEY)
    idx = edi.add_indices(geo, gdep, slopes)
    t = idx.merge(edi.outcomes(res), on=[*edi.KEY, "base"], how="left")
    env = t[t["dataset"].isin(edi.ENV_DATASETS)]
    return pd.concat([decile_table_v(env, i, VARIANTS_V3) for i in ("delta_loo", "delta_gam")], ignore_index=True)


def ours_cells(cache: Path, e12_dir: Path) -> pd.DataFrame:
    """Cell table of OURS_V3 (e12_deficit_opponents layout, with the opponent label column)."""
    delta = edo.deploy_delta(cache, e12_dir)
    datasets = [n for n in edo.DATASETS if (delta["dataset"] == n).any()]
    res = ed.read_targets(e12_dir, datasets, list(e11.TARGET_COLUMNS), OURS_V3)
    pdm = e11.per_deploy_metrics(res)
    ours = pd.DataFrame({"group": "ours", "method": pdm["variant"], "score": "abs", "predictor": pdm["base"],
                         "base": pdm["base"], "dataset": pdm["dataset"], "scheme": pdm["scheme"],
                         "deploy": pdm["deploy"].astype(np.int64), "cov": pdm["cov"], "inf": pdm["inf"]})
    cells = edo.cell_table(edo.attach_delta(ours, delta))
    cells.insert(0, "opponent", edo._label(cells))
    return cells


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 written; 3 a recomputed column of an old variant differs from the stored table (nothing written).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--cache-dir", type=Path, default=CACHE)
    ap.add_argument("--e12-dir", type=Path, default=Path("runs/e12_ours"))
    ap.add_argument("--deciles-old", type=Path, default=Path("evidence/E12_deficit_index_deciles.csv"))
    ap.add_argument("--cells-old", type=Path, default=Path("evidence/E12_deficit_opponents_cells.csv"))
    ap.add_argument("--deciles-out", type=Path, default=Path("evidence/E12_deficit_index_deciles_v3.csv"))
    ap.add_argument("--cells-out", type=Path, default=Path("evidence/E12_deficit_opponents_cells_v3.csv"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    dec = deciles(args.cache_dir, args.e12_dir)
    dec_old = pd.read_csv(args.deciles_old)
    dkey = ["index", "base", "decile"]
    dcols = [c for c in dec_old.columns if c not in dkey]
    n, worst = compare_frames(dec[[*dkey, *dcols]], dec_old, dkey, dcols)
    logger.info("deciles: %d rows, old columns (%d) max |diff| vs %s = %.3g", n, len(dcols), args.deciles_old, worst)
    if worst > TOL:
        logger.error("recomputed decile columns differ from %s; nothing written", args.deciles_old)
        return 3

    cells = ours_cells(args.cache_dir, args.e12_dir)
    cells_old = pd.read_csv(args.cells_old)
    ckey = ["opponent", "group", "method", "score", "predictor", "base", "dataset", "scheme"]
    ccols = ["n_dep", "delta", "cov", "inf", "gap_pp"]
    old_ours = cells_old[cells_old["group"] == "ours"]
    new_old = cells[cells["method"].isin(list(edo.OURS))]
    n, worst = compare_frames(new_old[[*ckey, *ccols]], old_ours, ckey, ccols)
    logger.info("cells: %d rows of %s, max |diff| vs %s = %.3g", n, ", ".join(edo.OURS), args.cells_old, worst)
    if worst > TOL:
        logger.error("recomputed cell rows differ from %s; nothing written", args.cells_old)
        return 3
    added = cells[cells["method"] == NEW][list(cells_old.columns)]
    out_cells = pd.concat([cells_old, added], ignore_index=True)

    args.deciles_out.parent.mkdir(parents=True, exist_ok=True)
    dec.to_csv(args.deciles_out, index=False)
    out_cells.to_csv(args.cells_out, index=False)
    logger.info("wrote %s (%d rows) and %s (%d rows, %d %s rows added)", args.deciles_out, len(dec), args.cells_out,
                len(out_cells), len(added), NEW)
    return 0


if __name__ == "__main__":
    sys.exit(main())
