"""E17 pool rule fam: administrative deployments whose pseudo-deployment pool is the other administrative units.

plan/E17_design.md section 2.1. For every administrative deployment of a base splits directory (written by
code/e13_admin.py make-splits: deployment ADMIN_BASE + j holds the j-th kept unit of e13_admin.admin_units, hold-out
name "cluster"), the Gamma pool "full" is replaced by Gamma_adm(T): one mask per other kept unit of the same dataset
(its whole sensor set), in unit order. T, O, f, K and the "xm" pool are copied from the base file. Excluded units
(fewer sensors than the minimum of e13_admin.ADMIN_RULES) are never masked; they stay in O as context sensors.

The output files have the layout of code/e12_splits.py (splits_<dataset>_cluster_<a>-<b>.npz, written with
e12_splits._pack), so e12_splits.install reads them and e7_common.gamma_masks returns a GammaMasks whose fields keep
their meaning: masks are sorted global sensor indices (columns of the dataset, as e7_common.gamma_masks writes
np.sort(obs[pos])); types are type codes into e7_common.MASK_TYPES; within the index of the mask within its type;
fracs |M| / |O| (the realised fraction, as the small masks); n_clusters -1 (no k-means). Every fam mask carries the
existing type code of "cluster" (downstream code knows only MASK_TYPES); its real meaning ("one whole other
administrative unit") is recorded in meta.json. Every mask must leave at least cfg.k + 1 context sensors, the
condition e7_common.gamma_masks enforces (checked; a violation raises).

Subcommand:
  make-splits --data-dir <dir> --base-splits-dir <admin splits dir> --out-dir <new dir> [--datasets ...]
    writes, per dataset of the base admin_units.csv (or --datasets), the splits file with the base file's name, plus
    admin_units.csv (byte copy of the base one) and meta.json (sha256 of every input and output file and of the code,
    per deployment the unit, |T|, |O|, the number of masks and of pseudo-units, the command, the time). The units are
    recomputed from --data-dir with e13_admin.admin_units and must match the base file (T of deployment ADMIN_BASE + j
    = the sensors of the j-th kept unit; admin_units.csv rows), else it raises. Refuses an existing non-empty
    --out-dir. Nothing else is read or written; the same command serves the confirmation years (another data
    directory and base splits directory).

Run (from the project root):
    OMP_NUM_THREADS=1 PYTHONHASHSEED=0 .venv/bin/python -I \
    code/e17_fampool.py make-splits --data-dir data --base-splits-dir splits/admin_20261111 \
    --out-dir splits/admin_fam_20261112
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import shlex
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_common as ec
import e12_splits as es
import e13_admin as ea

__all__ = ["FAM_TYPE", "POOL_RULE", "fam_masks", "main", "make_splits"]

logger = logging.getLogger(__name__)

FAM_TYPE = "cluster"  # stored type label of every fam mask (an existing MASK_TYPES entry)
POOL_RULE = ("fam: Gamma_adm(T) = the other kept administrative units of the same dataset (e13_admin.admin_units, "
             "ADMIN_RULES), one mask per unit = all its sensors, in unit order; stored with type label 'cluster' "
             "(MASK_TYPES code 1), within = 0..n-1, fracs = |M| / |O|, n_clusters = -1; xm copied from the base")
CODE_FILES = ("e17_fampool.py", "e13_admin.py", "e12_splits.py", "e7_common.py")


def fam_masks(units: Sequence[ea.AdminUnit], j: int, obs: np.ndarray, k_context: int,
              like: ec.GammaMasks) -> ec.GammaMasks:
    """Gamma_adm of the j-th kept unit: one mask per other kept unit, in unit order.

    Args:
        units: Kept units of the dataset in deployment order.
        j: Index of the target unit.
        obs: Observed sensors O of the deployment (sorted).
        k_context: cfg.k; every mask must leave at least k_context + 1 sensors of O.
        like: A GammaMasks of the base file (dtypes of the stored fields are copied from it).

    Returns:
        GammaMasks with len(units) - 1 masks.

    Raises:
        ValueError: If a mask is not inside O, or leaves fewer than k_context + 1 context sensors.
    """
    code = ec.MASK_TYPES.index(FAM_TYPE)
    masks = []
    for k, unit in enumerate(units):
        if k == j:
            continue
        m = np.sort(unit.sensors).astype(like.masks[0].dtype if len(like) else np.int64)
        if not np.isin(m, obs).all():
            raise ValueError(f"unit {unit.unit_id}: sensors outside O")
        if obs.size - m.size < k_context + 1:
            raise ValueError(f"unit {unit.unit_id}: |O| - |M| = {obs.size - m.size} < k + 1 = {k_context + 1}")
        masks.append(m)
    n = len(masks)
    return ec.GammaMasks(
        masks=tuple(masks), types=np.full(n, code, dtype=like.types.dtype),
        within=np.arange(n, dtype=like.within.dtype),
        fracs=np.asarray([m.size / obs.size for m in masks], dtype=like.fracs.dtype),
        n_clusters=np.full(n, -1, dtype=like.n_clusters.dtype))


def _sha(path: Path) -> str:
    return es._sha256(path)


def make_splits(data_dir: Path, base_dir: Path, out_dir: Path, datasets: Sequence[str] | None = None
                ) -> list[Path]:
    """Write the fam splits files, admin_units.csv and meta.json (module docstring).

    Args:
        data_dir: Data directory (contains clean/<dataset>.npz).
        base_dir: Administrative splits directory of e13_admin.make_splits.
        out_dir: New directory (must not exist or be empty).
        datasets: Datasets (default: those of the base admin_units.csv, in its order).

    Returns:
        The written npz paths.

    Raises:
        FileExistsError: If out_dir exists and is not empty, or a file would be overwritten.
        FileNotFoundError: If a base file is missing.
        RuntimeError: If the base files and the recomputed units disagree.
        ValueError: From fam_masks.
    """
    data_dir, base_dir, out_dir = Path(data_dir), Path(base_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} exists and is not empty; not overwritten")
    rows = ea.read_admin_units(base_dir)
    names = list(dict.fromkeys(r["dataset"] for r in rows)) if datasets is None else list(datasets)
    missing = [d for d in names if d not in {r["dataset"] for r in rows}]
    if missing:
        raise RuntimeError(f"{base_dir}/admin_units.csv has no rows for {missing}")
    cfg = es.cfg_e11()
    t_all = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    inputs: dict[str, str] = {str(base_dir / ea.UNITS_CSV): _sha(base_dir / ea.UNITS_CSV)}
    per_ds: dict[str, Any] = {}
    for name in names:
        kept, _excluded = ea.admin_units(data_dir, name)
        a, b = ea.ADMIN_BASE, ea.ADMIN_BASE + len(kept)
        fname = es._name("splits", name, ea.ADMIN_SCHEME, a, b, "npz")
        base_npz = base_dir / fname
        if not base_npz.exists():
            raise FileNotFoundError(f"{base_npz} missing (units of {data_dir} give deployments [{a}, {b}))")
        inputs[str(base_npz)] = _sha(base_npz)
        inputs[str(data_dir / "clean" / f"{name}.npz")] = _sha(data_dir / "clean" / f"{name}.npz")
        base = es.load_splits(base_dir, [name]).get((name, ea.ADMIN_SCHEME), {})
        if sorted(base) != list(range(a, b)):
            raise RuntimeError(f"{fname}: deployments {sorted(base)[:3]}... != [{a}, {b})")
        rows_ds = {r["deploy"]: r for r in rows if r["dataset"] == name}
        recs, deploys, info = [], [], []
        for j, unit in enumerate(kept):
            i = a + j
            rec = base[i]
            n = int(rec["n_sensors"])
            if not np.array_equal(rec["T"], unit.sensors):
                raise RuntimeError(f"{name} #{i}: stored T is not the sensors of unit {unit.unit_id}")
            r = rows_ds.get(i)
            if r is None or r["unit_id"] != unit.unit_id or r["n_targets"] != unit.sensors.size:
                raise RuntimeError(f"{name} #{i}: admin_units.csv row {r} does not match unit {unit.unit_id}")
            obs = np.setdiff1d(np.arange(n), rec["T"], assume_unique=True)
            full = fam_masks(kept, j, obs, cfg.k, rec["full"])
            recs.append({"T": rec["T"], "O": obs, "f": rec["f"], "K": rec["K"], "full": full, "xm": rec["xm"]})
            deploys.append(i)
            info.append({"deploy": i, "unit_id": unit.unit_id, "n_targets": int(unit.sensors.size),
                         "n_observed": int(obs.size), "n_masks": len(full), "n_pseudo_units": int(full.sizes().sum()),
                         "min_context": int(obs.size - full.sizes().max())})
        npz = out_dir / fname
        ea._write_new(npz, ea._npz_bytes(es._pack(recs, deploys, n)))
        written.append(npz)
        per_ds[name] = {"n_kept": len(kept), "deploy_start": a, "deploy_end": b, "npz": fname,
                        "npz_sha256": _sha(npz), "base_npz_sha256": inputs[str(base_npz)], "deployments": info}
        logger.info("%s: %d deployments, masks %d, pseudo-units %d..%d", fname, len(kept), len(kept) - 1,
                    min(x["n_pseudo_units"] for x in info), max(x["n_pseudo_units"] for x in info))
    ea._write_new(out_dir / ea.UNITS_CSV, (base_dir / ea.UNITS_CSV).read_bytes())
    meta = {"design": "plan/E17_design.md section 2.1 (pool rule fam)", "pool_rule": POOL_RULE,
            "type_label_note": "every 'full' mask is stored with type 'cluster' only because downstream code knows "
                               "only MASK_TYPES; it is one whole other administrative unit, not a k-means cluster",
            "k_context_min": cfg.k + 1, "data_dir": str(data_dir), "base_splits_dir": str(base_dir),
            "inputs_sha256": inputs,
            "code_sha256": {f: _sha(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()},
            "admin_units_csv_sha256": _sha(out_dir / ea.UNITS_CSV), "datasets": per_ds,
            "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "command": f"{shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(x) for x in sys.argv),
            "sec_total": time.perf_counter() - t_all}
    ea._write_new(out_dir / ea.META_JSON, json.dumps(meta, indent=1, default=str).encode())
    return written


def main(argv: list[str] | None = None) -> int:
    """Command-line entry.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status (2 if the output directory is not empty).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-splits", help="write the fam splits, admin_units.csv and meta.json")
    m.add_argument("--data-dir", type=Path, required=True)
    m.add_argument("--base-splits-dir", type=Path, required=True)
    m.add_argument("--out-dir", type=Path, required=True)
    m.add_argument("--datasets", nargs="+", default=None, choices=list(ea.ADMIN_DATASETS))
    ns = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    try:
        written = make_splits(ns.data_dir, ns.base_splits_dir, ns.out_dir, ns.datasets)
    except FileExistsError as exc:
        logger.error("%s", exc)
        return 2
    logger.info("wrote %d splits files, %s and %s into %s", len(written), ea.UNITS_CSV, ea.META_JSON, ns.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
