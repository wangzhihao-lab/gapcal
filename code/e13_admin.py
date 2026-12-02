"""E13-B: real administrative gaps (a whole city, state or region without a sensor) as frozen deployments.

plan/E13_design.md section 2. The administrative deployments are written in the format of the frozen splits of
code/e12_splits.py (splits_<dataset>_cluster_<a>-<b>.npz), with the hold-out name "cluster" and deployment numbers
from ADMIN_BASE = 1000, so the three E12 drivers read them through e12_splits.install unchanged: they see
"deployment 1000 of the cluster hold-out". No existing file of code/ is changed.

Units (ADMIN_RULES): AQI-437 cities (`city_id`) with >= 3 sensors, in ascending city_id; AQS states (the first two
characters of `ids`, the state code of `SS-CCC-NNNN`) with >= 5 sensors, in ascending state code; AURN regions
(`region`) with >= 3 sensors, in name order. Deployment ADMIN_BASE + j holds the j-th kept unit: T = all sensors of
the unit (ascending), O = the other sensors, f = |T| / n, K = -1. Gamma ("full", exclude_type None) and "xm"
(exclude_type "cluster") are drawn once by the original e7_common.gamma_masks with seed parts (dataset, "cluster",
deployment) and cfg = e12_splits.cfg_e11(), inside threadpool_limits(limits=1), and stored.

Subcommands:
  * make-splits --data-dir data --out-dir splits/admin_20261111 [--datasets ...]: write, per dataset, the splits
    file (and nothing else per dataset), plus admin_units.csv (dataset, deploy, unit_type, unit_id, n_targets,
    n_observed) and meta.json (platform, library versions, sha256 of the data and code files and of every written
    npz, the cfg fields read, the excluded units, seconds, time, command). Refuses an existing non-empty --out-dir.
  * heavy --splits-dir <admin dir> <arguments of code/uk_e7_heavy.py>: code/e12_opponents.py heavy with the group
    caps opened up to the administrative deployments. e12_opponents.heavy_caps sets the caps of snap, condconf, jx,
    jx_dist (and sw_pool, fx on aqi36/aqi437) to e12_opponents.E12_DEPLOYS, which stop at 300 at most, so every
    group would skip deployment 1000. This entry raises E12_DEPLOYS[d] to the end of the administrative deployments
    of every dataset d in <splits dir>/admin_units.csv (1000 + number of units), records this (and the sha256 of
    this file and of admin_units.csv) in the driver changes of e12_splits.json, and then runs
    e12_opponents.run_heavy unchanged. --deploy-end is required (run_heavy's default 300 would run nothing).
    Logging is configured by uk_e7_heavy.main, as in e12_opponents.

code/e12_ours.py run and code/e12_opponents.py cheap read the administrative deployments directly (no entry here);
the cheap group's xmech variants run only below uk_e7.PLAN_VARIANTS (100), so not on deployments >= 1000.

Run (from the project root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .venv/bin/python -I code/e13_admin.py make-splits --data-dir data \
    --out-dir splits/admin_20261111
    (heavy: same environment, `code/e13_admin.py heavy --splits-dir splits/admin_20261111 --data-dir data
    --out-dir runs/e13_admin/heavy/aurn_pm25_cluster_1000_1001 --log-file logs/x.log --datasets aurn_pm25
    --schemes cluster --deploy-start 1000 --deploy-end 1001 --method-set snap condconf jx jx_dist`)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import functools
import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_common as ec
import e10_local as e10
import e12_splits as es

__all__ = ["ADMIN_BASE", "ADMIN_DATASETS", "ADMIN_RULES", "ADMIN_SCHEME", "AdminUnit", "admin_ends", "admin_units",
           "main", "make_splits", "read_admin_units", "run_heavy"]

logger = logging.getLogger(__name__)

ADMIN_BASE = 1000
ADMIN_SCHEME = "cluster"
# dataset -> (unit type, minimum number of sensors of a kept unit)
ADMIN_RULES: dict[str, tuple[str, int]] = {"aqi437": ("city", 3), "aqs_pm25": ("state", 5),
                                           "aurn_pm25": ("region", 3)}
ADMIN_DATASETS = tuple(ADMIN_RULES)
UNITS_CSV = "admin_units.csv"
META_JSON = "meta.json"
UNITS_COLUMNS = ("dataset", "deploy", "unit_type", "unit_id", "n_targets", "n_observed")
_AQS_ID_RE = re.compile(r"^\d{2}-\d{3}-\d{4}$")
# Code whose sha256 goes into meta.json (the generator, the readers, the loaders).
CODE_FILES = ("e13_admin.py", "e12_splits.py", "e7_common.py", "uk_gate1.py", "e10_local.py", "uk_e6.py")


@dataclass(frozen=True)
class AdminUnit:
    """One administrative unit of a dataset.

    Attributes:
        unit_type: "city", "state" or "region".
        unit_id: The unit's code as text (city_id, state code, region name).
        sensors: Ascending sensor indices (columns of the dataset) of the unit.
    """

    unit_type: str
    unit_id: str
    sensors: np.ndarray


# ----------------------------------------------------------------------------- units


def admin_units(data_dir: Path, name: str) -> tuple[list[AdminUnit], list[AdminUnit]]:
    """The kept and the excluded administrative units of a dataset (ADMIN_RULES), in deployment order.

    Args:
        data_dir: The project's data directory (contains clean/).
        name: One of ADMIN_DATASETS.

    Returns:
        (kept units in deployment order, excluded units (fewer sensors than the minimum) in the same order).

    Raises:
        ValueError: For an unknown dataset or an AQS id not of the form SS-CCC-NNNN.
    """
    if name not in ADMIN_RULES:
        raise ValueError(f"no administrative units for {name!r} (only {ADMIN_DATASETS})")
    unit_type, n_min = ADMIN_RULES[name]
    with np.load(Path(data_dir) / "clean" / f"{name}.npz", allow_pickle=False) as z:
        if name == "aqi437":
            codes = z["city_id"].astype(np.int64)
            keys: list[Any] = sorted({int(c) for c in codes})
            members = {k: np.flatnonzero(codes == k) for k in keys}
        elif name == "aqs_pm25":
            ids = [str(s) for s in z["ids"]]
            bad = [s for s in ids if not _AQS_ID_RE.match(s)]
            if bad:
                raise ValueError(f"aqs_pm25: ids not of the form SS-CCC-NNNN: {bad[:5]}")
            state = np.asarray([s[:2] for s in ids])
            keys = sorted(set(state.tolist()))
            members = {k: np.flatnonzero(state == k) for k in keys}
        else:
            region = np.asarray([str(s) for s in z["region"]])
            keys = sorted(set(region.tolist()))
            members = {k: np.flatnonzero(region == k) for k in keys}
    kept, excluded = [], []
    for k in keys:
        unit = AdminUnit(unit_type=unit_type, unit_id=str(k), sensors=np.sort(members[k]).astype(np.int64))
        (kept if unit.sensors.size >= n_min else excluded).append(unit)
    return kept, excluded


def read_admin_units(splits_dir: Path | str) -> list[dict[str, Any]]:
    """Rows of <splits_dir>/admin_units.csv (deploy, n_targets, n_observed as int).

    Raises:
        FileNotFoundError: If the file is missing.
    """
    path = Path(splits_dir) / UNITS_CSV
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for c in ("deploy", "n_targets", "n_observed"):
            r[c] = int(r[c])
    return rows


def admin_ends(splits_dir: Path | str) -> dict[str, int]:
    """One past the last administrative deployment of every dataset of admin_units.csv."""
    out: dict[str, int] = {}
    for r in read_admin_units(splits_dir):
        out[r["dataset"]] = max(out.get(r["dataset"], ADMIN_BASE), r["deploy"] + 1)
    return out


# ----------------------------------------------------------------------------- make-splits


def _compute(ds: Any, name: str, units: list[AdminUnit], cfg: Any, read: dict[str, Any]
             ) -> tuple[list[dict[str, Any]], list[int], list[float]]:
    """Records (in the e12_splits.compute_one layout) of the administrative deployments of one dataset."""
    n = ds.values.shape[1]
    recs, deploys, secs = [], [], []
    for j, unit in enumerate(units):
        t0 = time.perf_counter()
        i = ADMIN_BASE + j
        unobs = unit.sensors.copy()
        obs = np.setdiff1d(np.arange(n), unobs, assume_unique=True)
        use_cfg = es._Recorder(cfg, "", read) if j == 0 else cfg
        parts = (name, ADMIN_SCHEME, i)
        full = es._ORIG["gamma_masks"](ds, obs, use_cfg, parts)
        xm = es._ORIG["gamma_masks"](ds, obs, use_cfg, parts, exclude_type=ADMIN_SCHEME)
        recs.append({"T": unobs, "O": obs, "f": unobs.size / n, "K": -1, "full": full, "xm": xm})
        deploys.append(i)
        secs.append(time.perf_counter() - t0)
        if j == 0:
            diff = es._fields_equal(ec.E7Config(), cfg, read)
            if diff:
                raise RuntimeError(f"cfg fields read differ between E7Config() and E11: {diff}")
        logger.info("%s #%d %s %s: |T| %d, |O| %d, %.2f s", name, i, unit.unit_type, unit.unit_id, unobs.size,
                    obs.size, secs[-1])
    return recs, deploys, secs


def _write_new(path: Path, data: bytes) -> None:
    """Write a file that must not exist yet (temporary file, then a hard link: never overwrites)."""
    tmp = path.with_name(f".tmp_{os.getpid()}_{path.name}")
    tmp.write_bytes(data)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def make_splits(data_dir: Path, out_dir: Path, datasets: Sequence[str] = ADMIN_DATASETS) -> list[Path]:
    """Write the administrative splits files, admin_units.csv and meta.json (see the module docstring).

    Args:
        data_dir: The project's data directory.
        out_dir: Output directory; must not exist or be empty.
        datasets: Datasets (subset of ADMIN_DATASETS).

    Returns:
        The written npz paths.

    Raises:
        FileExistsError: If out_dir exists and is not empty.
        ValueError: For a dataset without administrative units.
        RuntimeError: If the cfg fields read differ between E7Config() and the E11 config, or the dataset's sensor
            count differs from the npz.
    """
    bad = [d for d in datasets if d not in ADMIN_RULES]
    if bad:
        raise ValueError(f"no administrative units for {bad}")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} exists and is not empty; not overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = es.cfg_e11()
    rows: list[dict[str, Any]] = []
    per_ds: dict[str, Any] = {}
    written: list[Path] = []
    read: dict[str, Any] = {}
    t_all = time.perf_counter()
    with threadpool_limits(limits=1):
        env = es._env()
        for name in datasets:
            kept, excluded = admin_units(data_dir, name)
            ds = e10.load_dataset(data_dir, name, cfg)
            n = ds.values.shape[1]
            n_npz = sum(u.sensors.size for u in kept) + sum(u.sensors.size for u in excluded)
            if n != n_npz:
                raise RuntimeError(f"{name}: dataset has {n} sensors, the units {n_npz}")
            recs, deploys, secs = _compute(ds, name, kept, cfg, read)
            a, b = ADMIN_BASE, ADMIN_BASE + len(kept)
            npz = out_dir / es._name("splits", name, ADMIN_SCHEME, a, b, "npz")
            buf = _npz_bytes(es._pack(recs, deploys, n))
            _write_new(npz, buf)
            written.append(npz)
            for unit, i in zip(kept, deploys):
                rows.append({"dataset": name, "deploy": i, "unit_type": unit.unit_type, "unit_id": unit.unit_id,
                             "n_targets": int(unit.sensors.size), "n_observed": int(n - unit.sensors.size)})
            per_ds[name] = {
                "n_sensors": n, "unit_type": ADMIN_RULES[name][0], "min_sensors": ADMIN_RULES[name][1],
                "deploy_start": a, "deploy_end": b, "n_kept": len(kept),
                "excluded": [{"unit_id": u.unit_id, "n_sensors": int(u.sensors.size)} for u in excluded],
                "npz": npz.name, "npz_sha256": es._sha256(npz),
                "sec_per_deploy_mean": float(np.mean(secs)), "sec_per_deploy_max": float(np.max(secs)),
            }
            logger.info("%s: %d deployments [%d, %d), %d units excluded, %.1f MB", npz.name, len(kept), a, b,
                        len(excluded), npz.stat().st_size / 1e6)
            del ds
    text = ",".join(UNITS_COLUMNS) + "\n"
    lines = []
    for r in rows:
        lines.append(",".join(_csv_field(r[c]) for c in UNITS_COLUMNS))
    _write_new(out_dir / UNITS_CSV, (text + "".join(x + "\n" for x in lines)).encode())
    files = {str(data_dir / "clean" / f"{d}.npz"): es._sha256(data_dir / "clean" / f"{d}.npz") for d in datasets}
    files.update({str(_CODE_DIR / f): es._sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()})
    meta = {**env, "design": "plan/E13_design.md section 2", "admin_base": ADMIN_BASE, "scheme": ADMIN_SCHEME,
            "rules": {d: {"unit_type": t, "min_sensors": m} for d, (t, m) in ADMIN_RULES.items() if d in datasets},
            "gamma": "e7_common.gamma_masks(ds, O, e12_splits.cfg_e11(), (dataset, 'cluster', deploy)); xm with "
                     "exclude_type='cluster'; threadpool_limits(limits=1)",
            "cfg_fields_read": read, "files_sha256": files, "datasets": per_ds,
            "units_csv_sha256": es._sha256(out_dir / UNITS_CSV),
            "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "argv": sys.argv,
            "sec_total": time.perf_counter() - t_all}
    _write_new(out_dir / META_JSON, json.dumps(meta, indent=1, default=str).encode())
    return written


def _csv_field(v: Any) -> str:
    """One CSV field (quoted if it holds a comma or a quote)."""
    s = str(v)
    if any(ch in s for ch in ',"\n'):
        return '"' + s.replace('"', '""') + '"'
    return s


def _npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """np.savez_compressed of the arrays, as bytes."""
    import io

    bio = io.BytesIO()
    np.savez_compressed(bio, **arrays)
    return bio.getvalue()


# ----------------------------------------------------------------------------- heavy


def run_heavy(argv: list[str]) -> None:
    """code/e12_opponents.py heavy with the caps opened to the administrative deployments (module docstring).

    Args:
        argv: --splits-dir plus the arguments of code/uk_e7_heavy.py.

    Raises:
        SystemExit: Without --splits-dir or --deploy-end.
    """
    import e12_opponents as eop

    splits_dir = eop._get_option(argv, "--splits-dir")
    if splits_dir is None:
        raise SystemExit("e13_admin.py heavy: --splits-dir is required")
    if eop._get_option(argv, "--deploy-end") is None:
        raise SystemExit("e13_admin.py heavy: --deploy-end is required")
    ends = admin_ends(splits_dir)
    before = dict(eop.E12_DEPLOYS)
    for d, e in ends.items():
        eop.E12_DEPLOYS[d] = max(eop.E12_DEPLOYS.get(d, 0), e)
    note = {"entry": "code/e13_admin.py heavy", "e13_admin_sha256": es._sha256(Path(__file__).resolve()),
            "admin_units_csv_sha256": es._sha256(Path(splits_dir) / UNITS_CSV), "admin_ends": ends,
            "e12_deploys_before": before, "e12_deploys": dict(eop.E12_DEPLOYS)}
    orig: Callable[..., dict[str, Any]] = eop.configure_heavy

    @functools.wraps(orig)
    def configure(*args: Any, **kwargs: Any) -> dict[str, Any]:
        changes = orig(*args, **kwargs)
        changes["e13_admin"] = note
        return changes

    eop.configure_heavy = configure
    try:
        eop.run_heavy(argv)
    finally:
        eop.configure_heavy = orig


# ----------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    """Command-line entry.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "heavy":
        run_heavy(args[1:])
        return 0
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-splits", help="write the administrative splits, admin_units.csv and meta.json")
    m.add_argument("--data-dir", type=Path, required=True)
    m.add_argument("--out-dir", type=Path, required=True)
    m.add_argument("--datasets", nargs="+", default=list(ADMIN_DATASETS), choices=list(ADMIN_DATASETS))
    sub.add_parser("heavy", help="code/e12_opponents.py heavy with the caps opened (see the module docstring)")
    ns = p.parse_args(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    try:
        written = make_splits(ns.data_dir, ns.out_dir, ns.datasets)
    except FileExistsError as exc:
        logger.error("%s", exc)
        return 2
    logger.info("wrote %d splits files, %s and %s into %s", len(written), UNITS_CSV, META_JSON, ns.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
