"""E12: compute the deployments (T, O, f, K) and the pseudo-deployment pools Gamma once, store them, read them back.

`e7_common.deployment` and `e7_common.gamma_masks` call sklearn KMeans, whose result can differ between macOS
arm64 and Linux x86_64 (runs/_diag_kmeans_20261111/). This module exports them to files on one machine
(`dump`), checks a machine against the files (`verify`), and replaces the two functions by file readers
(`install`), so every driver that calls them through the module (`ec.deployment(...)`, `ec.gamma_masks(...)`)
gets the stored values.

Files, one per (dataset, scheme, deployment range [a, b)) in the output directory:
  * splits_<dataset>_<scheme>_<a:04d>-<b:04d>.npz (compressed): deploy, n_sensors, T (concatenated + offsets),
    f, K, and for Gamma "full" (exclude_type None) and "xm" (exclude_type = scheme): the masks concatenated with
    per-mask offsets, per-deployment offsets into the mask list, types, within, fracs, n_clusters.
  * meta_<dataset>_<scheme>_<a:04d>-<b:04d>.json: platform, library versions, thread pools, sha256 of the code
    and data files, the cfg fields the two functions read and their values, time, command line, seconds.

Run from the project root:
    .venv/bin/python -I code/e12_splits.py dump --data-dir data --out-dir <dir> [--datasets ...] [--schemes ...]
        [--deploy-start a] [--deploy-end b]
    .venv/bin/python -I code/e12_splits.py verify --data-dir data --splits-dir <dir> [--datasets ...] [--out <tsv>]
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import logging
import os
import platform
import re
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_common as ec
import e10_local as e10

__all__ = ["DEFAULT_DEPLOYS", "cfg_e11", "compute_one", "dump", "install", "load_splits", "verify"]

logger = logging.getLogger(__name__)

# Deployments per scheme of E7 / E6 (plan/E12_facts.md section 5); 3,450 in all over the three schemes.
DEFAULT_DEPLOYS = {"aqi36": 300, "aqi437": 200, "metr_la": 150, "pems_bay": 150, "aurn_pm25": 150,
                   "nrel_al": 150, "aqs_pm25": 50}
GAMMA_KINDS = ("full", "xm")
GAMMA_FIELDS = ("types", "within", "fracs", "n_clusters")
_FILE_RE = re.compile(r"^splits_(?P<name>.+)_(?P<scheme>random|cluster|isolated)_(?P<a>\d+)-(?P<b>\d+)\.npz$")
_ORIG: dict[str, Callable[..., Any]] = {"deployment": ec.deployment, "gamma_masks": ec.gamma_masks}


def cfg_e11() -> ec.E7Config:
    """The E11 configuration (e11_dev.py: E7Config with k_u = K_U)."""
    return dataclasses.replace(ec.E7Config(), k_u=e10.K_U)


# ----------------------------------------------------------------------------- which cfg fields are read


class _Recorder:
    """Wraps a config and records the attributes read (methods are run with the recorder as self)."""

    def __init__(self, obj: Any, prefix: str, log: dict[str, Any]) -> None:
        object.__setattr__(self, "_obj", obj)
        object.__setattr__(self, "_prefix", prefix)
        object.__setattr__(self, "_log", log)

    def __getattr__(self, name: str) -> Any:
        obj, prefix, log = self._obj, self._prefix, self._log
        cls_attr = getattr(type(obj), name, None)
        if callable(cls_attr) and not isinstance(cls_attr, type):
            return lambda *a, **k: cls_attr(self, *a, **k)
        val = getattr(obj, name)
        if dataclasses.is_dataclass(val) and not isinstance(val, type):
            return _Recorder(val, f"{prefix}{name}.", log)
        log[f"{prefix}{name}"] = val.tolist() if isinstance(val, np.ndarray) else val
        return val


def _fields_equal(a: ec.E7Config, b: ec.E7Config, fields: Iterable[str]) -> list[str]:
    """Dotted field names whose values differ between two configs."""
    out = []
    for f in fields:
        va, vb = a, b
        for part in f.split("."):
            va, vb = getattr(va, part), getattr(vb, part)
        if va != vb:
            out.append(f)
    return out


# ----------------------------------------------------------------------------- compute and pack


def compute_one(ds: Any, scheme: str, i: int, cfg: Any) -> dict[str, Any]:
    """T, O, f, K and both Gamma pools of one deployment (call inside threadpool_limits(1)).

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7Config (or a _Recorder around one).

    Returns:
        dict with T, O, f, K, full (GammaMasks), xm (GammaMasks with exclude_type = scheme), sec.
    """
    t0 = time.perf_counter()
    unobs, obs, f, kc = _ORIG["deployment"](ds, scheme, i, cfg)
    parts = (ds.name, scheme, i)
    full = _ORIG["gamma_masks"](ds, obs, cfg, parts)
    xm = _ORIG["gamma_masks"](ds, obs, cfg, parts, exclude_type=scheme)
    return {"T": unobs, "O": obs, "f": f, "K": kc, "full": full, "xm": xm, "sec": time.perf_counter() - t0}


def _pack(recs: list[dict[str, Any]], deploys: list[int], n_sensors: int) -> dict[str, np.ndarray]:
    """Arrays of one splits file."""
    arr: dict[str, np.ndarray] = {
        "deploy": np.asarray(deploys, dtype=np.int64), "n_sensors": np.asarray(n_sensors, dtype=np.int64),
        "T_concat": np.concatenate([r["T"] for r in recs]),
        "T_off": np.cumsum([0] + [r["T"].size for r in recs]).astype(np.int64),
        "f": np.asarray([r["f"] for r in recs], dtype=np.float64),
        "K": np.asarray([r["K"] for r in recs], dtype=np.int64),
    }
    for g in GAMMA_KINDS:
        masks = [m for r in recs for m in r[g].masks]
        arr[f"{g}_mask_concat"] = np.concatenate(masks)
        arr[f"{g}_mask_off"] = np.cumsum([0] + [m.size for m in masks]).astype(np.int64)
        arr[f"{g}_deploy_off"] = np.cumsum([0] + [len(r[g]) for r in recs]).astype(np.int64)
        for fld in GAMMA_FIELDS:
            arr[f"{g}_{fld}"] = np.concatenate([getattr(r[g], fld) for r in recs])
    return arr


def _unpack(z: Any) -> dict[int, dict[str, Any]]:
    """Per-deployment records of one splits file: {i: {T, f, K, n_sensors, full, xm}}."""
    out: dict[int, dict[str, Any]] = {}
    t_off, n_sensors = z["T_off"], int(z["n_sensors"])
    cols = {g: {k: z[f"{g}_{k}"] for k in ("mask_concat", "mask_off", "deploy_off", *GAMMA_FIELDS)}
            for g in GAMMA_KINDS}
    for j, i in enumerate(z["deploy"].tolist()):
        rec: dict[str, Any] = {"T": z["T_concat"][t_off[j]:t_off[j + 1]], "f": float(z["f"][j]),
                               "K": int(z["K"][j]), "n_sensors": n_sensors}
        for g, c in cols.items():
            a, b = int(c["deploy_off"][j]), int(c["deploy_off"][j + 1])
            mo = c["mask_off"]
            rec[g] = ec.GammaMasks(
                masks=tuple(c["mask_concat"][mo[k]:mo[k + 1]] for k in range(a, b)),
                **{fld: c[fld][a:b] for fld in GAMMA_FIELDS})
        out[int(i)] = rec
    return out


def _gamma_equal(a: ec.GammaMasks, b: ec.GammaMasks, type_code: int | None = None) -> bool:
    """Values and dtypes equal (restricted to one mask type if type_code is given)."""
    sel_a = np.ones(len(a), bool) if type_code is None else a.types == type_code
    sel_b = np.ones(len(b), bool) if type_code is None else b.types == type_code
    if sel_a.sum() != sel_b.sum():
        return False
    for fld in GAMMA_FIELDS:
        x, y = getattr(a, fld), getattr(b, fld)
        if x.dtype != y.dtype or not np.array_equal(x[sel_a], y[sel_b]):
            return False
    ma = [m for m, s in zip(a.masks, sel_a) if s]
    mb = [m for m, s in zip(b.masks, sel_b) if s]
    return all(x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(ma, mb))


# ----------------------------------------------------------------------------- metadata


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _env() -> dict[str, Any]:
    import scipy
    import sklearn
    import threadpoolctl

    return {"system": platform.system(), "machine": platform.machine(), "processor": platform.processor(),
            "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "threadpoolctl": threadpoolctl.__version__,
            "threadpool_info": threadpool_info()}


def _data_files(data_dir: Path, name: str) -> dict[str, str]:
    files = [data_dir / "clean" / f"{name}.npz", data_dir / "clean" / f"{name}_road.npz"]
    return {str(p): _sha256(p) for p in files if p.exists()}


# ----------------------------------------------------------------------------- dump


def _name(prefix: str, name: str, scheme: str, a: int, b: int, ext: str) -> str:
    return f"{prefix}_{name}_{scheme}_{a:04d}-{b:04d}.{ext}"


def dump(data_dir: Path, out_dir: Path, datasets: list[str], schemes: list[str], start: int,
         end: int | None) -> list[Path]:
    """Compute and write the splits files (see the module docstring).

    Args:
        data_dir: The project's data directory.
        out_dir: Output directory (created if missing).
        datasets: Dataset names.
        schemes: Hold-out schemes.
        start: First deployment index.
        end: Exclusive end (None: DEFAULT_DEPLOYS of each dataset).

    Returns:
        The written npz paths.

    Raises:
        FileExistsError: If a target file already exists.
        RuntimeError: If a cfg field read by the two functions differs between E7Config() and the E11 config.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg_e11()
    jobs = []
    for name in datasets:
        b = DEFAULT_DEPLOYS[name] if end is None else end
        for scheme in schemes:
            if b <= start:
                continue
            npz = out_dir / _name("splits", name, scheme, start, b, "npz")
            meta = out_dir / _name("meta", name, scheme, start, b, "json")
            for p in (npz, meta):
                if p.exists():
                    raise FileExistsError(f"{p} exists; not overwritten")
            jobs.append((name, scheme, b, npz, meta))
    written = []
    with threadpool_limits(limits=1):
        env = _env()
        for name, scheme, b, npz, meta in jobs:
            ds = e10.load_dataset(data_dir, name, cfg)
            recs, deploys = [], list(range(start, b))
            read: dict[str, Any] = {}
            for i in deploys:
                use_cfg = _Recorder(cfg, "", read) if i == start else cfg
                recs.append(compute_one(ds, scheme, i, use_cfg))
                if i == start:
                    diff = _fields_equal(ec.E7Config(), cfg, read)
                    if diff:
                        raise RuntimeError(f"cfg fields read differ between E7Config() and E11: {diff}")
                    logger.info("%s %s: cfg fields read %s", name, scheme, sorted(read))
                if (i - start + 1) % 25 == 0:
                    logger.info("%s %s: %d/%d deployments", name, scheme, i - start + 1, len(deploys))
            secs = [r["sec"] for r in recs]
            tmp = npz.with_name(f".tmp_{os.getpid()}_{npz.name}")
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, **_pack(recs, deploys, ds.values.shape[1]))
            os.link(tmp, npz)  # fails if npz appeared meanwhile: never overwrite
            tmp.unlink()
            info = {**env, "files_sha256": {str(_CODE_DIR / "e7_common.py"): _sha256(_CODE_DIR / "e7_common.py"),
                                            str(_CODE_DIR / "uk_gate1.py"): _sha256(_CODE_DIR / "uk_gate1.py"),
                                            **_data_files(data_dir, name)},
                    "cfg_fields_read": read, "k_u_read": "k_u" in read,
                    "dataset": name, "scheme": scheme, "deploy_start": start, "deploy_end": b,
                    "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                    "argv": sys.argv, "sec_per_deploy_mean": float(np.mean(secs)),
                    "sec_per_deploy_max": float(np.max(secs)), "sec_total": float(np.sum(secs)),
                    "npz_sha256": _sha256(npz)}
            tmp_m = meta.with_name(f".tmp_{os.getpid()}_{meta.name}")
            tmp_m.write_text(json.dumps(info, indent=1, default=str))
            os.link(tmp_m, meta)
            tmp_m.unlink()
            logger.info("%s: %d deployments, %.3f s each, %.1f MB", npz.name, len(deploys), np.mean(secs),
                        npz.stat().st_size / 1e6)
            written.append(npz)
    return written


# ----------------------------------------------------------------------------- load


def load_splits(splits_dir: Path, datasets: Iterable[str] | None = None) -> dict[tuple[str, str], dict[int, Any]]:
    """Read every splits file of a directory: {(dataset, scheme): {i: record}}.

    Raises:
        RuntimeError: If two files hold the same deployment with different contents.
    """
    keep = None if datasets is None else set(datasets)
    out: dict[tuple[str, str], dict[int, Any]] = {}
    for p in sorted(Path(splits_dir).glob("splits_*.npz")):
        m = _FILE_RE.match(p.name)
        if m is None or (keep is not None and m["name"] not in keep):
            continue
        with np.load(p, allow_pickle=False) as z:
            recs = _unpack(z)
        bucket = out.setdefault((m["name"], m["scheme"]), {})
        for i, r in recs.items():
            if i in bucket and not _same_record(bucket[i], r):
                raise RuntimeError(f"{p.name}: deployment {m['name']} {m['scheme']} #{i} differs from another file")
            bucket[i] = r
    return out


def _same_record(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (np.array_equal(a["T"], b["T"]) and a["T"].dtype == b["T"].dtype and a["f"] == b["f"]
            and a["K"] == b["K"] and a["n_sensors"] == b["n_sensors"]
            and all(_gamma_equal(a[g], b[g]) for g in GAMMA_KINDS))


def _copy_gamma(g: ec.GammaMasks) -> ec.GammaMasks:
    return ec.GammaMasks(masks=tuple(m.copy() for m in g.masks), **{f: getattr(g, f).copy() for f in GAMMA_FIELDS})


# ----------------------------------------------------------------------------- install


def install(splits_dir: Path | str) -> Callable[[], None]:
    """Replace e7_common.deployment and e7_common.gamma_masks by readers of the splits files of a directory.

    Every (dataset, scheme) file group is read on first use. The readers have the signatures and return types
    of the originals: deployment -> (T, O, f, K) with O = all sensors minus T; gamma_masks -> GammaMasks.

    Args:
        splits_dir: Directory of splits_*.npz files.

    Returns:
        A callable that restores the original functions.

    Raises:
        FileNotFoundError: If the directory holds no splits file.
    """
    root = Path(splits_dir)
    if not any(root.glob("splits_*.npz")):
        raise FileNotFoundError(f"no splits_*.npz in {root}")
    cache: dict[str, dict[tuple[str, str], dict[int, Any]]] = {}

    def record(name: str, scheme: str, i: int, ds: Any) -> dict[str, Any]:
        if name not in cache:
            cache[name] = load_splits(root, [name])
        recs = cache[name].get((name, scheme))
        if recs is None or i not in recs:
            raise KeyError(f"{root}: no stored deployment {name} {scheme} #{i}")
        rec = recs[i]
        if rec["n_sensors"] != ds.values.shape[1]:
            raise RuntimeError(f"{name}: stored n_sensors {rec['n_sensors']} != dataset {ds.values.shape[1]}")
        return rec

    def deployment(
        ds: Any, scheme: str, i: int, cfg: ec.E7Config | None = None
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """Stored deployment i of a scheme (same return as e7_common.deployment)."""
        if scheme not in e10.SCHEMES:
            raise ValueError(f"unknown scheme {scheme}")
        rec = record(ds.name, scheme, int(i), ds)
        unobs = rec["T"].copy()
        obs = np.setdiff1d(np.arange(ds.values.shape[1]), unobs, assume_unique=True)
        return unobs, obs, rec["f"], rec["K"]

    def gamma_masks(
        ds: Any, obs: np.ndarray, cfg: ec.E7Config, seed_parts: tuple[object, ...], exclude_type: str | None = None
    ) -> ec.GammaMasks:
        """Stored Gamma of a deployment (same return as e7_common.gamma_masks)."""
        if len(seed_parts) != 3:
            raise ValueError(f"seed_parts must be (dataset, scheme, deployment), got {seed_parts!r}")
        name, scheme, i = str(seed_parts[0]), str(seed_parts[1]), int(seed_parts[2])  # type: ignore[call-overload]
        if exclude_type is not None and exclude_type != scheme:
            raise ValueError(f"stored Gamma has exclude_type None or {scheme!r} only, got {exclude_type!r}")
        if name != ds.name:
            raise RuntimeError(f"seed_parts dataset {name!r} != ds.name {ds.name!r}")
        rec = record(name, scheme, i, ds)
        obs_file = np.setdiff1d(np.arange(ds.values.shape[1]), rec["T"], assume_unique=True)
        if not np.array_equal(np.asarray(obs), obs_file):
            raise RuntimeError(f"{name} {scheme} #{i}: obs differs from the stored O")
        return _copy_gamma(rec["full" if exclude_type is None else "xm"])

    ec.deployment = deployment
    ec.gamma_masks = gamma_masks
    logger.info("e7_common.deployment and gamma_masks now read %s", root)

    def restore() -> None:
        ec.deployment = _ORIG["deployment"]
        ec.gamma_masks = _ORIG["gamma_masks"]

    return restore


# ----------------------------------------------------------------------------- verify


# Floating bookkeeping (f, Gamma fracs) is compared with this tolerance: arm64 and x86_64 differ in the last bit
# (rng.uniform uses fused multiply-add on arm64); anything beyond it is a real difference.
RTOL = 1e-12
VERIFY_COLS = ("dataset", "scheme", "n", "T_members", "K_diff", "f_lastbit", "f_real", "full_members",
               *[f"full_{t}" for t in ec.MASK_TYPES], "full_cluster_masks", "full_fracs_lastbit", "full_fracs_real",
               "xm_members", "xm_fracs_lastbit", "xm_fracs_real")
# Columns that must be 0 for exit code 0 (last-bit columns are allowed).
_FAIL_COLS = ("T_members", "K_diff", "f_real", "full_members", "full_fracs_real", "xm_members", "xm_fracs_real")
_MAX_IDS = 40


def _float_cmp(a: np.ndarray, b: np.ndarray) -> str:
    """'same' (bitwise, dtype included), 'lastbit' (isclose with RTOL, atol 0) or 'real'."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return "real"
    if np.array_equal(a, b):
        return "same"
    return "lastbit" if bool(np.all(np.isclose(a, b, rtol=RTOL, atol=0.0))) else "real"


def _members_diff(a: ec.GammaMasks, b: ec.GammaMasks, type_code: int) -> tuple[bool, int, int]:
    """Membership comparison of the masks of one type.

    Members differ if the number of masks of the type, their within or n_clusters, or any mask (values or dtype)
    differ.

    Returns:
        (members differ, masks of the type whose members differ, masks of the type in b).
    """
    sel_a, sel_b = a.types == type_code, b.types == type_code
    ma = [m for m, s in zip(a.masks, sel_a) if s]
    mb = [m for m, s in zip(b.masks, sel_b) if s]
    n_bad = sum(int(x.dtype != y.dtype or not np.array_equal(x, y)) for x, y in zip(ma, mb))
    n_bad += abs(len(ma) - len(mb))
    differ = n_bad > 0 or any(
        getattr(a, f).dtype != getattr(b, f).dtype or not np.array_equal(getattr(a, f)[sel_a], getattr(b, f)[sel_b])
        for f in ("within", "n_clusters"))
    return differ, n_bad, len(mb)


def _compare_gamma(new: ec.GammaMasks, old: ec.GammaMasks) -> dict[str, Any]:
    """Membership per type, cluster-mask counts and the fracs comparison of two Gamma pools.

    Returns:
        dict with members (bool), per-type flags {type: bool}, cluster_bad, cluster_total, fracs
        ('same' | 'lastbit' | 'real').
    """
    per_type, cluster_bad, cluster_total = {}, 0, 0
    for code, t in enumerate(ec.MASK_TYPES):
        differ, n_bad, n_tot = _members_diff(new, old, code)
        per_type[t] = differ
        if t == "cluster":
            cluster_bad, cluster_total = n_bad, n_tot
    order_same = new.types.dtype == old.types.dtype and np.array_equal(new.types, old.types)
    members = not order_same or any(per_type.values())
    return {"members": members, "per_type": per_type, "cluster_bad": cluster_bad, "cluster_total": cluster_total,
            "fracs": _float_cmp(new.fracs, old.fracs)}


def _compare_deployment(new: dict[str, Any], old: dict[str, Any], n_sensors: int) -> dict[str, Any]:
    """Comparison of one recomputed deployment (compute_one output) with its stored record."""
    t_same = old["n_sensors"] == n_sensors and np.array_equal(new["T"], old["T"])
    f_cmp = _float_cmp(np.float64(new["f"]), np.float64(old["f"]))
    return {"T_same": t_same, "K_same": int(new["K"]) == int(old["K"]), "f": f_cmp,
            **{g: _compare_gamma(new[g], old[g]) for g in GAMMA_KINDS}}


def _new_row(name: str, scheme: str, n: int) -> dict[str, Any]:
    row: dict[str, Any] = {c: 0 for c in VERIFY_COLS}
    row.update(dataset=name, scheme=scheme, n=n, _cluster_bad=0, _cluster_total=0, _T_ids=[])
    return row


def _add(row: dict[str, Any], i: int, c: dict[str, Any]) -> None:
    """Add one deployment's comparison to its row."""
    if not c["T_same"]:
        row["T_members"] += 1
        row["_T_ids"].append(i)
    row["K_diff"] += int(not c["K_same"])
    row["f_lastbit"] += int(c["T_same"] and c["f"] == "lastbit")
    row["f_real"] += int(c["f"] == "real")
    for g in GAMMA_KINDS:
        gc = c[g]
        row[f"{g}_members"] += int(gc["members"])
        row[f"{g}_fracs_lastbit"] += int(not gc["members"] and gc["fracs"] == "lastbit")
        row[f"{g}_fracs_real"] += int(gc["fracs"] == "real")
    for t, differ in c["full"]["per_type"].items():
        row[f"full_{t}"] += int(differ)
    row["_cluster_bad"] += c["full"]["cluster_bad"]
    row["_cluster_total"] += c["full"]["cluster_total"]
    row["full_cluster_masks"] = f"{row['_cluster_bad']}/{row['_cluster_total']}"


def verify(data_dir: Path, splits_dir: Path, datasets: list[str] | None = None) -> tuple[list[dict[str, Any]], bool]:
    """Recompute every stored deployment on this machine and compare with the files.

    Membership (T, K, the masks of each Gamma type) is compared exactly; the floating bookkeeping (f, Gamma
    fracs) is split into last-bit differences (np.isclose with rtol RTOL, atol 0) and real ones. Deployments
    whose T differs are still compared on Gamma (their O differs, so their masks do) and listed in row["_T_ids"].

    Args:
        data_dir: The project's data directory.
        splits_dir: Directory of splits files.
        datasets: Restrict to these datasets (None: all in the directory).

    Returns:
        (rows of the table with the VERIFY_COLS keys, True if every column of _FAIL_COLS is 0).
    """
    stored = load_splits(splits_dir, datasets)
    cfg = cfg_e11()
    rows = []
    with threadpool_limits(limits=1):
        loaded: dict[str, Any] = {}
        for (name, scheme), recs in sorted(stored.items()):
            if name not in loaded:
                loaded = {name: e10.load_dataset(data_dir, name, cfg)}
            ds = loaded[name]
            row = _new_row(name, scheme, len(recs))
            for i in sorted(recs):
                _add(row, i, _compare_deployment(compute_one(ds, scheme, i, cfg), recs[i], ds.values.shape[1]))
            row["full_cluster_masks"] = f"{row['_cluster_bad']}/{row['_cluster_total']}"
            rows.append(row)
            logger.info("%s %s: %s", name, scheme, {c: row[c] for c in VERIFY_COLS[2:]})
    ok = all(r[c] == 0 for r in rows for c in _FAIL_COLS)
    return rows, ok


def _write_table(rows: list[dict[str, Any]], ok: bool, out: Path | None = None) -> None:
    """Print the table (and the deployments whose T differs) to stdout; also write it as TSV if out is given."""
    lines = ["\t".join(VERIFY_COLS)] + ["\t".join(str(r[c]) for c in VERIFY_COLS) for r in rows]
    table = "\n".join(lines) + "\n"
    notes = []
    for r in rows:
        ids = r["_T_ids"]
        if ids:
            more = f" (+{len(ids) - _MAX_IDS} more)" if len(ids) > _MAX_IDS else ""
            notes.append(f"T_members differ: {r['dataset']} {r['scheme']}: "
                         f"{', '.join(map(str, ids[:_MAX_IDS]))}{more}")
    lastbit = sum(r[c] for r in rows for c in ("f_lastbit", "full_fracs_lastbit", "xm_fracs_lastbit"))
    if ok and lastbit:
        notes.append(f"Only last-bit differences in f / Gamma fracs ({lastbit} deployment counts, "
                     f"np.isclose rtol={RTOL:g}, atol=0); memberships identical: exit 0.")
    sys.stdout.write(table + "".join(n + "\n" for n in notes))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table)
        logger.info("table written to %s", out)


# ----------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    """Command line entry; returns the exit code (verify: 0 identical, 3 differences)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--data-dir", type=Path, required=True)
    d.add_argument("--out-dir", type=Path, required=True)
    d.add_argument("--datasets", nargs="+", default=list(DEFAULT_DEPLOYS), choices=list(DEFAULT_DEPLOYS))
    d.add_argument("--schemes", nargs="+", default=list(e10.SCHEMES), choices=list(e10.SCHEMES))
    d.add_argument("--deploy-start", type=int, default=0)
    d.add_argument("--deploy-end", type=int, default=None, help="exclusive; default DEFAULT_DEPLOYS of each dataset")
    v = sub.add_parser("verify")
    v.add_argument("--data-dir", type=Path, required=True)
    v.add_argument("--splits-dir", type=Path, required=True)
    v.add_argument("--datasets", nargs="+", default=None)
    v.add_argument("--out", type=Path, default=None, help="also write the table as TSV")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    if args.cmd == "dump":
        dump(args.data_dir, args.out_dir, args.datasets, args.schemes, args.deploy_start, args.deploy_end)
        return 0
    rows, ok = verify(args.data_dir, args.splits_dir, args.datasets)
    _write_table(rows, ok, args.out)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
