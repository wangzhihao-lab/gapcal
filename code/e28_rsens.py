"""E28: the density deficit with the radius R of the configuration halved and doubled (plan/E28_E30_design.md 1).

The configuration z_u = (log d1, log d5, n_R) has as third component the number of context sensors within the radius
R; R0 = ds.r_sph, the median over all locations of the distance to the fifth nearest other location (E7Config
radius_rank = 5, uk_gate1.kth_neighbour_median), frozen. Only R changes here: factors FACTORS = (0.5, 1, 2) times R0
of the dataset (for a confirmation year, R0 of that year's network). Nothing else of the frozen path is changed; no
existing file is modified (this module only calls the frozen functions, with ds.r_sph replaced in a copy of ds).

Subcommand ``run`` (development data 2023, frozen splits; one task per deployment, a process pool):

* the deployment is rebuilt as code/e11_dev.run_deployment rebuilds it: e12_splits.install(--splits-dir), E11
  settings (e12_splits.cfg_e11), e7_assumptions.prepare_deployment(keep_scores=True) with the original ds (R0), so
  the abs scores of every pseudo-unit of the stored Gamma on the calibration times are those of E12;
* log Q_u^fit per base (krg, lr) exactly as e11_dev.run_deployment (lines 741-743): needed half-width
  (e7_ours.needed_halfwidth, alpha = 0.1) on the fixed half H_fit = e7_assumptions.half_columns, log where finite
  and positive; it does not depend on R;
* for every factor f: e12_deficit_index.deployment_z(ds with r_sph = f R0, O, T, stored Gamma "full") gives the raw
  configurations of the Gamma pseudo-units, of the targets and of the leave-one-out units; the Standardizer is fitted
  on the Gamma units (as prepare_deployment); b = e10_local.fit_difficulty(log Q_u^fit, z_u, unit sensor).b (the
  within-sensor least squares); per target the density deficit delta = b . (z_v - z-bar_LOO)
  (e12_deficit_index.add_indices, delta_loo);
* at f = 1 the reconstruction is checked against prepare_deployment (phi_u, z_u, phi_t array_equal; unit sensors)
  and the refitted b is compared with the frozen b of runs/e12_ours/*/deploy.csv (relative difference; the gate of
  design 1 is |b - b_frozen| / |b_frozen| <= 1e-9 for every component and base).

Subcommand ``run`` also computes (as two pool tasks) the geometry of the administrative (leave-one-state-out)
deployments of the AQS confirmation years for every factor, as e13_admin_predict.admin_geometry does (data
data_e17/y<year>, splits splits/e17_conf_y<year>_admin, stored Gamma "full", R0 of that year's data).

Outputs in --out-dir (each file written to .tmp and renamed; --resume skips the deployments with a d_ file):
* d_<dataset>_<scheme>_<deploy>.csv: one row per factor x base: r_km, b1..b3, b0, n_fit, n_units, n_targets,
  n_loo, mean1..3, std1..3 (Standardizer), zl1..zl3 (z-bar_LOO), delta_mean, delta_median, share of Gamma units with
  n_R = 0, at f = 1 the frozen b and the relative differences, KRG covariance parameters, seconds, load, peak RSS;
* t_<dataset>_<scheme>_<deploy>.csv: one row per factor x target: sensor, log_d1, z1..z3;
* u_<dataset>_<scheme>_<deploy>.npz: unit_sensor, logq_krg, logq_lr (float64), so that any other R can be
  recomputed later from geometry alone;
* admin_<year>.csv (targets: year, factor, r_km, deploy, sensor, z1..z3) and admin_<year>_deploy.csv (year, factor,
  r_km, deploy, n_gam, n_loo, zl1..zl3);
* config.json (settings, subsample, environment, code sha256), failures.csv (only when a task failed).

Subsample (design 1, fixed before the runs): the 15 environmental network x synthetic hold-out cells, in every cell
the --per-cell (default 10) smallest deployment ids of cloud/make_jobs.E12_OURS_RANGES; --keys overrides it (probe).

Run (from the project root; --workers processes, each limited to 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/e28_rsens.py run --out-dir runs/e28_rsens --log-file logs/e28_rsens.log --workers 4 \
    > logs/e28_rsens.out 2>&1 &
Probe (gate and timing; one deployment per network, admin geometry skipped):
    .venv/bin/python -I code/e28_rsens.py run --out-dir runs/_e28_probe --log-file runs/_e28_probe/run.log \
    --workers 1 --no-admin --keys aqi36:cluster:30 aurn_pm25:cluster:30 nrel_al:cluster:30 aqi437:cluster:30 \
    aqs_pm25:cluster:10


"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import logging
import multiprocessing as mp
import os
import platform
import resource
import shlex
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
for _p in (_CODE_DIR, _ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e7_assumptions as ea
import e7_common as ec
import e7_ours as eo
import e10_local as e10
import e12_deficit_index as edi
import e12_splits as es
from make_jobs import E12_OURS_RANGES

__all__ = ["FACTORS", "GATE_RTOL", "admin_task", "deploy_task", "logq_fit", "main", "subsample", "z_at"]

logger = logging.getLogger(__name__)

FACTORS: tuple[float, ...] = (0.5, 1.0, 2.0)
ALPHA = 0.1
BASES: tuple[str, ...] = ("krg", "lr")
SCHEMES: tuple[str, ...] = ("random", "cluster", "isolated")
ENV: tuple[str, ...] = edi.ENV_DATASETS  # aqi36, aqi437, aurn_pm25, nrel_al, aqs_pm25
PER_CELL = 10
GATE_RTOL = 1e-9
ADMIN_DATASET = "aqs_pm25"
ADMIN_YEARS: tuple[str, ...] = ("2024", "2022")
ADMIN_SCHEME = "cluster"
ADMIN_BASE = 1000
# Relative cost of one deployment (cloud medians of sec_total in runs/e12_ours/*/deploy.csv), for the task order.
COST = {"aqs_pm25": 280.0, "aqi437": 250.0, "aurn_pm25": 71.0, "nrel_al": 72.0, "aqi36": 37.0}
ENV_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
               "PYTHONHASHSEED")
CODE_FILES = ("e28_rsens.py", "e7_assumptions.py", "e7_common.py", "e7_ours.py", "e10_local.py",
              "e12_deficit_index.py", "e12_splits.py", "uk_gate1.py")
Key = tuple[str, str, int]


# ----------------------------------------------------------------------------- pieces


def subsample(per_cell: int = PER_CELL) -> list[Key]:
    """The per_cell smallest deployment ids of every environmental network x hold-out cell (design 1).

    Args:
        per_cell: Deployments per cell.

    Returns:
        Keys (dataset, scheme, deploy) in ENV x SCHEMES order.

    Raises:
        ValueError: If a cell has fewer than per_cell deployments in E12_OURS_RANGES.
    """
    keys: list[Key] = []
    for name in ENV:
        a, b = E12_OURS_RANGES[name]
        if b - a < per_cell:
            raise ValueError(f"{name}: {b - a} deployments per cell, fewer than {per_cell}")
        keys += [(name, s, i) for s in SCHEMES for i in range(a, a + per_cell)]
    return keys


def logq_fit(scores: np.ndarray, h_fit: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """log Q_u^fit of every pseudo-unit, as e11_dev.run_deployment (NaN where Q is not finite or not positive).

    Args:
        scores: (N_u, n_cal) abs scores on the calibration times.
        h_fit: Column positions of H_fit.
        alpha: Miscoverage level of the needed half-width.

    Returns:
        (N_u,) float64.
    """
    q_fit = np.asarray(eo.needed_halfwidth(scores[:, h_fit], alpha), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(q_fit) & (q_fit > 0), np.log(q_fit), np.nan)


def z_at(ds: Any, factor: float, obs: np.ndarray, unobs: np.ndarray, gamma: ec.GammaMasks,
         cfg: ec.E7Config) -> tuple[edi.DeployZ, np.ndarray, float]:
    """Geometry of a deployment with radius factor x R0.

    Args:
        ds: Dataset (r_sph = R0).
        factor: Multiplier of R0 (1 keeps ds itself).
        obs: Observed sensors O.
        unobs: Targets T.
        gamma: Stored pool Gamma.
        cfg: E11 settings.

    Returns:
        (e12_deficit_index.DeployZ, standardised Gamma units z_u, radius in km).
    """
    ds_f = ds if factor == 1.0 else dataclasses.replace(ds, r_sph=factor * ds.r_sph)
    dz = edi.deployment_z(ds_f, obs, unobs, gamma, cfg)
    z_u = eo.Standardizer.fit(dz.phi_u).transform(dz.phi_u)
    return dz, z_u, float(ds_f.r_sph)


@functools.lru_cache(maxsize=2)
def _dataset(data_dir: str, name: str) -> Any:
    """Dataset of a data directory, loaded once per worker process."""
    return e10.load_dataset(Path(data_dir), name, es.cfg_e11())


def _write_atomic_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, float_format="%.17g")
    tmp.replace(path)


def _peak_rss_gb() -> float:
    """Peak resident set size of this process in GB (macOS reports bytes, Linux kilobytes)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(r) / (1e9 if sys.platform == "darwin" else 1e6)


def _tag(key: Key) -> str:
    return f"{key[0]}_{key[1]}_{key[2]}"


# ----------------------------------------------------------------------------- tasks


def deploy_task(data_dir: str, key: Key, factors: Sequence[float], frozen: dict[str, float] | None,
                out_dir: str) -> dict[str, Any]:
    """One development deployment: scores at R0, then the slope and the deficit for every factor; files written.

    Args:
        data_dir: Data directory of the development data.
        key: (dataset, scheme, deploy).
        factors: Multipliers of R0.
        frozen: Frozen slopes b1_krg .. b3_lr of runs/e12_ours (None if absent).
        out_dir: Output directory.

    Returns:
        Summary: key, seconds, the largest relative difference of b at f = 1 from the frozen b, peak RSS.

    Raises:
        RuntimeError: If the stored Gamma does not give prep.unit_sensor, or the f = 1 reconstruction differs
            from prepare_deployment.
    """
    name, scheme, i = key
    t_all = time.perf_counter()
    load1 = os.getloadavg()[0]
    ds = _dataset(data_dir, name)
    cfg = es.cfg_e11()
    t0 = time.perf_counter()
    prep = ea.prepare_deployment(ds, scheme, i, cfg, keep_scores=True)
    sec_prep = time.perf_counter() - t0
    kept = prep.kept
    if kept is None:
        raise RuntimeError(f"{key}: prepare_deployment kept no scores")
    t0 = time.perf_counter()
    h_fit = ea.half_columns(prep.n_cal, prep.key)
    logq = {b: logq_fit(kept.scores[b], h_fit) for b in BASES}
    masks = ec.gamma_masks(ds, prep.obs, cfg, prep.key)
    sensor_u, _mask_u = ec.unit_index(masks)
    if not np.array_equal(sensor_u, prep.unit_sensor):
        raise RuntimeError(f"{key}: stored Gamma does not give prep.unit_sensor")
    d_rows: list[dict[str, Any]] = []
    t_rows: list[pd.DataFrame] = []
    rels: list[float] = []
    for f in factors:
        dz, z_u, r_km = z_at(ds, f, prep.obs, prep.unobs, masks, cfg)
        if f == 1.0 and not (np.array_equal(dz.phi_u, prep.phi_u) and np.array_equal(z_u, prep.z_u)
                             and np.array_equal(dz.phi_t, prep.phi_t)):
            raise RuntimeError(f"{key}: the R0 reconstruction differs from prepare_deployment")
        t_rows.append(pd.DataFrame({"dataset": name, "scheme": scheme, "deploy": i, "factor": f,
                                    "sensor": prep.unobs, "log_d1": dz.phi_t[:, 0], "z1": dz.z_t[:, 0],
                                    "z2": dz.z_t[:, 1], "z3": dz.z_t[:, 2]}))
        for base in BASES:
            fit = e10.fit_difficulty(logq[base], z_u, prep.unit_sensor)
            delta = edi.delta_index(dz.z_t, dz.zbar_loo, fit.b)
            row: dict[str, Any] = {
                "dataset": name, "scheme": scheme, "deploy": i, "factor": f, "r_km": r_km, "r0_km": float(ds.r_sph),
                "base": base, "b1": fit.b[0], "b2": fit.b[1], "b3": fit.b[2], "b0": fit.b0, "n_fit": fit.n_fit,
                "n_units": int(dz.phi_u.shape[0]), "n_targets": int(prep.unobs.size), "n_loo": dz.n_loo,
                "share_nr0_units": float(np.mean(dz.phi_u[:, 2] == 0)),
                "share_nr0_targets": float(np.mean(dz.phi_t[:, 2] == 0)),
                "delta_mean": float(delta.mean()), "delta_median": float(np.median(delta)),
                **{f"mean{j + 1}": dz.mean[j] for j in range(3)}, **{f"std{j + 1}": dz.std[j] for j in range(3)},
                **{f"zl{j + 1}": dz.zbar_loo[j] for j in range(3)},
            }
            if f == 1.0 and frozen is not None:
                bf = np.array([frozen[f"b{j}_{base}"] for j in (1, 2, 3)], dtype=np.float64)
                rel = np.abs(fit.b - bf) / np.abs(bf)
                row.update({**{f"b{j + 1}_frozen": bf[j] for j in range(3)},
                            **{f"rel{j + 1}": rel[j] for j in range(3)}})
                rels.extend(float(v) for v in rel)
            d_rows.append(row)
    sec_rest = time.perf_counter() - t0
    cov = dataclasses.asdict(kept.cov)
    for row in d_rows:
        row.update({f"krg_{k}": v for k, v in cov.items()})
        row.update({"sec_prepare": sec_prep, "sec_rest": sec_rest, "sec_total": time.perf_counter() - t_all,
                    "load1": load1, "peak_rss_gb": _peak_rss_gb(), "pid": os.getpid()})
    out = Path(out_dir)
    tag = _tag(key)
    tmp = out / f"u_{tag}.tmp.npz"
    np.savez_compressed(tmp, unit_sensor=prep.unit_sensor.astype(np.int32), logq_krg=logq["krg"],
                        logq_lr=logq["lr"])
    tmp.replace(out / f"u_{tag}.npz")
    _write_atomic_csv(pd.concat(t_rows, ignore_index=True), out / f"t_{tag}.csv")
    _write_atomic_csv(pd.DataFrame(d_rows), out / f"d_{tag}.csv")  # last: marks the deployment as done
    max_rel = float(np.max(rels)) if rels else float("nan")  # np.max propagates a NaN (0 / 0), which fails the gate
    return {"key": key, "sec_prepare": sec_prep, "sec_total": time.perf_counter() - t_all, "max_rel": max_rel,
            "peak_rss_gb": _peak_rss_gb()}


def admin_task(year: str, factors: Sequence[float], out_dir: str) -> dict[str, Any]:
    """Geometry of the administrative AQS deployments of a confirmation year for every factor (admin_<year>.csv).

    As e13_admin_predict.admin_geometry (run by code/e17_conf_predict.py for these years): data_e17/y<year>, splits
    splits/e17_conf_y<year>_admin, hold-out name "cluster", deployments from 1000, O = all sensors minus T, stored
    Gamma "full"; R0 is that of the year's data.

    Args:
        year: "2024" or "2022".
        factors: Multipliers of R0.
        out_dir: Output directory.

    Returns:
        Summary: year, deployments, seconds.

    Raises:
        RuntimeError: If a stored n_sensors differs from the data or a deployment id is below ADMIN_BASE.
    """
    t_all = time.perf_counter()
    cfg = es.cfg_e11()
    ds = _dataset(str(_ROOT / "data_e17" / f"y{year}"), ADMIN_DATASET)
    splits = _ROOT / "splits" / f"e17_conf_y{year}_admin"
    recs = es.load_splits(splits, [ADMIN_DATASET])[(ADMIN_DATASET, ADMIN_SCHEME)]
    n_all = ds.values.shape[1]
    t_rows: list[pd.DataFrame] = []
    d_rows: list[dict[str, Any]] = []
    for i in sorted(recs):
        rec = recs[i]
        if rec["n_sensors"] != n_all or i < ADMIN_BASE:
            raise RuntimeError(f"{year} #{i}: n_sensors {rec['n_sensors']} vs {n_all}, or below {ADMIN_BASE}")
        unobs = rec["T"].astype(int)
        obs = np.setdiff1d(np.arange(n_all), unobs, assume_unique=True)
        for f in factors:
            dz, _z_u, r_km = z_at(ds, f, obs, unobs, rec["full"], cfg)
            t_rows.append(pd.DataFrame({"year": year, "factor": f, "r_km": r_km, "dataset": ADMIN_DATASET,
                                        "scheme": ADMIN_SCHEME, "deploy": i, "sensor": unobs,
                                        "log_d1": dz.phi_t[:, 0], "z1": dz.z_t[:, 0], "z2": dz.z_t[:, 1],
                                        "z3": dz.z_t[:, 2]}))
            d_rows.append({"year": year, "factor": f, "r_km": r_km, "r0_km": float(ds.r_sph),
                           "dataset": ADMIN_DATASET, "scheme": ADMIN_SCHEME, "deploy": i, "n_gam": len(dz.phi_u),
                           "n_loo": dz.n_loo, "share_nr0_targets": float(np.mean(dz.phi_t[:, 2] == 0)),
                           **{f"zl{j + 1}": dz.zbar_loo[j] for j in range(3)},
                           **{f"zg{j + 1}": dz.zbar_gam[j] for j in range(3)}})
    out = Path(out_dir)
    _write_atomic_csv(pd.concat(t_rows, ignore_index=True), out / f"admin_{year}.csv")
    _write_atomic_csv(pd.DataFrame(d_rows), out / f"admin_{year}_deploy.csv")
    return {"year": year, "n_deploy": len(recs), "sec_total": time.perf_counter() - t_all}


# ----------------------------------------------------------------------------- driver


def _init_worker(splits_dir: str, log_file: str) -> None:
    """Worker set-up: frozen splits installed, native thread pools at 1 thread, logging to the run log."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(process)d %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(log_file)], force=True)
    es.install(splits_dir)
    threadpool_limits(limits=1)


def _run_task(task: tuple[Any, ...]) -> dict[str, Any]:
    """Pool entry: ("deploy", data_dir, key, factors, frozen, out_dir) or ("admin", year, factors, out_dir)."""
    kind = task[0]
    label = f"admin {task[1]}" if kind == "admin" else " ".join(map(str, task[2]))
    try:
        res = admin_task(*task[1:]) if kind == "admin" else deploy_task(*task[1:])
    except (*ea.FAILURES, KeyError, OSError) as exc:
        logger.exception("%s failed", label)
        return {"task": label, "error": repr(exc)}
    logger.info("%s done: %s", label, {k: v for k, v in res.items() if k not in ("key", "year")})
    return {"task": label, **res}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _frozen_slopes(e12_dir: Path, datasets: list[str]) -> dict[Key, dict[str, float]]:
    """Frozen b1_krg .. b3_lr of runs/e12_ours/*/deploy.csv per deployment (e12_deficit_index.read_deploy)."""
    d = edi.read_deploy(e12_dir, datasets)
    cols = [f"b{j}_{b}" for b in BASES for j in (1, 2, 3)]
    return {(str(r.dataset), str(r.scheme), int(r.deploy)): {c: float(getattr(r, c)) for c in cols}
            for r in d.itertuples(index=False)}


def _parse_key(text: str) -> Key:
    name, scheme, i = text.split(":")
    return name, scheme, int(i)


def _cmd_run(args: argparse.Namespace) -> int:
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(process)d %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    keys = [_parse_key(k) for k in args.keys] if args.keys else subsample(args.per_cell)
    factors = tuple(args.factors)
    if 1.0 not in factors:
        raise ValueError("the factors must contain 1 (R0: the reproduction gate and the reference)")
    frozen = _frozen_slopes(args.e12_dir, sorted({k[0] for k in keys}))
    done = {p.name[2:-4] for p in out.glob("d_*.csv")} if args.resume else set()
    todo = [k for k in keys if _tag(k) not in done]
    todo.sort(key=lambda k: (-COST.get(k[0], 0.0), keys.index(k)))
    tasks: list[tuple[Any, ...]] = [("deploy", str(args.data_dir), k, factors, frozen.get(k), str(out)) for k in todo]
    if not args.no_admin:
        tasks += [("admin", y, factors, str(out)) for y in args.admin_years
                  if not (args.resume and (out / f"admin_{y}_deploy.csv").exists())]
    command = " ".join(f"{k}={os.environ[k]}" for k in ENV_THREADS if k in os.environ)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    snap = {
        "design": "plan/E28_E30_design.md section 1", "factors": list(factors), "alpha": ALPHA, "bases": list(BASES),
        "gate_rtol": GATE_RTOL, "per_cell": args.per_cell, "subsample": [list(k) for k in keys],
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"},
        "command": command, "cfg": dataclasses.asdict(es.cfg_e11()),
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "threads": {k: os.environ.get(k) for k in ENV_THREADS}},
        "code_sha256": {f: _sha256(_CODE_DIR / f) for f in CODE_FILES},
        "splits_sha256": {p.name: _sha256(p) for name in sorted({k[0] for k in keys})
                          for p in sorted(Path(args.splits_dir).glob(f"splits_{name}_*.npz"))},
    }
    cfg_path = out / ("config.json" if not (out / "config.json").exists()
                      else f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json")
    cfg_path.write_text(json.dumps(snap, indent=1, default=str))
    logger.info("E28 -> %s: %d deployments (%d to do), %d admin tasks, factors %s, %d workers", out, len(keys),
                len(todo), len(tasks) - len(todo), factors, args.workers)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        _init_worker(str(args.splits_dir), str(args.log_file))
        logging.getLogger().addHandler(logging.StreamHandler())
        results = [_run_task(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, initializer=_init_worker,
                      initargs=(str(args.splits_dir), str(args.log_file))) as pool:
            for r in pool.imap_unordered(_run_task, tasks):
                results.append(r)
                logger.info("%d / %d tasks back (%.0f s)", len(results), len(tasks), time.perf_counter() - t0)
    fails = [r for r in results if "error" in r]
    if fails:
        _write_atomic_csv(pd.DataFrame(fails), out / "failures.csv")
    gate = [r["max_rel"] for r in results if "max_rel" in r]
    logger.info("done in %.0f s: %d tasks, %d failures; largest relative difference of b at R0 from the frozen b: "
                "%s", time.perf_counter() - t0, len(results), len(fails), f"{max(gate):.3e}" if gate else "none")
    (out / "DONE").write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} tasks {len(results)} failures {len(fails)}\n")
    return 1 if fails else 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="scores at R0, slopes and deficits for every factor; admin geometry")
    r.add_argument("--data-dir", type=Path, default=_ROOT / "data")
    r.add_argument("--splits-dir", type=Path, default=_ROOT / "splits" / "cloud_c9i_20261111")
    r.add_argument("--e12-dir", type=Path, default=_ROOT / "runs" / "e12_ours")
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--log-file", type=Path, required=True)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--per-cell", type=int, default=PER_CELL)
    r.add_argument("--keys", nargs="*", default=None, help="dataset:scheme:deploy (overrides the subsample)")
    r.add_argument("--factors", type=float, nargs="+", default=list(FACTORS))
    r.add_argument("--admin-years", nargs="+", default=list(ADMIN_YEARS))
    r.add_argument("--no-admin", action="store_true")
    r.add_argument("--resume", action="store_true")
    r.set_defaults(func=_cmd_run)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = _parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
