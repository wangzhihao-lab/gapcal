"""E25: the kriging variance interval of the paper's KRG predictor (plan/E25_krigvar_design.md), a baseline driver.

No existing file is changed. Method (design section 1): at every (target, test time) the KRG predictor of
e7_common (ordinary kriging on the k_krig = 30 nearest context sensors with a valid reading among the k_krig_search =
60 nearest, exponential covariance with nugget fitted on the local semivariogram of O in the train window) gives the
prediction f and the ordinary-kriging variance

    sigma2_OK = (sigma2 + tau2) - w'c - mu,

w and mu the solution of the bordered system [C 1; 1' 0][w; mu] = [c; 1] that the prediction itself solves (same
neighbours, same covariance parameters, same extended covariance table e7_common._krige_table with its 1e-10 relative
jitter on the sensor diagonal, same batches of np.linalg.solve; the multiplier mu is the last entry of the same
solution). The target's own variance sigma2 + tau2 includes the nugget (the predicted quantity is a reading). The
interval is f +- z sigma_OK, z = Phi^-1(1 - alpha / 2), alpha = 0.1. No calibration, no calibration time is used.
krige_weights_mu / krige_rows_var / krige_static_var copy _krige_weights / _krige_rows / _krige_static operation by
operation; every run recomputes the predictions with e7_common._krige_static and stops unless they are equal value by
value (deploy.csv pred_check). sigma2_OK >= tau2 > 0 in exact arithmetic; a negative value on a valid test pair is
counted (n_var_negative, check fails on it) and clipped at 0.

Deployment and times: exactly the path of e7_assumptions.prepare_deployment, which e17_dev (GapCal, group e17fam) and
e12_ours (group ours) use: e12_splits.install(--splits-dir), T, O = e7_common.deployment, (train, cal, val, test) =
e7_common.times, covariance = fit_semivariogram(empirical_variogram(..., "local")) on the train times, the
configuration E7Config with k_u = 100 (k_u does not enter KRG). A valid test pair is keep = ok & valid, ok = some
of the k_search = 30 nearest context sensors has a reading at that time (the ok of e7_common.predict_static: there
n_sel > 0 of the k nearest valid among those 30, i.e. any valid among them); the KRG neighbour list (60 nearest)
contains those 30, so every valid pair has a kriging system.

Rule R (--rule R --block B, B in 2..6): e20_timeorder.py run accepts only its four known entries, so this driver
imports e20_timeorder and calls its apply_timeorder(rule, block) itself (the function the wrapper calls; nothing of
e20_timeorder is changed): e7_common.times then returns the rule-R times, from the same generator as for every other
entry, and e20_time.json is written with e20_timeorder.InfoWriter (the same record, so `e20_timeorder.py check` can
compare the times and the valid pairs of this group with e17fam). The baseline is not calibrated: the rule only
changes the test times.

Covariance parameters (design section 6): `run` requires --cov-ref-dir, a block directory of the cheap group of the
same data, protocol and rule (or its parent group directory). Its deploy.csv rows (that directory and its immediate
subdirectories) give, for (dataset, scheme, deploy), the sigma2, phi_km, tau2 recorded when the other methods were
evaluated (cloud run); the kriging uses those, so the predictor is the one the other methods were evaluated with
(the local variogram fit differs across platforms in the 5th-8th significant digit). The local fit is still computed
and written to deploy.csv as sigma2_local, phi_km_local, tau2_local; cov_source is the reference deploy.csv (path
relative to the project root). A deployment without exactly one reference row, or with a reference value that is
not a finite positive number, fails (no fallback to the local fit). config.json records the reference directory and
the sha256 of every reference deploy.csv.

Outputs (in --out-dir; the layout of the cheap group, code/uk_e7.py, so e17_conf_report.load_group("cheap", ...),
uk_e7_report.read_group and e11_vs_opponents.opponent_frame read it; group krigvar, method krig_int, score abs,
predictor krg): metrics.csv (one row per deployment: the all-target metrics of uk_e7.evaluate, without the cal_ /
flag_ columns, which need the calibratability flags; plus cov_finite, hw_median, z), sites.csv (per target: x_km,
y_km, d1_km, n_pairs, q0_krg = the needed half-width eo.needed_halfwidth(|e|, alpha) of the KRG test errors, as q0
of e17fam targets.csv, and the time coverage cov__krg__krig_int__abs), deploy.csv (counts, covariance, mae_krg as
uk_e7 writes it, pred_check, n_var_negative, rule, block; no timing column, so two runs give the same bytes),
failures.csv (only if a deployment failed), timing.md (seconds), config.json (design, settings, command, platform,
library versions, sha256 of the data, split and code files), e20_time.json (rule R only). The log does not print any
coverage.

Subcommands:
  run     the deployments [--deploy-start, --deploy-end) of the datasets and schemes; exit 1 if one failed.
  check   one output directory: every deployment present once, no failure, pred_check identical, no negative
          variance, rule R recorded with every order check passed; exit 0 / 1, prints no value.
  xcheck  against the GapCal outputs of the same deployments (targets.csv of e17fam or ours: target set, n_test,
          valid pairs per target, q0 of base krg) and optionally the cheap group (deploy.csv mae_krg,
          n_test_pairs, target set); prints counts and largest differences only.
  jobs    write the job list (cloud_status/jobs_e25_krigvar.txt) for cloud/run_pool_mem.py.

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e25_krigvar.py run --splits-dir splits/e23_eea2024_fam --data-dir data_e23/eea2024 \
    --out-dir runs/_e25_try_$STAMP/aqs_pm25_cluster_1012_1013 --log-file runs/_e25_try_$STAMP/run.log \
    --datasets aqs_pm25 --schemes cluster --deploy-start 1012 --deploy-end 1013 \
    --cov-ref-dir runs/e23_eea/eea2024/cheap/aqs_pm25_cluster_1012_1013 [--rule R --block 2]
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import logging
import math
import os
import platform
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import norm
from threadpoolctl import threadpool_info, threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_assumptions as ea
import e7_common as ec
import e7_ours as eo
import e10_local as e10
import e12_splits as es
import e20_timeorder as e20
import uk_e7
from uk_core import neighbour_table
from uk_gate1 import Dataset

__all__ = ["ALPHA", "GROUP", "JOB_SETS", "METHOD", "PREDICTOR", "SCORE", "CovRef", "CovRefError", "DeployResult",
           "JobSet", "Z", "check_dir", "context_ok", "halfwidths", "job_lines", "krige_rows_var", "krige_static_var",
           "krige_weights_mu", "load_cov_ref", "main", "ok_variance", "run_one", "write_outputs", "xcheck"]

logger = logging.getLogger(__name__)

ALPHA = 0.1
Z = float(norm.ppf(1.0 - ALPHA / 2.0))
GROUP = "krigvar"
METHOD = "krig_int"
SCORE = "abs"
PREDICTOR = "krg"
RULES = ("frozen", "R")
KEY = ["dataset", "scheme", "deploy"]
SITE_COV = f"cov__{PREDICTOR}__{METHOD}__{SCORE}"
ENV_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
               "PYTHONHASHSEED")
CODE_FILES = ("e25_krigvar.py", "e7_common.py", "e7_assumptions.py", "e7_ours.py", "e7_opponents.py", "uk_core.py",
              "uk_gate1.py", "uk_e6.py", "uk_e7.py", "e10_local.py", "e12_splits.py", "e20_timeorder.py")
FAILURES = ea.FAILURES
DESIGN = "plan/E25_krigvar_design.md"
NAN = float("nan")


# ----------------------------------------------------------------------------- kriging with the variance


def krige_weights_mu(nb: np.ndarray, d0: np.ndarray, slot: np.ndarray, kt: Any, max_systems: int
                     ) -> tuple[np.ndarray, np.ndarray]:
    """e7_common._krige_weights (same index layout, matrices, right-hand sides and solve calls) plus mu.

    Args:
        nb: (U, K) neighbour sensor indices (ignored where slot is False).
        d0: (U, K) distances from the target to the neighbours (km).
        slot: (U, K) True where the slot holds a used neighbour.
        kt: Extended covariance table (e7_common._krige_table).
        max_systems: Systems per numpy solve call.

    Returns:
        (w, mu): w (U, K) exactly as _krige_weights (zero at unused slots); mu (U,) the Lagrange multiplier, the last
        entry of the same solution (1.0 in a row without a used slot, whose system is the identity).
    """
    u, kk = nb.shape
    w = np.zeros((u, kk))
    mu = np.zeros(u)
    if u == 0 or kk == 0:
        return w, mu
    idx = np.empty((u, kk + 1), dtype=np.intp)
    idx[:, :kk] = np.where(slot, nb, kt.n + np.arange(kk)[None, :])
    idx[:, kk] = np.where(slot.any(axis=1), kt.n + kt.k, kt.n + kt.k + 1)
    rhs_all = np.zeros((u, kk + 1, 1))
    rhs_all[:, :kk, 0] = np.where(slot, kt.cov.cross(d0), 0.0)
    rhs_all[:, kk, 0] = 1.0
    size = kt.ext.shape[0]
    flat = kt.ext.ravel()
    for s0 in range(0, u, max_systems):
        ii = idx[s0 : s0 + max_systems]
        a = np.take(flat, ii[:, :, None] * size + ii[:, None, :])
        sol = np.linalg.solve(a, rhs_all[s0 : s0 + max_systems])
        w[s0 : s0 + max_systems] = sol[:, :kk, 0]
        mu[s0 : s0 + max_systems] = sol[:, kk, 0]
    w[~slot] = 0.0
    return w, mu


def ok_variance(w: np.ndarray, mu: np.ndarray, c: np.ndarray, slot: np.ndarray, cov: ec.CovParams) -> np.ndarray:
    """Ordinary-kriging variance of a batch of systems: (sigma2 + tau2) - w'c - mu.

    Args:
        w: (U, K) weights (zero at unused slots).
        mu: (U,) Lagrange multipliers.
        c: (U, K) covariances between the target and the neighbours (zero at unused slots).
        slot: (U, K) used slots.
        cov: Covariance parameters.

    Returns:
        (U,) variances, NaN in a row without a used slot (no prediction there).
    """
    var = (cov.sigma2 + cov.tau2) - (w * c).sum(axis=1) - mu
    return np.where(slot.any(axis=1), var, np.nan)


def krige_rows_var(ds: Dataset, t: np.ndarray, nb_idx: np.ndarray, nb_dist: np.ndarray, kt: Any, cfg: ec.E7Config,
                   group: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """e7_common._krige_rows (same operations, same predictions) plus the kriging variance of every row.

    Args:
        ds: Dataset.
        t: (N,) time index of each row.
        nb_idx: (N, Ks) neighbour sensors of each row, nearest first.
        nb_dist: (N, Ks) their distances to the row's target (km).
        kt: Extended covariance table.
        cfg: E7 settings.
        group: (N,) ids of rows sharing target and neighbour list, or None (every row its own system).

    Returns:
        (pred, ok, var, n_systems): (N,) predictions, at least one valid neighbour used, variances (NaN where ok is
        False), and the number of distinct systems solved.
    """
    n = t.size
    if n == 0:
        return np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0), 0
    mv = ds.valid[t[:, None], nb_idx]
    sel = mv & (np.cumsum(mv, axis=1) <= cfg.k_krig)
    kk = min(cfg.k_krig, nb_idx.shape[1])
    if group is None:
        rep = np.arange(n)
        inv = rep
    else:
        rep, inv = ec._unique_rows(np.asarray(group, dtype=np.uint64), ec._pack_rows(sel))
    pos, slot = ec._first_slots(sel[rep], kk)
    nb = np.take_along_axis(nb_idx[rep], pos, axis=1)
    d0 = np.take_along_axis(nb_dist[rep], pos, axis=1)
    w, mu = krige_weights_mu(nb, d0, slot, kt, cfg.krig_systems)
    var_sys = ok_variance(w, mu, np.where(slot, kt.cov.cross(d0), 0.0), slot, kt.cov)
    slot_rows = slot[inv]
    y = np.where(slot_rows, ds.values[t[:, None], nb[inv]], 0.0)
    return (w[inv] * y).sum(axis=1), slot_rows.any(axis=1), var_sys[inv], int(rep.size)


def krige_static_var(ds: Dataset, ts: np.ndarray, table: Any, kt: Any, cfg: ec.E7Config
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """e7_common._krige_static (same row chunks, same predictions) plus the kriging variance.

    Args:
        ds: Dataset.
        ts: (nt,) times.
        table: Neighbour table of the targets (k_krig_search nearest context sensors).
        kt: Extended covariance table.
        cfg: E7 settings.

    Returns:
        (pred, ok, var, n_systems): (nt, n_targets) predictions, used-neighbour flags and variances, and the number of
        systems solved over all chunks.
    """
    nt, ntg = ts.size, table.idx.shape[0]
    pred = np.zeros((nt, ntg))
    ok = np.zeros((nt, ntg), dtype=bool)
    var = np.full((nt, ntg), np.nan)
    if nt == 0 or ntg == 0:
        return pred, ok, var, 0
    n_sys = 0
    per = max(1, cfg.krig_rows // nt)
    for j0 in range(0, ntg, per):
        js = np.arange(j0, min(ntg, j0 + per))
        j_rows = np.tile(js, nt)
        t_rows = np.repeat(ts, js.size)
        p, o, v, m = krige_rows_var(ds, t_rows, table.idx[j_rows], table.dist[j_rows], kt, cfg, j_rows)
        pred[:, js] = p.reshape(nt, js.size)
        ok[:, js] = o.reshape(nt, js.size)
        var[:, js] = v.reshape(nt, js.size)
        n_sys += m
    return pred, ok, var, n_sys


def context_ok(ds: Dataset, ts: np.ndarray, targets: np.ndarray, context: np.ndarray, cfg: ec.E7Config) -> np.ndarray:
    """The ok of e7_common.predict_static: some of the k_search nearest context sensors has a reading at the time.

    gather_predictions_sd sets ok = n_sel > 0, n_sel the number of the (at most k) nearest valid sensors among the
    k_search nearest; the first valid one is always selected, so ok = any valid among the k_search nearest.

    Returns:
        (n_times, n_targets) bool.
    """
    tab = neighbour_table(ds.dist, np.asarray(targets, dtype=int), np.asarray(context, dtype=int), cfg.k_search)
    return ds.valid[ts][:, tab.idx].any(axis=2)


def halfwidths(var: np.ndarray, z: float = Z) -> tuple[np.ndarray, int]:
    """Half-widths z sigma_OK (variances below 0 clipped at 0; NaN stays NaN) and the number of negative variances."""
    v = np.asarray(var, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        neg = int(np.count_nonzero(v < 0.0))
    return z * np.sqrt(np.maximum(v, 0.0)), neg


# ----------------------------------------------------------------------------- reference covariance parameters


COV_COLS = ("sigma2", "phi_km", "tau2")


class CovRefError(RuntimeError):
    """A deployment has no usable reference covariance: no row, several rows, or a value not finite and positive."""


def _rel(path: Path) -> str:
    """The path relative to the project root when it lies under it, else the absolute path."""
    p = path.resolve()
    try:
        return str(p.relative_to(_ROOT.resolve()))
    except ValueError:
        return str(p)


@dataclass(frozen=True)
class CovRef:
    """Covariance parameters recorded in the deploy.csv files of a cheap-group directory.

    Attributes:
        root: The directory given (--cov-ref-dir).
        sha256: sha256 of every deploy.csv read, keyed by its path relative to the project root.
        rows: dataset, scheme, deploy and the three parameters as written (strings), plus source (the file's path).
    """

    root: Path
    sha256: dict[str, str]
    rows: pd.DataFrame = field(repr=False)

    def lookup(self, dataset: str, scheme: str, deploy: int) -> tuple[ec.CovParams, str]:
        """The recorded parameters of one deployment.

        Args:
            dataset: Dataset name.
            scheme: Hold-out scheme.
            deploy: Deployment index.

        Returns:
            (CovParams, source): the parameters parsed exactly from the written decimal strings, and the file.

        Raises:
            CovRefError: No row or more than one row for the deployment, or a value missing, not finite or not > 0.
        """
        r = self.rows
        sub = r[(r["dataset"] == dataset) & (r["scheme"] == scheme) & (r["deploy"] == int(deploy))]
        tag = f"{dataset} {scheme} #{deploy}"
        if len(sub) != 1:
            where = sorted(set(sub["source"])) if len(sub) else []
            raise CovRefError(f"{tag}: {len(sub)} reference rows in {self.root} {where}")
        row = sub.iloc[0]
        vals: dict[str, float] = {}
        for c in COV_COLS:
            s = str(row[c]).strip()
            try:
                v = float(s)
            except ValueError as exc:
                raise CovRefError(f"{tag}: reference {c} {s!r} in {row['source']} is not a number") from exc
            if not (math.isfinite(v) and v > 0.0):
                raise CovRefError(f"{tag}: reference {c} {s!r} in {row['source']} is not finite and positive")
            vals[c] = v
        return ec.CovParams(sigma2=vals["sigma2"], phi_km=vals["phi_km"], tau2=vals["tau2"]), str(row["source"])


def load_cov_ref(ref_dir: Path) -> CovRef:
    """Read the deploy.csv files of a cheap block directory, or of the block directories under a group directory.

    The three parameters are kept as the written strings (parsed with float() on lookup, so the value is the one
    written); a file without one of the columns gives empty strings there, and a lookup of its rows fails.

    Raises:
        CovRefError: No deploy.csv in the directory or its immediate subdirectories.
    """
    dirs = _block_dirs([Path(ref_dir)], "deploy.csv")
    if not dirs:
        raise CovRefError(f"no deploy.csv in {ref_dir} or its subdirectories")
    parts: list[pd.DataFrame] = []
    sha: dict[str, str] = {}
    for d in dirs:
        path = d / "deploy.csv"
        src = _rel(path)
        sha[src] = _sha256(path)
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        for c in COV_COLS:
            if c not in df.columns:
                df[c] = ""
        part = df[[*KEY, *COV_COLS]].copy()
        part["deploy"] = part["deploy"].astype(int)
        part["source"] = src
        parts.append(part)
    return CovRef(root=Path(ref_dir), sha256=sha, rows=pd.concat(parts, ignore_index=True))


# ----------------------------------------------------------------------------- one deployment


@dataclass(frozen=True)
class DeployResult:
    """Outputs of one deployment: the metrics.csv row, the sites.csv rows, the deploy.csv row, the stage seconds."""

    metrics: dict[str, object]
    sites: pd.DataFrame
    deploy: dict[str, object]
    seconds: dict[str, float] = field(default_factory=dict)


def run_one(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, *, verify: bool = True, rule: str = "frozen",
            block: int | None = None, cov_ref: CovRef | None = None) -> DeployResult:
    """The kriging variance interval on one deployment.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings (E7Config with k_u = 100).
        verify: Recompute the predictions with e7_common._krige_static and require equality value by value.
        rule: Time rule in force (frozen or R; recorded only, the times come from e7_common.times).
        block: Block of rule R (recorded only).
        cov_ref: Recorded covariance parameters to krige with (the run subcommand always passes them); None krige
            with the local fit (unit tests only). The local fit is computed and recorded in both cases.

    Returns:
        DeployResult.

    Raises:
        CovRefError: cov_ref has no usable row for the deployment.
        RuntimeError: If the predictions differ from e7_common._krige_static, or a valid test pair has no variance.
        ValueError: From the variogram fit (fewer than three bins).
    """
    sec: dict[str, float] = {}
    t_all = time.perf_counter()
    if cov_ref is not None:
        cov, cov_source = cov_ref.lookup(ds.name, scheme, i)
    unobs, obs, frac, kc = ec.deployment(ds, scheme, i, cfg)
    ts_train, ts_cal, ts_val, ts_test = ec.times(ds, obs, scheme, i, cfg)
    ev = ec.empirical_variogram(ds, obs, ts_train, cfg, "local")
    cov_local = ec.fit_semivariogram(ev, ds.name)
    if cov_ref is None:
        cov, cov_source = cov_local, "local"
    sec["fit"] = time.perf_counter() - t_all

    t0 = time.perf_counter()
    kt = ec._krige_table(ds, cov, cfg)
    tab_k = neighbour_table(ds.dist, unobs, obs, cfg.k_krig_search)
    pred, _ok_k, var, n_sys = krige_static_var(ds, ts_test, tab_k, kt, cfg)
    sec["krige"] = time.perf_counter() - t0
    check = "skipped"
    if verify:
        t0 = time.perf_counter()
        ref, _ = ec._krige_static(ds, ts_test, tab_k, kt, cfg)
        if not np.array_equal(ref, pred):
            n_diff = int(np.count_nonzero(ref != pred))
            raise RuntimeError(f"{ds.name} {scheme} #{i}: {n_diff} predictions differ from e7_common._krige_static")
        check = "identical"
        sec["verify"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    keep = context_ok(ds, ts_test, unobs, obs, cfg) & ds.valid[ts_test][:, unobs]
    if np.isnan(var[keep]).any():
        raise RuntimeError(f"{ds.name} {scheme} #{i}: a valid test pair has no kriging variance")
    half, n_neg = halfwidths(np.where(keep, var, np.nan))
    y = ds.values[ts_test][:, unobs]
    abs_t = np.abs(y - pred)
    met, loc_cov = uk_e7.evaluate(abs_t, keep, half, ALPHA, np.zeros(unobs.size, dtype=bool))
    met = {k: v for k, v in met.items() if not k.startswith(("cal_", "flag_"))}
    fin = keep & np.isfinite(half)
    n_fin = int(fin.sum())
    cov_fin = float((fin & (abs_t <= np.where(fin, half, 0.0))).sum() / n_fin) if n_fin else NAN
    err_t = np.where(keep, abs_t, np.nan)
    q0 = np.asarray(eo.needed_halfwidth(err_t.T, ALPHA), dtype=np.float64)
    mae = float(abs_t[keep].mean()) if keep.any() else NAN
    sec["evaluate"] = time.perf_counter() - t0
    sec["total"] = time.perf_counter() - t_all

    metrics: dict[str, object] = {"dataset": ds.name, "scheme": scheme, "deploy": int(i), "predictor": PREDICTOR,
                                  "method": METHOD, "score": SCORE, **met, "cov_finite": cov_fin,
                                  "hw_median": float(np.median(half[keep])) if keep.any() else NAN, "z": Z}
    d_to = ds.dist[np.ix_(unobs, obs)]
    sites = pd.DataFrame({"dataset": ds.name, "scheme": scheme, "deploy": int(i), "sensor": unobs,
                          "x_km": ds.xy[unobs, 0], "y_km": ds.xy[unobs, 1], "d1_km": d_to.min(axis=1),
                          "n_pairs": keep.sum(axis=0), "q0_krg": q0, SITE_COV: loc_cov})
    v_keep = var[keep]
    deploy: dict[str, object] = {
        "dataset": ds.name, "scheme": scheme, "deploy": int(i), "n_sensors": int(ds.values.shape[1]),
        "n_unobserved": int(unobs.size), "n_observed": int(obs.size), "frac_target": frac, "k_clusters": kc,
        "n_train_t": int(ts_train.size), "n_cal_t": int(ts_cal.size), "n_val_t": int(ts_val.size),
        "n_test_t": int(ts_test.size), "n_test_pairs": int(keep.sum()), "sigma2": cov.sigma2, "phi_km": cov.phi_km,
        "tau2": cov.tau2, "sigma2_local": cov_local.sigma2, "phi_km_local": cov_local.phi_km,
        "tau2_local": cov_local.tau2, "cov_source": cov_source, "vario_max_lag": ev.max_lag, "vario_bins_kept": int(ev.h.size), "alpha": ALPHA, "z": Z,
        "k_krig": cfg.k_krig, "k_krig_search": cfg.k_krig_search, "n_krig_systems": n_sys,
        "n_var_negative": n_neg, "var_min_valid": float(v_keep.min()) if v_keep.size else NAN,
        "var_median_valid": float(np.median(v_keep)) if v_keep.size else NAN, "mae_krg": mae, "pred_check": check,
        "rule": rule, "block": block if block is not None else "",
    }
    logger.info("%s %s #%d |T|=%d |O|=%d test times %d valid pairs %d systems %d pred %s negative var %d cov %s | "
                "%.1fs (fit %.1f, krige %.1f, verify %.1f)", ds.name, scheme, i, unobs.size, obs.size, ts_test.size,
                int(keep.sum()), n_sys, check, n_neg, cov_source, sec["total"], sec["fit"], sec["krige"],
                sec.get("verify", 0.0))
    return DeployResult(metrics=metrics, sites=sites, deploy=deploy, seconds=sec)


# ----------------------------------------------------------------------------- outputs


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write df without index to path.tmp, then rename it (an interrupted write leaves the old file)."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def write_outputs(out_dir: Path, results: Sequence[DeployResult], failures: Sequence[dict[str, object]]) -> None:
    """Write metrics.csv, sites.csv, deploy.csv (last: it marks what is done), failures.csv and timing.md.

    Args:
        out_dir: Output directory.
        results: Results of the deployments done.
        failures: One dict per failed deployment (dataset, scheme, deploy, error).
    """
    if failures:
        _write_csv(pd.DataFrame(list(failures), columns=[*KEY, "error"]), out_dir / "failures.csv")
    if results:
        _write_csv(pd.DataFrame([r.metrics for r in results]), out_dir / "metrics.csv")
        _write_csv(pd.concat([r.sites for r in results], ignore_index=True), out_dir / "sites.csv")
        _write_csv(pd.DataFrame([r.deploy for r in results]), out_dir / "deploy.csv")
        lines = ["| dataset | scheme | deploy | " + " | ".join(f"sec_{k}" for k in ("fit", "krige", "verify",
                                                                                   "evaluate", "total")) + " |",
                 "|---|---|---|" + "---|" * 5]
        for r in results:
            d = r.deploy
            lines.append(f"| {d['dataset']} | {d['scheme']} | {d['deploy']} | "
                         + " | ".join(f"{r.seconds.get(k, 0.0):.2f}" for k in ("fit", "krige", "verify", "evaluate",
                                                                                 "total")) + " |")
        (out_dir / "timing.md").write_text("\n".join(lines) + "\n")


def _sha256(path: Path) -> str:
    """sha256 of a file (read in chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _environment(data_dir: Path, names: Sequence[str]) -> dict[str, object]:
    """Platform, library versions, thread pools and variables, sha256 of the inputs and of the code."""
    inputs = {}
    for name in names:
        for path in (data_dir / "clean" / f"{name}.npz", data_dir / "clean" / f"{name}_road.npz"):
            if path.exists():
                inputs[path.name] = _sha256(path)
    pools = [{k: d.get(k) for k in ("user_api", "internal_api", "num_threads", "version")} for d in threadpool_info()]
    np_blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "numpy_blas": f"{np_blas.get('name')} {np_blas.get('version')}",
        "threadpools": pools, "env": {k: os.environ.get(k) for k in ENV_THREADS}, "input_sha256": inputs,
        "code_sha256": {f: _sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()},
    }


def _command() -> str:
    """The command line of this process with the thread variables."""
    env = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    return f"{env} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)


def _snapshot(args: argparse.Namespace, cfg: ec.E7Config, patch: e20.TimePatch, ref: CovRef) -> dict[str, object]:
    """config.json: design, method, settings, rule, reference covariance, splits and data sha256, command, environment."""
    split_files = sorted(p for name in args.datasets for p in Path(args.splits_dir).glob(f"splits_{name}_*.npz"))
    return {
        "e25": {"design": DESIGN, "group": GROUP, "method": METHOD, "score": SCORE, "predictor": PREDICTOR,
                "alpha": ALPHA, "z": Z, "variance": "sigma2_OK = (sigma2 + tau2) - w'c - mu from the bordered system "
                "KRG solves (e7_common._krige_table, nugget on the target)", "calibration": "none",
                "interval": "f +- z sqrt(max(sigma2_OK, 0))", "rule": args.rule, "block": args.block,
                "time_patch": patch.changes, "pred_check": "e7_common._krige_static equal value by value",
                "splits_dir": str(args.splits_dir), "splits_sha256": {p.name: _sha256(p) for p in split_files},
                "covariance": "sigma2, phi_km, tau2 recorded in the reference deploy.csv (design section 6); the "
                "local fit is in deploy.csv *_local", "cov_ref_dir": str(args.cov_ref_dir),
                "cov_ref_sha256": ref.sha256},
        "config": dataclasses.asdict(cfg),
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": _command(), "environment": _environment(args.data_dir, args.datasets),
    }


def _run(args: argparse.Namespace, patch: e20.TimePatch, writer: e20.InfoWriter | None, ref: CovRef) -> int:
    """Body of the run subcommand: every deployment of the range, the outputs rewritten after each one."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e10.K_U)
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(_snapshot(args, cfg, patch, ref), indent=2, default=str))
    results: list[DeployResult] = []
    failures: list[dict[str, object]] = []
    blk = patch.block if args.rule != "frozen" else None
    for name in args.datasets:
        ds = e10.load_dataset(args.data_dir, name, cfg)
        for scheme in args.schemes:
            for i in range(args.deploy_start, args.deploy_end):
                try:
                    results.append(run_one(ds, scheme, i, cfg, verify=not args.no_verify, rule=args.rule,
                                           block=blk, cov_ref=ref))
                except FAILURES as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "error": repr(exc)})
                write_outputs(args.out_dir, results, failures)
                if writer is not None:
                    writer.write()
        del ds
    logger.info("done: %d deployments, %d failures -> %s", len(results), len(failures), args.out_dir)
    return 1 if failures or not results else 0


def _cmd_run(args: argparse.Namespace) -> int:
    """The run subcommand: splits installed, rule applied, every native thread pool limited to 1 thread."""
    if args.rule == "R" and args.block not in e20.R_BLOCKS:
        raise SystemExit(f"--rule R needs --block in {e20.R_BLOCKS}")
    if args.rule == "frozen" and args.block is not None:
        raise SystemExit("--block is only for --rule R")
    if args.deploy_end <= args.deploy_start:
        raise SystemExit("--deploy-end must exceed --deploy-start")
    try:
        ref = load_cov_ref(args.cov_ref_dir)
    except CovRefError as exc:
        raise SystemExit(f"--cov-ref-dir: {exc}") from exc
    if args.rule == "R":
        e20.check_resume(args.out_dir, args.rule, args.block, args.resume)
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    restore = es.install(args.splits_dir)
    patch = e20.apply_timeorder(args.rule, args.block)
    writer = None
    if args.rule != "frozen":
        full = [sys.executable, "-I", *sys.argv]
        run_info: dict[str, Any] = {"argv": full, "command": _command(), "pid": os.getpid(),
                                    "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                                    "platform": platform.platform(), "python": platform.python_version()}
        writer = e20.InfoWriter(args.out_dir, patch, "e25_krigvar.py", "run", str(args.data_dir), run_info)
    t0 = time.perf_counter()
    status: int | str = "error"
    try:
        with threadpool_limits(limits=1):
            status = _run(args, patch, writer, ref)
    finally:
        if writer is not None:
            writer.runs[-1].update({"sec_wall": round(time.perf_counter() - t0, 3), "status": status,
                                    "finished": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")})
            writer.write()
        patch.restore()
        restore()
    return int(status) if isinstance(status, int) else 1


# ----------------------------------------------------------------------------- check one output directory


def check_dir(out_dir: Path, dataset: str, scheme: str, start: int, end: int, rule: str = "frozen",
              block: int | None = None) -> list[str]:
    """Problems of one output directory (an empty list when it is complete and clean; no value is reported).

    Every deployment of [start, end) has exactly one metrics.csv row (krg, krig_int, abs) and one deploy.csv row,
    sites.csv holds n_unobserved rows per deployment, pred_check is "identical", no negative variance on a valid
    pair, cov_source names a reference file, no failures.csv row; rule R: e20_time.json has the rule and block, every deployment, every order check passed.
    """
    probs: list[str] = []
    want = set(range(start, end))
    files = {f: out_dir / f for f in ("metrics.csv", "sites.csv", "deploy.csv")}
    for f, p in files.items():
        if not p.is_file():
            probs.append(f"{out_dir}: no {f}")
    if (out_dir / "failures.csv").is_file() and len(pd.read_csv(out_dir / "failures.csv")):
        probs.append(f"{out_dir}: failures.csv has rows")
    if probs:
        return probs
    met, sites, dep = (pd.read_csv(p) for p in files.values())
    for name, df in (("metrics.csv", met), ("deploy.csv", dep)):
        sub = df[(df["dataset"].astype(str) == dataset) & (df["scheme"].astype(str) == scheme)]
        got = sub["deploy"].astype(int).tolist()
        if sorted(got) != sorted(want) or len(got) != len(set(got)):
            probs.append(f"{out_dir}: {name} deployments {sorted(got)} != {sorted(want)}")
    if not ((met["predictor"] == PREDICTOR) & (met["method"] == METHOD) & (met["score"] == SCORE)).all():
        probs.append(f"{out_dir}: metrics.csv has rows other than {PREDICTOR} {METHOD} {SCORE}")
    n_sites = sites.groupby("deploy").size()
    for r in dep.itertuples(index=False):
        if int(n_sites.get(int(r.deploy), 0)) != int(r.n_unobserved):
            probs.append(f"{out_dir}: deployment {r.deploy}: sites.csv rows != n_unobserved")
        if str(r.pred_check) != "identical":
            probs.append(f"{out_dir}: deployment {r.deploy}: pred_check {r.pred_check}")
        if int(r.n_var_negative) != 0:
            probs.append(f"{out_dir}: deployment {r.deploy}: {int(r.n_var_negative)} negative variances")
        if str(r.rule) != rule:
            probs.append(f"{out_dir}: deployment {r.deploy}: rule {r.rule} != {rule}")
        src = str(getattr(r, "cov_source", ""))
        if src in ("", "nan", "local"):
            probs.append(f"{out_dir}: deployment {r.deploy}: covariance not from a reference ({src or 'no column'})")
    if rule != "frozen":
        info_path = out_dir / e20.INFO_NAME
        if not info_path.is_file():
            return [*probs, f"{out_dir}: no {e20.INFO_NAME}"]
        info = json.loads(info_path.read_text())
        if info.get("rule") != rule or info.get("block") != block:
            probs.append(f"{out_dir}: {e20.INFO_NAME} rule {info.get('rule')} block {info.get('block')}")
        deps = info.get("deployments", {})
        for i in sorted(want):
            rec = deps.get(f"{dataset}|{scheme}|{i}")
            if rec is None or "times" not in rec:
                probs.append(f"{out_dir}: deployment {i} not recorded in {e20.INFO_NAME}")
            elif not rec.get("order", {}).get("ok", False):
                probs.append(f"{out_dir}: deployment {i}: order check failed")
    return probs


# ----------------------------------------------------------------------------- cross-check with other groups


def _block_dirs(paths: Sequence[Path], marker: str) -> list[Path]:
    """Directories holding the marker file among the paths and their immediate subdirectories."""
    out: list[Path] = []
    for p in paths:
        if (p / marker).is_file():
            out.append(p)
        elif p.is_dir():
            out += sorted(c for c in p.iterdir() if (c / marker).is_file())
    return out


def _read_all(dirs: Sequence[Path], name: str) -> pd.DataFrame:
    """Concatenation of one csv over directories (empty frame without any)."""
    parts = [pd.read_csv(d / name) for d in dirs if (d / name).is_file()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def xcheck(krigvar: Sequence[Path], ref: Sequence[Path], cheap: Sequence[Path] = (), q0_rtol: float = 1e-9,
           mae_atol: float = 1e-12) -> tuple[list[str], bool]:
    """Compare this group's deployments with the GapCal outputs (targets.csv) and optionally the cheap group.

    Per deployment of the krigvar directories: the target set and the valid test pairs of every target against the
    base-krg rows of the reference targets.csv (one value per target over its variants), n_test_t against the
    reference deploy.csv n_test, q0_krg against the reference q0 (relative difference <= q0_rtol; the reference is
    written with 10 significant digits); with cheap: the target set (sites.csv), n_test_pairs, and
    |mae_krg - cheap mae_krg| <= mae_atol. Deployments missing on a side are reported. No coverage or interval value
    is read. Across platforms the variogram fit (scipy least_squares) differs in the 5th-8th significant digit, so
    the run kriges with the covariance recorded in the cheap group (--cov-ref-dir); with the same parameters the
    predictions agree to rounding (MAE within 5e-16 in the first smoke test).

    Returns:
        (lines, ok).
    """
    kd = _block_dirs(krigvar, "deploy.csv")
    k_dep, k_sites = _read_all(kd, "deploy.csv"), _read_all(kd, "sites.csv")
    rd = _block_dirs(ref, "targets.csv")
    r_t, r_dep = _read_all(rd, "targets.csv"), _read_all(rd, "deploy.csv")
    cd = _block_dirs(cheap, "deploy.csv") if cheap else []
    c_dep, c_sites = (_read_all(cd, "deploy.csv"), _read_all(cd, "sites.csv")) if cd else (pd.DataFrame(),
                                                                                           pd.DataFrame())
    lines: list[str] = []
    ok = bool(len(k_dep))
    if len(r_t):
        r_t = r_t[r_t["base"].astype(str) == PREDICTOR]
    worst_q0 = 0.0
    worst_mae = 0.0
    for r in k_dep.sort_values(KEY).itertuples(index=False):
        key = (str(r.dataset), str(r.scheme), int(r.deploy))
        tag = f"{key[0]} {key[1]} #{key[2]}"
        ks = k_sites[(k_sites["dataset"].astype(str) == key[0]) & (k_sites["scheme"].astype(str) == key[1])
                     & (k_sites["deploy"].astype(int) == key[2])].set_index("sensor")
        rt = r_t[(r_t["dataset"].astype(str) == key[0]) & (r_t["scheme"].astype(str) == key[1])
                 & (r_t["deploy"].astype(int) == key[2])] if len(r_t) else pd.DataFrame()
        bits: list[str] = []
        good = True
        if rt.empty:
            bits.append("reference missing")
            good = False
        else:
            per = rt.groupby("sensor").agg(n_pairs=("n_pairs", "nunique"), n=("n_pairs", "first"),
                                           q0n=("q0", "nunique"), q0=("q0", "first"))
            same_t = set(per.index.astype(int)) == set(ks.index.astype(int))
            same_p = same_t and bool((per["n_pairs"] == 1).all()) and bool(
                (per["n"].astype(int) == ks.loc[per.index, "n_pairs"].astype(int)).all())
            rdep = r_dep[(r_dep["dataset"].astype(str) == key[0]) & (r_dep["scheme"].astype(str) == key[1])
                         & (r_dep["deploy"].astype(int) == key[2])]
            same_n = len(rdep) == 1 and int(rdep["n_test"].iloc[0]) == int(r.n_test_t)
            rel = NAN
            if same_t:
                a = ks.loc[per.index, "q0_krg"].to_numpy(dtype=np.float64)
                b = per["q0"].to_numpy(dtype=np.float64)
                both_nan = np.isnan(a) & np.isnan(b)
                d = np.where(both_nan, 0.0, np.abs(a - b) / np.maximum(np.abs(b), 1e-300))
                rel = float(np.max(d)) if d.size else 0.0
                worst_q0 = max(worst_q0, rel) if math.isfinite(rel) else math.inf
            good &= same_t and same_p and same_n and math.isfinite(rel) and rel <= q0_rtol
            bits.append(f"targets {'same' if same_t else 'DIFFER'}, pairs per target {'same' if same_p else 'DIFFER'}"
                        f", n_test {'same' if same_n else 'DIFFER'}, q0 max rel diff {rel:.2e}")
        if cd:
            cdp = c_dep[(c_dep["dataset"].astype(str) == key[0]) & (c_dep["scheme"].astype(str) == key[1])
                        & (c_dep["deploy"].astype(int) == key[2])]
            if len(cdp) != 1:
                bits.append("cheap missing")
                good = False
            else:
                cs = c_sites[(c_sites["dataset"].astype(str) == key[0]) & (c_sites["scheme"].astype(str) == key[1])
                             & (c_sites["deploy"].astype(int) == key[2])]
                same_c = set(cs["sensor"].astype(int)) == set(ks.index.astype(int))
                same_np = int(cdp["n_test_pairs"].iloc[0]) == int(r.n_test_pairs)
                dm = abs(float(cdp["mae_krg"].iloc[0]) - float(r.mae_krg))
                worst_mae = max(worst_mae, dm) if math.isfinite(dm) else math.inf
                good &= same_c and same_np and dm <= mae_atol
                bits.append(f"cheap targets {'same' if same_c else 'DIFFER'}, n_test_pairs "
                            f"{'same' if same_np else 'DIFFER'}, |mae_krg diff| {dm:.2e}")
        ok &= good
        lines.append(f"{tag}: {'; '.join(bits)} -> {'OK' if good else 'FAIL'}")
    lines.append(f"{len(k_dep)} deployments; largest q0 rel diff {worst_q0:.2e}"
                 + (f"; largest |mae_krg diff| {worst_mae:.2e}" if cd else "") + f" -> {'OK' if ok else 'FAIL'}")
    return lines, ok


# ----------------------------------------------------------------------------- job list


def _ones(a: int, b: int) -> tuple[tuple[int, int], ...]:
    """One deployment per block: (a, a + 1), ..., (b - 1, b)."""
    return tuple((i, i + 1) for i in range(a, b))


@dataclass(frozen=True)
class JobSet:
    """Deployments of one data group in the job list (the GapCal runs of the same deployments in brackets).

    Attributes:
        label: Data group under runs/e25_krigvar (y2024, y2022, aurn2024, eea2024, eea2025, dev).
        data_dir: Data directory.
        splits_dir: Splits directory (that of GapCal's run of the same deployments).
        dataset: Dataset name.
        scheme: Hold-out scheme.
        blocks: Deployment ranges [a, b), one job each.
        rule_r: Also run under rule R, blocks 2..6.
        cov_ref: Cheap group directory with the recorded covariance of these deployments (frozen protocol).
        cov_ref_r: The same under rule R, with {b} for the block (empty without rule R).
    """

    label: str
    data_dir: str
    splits_dir: str
    dataset: str
    scheme: str
    blocks: tuple[tuple[int, int], ...]
    rule_r: bool = False
    cov_ref: str = ""
    cov_ref_r: str = ""

    def cov_group(self, rule: str, block: int | None) -> str:
        """The cheap group directory of the rule (and block of rule R)."""
        return self.cov_ref if rule == "frozen" else self.cov_ref_r.format(b=block)


AURN_SYNTH_BLOCKS = ((30, 34), (34, 37), (37, 40))  # the blocks of the ours group (GapCal on synthetic gaps)
_C17 = "runs/e17_conf/{0}/cheap"
_C17R = "runs/e20_time/R_b{{b}}/{0}/cheap"
JOB_SETS: tuple[JobSet, ...] = (
    # first confirmation: administrative gaps (e17fam: runs/e17_conf/<year>/e17fam), synthetic gaps (ours group)
    JobSet("y2024", "data_e17/y2024", "splits/e17_conf_y2024_fam", "aqs_pm25", "cluster", _ones(1000, 1046), True,
           _C17.format("y2024"), _C17R.format("y2024")),
    JobSet("y2024", "data_e17/y2024", "splits/e17_conf_y2024_synth", "aqs_pm25", "cluster", _ones(10, 20),
           cov_ref=_C17.format("y2024")),
    JobSet("y2024", "data_e17/y2024", "splits/e17_conf_y2024_synth", "aqs_pm25", "isolated", _ones(10, 20),
           cov_ref=_C17.format("y2024")),
    JobSet("y2022", "data_e17/y2022", "splits/e17_conf_y2022_fam", "aqs_pm25", "cluster", _ones(1000, 1042), True,
           _C17.format("y2022"), _C17R.format("y2022")),
    JobSet("aurn2024", "data_e17/aurn2024", "splits/e17_conf_aurn2024_fam", "aurn_pm25", "cluster",
           _ones(1000, 1012), True, _C17.format("aurn2024"), _C17R.format("aurn2024")),
    *(JobSet("aurn2024", "data_e17/aurn2024", "splits/e17_conf_aurn2024_synth", "aurn_pm25", s, AURN_SYNTH_BLOCKS,
             cov_ref=_C17.format("aurn2024"))
      for s in ("cluster", "isolated", "random")),
    # EEA (e17fam: runs/e23_eea/<year>/e17fam)
    JobSet("eea2024", "data_e23/eea2024", "splits/e23_eea2024_fam", "aqs_pm25", "cluster", _ones(1000, 1023), True,
           "runs/e23_eea/eea2024/cheap", "runs/e23_eea/R_b{b}/eea2024/cheap"),
    JobSet("eea2025", "data_e23/eea2025", "splits/e23_eea2025_fam", "aqs_pm25", "cluster", _ones(1000, 1023),
           cov_ref="runs/e23_eea/eea2025/cheap"),
    # development data, administrative gaps (e17fam: runs/e17_dev/fam; cheap: runs/e13_admin/cheap, same T)
    JobSet("dev", "data", "splits/admin_fam_20261112", "aqi437", "cluster", _ones(1000, 1040),
           cov_ref="runs/e13_admin/cheap"),
    JobSet("dev", "data", "splits/admin_fam_20261112", "aqs_pm25", "cluster", _ones(1000, 1044),
           cov_ref="runs/e13_admin/cheap"),
    JobSet("dev", "data", "splits/admin_fam_20261112", "aurn_pm25", "cluster", _ones(1000, 1012),
           cov_ref="runs/e13_admin/cheap"),
)
OUT_ROOT = "runs/e25_krigvar"
LOG_PREFIX = "logs/e25_krigvar_"
PY = ".venv/bin/python -I code/e25_krigvar.py"


def _passes() -> list[tuple[str, int | None]]:
    """The frozen protocol, then rule R blocks 2..6."""
    return [("frozen", None)] + [("R", b) for b in e20.R_BLOCKS]


def _ref_block(root: Path, group: str, dataset: str, scheme: str, a: int, b: int,
               cache: dict[str, CovRef | None]) -> str:
    """The cheap block directory holding every deployment of [a, b) of the dataset and scheme, else the group.

    Args:
        root: Project root.
        group: Cheap group directory (relative to root).
        dataset: Dataset name.
        scheme: Hold-out scheme.
        a: First deployment.
        b: End of the range (exclusive).
        cache: Loaded groups by directory (None for a group that cannot be read).

    Returns:
        A path relative to root: the one block directory whose deploy.csv lists all of [a, b), or the group
        directory (its rows are looked up across all blocks; uniqueness is checked by _check_cov_refs).
    """
    if group not in cache:
        try:
            cache[group] = load_cov_ref(root / group)
        except CovRefError:
            cache[group] = None
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("cannot read %s: %s", group, exc)
            cache[group] = None
    ref = cache[group]
    if ref is None:
        return group
    r = ref.rows
    want = set(range(a, b))
    hits = [src for src, g in r[(r["dataset"] == dataset) & (r["scheme"] == scheme)].groupby("source")
            if want <= set(g["deploy"].astype(int))]
    return str(Path(hits[0]).parent) if len(hits) == 1 else group


def job_lines(sets: Sequence[JobSet] = JOB_SETS, root: Path = _ROOT) -> list[str]:
    """Lines "<id>\\t<class>\\t<command>" of the job list: every frozen-protocol block, then rule R blocks 2..6.

    Each run gets --cov-ref-dir: the cheap block directory that lists the job's deployments when exactly one does
    (under root), else the cheap group directory.
    """
    out: list[str] = []
    cache: dict[str, CovRef | None] = {}
    for rule, blk in _passes():
        rdir = "" if rule == "frozen" else f"R_b{blk}/"
        ropt = "" if rule == "frozen" else f" --rule R --block {blk}"
        for js in sets:
            if rule == "R" and not js.rule_r:
                continue
            for a, b in js.blocks:
                stem = f"{js.dataset}_{js.scheme}_{a}_{b}"
                tag = f"{rdir.replace('/', '_')}{js.label}_{stem}"
                out_dir = f"{OUT_ROOT}/{rdir}{js.label}/{GROUP}/{stem}"
                rng = f"--deploy-start {a} --deploy-end {b}"
                cref = _ref_block(root, js.cov_group(rule, blk), js.dataset, js.scheme, a, b, cache)
                cmd = (f"{PY} run{ropt} --splits-dir {js.splits_dir} --data-dir {js.data_dir} --out-dir {out_dir} "
                       f"--log-file {LOG_PREFIX}{tag}.log --datasets {js.dataset} --schemes {js.scheme} {rng} "
                       f"--cov-ref-dir {cref} "
                       f"${{POOL_RESUME:-}} && {PY} check --out-dir {out_dir} --dataset {js.dataset} "
                       f"--scheme {js.scheme} {rng}{ropt}")
                out.append(f"e25_{tag}\te25_{js.label}_{js.dataset}\t{cmd}")
    return out


def _shortest_repr(s: str) -> bool:
    """True when the string is the shortest repr of a float (a number written with all the digits it needs)."""
    try:
        return repr(float(s)) == s
    except ValueError:
        return False


def _check_cov_refs(root: Path, sets: Sequence[JobSet] = JOB_SETS) -> list[str]:
    """Problems of the reference covariances: for every rule, job set and deployment, exactly one row in the whole
    cheap group with finite positive values; every value written as the shortest repr of its float (so float()
    recovers the value the cheap run used)."""
    probs: list[str] = []
    seen: dict[str, CovRef] = {}
    for rule, blk in _passes():
        for js in sets:
            if rule == "R" and not js.rule_r:
                continue
            group = js.cov_group(rule, blk)
            if not group:
                probs.append(f"{js.label} {js.dataset} {js.scheme} {rule} {blk}: no cheap group")
                continue
            if group not in seen:
                try:
                    seen[group] = load_cov_ref(root / group)
                except CovRefError as exc:
                    probs.append(str(exc))
                    continue
            ref = seen[group]
            for a, b in js.blocks:
                for i in range(a, b):
                    try:
                        ref.lookup(js.dataset, js.scheme, i)
                    except CovRefError as exc:
                        probs.append(str(exc))
    for group, ref in seen.items():
        for c in COV_COLS:
            s = ref.rows[c].astype(str).str.strip()
            bad = [v for v in s if v and not _shortest_repr(v)]
            if bad:
                probs.append(f"{group}: {len(bad)} {c} values not written as the shortest repr (e.g. {bad[0]!r})")
    return probs


def _check_sets(root: Path, sets: Sequence[JobSet] = JOB_SETS) -> list[str]:
    """Problems of the job sets against the files: data and splits present; the administrative blocks cover
    admin_units.csv of the splits directory exactly; every deployment has one usable reference covariance."""
    probs: list[str] = _check_cov_refs(root, sets)
    for js in sets:
        data = root / js.data_dir / "clean" / f"{js.dataset}.npz"
        if not data.is_file():
            probs.append(f"missing {data}")
        sp = root / js.splits_dir
        if not any(sp.glob(f"splits_{js.dataset}_{js.scheme}_*.npz")):
            probs.append(f"no splits of {js.dataset} {js.scheme} in {sp}")
        units = sp / "admin_units.csv"
        if units.is_file():
            u = pd.read_csv(units)
            want = set(u.loc[u["dataset"].astype(str) == js.dataset, "deploy"].astype(int))
            have = {i for a, b in js.blocks for i in range(a, b)}
            if want != have:
                probs.append(f"{js.label} {js.dataset}: blocks {len(have)} deployments != admin_units.csv {len(want)}")
    return probs


# ----------------------------------------------------------------------------- CLI


def _cmd_check(args: argparse.Namespace) -> int:
    """The check subcommand: prints OK or the problems; exit 0 / 1."""
    probs = check_dir(args.out_dir, args.dataset, args.scheme, args.deploy_start, args.deploy_end, args.rule,
                      args.block)
    sys.stdout.write("".join(f"{p}\n" for p in probs) if probs else f"OK {args.out_dir}\n")
    return 1 if probs else 0


def _cmd_xcheck(args: argparse.Namespace) -> int:
    """The xcheck subcommand: one line per deployment and a summary; exit 0 / 1."""
    lines, ok = xcheck(args.krigvar, args.ref, args.cheap or (), args.q0_rtol, args.mae_atol)
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if args.out is not None:
        with args.out.open("a") as fh:
            fh.write(text)
    return 0 if ok else 1


def _cmd_jobs(args: argparse.Namespace) -> int:
    """The jobs subcommand: check the sets against the files, then write the job list (refuses to overwrite)."""
    probs = _check_sets(_ROOT)
    if probs:
        sys.stdout.write("".join(f"{p}\n" for p in probs))
        return 1
    lines = job_lines()
    with args.out.open("w" if args.force else "x") as fh:
        fh.write("\n".join(lines) + "\n")
    sys.stdout.write(f"{len(lines)} jobs -> {args.out}\n")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="the kriging variance interval on the stored splits")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--splits-dir", type=Path, required=True, help="directory of e12_splits.py dump files")
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", required=True, choices=list(e10.DATASETS))
    run.add_argument("--schemes", nargs="+", required=True, choices=list(e10.SCHEMES))
    run.add_argument("--deploy-start", type=int, required=True)
    run.add_argument("--deploy-end", type=int, required=True, help="exclusive")
    run.add_argument("--rule", choices=list(RULES), default="frozen", help="frozen times, or rule R of E20")
    run.add_argument("--block", type=int, default=None, help="rule R: test block 2..6")
    run.add_argument("--no-verify", action="store_true",
                     help="skip the value-by-value check of the predictions against e7_common._krige_static")
    run.add_argument("--cov-ref-dir", type=Path, required=True,
                     help="cheap block directory (or its group directory) whose deploy.csv gives the covariance")
    run.add_argument("--resume", action="store_true", help="allow an existing --out-dir (everything is recomputed)")
    run.set_defaults(func=_cmd_run)
    chk = sub.add_parser("check", help="completeness of one output directory")
    chk.add_argument("--out-dir", type=Path, required=True)
    chk.add_argument("--dataset", required=True)
    chk.add_argument("--scheme", required=True)
    chk.add_argument("--deploy-start", type=int, required=True)
    chk.add_argument("--deploy-end", type=int, required=True)
    chk.add_argument("--rule", choices=list(RULES), default="frozen")
    chk.add_argument("--block", type=int, default=None)
    chk.set_defaults(func=_cmd_check)
    xc = sub.add_parser("xcheck", help="targets, pairs, q0 (and cheap MAE) against GapCal's outputs")
    xc.add_argument("--krigvar", type=Path, nargs="+", required=True, help="krigvar block directories or parents")
    xc.add_argument("--ref", type=Path, nargs="+", required=True, help="e17fam / ours block directories or parents")
    xc.add_argument("--cheap", type=Path, nargs="+", default=None, help="cheap block directories or parents")
    xc.add_argument("--q0-rtol", type=float, default=1e-9, help="largest relative q0 difference (default 1e-9)")
    xc.add_argument("--mae-atol", "--mae-tol", dest="mae_atol", type=float, default=1e-12,
                    help="largest |mae_krg difference| against the cheap group (default 1e-12)")
    xc.add_argument("--out", type=Path, default=None, help="append the lines to this file")
    xc.set_defaults(func=_cmd_xcheck)
    jb = sub.add_parser("jobs", help="write the job list for cloud/run_pool_mem.py")
    jb.add_argument("--out", type=Path, default=Path("cloud_status/jobs_e25_krigvar.txt"))
    jb.add_argument("--force", action="store_true", help="overwrite an existing list")
    jb.set_defaults(func=_cmd_jobs)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the subcommand.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status.
    """
    args = _parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
