"""E35: HCP-R with scores scaled by the ordinary-kriging standard error (plan/E35_hcp_scaled_design.md), a driver.

No existing file is changed. Kriging predictor (KRG) only: sigma_OK is defined for it alone (design section 1).

Pseudo-deployments, scores and calibration times are those of HCP-R (the hcp_jk row of code/e17_dev.py, group
e17fam): the pool Gamma of the stored splits (e12_splits.install(--splits-dir); for the fam pools every other region
hidden once as a whole, mask M_k), pseudo-unit u = (a, O minus M_k) for a in M_k (e7_common.unit_index order), H_cal =
the calibration columns outside e7_assumptions.half_columns (as e11_dev.run_deployment), and the score s_t(u) = the
float32 KRG absolute residual |y_t(a) - f_t(a | O minus M_k)| that e7_common.unit_residuals writes (prepare_deployment
keeps it as kept.scores["krg"]; e17_dev reads s[:, H_cal] as float64). Here unit_kriging computes the same residual
with e25_krigvar.krige_static_var, which solves the same bordered systems (same 60-nearest neighbour lists per mask,
same k_krig = 30 valid neighbours, same extended covariance table e7_common._krige_table with its jitter, same batches
of np.linalg.solve) and also returns sigma2_OK = (sigma2 + tau2) - w'c - mu, the nugget included (code/e25_krigvar.py
docstring). sigma_OK = sqrt(sigma2_OK). The prediction of a (unit, time) depends only on its own system, so it does not
depend on which other targets share a call. With --verify (default on) the run recomputes every pseudo-unit score with
e7_common.unit_residuals and every target prediction with e7_common.predict_static and stops unless they are equal
value by value (deploy.csv pred_check_units, pred_check_targets).

Scaled score (design section 1): s~_t(u) = s_t(u) / sigma_OK,t(u) on H_cal (float64). Two variants, base krg:
  hcp_ks (V1, "HCP-R (scaled)"): q = e17_dev.mask_weighted_q(s~[:, H_cal], mask_u, K): every mask with a valid score
      weight 1/(K + 1), +inf 1/(K + 1) (HCP-R's weights).
  reg_ks (V2, "regions, kriging SE"): q = e12_ours.global_q(s~[:, H_cal]): every pseudo-unit 1/(N_u + 1) (GapCal's).
  Half-width at target v and test time t: q * sigma_OK,t(v | O). Nothing is fitted, no floor (sigma2_OK >= tau2 > 0 in
  exact arithmetic; a non-positive variance on a valid pair stops the deployment), the covariance model is not tuned.
Per-target rows are e11_dev.evaluate of the half-widths on the valid test pairs (cov, width, is, n_pairs, kappa) with
q0, log_d1, n_dom, flag as e17_dev writes them (targets.csv layout e11_dev.TARGET_COLUMNS, %.10g), so e10.load_runs,
e17_conf_report.load_group and e23_conf_report read the group like e17fam (group e35).

Covariance parameters: --cov-ref-dir, the cheap group of the same data, protocol and rule (the mechanism of
e25_krigvar: its CovRef / load_cov_ref, values parsed exactly from the written strings): the predictor is then the one
the e17fam outputs were computed with on the rented machine. --cov-local instead fits the local semivariogram as
e7_assumptions.prepare_deployment does; it is meant only for EEA 2025 under rule R (E31: its e17fam outputs in
runs/e31_eea2025_R were computed on this Mac with the local fit, and no cheap group exists there). Either way the
pipeline self-check below shows whether the scores are those of e17fam.

Pipeline self-check (design section 3.3), written to selfcheck.csv and deploy.csv: the V1 code path with sigma_OK := 1
(variant hcp_jk, q_selfcheck_hcp_jk_krg) and the unit-weighted quantile of the raw scores on all calibration times
(variant gamma_global, as e11_dev.run_deployment). xcheck compares them with e17fam's hcp_jk and gamma_global rows.

Outputs (in --out-dir): targets.csv (hcp_ks, reg_ks), selfcheck.csv (hcp_jk, gamma_global recomputed; same layout),
e25check.csv (per target: n_pairs, q0_krg and the coverage cov_krig_int of f +- z sigma_OK, the E25 interval, computed
as e25_krigvar.run_one does, for the comparison of the target sigma_OK with E25), deploy.csv (counts, covariance and
its source, the quantiles, variance checks and E25 comparison values, no timing column), failures.csv, timing.md,
config.json, e20_time.json (rule R, written with e20_timeorder.InfoWriter). The log prints no coverage or interval
score.

Subcommands:
  run     the deployments [--deploy-start, --deploy-end) of the datasets and schemes; exit 1 if one failed.
  check   one output directory: complete, no failure, pred checks identical, no non-positive variance, covariance from
          a reference (or local where allowed), rule R recorded with every order check passed. Prints no value.
  xcheck  against e17fam (deploy counts, n_masks, valid masks, target set, valid pairs per target, q0, log_d1, n_dom,
          flag, splits and data sha256, and the self-check rows: q exactly, cov and width exactly, is and kappa within
          --tol) and optionally against E25 (covariance, n_test, valid pairs, mae_krg, variance summaries, hw_median,
          q0 and the per-target coverage of the E25 interval). Prints counts and largest differences only.
  jobs    write the job list (cloud_status/jobs_e35.txt; refuses to overwrite).

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e35_hcp_scaled.py run --splits-dir splits/e17_conf_aurn2024_fam \
    --data-dir data_e17/aurn2024 --out-dir runs/_e35_try_$STAMP/aurn_pm25_cluster_1000_1001 \
    --log-file runs/_e35_try_$STAMP/run.log --datasets aurn_pm25 --schemes cluster --deploy-start 1000 \
    --deploy-end 1001 --cov-ref-dir runs/e17_conf/aurn2024/cheap [--rule R --block 2]
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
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
from threadpoolctl import threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_assumptions as ea
import e7_common as ec
import e7_ours as eo
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e12_splits as es
import e17_dev as ed
import e20_timeorder as e20
import e25_krigvar as kv
import uk_e7
from uk_core import neighbour_table
from uk_gate1 import Dataset

__all__ = ["ALPHA", "BASE", "GROUP", "JOB_SETS", "SELF_VARIANTS", "VARIANTS", "DeployResult", "JobSet",
           "TargetKriging", "UnitKriging", "check_dir", "h_cal_columns", "job_lines", "main", "run_one",
           "scaled_halfwidths", "scaled_scores", "sigma_of", "target_kriging", "unit_kriging", "write_outputs",
           "xcheck"]

logger = logging.getLogger(__name__)

ALPHA = e11.ALPHA
BASE = "krg"
GROUP = "e35"
V1, V2 = "hcp_ks", "reg_ks"
VARIANTS: tuple[str, ...] = (V1, V2)
WEIGHTS = {V1: "mask", V2: "unit"}
SELF_VARIANTS: tuple[str, ...] = ("hcp_jk", "gamma_global")  # recomputed e17fam rows of the self-check
RULES = ("frozen", "R")
KEY = ["dataset", "scheme", "deploy"]
COV_LOCAL = "local"
DESIGN = "plan/E35_hcp_scaled_design.md"
ENV_THREADS = kv.ENV_THREADS
CODE_FILES = ("e35_hcp_scaled.py", "e25_krigvar.py", "e17_dev.py", "e12_ours.py", "e11_dev.py", "e10_local.py",
              "e7_common.py", "e7_assumptions.py", "e7_ours.py", "uk_core.py", "uk_gate1.py", "uk_e7.py",
              "e12_splits.py", "e20_timeorder.py")
FAILURES = (*ea.FAILURES, kv.CovRefError)
NAN = float("nan")
FLOAT_FORMAT = "%.10g"  # targets.csv / selfcheck.csv as e10.write_outputs writes them (e17fam)


# ----------------------------------------------------------------------------- kriging of pseudo-units and targets


@dataclass(frozen=True)
class UnitKriging:
    """KRG of every pseudo-unit of Gamma at a set of times.

    Attributes:
        scores: (N_u, n_times) float32 |y - f| where the pair is valid (the KRG residual of e7_common.unit_residuals),
            NaN elsewhere; rows in e7_common.unit_index order.
        var: (N_u, n_times) float64 sigma2_OK on the valid pairs, NaN elsewhere.
        n_systems: Kriging systems solved.
    """

    scores: np.ndarray
    var: np.ndarray
    n_systems: int


def unit_kriging(ds: Dataset, obs: np.ndarray, masks: ec.GammaMasks, ts: np.ndarray, kt: Any, cfg: ec.E7Config
                 ) -> UnitKriging:
    """Scores and kriging variances of every pseudo-unit (a, O minus M_k), mask by mask.

    The context, neighbour table, validity rule and float32 cast are those of e7_common.unit_residuals (via
    _predict_static: keep = some of the k_search nearest context sensors has a reading, and a reading of a); the
    prediction and the variance come from e25_krigvar.krige_static_var (the predictions of e7_common._krige_static).

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        masks: Gamma (e7_common.gamma_masks; the stored pool after e12_splits.install).
        ts: Times (the calibration times).
        kt: Extended covariance table (e7_common._krige_table).
        cfg: E7 settings.

    Returns:
        UnitKriging.
    """
    sensor_u, mask_u = ec.unit_index(masks)
    n_u, nt = sensor_u.size, ts.size
    scores = np.full((n_u, nt), np.nan, dtype=np.float32)
    var = np.full((n_u, nt), np.nan)
    n_sys = 0
    y_all, valid_all = ds.values[ts], ds.valid[ts]
    for k in range(len(masks)):
        rows = np.flatnonzero(mask_u == k)
        if rows.size == 0:
            continue
        targets = sensor_u[rows]
        context = np.setdiff1d(obs, masks.masks[k], assume_unique=True)
        tab = neighbour_table(ds.dist, targets, context, cfg.k_krig_search)
        pred, _ok, v, m = kv.krige_static_var(ds, ts, tab, kt, cfg)
        keep = kv.context_ok(ds, ts, targets, context, cfg) & valid_all[:, targets]
        scores[rows] = np.where(keep, np.abs(y_all[:, targets] - pred), np.nan).T
        var[rows] = np.where(keep, v, np.nan).T
        n_sys += m
    return UnitKriging(scores=scores, var=var, n_systems=n_sys)


@dataclass(frozen=True)
class TargetKriging:
    """KRG of the targets T from O at the test times.

    Attributes:
        pred: (n_test, n_t) predictions.
        keep: (n_test, n_t) valid test pairs (e7_assumptions.prepare_deployment: ok & reading present).
        abs_err: (n_test, n_t) |y - f| on keep, NaN elsewhere (prepare_deployment's debug.abs_err).
        var: (n_test, n_t) sigma2_OK on keep, NaN elsewhere.
        n_systems: Kriging systems solved.
    """

    pred: np.ndarray
    keep: np.ndarray
    abs_err: np.ndarray
    var: np.ndarray
    n_systems: int


def target_kriging(ds: Dataset, unobs: np.ndarray, obs: np.ndarray, ts: np.ndarray, kt: Any, cfg: ec.E7Config
                   ) -> TargetKriging:
    """Predictions, valid pairs, errors and kriging variances of the targets (the path of e25_krigvar.run_one).

    Args:
        ds: Dataset.
        unobs: Targets T.
        obs: Observed sensors O.
        ts: Test times.
        kt: Extended covariance table.
        cfg: E7 settings.

    Returns:
        TargetKriging.
    """
    tab = neighbour_table(ds.dist, unobs, obs, cfg.k_krig_search)
    pred, _ok, v, m = kv.krige_static_var(ds, ts, tab, kt, cfg)
    keep = kv.context_ok(ds, ts, unobs, obs, cfg) & ds.valid[ts][:, unobs]
    abs_err = np.where(keep, np.abs(ds.values[ts][:, unobs] - pred), np.nan)
    return TargetKriging(pred=pred, keep=keep, abs_err=abs_err, var=np.where(keep, v, np.nan), n_systems=m)


def sigma_of(var: np.ndarray, what: str) -> np.ndarray:
    """sigma_OK = sqrt(sigma2_OK) (NaN stays NaN).

    Raises:
        RuntimeError: If a variance is not positive (sigma2_OK >= tau2 > 0 in exact arithmetic; no floor is applied).
    """
    v = np.asarray(var, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        n_bad = int(np.count_nonzero(v <= 0.0))
    if n_bad:
        raise RuntimeError(f"{what}: {n_bad} valid pairs with a non-positive kriging variance")
    return np.sqrt(v)


def h_cal_columns(n_cal: int, parts: tuple[object, ...]) -> tuple[np.ndarray, np.ndarray]:
    """(h_fit, h_cal) of e11_dev.run_deployment: the fixed random half and its complement (column positions)."""
    h_fit = ea.half_columns(n_cal, parts)
    return h_fit, np.setdiff1d(np.arange(n_cal), h_fit, assume_unique=True)


def scaled_scores(s_half: np.ndarray, sigma_half: np.ndarray) -> np.ndarray:
    """s / sigma_OK (float64) on the calibration half; NaN where the score is NaN.

    Args:
        s_half: (N_u, n) float32 or float64 scores, NaN invalid.
        sigma_half: (N_u, n) sigma_OK of the same pairs.

    Returns:
        (N_u, n) float64 scaled scores.

    Raises:
        RuntimeError: If a valid score has no finite positive sigma_OK, or the shapes differ.
    """
    s = np.asarray(s_half).astype(np.float64)
    sig = np.asarray(sigma_half, dtype=np.float64)
    if s.shape != sig.shape:
        raise RuntimeError(f"scores {s.shape} and sigma {sig.shape} differ in shape")
    fin = ~np.isnan(s)
    bad = fin & ~(np.isfinite(sig) & (sig > 0.0))
    if bad.any():
        raise RuntimeError(f"{int(bad.sum())} valid scores without a finite positive sigma_OK")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(fin, s / np.where(fin, sig, 1.0), np.nan)


def scaled_halfwidths(st_half: np.ndarray, sigma_t: np.ndarray, weights: str, mask_u: np.ndarray, n_masks: int,
                      alpha: float = ALPHA) -> tuple[float, np.ndarray]:
    """Quantile of the scaled scores and the half-widths q * sigma_OK at the targets.

    Args:
        st_half: (N_u, n) scaled scores on H_cal (NaN invalid).
        sigma_t: (n_test, n_t) sigma_OK at the targets (NaN outside the valid pairs).
        weights: "mask" (e17_dev.mask_weighted_q, HCP-R) or "unit" (e12_ours.global_q, GapCal).
        mask_u: (N_u,) mask of every pseudo-unit.
        n_masks: Masks of Gamma.
        alpha: Miscoverage level.

    Returns:
        (q, w): the quantile (inf if the weights cannot reach 1 - alpha) and the (n_test, n_t) half-widths.

    Raises:
        ValueError: For unknown weights.
    """
    if weights == "mask":
        q = ed.mask_weighted_q(st_half, mask_u, n_masks, alpha)
    elif weights == "unit":
        q = e12o.global_q(st_half, alpha)
    else:
        raise ValueError(f"weights must be mask or unit, got {weights!r}")
    return q, q * np.asarray(sigma_t, dtype=np.float64)


# ----------------------------------------------------------------------------- one deployment


@dataclass(frozen=True)
class DeployResult:
    """Outputs of one deployment.

    Attributes:
        targets: targets.csv rows (VARIANTS, base krg).
        selfcheck: selfcheck.csv rows (SELF_VARIANTS recomputed, same layout).
        e25check: e25check.csv rows (per target: n_pairs, q0_krg, cov_krig_int).
        deploy: deploy.csv row.
        seconds: Stage seconds (timing.md only).
    """

    targets: pd.DataFrame
    selfcheck: pd.DataFrame
    e25check: pd.DataFrame
    deploy: dict[str, object]
    seconds: dict[str, float] = field(default_factory=dict)


def _rows(key: tuple[str, str, int], unobs: np.ndarray, variant: str, abs_err: np.ndarray, keep: np.ndarray,
          w: np.ndarray, q0: np.ndarray, log_d1: np.ndarray, n_dom: np.ndarray, flag: np.ndarray) -> pd.DataFrame:
    """targets.csv rows of one variant (e11_dev.evaluate; columns of e17_dev.run_one, mu and m NaN)."""
    cov, width, isc, n_pairs, kappa = e11.evaluate(abs_err, keep, w, ALPHA)
    nt = unobs.size
    return pd.DataFrame({
        "dataset": key[0], "scheme": key[1], "deploy": key[2], "sensor": unobs, "base": BASE, "variant": variant,
        "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": q0, "kappa": kappa, "mu": np.full(nt, NAN),
        "log_d1": log_d1, "n_dom": n_dom, "flag": flag, "m": np.full(nt, NAN),
    })[list(e11.TARGET_COLUMNS)]


def _verify(ds: Dataset, obs: np.ndarray, unobs: np.ndarray, masks: ec.GammaMasks, ts_cal: np.ndarray,
            ts_test: np.ndarray, cfg: ec.E7Config, cov: ec.CovParams, uk: UnitKriging, tk: TargetKriging,
            tag: str) -> None:
    """Recompute the scores with e7_common.unit_residuals and the target errors with e7_common.predict_static.

    Raises:
        RuntimeError: Unless both equal this driver's arrays value by value (NaN at the same places).
    """
    beta0 = np.zeros(cfg.k + 1)  # LR coefficients do not enter KRG
    n_u = uk.scores.shape[0]
    ref = ec.unit_residuals(ds, obs, masks, np.arange(n_u), ts_cal, cfg, beta0, cov, eps=1.0).scores(BASE, "abs")
    if ref.dtype != uk.scores.dtype or not np.array_equal(ref, uk.scores, equal_nan=True):
        n_diff = int(np.count_nonzero(~((ref == uk.scores) | (np.isnan(ref) & np.isnan(uk.scores)))))
        raise RuntimeError(f"{tag}: {n_diff} pseudo-unit scores differ from e7_common.unit_residuals")
    sp = ec.predict_static(ds, unobs, obs, ts_test, cfg, beta0, cov, eps=1.0)
    keep = sp.ok & ds.valid[ts_test][:, unobs]
    err = np.where(keep, np.abs(ds.values[ts_test][:, unobs] - sp.preds[BASE]), np.nan)
    if not np.array_equal(keep, tk.keep) or not np.array_equal(err, tk.abs_err, equal_nan=True):
        raise RuntimeError(f"{tag}: target pairs or errors differ from e7_common.predict_static")


def run_one(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, *, cov_ref: kv.CovRef | None, verify: bool = True,
            rule: str = "frozen", block: int | None = None) -> DeployResult:
    """hcp_ks and reg_ks on one deployment, with the self-check rows and the E25 comparison values.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings (E7Config with k_u = 100, as e17_dev).
        cov_ref: Recorded covariance parameters (cheap group); None fits the local semivariogram as
            e7_assumptions.prepare_deployment does (--cov-local).
        verify: Recompute the scores and target errors along the existing path and require equality.
        rule: Time rule in force (recorded only; the times come from e7_common.times).
        block: Block of rule R (recorded only).

    Returns:
        DeployResult.

    Raises:
        CovRefError: cov_ref has no usable row for the deployment.
        RuntimeError: Pred check failed, the masks do not give the pseudo-units, or a variance is not positive.
        ValueError: From the variogram fit (local) or the stored splits.
    """
    sec: dict[str, float] = {}
    t_all = time.perf_counter()
    key = (ds.name, scheme, int(i))
    tag = f"{ds.name} {scheme} #{i}"
    unobs, obs, _frac, _kc = ec.deployment(ds, scheme, i, cfg)
    ts_train, ts_cal, _ts_val, ts_test = ec.times(ds, obs, scheme, i, cfg)
    if cov_ref is not None:
        cov, cov_source = cov_ref.lookup(ds.name, scheme, i)
    else:
        cov = ec.fit_semivariogram(ec.empirical_variogram(ds, obs, ts_train, cfg, "local"), ds.name)
        cov_source = COV_LOCAL
    sec["cov"] = time.perf_counter() - t_all

    t0 = time.perf_counter()
    masks = ec.gamma_masks(ds, obs, cfg, key)
    sensor_u, mask_u = ec.unit_index(masks)
    units = ec.pseudo_units(ds, obs, masks, cfg)
    if not np.array_equal(units.sensor, sensor_u):
        raise RuntimeError(f"{tag}: pseudo_units and unit_index disagree")
    tg = ec.target_geometry(ds, obs, unobs, cfg)
    n_dom = uk_e7.dominance_count(tg.phi_sph, units.phi_sph, units.sensor)
    flag = n_dom < cfg.m_min
    log_d1 = tg.phi_sph[:, 0]
    sec["geometry"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    kt = ec._krige_table(ds, cov, cfg)
    uk = unit_kriging(ds, obs, masks, ts_cal, kt, cfg)
    sec["units"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    tk = target_kriging(ds, unobs, obs, ts_test, kt, cfg)
    sec["targets"] = time.perf_counter() - t0
    check = "skipped"
    if verify:
        t0 = time.perf_counter()
        _verify(ds, obs, unobs, masks, ts_cal, ts_test, cfg, cov, uk, tk, tag)
        check = "identical"
        sec["verify"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    n_cal = int(ts_cal.size)
    h_fit, h_cal = h_cal_columns(n_cal, key)
    s_half = uk.scores[:, h_cal].astype(np.float64)
    sig_u = sigma_of(uk.var, f"{tag} pseudo-units")
    sig_t = sigma_of(tk.var, f"{tag} targets")
    st_half = scaled_scores(s_half, sig_u[:, h_cal])
    q0 = np.asarray(eo.needed_halfwidth(tk.abs_err.T, ALPHA), dtype=np.float64)
    args = (tk.abs_err, tk.keep)
    geo = (q0, log_d1, n_dom, flag)
    frames: list[pd.DataFrame] = []
    qs: dict[str, float] = {}
    for var in VARIANTS:
        qs[var], w = scaled_halfwidths(st_half, sig_t, WEIGHTS[var], mask_u, len(masks))
        frames.append(_rows(key, unobs, var, *args, w, *geo))
    # self-check: the V1 path with sigma_OK := 1 (hcp_jk), and gamma_global of e11_dev.run_deployment
    q_jk, w_jk = scaled_halfwidths(scaled_scores(s_half, np.ones_like(s_half)), np.ones_like(tk.var), "mask",
                                   mask_u, len(masks))
    q_gg = float(eo.ours_m_batch(uk.scores, np.arange(uk.scores.shape[0])[None, :], ALPHA)[0])
    selfcheck = pd.concat([_rows(key, unobs, "hcp_jk", *args, w_jk, *geo),
                           _rows(key, unobs, "gamma_global", *args, np.full(unobs.size, q_gg), *geo)],
                          ignore_index=True)

    # the E25 interval on the same predictions and variances (e25_krigvar.run_one), for the comparison with E25
    half_e25, n_neg = kv.halfwidths(tk.var)
    abs_raw = np.abs(ds.values[ts_test][:, unobs] - tk.pred)
    _met, loc_cov = uk_e7.evaluate(abs_raw, tk.keep, half_e25, ALPHA, np.zeros(unobs.size, dtype=bool))
    e25check = pd.DataFrame({"dataset": key[0], "scheme": key[1], "deploy": key[2], "sensor": unobs,
                             "n_pairs": tk.keep.sum(axis=0), "q0_krg": q0, "cov_krig_int": loc_cov})
    sec["variants"] = time.perf_counter() - t0
    sec["total"] = time.perf_counter() - t_all

    keep_any = bool(tk.keep.any())
    v_keep = tk.var[tk.keep]
    u_fin = uk.var[~np.isnan(uk.var)]
    deploy: dict[str, object] = {
        "dataset": key[0], "scheme": key[1], "deploy": key[2], "n_sensors": int(ds.values.shape[1]),
        "n_unobserved": int(unobs.size), "n_observed": int(obs.size), "n_units": int(sensor_u.size),
        "n_cal": n_cal, "n_fit": int(h_fit.size), "n_cal_half": int(h_cal.size), "n_test": int(ts_test.size),
        "n_masks": len(masks), "n_pseudo_units": int(sensor_u.size),
        "n_masks_valid_krg": int(np.unique(mask_u[~np.isnan(s_half).all(axis=1)]).size),
        "n_scores_half_valid": int(np.count_nonzero(~np.isnan(s_half))),
        "sigma2": cov.sigma2, "phi_km": cov.phi_km, "tau2": cov.tau2, "cov_source": cov_source,
        f"q_{V1}_{BASE}": qs[V1], f"q_{V2}_{BASE}": qs[V2], f"q_selfcheck_hcp_jk_{BASE}": q_jk,
        f"q_selfcheck_gamma_global_{BASE}": q_gg,
        "n_krig_systems_units": uk.n_systems, "n_krig_systems_targets": tk.n_systems,
        "var_min_units": float(u_fin.min()) if u_fin.size else NAN, "n_var_negative": n_neg,
        "var_min_valid": float(v_keep.min()) if v_keep.size else NAN,
        "var_median_valid": float(np.median(v_keep)) if v_keep.size else NAN,
        "hw_median": float(np.median(half_e25[tk.keep])) if keep_any else NAN,
        "mae_krg": float(abs_raw[tk.keep].mean()) if keep_any else NAN, "n_test_pairs": int(tk.keep.sum()),
        "z": kv.Z, "pred_check_units": check, "pred_check_targets": check, "rule": rule,
        "block": block if block is not None else "",
    }
    logger.info("%s |T|=%d |O|=%d masks %d pseudo-units %d cal %d (half %d) test %d valid pairs %d systems %d+%d "
                "pred %s cov %s | %.1fs (cov %.1f, geometry %.1f, units %.1f, targets %.1f, verify %.1f, rest %.1f)",
                tag, unobs.size, obs.size, len(masks), sensor_u.size, n_cal, h_cal.size, ts_test.size,
                int(tk.keep.sum()), uk.n_systems, tk.n_systems, check, cov_source, sec["total"], sec["cov"],
                sec["geometry"], sec["units"], sec["targets"], sec.get("verify", 0.0), sec["variants"])
    return DeployResult(targets=pd.concat(frames, ignore_index=True), selfcheck=selfcheck, e25check=e25check,
                        deploy=deploy, seconds=sec)


# ----------------------------------------------------------------------------- outputs


STAGES = ("cov", "geometry", "units", "targets", "verify", "variants", "total")


def _write_csv(df: pd.DataFrame, path: Path, float_format: str | None = None) -> None:
    """Write df without index to path.tmp, then rename it (an interrupted write leaves the old file)."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, float_format=float_format)
    os.replace(tmp, path)


def write_outputs(out_dir: Path, results: Sequence[DeployResult], failures: Sequence[dict[str, object]]) -> None:
    """Write failures.csv, targets.csv, selfcheck.csv (%.10g, as e17fam), e25check.csv, timing.md and, last,
    deploy.csv (full precision; it marks what is done).

    Args:
        out_dir: Output directory.
        results: Results of the deployments done.
        failures: One dict per failed deployment (dataset, scheme, deploy, error).
    """
    _write_csv(pd.DataFrame(list(failures), columns=[*KEY, "error"]), out_dir / "failures.csv")
    if not results:
        return
    _write_csv(pd.concat([r.targets for r in results], ignore_index=True), out_dir / "targets.csv", FLOAT_FORMAT)
    _write_csv(pd.concat([r.selfcheck for r in results], ignore_index=True), out_dir / "selfcheck.csv", FLOAT_FORMAT)
    _write_csv(pd.concat([r.e25check for r in results], ignore_index=True), out_dir / "e25check.csv")
    lines = ["| dataset | scheme | deploy | " + " | ".join(f"sec_{k}" for k in STAGES) + " |",
             "|---|---|---|" + "---|" * len(STAGES)]
    for r in results:
        d = r.deploy
        lines.append(f"| {d['dataset']} | {d['scheme']} | {d['deploy']} | "
                     + " | ".join(f"{r.seconds.get(k, 0.0):.2f}" for k in STAGES) + " |")
    (out_dir / "timing.md").write_text("\n".join(lines) + "\n")
    _write_csv(pd.DataFrame([r.deploy for r in results]), out_dir / "deploy.csv")


def _command() -> str:
    """The command line of this process with the thread variables."""
    env = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    return f"{env} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)


def _snapshot(args: argparse.Namespace, cfg: ec.E7Config, patch: e20.TimePatch, ref: kv.CovRef | None
              ) -> dict[str, object]:
    """config.json: design, method, settings, rule, covariance source, splits and data sha256, command, environment."""
    split_files = sorted(p for name in args.datasets for p in Path(args.splits_dir).glob(f"splits_{name}_*.npz"))
    env = kv._environment(args.data_dir, args.datasets)
    env["code_sha256"] = {f: kv._sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()}
    return {
        "e35": {"design": DESIGN, "group": GROUP, "base": BASE, "alpha": ALPHA, "variants": list(VARIANTS),
                "weights": {V1: "e17_dev.mask_weighted_q (each mask 1/(K+1), +inf 1/(K+1))",
                            V2: "e12_ours.global_q (each pseudo-unit 1/(N_u+1))"},
                "score": "s / sigma_OK on H_cal; s the float32 KRG residual of e7_common.unit_residuals",
                "sigma_ok": "sqrt((sigma2 + tau2) - w'c - mu), e25_krigvar.krige_static_var",
                "interval": "f +- q sigma_OK at the target and test time", "fit": "none", "floor": "none",
                "self_check": {"hcp_jk": "V1 path with sigma_OK := 1", "gamma_global": "e11_dev gamma_global"},
                "rule": args.rule, "block": args.block, "time_patch": patch.changes,
                "pred_check": "e7_common.unit_residuals and predict_static equal value by value" if not
                args.no_verify else "skipped", "splits_dir": str(args.splits_dir),
                "splits_sha256": {p.name: kv._sha256(p) for p in split_files},
                "covariance": ("recorded in the reference deploy.csv (e25_krigvar.load_cov_ref)" if ref is not None
                               else "local fit (e7_assumptions.prepare_deployment)"),
                "cov_ref_dir": str(args.cov_ref_dir) if ref is not None else COV_LOCAL,
                "cov_ref_sha256": ref.sha256 if ref is not None else {}},
        "config": dataclasses.asdict(cfg),
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": _command(), "environment": env,
    }


def _run(args: argparse.Namespace, patch: e20.TimePatch, writer: e20.InfoWriter | None, ref: kv.CovRef | None
         ) -> int:
    """Body of the run subcommand: every deployment of the range, the outputs rewritten after each one."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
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
                    results.append(run_one(ds, scheme, i, cfg, cov_ref=ref, verify=not args.no_verify,
                                           rule=args.rule, block=blk))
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
    ref: kv.CovRef | None = None
    if args.cov_ref_dir is not None:
        try:
            ref = kv.load_cov_ref(args.cov_ref_dir)
        except kv.CovRefError as exc:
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
        run_info: dict[str, Any] = {"argv": [sys.executable, "-I", *sys.argv], "command": _command(),
                                    "pid": os.getpid(),
                                    "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                                    "platform": platform.platform(), "python": platform.python_version()}
        writer = e20.InfoWriter(args.out_dir, patch, "e35_hcp_scaled.py", "run", str(args.data_dir), run_info)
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


def _sub(df: pd.DataFrame, dataset: str, scheme: str, deploy: int | None = None) -> pd.DataFrame:
    """Rows of a dataset and scheme (and deployment)."""
    m = (df["dataset"].astype(str) == dataset) & (df["scheme"].astype(str) == scheme)
    if deploy is not None:
        m &= df["deploy"].astype(int) == int(deploy)
    return df[m]


def check_dir(out_dir: Path, dataset: str, scheme: str, start: int, end: int, rule: str = "frozen",
              block: int | None = None, allow_local: bool = False) -> list[str]:
    """Problems of one output directory (an empty list when it is complete and clean; no value is reported).

    Every deployment of [start, end) has one deploy.csv row; targets.csv has exactly the VARIANTS (base krg) and
    selfcheck.csv the SELF_VARIANTS, n_unobserved distinct targets each; e25check.csv n_unobserved rows; both pred
    checks identical; no negative variance; the covariance comes from a reference (or is local with allow_local);
    no failures.csv row; rule R: e20_time.json has the rule and block, every deployment, every order check passed.
    """
    files = {f: out_dir / f for f in ("targets.csv", "selfcheck.csv", "e25check.csv", "deploy.csv")}
    probs = [f"{out_dir}: no {f}" for f, p in files.items() if not p.is_file()]
    if (out_dir / "failures.csv").is_file() and len(pd.read_csv(out_dir / "failures.csv")):
        probs.append(f"{out_dir}: failures.csv has rows")
    if probs:
        return probs
    tg, sc, e25c, dep = (pd.read_csv(p) for p in files.values())
    want = set(range(start, end))
    d = _sub(dep, dataset, scheme)
    got = d["deploy"].astype(int).tolist()
    if sorted(got) != sorted(want) or len(got) != len(set(got)):
        probs.append(f"{out_dir}: deploy.csv deployments {sorted(got)} != {sorted(want)}")
    if set(tg["variant"].astype(str)) != set(VARIANTS) or set(tg["base"].astype(str)) != {BASE}:
        probs.append(f"{out_dir}: targets.csv variants / bases are not {VARIANTS} / {BASE}")
    if set(sc["variant"].astype(str)) != set(SELF_VARIANTS):
        probs.append(f"{out_dir}: selfcheck.csv variants are not {SELF_VARIANTS}")
    for r in d.itertuples(index=False):
        i, n_t = int(r.deploy), int(r.n_unobserved)
        for name, df, variants in (("targets.csv", tg, VARIANTS), ("selfcheck.csv", sc, SELF_VARIANTS)):
            g = _sub(df, dataset, scheme, i)
            for v in variants:
                s = g.loc[g["variant"].astype(str) == v, "sensor"]
                if len(s) != n_t or s.nunique() != n_t:
                    probs.append(f"{out_dir}: deployment {i}: {name} {v} has {len(s)} rows for {n_t} targets")
        if len(_sub(e25c, dataset, scheme, i)) != n_t:
            probs.append(f"{out_dir}: deployment {i}: e25check.csv rows != n_unobserved")
        for c in ("pred_check_units", "pred_check_targets"):
            if str(getattr(r, c)) != "identical":
                probs.append(f"{out_dir}: deployment {i}: {c} {getattr(r, c)}")
        if int(r.n_var_negative) != 0:
            probs.append(f"{out_dir}: deployment {i}: {int(r.n_var_negative)} negative variances")
        if str(r.rule) != rule:
            probs.append(f"{out_dir}: deployment {i}: rule {r.rule} != {rule}")
        src = str(r.cov_source)
        if src in ("", "nan") or (src == COV_LOCAL and not allow_local):
            probs.append(f"{out_dir}: deployment {i}: covariance source {src or 'missing'} not allowed")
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


# ----------------------------------------------------------------------------- cross-check with e17fam and E25


# deploy.csv columns that must equal e17fam's (integers)
E17_COUNTS = ("n_unobserved", "n_observed", "n_units", "n_cal", "n_fit", "n_cal_half", "n_test", "n_masks",
              "n_pseudo_units", f"n_masks_valid_{BASE}")
EXACT_COLS = ("n_pairs", "cov", "width", "n_dom", "flag")  # self-check columns compared as text
TOL_COLS = ("is", "kappa", "q0", "log_d1")  # text, or relative difference <= tol (rounding of the 10th digit)
SHARED_COLS = ("n_pairs", "q0", "log_d1", "n_dom", "flag")  # targets.csv against selfcheck.csv (same arrays)


def _read_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _read_dirs(paths: Sequence[Path], marker: str, names: Sequence[str]) -> tuple[dict[str, pd.DataFrame],
                                                                                   dict[tuple[str, str, int], Path]]:
    """Text frames of the named csv files over the block directories, and the directory of every deployment."""
    dirs = kv._block_dirs([Path(p) for p in paths], marker)
    parts: dict[str, list[pd.DataFrame]] = {n: [] for n in names}
    where: dict[tuple[str, str, int], Path] = {}
    for d in dirs:
        for n in names:
            if (d / n).is_file():
                parts[n].append(_read_text(d / n))
        if (d / "deploy.csv").is_file():
            for r in _read_text(d / "deploy.csv").itertuples(index=False):
                where.setdefault((str(r.dataset), str(r.scheme), int(r.deploy)), d)
    return {n: pd.concat(p, ignore_index=True) if p else pd.DataFrame() for n, p in parts.items()}, where


def _rel_diff(a: str, b: str) -> float:
    """Relative difference of two written numbers (0 for equal text, inf when only one is a number)."""
    if a == b:
        return 0.0
    try:
        x, y = float(a), float(b)
    except ValueError:
        return math.inf
    if math.isnan(x) and math.isnan(y):
        return 0.0
    if not (math.isfinite(x) and math.isfinite(y)):
        return 0.0 if x == y else math.inf
    return abs(x - y) / max(abs(y), 1e-300)


def _compare_rows(a: pd.DataFrame, b: pd.DataFrame, exact: Sequence[str], tol_cols: Sequence[str], tol: float
                  ) -> tuple[bool, int, float, str]:
    """Rows of one deployment and variant keyed by sensor, compared as text: (ok, text cells differing within tol,
    largest relative difference of the tolerance columns, note)."""
    sa, sb = a.set_index("sensor"), b.set_index("sensor")
    if set(sa.index) != set(sb.index) or len(sa) != len(a) or len(sb) != len(b):
        return False, 0, math.inf, "target sets differ"
    sb = sb.loc[sa.index]
    bad = [c for c in exact if not (sa[c].to_numpy() == sb[c].to_numpy()).all()]
    n_tol, worst = 0, 0.0
    for c in tol_cols:
        for x, y in zip(sa[c].to_numpy(), sb[c].to_numpy(), strict=True):
            if x != y:
                n_tol += 1
                worst = max(worst, _rel_diff(str(x), str(y)))
    ok = not bad and worst <= tol
    return ok, n_tol, worst, (f"differ in {bad}" if bad else "")


def _config(d: Path | None) -> dict[str, Any]:
    p = None if d is None else d / "config.json"
    return json.loads(p.read_text()) if p is not None and p.is_file() else {}


def _e17_part(key: tuple[str, str, int], ours: dict[str, pd.DataFrame], odir: Path, e17: dict[str, pd.DataFrame],
              e17_dir: Path | None, tol: float) -> tuple[bool, list[str], float]:
    """The comparison with e17fam of one deployment: (ok, notes, largest relative difference)."""
    tag_rows = {n: _sub(f, *key) if len(f) else f for n, f in ours.items()}
    dep = tag_rows["deploy.csv"].iloc[0]
    rd = _sub(e17["deploy.csv"], *key) if len(e17["deploy.csv"]) else pd.DataFrame()
    if len(rd) != 1:
        return False, [f"e17fam deploy rows {len(rd)}"], math.inf
    rd = rd.iloc[0]
    bits: list[str] = []
    good = True
    diff_c = [c for c in E17_COUNTS if c not in rd or int(float(dep[c])) != int(float(rd[c]))]
    good &= not diff_c
    bits.append("counts same" if not diff_c else f"counts DIFFER {diff_c}")
    q_txt = FLOAT_FORMAT % float(dep[f"q_selfcheck_hcp_jk_{BASE}"])
    same_q = str(rd.get(f"q_hcp_jk_{BASE}", "")) == q_txt
    good &= same_q
    bits.append(f"self-check q {'same' if same_q else 'DIFFERS'}")
    rt = _sub(e17["targets.csv"], *key) if len(e17["targets.csv"]) else pd.DataFrame()
    rt = rt[rt["base"] == BASE] if len(rt) else rt
    sc = tag_rows["selfcheck.csv"]
    worst = 0.0
    for v in SELF_VARIANTS:
        a, b = sc[sc["variant"] == v], (rt[rt["variant"] == v] if len(rt) else rt)
        if a.empty or b.empty:
            good = False
            bits.append(f"{v} rows missing")
            continue
        ok, n_tol, w, note = _compare_rows(a, b, EXACT_COLS, TOL_COLS, tol)
        good &= ok
        worst = max(worst, w)
        bits.append(f"{v} {'same' if ok else 'DIFFER'} ({n_tol} cells within tol{', ' + note if note else ''})")
    tg = tag_rows["targets.csv"]
    for v in VARIANTS:
        ok, _n, _w, note = _compare_rows(tg[tg["variant"] == v], sc[sc["variant"] == SELF_VARIANTS[0]],
                                         SHARED_COLS, (), 0.0)
        good &= ok
        if not ok:
            bits.append(f"{v} targets / pairs / q0 differ from the self-check rows ({note})")
    co, cr = _config(odir), _config(e17_dir)
    sp_o, sp_r = co.get("e35", {}).get("splits_sha256"), cr.get("e17", {}).get("splits_sha256")
    data = f"{key[0]}.npz"
    d_o = co.get("environment", {}).get("input_sha256", {}).get(data)
    d_r = cr.get("environment", {}).get("input_sha256", {}).get(data)
    same_files = bool(sp_o) and sp_o == sp_r and d_o is not None and d_o == d_r
    good &= same_files
    bits.append(f"splits and data sha256 {'same' if same_files else 'DIFFER or missing'}")
    return good, bits, worst


E25_FLOATS = ("mae_krg", "var_min_valid", "var_median_valid")


def _e25_part(key: tuple[str, str, int], ours: dict[str, pd.DataFrame], e25: dict[str, pd.DataFrame], tol: float
              ) -> tuple[bool, list[str], float]:
    """The comparison with E25 of one deployment: (ok, notes, largest relative difference)."""
    dep = _sub(ours["deploy.csv"], *key).iloc[0]
    kd = _sub(e25["deploy.csv"], *key) if len(e25["deploy.csv"]) else pd.DataFrame()
    km = _sub(e25["metrics.csv"], *key) if len(e25["metrics.csv"]) else pd.DataFrame()
    if len(kd) != 1 or len(km) != 1:
        return False, [f"E25 rows deploy {len(kd)} metrics {len(km)}"], math.inf
    kd, km = kd.iloc[0], km.iloc[0]
    bits: list[str] = []
    same_cov = all(float(dep[c]) == float(kd[c]) for c in kv.COV_COLS)
    same_n = int(dep["n_test"]) == int(kd["n_test_t"]) and int(dep["n_test_pairs"]) == int(kd["n_test_pairs"])
    worst = max([_rel_diff(str(dep[c]), str(kd[c])) for c in E25_FLOATS]
                + [_rel_diff(str(dep["hw_median"]), str(km["hw_median"]))])
    ks = _sub(e25["sites.csv"], *key).set_index("sensor")
    oc = _sub(ours["e25check.csv"], *key).set_index("sensor")
    same_t = set(ks.index) == set(oc.index) and len(ks) == len(oc)
    same_site = False
    if same_t:
        ks = ks.loc[oc.index]
        same_p = (ks["n_pairs"].astype(int).to_numpy() == oc["n_pairs"].astype(int).to_numpy()).all()
        cov_eq = all(_rel_diff(str(x), str(y)) == 0.0 for x, y in zip(oc["cov_krig_int"], ks[kv.SITE_COV],
                                                                       strict=True))
        q0w = max((_rel_diff(str(x), str(y)) for x, y in zip(oc["q0_krg"], ks["q0_krg"], strict=True)), default=0.0)
        worst = max(worst, q0w)
        same_site = bool(same_p) and cov_eq
    good = same_cov and same_n and same_t and same_site and worst <= tol
    bits.append(f"E25 covariance {'same' if same_cov else 'DIFFERS'}, n_test / pairs {'same' if same_n else 'DIFFER'}"
                f", targets {'same' if same_t else 'DIFFER'}, per-target pairs and E25-interval coverage "
                f"{'same' if same_site else 'DIFFER'}, largest rel diff (mae, variance, hw_median, q0) {worst:.2e}")
    return good, bits, worst


def xcheck(e35: Sequence[Path], e17fam: Sequence[Path], e25: Sequence[Path] = (), tol: float = 1e-9,
           e25_tol: float = 1e-12) -> tuple[list[str], bool]:
    """Compare this group's deployments with e17fam (required) and E25 (optional). No coverage value is printed.

    e17fam (design section 3.2, 3.3): the deploy counts E17_COUNTS (pseudo-units, masks, valid masks, H_cal, targets,
    test times); the self-check q against q_hcp_jk_krg as written (%.10g text, exactly); the selfcheck.csv rows
    hcp_jk and gamma_global against e17fam's rows of base krg: target set, n_pairs, cov, width, n_dom, flag as text
    exactly, is, kappa, q0, log_d1 as text or within tol relative (the reference is written with 10 significant
    digits and computed on another platform); targets.csv shares targets, pairs, q0, log_d1, n_dom, flag with the
    self-check rows; the splits and data sha256 recorded in the two config.json files are equal.
    E25 (target sigma_OK): covariance parameters equal, n_test and valid pairs equal, mae_krg, var_min_valid,
    var_median_valid, hw_median and per-target q0 within e25_tol relative, per-target pairs and coverage of the E25
    interval equal.

    Returns:
        (lines, ok).
    """
    ours, where = _read_dirs(e35, "deploy.csv", ("deploy.csv", "targets.csv", "selfcheck.csv", "e25check.csv"))
    ref17, where17 = _read_dirs(e17fam, "targets.csv", ("deploy.csv", "targets.csv"))
    ref25, _w25 = (_read_dirs(e25, "deploy.csv", ("deploy.csv", "metrics.csv", "sites.csv")) if e25
                   else ({}, {}))
    dep = ours["deploy.csv"]
    lines: list[str] = []
    ok = bool(len(dep))
    worst17 = worst25 = 0.0
    keys = sorted({(str(r.dataset), str(r.scheme), int(r.deploy)) for r in dep.itertuples(index=False)})
    for key in keys:
        if len(_sub(dep, *key)) != 1:
            ok = False
            lines.append(f"{key[0]} {key[1]} #{key[2]}: {len(_sub(dep, *key))} rows in this group -> FAIL")
            continue
        g17, bits, w17 = _e17_part(key, ours, where[key], ref17, where17.get(key), tol)
        worst17 = max(worst17, w17)
        good = g17
        if e25:
            g25, b25, w25 = _e25_part(key, ours, ref25, e25_tol)
            worst25 = max(worst25, w25)
            good &= g25
            bits += b25
        ok &= good
        lines.append(f"{key[0]} {key[1]} #{key[2]}: {'; '.join(bits)} -> {'OK' if good else 'FAIL'}")
    lines.append(f"{len(keys)} deployments; largest rel diff of the e17fam tolerance columns {worst17:.2e} (tol "
                 f"{tol:g})" + (f"; E25 {worst25:.2e} (tol {e25_tol:g})" if e25 else "; E25 not compared")
                 + f" -> {'OK' if ok else 'FAIL'}")
    return lines, ok


# ----------------------------------------------------------------------------- job list


@dataclass(frozen=True)
class JobSet:
    """Deployments of one data group (design section 2), one job per deployment.

    Attributes:
        label: Data group under runs/e35_hcp_scaled (y2024, y2022, aurn2024, eea2024, eea2025, dev).
        data_dir: Data directory.
        splits_dir: Splits directory of the e17fam runs of these deployments.
        dataset: Dataset name.
        scheme: Hold-out scheme.
        start: First deployment.
        end: End of the range (exclusive).
        rule_r: Also run under rule R, blocks 2..6.
        cov_ref: Cheap group with the recorded covariance (frozen protocol).
        cov_ref_r: The same under rule R with {b} for the block; "" = local fit (--cov-local).
        e17: e17fam group (frozen protocol).
        e17_r: e17fam group under rule R with {b} for the block.
        e25: E25 outputs exist for the frozen protocol.
        e25_r: E25 outputs exist under rule R.
    """

    label: str
    data_dir: str
    splits_dir: str
    dataset: str
    scheme: str
    start: int
    end: int
    rule_r: bool
    cov_ref: str
    cov_ref_r: str
    e17: str
    e17_r: str
    e25: bool = True
    e25_r: bool = True

    def cov_group(self, rule: str, block: int | None) -> str:
        """The cheap group directory of the rule (and block), "" for the local fit."""
        return self.cov_ref if rule == "frozen" else self.cov_ref_r.format(b=block)

    def e17_group(self, rule: str, block: int | None) -> str:
        """The e17fam group directory of the rule (and block)."""
        return self.e17 if rule == "frozen" else self.e17_r.format(b=block)

    def has_e25(self, rule: str) -> bool:
        """E25 outputs exist for the rule."""
        return self.e25 if rule == "frozen" else self.e25_r


_C17, _C17R = "runs/e17_conf/{0}/cheap", "runs/e20_time/R_b{{b}}/{0}/cheap"
_F17, _F17R = "runs/e17_conf/{0}/e17fam", "runs/e20_time/R_b{{b}}/{0}/e17fam"
JOB_SETS: tuple[JobSet, ...] = (
    # first confirmation (frozen protocol and rule R; E25 used the same cheap groups)
    JobSet("y2024", "data_e17/y2024", "splits/e17_conf_y2024_fam", "aqs_pm25", "cluster", 1000, 1046, True,
           _C17.format("y2024"), _C17R.format("y2024"), _F17.format("y2024"), _F17R.format("y2024")),
    JobSet("y2022", "data_e17/y2022", "splits/e17_conf_y2022_fam", "aqs_pm25", "cluster", 1000, 1042, True,
           _C17.format("y2022"), _C17R.format("y2022"), _F17.format("y2022"), _F17R.format("y2022")),
    JobSet("aurn2024", "data_e17/aurn2024", "splits/e17_conf_aurn2024_fam", "aurn_pm25", "cluster", 1000, 1012, True,
           _C17.format("aurn2024"), _C17R.format("aurn2024"), _F17.format("aurn2024"), _F17R.format("aurn2024")),
    # second confirmation; EEA 2025 under rule R is E31's run (this Mac, local fit, no cheap group, no E25)
    JobSet("eea2024", "data_e23/eea2024", "splits/e23_eea2024_fam", "aqs_pm25", "cluster", 1000, 1023, True,
           "runs/e23_eea/eea2024/cheap", "runs/e23_eea/R_b{b}/eea2024/cheap", "runs/e23_eea/eea2024/e17fam",
           "runs/e23_eea/R_b{b}/eea2024/e17fam"),
    JobSet("eea2025", "data_e23/eea2025", "splits/e23_eea2025_fam", "aqs_pm25", "cluster", 1000, 1023, True,
           "runs/e23_eea/eea2025/cheap", "", "runs/e23_eea/eea2025/e17fam", "runs/e31_eea2025_R/R_b{b}/eea2025/e17fam",
           e25_r=False),
    # development data, administrative hold-outs (e17fam runs/e17_dev/fam; cheap runs/e13_admin/cheap)
    *(JobSet("dev", "data", "splits/admin_fam_20261112", d, "cluster", 1000, e, False, "runs/e13_admin/cheap", "",
             "runs/e17_dev/fam", "", e25_r=False)
      for d, e in (("aqi437", 1040), ("aqs_pm25", 1044), ("aurn_pm25", 1012))),
)
OUT_ROOT = "runs/e35_hcp_scaled"
LOG_PREFIX = "logs/e35_"
PY = ".venv/bin/python -I code/e35_hcp_scaled.py"
E20_CHECK = ".venv/bin/python -I code/e20_timeorder.py check"


def _passes() -> list[tuple[str, int | None]]:
    """The frozen protocol, then rule R blocks 2..6."""
    return [("frozen", None)] + [("R", b) for b in e20.R_BLOCKS]


def _deploy_block(root: Path, group: str, dataset: str, scheme: str, i: int, marker: str,
                  cache: dict[str, dict[tuple[str, str, int], list[str]]]) -> str | None:
    """The one block directory of a group (relative to root) whose deploy.csv lists the deployment, else None."""
    if group not in cache:
        idx: dict[tuple[str, str, int], list[str]] = {}
        for d in kv._block_dirs([root / group], marker):
            p = d / "deploy.csv"
            if not p.is_file():
                continue
            for r in pd.read_csv(p, usecols=KEY).itertuples(index=False):
                idx.setdefault((str(r.dataset), str(r.scheme), int(r.deploy)), []).append(str(d.relative_to(root)))
        cache[group] = idx
    hits = cache[group].get((dataset, scheme, int(i)), [])
    return hits[0] if len(hits) == 1 else None


def _job_parts(root: Path, js: JobSet, rule: str, blk: int | None, i: int,
               caches: dict[str, Any]) -> tuple[str, str, str | None]:
    """(covariance option, e17fam block, E25 block or None) of one job.

    Raises:
        RuntimeError: If the e17fam block, the E25 block or the reference covariance cannot be found.
    """
    tag = f"{js.label} {js.dataset} {js.scheme} #{i} {rule} {blk}"
    group = js.cov_group(rule, blk)
    if group:
        cref = kv._ref_block(root, group, js.dataset, js.scheme, i, i + 1, caches.setdefault("cov", {}))
        cov_opt = f"--cov-ref-dir {cref}"
    else:
        cov_opt = "--cov-local"
    e17 = _deploy_block(root, js.e17_group(rule, blk), js.dataset, js.scheme, i, "targets.csv",
                        caches.setdefault("e17", {}))
    if e17 is None:
        raise RuntimeError(f"{tag}: no single e17fam block in {js.e17_group(rule, blk)}")
    e25 = None
    if js.has_e25(rule):
        rdir = "" if rule == "frozen" else f"R_b{blk}/"
        e25 = _deploy_block(root, f"runs/e25_krigvar/{rdir}{js.label}/krigvar", js.dataset, js.scheme, i,
                            "deploy.csv", caches.setdefault("e25", {}))
        if e25 is None:
            raise RuntimeError(f"{tag}: no single E25 block")
    return cov_opt, e17, e25


def job_lines(sets: Sequence[JobSet] = JOB_SETS, root: Path = _ROOT) -> list[str]:
    """Lines "<id>\\t<class>\\t<command>": every frozen-protocol deployment, then rule R blocks 2..6.

    Each job runs the deployment, then check, then xcheck against its e17fam block (and E25 block), and under rule R
    `e20_timeorder.py check` against the e17fam block (same times, same valid pairs). Any failing step fails the job.

    Raises:
        RuntimeError: If a block or reference of some job cannot be found (_job_parts).
    """
    out: list[str] = []
    caches: dict[str, Any] = {}
    for rule, blk in _passes():
        rdir = "" if rule == "frozen" else f"R_b{blk}/"
        ropt = "" if rule == "frozen" else f" --rule R --block {blk}"
        for js in sets:
            if rule == "R" and not js.rule_r:
                continue
            for i in range(js.start, js.end):
                cov_opt, e17, e25 = _job_parts(root, js, rule, blk, i, caches)
                stem = f"{js.dataset}_{js.scheme}_{i}_{i + 1}"
                tag = f"{rdir.replace('/', '_')}{js.label}_{stem}"
                out_dir = f"{OUT_ROOT}/{rdir}{js.label}/{GROUP}/{stem}"
                rng = f"--deploy-start {i} --deploy-end {i + 1}"
                local = " --allow-local-cov" if cov_opt == "--cov-local" else ""
                cmd = (f"{PY} run{ropt} --splits-dir {js.splits_dir} --data-dir {js.data_dir} --out-dir {out_dir} "
                       f"--log-file {LOG_PREFIX}{tag}.log --datasets {js.dataset} --schemes {js.scheme} {rng} "
                       f"{cov_opt} ${{POOL_RESUME:-}} && {PY} check --out-dir {out_dir} --dataset {js.dataset} "
                       f"--scheme {js.scheme} {rng}{ropt}{local} && {PY} xcheck --e35 {out_dir} --e17fam {e17}"
                       + (f" --e25 {e25}" if e25 else ""))
                if rule != "frozen":
                    cmd += f" && {E20_CHECK} {out_dir} {e17}"
                out.append(f"e35_{tag}\te35_{js.label}_{js.dataset}\t{cmd}")
    return out


def _check_sets(root: Path, sets: Sequence[JobSet] = JOB_SETS) -> list[str]:
    """Problems of the job sets against the files: data and splits present, the administrative ranges equal to
    admin_units.csv of the splits directory, every deployment with one usable reference covariance (or local), one
    e17fam block and (where expected) one E25 block; recorded covariances written as the shortest repr."""
    probs: list[str] = []
    seen: dict[str, kv.CovRef] = {}
    caches: dict[str, Any] = {}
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
            if want != set(range(js.start, js.end)):
                probs.append(f"{js.label} {js.dataset}: {js.end - js.start} deployments != admin_units.csv {len(want)}")
        for rule, blk in _passes():
            if rule == "R" and not js.rule_r:
                continue
            group = js.cov_group(rule, blk)
            for i in range(js.start, js.end):
                try:
                    _job_parts(root, js, rule, blk, i, caches)
                except RuntimeError as exc:
                    probs.append(str(exc))
                if not group:
                    continue
                if group not in seen:
                    try:
                        seen[group] = kv.load_cov_ref(root / group)
                    except kv.CovRefError as exc:
                        probs.append(str(exc))
                        break
                try:
                    seen[group].lookup(js.dataset, js.scheme, i)
                except kv.CovRefError as exc:
                    probs.append(str(exc))
    for group, ref in seen.items():
        for c in kv.COV_COLS:
            bad = [v for v in ref.rows[c].astype(str).str.strip() if v and not kv._shortest_repr(v)]
            if bad:
                probs.append(f"{group}: {len(bad)} {c} values not written as the shortest repr")
    return probs


# ----------------------------------------------------------------------------- CLI


def _cmd_check(args: argparse.Namespace) -> int:
    """The check subcommand: prints OK or the problems; exit 0 / 1."""
    probs = check_dir(args.out_dir, args.dataset, args.scheme, args.deploy_start, args.deploy_end, args.rule,
                      args.block, args.allow_local_cov)
    sys.stdout.write("".join(f"{p}\n" for p in probs) if probs else f"OK {args.out_dir}\n")
    return 1 if probs else 0


def _cmd_xcheck(args: argparse.Namespace) -> int:
    """The xcheck subcommand: one line per deployment and a summary; exit 0 / 1."""
    lines, ok = xcheck(args.e35, args.e17fam, args.e25 or (), args.tol, args.e25_tol)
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
    run = sub.add_parser("run", help="hcp_ks and reg_ks on the stored splits")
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
    cov = run.add_mutually_exclusive_group(required=True)
    cov.add_argument("--cov-ref-dir", type=Path, default=None,
                     help="cheap block directory (or its group directory) whose deploy.csv gives the covariance")
    cov.add_argument("--cov-local", action="store_true",
                     help="fit the local semivariogram (only where e17fam was computed on this machine)")
    run.add_argument("--no-verify", action="store_true",
                     help="skip the value-by-value check against e7_common.unit_residuals and predict_static")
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
    chk.add_argument("--allow-local-cov", action="store_true", help="accept cov_source local")
    chk.set_defaults(func=_cmd_check)
    xc = sub.add_parser("xcheck", help="against e17fam (and E25): sets, pairs, self-check, target sigma")
    xc.add_argument("--e35", type=Path, nargs="+", required=True, help="e35 block directories or parents")
    xc.add_argument("--e17fam", type=Path, nargs="+", required=True, help="e17fam block directories or parents")
    xc.add_argument("--e25", type=Path, nargs="+", default=None, help="E25 krigvar block directories or parents")
    xc.add_argument("--tol", type=float, default=1e-9, help="relative tolerance of is, kappa, q0, log_d1 (1e-9)")
    xc.add_argument("--e25-tol", type=float, default=1e-12, help="relative tolerance against E25 (1e-12)")
    xc.add_argument("--out", type=Path, default=None, help="append the lines to this file")
    xc.set_defaults(func=_cmd_xcheck)
    jb = sub.add_parser("jobs", help="write the job list for cloud/run_pool_mem.py")
    jb.add_argument("--out", type=Path, default=Path("cloud_status/jobs_e35.txt"))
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
