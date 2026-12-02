"""E7, the expensive methods (design 4.1 starred rows, 4.1b, 3.5 items 5-8): one worker process.

Deployments, times, LR, the two semivariograms, sigma_hat, the SCP-a pool, the target predictions, Gamma and the
pseudo-units all come from code/e7_common.py with its seeds, so deployment i of a scheme has the same T, times and
Gamma as the cheap group (code/uk_e7.py). The truth of T is used only for evaluation. Method groups (--method-set):

* snap (centre and scale of their own, predictor "gp"): at every test time t the valid O sensors are split 2:1 into
  fitting and calibration sets (e7_opponents.random_fit_cal_split, generator stable_seed("e7-snap", dataset,
  scheme, deploy, t); the same split for every method and for the calibration times). sw_snap_local and
  sw_snap_global (Sen's Sequential Whitening with the local / global working covariance of design 3.5 item 5),
  gscp_snap_global, slscp_snap_global, naive_snap. sLSCP: eta on {0.5, 1, 2, 4} x the median over O of the
  distance to the 10th nearest other O sensor, chosen inside O by cross-validation on 200 calibration times
  (stable_seed("e7-snap-eta", ...)); an unbounded validation interval scores the range of the O readings at that
  time (finite penalty); the eta with the smallest mean interval score wins (e7_opponents.slscp_select_eta with
  unbounded_penalty).
* sw_pool (AQI only): sw_pool_local, whitened calibration scores pooled over the 1,000 calibration times (local
  covariance), one threshold, applied at each test time on that time's own split.
* condconf: Gibbs et al. on 1,000 SCP-a residuals stratified by time (stable_seed("e7-condconf", ...)), basis
  [1, log d1, log d5, n_r] (feature_transform: distances floored at 1 m), one threshold per target; LR abs, KRG abs,
  LR norm.
* jx: lscp_jx (LR, abs): response = the signed leave-one-out residual r_i(t) of O sensor i at calibration time t
  (context O minus {i}); features = the double leave-one-out residuals of the 10 nearest other O sensors j with a
  finite one at t (scanning at most 40): j predicted from O minus {i, j}, so y_i never enters a feature (design
  4.1b). Targets: the leave-one-out residuals (O minus {j}) of their 10 nearest O sensors. 20,000 training samples
  and the forest seed stable_seed("e7-lscp-jx", ...); 500 test times drawn with stable_seed("e7-lscp-jx-test",
  ...); QRF 200 trees, leaves >= 10, max_features "sqrt"; beta on {0, alpha/10, ..., alpha}. On the same 500 times
  scp_a_jxsub (split conformal on the SCP-a pool) and ours_m_jxsub (Ours-M, k_u = 100, full Gamma), LR abs.
* jx_dist (AQI, deployments 0-49): lscp_jx_dist, the same samples plus the 10 neighbour distances.
* fx (AQI, LR abs): calibrator {global, match, omnist, condconf, clustercp} x pool {a: the SCP-a per-time pool,
  gamma: at most 3,000 pseudo-units of Gamma with at most 500 calibration times each, one draw of units and times
  with stable_seed("e7-fx-gamma", ...)}. match on a = split conformal on the 1,000 nearest pool samples in the
  standardised configuration space; match on gamma = Ours-M (k_u = 100) on that sub-pool. fx_condconf_a equals
  condconf LR abs (same sample). ClusterCP k-means seed stable_seed("e7-clustercp", ...) % 2**31.

Calibratability (design 3.5 item 2): n_dom(v) = number of distinct sensors among the pseudo-units of Gamma whose raw
(log d1, log d5, -n_r) are all >= those of v; n_dom(v) < 9 flags v. Every metric is reported on all targets, on the
calibratable ones (suffix _cal) and on the flagged ones (suffix _flag): pooled coverage, share of target locations
with time coverage >= 90%, P10 of location coverage, mean width (2 x half-width or upper - lower, original units; inf
if any interval is unbounded), mean width / coverage over the bounded intervals, share of unbounded pairs, mean
Winkler interval score (alpha = 0.1). sec_method = calibration plus intervals of that method alone (the shared
setup pieces - LR, semivariograms, the SCP-a pool, the target predictions, Gamma - are in the sec_setup_* columns;
lscp_jx and lscp_jx_dist include the shared leave-one-out preparation).

Outputs in --out-dir (rewritten after every dataset x hold-out block and, inside a block, after the first deployment
that ends FLUSH_SECONDS or more after the last write; each CSV goes to a .tmp file and is renamed, deploy.csv last;
--resume skips the deployments in deploy.csv and drops rows of the others; file names and metric columns as in
code/uk_e7.py): metrics.csv (one row per deployment x predictor x method x score, key dataset, scheme, deploy,
predictor, method, score; plus sec_method, group, n_test_times_used and method-specific columns), sites.csv (one row
per deployment x target: geometry, n_dom, flag, valid pairs and cov__<predictor>__<method>__<score>), deploy.csv (one
row per deployment: sizes, fits, flags, seconds of every setup piece and group), timing.md (seconds and the full-run
projection), config.json (a resumed run keeps it and writes config.resume_<time>.json), failures.csv (only if a group
failed).

Run (from the project root; the smoke: 4 datasets x 3 hold-outs x deployments 0 and 1, all groups, one process):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/uk_e7_heavy.py --data-dir data --out-dir runs/e7_heavy_smoke_$STAMP \
    --log-file logs/e7_heavy_smoke_$STAMP.log --deploy-start 0 --deploy-end 2 > logs/e7_heavy_smoke_$STAMP.out 2>&1 &
The full run is started by code/run_e7_heavy.sh (load gate, up to 4 workers). Re-project timing.md of finished runs
(e.g. after editing WORKER_PLAN): .venv/bin/python -I code/uk_e7_heavy.py --retime runs/<dir> [runs/<dir2> ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import platform
import shlex
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_info

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7_common as ec
import e7_opponents as eop
import e7_ours as eo
from uk_core import neighbour_table, split_conformal_q
from uk_gate1 import Dataset, kth_neighbour_median, stable_seed, static_table

__all__ = [
    "DATASETS",
    "GROUPS",
    "GROUP_CAPS",
    "GROUP_METHODS",
    "KEY",
    "SNAP_METHODS",
    "WORKER_PLAN",
    "DeployContext",
    "DeployOutput",
    "GammaInfo",
    "HeavyConfig",
    "JXCalibration",
    "MethodResult",
    "WorkerSpec",
    "active_groups",
    "dominance_counts",
    "double_loo_features",
    "double_loo_residuals",
    "evaluate",
    "jx_calibration",
    "loo_residuals_lr",
    "lr_static_residuals",
    "main",
    "needed_pieces",
    "retime",
    "run_deployment",
    "snapshot_intervals_at",
    "snapshot_split",
    "target_ok",
    "write_outputs",
    "write_timing",
]

logger = logging.getLogger(__name__)

DATASETS = ("aqi36", "aqi437", "metr_la", "pems_bay")
AQI = ("aqi36", "aqi437")
SCHEMES = ("random", "cluster", "isolated")
GROUPS = ("snap", "sw_pool", "condconf", "jx", "jx_dist", "fx")
FX_CALIBRATORS = ("global", "match", "omnist", "condconf", "clustercp")
FX_POOLS = ("a", "gamma")
SNAP_METHODS = ("sw_snap_local", "sw_snap_global", "gscp_snap_global", "slscp_snap_global", "naive_snap")
GROUP_METHODS: dict[str, tuple[str, ...]] = {
    "snap": SNAP_METHODS,
    "sw_pool": ("sw_pool_local",),
    "condconf": ("condconf",),
    "jx": ("lscp_jx", "scp_a_jxsub", "ours_m_jxsub"),
    "jx_dist": ("lscp_jx_dist",),
    "fx": tuple(f"fx_{c}_{p}" for p in FX_POOLS for c in FX_CALIBRATORS),
}
CONDCONF_VARIANTS = (("lr", "abs"), ("krg", "abs"), ("lr", "norm"))
# Deployments per hold-out scheme of every group (design 4.1, task of 2026-11-09; reduced by the authors on
# 2026-11-09 after the smoke timing: condconf and jx on aqi437 100 -> 50, jx on traffic 50 -> 30, jx_dist only on
# aqi36); absent dataset = not run.
GROUP_CAPS: dict[str, dict[str, int]] = {
    "snap": {"aqi36": 100, "aqi437": 100, "metr_la": 100, "pems_bay": 100},
    "sw_pool": {"aqi36": 50, "aqi437": 50},
    "condconf": {"aqi36": 100, "aqi437": 50, "metr_la": 50, "pems_bay": 50},
    "jx": {"aqi36": 100, "aqi437": 50, "metr_la": 30, "pems_bay": 30},
    "jx_dist": {"aqi36": 50},
    "fx": {"aqi36": 100, "aqi437": 100},
}
# Shared setup pieces a group needs (computed once per deployment, timed, before the groups run).
GROUP_SETUP: dict[str, tuple[str, ...]] = {
    "snap": ("deploy", "gamma", "cov_local", "cov_global", "target_ok"),
    "sw_pool": ("deploy", "gamma", "cov_local", "target_ok"),
    "condconf": ("deploy", "gamma", "beta", "cov_local", "eps", "pool_a", "targets"),
    "jx": ("deploy", "gamma", "beta", "cov_local", "eps", "pool_a", "targets", "prep_jx"),
    "jx_dist": ("deploy", "gamma", "beta", "cov_local", "eps", "targets", "prep_jx"),
    "fx": ("deploy", "gamma", "beta", "cov_local", "eps", "pool_a", "targets"),
}
SETUP_ORDER = ("deploy", "gamma", "cov_local", "cov_global", "beta", "eps", "pool_a", "targets", "target_ok", "prep_jx")
KEY = ["dataset", "scheme", "deploy", "predictor", "method", "score"]
FLUSH_SECONDS = 600.0  # inside a block, rewrite the outputs at the first deployment end this long after the last write
SUBSETS = ("", "_cal", "_flag")
ENV_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")
_SPARSE_SIGN = np.array([1.0, 1.0, -1.0])
_GROUP_ERRORS = (ValueError, RuntimeError)  # numpy / scipy LinAlgError is a ValueError


@dataclass(frozen=True)
class HeavyConfig:
    """Settings of the expensive E7 methods (snapshotted in config.json).

    Attributes:
        k_u_match: k_u of Ours-M in ours_m_jxsub and fx_match_gamma (design 3.5 item 7).
        m_dom: A target with fewer distinct dominating pseudo-unit sensors is flagged (ceil(1/delta) - 1 = 9).
        n_condconf: (sensor, time) residuals of CondConf, stratified by time.
        jx_k: Neighbour residuals per LSCP-JX feature vector.
        jx_k_search: Nearest other O sensors scanned for finite residuals.
        jx_extra: Candidates beyond jx_k computed in the first pass of the double leave-one-out features (a second
            pass computes the rest only where fewer than jx_k are finite, so the result is exact).
        jx_n_train: Training samples of the quantile forest.
        jx_n_test_times: Test times of LSCP-JX and of the paired SCP-a / Ours-M evaluations.
        jx_n_trees: Trees of the quantile forest.
        jx_min_leaf: Minimum leaf size of the quantile forest.
        jx_chunk: Rows per batch of the double leave-one-out predictions.
        eta_rank: sLSCP grid unit = median over O of the distance to the eta_rank-th nearest other O sensor.
        eta_multipliers: sLSCP grid in units of that distance.
        n_eta_cv: Calibration times of the sLSCP bandwidth cross-validation.
        fx_max_units: Pseudo-units drawn for the Gamma pool of the pool x calibrator comparison.
        fx_max_times: Calibration times of that pool (one draw shared by all its units).
        fx_match_n: Nearest SCP-a pool samples of the configuration-matching calibrator.
        omnist_groups: OmniST distance groups.
        clustercp_n_min: ClusterCP falls back to the global quantile below this many residuals.
    """

    k_u_match: int = 100
    m_dom: int = 9
    n_condconf: int = 1000
    jx_k: int = 10
    jx_k_search: int = 40
    jx_extra: int = 4
    jx_n_train: int = 20_000
    jx_n_test_times: int = 500
    jx_n_trees: int = 100  # 200 in design 4.1; halved after the smoke timing (QRF fit dominates; paper gives none)
    jx_min_leaf: int = 10
    jx_chunk: int = 50_000
    eta_rank: int = 10
    eta_multipliers: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    n_eta_cv: int = 200
    fx_max_units: int = 3000
    fx_max_times: int = 500
    fx_match_n: int = 1000
    omnist_groups: int = 5
    clustercp_n_min: int = 50


@dataclass(frozen=True)
class WorkerSpec:
    """One worker of the full run (the plan of code/run_e7_heavy.sh)."""

    name: str
    datasets: tuple[str, ...]
    groups: tuple[str, ...]
    deploy_start: int = 0
    deploy_end: int = 100

    def args(self) -> str:
        """Command-line arguments of this worker."""
        return (f"--datasets {' '.join(self.datasets)} --method-set {' '.join(self.groups)} "
                f"--deploy-start {self.deploy_start} --deploy-end {self.deploy_end}")


# Default plan of code/run_e7_heavy.sh (keep the two in step, same order); timing.md projects its CPU hours.
# Launch order = this order: w3 (LSCP-JX, about 9.7 CPU h in the smoke projection, the longest) goes first so that
# it takes the first slot a finished cheap worker frees (2026-11-09).
WORKER_PLAN: tuple[WorkerSpec, ...] = (
    WorkerSpec("w3", DATASETS, ("jx", "jx_dist")),
    WorkerSpec("w1", ("aqi437",), ("fx", "sw_pool")),
    WorkerSpec("w2", ("aqi437",), ("snap", "condconf")),
    WorkerSpec("w4", ("aqi36", "metr_la", "pems_bay"), ("snap", "condconf", "fx", "sw_pool")),
)


def active_groups(dataset: str, i: int, groups: tuple[str, ...] | list[str]) -> list[str]:
    """Groups (in GROUPS order) that run deployment i of a dataset: those whose cap exceeds i."""
    return [g for g in GROUPS if g in groups and i < GROUP_CAPS[g].get(dataset, 0)]


def needed_pieces(groups: list[str] | tuple[str, ...]) -> list[str]:
    """Setup pieces of a set of groups in SETUP_ORDER (target_ok is dropped when the predictions are built)."""
    need = {p for g in groups for p in GROUP_SETUP[g]}
    if "targets" in need:
        need.discard("target_ok")
    return [p for p in SETUP_ORDER if p in need]


# ----------------------------------------------------------------------------- residual helpers


def lr_static_residuals(
    ds: Dataset, obs: np.ndarray, masks: ec.GammaMasks, unit_ids: np.ndarray, ts: np.ndarray, cfg: ec.E7Config,
    beta: np.ndarray,
) -> np.ndarray:
    """LR absolute residuals of pseudo-units at times ts, without KRG.

    Same neighbour tables, batches and arithmetic as e7_common.unit_residuals(...).residuals["lr"] (float32), which
    also solves the KRG systems; the heavy group needs LR only.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        masks: The static masks of Gamma.
        unit_ids: Indices into the canonical pseudo-unit order.
        ts: Times.
        cfg: E7 settings.
        beta: LR coefficients.

    Returns:
        (n_units, n_times) float32, NaN where the reading of the unit is missing or no valid neighbour exists.

    Raises:
        IndexError: If a unit id is out of range.
    """
    sensor_all, mask_all = ec.unit_index(masks)
    uid = np.asarray(unit_ids, dtype=int)
    out = np.full((uid.size, ts.size), np.nan, dtype=np.float32)
    if uid.size == 0 or ts.size == 0:
        return out
    if uid.min() < 0 or uid.max() >= sensor_all.size:
        raise IndexError("unit id out of range")
    unit_mask = mask_all[uid]
    for k in np.unique(unit_mask):
        rows = np.flatnonzero(unit_mask == k)
        targets = sensor_all[uid[rows]]
        context = np.setdiff1d(obs, masks.masks[k], assume_unique=True)
        tab = neighbour_table(ds.dist, targets, context, cfg.k_search)
        per_t = max(1, cfg.krig_rows // targets.size)
        for s0 in range(0, ts.size, per_t):
            tb = ts[s0 : s0 + per_t]
            _knn, _idw, feats, okb, _sd = ec.gather_predictions_sd(ds.values, ds.valid, tb, tab, cfg.k,
                                                                   cfg.gate1.dist_floor_km)
            lr = beta[0] + feats @ beta[1:]
            keep = okb & ds.valid[tb][:, targets]
            out[rows, s0 : s0 + tb.size] = np.where(keep, np.abs(ds.values[tb][:, targets] - lr), np.nan).T
    return out


def loo_residuals_lr(ds: Dataset, obs: np.ndarray, ts: np.ndarray, cfg: ec.E7Config, beta: np.ndarray) -> np.ndarray:
    """Signed leave-one-out LR residuals y_i - yhat_i of every O sensor (context O minus {i}), the SCP-b masks.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        ts: Times.
        cfg: E7 settings.
        beta: LR coefficients.

    Returns:
        (n_times, n_obs) float64, NaN where the reading is missing or no valid neighbour exists.
    """
    tab = static_table(ds.dist, obs, cfg.k_search, exclude_self=True)
    out = np.full((ts.size, obs.size), np.nan)
    for s0 in range(0, ts.size, cfg.gate1.batch_t):
        tb = ts[s0 : s0 + cfg.gate1.batch_t]
        _knn, _idw, feats, ok, _sd = ec.gather_predictions_sd(ds.values, ds.valid, tb, tab, cfg.k,
                                                              cfg.gate1.dist_floor_km)
        lr = beta[0] + feats @ beta[1:]
        keep = ok & ds.valid[tb][:, obs]
        out[s0 : s0 + tb.size] = np.where(keep, ds.values[tb][:, obs] - lr, np.nan)
    return out


def double_loo_residuals(
    ds: Dataset, obs: np.ndarray, t_abs: np.ndarray, sens_i: np.ndarray, cand_j: np.ndarray, cfg: ec.E7Config,
    beta: np.ndarray, chunk: int = 50_000,
) -> np.ndarray:
    """Signed LR residual of O sensor j at time t predicted from O minus {i, j} (a two-sensor mask, unit j).

    The neighbours of j are its nearest sensors of O minus {i, j} in the stable distance order of
    uk_core.neighbour_table, so the prediction equals e7_common.predict_static(ds, [j], O minus {i, j}, [t]) for LR.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        t_abs: (N,) time index of every row.
        sens_i: (N,) O-local index of the left-out calibration sensor i.
        cand_j: (N,) O-local index of the predicted sensor j (j != i).
        cfg: E7 settings.
        beta: LR coefficients.
        chunk: Rows per batch.

    Returns:
        (N,) float64, NaN where the reading of j is missing or no valid neighbour exists.
    """
    n_o = obs.size
    d = ds.dist[np.ix_(obs, obs)].copy()
    np.fill_diagonal(d, np.inf)
    n_list = min(cfg.k_search + 1, n_o - 1)
    order = np.argsort(d, axis=1, kind="stable")[:, :n_list]
    k_ctx = min(cfg.k_search, n_o - 2)
    out = np.full(t_abs.size, np.nan)
    floor = cfg.gate1.dist_floor_km
    base = np.arange(k_ctx)[None, :]
    for c0 in range(0, t_abs.size, chunk):
        i, j, t = sens_i[c0 : c0 + chunk], cand_j[c0 : c0 + chunk], t_abs[c0 : c0 + chunk]
        lst = order[j]
        hit = lst == i[:, None]
        pos = np.where(hit.any(axis=1), hit.argmax(axis=1), n_list)
        nb = obs[np.take_along_axis(lst, base + (base >= pos[:, None]), axis=1)]
        nb_d = ds.dist[obs[j][:, None], nb]
        _knn, _idw, feats, ok, _sd = ec.gather_batched_sd(ds.values, ds.valid, t, nb[:, None, :], nb_d[:, None, :],
                                                          cfg.k, floor)
        lr = beta[0] + feats[:, 0, :] @ beta[1:]
        good = ok[:, 0] & ds.valid[t, obs[j]]
        out[c0 : c0 + chunk] = np.where(good, ds.values[t, obs[j]] - lr, np.nan)
    return out


def double_loo_features(
    ds: Dataset, obs: np.ndarray, t_abs: np.ndarray, sens: np.ndarray, cfg: ec.E7Config, hcfg: HeavyConfig,
    beta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """LSCP-JX features of calibration samples (sensor i, time t) from double leave-one-out residuals (design 4.1b).

    The jx_k_search nearest other O sensors of i are scanned nearest first; the first jx_k with a finite double
    leave-one-out residual at t (j predicted from O minus {i, j}) are used; missing slots and distances follow
    e7_opponents.neighbour_residual_features (the same function builds the target features).

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        t_abs: (n_s,) time of every sample.
        sens: (n_s,) O-local calibration sensor of every sample.
        cfg: E7 settings.
        hcfg: Heavy settings.
        beta: LR coefficients.

    Returns:
        (feats, ok): feats (n_s, 2 jx_k) = residuals nearest first, then their distances (km); ok marks samples with
        at least one finite neighbour residual.
    """
    k = hcfg.jx_k
    d_oo = ds.dist[np.ix_(obs, obs)]
    nbr, dnb = eop.sorted_neighbours(d_oo, hcfg.jx_k_search, self_index=np.arange(obs.size))
    cand = nbr[sens]
    valid_c = ds.valid[t_abs[:, None], obs[cand]]
    resid = np.full(cand.shape, np.nan)

    def fill(sel: np.ndarray) -> None:
        r, c = np.nonzero(sel)
        if r.size:
            resid[r, c] = double_loo_residuals(ds, obs, t_abs[r], sens[r], cand[r, c], cfg, beta, hcfg.jx_chunk)

    first = valid_c & (np.cumsum(valid_c, axis=1) <= k + hcfg.jx_extra)
    fill(first)
    more = (np.isfinite(resid).sum(axis=1) < k) & (valid_c & ~first).any(axis=1)
    if more.any():
        fill(valid_c & ~first & more[:, None])
    rows = np.arange(cand.shape[0])
    slots = np.broadcast_to(np.arange(cand.shape[1]), cand.shape)
    return eop.neighbour_residual_features(resid, rows, rows, slots, dnb[sens], k, with_distance=True)


@dataclass(frozen=True)
class JXCalibration:
    """Training samples of LSCP-JX and the leave-one-out residuals of O at its test times.

    Attributes:
        x_res: (n_s, k) double leave-one-out neighbour residuals (samples with a finite neighbour residual).
        x_dist: (n_s, k) their distances from the calibration sensor (km).
        y: (n_s,) signed leave-one-out residual of the calibration sensor.
        sensor: (n_s,) O-local calibration sensor.
        t: (n_s,) calibration time.
        n_drawn: Samples drawn before dropping those without a finite neighbour residual.
        seed: Seed of the draw and of the forests.
        test_rows: Rows of ts_test used by LSCP-JX and the paired evaluations.
        test_seed: Seed of that draw.
        resid_test: (n_test_rows, n_obs) leave-one-out residuals of O at those times.
    """

    x_res: np.ndarray
    x_dist: np.ndarray
    y: np.ndarray
    sensor: np.ndarray
    t: np.ndarray
    n_drawn: int
    seed: int
    test_rows: np.ndarray
    test_seed: int
    resid_test: np.ndarray


def jx_calibration(
    ds: Dataset, obs: np.ndarray, ts_cal: np.ndarray, ts_test: np.ndarray, cfg: ec.E7Config, hcfg: HeavyConfig,
    beta: np.ndarray, parts: tuple[object, ...],
) -> JXCalibration:
    """Draw the LSCP-JX samples as e7_opponents.lscp_jx_fit does and build their double leave-one-out features.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        ts_cal: Calibration times.
        ts_test: Test times.
        cfg: E7 settings.
        hcfg: Heavy settings.
        beta: LR coefficients.
        parts: (dataset, scheme, deployment).

    Returns:
        JXCalibration.

    Raises:
        ValueError: If no sample has a finite neighbour residual.
    """
    rc = loo_residuals_lr(ds, obs, ts_cal, cfg, beta)
    seed = stable_seed("e7-lscp-jx", *parts)
    rng = np.random.default_rng(seed)
    tt, ss = np.nonzero(np.isfinite(rc))
    if tt.size > hcfg.jx_n_train:
        pick = np.sort(rng.choice(tt.size, size=hcfg.jx_n_train, replace=False))
        tt, ss = tt[pick], ss[pick]
    feats, ok = double_loo_features(ds, obs, ts_cal[tt], ss, cfg, hcfg, beta)
    if not ok.any():
        raise ValueError("no LSCP-JX sample with a finite neighbour residual")
    test_seed = stable_seed("e7-lscp-jx-test", *parts)
    n_rows = min(hcfg.jx_n_test_times, ts_test.size)
    rows = np.sort(np.random.default_rng(test_seed).choice(ts_test.size, size=n_rows, replace=False))
    k = hcfg.jx_k
    return JXCalibration(
        x_res=feats[ok, :k], x_dist=feats[ok, k:], y=rc[tt[ok], ss[ok]], sensor=ss[ok], t=ts_cal[tt[ok]],
        n_drawn=int(tt.size), seed=seed, test_rows=rows, test_seed=test_seed,
        resid_test=loo_residuals_lr(ds, obs, ts_test[rows], cfg, beta),
    )


def dominance_counts(phi_units: np.ndarray, sensor_units: np.ndarray, phi_targets: np.ndarray) -> np.ndarray:
    """n_dom(v): distinct sensors among the pseudo-units no denser than v in every component (design 3.5 item 2).

    Raw configurations (log d1, log d5, n_r) of feature_transform are mapped to the sparse order
    z = (log d1, log d5, -n_r); unit u counts for v if z_u >= z_v in all three components.

    Args:
        phi_units: (N_u, 3) raw configurations of the pseudo-units.
        sensor_units: (N_u,) their masked sensors.
        phi_targets: (n_t, 3) raw configurations of the targets against O.

    Returns:
        (n_t,) int counts.
    """
    zu = np.asarray(phi_units, dtype=np.float64) * _SPARSE_SIGN
    zt = np.asarray(phi_targets, dtype=np.float64) * _SPARSE_SIGN
    sensor_units = np.asarray(sensor_units)
    out = np.zeros(zt.shape[0], dtype=int)
    for v in range(zt.shape[0]):
        out[v] = np.unique(sensor_units[np.all(zu >= zt[v], axis=1)]).size
    return out


def target_ok(ds: Dataset, unobs: np.ndarray, obs: np.ndarray, ts: np.ndarray, cfg: ec.E7Config) -> np.ndarray:
    """At least one of the k_search nearest O sensors of each target has a reading (StaticPredictions.ok, no KRG)."""
    tab = neighbour_table(ds.dist, unobs, obs, cfg.k_search)
    return ds.valid[ts[:, None, None], tab.idx[None, :, :]].any(axis=2)


# ----------------------------------------------------------------------------- deployment context


@dataclass(frozen=True)
class GammaInfo:
    """Gamma of one deployment with the calibratability flags (geometry only).

    Attributes:
        masks: The 250 static masks (e7_common.gamma_masks).
        units: The pseudo-units (e7_common.pseudo_units).
        tg: Configurations of the targets against O.
        n_dom: (n_t,) distinct dominating pseudo-unit sensors.
        flag: (n_t,) n_dom < m_dom (not calibratable).
    """

    masks: ec.GammaMasks
    units: ec.PseudoUnits
    tg: ec.SiteGeometry
    n_dom: np.ndarray
    flag: np.ndarray


class DeployContext:
    """One deployment and its shared pieces, built on demand and timed (sec[piece])."""

    def __init__(self, ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, hcfg: HeavyConfig, use_sp: bool) -> None:
        """Draw the deployment and its times (e7_common, identical to the cheap group).

        Args:
            ds: Dataset.
            scheme: Hold-out scheme.
            i: Deployment index.
            cfg: E7 settings.
            hcfg: Heavy settings.
            use_sp: Build the target predictions (else only their validity, for the snapshot groups).
        """
        t0 = time.perf_counter()
        self.ds, self.scheme, self.i, self.cfg, self.hcfg, self.use_sp = ds, scheme, i, cfg, hcfg, use_sp
        self.parts: tuple[object, ...] = (ds.name, scheme, i)
        self.sec: dict[str, float] = {}
        self._cache: dict[str, object] = {}
        self.unobs, self.obs, self.frac, self.n_clusters = ec.deployment(ds, scheme, i, cfg)
        self.ts_train, self.ts_cal, _ts_val, self.ts_test = ec.times(ds, self.obs, scheme, i, cfg)
        self.d_oo = ds.dist[np.ix_(self.obs, self.obs)]
        self.d_to = ds.dist[np.ix_(self.unobs, self.obs)]
        self.y_t = ds.values[self.ts_test][:, self.unobs]
        self.valid_t = ds.valid[self.ts_test][:, self.unobs]
        self.sec["deploy"] = time.perf_counter() - t0

    def _lazy[T](self, name: str, fn: Callable[[], T], timed: bool = True) -> T:
        """Cached value of a piece, computed (and timed) on first use."""
        if name not in self._cache:
            t0 = time.perf_counter()
            self._cache[name] = fn()
            if timed:
                self.sec[name] = time.perf_counter() - t0
        return self._cache[name]  # type: ignore[return-value]

    def has(self, name: str) -> bool:
        """Whether a piece has been built."""
        return name in self._cache

    def prepare(self, pieces: list[str]) -> None:
        """Build the given setup pieces now (so that the groups' timings exclude them)."""
        for p in pieces:
            if p == "deploy":
                continue
            if p.startswith("cov_"):
                self.cov(p[4:])
            else:
                getattr(self, p)

    @property
    def beta(self) -> np.ndarray:
        """LR coefficients (e7_common.train_lr)."""
        return self._lazy("beta", lambda: ec.train_lr(self.ds, self.obs, self.ts_train, self.cfg, self.parts))

    def cov(self, scope: str) -> ec.CovParams:
        """Semivariogram fit of O in the train window, "local" or "global" (design 3.5 item 5)."""
        return self._lazy(f"cov_{scope}", lambda: ec.fit_variogram(self.ds, self.obs, self.ts_train, self.cfg, scope))

    @property
    def eps(self) -> float:
        """Floor of sigma_hat."""
        return self._lazy("eps", lambda: ec.sigma_floor(self.ds, self.obs, self.ts_train, self.cfg))

    @property
    def pool_a(self) -> ec.ResidualPool:
        """The SCP-a pool at the calibration times (all four predictors, sigma_hat, configurations)."""
        return self._lazy("pool_a", lambda: ec.scp_pools(
            self.ds, self.obs, self.unobs, self.ts_cal, self.cfg, self.beta, self.cov("local"), self.parts,
            eps=self.eps, names=("a",))["a"])

    @property
    def targets(self) -> ec.StaticPredictions:
        """Predictions of the four predictors for T from O at the test times."""
        return self._lazy("targets", lambda: ec.predict_static(
            self.ds, self.unobs, self.obs, self.ts_test, self.cfg, self.beta, self.cov("local"), eps=self.eps))

    @property
    def target_ok(self) -> np.ndarray:
        """Targets with a valid neighbour at the test times (equal to targets.ok, without the predictions)."""
        return self._lazy("target_ok", lambda: target_ok(self.ds, self.unobs, self.obs, self.ts_test, self.cfg))

    @property
    def keep(self) -> np.ndarray:
        """(n_test, n_t) valid test pairs: reading present and a valid neighbour (same as the cheap group)."""
        ok = self.targets.ok if (self.use_sp or self.has("targets")) else self.target_ok
        return ok & self.valid_t

    @property
    def gamma(self) -> GammaInfo:
        """Gamma, its pseudo-units, the target configurations and the dominance flags."""
        def build() -> GammaInfo:
            masks = ec.gamma_masks(self.ds, self.obs, self.cfg, self.parts)
            units = ec.pseudo_units(self.ds, self.obs, masks, self.cfg)
            tg = ec.target_geometry(self.ds, self.obs, self.unobs, self.cfg)
            n_dom = dominance_counts(units.phi_sph, units.sensor, tg.phi_sph)
            return GammaInfo(masks=masks, units=units, tg=tg, n_dom=n_dom, flag=n_dom < self.hcfg.m_dom)
        return self._lazy("gamma", build)

    @property
    def prep_jx(self) -> JXCalibration:
        """LSCP-JX samples, double leave-one-out features and test-time residuals (shared by jx and jx_dist)."""
        return self._lazy("prep_jx", lambda: jx_calibration(
            self.ds, self.obs, self.ts_cal, self.ts_test, self.cfg, self.hcfg, self.beta, self.parts))

    def geom(self, scope: str) -> eop.SnapshotGeometry:
        """Working-covariance geometry of the snapshot methods for a semivariogram scope."""
        def build() -> eop.SnapshotGeometry:
            c = self.cov(scope)
            return eop.snapshot_geometry(self.d_oo, self.d_to, eop.CovParams(sigma2=c.sigma2, phi_km=c.phi_km,
                                                                             tau2=c.tau2))
        return self._lazy(f"geom_{scope}", build, timed=False)


# ----------------------------------------------------------------------------- method results and evaluation


@dataclass(frozen=True)
class MethodResult:
    """Intervals [centre + lo, centre + hi] of one method at the test pairs it is evaluated on.

    Attributes:
        method: Method name.
        predictor: Base predictor (lr, krg) or "gp" for the snapshot family.
        score: abs or norm ("abs" for the snapshot family, which uses its papers' own scores).
        resid: (n_times, n_t) signed y - centre.
        lo: Lower bound of y - centre, broadcastable to resid (-inf allowed).
        hi: Upper bound (+inf allowed).
        keep: (n_times, n_t) evaluated pairs.
        sec: Seconds of the method alone (calibration plus intervals).
        extra: Method-specific columns.
        q: (n_t,) half-width in score units when it is one number per target (q_median, share_targets_inf), else
            None.
    """

    method: str
    predictor: str
    score: str
    resid: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    keep: np.ndarray
    sec: float
    extra: dict[str, float] = field(default_factory=dict)
    q: np.ndarray | None = None

    @classmethod
    def symmetric(
        cls, method: str, predictor: str, score: str, resid: np.ndarray, half: np.ndarray, keep: np.ndarray,
        sec: float, extra: dict[str, float] | None = None, q: np.ndarray | None = None,
    ) -> MethodResult:
        """Result of centre +- half (half broadcastable to resid; +inf = unbounded)."""
        h = np.broadcast_to(np.asarray(half, dtype=np.float64), resid.shape)
        return cls(method, predictor, score, resid, -h, h, keep, sec, extra or {}, q)


def evaluate(res: MethodResult, flag: np.ndarray, alpha: float) -> tuple[dict[str, float], np.ndarray]:
    """Metrics of design section 5 on all, calibratable and flagged targets, named as in code/uk_e7.py.

    For the prefixes "" (all targets), "cal_" and "flag_": n_targets (targets with a valid pair), n_test_pairs (all)
    or n_pairs, cov (pooled coverage), n_loc90 and share_loc90 (locations with time coverage >= 90%), loc_cov_p10,
    width (mean upper - lower, inf if a pair is unbounded) and width_finite, share_pairs_inf, is_mean (mean Winkler
    score, inf if a pair is unbounded) and is_finite; plus cov_finite (coverage of the bounded pairs, Sen's report).
    For symmetric intervals the values equal uk_e7.evaluate on |y - centre| and the half-width.

    Args:
        res: The method's intervals.
        flag: (n_t,) True where the target is flagged as not calibratable.
        alpha: Miscoverage level of the Winkler score width + (2/alpha) * miss.

    Returns:
        (metrics, loc_cov): the metrics and the time coverage of every target (NaN without a valid pair).

    Raises:
        ValueError: If an evaluated pair has a NaN bound (a bug upstream).
    """
    keep = res.keep
    lo = np.broadcast_to(res.lo, keep.shape)
    hi = np.broadcast_to(res.hi, keep.shape)
    if np.any(keep & (np.isnan(lo) | np.isnan(hi))):
        raise ValueError(f"{res.method}: NaN interval bound at an evaluated pair")
    with np.errstate(invalid="ignore", over="ignore"):
        r = np.where(keep, res.resid, 0.0)
        lo_k, hi_k = np.where(keep, lo, 0.0), np.where(keep, hi, 0.0)
        covered = keep & (lo_k <= r) & (r <= hi_k)
        width = np.where(keep, hi_k - lo_k, 0.0)
        isc = np.where(keep, width + (2.0 / alpha) * (np.maximum(lo_k - r, 0.0) + np.maximum(r - hi_k, 0.0)), 0.0)
    bounded = keep & np.isfinite(width)
    n_pairs = keep.sum(axis=0)
    has = n_pairs > 0
    loc_cov = np.full(n_pairs.size, np.nan)
    loc_cov[has] = covered.sum(axis=0)[has] / n_pairs[has]
    nan = float("nan")
    m: dict[str, float] = {}
    for prefix, sel in (("", np.ones(flag.size, dtype=bool)), ("cal_", ~flag), ("flag_", np.asarray(flag))):
        kp, fp, cp = keep[:, sel], bounded[:, sel], covered[:, sel]
        n, n_fin = int(kp.sum()), int(fp.sum())
        lc = loc_cov[sel & has]
        w, s = width[:, sel], isc[:, sel]
        m[f"{prefix}n_targets"] = int((sel & has).sum())
        m["n_test_pairs" if prefix == "" else f"{prefix}n_pairs"] = n
        m[f"{prefix}cov"] = float(cp.sum() / n) if n else nan
        m[f"{prefix}n_loc90"] = int(np.sum(lc >= 0.9 - 1e-12))
        m[f"{prefix}share_loc90"] = float(np.mean(lc >= 0.9 - 1e-12)) if lc.size else nan
        m[f"{prefix}loc_cov_p10"] = float(np.quantile(lc, 0.1)) if lc.size else nan
        m[f"{prefix}width"] = float("inf") if n > n_fin else (float(w[kp].mean()) if n else nan)
        m[f"{prefix}width_finite"] = float(w[fp].mean()) if n_fin else nan
        m[f"{prefix}share_pairs_inf"] = float((n - n_fin) / n) if n else nan
        m[f"{prefix}is_mean"] = float("inf") if n > n_fin else (float(s[kp].mean()) if n else nan)
        m[f"{prefix}is_finite"] = float(s[fp].mean()) if n_fin else nan
        m[f"{prefix}cov_finite"] = float((cp & fp).sum() / n_fin) if n_fin else nan
    return m, loc_cov


# ----------------------------------------------------------------------------- snapshot family


def snapshot_split(ds: Dataset, obs: np.ndarray, parts: tuple[object, ...], t: int) -> tuple[np.ndarray, np.ndarray]:
    """2:1 split of the valid O sensors at time t (O-local), generator stable_seed("e7-snap", *parts, t)."""
    valid_o = np.flatnonzero(ds.valid[t, obs])
    return eop.random_fit_cal_split(valid_o, np.random.default_rng(stable_seed("e7-snap", *parts, int(t))))


def _snap_fns(
    geom_l: eop.SnapshotGeometry, geom_g: eop.SnapshotGeometry, alpha: float, eta_km: float
) -> dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], eop.SnapshotIntervals]]:
    """The five snapshot methods as functions of (z, fit_idx, cal_idx) (direct e7_opponents calls)."""
    return {
        "sw_snap_local": lambda z, f, c: eop.sw_snapshot(z, f, c, geom_l, alpha),
        "sw_snap_global": lambda z, f, c: eop.sw_snapshot(z, f, c, geom_g, alpha),
        "gscp_snap_global": lambda z, f, c: eop.gscp_snapshot(z, f, c, geom_g, alpha),
        "slscp_snap_global": lambda z, f, c: eop.slscp_snapshot(z, f, c, geom_g, alpha, eta_km),
        "naive_snap": lambda z, f, c: eop.naive_snapshot(z, f, c, geom_g, alpha),
    }


def snapshot_intervals_at(
    ds: Dataset, obs: np.ndarray, parts: tuple[object, ...], t: int, geom_l: eop.SnapshotGeometry,
    geom_g: eop.SnapshotGeometry, alpha: float, eta_km: float,
) -> dict[str, eop.SnapshotIntervals]:
    """Intervals of the five snapshot methods for all targets at one time, on that time's split.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        parts: (dataset, scheme, deployment) of the split seed.
        t: Time index.
        geom_l: Geometry with the local working covariance.
        geom_g: Geometry with the global working covariance.
        alpha: Miscoverage level.
        eta_km: sLSCP bandwidth.

    Returns:
        {method: SnapshotIntervals} for SNAP_METHODS.
    """
    fit, cal = snapshot_split(ds, obs, parts, t)
    z = ds.values[t, obs]
    return {m: fn(z, fit, cal) for m, fn in _snap_fns(geom_l, geom_g, alpha, eta_km).items()}


def select_eta(ctx: DeployContext, geom_g: eop.SnapshotGeometry) -> tuple[float, float, list[dict[str, float]]]:
    """sLSCP bandwidth by cross-validation inside O with the range penalty (design 4.1b).

    Returns:
        (eta_km, unit_km, grid).
    """
    hc = ctx.hcfg
    unit = kth_neighbour_median(ctx.d_oo, min(hc.eta_rank, ctx.obs.size - 1))
    n_cv = min(hc.n_eta_cv, ctx.ts_cal.size)
    cv_t = np.sort(np.random.default_rng(stable_seed("e7-snap-eta", *ctx.parts)).choice(ctx.ts_cal, size=n_cv,
                                                                                         replace=False))
    snaps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    pens: list[float] = []
    for t in cv_t:
        fit, cal = snapshot_split(ctx.ds, ctx.obs, ctx.parts, int(t))
        z = ctx.ds.values[t, ctx.obs]
        zv = z[np.concatenate([fit, cal])]
        snaps.append((z, fit, cal))
        pens.append(float(zv.max() - zv.min()))
    eta, grid = eop.slscp_select_eta(snaps, geom_g, unit, ctx.cfg.alpha, multipliers=hc.eta_multipliers,
                                     unbounded_penalty=pens)
    return eta, unit, grid


def run_snap(ctx: DeployContext) -> list[MethodResult]:
    """SW (local, global), GSCP, sLSCP and naive split at every test time on its own split."""
    alpha = ctx.cfg.alpha
    geom_l, geom_g = ctx.geom("local"), ctx.geom("global")
    t0 = time.perf_counter()
    eta, unit, grid = select_eta(ctx, geom_g)
    sec = dict.fromkeys(SNAP_METHODS, 0.0)
    sec["slscp_snap_global"] = time.perf_counter() - t0
    fns = _snap_fns(geom_l, geom_g, alpha, eta)
    shape = (ctx.ts_test.size, ctx.unobs.size)
    centre = {m: np.zeros(shape) for m in fns}
    half = {m: np.zeros(shape) for m in fns}
    for r, t in enumerate(ctx.ts_test):
        fit, cal = snapshot_split(ctx.ds, ctx.obs, ctx.parts, int(t))
        z = ctx.ds.values[t, ctx.obs]
        for m, fn in fns.items():
            t1 = time.perf_counter()
            iv = fn(z, fit, cal)
            sec[m] += time.perf_counter() - t1
            centre[m][r], half[m][r] = iv.center, iv.half
    chosen = next(row for row in grid if row["eta_km"] == eta)
    keep = ctx.keep
    out = []
    for m in fns:
        extra = ({"eta_km": eta, "eta_unit_km": unit, "eta_mult": eta / unit,
                  "cv_unbounded_frac": chosen["unbounded_frac"], "cv_is_penalised": chosen["val_is_penalised"]}
                 if m == "slscp_snap_global" else {})
        out.append(MethodResult.symmetric(m, "gp", "abs", ctx.y_t - centre[m], half[m], keep, sec[m], extra))
    return out


def run_sw_pool(ctx: DeployContext) -> list[MethodResult]:
    """SW with whitened scores pooled over the calibration times (local covariance), each test time on its split."""
    alpha = ctx.cfg.alpha
    geom_l = ctx.geom("local")
    t0 = time.perf_counter()
    scores = []
    for t in ctx.ts_cal:
        fit, cal = snapshot_split(ctx.ds, ctx.obs, ctx.parts, int(t))
        scores.append(eop.sw_calibration_scores(ctx.ds.values[t, ctx.obs], fit, cal, geom_l))
    q = eop.pooled_threshold(scores, alpha)
    shape = (ctx.ts_test.size, ctx.unobs.size)
    centre, half = np.zeros(shape), np.zeros(shape)
    for r, t in enumerate(ctx.ts_test):
        fit, cal = snapshot_split(ctx.ds, ctx.obs, ctx.parts, int(t))
        iv = eop.sw_target_intervals(ctx.ds.values[t, ctx.obs], fit, cal, geom_l, q)
        centre[r], half[r] = iv.center, iv.half
    sec = time.perf_counter() - t0
    extra = {"q_pool": q, "n_pool_scores": float(sum(s.size for s in scores))}
    return [MethodResult.symmetric("sw_pool_local", "gp", "abs", ctx.y_t - centre, half, ctx.keep, sec, extra)]


# ----------------------------------------------------------------------------- CondConf


def _condconf_sample(ctx: DeployContext) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified CondConf sample of the SCP-a pool and the basis at the sample and at the targets."""
    pool = ctx.pool_a
    pick = eop.stratified_time_sample(pool.t, ctx.hcfg.n_condconf,
                                      np.random.default_rng(stable_seed("e7-condconf", *ctx.parts)))
    phi_c, phi_t = eop.condconf_basis(pool.phi_sph[pick], ctx.gamma.tg.phi_sph)
    return pick, phi_c, phi_t


def run_condconf(ctx: DeployContext) -> list[MethodResult]:
    """CondConf on the SCP-a pool: LR abs, KRG abs, LR norm; one threshold per target."""
    sp, keep = ctx.targets, ctx.keep
    t0 = time.perf_counter()
    pick, phi_c, phi_t = _condconf_sample(ctx)
    sec_prep = time.perf_counter() - t0
    out = []
    for p, score in CONDCONF_VARIANTS:
        t0 = time.perf_counter()
        res = eop.condconf_thresholds(ctx.pool_a.scores(p, score)[pick], phi_c, phi_t, ctx.cfg.alpha)
        hw = ec.to_original_units(res.threshold, sp.sigma, score)
        sec = sec_prep + time.perf_counter() - t0
        extra = {"n_cal_condconf": float(pick.size), "n_lp_mean": float(res.n_lp.mean())}
        out.append(MethodResult.symmetric("condconf", p, score, ctx.y_t - sp.preds[p], hw, keep, sec, extra,
                                          q=res.threshold))
    return out


# ----------------------------------------------------------------------------- LSCP-JX and its paired subsets


def _ours_m_full(ctx: DeployContext) -> tuple[np.ndarray, int]:
    """Ours-M (LR abs, k_u = k_u_match) on the full Gamma at the calibration times; (half-widths, units used)."""
    g = ctx.gamma
    cfg_k = dataclasses.replace(ctx.cfg, k_u=ctx.hcfg.k_u_match)
    st = eo.Standardizer.fit(g.units.phi_sph)
    mt = eo.match_targets(st.transform(g.tg.phi_sph), st.transform(g.units.phi_sph), g.units.sensor, cfg_k)
    need = np.unique(mt.m_idx.ravel())
    res = lr_static_residuals(ctx.ds, ctx.obs, g.masks, need, ctx.ts_cal, ctx.cfg, ctx.beta)
    row_of = np.full(len(g.units), -1, dtype=int)
    row_of[need] = np.arange(need.size)
    return eo.ours_m_batch(res, row_of[mt.m_idx], ctx.cfg.alpha), int(need.size)


def _lscp_jx_result(ctx: DeployContext, with_distance: bool) -> tuple[MethodResult, float]:
    """LSCP-JX (LR, abs) on the JX test times; returns the result and the seconds of fit plus prediction."""
    hc, jc = ctx.hcfg, ctx.prep_jx
    t0 = time.perf_counter()
    x = np.hstack([jc.x_res, jc.x_dist]) if with_distance else jc.x_res
    qrf = eop.qrf_fit(x, jc.y, jc.seed, n_trees=hc.jx_n_trees, min_samples_leaf=hc.jx_min_leaf)
    model = eop.LSCPJXModel(qrf=qrf, k=hc.jx_k, with_distance=with_distance, k_search=hc.jx_k_search,
                            n_train=int(jc.y.size))
    pr = eop.lscp_jx_predict(model, jc.resid_test, ctx.d_to, ctx.cfg.alpha)
    sec = time.perf_counter() - t0
    rows = jc.test_rows
    resid = ctx.y_t[rows] - ctx.targets.preds["lr"][rows]
    extra = {"n_train_jx": float(jc.y.size), "n_drawn_jx": float(jc.n_drawn), "seed_jx": float(jc.seed),
             "seed_jx_test": float(jc.test_seed), "share_no_neighbour": float(np.mean(~pr.ok)),
             "beta_mean": float(pr.beta.mean())}
    name = "lscp_jx_dist" if with_distance else "lscp_jx"
    return MethodResult(name, "lr", "abs", resid, pr.lo, pr.hi, ctx.keep[rows], sec + ctx.sec["prep_jx"], extra), sec


def run_jx(ctx: DeployContext) -> list[MethodResult]:
    """lscp_jx plus SCP-a and Ours-M (k_u = 100) on the same JX test times (LR, abs)."""
    res_jx, _ = _lscp_jx_result(ctx, with_distance=False)
    rows = ctx.prep_jx.test_rows
    resid = ctx.y_t[rows] - ctx.targets.preds["lr"][rows]
    keep = ctx.keep[rows]
    t0 = time.perf_counter()
    q_a = split_conformal_q(ctx.pool_a.scores("lr", "abs"), ctx.cfg.alpha)
    sec_a = time.perf_counter() - t0
    t0 = time.perf_counter()
    q_m, n_used = _ours_m_full(ctx)
    sec_m = time.perf_counter() - t0
    return [
        res_jx,
        MethodResult.symmetric("scp_a_jxsub", "lr", "abs", resid, np.full(ctx.unobs.size, q_a), keep, sec_a,
                               {"n_pool": float(len(ctx.pool_a))}, q=np.full(ctx.unobs.size, q_a)),
        MethodResult.symmetric("ours_m_jxsub", "lr", "abs", resid, q_m, keep, sec_m,
                               {"k_u": float(ctx.hcfg.k_u_match), "n_units_used": float(n_used)}, q=q_m),
    ]


def run_jx_dist(ctx: DeployContext) -> list[MethodResult]:
    """lscp_jx_dist: the LSCP-JX samples with the 10 neighbour distances as extra features."""
    return [_lscp_jx_result(ctx, with_distance=True)[0]]


# ----------------------------------------------------------------------------- pool x calibrator comparison


@dataclass(frozen=True)
class PoolView:
    """A residual pool for the calibrators: LR absolute residuals with the masked sensor, time and configuration.

    Attributes:
        scores: (N,) absolute residuals.
        sensor: (N,) O-local masked sensor.
        time: (N,) time index.
        phi: (N, 3) raw configuration (log d1, log d5, n_r).
        d1: (N,) distance to the nearest context sensor (km).
    """

    scores: np.ndarray
    sensor: np.ndarray
    time: np.ndarray
    phi: np.ndarray
    d1: np.ndarray


def _gamma_subpool(ctx: DeployContext) -> tuple[PoolView, np.ndarray, np.ndarray]:
    """At most fx_max_units pseudo-units of Gamma at fx_max_times calibration times; (view, unit ids, residuals)."""
    g, hc = ctx.gamma, ctx.hcfg
    rng = np.random.default_rng(stable_seed("e7-fx-gamma", *ctx.parts))
    n_u = len(g.units)
    uid = np.sort(rng.choice(n_u, size=min(hc.fx_max_units, n_u), replace=False))
    tsel = np.sort(rng.choice(ctx.ts_cal.size, size=min(hc.fx_max_times, ctx.ts_cal.size), replace=False))
    ts = ctx.ts_cal[tsel]
    res = lr_static_residuals(ctx.ds, ctx.obs, g.masks, uid, ts, ctx.cfg, ctx.beta)
    r, c = np.nonzero(~np.isnan(res))
    view = PoolView(scores=res[r, c].astype(np.float64), sensor=np.searchsorted(ctx.obs, g.units.sensor[uid][r]),
                    time=ts[c], phi=g.units.phi_sph[uid][r], d1=g.units.d1[uid][r])
    return view, uid, res


def _fx_half(
    ctx: DeployContext, calibrator: str, pool: str, pv: PoolView, uid: np.ndarray, res_g: np.ndarray
) -> np.ndarray:
    """Half-width of every target for one calibrator on one pool (LR, abs)."""
    alpha, hc, tg = ctx.cfg.alpha, ctx.hcfg, ctx.gamma.tg
    n_t = ctx.unobs.size
    if calibrator == "global":
        return np.full(n_t, split_conformal_q(pv.scores, alpha))
    if calibrator == "match" and pool == "a":
        st = eo.Standardizer.fit(pv.phi)
        kq = min(hc.fx_match_n, pv.scores.size)
        _, idx = cKDTree(st.transform(pv.phi)).query(st.transform(tg.phi_sph), k=kq)
        idx = np.asarray(idx).reshape(n_t, kq)
        return np.array([split_conformal_q(pv.scores[idx[v]], alpha) for v in range(n_t)])
    if calibrator == "match":
        units = ctx.gamma.units
        st = eo.Standardizer.fit(units.phi_sph[uid])
        mt = eo.match_targets(st.transform(tg.phi_sph), st.transform(units.phi_sph[uid]), units.sensor[uid],
                              dataclasses.replace(ctx.cfg, k_u=hc.k_u_match))
        return eo.ours_m_batch(res_g, mt.m_idx, alpha)
    if calibrator == "omnist":
        return eop.omnist_mondrian(pv.scores, pv.d1, tg.d1, alpha, n_groups=hc.omnist_groups).half
    if calibrator == "condconf":
        tag = "e7-condconf" if pool == "a" else "e7-condconf-gamma"
        pick = eop.stratified_time_sample(pv.time, hc.n_condconf, np.random.default_rng(stable_seed(tag, *ctx.parts)))
        phi_c, phi_t = eop.condconf_basis(pv.phi[pick], tg.phi_sph)
        return eop.condconf_thresholds(pv.scores[pick], phi_c, phi_t, alpha).threshold
    if calibrator == "clustercp":
        seed = stable_seed("e7-clustercp", *ctx.parts) % 2**31
        return eop.cluster_cp(pv.scores, pv.sensor, ctx.ds.xy[ctx.obs], ctx.ds.xy[ctx.unobs], alpha, seed=seed,
                              n_min=hc.clustercp_n_min).half
    raise ValueError(f"unknown calibrator {calibrator!r}")


def run_fx(ctx: DeployContext) -> list[MethodResult]:
    """Calibrators x pools (SCP-a pool, Gamma sub-pool), LR abs, all test times."""
    keep = ctx.keep
    resid = ctx.y_t - ctx.targets.preds["lr"]
    pa = ctx.pool_a
    view_a = PoolView(scores=pa.scores("lr", "abs"), sensor=np.searchsorted(ctx.obs, pa.loc), time=pa.t,
                      phi=pa.phi_sph, d1=pa.d1)
    t0 = time.perf_counter()
    view_g, uid, res_g = _gamma_subpool(ctx)
    ctx.sec["prep_fx"] = time.perf_counter() - t0
    out = []
    for pool, pv in (("a", view_a), ("gamma", view_g)):
        for cal in FX_CALIBRATORS:
            t0 = time.perf_counter()
            half = _fx_half(ctx, cal, pool, pv, uid, res_g)
            sec = time.perf_counter() - t0
            extra = {"n_pool": float(pv.scores.size)}
            if pool == "gamma":
                extra.update({"n_pool_units": float(uid.size), "n_pool_times": float(res_g.shape[1])})
            out.append(MethodResult.symmetric(f"fx_{cal}_{pool}", "lr", "abs", resid, half, keep, sec, extra, q=half))
    return out


GROUP_RUNNERS: dict[str, Callable[[DeployContext], list[MethodResult]]] = {
    "snap": run_snap, "sw_pool": run_sw_pool, "condconf": run_condconf, "jx": run_jx, "jx_dist": run_jx_dist,
    "fx": run_fx,
}
SP_GROUPS = ("condconf", "jx", "jx_dist", "fx")


# ----------------------------------------------------------------------------- one deployment


@dataclass
class DeployOutput:
    """Outputs of one deployment (the layout of code/uk_e7.py).

    Attributes:
        metrics: One dict per predictor x method x score (metrics.csv).
        sites: One row per target (sites.csv): geometry, flag, n_dom, valid pairs and cov__<p>__<method>__<score>.
        deploy: One dict for the deployment (deploy.csv): sizes, fits, flags, seconds of the setup and the groups.
        failures: One dict per failed group.
    """

    metrics: list[dict[str, object]]
    sites: pd.DataFrame
    deploy: dict[str, object]
    failures: list[dict[str, object]]


def _deploy_info(ctx: DeployContext) -> dict[str, object]:
    """Deployment columns repeated on every results row."""
    info: dict[str, object] = {
        "dataset": ctx.ds.name, "scheme": ctx.scheme, "deploy": ctx.i, "n_unobserved": int(ctx.unobs.size),
        "n_sensors": int(ctx.ds.values.shape[1]), "n_observed": int(ctx.obs.size), "frac_target": ctx.frac,
        "k_clusters": ctx.n_clusters, "n_cal_t": int(ctx.ts_cal.size), "n_test_t": int(ctx.ts_test.size),
    }
    if ctx.has("targets") or ctx.has("target_ok"):
        info["n_test_pairs"] = int(ctx.keep.sum())
    if ctx.has("gamma"):
        g = ctx.gamma
        info.update({"n_gamma": len(g.masks), "n_units": len(g.units), "n_flag": int(g.flag.sum()),
                     "share_flag": float(g.flag.mean()), "n_dom_min": int(g.n_dom.min()),
                     "n_dom_median": float(np.median(g.n_dom))})
    for scope, suffix in (("local", ""), ("global", "_global")):
        if ctx.has(f"cov_{scope}"):
            c = ctx.cov(scope)
            info.update({f"sigma2{suffix}": c.sigma2, f"phi_km{suffix}": c.phi_km, f"tau2{suffix}": c.tau2})
    if ctx.has("eps"):
        info["eps"] = ctx.eps
    if ctx.has("pool_a"):
        info["n_pool_a"] = len(ctx.pool_a)
    if ctx.has("targets"):
        keep = ctx.keep
        for p in ("lr", "krg"):
            info[f"mae_{p}"] = float(np.abs(ctx.y_t - ctx.targets.preds[p])[keep].mean())
    return info


def run_deployment(
    ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, hcfg: HeavyConfig, groups: list[str] | tuple[str, ...]
) -> DeployOutput:
    """Run the given method groups on deployment i of a scheme and evaluate them.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings.
        hcfg: Heavy settings.
        groups: Method groups to run (caps are not checked here; see active_groups).

    Returns:
        DeployOutput (a failed group is logged and listed in errors; the other groups still run).
    """
    t_all = time.perf_counter()
    groups = [g for g in GROUPS if g in groups]
    ctx = DeployContext(ds, scheme, i, cfg, hcfg, use_sp=any(g in SP_GROUPS for g in groups))
    errors: list[dict[str, object]] = []
    head = {"dataset": ds.name, "scheme": scheme, "deploy": i}
    results: list[tuple[str, MethodResult]] = []
    group_sec: dict[str, float] = {}
    try:
        ctx.prepare(needed_pieces(groups))
    except _GROUP_ERRORS as exc:
        logger.exception("%s %s #%d: setup failed", ds.name, scheme, i)
        errors.append({**head, "group": "setup", "error": repr(exc)})
        groups = []
    for g in groups:
        t0 = time.perf_counter()
        try:
            res = GROUP_RUNNERS[g](ctx)
        except _GROUP_ERRORS as exc:
            logger.exception("%s %s #%d: group %s failed", ds.name, scheme, i, g)
            errors.append({**head, "group": g, "error": repr(exc)})
            continue
        group_sec[g] = time.perf_counter() - t0
        results.extend((g, r) for r in res)
    deploy = {**_deploy_info(ctx), "groups": " ".join(groups),
              **{f"sec_setup_{k}": v for k, v in ctx.sec.items() if k != "prep_fx"},
              **{f"sec_group_{g}": s for g, s in group_sec.items()}}
    if "prep_fx" in ctx.sec:
        deploy["sec_prep_fx"] = ctx.sec["prep_fx"]
    metrics: list[dict[str, object]] = []
    flag = ctx.gamma.flag if ctx.has("gamma") else np.zeros(ctx.unobs.size, dtype=bool)
    loc_cols: dict[str, np.ndarray] = {}
    for g, r in results:
        m, loc_cov = evaluate(r, flag, cfg.alpha)
        fin = {k: m.pop(k) for k in [k for k in m if k.endswith("cov_finite")]}  # after the uk_e7.py columns
        q = r.q
        metrics.append({**head, "predictor": r.predictor, "method": r.method, "score": r.score, **m,
                        "q_median": float(np.median(q)) if q is not None else float("nan"),
                        "share_targets_inf": float(np.mean(np.isinf(q))) if q is not None else float("nan"),
                        "sec_method": r.sec, **fin, "group": g, "n_test_times_used": int(r.keep.shape[0]),
                        **r.extra})
        loc_cols[f"cov__{r.predictor}__{r.method}__{r.score}"] = loc_cov
    site_cols: dict[str, object] = {**head, "sensor": ctx.unobs, "x_km": ctx.ds.xy[ctx.unobs, 0],
                                    "y_km": ctx.ds.xy[ctx.unobs, 1]}
    if ctx.has("gamma"):
        tg = ctx.gamma.tg
        site_cols.update({"d1_km": tg.d1, "log_d1": tg.phi_sph[:, 0], "log_d5": tg.phi_sph[:, 1],
                          "n_r": tg.phi_sph[:, 2], "n_dom": ctx.gamma.n_dom, "flag": flag})
    site_cols["n_pairs"] = ctx.keep.sum(axis=0) if groups else np.zeros(ctx.unobs.size, dtype=int)
    if ctx.has("prep_jx"):
        site_cols["n_pairs_jx"] = ctx.keep[ctx.prep_jx.test_rows].sum(axis=0)
    sites = pd.DataFrame({**site_cols, **loc_cols})
    deploy["sec_total"] = time.perf_counter() - t_all
    cov = " ".join(f"{r['method']}/{r['predictor']}/{r['score']} {r['cov']:.3f}" for r in metrics)
    logger.info("%s %s #%d |T|=%d |O|=%d flagged=%d | %s | setup %.1fs total %.1fs | cov %s", ds.name, scheme, i,
                ctx.unobs.size, ctx.obs.size, int(flag.sum()), " ".join(f"{g} {s:.1f}s" for g, s in group_sec.items()),
                sum(v for k, v in ctx.sec.items() if k != "prep_fx"), deploy["sec_total"], cov)
    return DeployOutput(metrics=metrics, sites=sites, deploy=deploy, failures=errors)


# ----------------------------------------------------------------------------- timing report


def _means(td: pd.DataFrame, col: str) -> dict[str, float]:
    """Mean of a timing column per dataset (deployments where it was measured)."""
    if col not in td.columns:
        return {}
    s = td.groupby("dataset")[col].mean()
    return {str(k): float(v) for k, v in s.items() if np.isfinite(v)}


def _deploy_seconds(dataset: str, groups: list[str], gsec: dict[str, dict[str, float]],
                    psec: dict[str, dict[str, float]]) -> float | None:
    """Projected seconds of one deployment running the given groups in one worker (None if a group is unmeasured)."""
    total = 0.0
    for g in groups:
        v = gsec.get(g, {}).get(dataset)
        if v is None:
            return None
        total += v
    return total + sum(psec.get(p, {}).get(dataset, 0.0) for p in needed_pieces(groups))


def write_timing(out_dir: Path, rows: pd.DataFrame, timing: pd.DataFrame, plan: tuple[WorkerSpec, ...]) -> None:
    """Write timing.md: seconds per method, group and setup piece, and the projected CPU hours of the full run.

    Args:
        out_dir: Output directory.
        rows: metrics.csv rows so far.
        timing: One row per deployment (deploy.csv: sec_setup_*, sec_group_*).
        plan: Worker plan to project.
    """
    names = [d for d in DATASETS if d in set(timing["dataset"])]
    n_dep = timing.groupby("dataset").size().to_dict()
    gsec = {g: _means(timing, f"sec_group_{g}") for g in GROUPS}
    psec = {p: _means(timing, f"sec_setup_{p}") for p in SETUP_ORDER}
    head = "| | " + " | ".join(f"{d} ({n_dep[d]})" for d in names) + " |"
    sep = "|---|" + "---:|" * len(names)

    def cell(v: float | None, digits: int = 2) -> str:
        return "–" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"

    lines = [
        "# E7 heavy methods: seconds per deployment and the full-run projection (script-generated)", "",
        (f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from {len(timing)} deployments of this worker "
         "(single process, BLAS 1 thread); columns give the dataset and the number of deployments measured."),
        ("- Method seconds: calibration plus intervals of that method alone (lscp_jx and lscp_jx_dist include the "
         "shared JX preparation). Group seconds: wall time of the group after the shared setup. Setup pieces are "
         "built once per deployment and worker."), "",
        "## 1. Seconds per method and deployment", "", head.replace("| |", "| method / predictor / score |"), sep,
    ]
    meth = rows.groupby(["method", "predictor", "score", "dataset"])["sec_method"].mean()
    order = [m for g in GROUPS for m in GROUP_METHODS[g]]
    for (m, p, s) in sorted({k[:3] for k in meth.index}, key=lambda k: (order.index(k[0]), k[1], k[2])):
        lines.append(f"| {m} / {p} / {s} | " + " | ".join(cell(meth.get((m, p, s, d))) for d in names) + " |")
    lines += ["", "## 2. Seconds per group and deployment (after setup)", "",
              head.replace("| |", "| group |"), sep]
    for g in GROUPS:
        if gsec[g]:
            lines.append(f"| {g} | " + " | ".join(cell(gsec[g].get(d)) for d in names) + " |")
    lines += ["", "## 3. Shared setup pieces (seconds per deployment)", "", head.replace("| |", "| piece |"), sep]
    for p in SETUP_ORDER:
        if psec[p]:
            lines.append(f"| {p} | " + " | ".join(cell(psec[p].get(d)) for d in names) + " |")
    lines += ["", "## 4. Full run: deployments (3 hold-outs x cap) and CPU hours per group", "",
              "| group | dataset | deployments | CPU h (group only) | CPU h (group alone in a worker, with setup) |",
              "|---|---|---:|---:|---:|"]
    total_group = 0.0
    for g in GROUPS:
        for d, cap in GROUP_CAPS[g].items():
            n = 3 * cap
            v = gsec[g].get(d)
            alone = _deploy_seconds(d, [g], gsec, psec)
            if v is not None:
                total_group += n * v / 3600
            lines.append(f"| {g} | {d} | {n} | {cell(None if v is None else n * v / 3600)} | "
                         f"{cell(None if alone is None else n * alone / 3600)} |")
    lines += ["", f"Sum of the group-only hours (measured cells): {total_group:.1f} CPU h.", "",
              "## 5. Worker plan (code/run_e7_heavy.sh) and projected hours", "",
              "| worker | arguments | deployments | CPU h | unmeasured |", "|---|---|---:|---:|---|"]
    for w in plan:
        hours, n_runs, missing = 0.0, 0, set()
        for d in w.datasets:
            for i in range(w.deploy_start, w.deploy_end):
                act = active_groups(d, i, w.groups)
                if not act:
                    continue
                v = _deploy_seconds(d, act, gsec, psec)
                n_runs += 3
                if v is None:
                    missing.add(d)
                else:
                    hours += 3 * v / 3600
        lines.append(f"| {w.name} | `{w.args()}` | {n_runs} | {hours:.1f} | {', '.join(sorted(missing)) or '–'} |")
    lines += ["", "Setup pieces not measured here (e.g. target_ok when the predictions were built) count as 0 s.", ""]
    (out_dir / "timing.md").write_text("\n".join(lines))


# ----------------------------------------------------------------------------- outputs and main


def _environment(data_dir: Path, names: list[str]) -> dict[str, object]:
    """Versions, BLAS threads and sha256 of the inputs."""
    hashes = {}
    for name in names:
        for path in (data_dir / "clean" / f"{name}.npz", data_dir / "clean" / f"{name}_road.npz"):
            if path.exists():
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    pools = [{k: d.get(k) for k in ("user_api", "internal_api", "num_threads", "version")} for d in threadpool_info()]
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__,
        "threadpools": pools, "env": {k: os.environ.get(k) for k in ENV_THREADS}, "clean_npz_sha256": hashes,
        "load_at_start": os.getloadavg(),
    }


SEEDS = {
    "deployment, times, LR, SCP-a pool, Gamma": "e7_common (gate-1 seeds, e7-lr, e7-scp-a, e7-gamma, e7-gamma-kmeans)",
    "snapshot split at time t": 'stable_seed("e7-snap", dataset, scheme, deploy, t), one generator per time',
    "sLSCP cross-validation times": 'stable_seed("e7-snap-eta", dataset, scheme, deploy)',
    "CondConf sample (SCP-a pool / Gamma sub-pool)": 'stable_seed("e7-condconf" / "e7-condconf-gamma", ...)',
    "LSCP-JX sample draw and forests": 'stable_seed("e7-lscp-jx", dataset, scheme, deploy)',
    "LSCP-JX test times": 'stable_seed("e7-lscp-jx-test", dataset, scheme, deploy)',
    "Gamma sub-pool of fx (units, then times)": 'stable_seed("e7-fx-gamma", dataset, scheme, deploy)',
    "ClusterCP k-means": 'stable_seed("e7-clustercp", dataset, scheme, deploy) % 2**31',
}


def write_outputs(
    out_dir: Path, metrics: list[dict[str, object]], sites: list[pd.DataFrame], deploys: list[dict[str, object]],
    failures: list[dict[str, object]],
) -> None:
    """Rewrite metrics.csv, sites.csv, deploy.csv, timing.md and failures.csv (the file names of code/uk_e7.py)."""
    df = pd.DataFrame(metrics)
    _write_csv(df, out_dir / "metrics.csv")
    if sites:
        _write_csv(pd.concat(sites, ignore_index=True), out_dir / "sites.csv", float_format="%.6g")
    if failures:
        _write_csv(pd.DataFrame(failures), out_dir / "failures.csv")
    if deploys:
        dep = pd.DataFrame(deploys)
        _write_csv(dep, out_dir / "deploy.csv")  # last of the CSVs: it marks what is done
        if metrics:
            write_timing(out_dir, df, dep, WORKER_PLAN)


def _write_csv(df: pd.DataFrame, path: Path, float_format: str | None = None) -> None:
    """Write df without index to path.tmp, then rename it to path (an interrupted write leaves the old file)."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, float_format=float_format)
    os.replace(tmp, path)


def _done_mask(df: pd.DataFrame, done: set[tuple[str, str, int]]) -> np.ndarray:
    """True for the rows of df whose (dataset, scheme, deploy) is in done."""
    keys = zip(df["dataset"].astype(str), df["scheme"].astype(str), df["deploy"].astype(int))
    return np.fromiter((k in done for k in keys), dtype=bool, count=len(df))


def load_previous(
    out_dir: Path,
) -> tuple[set[tuple[str, str, int]], list[dict[str, object]], list[pd.DataFrame], list[dict[str, object]],
           list[dict[str, object]]]:
    """Read the outputs of an interrupted run for --resume.

    Args:
        out_dir: Output directory of the interrupted run.

    Returns:
        (done, metrics, sites, deploys, failures): the keys in deploy.csv and the rows of those deployments only
        (rows of a deployment whose deploy row was never written are dropped); empty if there is no deploy.csv.
    """
    if not (out_dir / "deploy.csv").exists():
        return set(), [], [], [], []
    dep = pd.read_csv(out_dir / "deploy.csv")
    done = {(str(r.dataset), str(r.scheme), int(r.deploy)) for r in dep.itertuples()}
    met = pd.read_csv(out_dir / "metrics.csv")
    sit = pd.read_csv(out_dir / "sites.csv")
    sites = [sit.loc[_done_mask(sit, done)].reset_index(drop=True)]
    failures: list[dict[str, object]] = []
    if (out_dir / "failures.csv").exists():
        fail = pd.read_csv(out_dir / "failures.csv")
        failures = fail.loc[_done_mask(fail, done)].to_dict("records")
    return done, met.loc[_done_mask(met, done)].to_dict("records"), sites, dep.to_dict("records"), failures


def retime(run_dirs: list[Path]) -> None:
    """Rewrite timing.md of finished runs from their metrics.csv and deploy.csv (e.g. after editing WORKER_PLAN).

    Several directories (the workers of one run) are pooled and the report goes to the first one.

    Args:
        run_dirs: Output directories of uk_e7_heavy.py.
    """
    rows = pd.concat([pd.read_csv(d / "metrics.csv") for d in run_dirs], ignore_index=True)
    td = pd.concat([pd.read_csv(d / "deploy.csv") for d in run_dirs], ignore_index=True)
    write_timing(run_dirs[0], rows, td, WORKER_PLAN)


def main() -> None:
    """Parse arguments, run the deployments and write the outputs after every block (and every FLUSH_SECONDS)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retime", type=Path, nargs="+",
                        help="only rewrite timing.md of these finished run directories (pooled) and exit")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--deploy-start", type=int, default=0, help="first deployment (inclusive)")
    parser.add_argument("--deploy-end", type=int, default=100,
                        help="end of the deployment range (exclusive); each group also stops at its cap")
    parser.add_argument("--method-set", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    parser.add_argument("--resume", action="store_true",
                        help="allow an existing --out-dir and skip the deployments already in its deploy.csv")
    args = parser.parse_args()
    if args.retime:
        retime(args.retime)
        return
    if args.data_dir is None or args.out_dir is None or args.log_file is None:
        parser.error("--data-dir, --out-dir and --log-file are required unless --retime is given")
    if args.deploy_end <= args.deploy_start:
        parser.error("--deploy-end must exceed --deploy-start")
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()])
    cfg, hcfg = ec.E7Config(), HeavyConfig()
    command = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    snapshot = {
        "config": dataclasses.asdict(cfg), "heavy": dataclasses.asdict(hcfg), "argv": sys.argv, "command": command,
        "groups": args.method_set, "group_methods": GROUP_METHODS, "group_caps": GROUP_CAPS, "seeds": SEEDS,
        "deploy_range": [args.deploy_start, args.deploy_end], "environment": _environment(args.data_dir, args.datasets),
        "notes": {
            "deploy_end": "exclusive; a group runs deployment i only if i < its cap for the dataset",
            "sec_method": "calibration plus intervals of the method alone; shared setup in sec_setup_*",
            "score": "abs/norm for pooled methods; 'abs' for the snapshot family (own whitened/standardised scores)",
            "flag": "n_dom < 9: distinct Gamma sensors whose raw (log d1, log d5, -n_r) all >= the target's",
        },
    }
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():  # only with --resume: keep the first run's snapshot
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(snapshot, indent=2, default=str))
    logger.info("E7 heavy -> %s; datasets %s; schemes %s; deployments [%d, %d); groups %s", args.out_dir,
                args.datasets, args.schemes, args.deploy_start, args.deploy_end, args.method_set)
    done: set[tuple[str, str, int]] = set()
    metrics: list[dict[str, object]] = []
    sites: list[pd.DataFrame] = []
    deploys: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    if args.resume:
        done, metrics, sites, deploys, failures = load_previous(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    for name in args.datasets:
        ds = ec.load(args.data_dir, name, cfg)
        logger.info("%s loaded: steps=%d sensors=%d r_sph=%.3f km", name, *ds.values.shape, ds.r_sph)
        for scheme in args.schemes:
            ran = False
            last_write = time.monotonic()
            for i in range(args.deploy_start, args.deploy_end):
                groups = active_groups(name, i, args.method_set)
                if not groups or (name, scheme, i) in done:
                    continue
                out = run_deployment(ds, scheme, i, cfg, hcfg, groups)
                metrics.extend(out.metrics)
                sites.append(out.sites)
                deploys.append(out.deploy)
                failures.extend(out.failures)
                ran = True
                if time.monotonic() - last_write >= FLUSH_SECONDS:
                    write_outputs(args.out_dir, metrics, sites, deploys, failures)
                    last_write = time.monotonic()
            if ran:
                write_outputs(args.out_dir, metrics, sites, deploys, failures)
    logger.info("done: %d metric rows, %d deployments, %d failures -> %s", len(metrics), len(deploys), len(failures),
                args.out_dir)


if __name__ == "__main__":
    main()
