"""E7 worker, cheap methods: every deployment of the given datasets, hold-out schemes and index range.

Specification: plan/E7_design.md sections 2, 3 (with 3.5), 4.1 (the methods without *), 4.1b and 5; the dominance
rule of calibratability in plan/theory_P1-P3.md section 4.3b. Per deployment (the gate-1 deployment and times):

* LR, the local and the global semivariogram (KRG uses local), the floor eps of sigma_hat (train window);
* the per-time pools a, b, c of the common practice; Gamma (250 static masks), the pseudo-units, the matching in the
  standardised configuration space (Ours-M: the 200 nearest units, of which the first 50 / 100 / 200 are used;
  Ours-PAC: the nearest unit of each sensor, up to 50; the separated variant at d = r_sph of the dataset); the
  residuals of the used pseudo-units at the calibration times; the target predictions at the test times;
* calibratability, only geometry: n_dom(v) = distinct O sensors with a pseudo-unit that is at least as sparse as v
  in all three raw components (log d1, log d5, -n_r); flag = n_dom < 9 (the default). The two-sided flag D_k > tau,
  the A2 one-sided flag D_k+ > tau+ (k_u = 100), D_k and D_k+ are recorded as diagnostics;
* methods on all four predictors (IDW, kNN, LR, KRG): scp_a (abs, norm), scp_b, scp_c (abs); geocp_alg1,
  geocp_atom (abs; bandwidth by leave-one-sensor-out cross-validation on 5,000 pool-a residuals, grid unit = the
  median nearest-neighbour distance inside O); omnist, clustercp (abs, norm); cpmda_radius (abs; see
  cpmda_plan); ours_m50, ours_m (k_u = 100), ours_m200 (abs) and ours_m (norm); ours_pac (abs, norm);
  ours_pac_sep (abs); for deployments below --variants-upto also ours_m_xmech and ours_pac_xmech (abs, LR and KRG
  only; Gamma without the masks of the hold-out's own mechanism);
* metrics of design section 5 on all, on calibratable and on flagged targets (evaluate).

The readings of T are used only for evaluation. Every new random draw uses stable_seed with a name that starts with
"e7-" (deployments, times, LR, pools and Gamma reuse the seeds of code/e7_common.py).

Outputs in --out-dir (rewritten after every dataset x scheme block and, inside a block, after the first deployment
that ends FLUSH_SECONDS or more after the last write; every CSV is written to a .tmp file and renamed, deploy.csv
last, so --resume drops metrics and sites rows of deployments missing from deploy.csv): config.json (settings,
arguments, environment, sha256 of inputs and code; a resumed run keeps it and writes config.resume_<time>.json);
metrics.csv (one row per deployment x predictor x method x score; key dataset, scheme,
deploy, predictor, method, score); sites.csv (one row per deployment x target: geometry, flags, diagnostics and the
time coverage of every predictor x method x score); deploy.csv (one row per deployment: semivariograms, thresholds,
flag shares, a_0, m, m_sep, block m*, seconds per step, gate-1 check); timing.md (seconds per step and the
projection to the planned full run with a 4-worker split); failures.csv if a deployment failed.

Run (from the project root; one worker, BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/uk_e7.py --data-dir data --out-dir runs/e7_smoke_$STAMP \
    --log-file logs/e7_smoke_$STAMP.log --datasets aqi36 aqi437 metr_la pems_bay --deploy-start 0 \
    --deploy-end 2 --variants-upto 2 > logs/e7_smoke_$STAMP.out 2>&1 &
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import platform
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_info

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7_common as ec
import e7_opponents as eop
import e7_ours as eo
from uk_core import split_conformal_q
from uk_gate1 import Dataset, stable_seed

__all__ = [
    "CPMDA_LEVELS",
    "K_U_GRID",
    "PLAN_DEPLOYS",
    "CpmdaPlan",
    "DeploymentResult",
    "cpmda_halfwidths",
    "cpmda_levels",
    "cpmda_plan",
    "cpmda_times",
    "dominance_count",
    "evaluate",
    "expected_methods",
    "main",
    "plan_workers",
    "reuse_unit_residuals",
    "run_deployment",
    "write_outputs",
    "write_timing",
]

logger = logging.getLogger(__name__)

SCHEMES = ("random", "cluster", "isolated")
PLAN_DEPLOYS = {"aqi36": 300, "aqi437": 300, "metr_la": 150, "pems_bay": 150}  # per scheme (design 2, task)
PLAN_VARIANTS = 100  # Gamma-without-own-mechanism variants on the first 100 deployments
K_U_GRID = (50, 100, 200)
K_U_MAIN = 100  # design 3.5 item 7
CPMDA_LEVELS = 8  # radii = the 1/8, ..., 8/8 quantiles of rho_v
CPMDA_TIMES = 500
CPMDA_MIN_SENSORS = 9
GEOCP_CV_SAMPLES = 5000
XMECH_PREDICTORS = ("lr", "krg")
SPARSE_SIGN = np.array([1.0, 1.0, -1.0])
KEY = ["dataset", "scheme", "deploy"]
METRIC_KEY = [*KEY, "predictor", "method", "score"]
FLUSH_SECONDS = 600.0  # inside a block, rewrite the outputs at the first deployment end this long after the last write
STAGES = ("fit", "pools", "gamma_match", "calibratability", "unit_residuals", "targets", "cpmda", "intervals",
          "xmech", "evaluate", "total")
ENV_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")
GATE1_CSVS = ("runs/gate1_20261109_0945/w1/deploy_level.csv", "runs/gate1_20261109_0945/w2/deploy_level.csv")
CODE_FILES = ("uk_e7.py", "e7_common.py", "e7_ours.py", "e7_opponents.py", "uk_core.py", "uk_gate1.py")
HalfKey = tuple[str, str, str]  # (predictor, method, score)


def expected_methods(with_variants: bool) -> set[HalfKey]:
    """Every (predictor, method, score) a deployment produces.

    Args:
        with_variants: Whether the Gamma-without-own-mechanism variants are run.

    Returns:
        The set of keys.
    """
    per = [("scp_a", "abs"), ("scp_a", "norm"), ("scp_b", "abs"), ("scp_c", "abs"), ("geocp_alg1", "abs"),
           ("geocp_atom", "abs"), ("omnist", "abs"), ("omnist", "norm"), ("clustercp", "abs"), ("clustercp", "norm"),
           ("cpmda_radius", "abs"), ("ours_m50", "abs"), ("ours_m", "abs"), ("ours_m200", "abs"), ("ours_m", "norm"),
           ("ours_pac", "abs"), ("ours_pac", "norm"), ("ours_pac_sep", "abs")]
    out = {(p, m, s) for p in ec.PREDICTORS for m, s in per}
    if with_variants:
        out |= {(p, m, "abs") for p in XMECH_PREDICTORS for m in ("ours_m_xmech", "ours_pac_xmech")}
    return out


# ----------------------------------------------------------------------------- calibratability: dominance count


def dominance_count(
    phi_targets: np.ndarray, phi_pool: np.ndarray, pool_sensor: np.ndarray, chunk: int = 128
) -> np.ndarray:
    """n_dom(v): distinct sensors with a pseudo-unit at least as sparse as v in all three components.

    The raw configurations (log d1, log d5, n_r) (not standardised) are put in sparse order
    z = (log d1, log d5, -n_r); u dominates v when z_u >= z_v in every component (ties count). Theorem 3.3(a) needs
    ceil(1/delta) - 1 such sensors (9 for delta = 0.1).

    Args:
        phi_targets: (n_t, 3) raw configurations of the targets.
        phi_pool: (N_u, 3) raw configurations of the pseudo-units.
        pool_sensor: (N_u,) own sensor of every pseudo-unit.
        chunk: Targets per block.

    Returns:
        (n_t,) int counts.
    """
    zt = np.asarray(phi_targets, dtype=np.float64) * SPARSE_SIGN
    zp = np.asarray(phi_pool, dtype=np.float64) * SPARSE_SIGN
    out = np.zeros(zt.shape[0], dtype=int)
    if zp.shape[0] == 0 or zt.shape[0] == 0:
        return out
    sensor = np.asarray(pool_sensor)
    order = np.argsort(sensor, kind="stable")
    s_sorted = sensor[order]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    zp = zp[order]
    for c0 in range(0, zt.shape[0], chunk):
        dom = np.all(zp[None, :, :] >= zt[c0 : c0 + chunk, None, :], axis=2)
        out[c0 : c0 + chunk] = np.logical_or.reduceat(dom, starts, axis=1).sum(axis=1)
    return out


# ----------------------------------------------------------------------------- CP-MDA-radius


@dataclass(frozen=True)
class CpmdaPlan:
    """CP-MDA-radius masks of one deployment (design 4.1, the mapping of Zaffran et al. that we made).

    Attributes:
        levels: (L,) distinct radii in km, increasing: the 1/8, 2/8, ..., 8/8 quantiles of rho_v = d1(v, O).
        level_of: (n_t,) level of every target: the smallest radius not below its rho_v.
        masks: Distinct static masks {j} plus the O sensors closer than the radius to j (GammaMasks; the type codes
            are unused); identical masks of one sensor at several radii are kept once.
        own: (n_masks,) the sensor j of every mask (its only pseudo-unit that is used).
        unit_ids: (n_masks,) canonical pseudo-unit id (ec.unit_index order) of (j, mask).
        level_masks: Per level, the masks of the sensors j with a context of at least k + 1 sensors.
        n_skipped: (L,) sensors j skipped at each level (context smaller than k + 1).
    """

    levels: np.ndarray
    level_of: np.ndarray
    masks: ec.GammaMasks
    own: np.ndarray
    unit_ids: np.ndarray
    level_masks: tuple[np.ndarray, ...]
    n_skipped: np.ndarray


def cpmda_levels(rho: np.ndarray, n_levels: int = CPMDA_LEVELS) -> tuple[np.ndarray, np.ndarray]:
    """Radius levels (distinct 1/n, ..., n/n quantiles of rho) and the level of every target.

    Args:
        rho: (n_t,) d1(v, O) of the targets (km).
        n_levels: Number of quantile levels.

    Returns:
        (levels, level_of): the distinct radii, increasing, and for every target the index of the smallest radius
        not below its rho.

    Raises:
        ValueError: If there is no target.
        RuntimeError: If a target would get a radius below its rho (cannot happen: the last level is max rho).
    """
    rho = np.asarray(rho, dtype=np.float64)
    if rho.size == 0:
        raise ValueError("CP-MDA-radius needs at least one target")
    levels = np.unique(np.quantile(rho, np.arange(1, n_levels + 1) / n_levels))
    level_of = np.searchsorted(levels, rho, side="left")
    if np.any(level_of >= levels.size) or np.any(levels[np.minimum(level_of, levels.size - 1)] < rho):
        raise RuntimeError("a CP-MDA radius level is below the target's d1")
    return levels, level_of


def cpmda_plan(
    ds: Dataset, obs: np.ndarray, rho: np.ndarray, cfg: ec.E7Config, n_levels: int = CPMDA_LEVELS
) -> CpmdaPlan:
    """Masks of CP-MDA-radius: for every radius level and O sensor j, mask {j} and every O sensor closer than it.

    The unit of a mask is (j, mask), predicted from O minus the mask (static over the calibration times); j is
    skipped at a level when the context would have fewer than k + 1 sensors.

    Args:
        ds: Dataset (only the spherical distance matrix is used).
        obs: Observed sensors O (sorted).
        rho: (n_t,) d1(v, O) of the targets (km).
        cfg: E7 settings (k).
        n_levels: Number of quantile levels.

    Returns:
        CpmdaPlan.
    """
    levels, level_of = cpmda_levels(rho, n_levels)
    obs = np.asarray(obs, dtype=int)
    n_o = obs.size
    d_oo = ds.dist[np.ix_(obs, obs)]
    index: dict[tuple[int, bytes], int] = {}
    masks: list[np.ndarray] = []
    own: list[int] = []
    level_masks: list[np.ndarray] = []
    skipped: list[int] = []
    for rad in levels:
        ids: list[int] = []
        n_skip = 0
        for jj in range(n_o):
            pos = np.union1d(np.flatnonzero(d_oo[jj] < rad), [jj]).astype(int)
            if n_o - pos.size < cfg.k + 1:
                n_skip += 1
                continue
            key = (jj, pos.tobytes())
            if key not in index:
                index[key] = len(masks)
                masks.append(obs[pos])
                own.append(int(obs[jj]))
            ids.append(index[key])
        level_masks.append(np.asarray(ids, dtype=int))
        skipped.append(n_skip)
    n_m = len(masks)
    gm = ec.GammaMasks(
        masks=tuple(masks), types=np.zeros(n_m, dtype=int), within=np.arange(n_m, dtype=int),
        fracs=np.array([m.size / n_o for m in masks], dtype=np.float64), n_clusters=np.full(n_m, -1, dtype=int),
    )
    offsets = np.concatenate([[0], np.cumsum(gm.sizes())[:-1]]).astype(int) if n_m else np.zeros(0, dtype=int)
    unit_ids = offsets + np.array([np.searchsorted(m, j) for m, j in zip(masks, own, strict=True)], dtype=int)
    return CpmdaPlan(levels=levels, level_of=level_of, masks=gm, own=np.asarray(own, dtype=int),
                     unit_ids=unit_ids.astype(int), level_masks=tuple(level_masks),
                     n_skipped=np.asarray(skipped, dtype=int))


def cpmda_times(ts_cal: np.ndarray, seed_parts: tuple[object, ...], n_times: int = CPMDA_TIMES) -> np.ndarray:
    """The calibration times of CP-MDA-radius: n_times of ts_cal, seed stable_seed("e7-cpmda-times", *seed_parts).

    Args:
        ts_cal: Calibration times.
        seed_parts: (dataset, scheme, deployment).
        n_times: Number of times drawn (all if ts_cal is shorter).

    Returns:
        Sorted times.
    """
    rng = np.random.default_rng(stable_seed("e7-cpmda-times", *seed_parts))
    return np.sort(rng.choice(ts_cal, size=min(n_times, ts_cal.size), replace=False))


def cpmda_halfwidths(
    scores: np.ndarray, plan: CpmdaPlan, alpha: float, min_sensors: int = CPMDA_MIN_SENSORS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CP-MDA-radius half-widths: per level, split conformal on the pooled (j, time) scores of its valid sensors.

    Args:
        scores: (n_masks, n_times) scores of the plan's units in mask order (NaN invalid).
        plan: CpmdaPlan.
        alpha: Miscoverage level.
        min_sensors: Fewer sensors j with a valid score give an infinite half-width.

    Returns:
        (q_target, q_level, n_valid): half-width of every target, of every level, and the number of sensors j with
        at least one valid score at every level.
    """
    nl = plan.levels.size
    q_level = np.full(nl, np.inf)
    n_valid = np.zeros(nl, dtype=int)
    for lv, rows in enumerate(plan.level_masks):
        s = np.asarray(scores[rows], dtype=np.float64)
        ok = ~np.isnan(s)
        n_valid[lv] = int(ok.any(axis=1).sum()) if rows.size else 0
        if n_valid[lv] >= min_sensors:
            q_level[lv] = split_conformal_q(s[ok], alpha)
    return q_level[plan.level_of], q_level, n_valid


# ----------------------------------------------------------------------------- residual reuse (variants)


def reuse_unit_residuals(
    ds: Dataset, obs: np.ndarray, masks_old: ec.GammaMasks, ids_old: np.ndarray, ur_old: ec.UnitResiduals,
    masks_new: ec.GammaMasks, ids_new: np.ndarray, ts: np.ndarray, cfg: ec.E7Config, beta: np.ndarray,
    cov: ec.CovParams, *, eps: float,
) -> tuple[ec.UnitResiduals, int]:
    """Residuals of pseudo-units of masks_new, copied where the same (sensor, mask) was computed in ur_old.

    A pseudo-unit's residuals depend only on its sensor, its mask and the times, so a unit of an identical mask
    (the excluded-type pool shares most masks with the full pool) is copied; the rest is computed with
    ec.unit_residuals.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        masks_old: Masks of the computed residuals.
        ids_old: Unit ids (masks_old canonical order) of the rows of ur_old.
        ur_old: Computed residuals.
        masks_new: Masks of the wanted units.
        ids_new: Wanted unit ids (masks_new canonical order).
        ts: Times of ur_old (the calibration times).
        cfg: E7 settings.
        beta: LR coefficients.
        cov: KRG covariance parameters.
        eps: Floor of sigma_hat.

    Returns:
        (UnitResiduals with rows in the order of ids_new, number of copied rows).
    """
    key_old = {m.tobytes(): k for k, m in enumerate(masks_old.masks)}
    sizes_old = masks_old.sizes()
    off_old = np.concatenate([[0], np.cumsum(sizes_old)]).astype(int)
    row_old = np.full(int(off_old[-1]), -1, dtype=int)
    row_old[np.asarray(ids_old, dtype=int)] = np.arange(len(ids_old))
    sens_new, mask_new = ec.unit_index(masks_new)
    ids_new = np.asarray(ids_new, dtype=int)
    src = np.full(ids_new.size, -1, dtype=int)
    for r, uid in enumerate(ids_new):
        k_old = key_old.get(masks_new.masks[mask_new[uid]].tobytes())
        if k_old is not None:
            src[r] = row_old[off_old[k_old] + int(np.searchsorted(masks_old.masks[k_old], sens_new[uid]))]
    hit = src >= 0
    fresh = ec.unit_residuals(ds, obs, masks_new, ids_new[~hit], ts, cfg, beta, cov, eps=eps)
    res = {p: np.empty((ids_new.size, ts.size), dtype=np.float32) for p in ec.PREDICTORS}
    sig = np.empty((ids_new.size, ts.size), dtype=np.float32)
    for p in ec.PREDICTORS:
        res[p][hit] = ur_old.residuals[p][src[hit]]
        res[p][~hit] = fresh.residuals[p]
    sig[hit] = ur_old.sigma[src[hit]]
    sig[~hit] = fresh.sigma
    return ec.UnitResiduals(residuals=res, sigma=sig), int(hit.sum())


# ----------------------------------------------------------------------------- metrics


def evaluate(
    abs_err: np.ndarray, keep: np.ndarray, hw: np.ndarray, alpha: float, flagged: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    """Metrics of half-widths in the original units on all, calibratable and flagged targets (design 5).

    Args:
        abs_err: (n_times, n_targets) absolute test errors (anything where keep is False).
        keep: (n_times, n_targets) valid test pairs (reading present and a valid neighbour).
        hw: (n_times, n_targets) half-widths in the original units (inf: covered, infinite width).
        alpha: Miscoverage level of the interval score.
        flagged: (n_targets,) True where the target is flagged as not calibratable.

    Returns:
        (metrics, loc_cov): for the prefixes "" (all targets), "cal_" and "flag_": targets with a valid pair,
        valid pairs (n_test_pairs for all), pooled coverage, locations with time coverage >= 90% (count and
        share), P10 of the location coverage, mean width 2h (inf if a pair is infinite) and its finite part,
        share of infinite pairs, mean Winkler interval score (inf if a pair is infinite) and its finite part; and
        the time coverage of every target (NaN without a valid pair).
    """
    n_t = keep.shape[1]
    keep = np.asarray(keep, dtype=bool)
    err = np.where(keep, abs_err, 0.0)
    h = np.where(keep, hw, 0.0)
    covered = keep & (err <= h)
    n_pairs = keep.sum(axis=0)
    loc_cov = np.full(n_t, np.nan)
    has = n_pairs > 0
    loc_cov[has] = covered.sum(axis=0)[has] / n_pairs[has]
    isc = eop.interval_score(err, h, alpha)
    fin = keep & np.isfinite(hw)
    out: dict[str, float] = {}
    nan = float("nan")
    for prefix, sel in (("", np.ones(n_t, dtype=bool)), ("cal_", ~flagged), ("flag_", np.asarray(flagged))):
        kp, fp = keep[:, sel], fin[:, sel]
        n = int(kp.sum())
        lc = loc_cov[sel & has]
        n_inf = int((kp & ~fp).sum())
        out[f"{prefix}n_targets"] = int((sel & has).sum())
        out["n_test_pairs" if prefix == "" else f"{prefix}n_pairs"] = n
        out[f"{prefix}cov"] = float(covered[:, sel].sum() / n) if n else nan
        out[f"{prefix}n_loc90"] = int(np.sum(lc >= 0.9 - 1e-12))
        out[f"{prefix}share_loc90"] = float(np.mean(lc >= 0.9 - 1e-12)) if lc.size else nan
        out[f"{prefix}loc_cov_p10"] = float(np.quantile(lc, 0.1)) if lc.size else nan
        out[f"{prefix}width"] = math.inf if n_inf else (float(2.0 * h[:, sel][kp].mean()) if n else nan)
        out[f"{prefix}width_finite"] = float(2.0 * h[:, sel][fp].mean()) if fp.any() else nan
        out[f"{prefix}share_pairs_inf"] = float(n_inf / n) if n else nan
        out[f"{prefix}is_mean"] = math.inf if n_inf else (float(isc[:, sel][kp].mean()) if n else nan)
        out[f"{prefix}is_finite"] = float(isc[:, sel][fp].mean()) if fp.any() else nan
    return out, loc_cov


# ----------------------------------------------------------------------------- one deployment


@dataclass(frozen=True)
class DeploymentResult:
    """Outputs of one deployment.

    Attributes:
        metrics: One dict per predictor x method x score (metrics.csv).
        sites: One row per target (sites.csv).
        deploy: One dict for the deployment (deploy.csv).
        q: Half-width of every target in score units per (predictor, method, score).
    """

    metrics: list[dict[str, object]]
    sites: pd.DataFrame
    deploy: dict[str, object]
    q: dict[HalfKey, np.ndarray]


def _rows(row_of: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Map pseudo-unit ids (-1 padded) to residual rows, keeping -1."""
    return np.where(idx >= 0, row_of[np.maximum(idx, 0)], -1)


def _gate1_check(
    gate1: dict[tuple[str, str, int], tuple[int, float, float]] | None, key: tuple[str, str, int], n_t: int,
    mae_idw: float, cov_b_idw: float,
) -> dict[str, object]:
    """Columns of the identity check against gate check 1 (same T, same times, same SCP-b coverage of IDW)."""
    if gate1 is None or key not in gate1:
        return {"gate1_n_unobserved": np.nan, "gate1_mae_idw": np.nan, "gate1_cov_b_idw": np.nan, "gate1_match": None}
    g_n, g_mae, g_cov = gate1[key]
    match = bool(g_n == n_t and math.isclose(g_mae, mae_idw, rel_tol=1e-9, abs_tol=1e-9)
                 and math.isclose(g_cov, cov_b_idw, rel_tol=1e-9, abs_tol=1e-9))
    if not match:
        logger.warning("%s %s #%d differs from gate check 1: |T| %d / %d, IDW MAE %.9f / %.9f, SCP-b IDW cov "
                       "%.6f / %.6f", *key, n_t, g_n, mae_idw, g_mae, cov_b_idw, g_cov)
    return {"gate1_n_unobserved": g_n, "gate1_mae_idw": g_mae, "gate1_cov_b_idw": g_cov, "gate1_match": match}


def run_deployment(
    ds: Dataset, scheme: str, i: int, cfg: ec.E7Config,
    gate1: dict[tuple[str, str, int], tuple[int, float, float]] | None, with_variants: bool,
) -> DeploymentResult:
    """One deployment: all stages (timed), every cheap method, the metrics, the site rows and the deployment row.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme (random, cluster, isolated; also the excluded mask type of the variants).
        i: Deployment index.
        cfg: E7 settings (k_u = 100: D_k, tau, D_k+ and tau+ use it).
        gate1: {(dataset, scheme, deploy): (|T|, IDW test MAE, SCP-b IDW coverage)} of gate check 1, or None.
        with_variants: Whether to run the Gamma-without-own-mechanism variants.

    Returns:
        DeploymentResult.
    """
    sec: dict[str, float] = {}
    t_all = time.perf_counter()
    load1 = os.getloadavg()[0]
    t0 = t_all
    unobs, obs, frac, kc = ec.deployment(ds, scheme, i, cfg)
    ts_train, ts_cal, _ts_val, ts_test = ec.times(ds, obs, scheme, i, cfg)
    parts = (ds.name, scheme, i)
    beta = ec.train_lr(ds, obs, ts_train, cfg, parts)
    ev_l = ec.empirical_variogram(ds, obs, ts_train, cfg, "local")
    cov = ec.fit_semivariogram(ev_l, ds.name)
    ev_g = ec.empirical_variogram(ds, obs, ts_train, cfg, "global")
    cov_g = ec.fit_semivariogram(ev_g, ds.name)
    eps = ec.sigma_floor(ds, obs, ts_train, cfg)
    sec["fit"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    pools = ec.scp_pools(ds, obs, unobs, ts_cal, cfg, beta, cov, parts, eps=eps)
    sec["pools"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    masks = ec.gamma_masks(ds, obs, cfg, parts)
    units = ec.pseudo_units(ds, obs, masks, cfg)
    tg = ec.target_geometry(ds, obs, unobs, cfg)
    st = eo.Standardizer.fit(units.phi_sph)
    z_pool, z_t = st.transform(units.phi_sph), st.transform(tg.phi_sph)
    mt = eo.match_targets(z_t, z_pool, units.sensor, dataclasses.replace(cfg, k_u=max(K_U_GRID)))
    dk = mt.m_dist[:, cfg.k_u - 1].copy() if mt.m_dist.shape[1] >= cfg.k_u else np.full(unobs.size, np.inf)
    seed_tau = stable_seed("e7-tau", *parts)
    tau = eo.calib_threshold(z_pool, units.mask, cfg, seed_tau)
    ok_two_m, ok_two_pac = eo.calibratable_flags(dataclasses.replace(mt, dk=dk), tau, cfg)
    sep_idx, m_sep = eo.separated_pac(mt, units.sensor, unobs, ds.dist, ds.r_sph, cfg.m_max)
    sec["gamma_match"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    one = eo.calibratable_flags_onesided(z_t, z_pool, units.mask, mt.m, cfg, seed_tau)
    n_dom = dominance_count(tg.phi_sph, units.phi_sph, units.sensor)
    flagged = n_dom < cfg.m_min
    sec["calibratability"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    need = np.unique(np.concatenate([mt.m_idx.ravel(), mt.pac_idx[mt.pac_idx >= 0], sep_idx[sep_idx >= 0]]))
    ur = ec.unit_residuals(ds, obs, masks, need, ts_cal, cfg, beta, cov, eps=eps)
    row_of = np.full(len(units), -1, dtype=int)
    row_of[need] = np.arange(need.size)
    m_rows, pac_rows, sep_rows = row_of[mt.m_idx], _rows(row_of, mt.pac_idx), _rows(row_of, sep_idx)
    sec["unit_residuals"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sp = ec.predict_static(ds, unobs, obs, ts_test, cfg, beta, cov, eps=eps)
    keep = sp.ok & ds.valid[ts_test][:, unobs]
    y_t = ds.values[ts_test][:, unobs]
    a0_m = eo.influence_overlap(ds, obs, unobs, mt.m_idx[:, :K_U_MAIN], units.sensor, ts_test, cfg)
    a0_pac = eo.influence_overlap(ds, obs, unobs, mt.pac_idx, units.sensor, ts_test, cfg)
    bm = eo.block_mstar(ds, obs, unobs, masks, cfg, ds.r_sph)
    sec["targets"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    plan = cpmda_plan(ds, obs, tg.d1, cfg)
    ts_mda = cpmda_times(ts_cal, parts)
    ur_mda = ec.unit_residuals(ds, obs, plan.masks, plan.unit_ids, ts_mda, cfg, beta, cov, eps=eps)
    sec["cpmda"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    nt = unobs.size
    q: dict[HalfKey, np.ndarray] = {}
    sec_m: dict[HalfKey, float] = {}

    def put(key: HalfKey, value: np.ndarray | float, t_start: float, extra: float = 0.0) -> None:
        """Store one method's half-widths and its seconds since t_start plus its share of shared steps."""
        q[key] = np.broadcast_to(np.asarray(value, dtype=np.float64), (nt,)).copy()
        sec_m[key] = extra + time.perf_counter() - t_start

    pos_in_o = np.full(ds.dist.shape[0], -1, dtype=int)
    pos_in_o[obs] = np.arange(obs.size)
    pool_a = pools["a"]
    loc_a = pos_in_o[pool_a.loc]
    d_oo = ds.dist[np.ix_(obs, obs)]
    dist_to = ds.dist[np.ix_(unobs, obs)]
    nn_median = float(np.median((d_oo + np.diag(np.full(obs.size, np.inf))).min(axis=1)))
    cv_rng = np.random.default_rng(stable_seed("e7-geocp-cv", *parts))
    cv_idx = np.sort(cv_rng.choice(len(pool_a), size=min(GEOCP_CV_SAMPLES, len(pool_a)), replace=False))
    seed_cl = stable_seed("e7-clustercp", *parts) % 2**31
    bandwidths: dict[str, float] = {}
    n_valid_mda = np.zeros(plan.levels.size, dtype=int)
    for p in ec.PREDICTORS:
        for score in ec.SCORES:
            s_pool = pool_a.scores(p, score)
            t = time.perf_counter()
            put((p, "scp_a", score), split_conformal_q(s_pool, cfg.alpha), t)
            t = time.perf_counter()
            put((p, "omnist", score), eop.omnist_mondrian(s_pool, pool_a.d1, tg.d1, cfg.alpha).half, t)
            t = time.perf_counter()
            put((p, "clustercp", score),
                eop.cluster_cp(s_pool, loc_a, ds.xy[obs], ds.xy[unobs], cfg.alpha, seed=seed_cl).half, t)
        for name in ("b", "c"):
            t = time.perf_counter()
            put((p, f"scp_{name}", "abs"), split_conformal_q(pools[name].scores(p, "abs"), cfg.alpha), t)
        t = time.perf_counter()
        s_abs = pool_a.scores(p, "abs")
        chosen, _grid = eop.geocp_select_bandwidth(s_abs[cv_idx], loc_a[cv_idx], d_oo, nn_median, cfg.alpha)
        t_cv = time.perf_counter() - t
        geo: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        for method, variant, slot in (("geocp_alg1", "geocp", 0), ("geocp_atom", "geocp_atom", 1)):
            bw = chosen[variant]
            bandwidths[f"{variant}_bw_{p}"] = bw
            t = time.perf_counter()
            if bw not in geo:
                geo[bw] = eop.geocp_halfwidths(s_abs, loc_a, dist_to, bw, cfg.alpha)
            put((p, method, "abs"), geo[bw][slot], t, extra=t_cv)
        t = time.perf_counter()
        q_t, _q_lv, n_valid_mda = cpmda_halfwidths(ur_mda.scores(p, "abs"), plan, cfg.alpha)
        put((p, "cpmda_radius", "abs"), q_t, t)
        for score in ec.SCORES:
            t = time.perf_counter()
            s_units = np.sort(ur.scores(p, score), axis=1)  # NaN last; sorted rows make the pooling faster, same q
            q_units = np.asarray(eo.needed_halfwidth(s_units, cfg.alpha), dtype=np.float64)
            t_prep = time.perf_counter() - t
            for k in K_U_GRID if score == "abs" else (K_U_MAIN,):
                t = time.perf_counter()
                put((p, "ours_m" if k == K_U_MAIN else f"ours_m{k}", score),
                    eo.ours_m_batch(s_units, m_rows[:, :k], cfg.alpha), t, extra=t_prep)
            t = time.perf_counter()
            put((p, "ours_pac", score), eo.ours_pac_batch(q_units, pac_rows, cfg.delta), t, extra=t_prep)
            if score == "abs":
                t = time.perf_counter()
                put((p, "ours_pac_sep", "abs"), eo.ours_pac_batch(q_units, sep_rows, cfg.delta), t, extra=t_prep)
    sec["intervals"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    var: dict[str, object] = {"variants": with_variants}
    n_dom_x = np.full(nt, np.nan)
    if with_variants:
        masks_x = ec.gamma_masks(ds, obs, cfg, parts, exclude_type=scheme)
        units_x = ec.pseudo_units(ds, obs, masks_x, cfg)
        st_x = eo.Standardizer.fit(units_x.phi_sph)
        mt_x = eo.match_targets(st_x.transform(tg.phi_sph), st_x.transform(units_x.phi_sph), units_x.sensor, cfg)
        need_x = np.unique(np.concatenate([mt_x.m_idx.ravel(), mt_x.pac_idx[mt_x.pac_idx >= 0]]))
        ur_x, n_reused = reuse_unit_residuals(ds, obs, masks, need, ur, masks_x, need_x, ts_cal, cfg, beta, cov,
                                              eps=eps)
        row_x = np.full(len(units_x), -1, dtype=int)
        row_x[need_x] = np.arange(need_x.size)
        m_rows_x, pac_rows_x = row_x[mt_x.m_idx], _rows(row_x, mt_x.pac_idx)
        n_dom_x = dominance_count(tg.phi_sph, units_x.phi_sph, units_x.sensor).astype(np.float64)
        t_shared = time.perf_counter() - t0
        for p in XMECH_PREDICTORS:
            t = time.perf_counter()
            s_x = np.sort(ur_x.scores(p, "abs"), axis=1)
            q_x = np.asarray(eo.needed_halfwidth(s_x, cfg.alpha), dtype=np.float64)
            t_prep = time.perf_counter() - t
            t = time.perf_counter()
            put((p, "ours_m_xmech", "abs"), eo.ours_m_batch(s_x, m_rows_x, cfg.alpha), t, extra=t_prep)
            t = time.perf_counter()
            put((p, "ours_pac_xmech", "abs"), eo.ours_pac_batch(q_x, pac_rows_x, cfg.delta), t, extra=t_prep)
        var.update({"n_gamma_xmech": len(masks_x), "n_units_xmech": len(units_x), "n_units_used_xmech": need_x.size,
                    "n_units_reused_xmech": n_reused, "share_flag_xmech": float(np.mean(n_dom_x < cfg.m_min)),
                    "sec_xmech_shared": t_shared})
    sec["xmech"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    abs_t = {p: np.abs(y_t - sp.preds[p]) for p in ec.PREDICTORS}
    metrics: list[dict[str, object]] = []
    loc_cols: dict[str, np.ndarray] = {}
    for (p, method, score), qq in q.items():
        hw = ec.to_original_units(qq, sp.sigma, score)
        m, loc_cov = evaluate(abs_t[p], keep, hw, cfg.alpha, flagged)
        metrics.append({"dataset": ds.name, "scheme": scheme, "deploy": i, "predictor": p, "method": method,
                        "score": score, **m, "q_median": float(np.median(qq)),
                        "share_targets_inf": float(np.mean(np.isinf(qq))), "sec_method": sec_m[(p, method, score)]})
        loc_cols[f"cov__{p}__{method}__{score}"] = loc_cov
    sec["evaluate"] = time.perf_counter() - t0
    sec["total"] = time.perf_counter() - t_all

    mae = {p: float(abs_t[p][keep].mean()) for p in ec.PREDICTORS}
    cov_b_idw = next(float(r["cov"]) for r in metrics
                     if (r["predictor"], r["method"], r["score"]) == ("idw", "scp_b", "abs"))
    small = ec.MASK_TYPES.index("small")
    sites = pd.DataFrame({
        "dataset": ds.name, "scheme": scheme, "deploy": i, "sensor": unobs, "x_km": ds.xy[unobs, 0],
        "y_km": ds.xy[unobs, 1], "d1_km": tg.d1, "log_d1": tg.phi_sph[:, 0], "log_d5": tg.phi_sph[:, 1],
        "n_r": tg.phi_sph[:, 2], "n_dom": n_dom, "flag": flagged, "n_dom_xmech": n_dom_x, "D1": mt.d1, "Dk": dk,
        "flag_two_m": ~ok_two_m, "flag_two_pac": ~ok_two_pac, "D1_plus": one.d1_plus, "Dk_plus": one.dk_plus,
        "flag_tauplus_m": ~one.ok_m, "flag_tauplus_pac": ~one.ok_pac, "m": mt.m, "m_sep": m_sep, "a0_m": a0_m,
        "a0_pac": a0_pac, "cpmda_level_km": plan.levels[plan.level_of], "cpmda_n_valid": n_valid_mda[plan.level_of],
        "n_pairs": keep.sum(axis=0), **loc_cols,
    })
    deploy: dict[str, object] = {
        "dataset": ds.name, "scheme": scheme, "deploy": i, "n_sensors": int(ds.values.shape[1]),
        "n_unobserved": int(nt), "n_observed": int(obs.size), "frac_target": frac, "k_clusters": kc,
        "n_cal_t": int(ts_cal.size), "n_test_t": int(ts_test.size), "n_test_pairs": int(keep.sum()),
        "sigma2": cov.sigma2, "phi_km": cov.phi_km, "tau2": cov.tau2, "vario_max_lag": ev_l.max_lag,
        "vario_bins_kept": int(ev_l.h.size), "sigma2_global": cov_g.sigma2, "phi_km_global": cov_g.phi_km,
        "tau2_global": cov_g.tau2, "vario_max_lag_global": ev_g.max_lag, "vario_bins_kept_global": int(ev_g.h.size),
        "eps": eps, "sigma_median_targets": float(np.median(sp.sigma[keep])) if keep.any() else np.nan,
        "share_floor_targets": float(np.mean(sp.sigma[keep] <= eps)) if keep.any() else np.nan,
        **{f"n_pool_{k}": len(v) for k, v in pools.items()},
        "n_gamma": len(masks), "n_units": len(units), "n_units_used": int(need.size),
        "n_small_units_used": int(np.sum(units.mtype[need] == small)), "k_u": cfg.k_u,
        "n_dom_median": float(np.median(n_dom)), "n_flag": int(flagged.sum()), "share_flag": float(np.mean(flagged)),
        "tau": tau, "dk_median": float(np.median(dk)), "share_flag_two_m": float(np.mean(~ok_two_m)),
        "share_flag_two_pac": float(np.mean(~ok_two_pac)), "tau_plus": one.tau_plus,
        "dk_plus_median": float(np.median(one.dk_plus)), "share_flag_tauplus_m": float(np.mean(~one.ok_m)),
        "share_flag_tauplus_pac": float(np.mean(~one.ok_pac)), "m_median": float(np.median(mt.m)),
        "share_m_below_min": float(np.mean(mt.m < cfg.m_min)), "d_sep_km": ds.r_sph,
        "m_sep_median": float(np.median(m_sep)), "share_m_sep_below_min": float(np.mean(m_sep < cfg.m_min)),
        "a0_m_median": float(np.nanmedian(a0_m)) if np.isfinite(a0_m).any() else np.nan,
        "a0_pac_median": float(np.nanmedian(a0_pac)) if np.isfinite(a0_pac).any() else np.nan,
        "block_m_star": bm.m_star, "block_n_within_h": bm.n_within_h, "block_nearest": bm.nearest,
        "nn_median_km": nn_median, **bandwidths, "cpmda_n_levels": int(plan.levels.size),
        "cpmda_levels_km": ";".join(f"{x:.6g}" for x in plan.levels), "cpmda_n_masks": len(plan.masks),
        "cpmda_n_valid": ";".join(str(int(x)) for x in n_valid_mda),
        "cpmda_n_skipped": ";".join(str(int(x)) for x in plan.n_skipped), "cpmda_n_times": int(ts_mda.size),
        **var, **{f"mae_{p}": mae[p] for p in ec.PREDICTORS}, "cov_b_idw": cov_b_idw,
        **_gate1_check(gate1, (ds.name, scheme, i), int(nt), mae["idw"], cov_b_idw),
        "load1_start": load1, **{f"sec_{k}": sec.get(k, 0.0) for k in STAGES},
    }

    def cov_of(p: str, method: str) -> float:
        return next(float(r["cov"]) for r in metrics if (r["predictor"], r["method"], r["score"]) == (p, method, "abs"))

    logger.info(
        "%s %s #%d |T|=%d |O|=%d flagged %d (n_dom med %.0f) units used %d | KRG abs cov SCP-a %.3f GeoCP %.3f "
        "OmniST %.3f CP-MDA %.3f Ours-M %.3f PAC %.3f | %.1fs (units %.1f, CP-MDA %.1f, intervals %.1f, xmech %.1f)",
        ds.name, scheme, i, nt, obs.size, int(flagged.sum()), float(np.median(n_dom)), need.size,
        *(cov_of("krg", m) for m in ("scp_a", "geocp_alg1", "omnist", "cpmda_radius", "ours_m", "ours_pac")),
        sec["total"], sec["unit_residuals"], sec["cpmda"], sec["intervals"], sec["xmech"],
    )
    return DeploymentResult(metrics=metrics, sites=sites, deploy=deploy, q=q)


# ----------------------------------------------------------------------------- outputs and timing


def write_outputs(
    out_dir: Path, metrics: list[pd.DataFrame], sites: list[pd.DataFrame], deploys: list[pd.DataFrame],
    failures: list[dict[str, object]],
) -> None:
    """Rewrite metrics.csv, sites.csv, deploy.csv (and failures.csv) from everything done so far.

    Args:
        out_dir: Output directory.
        metrics: Metric frames (one per deployment or per earlier run).
        sites: Site frames.
        deploys: Deployment frames.
        failures: One dict per failed deployment.
    """
    if failures:
        _write_csv(pd.DataFrame(failures), out_dir / "failures.csv")
    if metrics:
        _write_csv(pd.concat(metrics, ignore_index=True), out_dir / "metrics.csv")
        _write_csv(pd.concat(sites, ignore_index=True), out_dir / "sites.csv", float_format="%.6g")
        _write_csv(pd.concat(deploys, ignore_index=True), out_dir / "deploy.csv")  # last: it marks what is done


def _write_csv(df: pd.DataFrame, path: Path, float_format: str | None = None) -> None:
    """Write df without index to path.tmp, then rename it to path (an interrupted write leaves the old file)."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, float_format=float_format)
    os.replace(tmp, path)


def keep_done(df: pd.DataFrame, done: set[tuple[str, str, int]]) -> pd.DataFrame:
    """Rows of a metrics or sites frame whose (dataset, scheme, deploy) is in done.

    Args:
        df: Frame with the KEY columns.
        done: Keys of the deployments in deploy.csv.

    Returns:
        The rows of finished deployments (rows of a deployment whose deploy row was never written are dropped).
    """
    keys = zip(df["dataset"].astype(str), df["scheme"].astype(str), df["deploy"].astype(int))
    mask = np.fromiter((k in done for k in keys), dtype=bool, count=len(df))
    return df.loc[mask].reset_index(drop=True)


def plan_workers(
    cost: dict[str, np.ndarray], n_workers: int, block: int = 10
) -> list[list[tuple[str, int, int, float]]]:
    """Split per-deployment-index costs into n_workers contiguous parts of nearly equal total.

    Deployment indices are grouped in blocks of `block` (the last block of a dataset may be shorter) and the blocks,
    laid out dataset after dataset, are cut where the cumulative cost is closest to k / n_workers of the total.

    Args:
        cost: {dataset: (n_deploy,) seconds of deployment index d over the three schemes}, in the order in which
            the datasets are laid out (put the largest first).
        n_workers: Number of workers.
        block: Deployments per block (cut points fall on block boundaries).

    Returns:
        Per worker, its jobs (dataset, start, end exclusive, seconds).
    """
    seq = [(name, a, min(a + block, arr.size), float(arr[a : a + block].sum()))
           for name, arr in cost.items() for a in range(0, arr.size, block)]
    total = sum(c for *_x, c in seq)
    target = total / n_workers if total > 0 else 1.0
    workers: list[list[tuple[str, int, int, float]]] = [[] for _ in range(n_workers)]
    acc = 0.0
    for name, a, b, c in seq:
        w = min(n_workers - 1, int((acc + 0.5 * c) / target))
        jobs = workers[w]
        if jobs and jobs[-1][0] == name and jobs[-1][2] == a:
            jobs[-1] = (name, jobs[-1][1], b, jobs[-1][3] + c)
        else:
            jobs.append((name, a, b, c))
        acc += c
    return workers


def _md(x: float, digits: int = 1) -> str:
    """Number cell (– for missing)."""
    return "–" if x is None or not np.isfinite(float(x)) else f"{float(x):.{digits}f}"


def write_timing(out_dir: Path, dep: pd.DataFrame, met: pd.DataFrame, n_workers: int = 4) -> None:
    """timing.md: seconds per step, means per dataset x scheme, projection to the planned run and a worker split.

    The projection takes, per dataset and scheme, the mean seconds without the variants (total - xmech) times the
    planned deployments, plus the mean variant seconds times the planned variant deployments (PLAN_DEPLOYS,
    PLAN_VARIANTS); a dataset x scheme without a measured variant counts its variants as 0.

    Args:
        out_dir: Output directory.
        dep: Deployment table (deploy.csv).
        met: Metric table (metrics.csv).
        n_workers: Workers of the suggested split.
    """
    lab = {"fit": "fit", "pools": "pools per time a/b/c", "gamma_match": "Γ, matching", "calibratability": "calibratability",
           "unit_residuals": "pseudo-unit residuals", "targets": "target predictions, a0, m*", "cpmda": "CP-MDA residuals",
           "intervals": "intervals of each method", "xmech": "Γ without same-class variants", "evaluate": "metrics", "total": "total"}
    lines = ["# E7 cheap methods: seconds per deployment and projection to the full run (generated by the script)", "",
             f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; one process, BLAS 1 thread; `load1` is the 1-minute load when the deployment started.",
             "- Seconds are the wall-clock time of a single worker; in the full run 4 workers run at once, and memory-bandwidth contention may slow each one somewhat.", "",
             "## 1. Seconds per step of each deployment", "",
             "| dataset | hold-out | deployment | \\|T\\| | \\|O\\| | variant | load1 | " + " | ".join(lab[s] for s in STAGES) + " |",
             "|" + "---|" * (7 + len(STAGES))]
    for _, r in dep.iterrows():
        lines.append(f"| {r['dataset']} | {r['scheme']} | {r['deploy']} | {r['n_unobserved']} | {r['n_observed']} | "
                     f"{'yes' if bool(r['variants']) else 'no'} | {_md(r['load1_start'], 2)} | "
                     + " | ".join(_md(r[f"sec_{s}"], 2) for s in STAGES) + " |")
    dep = dep.assign(base=dep["sec_total"] - dep["sec_xmech"])
    lines += ["", "## 2. Mean of each dataset × hold-out (seconds per deployment)", "",
              "| dataset | hold-out | runs | without variants | added by variants | pseudo-unit residuals | CP-MDA residuals | intervals of each method |", "|---|---|---|---|---|---|---|---|"]
    proj: dict[str, dict[str, tuple[float, float]]] = {}
    for (name, scheme), g in dep.groupby(["dataset", "scheme"], sort=False):
        gv = g[g["variants"].astype(bool)]
        xm = float(gv["sec_xmech"].mean()) if len(gv) else 0.0
        proj.setdefault(str(name), {})[str(scheme)] = (float(g["base"].mean()), xm)
        lines.append(f"| {name} | {scheme} | {len(g)} | {_md(g['base'].mean())} | {_md(xm)} | "
                     f"{_md(g['sec_unit_residuals'].mean())} | {_md(g['sec_cpmda'].mean())} | "
                     f"{_md(g['sec_intervals'].mean())} |")
    lines += ["", (f"## 3. Projection to the full run (per hold-out: {', '.join(f'{k} {v}' for k, v in PLAN_DEPLOYS.items())} deployments; "
                   f"variants on the first {PLAN_VARIANTS}; datasets measured on some hold-outs only use the mean of the measured hold-outs)"), "", "| dataset | CPU hours without variants | CPU hours of variants | total CPU hours |", "|---|---|---|---|"]
    cost: dict[str, np.ndarray] = {}
    tot_h = 0.0
    for name, per in proj.items():
        n_dep = PLAN_DEPLOYS.get(name, 0)
        n_var = min(PLAN_VARIANTS, n_dep)
        base_d = float(np.mean([b for b, _x in per.values()])) * len(SCHEMES)  # unmeasured schemes take the mean
        var_d = float(np.mean([x for _b, x in per.values()])) * len(SCHEMES)
        base_h, var_h = base_d * n_dep / 3600.0, var_d * n_var / 3600.0
        tot_h += base_h + var_h
        lines.append(f"| {name} | {_md(base_h)} | {_md(var_h)} | {_md(base_h + var_h)} |")
        arr = np.full(n_dep, base_d)
        arr[:n_var] += var_d
        cost[name] = arr
    lines += [f"| total | | | {_md(tot_h)} |", ""]
    order = dict(sorted(cost.items(), key=lambda kv: -float(kv[1].sum())))
    split = plan_workers(order, n_workers)
    lines += [f"## 4. Suggested split into {n_workers} workers (consecutive cuts by the per-deployment cost of the table above)", "",
              "| worker | tasks (dataset:start:end, end exclusive) | estimated hours |", "|---|---|---|"]
    specs = []
    for k, jobs in enumerate(split, start=1):
        spec = ",".join(f"{n}:{a}:{b}" for n, a, b, _c in jobs)
        specs.append(spec)
        lines.append(f"| w{k} | {spec} | {_md(sum(c for *_x, c in jobs) / 3600.0)} |")
    lines += ["", "Launch command (variants on the first 100 deployments):", "", "```",
              "STAMP=$(date +%Y%m%d_%H%M%S) && \\",
              f"nohup /bin/zsh code/run_e7.sh $STAMP {PLAN_VARIANTS} " + " ".join(specs)
              + " > logs/e7_${STAMP}_gate.log 2>&1 &", "```", ""]
    if not met.empty:
        n_dep = met.drop_duplicates(KEY).groupby("dataset").size()
        per = met.groupby(["dataset", "method"], sort=False)["sec_method"].sum().div(n_dep, level="dataset")
        lines += [("## 5. Seconds of each method itself (four predictors, "
                   "all scores together, seconds per deployment; without "
                   "the shared pool, Γ residuals and CP-MDA residuals; "
                   "the mean of the variants spread over all deployments)"), "", "| dataset | method | s |", "|---|---|---|"]
        for (name, method), v in per.items():
            lines.append(f"| {name} | {method} | {_md(v, 2)} |")
    (out_dir / "timing.md").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- main


def _sha256(path: Path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment(data_dir: Path, names: list[str]) -> dict[str, object]:
    """Versions, BLAS threads, environment variables and sha256 of the inputs and of the code."""
    inputs = {}
    for name in names:
        for path in (data_dir / "clean" / f"{name}.npz", data_dir / "clean" / f"{name}_road.npz"):
            if path.exists():
                inputs[path.name] = _sha256(path)
    code_dir = Path(__file__).resolve().parent
    pools = [{k: d.get(k) for k in ("user_api", "internal_api", "num_threads", "version")} for d in threadpool_info()]
    np_blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "numpy_blas": f"{np_blas.get('name')} {np_blas.get('version')}",
        "threadpools": pools, "env": {k: os.environ.get(k) for k in ENV_THREADS}, "input_sha256": inputs,
        "code_sha256": {f: _sha256(code_dir / f) for f in CODE_FILES if (code_dir / f).exists()},
    }


def _load_gate1(paths: list[Path]) -> dict[tuple[str, str, int], tuple[int, float, float]] | None:
    """{(dataset, scheme, deploy): (|T|, IDW test MAE, SCP-b IDW coverage)} from the gate-1 deployment tables."""
    frames = [pd.read_csv(p, usecols=["dataset", "scheme", "deploy", "n_unobserved", "idw_mae_test", "idw_b_cov"])
              for p in paths if p.exists()]
    if not frames:
        return None
    g = pd.concat(frames, ignore_index=True)
    return {(str(r.dataset), str(r.scheme), int(r.deploy)): (int(r.n_unobserved), float(r.idw_mae_test),
                                                               float(r.idw_b_cov)) for r in g.itertuples()}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=list(PLAN_DEPLOYS), choices=list(PLAN_DEPLOYS))
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--deploy-start", type=int, default=0)
    parser.add_argument("--deploy-end", type=int, default=None,
                        help="exclusive; default the planned count of each dataset (PLAN_DEPLOYS)")
    parser.add_argument("--variants-upto", type=int, default=PLAN_VARIANTS,
                        help="deployments with index below this also run the Gamma-without-own-mechanism variants")
    parser.add_argument("--gate1-csv", type=Path, nargs="*", default=[Path(p) for p in GATE1_CSVS])
    parser.add_argument("--resume", action="store_true",
                        help="allow an existing --out-dir and skip the deployments already in its deploy.csv")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, run every deployment and rewrite the outputs after each block (and every FLUSH_SECONDS).

    Args:
        argv: Arguments (default sys.argv[1:]).
    """
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    cfg = dataclasses.replace(ec.E7Config(), k_u=K_U_MAIN)
    command = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    gate1 = _load_gate1(args.gate1_csv)
    metrics: list[pd.DataFrame] = []
    sites: list[pd.DataFrame] = []
    deploys: list[pd.DataFrame] = []
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        old_dep = pd.read_csv(args.out_dir / "deploy.csv")
        done = {(str(r.dataset), str(r.scheme), int(r.deploy)) for r in old_dep.itertuples()}
        old_met = pd.read_csv(args.out_dir / "metrics.csv")
        old_sites = pd.read_csv(args.out_dir / "sites.csv")
        metrics.append(keep_done(old_met, done))
        sites.append(keep_done(old_sites, done))
        deploys.append(old_dep)
        logger.info("resume: %d deployments already in %s (dropped %d metrics and %d sites rows of unfinished ones)",
                    len(done), args.out_dir, len(old_met) - len(metrics[-1]), len(old_sites) - len(sites[-1]))
    snapshot = {
        "config": dataclasses.asdict(cfg),
        "driver": {"k_u_grid": list(K_U_GRID), "k_u_main": K_U_MAIN, "m_max_pac": cfg.m_max,
                   "n_dom_min": cfg.m_min, "cpmda_levels": CPMDA_LEVELS, "cpmda_times": CPMDA_TIMES,
                   "cpmda_min_sensors": CPMDA_MIN_SENSORS, "geocp_cv_samples": GEOCP_CV_SAMPLES,
                   "geocp_multipliers": list(eop.GEOCP_BANDWIDTH_MULTIPLIERS), "xmech_predictors": XMECH_PREDICTORS,
                   "plan_deploys": PLAN_DEPLOYS, "plan_variants": PLAN_VARIANTS,
                   "methods": sorted("|".join(k) for k in expected_methods(True))},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items()},
        "argv": sys.argv, "command": command, "environment": _environment(args.data_dir, args.datasets),
        "gate1_loaded": gate1 is not None,
    }
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():  # only with --resume: keep the first run's snapshot
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(snapshot, indent=2, default=str))
    logger.info("E7 cheap methods -> %s; datasets %s; schemes %s; deployments %d..%s; variants below %d",
                args.out_dir, args.datasets, args.schemes, args.deploy_start,
                "plan" if args.deploy_end is None else args.deploy_end - 1, args.variants_upto)
    for name in args.datasets:
        ds = ec.load(args.data_dir, name, cfg)
        end = PLAN_DEPLOYS[name] if args.deploy_end is None else args.deploy_end
        logger.info("%s loaded: steps=%d sensors=%d r_sph=%.3f km; deployments %d..%d", name, *ds.values.shape,
                    ds.r_sph, args.deploy_start, end - 1)
        for scheme in args.schemes:
            last_write = time.monotonic()
            for i in range(args.deploy_start, end):
                if (name, scheme, i) in done:
                    continue
                try:
                    res = run_deployment(ds, scheme, i, cfg, gate1, i < args.variants_upto)
                except (ValueError, RuntimeError, IndexError, np.linalg.LinAlgError) as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "error": repr(exc)})
                    continue
                metrics.append(pd.DataFrame(res.metrics))
                sites.append(res.sites)
                deploys.append(pd.DataFrame([res.deploy]))
                if time.monotonic() - last_write >= FLUSH_SECONDS:
                    write_outputs(args.out_dir, metrics, sites, deploys, failures)
                    last_write = time.monotonic()
            write_outputs(args.out_dir, metrics, sites, deploys, failures)
            if deploys:
                write_timing(args.out_dir, pd.concat(deploys, ignore_index=True),
                             pd.concat(metrics, ignore_index=True))
        del ds
    logger.info("done: %d deployments, %d failures -> %s", sum(len(d) for d in deploys), len(failures),
                args.out_dir)


if __name__ == "__main__":
    main()
