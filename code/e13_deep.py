"""E13-C: the six calibration variants on a graph-neural-network base (IGNNK) on the frozen deployments.

Specification: plan/E13_design.md sections 3 and 8; facts in plan/E13C_facts.md (section 3.2: the four base-dependent
inputs; 3.3: the functions behind every variant). Question: does "the standard pool loses coverage in gaps, units
taken in the shape of the deployment keep it" survive when the kriging and linear bases are replaced by a learned
inductive kriging network?

Per deployment (dataset, scheme, i), with e12_splits.install(--splits-dir) so that T, O and Gamma are the frozen ones:
1. Geometry (prepare_geometry): T, O, Gamma, pseudo-units, standardised configurations, matching (depth 200, first
   100 kept), n_dom and the flag, eps = sigma_floor on E7's train times. These are the calls of
   e7_assumptions.prepare_deployment (lines 634-650, 702-712) without any KRG or LR fit.
2. Training once (train_backbone): the official IGNNK of external/IGNNK/basic_structure.py (loaded by path, sha256
   checked, never on sys.path: e5_ignnk.official_ignnk_class), trained by e5_ignnk.train_ignnk exactly as E5's
   AdapterBackbone.fit (code/e5_run.py:237-262): readings of O only inside the train window [0, split), split =
   uk_e5_simple.eval_split; V = 10% of O chooses the epoch (seed stable_seed("e13-ignnk-val", dataset, scheme, i));
   n_mask = |T| random nodes per window (IGNNK's own inductive masking, never a Gamma mask, never a reading of T);
   seed stable_seed("e13-ignnk", dataset, scheme, i); official hyperparameters (e5_ignnk.official_config).
3. Times (block_scheme): E5's 24-step blocks (uk_e5_simple.e5_blocks: 42 calibration, 84 test, seed "e5-blocks").
   The calibration blocks are split whole into H_fit and H_cal (half_blocks: a permutation of the blocks with seed
   stable_seed("e13-half", dataset, scheme, i); the first n // 2 are H_fit), never splitting a block.
4. Three groups of forward passes on the graph O and T (inputs of nodes outside the context are 0), as E5
   (code/e5_run.py:655-767): S_Gamma (every pseudo-unit of Gamma on the calibration steps, one group per mask M,
   context O minus M, rows in e7_common.unit_index order); S_LOO (every o in O from O minus {o}); abs_err and keep
   (T from O on the test steps). A (step, sensor) pair counts where the reading is valid and one of the k_search = 30
   nearest context sensors reports at that step (E7's StaticPredictions.ok); NaN / False elsewhere.
5. Calibration (calibrate), base name "ignnk", the six variants with the computations of e11_dev.run_deployment
   (lines 738-831) and e12_ours.ablation (lines 323-369):
   * loo_global_sc: leave-one-out pool, no scale, all calibration steps, pooled split-conformal quantile (SCP-b);
   * loo_t_sc: leave-one-out pool, GBM time scale fitted on H_fit, pooled quantile on H_cal (seed "e12-gbm-loo");
   * gamma_global: pool Gamma, no scale, global unit-weighted quantile;
   * g: pool Gamma, no scale, matched (k_u = 100);
   * gam_nt_global (main method): pool Gamma, location difficulty mu^s (with the shrinkage by d1 bin) and time factor
     h (seed "e11-gbm"), global quantile;
   * t_gbm: the same scale, matched.
   GBM seeds carry the base name as their last part (stable_seed("e11-gbm", dataset, scheme, i, "ignnk")), as the
   bases KRG and LR of e11_dev / e12_ours. Context features use the true readings of the context sensors at the block
   steps. calibrate takes only (geometry, times, features, the four base inputs), so the same function on KRG's inputs
   and E7's per-time sampling reproduces e12_ours (krg_reference, subcommand check-krg).

Outputs (in --out-dir; written as e10_local.write_outputs after every deployment, deploy.csv last; --resume keeps the
deployments of deploy.csv): targets.csv (e11_dev.TARGET_COLUMNS, base "ignnk"; mu = mu^s for t_gbm and
gam_nt_global, NaN otherwise; m NaN), deploy.csv (training record, target MAE, seconds per stage, sizes, GBM
records, peak memory), failures.csv, config.json (settings, seeds, sha256 of the external file, the split files,
the data and the code, device, threads, versions).

Run (from the project root; one process = one core; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/e13_deep.py run --splits-dir splits/cloud_c9i_20261111 --data-dir data \
    --out-dir runs/e13_deep/aqi36_cluster_30_50 --log-file logs/e13_deep_aqi36_cluster_30_50_$STAMP.log \
    --datasets aqi36 --schemes cluster --deploy-start 30 --deploy-end 50 > logs/e13_deep_$STAMP.out 2>&1 &
Check of the calibration layer against e12_ours on KRG (from the project root):
    .venv/bin/python -I code/e13_deep.py check-krg --splits-dir splits/cloud_c9i_20261111 --data-dir data \
    --dataset aqi36 --scheme cluster --deploy 30 \
    --ref runs/_e12_dryrun_20261111_064757/pulled/runs/e12_ours/aqi36_cluster_30_31/targets.csv
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import platform
import resource
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_info, threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e5_ignnk as ei
import e7_assumptions as ea
import e7_common as ec
import e7_ours as eo
import e10_local as e10
import e11_dev as e11
import e12_ours as e12
import e12_splits as es
import uk_e5_simple as simple
import uk_e7 as drv
from uk_core import neighbour_table
from uk_gate1 import Dataset, stable_seed

__all__ = [
    "BASE",
    "VARIANTS",
    "Backbone",
    "BaseScores",
    "Calibrated",
    "Features",
    "Geometry",
    "TimeScheme",
    "block_scheme",
    "calibrate",
    "compare_targets",
    "context_inputs",
    "half_blocks",
    "ignnk_scores",
    "krg_reference",
    "main",
    "make_backbone",
    "mask_scores",
    "neighbour_ok",
    "pointwise_scheme",
    "prepare_geometry",
    "run_deployment",
    "target_errors",
    "train_backbone",
]

logger = logging.getLogger(__name__)

BASE = "ignnk"
VARIANTS = ("loo_global_sc", "loo_t_sc", "gamma_global", "g", "gam_nt_global", "t_gbm")
MU_VARIANTS = ("t_gbm", "gam_nt_global")  # mu column = mu^s_t (e11 MU_OF, e12_ours.py:382)
ALPHA = e11.ALPHA
DATASETS = ("aqi36", "aqi437", "metr_la", "pems_bay")  # the datasets with an IGNNK graph rule (e5_ignnk)
SCHEMES = e11.SCHEMES
STAGES = ("geometry", "train", "gamma_fwd", "loo_fwd", "target_fwd", "features", "difficulty", "gbm", "gbm_loo",
          "variants", "total")
GROUP_CHUNK = 64  # masks per predict_groups call (memory only; does not change the predictions)
CODE_FILES = ("e13_deep.py", "e5_ignnk.py", "uk_e5_simple.py", "e12_ours.py", "e12_splits.py", *e11.CODE_FILES)
FAILURES = e11.FAILURES
NAN = float("nan")


# ----------------------------------------------------------------------------- records


@dataclass(frozen=True)
class Geometry:
    """Everything of a deployment that depends on geometry and O's readings only (no base).

    Attributes:
        key: (dataset, scheme, deployment).
        unobs: (n_t,) targets T (sorted).
        obs: Observed sensors O (sorted).
        frac: Target hold-out fraction.
        k_clusters: k-means clusters of a cluster hold-out (-1 otherwise).
        ts_train: E7's train times (only for eps).
        eps: Floor of sigma_hat (sigma_floor on ts_train); the feature offset c.
        masks: Gamma.
        phi_u: (N_u, 3) raw configurations of the pseudo-units (canonical order).
        z_u: (N_u, 3) standardised configurations.
        unit_sensor: (N_u,) own sensor of every pseudo-unit.
        phi_t: (n_t, 3) raw configurations of the targets.
        z_t: (n_t, 3) standardised configurations of the targets.
        m_idx: (n_t, <= 100) matched pseudo-units (nearest first).
        n_dom: (n_t,) dominance count.
        flag: (n_t,) n_dom < m_min.
    """

    key: tuple[str, str, int]
    unobs: np.ndarray
    obs: np.ndarray
    frac: float
    k_clusters: int
    ts_train: np.ndarray
    eps: float
    masks: ec.GammaMasks
    phi_u: np.ndarray
    z_u: np.ndarray
    unit_sensor: np.ndarray
    phi_t: np.ndarray
    z_t: np.ndarray
    m_idx: np.ndarray
    n_dom: np.ndarray
    flag: np.ndarray


@dataclass(frozen=True)
class TimeScheme:
    """Calibration and test steps and the split of the calibration columns.

    Attributes:
        name: "blocks" (E5's 24-step blocks) or "pointwise" (E7's per-time sampling).
        ts_cal: (n_cal,) calibration steps (the columns of S_Gamma and S_LOO).
        ts_test: (n_test,) test steps (the rows of abs_err).
        h_fit: Sorted calibration columns of H_fit (difficulty and scale models).
        h_cal: Sorted calibration columns of H_cal (quantiles of the scaled variants).
        cal_blocks: Starts of the calibration blocks (empty for "pointwise").
        test_blocks: Starts of the test blocks (empty for "pointwise").
    """

    name: str
    ts_cal: np.ndarray
    ts_test: np.ndarray
    h_fit: np.ndarray
    h_cal: np.ndarray
    cal_blocks: np.ndarray
    test_blocks: np.ndarray


@dataclass(frozen=True)
class BaseScores:
    """The four base-dependent inputs of the calibration layer (plan/E13C_facts.md 3.2).

    Attributes:
        s_gamma: (N_u, n_cal) float32 absolute errors of every pseudo-unit of Gamma, rows in unit_index order, NaN
            where a pair does not count.
        s_loo: (|O|, n_cal) float32 leave-one-out absolute errors, rows in O order, NaN where a pair does not count.
        abs_err: (n_test, n_t) float64 absolute test errors of T, NaN where keep is False.
        keep: (n_test, n_t) valid test pairs.
    """

    s_gamma: np.ndarray
    s_loo: np.ndarray
    abs_err: np.ndarray
    keep: np.ndarray


@dataclass(frozen=True)
class Features:
    """Context features of the pseudo-units, the leave-one-out units and the targets (e11 design 2.1).

    Attributes:
        feats_u: (L, S, V) of the Gamma pseudo-units at ts_cal, each (N_u, n_cal) float32.
        x_t: (n_t, n_test, 4) target features at ts_test.
        log_d1_u: (N_u,) log d1 of the pseudo-units.
        feats_loo: (L, S, V) of the leave-one-out units at ts_cal, each (|O|, n_cal) float32.
        log_d1_loo: (|O|,) log d1 of the leave-one-out units.
        loo_sensor: (|O|,) own sensor of every leave-one-out unit.
    """

    feats_u: tuple[np.ndarray, np.ndarray, np.ndarray]
    x_t: np.ndarray
    log_d1_u: np.ndarray
    feats_loo: tuple[np.ndarray, np.ndarray, np.ndarray]
    log_d1_loo: np.ndarray
    loo_sensor: np.ndarray


@dataclass(frozen=True)
class Calibrated:
    """Result of the calibration layer for one deployment and one base.

    Attributes:
        targets: targets.csv rows (target x variant).
        w: {variant: half-widths, (n_t,) or (n_test, n_t)}.
        record: deploy.csv fields (difficulty model, shrinkage, GBM sizes, floors, quantiles).
        sec: Seconds of the stages difficulty, gbm, gbm_loo, variants.
    """

    targets: pd.DataFrame
    w: dict[str, np.ndarray]
    record: dict[str, object]
    sec: dict[str, float]


# ----------------------------------------------------------------------------- geometry and times


def prepare_geometry(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config) -> Geometry:
    """Geometry of deployment i with the calls of e7_assumptions.prepare_deployment (no KRG, no LR).

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E11 settings (E7Config with k_u = 100).

    Returns:
        Geometry.
    """
    unobs, obs, frac, kc = ec.deployment(ds, scheme, i, cfg)
    parts = (ds.name, scheme, int(i))
    ts_train = simple.e7_train_times(ds, obs, scheme, i, cfg)
    eps = float(ec.sigma_floor(ds, obs, ts_train, cfg))
    masks = ec.gamma_masks(ds, obs, cfg, parts)
    units = ec.pseudo_units(ds, obs, masks, cfg)
    tg = ec.target_geometry(ds, obs, unobs, cfg)
    st = eo.Standardizer.fit(units.phi_sph)
    z_u, z_t = st.transform(units.phi_sph), st.transform(tg.phi_sph)
    mt = eo.match_targets(z_t, z_u, units.sensor, dataclasses.replace(cfg, k_u=ea.K_U_MATCH))
    n_dom = drv.dominance_count(tg.phi_sph, units.phi_sph, units.sensor)
    k_m = min(ea.K_U_PIT, mt.m_idx.shape[1])
    return Geometry(key=parts, unobs=unobs, obs=obs, frac=float(frac), k_clusters=int(kc), ts_train=ts_train,
                    eps=eps, masks=masks, phi_u=units.phi_sph, z_u=z_u, unit_sensor=units.sensor,
                    phi_t=tg.phi_sph, z_t=z_t, m_idx=mt.m_idx[:, :k_m].copy(), n_dom=n_dom,
                    flag=n_dom < cfg.m_min)


def half_blocks(n_blocks: int, h: int, parts: tuple[object, ...]) -> tuple[np.ndarray, np.ndarray]:
    """H_fit and H_cal as calibration columns, whole blocks only.

    Block b holds the columns b h .. b h + h - 1 (ts_cal lists the sorted blocks one after the other). A permutation
    of the blocks with seed stable_seed("e13-half", *parts) puts its first n_blocks // 2 blocks into H_fit.

    Args:
        n_blocks: Calibration blocks.
        h: Block length.
        parts: (dataset, scheme, deployment).

    Returns:
        (h_fit, h_cal), sorted column positions, disjoint, together every column.
    """
    perm = np.random.default_rng(stable_seed("e13-half", *parts)).permutation(n_blocks)
    fit_b = np.sort(perm[: n_blocks // 2])
    cal_b = np.sort(perm[n_blocks // 2 :])
    hours = np.arange(h, dtype=np.int64)
    h_fit = (fit_b[:, None] * h + hours[None, :]).ravel().astype(np.int64)
    h_cal = (cal_b[:, None] * h + hours[None, :]).ravel().astype(np.int64)
    return h_fit, h_cal


def block_scheme(ds: Dataset, geo: Geometry) -> TimeScheme:
    """E5's blocks of the deployment with the whole-block halves.

    Args:
        ds: Dataset.
        geo: Geometry (O and the key).

    Returns:
        TimeScheme "blocks".

    Raises:
        ValueError: If too few blocks are usable (uk_e5_simple.e5_blocks).
    """
    _name, scheme, i = geo.key
    cal, test = simple.e5_blocks(ds, geo.obs, scheme, i)
    h_fit, h_cal = half_blocks(cal.size, simple.BLOCK_H, geo.key)
    return TimeScheme(name="blocks", ts_cal=simple.block_steps(cal).ravel(), ts_test=simple.block_steps(test).ravel(),
                      h_fit=h_fit, h_cal=h_cal, cal_blocks=cal, test_blocks=test)


def pointwise_scheme(ds: Dataset, geo: Geometry, cfg: ec.E7Config) -> TimeScheme:
    """E7's per-time sampling with the fixed random half of e7_assumptions.half_columns (as e11_dev).

    Args:
        ds: Dataset.
        geo: Geometry (O and the key).
        cfg: E11 settings.

    Returns:
        TimeScheme "pointwise".
    """
    _name, scheme, i = geo.key
    _ts_train, ts_cal, _ts_val, ts_test = ec.times(ds, geo.obs, scheme, i, cfg)
    h_fit = ea.half_columns(ts_cal.size, geo.key)
    h_cal = np.setdiff1d(np.arange(ts_cal.size), h_fit, assume_unique=True)
    empty = np.zeros(0, dtype=np.int64)
    return TimeScheme(name="pointwise", ts_cal=ts_cal, ts_test=ts_test, h_fit=h_fit, h_cal=h_cal, cal_blocks=empty,
                      test_blocks=empty)


# ----------------------------------------------------------------------------- context features


def context_inputs(ds: Dataset, geo: Geometry, times: TimeScheme, cfg: ec.E7Config) -> Features:
    """Features of the Gamma units, the leave-one-out units and the targets (true readings of the context sensors).

    The calls of e11_dev.run_deployment (lines 711-717) and e12_ours.ablation (lines 324-331) at the steps of times.

    Args:
        ds: Dataset.
        geo: Geometry.
        times: Calibration and test steps.
        cfg: E11 settings.

    Returns:
        Features.
    """
    nb_u = e11.unit_neighbours(ds.dist, geo.obs, geo.masks.masks)
    nb_t = e11.context_neighbours(ds.dist, geo.unobs, geo.obs)
    feats_u = e11._features_by_chunk(ds, times.ts_cal, nb_u)
    lt, st_, vt = (a.T.astype(np.float32) for a in e11.context_features(ds.values, ds.valid, times.ts_test, nb_t))
    x_t = e11.feature_matrix(lt, st_, vt, geo.phi_t[:, 0][:, None], geo.eps)
    gm = e12.loo_masks(geo.obs)
    units_loo = ec.pseudo_units(ds, geo.obs, gm, cfg)
    nb_loo = e11.unit_neighbours(ds.dist, geo.obs, gm.masks)
    feats_loo = e11._features_by_chunk(ds, times.ts_cal, nb_loo)
    return Features(feats_u=feats_u, x_t=x_t, log_d1_u=geo.phi_u[:, 0], feats_loo=feats_loo,
                    log_d1_loo=units_loo.phi_sph[:, 0], loo_sensor=units_loo.sensor)


# ----------------------------------------------------------------------------- calibration layer


def calibrate(ds: Dataset, geo: Geometry, times: TimeScheme, feats: Features, scores: BaseScores, base: str
              ) -> Calibrated:
    """The six variants of one base from the four base inputs (no backbone code here).

    Rewrites, in the same order and with the same calls, e11_dev.run_deployment lines 740-768 (difficulty model
    mu^s with the shrinkage by d1 bin, lines 740-753; GBM time factor with sensor folds, subsample and 1% floor,
    lines 756-767), the half-widths of gamma_global, g and t_gbm (lines 778-796) and their evaluation (lines
    806-816); and e12_ours.ablation lines 349-369 (leave-one-out GBM scale, gam_nt_global, loo_global_sc,
    loo_t_sc). The level model of e11 (t_level, lines 770-775) draws no random numbers and is not needed here.

    Args:
        ds: Dataset (dist and the number of sensors only).
        geo: Geometry of the deployment.
        times: Time scheme (h_fit, h_cal; the steps only through feats and scores).
        feats: Context features at the steps of times.
        scores: S_Gamma, S_LOO, abs_err and keep of the base.
        base: Base name (outputs and the last part of the GBM seeds).

    Returns:
        Calibrated.

    Raises:
        ValueError: If a GBM fold has no training rows or the shapes disagree.
        RuntimeError: If a scale floor is not positive.
    """
    name, sch, dep = geo.key
    s, s_loo = scores.s_gamma, scores.s_loo
    nt, n_u, n_cal = geo.unobs.size, geo.unit_sensor.size, times.ts_cal.size
    if s.shape != (n_u, n_cal) or s_loo.shape != (geo.obs.size, n_cal):
        raise ValueError(f"scores of shape {s.shape}, {s_loo.shape}; expected {(n_u, n_cal)}, {(geo.obs.size, n_cal)}")
    if scores.abs_err.shape != (times.ts_test.size, nt) or scores.keep.shape != scores.abs_err.shape:
        raise ValueError("abs_err and keep must be (n_test, n_t)")
    sec = dict.fromkeys(("difficulty", "gbm", "gbm_loo", "variants"), 0.0)
    h_fit, h_cal, c = times.h_fit, times.h_cal, geo.eps
    n_sens = ds.dist.shape[0]
    log_d1_u = feats.log_d1_u

    # difficulty model and shrinkage (e11_dev.py:741-753; only mu^s is used by the six variants)
    t0 = time.perf_counter()
    q_fit = np.asarray(eo.needed_halfwidth(s[:, h_fit], ALPHA), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        logq = np.where(np.isfinite(q_fit) & (q_fit > 0), np.log(q_fit), np.nan)
    fit = e10.fit_difficulty(logq, geo.z_u, geo.unit_sensor)
    xi_full = fit.xi_of(n_sens)
    xt_u = e10.unit_xi(ds.dist, geo.obs, geo.masks.masks, xi_full)
    xt_t = e10.point_xi(ds.dist, geo.unobs, geo.obs, xi_full)
    edges = e11.d1_edges(log_d1_u)
    shr = e11.fit_shrinkage(xt_u, e11.self_effects(logq, geo.z_u, geo.unit_sensor, fit), log_d1_u, edges)
    mus_u = fit.b0 + geo.z_u @ fit.b + shr.beta_of(log_d1_u) * xt_u
    mus_t = fit.b0 + geo.z_t @ fit.b + shr.beta_of(geo.phi_t[:, 0]) * xt_t
    es_u, es_t = np.exp(mus_u), np.exp(mus_t)
    sec["difficulty"] = time.perf_counter() - t0

    # time factor of t_gbm (e11_dev.py:757-767): folds, then the subsample, from one generator
    t0 = time.perf_counter()
    seed = stable_seed("e11-gbm", name, sch, dep, base)
    rng = np.random.default_rng(seed)
    unit_fold = e11.sensor_folds(np.unique(geo.unit_sensor), n_sens, e11.N_FOLDS, rng)[geo.unit_sensor]
    gs = e12.fit_scale(s / es_u[:, None], feats.feats_u, log_d1_u, c, unit_fold, h_fit, h_cal, feats.x_t, seed, rng)
    sec["gbm"] = time.perf_counter() - t0

    # leave-one-out time scale (e12_ours.py:350-355)
    t0 = time.perf_counter()
    seed_loo = stable_seed("e12-gbm-loo", name, sch, dep, base)
    rng_loo = np.random.default_rng(seed_loo)
    fold_loo = e11.sensor_folds(geo.obs, n_sens, e11.N_FOLDS, rng_loo)[feats.loo_sensor]
    loo = e12.fit_scale(s_loo, feats.feats_loo, feats.log_d1_loo, c, fold_loo, h_fit, h_cal, feats.x_t, seed_loo,
                        rng_loo)
    sec["gbm_loo"] = time.perf_counter() - t0

    # half-widths (e11_dev.py:778-796, e12_ours.py:359-369) and evaluation (e11_dev.py:806-816)
    t0 = time.perf_counter()
    s_half = s[:, h_cal]
    tg_norm = s_half.astype(np.float64) / (es_u[:, None] * gs.h_u)
    all_idx = np.arange(n_u)[None, :]
    w: dict[str, np.ndarray] = {
        "loo_global_sc": np.full(nt, e12.pooled_split_q(s_loo)),
        "loo_t_sc": e12.pooled_split_q(s_loo[:, h_cal].astype(np.float64) / loo.h_u) * loo.h_t,
        "gamma_global": np.full(nt, float(eo.ours_m_batch(s, all_idx, ALPHA)[0])),
        "g": eo.ours_m_batch(s, geo.m_idx, ALPHA),
        "gam_nt_global": e12.scaled_halfwidths(s_half.astype(np.float64), es_u[:, None] * gs.h_u, None, es_t, gs.h_t),
        "t_gbm": (eo.ours_m_batch(tg_norm, geo.m_idx, ALPHA) * es_t)[None, :] * gs.h_t,
    }
    q0 = np.asarray(eo.needed_halfwidth(scores.abs_err.T, ALPHA), dtype=np.float64)
    frames: list[pd.DataFrame] = []
    for var in VARIANTS:
        cov, width, isc, n_pairs, kappa = e11.evaluate(scores.abs_err, scores.keep, w[var], ALPHA)
        frames.append(pd.DataFrame({
            "dataset": name, "scheme": sch, "deploy": dep, "sensor": geo.unobs, "base": base, "variant": var,
            "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": q0, "kappa": kappa,
            "mu": mus_t if var in MU_VARIANTS else np.full(nt, np.nan), "log_d1": geo.phi_t[:, 0],
            "n_dom": geo.n_dom, "flag": geo.flag, "m": np.full(nt, np.nan),
        }))
    sec["variants"] = time.perf_counter() - t0
    targets = pd.concat(frames, ignore_index=True)[list(e11.TARGET_COLUMNS)]
    record: dict[str, object] = {
        **{f"b{j + 1}": float(fit.b[j]) for j in range(fit.b.size)}, "b0": float(fit.b0),
        "n_xi": int(fit.sensors.size), "n_fit_units": int(fit.n_fit), "n_shrink_units": int(shr.n_used),
        **{f"beta{j + 1}": v for j, v in enumerate(e11._pad(shr.betas, e11.N_D1_BINS))},
        "n_gbm": gs.n_samples, "n_gbm_valid": gs.n_valid, "gbm_iter": gs.n_iter, "h_floor_gbm": gs.floor,
        "n_gbm_loo": loo.n_samples, "n_gbm_loo_valid": loo.n_valid, "gbm_loo_iter": loo.n_iter,
        "h_floor_loo": loo.floor, "n_loo_valid": int((~np.isnan(s_loo)).any(axis=1).sum()),
        "q_loo_global_sc": float(w["loo_global_sc"][0]) if nt else NAN,
        "q_gamma_global": float(w["gamma_global"][0]) if nt else NAN,
    }
    return Calibrated(targets=targets, w=w, record=record, sec=sec)


# ----------------------------------------------------------------------------- IGNNK: training and forward passes


def neighbour_ok(ds: Dataset, targets: np.ndarray, context: np.ndarray, steps: np.ndarray, k_search: int
                 ) -> np.ndarray:
    """E7's prediction-exists rule (StaticPredictions.ok, E5's _neighbour_ok, code/e5_run.py:559-574).

    Args:
        ds: Dataset (dist, valid).
        targets: (n_t,) sensors.
        context: Their context sensors.
        steps: (n_s,) steps.
        k_search: Nearest context sensors searched.

    Returns:
        (n_s, n_t) bool: one of the k_search nearest context sensors reports at the step.
    """
    tab = neighbour_table(ds.dist, np.asarray(targets, dtype=int), np.asarray(context, dtype=int), k_search)
    return ds.valid[np.asarray(steps)[:, None, None], tab.idx[None, :, :]].any(axis=2)


def _as_steps(pred: np.ndarray, n_blocks: int, h: int, n_targets: int, what: str) -> np.ndarray:
    """(n_blocks, h, n_targets) predictions as (n_blocks h, n_targets) float64, block after block.

    Raises:
        RuntimeError: If the shape is not the expected one.
    """
    a = np.asarray(pred, dtype=np.float64)
    if a.shape != (n_blocks, h, n_targets):
        raise RuntimeError(f"{what}: predictions of shape {a.shape}, expected {(n_blocks, h, n_targets)}")
    return a.reshape(n_blocks * h, n_targets)


def _check_finite(pred: np.ndarray, keep: np.ndarray, what: str) -> None:
    """Raise RuntimeError if a prediction of a counted pair is not finite (a diverged network)."""
    bad = keep & ~np.isfinite(pred)
    if bad.any():
        raise RuntimeError(f"{what}: {int(bad.sum())} non-finite predictions on counted pairs")


def mask_scores(model: ei.FittedIGNNK, ds: Dataset, graph: np.ndarray, obs: np.ndarray, masks: ec.GammaMasks,
                blocks: np.ndarray, k_search: int, what: str = "Gamma") -> np.ndarray:
    """Absolute errors of every pseudo-unit of the masks on the blocks: one group per mask M, context O minus M.

    Every node of the graph outside O minus M (M itself and T) has input 0 (e5_ignnk.predict_groups reads only the
    context columns). Rows in e7_common.unit_index order (mask after mask, the mask's sensors in its order).

    Args:
        model: Trained IGNNK.
        ds: Dataset.
        graph: Graph nodes (O and T).
        obs: Observed sensors O.
        masks: The masks (Gamma, or e12_ours.loo_masks for the leave-one-out pool).
        blocks: Sorted starts of the calibration blocks.
        k_search: Nearest context sensors of the prediction-exists rule.
        what: Name in error messages.

    Returns:
        (N_u, n_blocks h) float32, NaN where a pair does not count.

    Raises:
        RuntimeError: On predictions of a wrong shape or non-finite predictions of counted pairs.
    """
    h = model.cfg.h
    ts = simple.block_steps(blocks, h).ravel()
    sizes = masks.sizes()
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    out = np.full((int(offs[-1]), ts.size), np.nan, dtype=np.float32)
    y_all = ds.values[ts]
    v_all = ds.valid[ts]
    for g0 in range(0, len(masks), GROUP_CHUNK):
        ks = range(g0, min(g0 + GROUP_CHUNK, len(masks)))
        targets = [np.asarray(masks.masks[k], dtype=int) for k in ks]
        contexts = [np.setdiff1d(obs, t, assume_unique=True) for t in targets]
        preds = ei.predict_groups(model, ds.values, ds.valid, graph, contexts, targets, np.asarray(blocks))
        for j, k in enumerate(ks):
            tgt = targets[j]
            pred = _as_steps(preds[j], blocks.size, h, tgt.size, what)
            keep = neighbour_ok(ds, tgt, contexts[j], ts, k_search) & v_all[:, tgt]
            _check_finite(pred, keep, what)
            out[offs[k] : offs[k + 1]] = np.where(keep, np.abs(y_all[:, tgt] - pred), np.nan).T
    return out


def target_errors(model: ei.FittedIGNNK, ds: Dataset, graph: np.ndarray, obs: np.ndarray, unobs: np.ndarray,
                  blocks: np.ndarray, k_search: int) -> tuple[np.ndarray, np.ndarray]:
    """Absolute errors of T on the test blocks, predicted from O (one group).

    Args:
        model: Trained IGNNK.
        ds: Dataset.
        graph: Graph nodes (O and T).
        obs: Observed sensors O (the context).
        unobs: Targets T.
        blocks: Sorted starts of the test blocks.
        k_search: Nearest context sensors of the prediction-exists rule.

    Returns:
        (abs_err (n_test, n_t) float64 with NaN where keep is False, keep (n_test, n_t) bool).

    Raises:
        RuntimeError: On predictions of a wrong shape or non-finite predictions of counted pairs.
    """
    h = model.cfg.h
    ts = simple.block_steps(blocks, h).ravel()
    out = ei.predict_groups(model, ds.values, ds.valid, graph, [obs], [unobs], np.asarray(blocks))
    pred = _as_steps(out[0], blocks.size, h, unobs.size, "T")
    keep = neighbour_ok(ds, unobs, obs, ts, k_search) & ds.valid[ts][:, unobs]
    _check_finite(pred, keep, "T")
    abs_err = np.where(keep, np.abs(ds.values[ts][:, unobs].astype(np.float64) - pred), np.nan)
    return abs_err, keep


@dataclass(frozen=True)
class Backbone:
    """IGNNK's configuration and data-set graph (one per dataset; E5's make_backbone, code/e5_run.py:274-301).

    Attributes:
        cfg: Official configuration (epochs possibly overridden).
        adj: (n, n) data-set-level W.
        graph_info: e5_ignnk.dataset_adjacency's description of W.
    """

    cfg: ei.IGNNKConfig
    adj: np.ndarray
    graph_info: dict[str, object]


def make_backbone(data_dir: Path, dataset: str, epochs: int | None) -> Backbone:
    """IGNNK's official configuration of a dataset and its W (as e5_run.make_backbone).

    Args:
        data_dir: Project data directory.
        dataset: Dataset name.
        epochs: Epochs instead of the official 750, or None.

    Returns:
        Backbone.

    Raises:
        ValueError: If the dataset has no IGNNK setting or the window is not the block length.
    """
    cfg = ei.official_config(dataset)
    adj, info = ei.dataset_adjacency(data_dir, dataset)
    if epochs is not None:
        cfg = dataclasses.replace(cfg, epochs=int(epochs))
    if cfg.h != simple.BLOCK_H:
        raise ValueError(f"IGNNK window {cfg.h} differs from the block length {simple.BLOCK_H}")
    return Backbone(cfg=cfg, adj=adj, graph_info=info)


def train_backbone(ds: Dataset, geo: Geometry, bb: Backbone) -> ei.FittedIGNNK:
    """Train IGNNK once on O as E5's AdapterBackbone.fit (code/e5_run.py:251-256), with the E13 seeds.

    Only readings of O inside [0, split) are read; V (10% of O) chooses the epoch; n_mask = |T|.

    Args:
        ds: Dataset.
        geo: Geometry (O, T, key).
        bb: Backbone.

    Returns:
        The fitted IGNNK with the best epoch's weights.
    """
    name, scheme, i = geo.key
    val = ei.split_validation(geo.obs, bb.cfg.val_node_frac, stable_seed("e13-ignnk-val", name, scheme, i))
    return ei.train_ignnk(ds.values, ds.valid, geo.obs, (0, simple.eval_split(ds)), val, bb.adj, bb.cfg,
                          stable_seed("e13-ignnk", name, scheme, i), n_mask=int(geo.unobs.size))


def ignnk_scores(model: ei.FittedIGNNK, ds: Dataset, geo: Geometry, times: TimeScheme, cfg: ec.E7Config
                 ) -> tuple[BaseScores, dict[str, float]]:
    """The four base inputs from the trained network: S_Gamma, S_LOO, abs_err and keep.

    Args:
        model: Trained IGNNK.
        ds: Dataset.
        geo: Geometry.
        times: TimeScheme "blocks".
        cfg: E11 settings (k_search).

    Returns:
        (BaseScores, seconds of gamma_fwd, loo_fwd, target_fwd).

    Raises:
        ValueError: If times is not a block scheme.
    """
    if times.name != "blocks":
        raise ValueError("the IGNNK forward passes need the block scheme")
    graph = np.union1d(geo.obs, geo.unobs)
    sec: dict[str, float] = {}
    t0 = time.perf_counter()
    s_gamma = mask_scores(model, ds, graph, geo.obs, geo.masks, times.cal_blocks, cfg.k_search, "Gamma")
    sec["gamma_fwd"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    s_loo = mask_scores(model, ds, graph, geo.obs, e12.loo_masks(geo.obs), times.cal_blocks, cfg.k_search, "LOO")
    sec["loo_fwd"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    abs_err, keep = target_errors(model, ds, graph, geo.obs, geo.unobs, times.test_blocks, cfg.k_search)
    sec["target_fwd"] = time.perf_counter() - t0
    return BaseScores(s_gamma=s_gamma, s_loo=s_loo, abs_err=abs_err, keep=keep), sec


# ----------------------------------------------------------------------------- KRG reference (check of calibrate)


def krg_reference(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, base: str = "krg"
                  ) -> tuple[Geometry, TimeScheme, BaseScores, ea.Prepared]:
    """KRG's (or LR's) four inputs on E7's per-time sampling, as e11_dev / e12_ours compute them.

    S_Gamma = prepare_deployment(keep_arrays=True, keep_scores=True).kept.scores[base]; S_LOO = e7_common.
    unit_residuals on e12_ours.loo_masks (e12_ours.py:324-325); abs_err and keep = prep.debug. The geometry is
    prepare_geometry's and is checked against prep.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E11 settings.
        base: "krg" or "lr".

    Returns:
        (geometry, pointwise time scheme, scores, prep).

    Raises:
        RuntimeError: If prepare_geometry does not reproduce prep.
    """
    prep = ea.prepare_deployment(ds, scheme, i, cfg, keep_arrays=True, keep_scores=True)
    kept, dbg = prep.kept, prep.debug
    if kept is None or dbg is None:
        raise RuntimeError("prepare_deployment kept no arrays")
    geo = prepare_geometry(ds, scheme, i, cfg)
    same = (np.array_equal(geo.unobs, prep.unobs) and np.array_equal(geo.obs, prep.obs)
            and np.array_equal(geo.phi_u, prep.phi_u) and np.array_equal(geo.z_u, prep.z_u)
            and np.array_equal(geo.unit_sensor, prep.unit_sensor) and np.array_equal(geo.phi_t, prep.phi_t)
            and np.array_equal(geo.m_idx, prep.m_idx) and np.array_equal(geo.n_dom, prep.n_dom)
            and np.array_equal(geo.flag, prep.flag) and geo.eps == float(kept.eps))
    if not same:
        raise RuntimeError(f"{prep.key}: prepare_geometry differs from prepare_deployment")
    times = pointwise_scheme(ds, geo, cfg)
    if not np.array_equal(times.ts_cal, kept.ts_cal) or times.ts_test.size != prep.n_test:
        raise RuntimeError(f"{prep.key}: pointwise times differ from prepare_deployment")
    gm = e12.loo_masks(prep.obs)
    ur = ec.unit_residuals(ds, prep.obs, gm, np.arange(len(gm)), kept.ts_cal, cfg, kept.beta, kept.cov, eps=kept.eps)
    scores = BaseScores(s_gamma=kept.scores[base], s_loo=ur.scores(base, "abs"), abs_err=dbg.abs_err[base],
                        keep=dbg.keep)
    return geo, times, scores, prep


# ----------------------------------------------------------------------------- one deployment


def _peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (ru_maxrss: bytes on macOS, KiB on Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def run_deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, bb: Backbone
                   ) -> tuple[pd.DataFrame, dict[str, object]]:
    """One deployment: geometry, IGNNK trained once, three groups of forward passes, the six variants.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E11 settings.
        bb: IGNNK configuration and W of the dataset.

    Returns:
        (targets.csv rows, deploy.csv row).
    """
    t_all = time.perf_counter()
    load1 = os.getloadavg()[0]
    sec = dict.fromkeys(STAGES, 0.0)
    t0 = time.perf_counter()
    geo = prepare_geometry(ds, scheme, i, cfg)
    times = block_scheme(ds, geo)
    sec["geometry"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    model = train_backbone(ds, geo, bb)
    sec["train"] = time.perf_counter() - t0
    scores, sec_fwd = ignnk_scores(model, ds, geo, times, cfg)
    sec.update(sec_fwd)
    t0 = time.perf_counter()
    feats = context_inputs(ds, geo, times, cfg)
    sec["features"] = time.perf_counter() - t0
    cal = calibrate(ds, geo, times, feats, scores, BASE)
    sec.update(cal.sec)
    sec["total"] = time.perf_counter() - t_all
    info = model.info
    name, sch, dep = geo.key
    keep = scores.keep
    row: dict[str, object] = {
        "dataset": name, "scheme": sch, "deploy": dep, "base": BASE, "n_unobserved": int(geo.unobs.size),
        "n_observed": int(geo.obs.size), "frac": geo.frac, "k_clusters": geo.k_clusters,
        "n_units": int(geo.unit_sensor.size), "n_masks": len(geo.masks), "n_cal": int(times.ts_cal.size),
        "n_test": int(times.ts_test.size), "n_cal_blocks": int(times.cal_blocks.size),
        "n_test_blocks": int(times.test_blocks.size), "n_fit": int(times.h_fit.size), "n_cal_half": int(times.h_cal.size),
        "epochs_max": int(bb.cfg.epochs), "epochs_run": int(info.epochs_run), "best_epoch": int(info.best_epoch),
        "best_val_mae": float(info.best_val_mae),
        "train_loss_last": float(info.curve[-1]["train_loss"]) if info.curve else NAN,
        "train_loss_best": float(info.curve[info.best_epoch]["train_loss"]) if info.best_epoch >= 0 else NAN,
        "val_mae_last": float(info.curve[-1]["val_mae"]) if info.curve else NAN,
        "iters_per_epoch": int(info.iters_per_epoch), "n_sub": int(info.n_sub), "n_mask": int(info.n_mask),
        "e_max": float(info.e_max), "n_val_nodes": int(model.val_nodes.size),
        "val_nodes": ";".join(str(int(v)) for v in model.val_nodes), "train_segment_end": int(info.train_segment[1]),
        "mae_target": float(scores.abs_err[keep].mean()) if keep.any() else NAN,
        "n_target_pairs": int(keep.sum()),
        "n_gamma_pairs": int((~np.isnan(scores.s_gamma)).sum()), "n_loo_pairs": int((~np.isnan(scores.s_loo)).sum()),
        "cal_blocks": ";".join(str(int(b)) for b in times.cal_blocks),
        **cal.record, "load1": load1, "peak_rss_mb": _peak_rss_mb(), **{f"sec_{k}": sec[k] for k in STAGES},
    }
    bits = []
    for var in ("loo_global_sc", "loo_t_sc", "gam_nt_global", "t_gbm"):
        sel = cal.targets[cal.targets["variant"] == var]
        tot = sel["n_pairs"].sum()
        bits.append(f"{var} {float((sel['cov'] * sel['n_pairs']).sum() / tot) if tot else NAN:.3f}")
    logger.info("%s %s #%d |T|=%d |O|=%d N_u=%d | epochs %d best %d val MAE %.3f | T MAE %.3f | cov %s | %.1fs "
                "(geometry %.1f, train %.1f, gamma %.1f, loo %.1f, T %.1f, features %.1f, difficulty %.1f, gbm %.1f, "
                "gbm loo %.1f, variants %.1f) | peak %.0f MB", name, sch, dep, geo.unobs.size, geo.obs.size,
                geo.unit_sensor.size, info.epochs_run, info.best_epoch, info.best_val_mae, row["mae_target"],
                ", ".join(bits), sec["total"], sec["geometry"], sec["train"], sec["gamma_fwd"], sec["loo_fwd"],
                sec["target_fwd"], sec["features"], sec["difficulty"], sec["gbm"], sec["gbm_loo"], sec["variants"],
                row["peak_rss_mb"])
    return cal.targets, row


# ----------------------------------------------------------------------------- run


def _thread_setup() -> None:
    """torch to one intra-op and one inter-op thread (BLAS: threadpool_limits in the caller, env variables)."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already set or parallel work started; intra-op is what the forward passes use
        logger.warning("torch inter-op threads could not be set (now %d)", torch.get_num_interop_threads())


def _external_files() -> dict[str, object]:
    """sha256 of the external IGNNK file actually loaded and the pinned value."""
    path = ei.IGNNK_DIR / "basic_structure.py"
    return {"commit": ei.IGNNK_COMMIT, "file": str(path.relative_to(ei.ROOT)),
            "sha256": e10._sha256(path) if path.exists() else None, "sha256_pinned": ei.IGNNK_MODEL_SHA256}


def _splits_summary(splits_dir: Path, datasets: list[str]) -> dict[str, object]:
    """The split files of the datasets with their sha256, and the sha256 of meta*.json and admin_units.csv."""
    files = sorted(p for name in datasets for p in splits_dir.glob(f"splits_{name}_*.npz"))
    other = sorted(p for p in splits_dir.iterdir() if p.suffix in (".json", ".csv")) if splits_dir.is_dir() else []
    return {"dir": str(splits_dir), "splits_sha256": {p.name: e10._sha256(p) for p in files},
            "other_sha256": {p.name: e10._sha256(p) for p in other}}


def _cmd_run(args: argparse.Namespace) -> None:
    """The run subcommand: frozen splits, one thread everywhere, deployment after deployment."""
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    _thread_setup()
    restore = es.install(args.splits_dir)
    try:
        with threadpool_limits(limits=1):
            _run(args)
    finally:
        restore()


def _run(args: argparse.Namespace) -> None:
    """Body of the run subcommand (outputs and resume as e12_ours._run)."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    targets: list[pd.DataFrame] = []
    deploys: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        targets, deploys, failures, done = e10._resume_state(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    command = " ".join(f"{k}={os.environ.get(k)}" for k in e11.ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    env = e10._environment(args.data_dir, args.datasets)
    env["code_sha256"] = {f: e10._sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()}
    env["thread_pools"] = ", ".join(f"{d.get('internal_api')}:{d.get('num_threads')}" for d in threadpool_info())
    env.update({"torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(), "machine": platform.machine()})
    backbones = {name: make_backbone(args.data_dir, name, args.epochs) for name in args.datasets}
    snapshot = {
        "config": dataclasses.asdict(cfg),
        "e13c": {"design": "plan/E13_design.md 3, 8", "base": BASE, "variants": list(VARIANTS), "alpha": ALPHA,
                 "k_u": e11.K_U, "gbm": e11.GBM_PARAMS, "gbm_max_samples": e11.GBM_MAX_SAMPLES,
                 "n_folds": e11.N_FOLDS, "floor_q": e11.FLOOR_Q, "device": args.device,
                 "blocks": {"h": simple.BLOCK_H, "n_cal": simple.N_CAL_BLOCKS, "n_test": simple.N_TEST_BLOCKS,
                            "seed": "stable_seed('e5-blocks', dataset, scheme, deploy)",
                            "halves": "stable_seed('e13-half', dataset, scheme, deploy): first n // 2 blocks H_fit"},
                 "seeds": ["stable_seed('e13-ignnk', dataset, scheme, deploy) (training)",
                           "stable_seed('e13-ignnk-val', dataset, scheme, deploy) (V)",
                           f"stable_seed('e11-gbm', dataset, scheme, deploy, '{BASE}')",
                           f"stable_seed('e12-gbm-loo', dataset, scheme, deploy, '{BASE}')"],
                 "ignnk": {name: {"config": dataclasses.asdict(b.cfg), "graph": b.graph_info}
                           for name, b in backbones.items()},
                 "external": _external_files(), "splits": _splits_summary(Path(args.splits_dir), args.datasets)},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": command, "environment": env,
    }
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(snapshot, indent=2, default=str))
    logger.info("E13-C %s -> %s; datasets %s; schemes %s; deployments %d..%d; epochs %s; thread pools %s; torch %d",
                BASE, args.out_dir, args.datasets, args.schemes, args.deploy_start, args.deploy_end - 1,
                {n: b.cfg.epochs for n, b in backbones.items()}, env["thread_pools"], torch.get_num_threads())
    for name in args.datasets:
        ds = e10.load_dataset(args.data_dir, name, cfg)
        for scheme in args.schemes:
            for i in range(args.deploy_start, args.deploy_end):
                if (name, scheme, i) in done:
                    continue
                try:
                    t_rows, d_row = run_deployment(ds, scheme, i, cfg, backbones[name])
                except FAILURES as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "error": repr(exc)})
                    e10.write_outputs(args.out_dir, targets, deploys, failures)
                    continue
                targets.append(t_rows)
                deploys.append(d_row)
                done.add((name, scheme, i))
                failures = [f for f in failures if (str(f["dataset"]), str(f["scheme"]), int(f["deploy"])) not in done]
                e10.write_outputs(args.out_dir, targets, deploys, failures)
        del ds
    logger.info("done: %d deployments, %d failures -> %s", len(done), len(failures), args.out_dir)


def _cmd_check_krg(args: argparse.Namespace) -> None:
    """The check-krg subcommand: calibrate on KRG's inputs (per-time sampling) against a targets.csv of e12_ours."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    restore = es.install(args.splits_dir)
    try:
        with threadpool_limits(limits=1):
            cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
            ds = e10.load_dataset(args.data_dir, args.dataset, cfg)
            geo, times, scores, _prep = krg_reference(ds, args.scheme, args.deploy, cfg, args.base)
            cal = calibrate(ds, geo, times, context_inputs(ds, geo, times, cfg), scores, args.base)
    finally:
        restore()
    for ref_path in args.ref:
        ref = pd.read_csv(ref_path)
        print(json.dumps({"ref": str(ref_path), **compare_targets(cal.targets, ref)}, indent=1))


def compare_targets(ours: pd.DataFrame, ref: pd.DataFrame) -> dict[str, object]:
    """Value-by-value comparison of targets.csv rows on (dataset, scheme, deploy, sensor, base, variant).

    Args:
        ours: Rows of calibrate.
        ref: Rows of e12_ours (any superset).

    Returns:
        Per numeric column: number of differing cells (NaN = NaN) and the largest absolute difference; rows matched.
    """
    key = ["dataset", "scheme", "deploy", "sensor", "base", "variant"]
    r = ref[key + [c for c in ref.columns if c not in key]].copy()
    m = ours.merge(r, on=key, how="left", suffixes=("", "_ref"), indicator=True)
    out: dict[str, object] = {"rows": len(ours), "matched": int((m["_merge"] == "both").sum())}
    for col in e11.TARGET_COLUMNS:
        if col in key:
            continue
        a = m[col].to_numpy(dtype=np.float64)
        b = m[f"{col}_ref"].to_numpy(dtype=np.float64)
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        with np.errstate(invalid="ignore"):
            diff = np.abs(a - b)
        fin = np.isfinite(diff)
        out[col] = {"n_diff": int((~same).sum()), "max_abs": float(diff[fin].max()) if fin.any() else 0.0}
    return out


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="IGNNK and the six variants on the frozen splits")
    run.add_argument("--splits-dir", type=Path, required=True, help="directory of e12_splits.py dump files")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", required=True, choices=list(DATASETS))
    run.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    run.add_argument("--deploy-start", type=int, required=True)
    run.add_argument("--deploy-end", type=int, required=True, help="exclusive")
    run.add_argument("--resume", action="store_true",
                     help="allow an existing --out-dir and skip the deployments already in its deploy.csv")
    run.add_argument("--epochs", type=int, default=None, help="epochs instead of the official 750 (tests)")
    run.add_argument("--device", default="cpu", choices=["cpu"],
                     help="the IGNNK adapter (e5_ignnk) keeps every tensor on the CPU")
    run.set_defaults(func=_cmd_run)
    chk = sub.add_parser("check-krg", help="calibrate on KRG's inputs against e12_ours targets.csv files")
    chk.add_argument("--splits-dir", type=Path, required=True)
    chk.add_argument("--data-dir", type=Path, required=True)
    chk.add_argument("--dataset", required=True)
    chk.add_argument("--scheme", required=True, choices=list(SCHEMES))
    chk.add_argument("--deploy", type=int, required=True)
    chk.add_argument("--base", default="krg", choices=list(e11.BASES))
    chk.add_argument("--ref", type=Path, nargs="+", required=True)
    chk.set_defaults(func=_cmd_check_krg)
    args = parser.parse_args(argv)
    if args.command == "run" and args.deploy_end <= args.deploy_start:
        parser.error("--deploy-end must exceed --deploy-start")
    return args


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the subcommand.

    Args:
        argv: Arguments (default sys.argv[1:]).
    """
    args = _parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
