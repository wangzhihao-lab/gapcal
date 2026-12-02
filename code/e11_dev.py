"""E11 development round: shrinkage, local matching, time-adaptive scale (design plan/E11_design.md v0).

Specification: plan/E11_design.md sections 1 (selection rule), 2 (shared quantities: 2.1 features, 2.2 shrinkage,
2.3 time factor), 3 (14 variants), 4 (outputs and report), 5 (tests), 6 (runs); plan/E10_design.md sections 2-3 for
the deployment, the difficulty model, the interpolation of xi and the variants carried over. Every deployment is
rebuilt by code/e7_assumptions.prepare_deployment(keep_arrays=True, keep_scores=True) with the E7 settings (k_u =
100) and the E10 quantities are computed with the functions of code/e10_local.py (product_matches, fit_difficulty,
unit_xi, point_xi). The test times are drawn again with e7_common.deployment / e7_common.times (seeds depend only
on the deployment; checked: the calibration times equal prep.kept.ts_cal).

New quantities (alpha = 0.10, delta = 0.10, bases KRG and LR):
* features (2.1): for a location with context C (target: O; pseudo-unit (a, M): O minus M) the K_FEAT = 5 nearest
  sensors of C (static, ties by sensor index); at time t the level L (mean of their valid readings), the spread S
  (sample standard deviation, ddof = 1, NaN below 2 readings), the change V (mean |y_t - y_{t-1}| over the sensors
  valid at t and at the previous time index t - 1 of the data; NaN at t = 0 or without such a sensor);
  x = (log(max(L, 0) + c), log(S + c), log(V + c), log d1), c = KeptScores.eps;
* shrinkage (2.2): leave-one-out sensor effect xi_a^(-u) of every valid pseudo-unit (sensors with >= 2 valid units),
  quintile bins of log d1 on the pool (coincident edges merged), per bin beta = sum xi_tilde xi_self / sum
  xi_tilde^2 clipped to [0, 1] (0 for an empty denominator), then a non-increasing isotonic regression in d1
  (weights sum xi_tilde^2); mu^s = b0 + b.z + beta(bin) xi_tilde for pseudo-units and targets;
* time factor (2.3): HistGradientBoostingRegressor(quantile 0.9) of s_tilde = S / exp(mu^s_u) on x, trained on at
  most 200,000 valid (pseudo-unit, time) pairs of H_fit, cross-fitted over 5 sensor folds (seed
  stable_seed("e11-gbm", dataset, scheme, deployment, base)); the pseudo-units of fold k are predicted by the model
  without fold k, the targets by the mean of the 5 models; h = max(prediction, floor), floor = 1% quantile of the
  pseudo-unit predictions on H_cal. t_level replaces the model by decile bins of log(L+ + c) (NaN its own bin):
  h = 0.9 quantile of s_tilde in the bin / 0.9 quantile over all, same folds and the same floor rule.

Variants (design 3, simplest first): gamma_global, g, n_match, ns_match, n_l4, ns_l4, t_level, t_gbm, t_gbm_l4,
pac, pac_n, pac_ns, pac_ns_l4, pac_t; interval yhat +- w[v, t].

Subcommands:
* run: writes in --out-dir targets.csv (deployment x target x base x variant: cov, width, is, n_pairs, q0, kappa,
  mu, log_d1, n_dom, flag, m), deploy.csv (one row per deployment: the E10 columns, the betas and bin edges, GBM
  sample sizes, seconds per step), config.json, failures.csv; written via .tmp and rename, deploy.csv last, as
  code/e10_local.py; --resume keeps only the deployments of deploy.csv; --deploy-end is exclusive.
* report: tables 0-6 of design 4; every number is computed here from the CSV files.

Run (from the project root; one process, every thread pool limited to 1 thread):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/e11_dev.py run --data-dir data --out-dir runs/e11_dev/aqi36 \
    --log-file logs/e11_dev_aqi36.log --datasets aqi36 --deploy-start 0 --deploy-end 30 \
    > logs/e11_dev_aqi36.out 2>&1 &
Report (from the project root):
    .venv/bin/python -I code/e11_dev.py report \
    --runs runs/e11_dev --e7 runs/e7_20261109_201509 runs/e6_20261110 --e10 runs/e10_20261110 \
    --out evidence/E11_dev.md
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_info, threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7_assumptions as ea
import e7_common as ec
import e7_ours as eo
import e10_local as e10
from uk_e7_report import Interval, md_table, t_interval
from uk_gate1 import Dataset, stable_seed

__all__ = [
    "VARIANTS",
    "E11Output",
    "LevelBins",
    "Shrinkage",
    "context_features",
    "context_neighbours",
    "d1_edges",
    "evaluate",
    "feature_matrix",
    "fit_fold_models",
    "fit_level_models",
    "fit_shrinkage",
    "isotonic_nonincreasing",
    "main",
    "per_deploy_metrics",
    "predict_by_fold",
    "predict_mean",
    "run_deployment",
    "select_variants",
    "self_effects",
    "sensor_folds",
    "unit_neighbours",
    "write_report",
]

logger = logging.getLogger(__name__)

ALPHA = e10.ALPHA
DELTA = e10.DELTA
BASES = e10.BASES
SCHEMES = e10.SCHEMES
K_U = e10.K_U
DATASETS = e10.DATASETS
PLAN_DEPLOYS = e10.PLAN_DEPLOYS
K_FEAT = 5
N_D1_BINS = 5
LAM = 4.0
GBM_MAX_SAMPLES = 200_000
GBM_PARAMS: dict[str, object] = {"loss": "quantile", "quantile": 0.9, "max_iter": 200, "learning_rate": 0.1,
                                 "max_leaf_nodes": 15, "min_samples_leaf": 200}
N_FOLDS = 5
FLOOR_Q = 0.01
N_LEVEL_BINS = 10
SCALE_LEVEL = 0.9
PRED_ROWS = 2_000_000
FEAT_CHUNK = 256
VARIANTS = ("gamma_global", "g", "n_match", "ns_match", "n_l4", "ns_l4", "t_level", "t_gbm", "t_gbm_l4",
            "pac", "pac_n", "pac_ns", "pac_ns_l4", "pac_t")
M_VARIANTS = VARIANTS[:9]
PAC_VARIANTS = VARIANTS[9:]
MU_OF = {"n_match": "mu", "n_l4": "mu", "pac_n": "mu", "ns_match": "mus", "ns_l4": "mus", "t_level": "mus",
         "t_gbm": "mus", "t_gbm_l4": "mus", "pac_ns": "mus", "pac_ns_l4": "mus", "pac_t": "mus"}
ENV_DATASETS = ("aqi36", "aqi437", "aurn_pm25", "nrel_al", "aqs_pm25")
SELECT_SCHEMES = ("cluster", "isolated")
TIE_TOL = 0.01
LOC_LEVEL = e10.LOC_LEVEL
LOC_TOL = e10.LOC_TOL
LOC_TARGET = e10.LOC_TARGET
NOMINAL_MEAN, NOMINAL_UPPER = e10.NOMINAL_MEAN, e10.NOMINAL_UPPER
LOW_DEPLOY = e10.LOW_DEPLOY
WRITE_EVERY_SEC = e10.WRITE_EVERY_SEC
KEY = e10.KEY
TARGET_COLUMNS = ("dataset", "scheme", "deploy", "sensor", "base", "variant", "cov", "width", "is", "n_pairs", "q0",
                  "kappa", "mu", "log_d1", "n_dom", "flag", "m")
STAGES = ("prepare", "gamma", "match", "features", "model", "gbm", "level", "variants", "total")
CODE_FILES = ("e11_dev.py", *e10.CODE_FILES)
ENV_THREADS = e10.ENV_THREADS
FAILURES = e10.FAILURES
NAN = float("nan")


# ----------------------------------------------------------------------------- features (design 2.1)


def context_neighbours(dist: np.ndarray, points: np.ndarray, context: np.ndarray, k: int = K_FEAT) -> np.ndarray:
    """The k nearest context sensors of every point (static; ties by sensor index).

    Args:
        dist: (n_sensors, n_sensors) distances (km).
        points: Point sensors.
        context: Context sensors C (any order; they are sorted first, so ties go to the smaller index).
        k: Neighbours kept.

    Returns:
        (len(points), k) sensor indices, nearest first, -1 padded when C has fewer than k sensors.
    """
    cand = np.sort(np.asarray(context, dtype=int))
    points = np.asarray(points, dtype=int)
    out = np.full((points.size, k), -1, dtype=int)
    if cand.size == 0 or points.size == 0:
        return out
    kk = min(k, cand.size)
    order = np.argsort(dist[np.ix_(points, cand)], axis=1, kind="stable")[:, :kk]
    out[:, :kk] = cand[order]
    return out


def unit_neighbours(dist: np.ndarray, obs: np.ndarray, masks: Sequence[np.ndarray], k: int = K_FEAT) -> np.ndarray:
    """Neighbours of every pseudo-unit (a, M) in its context O minus M (canonical pseudo-unit order).

    Args:
        dist: (n_sensors, n_sensors) distances (km).
        obs: Observed sensors O.
        masks: Sorted masked sensors of every mask, in the order of e7_common.unit_index.
        k: Neighbours kept.

    Returns:
        (N_u, k) sensor indices, -1 padded.
    """
    rows = [context_neighbours(dist, mk, np.setdiff1d(obs, mk), k) for mk in masks]
    return np.concatenate(rows) if rows else np.zeros((0, k), dtype=int)


def context_features(values: np.ndarray, valid: np.ndarray, ts: np.ndarray, nb: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Level, spread and change of the neighbours' readings at the given times (design 2.1).

    Args:
        values: (n_time, n_sensors) readings.
        valid: (n_time, n_sensors) valid readings.
        ts: Time indices into the data.
        nb: (n_points, k) neighbour sensors, -1 padded (padding counts as missing).

    Returns:
        (L, S, V), each (len(ts), n_points): mean of the valid readings; their sample standard deviation (ddof = 1,
        NaN below 2 readings); mean |y_t - y_{t-1}| over the neighbours valid at t and t - 1 (NaN at t = 0 or
        without such a neighbour). L is NaN without a valid reading.
    """
    ts = np.asarray(ts, dtype=int)
    nb = np.asarray(nb, dtype=int)
    pad = nb < 0
    nbc = np.maximum(nb, 0)
    cur = values[ts][:, nbc].astype(np.float64)
    ok = valid[ts][:, nbc] & ~pad[None, :, :]
    prev_t = np.maximum(ts - 1, 0)
    prev = values[prev_t][:, nbc].astype(np.float64)
    ok_prev = valid[prev_t][:, nbc] & ~pad[None, :, :] & (ts >= 1)[:, None, None]
    n = ok.sum(axis=2)
    x = np.where(ok, cur, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        level = np.where(n > 0, x.sum(axis=2) / n, np.nan)
        dev = np.where(ok, cur - level[:, :, None], 0.0)
        spread = np.where(n >= 2, np.sqrt((dev**2).sum(axis=2) / np.maximum(n - 1, 1)), np.nan)
        both = ok & ok_prev
        nb_both = both.sum(axis=2)
        diff = np.where(both, np.abs(cur - np.where(both, prev, 0.0)), 0.0)
        change = np.where(nb_both > 0, diff.sum(axis=2) / nb_both, np.nan)
    return level, spread, change


def feature_matrix(level: np.ndarray, spread: np.ndarray, change: np.ndarray, log_d1: np.ndarray | float,
                   c: float) -> np.ndarray:
    """x = (log(max(L, 0) + c), log(S + c), log(V + c), log d1), NaN kept.

    Args:
        level: L (any shape).
        spread: S (same shape).
        change: V (same shape).
        log_d1: log d1 broadcast to the same shape.
        c: Offset (KeptScores.eps, the floor of sigma_hat).

    Returns:
        (..., 4) float64 features.
    """
    level, spread, change = (np.asarray(a, dtype=np.float64) for a in (level, spread, change))
    with np.errstate(invalid="ignore"):
        cols = [np.log(np.maximum(level, 0.0) + c), np.log(spread + c), np.log(change + c),
                np.broadcast_to(np.asarray(log_d1, dtype=np.float64), np.shape(level))]
    return np.stack(cols, axis=-1)


def _features_by_chunk(ds: Dataset, ts: np.ndarray, nb: np.ndarray, chunk: int = FEAT_CHUNK
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """context_features over point chunks, stored float32 with points first: (n_points, len(ts)) each."""
    n_p = nb.shape[0]
    out = [np.empty((n_p, ts.size), dtype=np.float32) for _ in range(3)]
    for c0 in range(0, n_p, chunk):
        parts = context_features(ds.values, ds.valid, ts, nb[c0 : c0 + chunk])
        for arr, p in zip(out, parts, strict=True):
            arr[c0 : c0 + chunk] = p.T
    return out[0], out[1], out[2]


# ----------------------------------------------------------------------------- shrinkage (design 2.2)


def self_effects(logq: np.ndarray, z: np.ndarray, sensor: np.ndarray, fit: e10.Difficulty) -> np.ndarray:
    """Leave-one-out sensor effect xi_a^(-u) of every valid pseudo-unit.

    xi_a^(-u) = mean over the other valid units of sensor a of (log Q^fit - b.z), minus b0 (b and b0 from the full
    fit). Units with a non-finite log Q, and the units of sensors with a single valid unit, get NaN.

    Args:
        logq: (N_u,) log Q_u^fit (non-finite: not valid).
        z: (N_u, p) standardised configurations.
        sensor: (N_u,) own sensor of every unit.
        fit: The difficulty model fitted on the same logq.

    Returns:
        (N_u,) xi_a^(-u), NaN where it does not exist.
    """
    logq = np.asarray(logq, dtype=np.float64)
    ok = np.isfinite(logq)
    resid = np.where(ok, logq - np.asarray(z, dtype=np.float64) @ fit.b, 0.0)
    n_sens = int(max(np.max(sensor, initial=0), np.max(fit.sensors, initial=0))) + 1
    tot = np.bincount(sensor, weights=resid, minlength=n_sens)
    cnt = np.bincount(sensor, weights=ok.astype(np.float64), minlength=n_sens)
    n_a = cnt[sensor]
    out = np.full(logq.size, np.nan)
    use = ok & (n_a >= 2)
    out[use] = (tot[sensor][use] - resid[use]) / (n_a[use] - 1.0) - fit.b0
    return out


def d1_edges(log_d1_pool: np.ndarray, n_bins: int = N_D1_BINS) -> np.ndarray:
    """Inner quantile edges of log d1 on the pool (coincident edges merged).

    Args:
        log_d1_pool: log d1 of every pseudo-unit of the pool.
        n_bins: Bins before merging.

    Returns:
        Sorted distinct edges (at most n_bins - 1); bin(x) = number of edges <= x.
    """
    x = np.asarray(log_d1_pool, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.zeros(0)
    return np.unique(np.quantile(x, np.arange(1, n_bins) / n_bins))


def isotonic_nonincreasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares non-increasing fit (pool adjacent violators).

    A pooled block with zero total weight takes the plain mean of its values.

    Args:
        y: Values in increasing order of the covariate.
        w: Non-negative weights.

    Returns:
        The fitted non-increasing values.
    """
    blocks: list[list[float]] = []  # [sum w y, sum w, sum y, count]
    for yi, wi in zip(np.asarray(y, dtype=np.float64), np.asarray(w, dtype=np.float64), strict=True):
        blocks.append([wi * yi, wi, yi, 1.0])
        while len(blocks) >= 2 and _block_value(blocks[-2]) < _block_value(blocks[-1]):
            b = blocks.pop()
            for j in range(4):
                blocks[-1][j] += b[j]
    return np.concatenate([np.full(int(b[3]), _block_value(b)) for b in blocks]) if blocks else np.zeros(0)


def _block_value(b: list[float]) -> float:
    """Value of a PAVA block: weighted mean, plain mean at zero weight."""
    return b[0] / b[1] if b[1] > 0 else b[2] / b[3]


@dataclass(frozen=True)
class Shrinkage:
    """Shrinkage coefficients by log d1 bin (design 2.2).

    Attributes:
        edges: Inner edges of the bins.
        raw: Per-bin least-squares beta clipped to [0, 1] (0 for an empty denominator).
        weights: Per-bin sum of xi_tilde^2 over the units that take part.
        betas: Non-increasing isotonic fit of raw (the betas used).
        n_used: Units that take part (finite xi_a^(-u)).
    """

    edges: np.ndarray
    raw: np.ndarray
    weights: np.ndarray
    betas: np.ndarray
    n_used: int

    def bin_of(self, log_d1: np.ndarray) -> np.ndarray:
        """Bin of every value (values beyond both ends go to the nearest end bin)."""
        return np.searchsorted(self.edges, np.asarray(log_d1, dtype=np.float64), side="right")

    def beta_of(self, log_d1: np.ndarray) -> np.ndarray:
        """beta of the bin of every value."""
        return self.betas[self.bin_of(log_d1)]


def fit_shrinkage(xi_tilde: np.ndarray, xi_self: np.ndarray, log_d1: np.ndarray, edges: np.ndarray) -> Shrinkage:
    """Per-bin regression through the origin of xi_a^(-u) on xi_tilde_u, clipped, then made non-increasing in d1.

    Args:
        xi_tilde: (N_u,) interpolated neighbour effect of every pseudo-unit.
        xi_self: (N_u,) leave-one-out own-sensor effect (NaN: the unit does not take part).
        log_d1: (N_u,) log d1 of every pseudo-unit.
        edges: Bin edges (d1_edges of the pool).

    Returns:
        Shrinkage.
    """
    n_bins = edges.size + 1
    xt = np.asarray(xi_tilde, dtype=np.float64)
    xs = np.asarray(xi_self, dtype=np.float64)
    use = np.isfinite(xs) & np.isfinite(xt)
    b = np.searchsorted(edges, np.asarray(log_d1, dtype=np.float64), side="right")[use]
    num = np.bincount(b, weights=xt[use] * xs[use], minlength=n_bins)
    den = np.bincount(b, weights=xt[use] ** 2, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(den > 0, num / den, 0.0)
    raw = np.clip(raw, 0.0, 1.0)
    betas = isotonic_nonincreasing(raw, den)
    return Shrinkage(edges=np.asarray(edges, dtype=np.float64), raw=raw, weights=den, betas=betas,
                     n_used=int(use.sum()))


# ----------------------------------------------------------------------------- time factor (design 2.3)


class Predictor(Protocol):
    """Anything with predict(X) -> (n,) (a fitted HistGradientBoostingRegressor or LevelBins)."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predictions for the rows of X."""
        ...


def sensor_folds(sensors: np.ndarray, n_sensors: int, n_folds: int, rng: np.random.Generator) -> np.ndarray:
    """Random balanced fold of every sensor that has pseudo-units.

    Args:
        sensors: Distinct sensors with pseudo-units.
        n_sensors: Sensors of the dataset.
        n_folds: Folds.
        rng: Generator (the deployment's e11-gbm seed).

    Returns:
        (n_sensors,) fold 0..n_folds-1 of every listed sensor, -1 for the others; the j-th sensor of a random
        permutation goes to fold j mod n_folds.
    """
    out = np.full(n_sensors, -1, dtype=int)
    perm = rng.permutation(np.asarray(sensors, dtype=int))
    out[perm] = np.arange(perm.size) % n_folds
    return out


def fit_fold_models(x: np.ndarray, y: np.ndarray, fold: np.ndarray, n_folds: int, seed: int
                    ) -> list[HistGradientBoostingRegressor]:
    """One quantile-0.9 HistGradientBoostingRegressor per fold, trained on the rows of the other folds.

    Args:
        x: (n, 4) features of the training pairs.
        y: (n,) targets s_tilde.
        fold: (n,) fold of the sensor of every row.
        n_folds: Folds.
        seed: random_state of every model.

    Returns:
        Model k (trained without the rows of fold k), k = 0..n_folds-1.

    Raises:
        ValueError: If the training rows of a fold are empty.
    """
    models: list[HistGradientBoostingRegressor] = []
    for k in range(n_folds):
        tr = fold != k
        if not tr.any():
            raise ValueError(f"fold {k}: no training rows outside the fold")
        m = HistGradientBoostingRegressor(**GBM_PARAMS, random_state=seed)  # type: ignore[arg-type]
        models.append(m.fit(x[tr], y[tr]))
    return models


@dataclass(frozen=True)
class LevelBins:
    """t_level scale: decile bins of the level feature (column 0), NaN its own bin.

    Attributes:
        edges: Inner decile edges of the finite level values (coincident edges merged).
        ratios: (edges.size + 2,) 0.9 quantile of s_tilde in each finite bin, then in the NaN bin, over the 0.9
            quantile of all; 1 for an empty bin.
    """

    edges: np.ndarray
    ratios: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Ratio of the bin of every row (level = column 0)."""
        lv = np.asarray(X, dtype=np.float64)[:, 0]
        fin = np.isfinite(lv)
        b = np.full(lv.size, self.edges.size + 1, dtype=int)
        b[fin] = np.searchsorted(self.edges, lv[fin], side="right")
        return self.ratios[b]


def _fit_level(lv: np.ndarray, y: np.ndarray, n_bins: int = N_LEVEL_BINS) -> LevelBins:
    """LevelBins on one training set (0.9 quantile = needed_halfwidth at alpha = 0.1)."""
    fin = np.isfinite(lv)
    edges = (np.unique(np.quantile(lv[fin], np.arange(1, n_bins) / n_bins)) if fin.any() else np.zeros(0))
    total = float(eo.needed_halfwidth(y, 1.0 - SCALE_LEVEL))
    if not (math.isfinite(total) and total > 0):
        raise ValueError(f"t_level: overall 0.9 quantile {total} of s_tilde is not positive")
    b = np.full(lv.size, edges.size + 1, dtype=int)
    b[fin] = np.searchsorted(edges, lv[fin], side="right")
    ratios = np.ones(edges.size + 2)
    for j in range(edges.size + 2):
        sel = y[b == j]
        if sel.size:
            ratios[j] = float(eo.needed_halfwidth(sel, 1.0 - SCALE_LEVEL)) / total
    return LevelBins(edges=edges, ratios=ratios)


def fit_level_models(lv: np.ndarray, y: np.ndarray, fold: np.ndarray, n_folds: int) -> list[LevelBins]:
    """One LevelBins per fold, from the rows of the other folds.

    Args:
        lv: (n,) level feature log(max(L, 0) + c) of the training pairs.
        y: (n,) s_tilde.
        fold: (n,) fold of the sensor of every row.
        n_folds: Folds.

    Returns:
        Model k (without the rows of fold k).

    Raises:
        ValueError: If the training rows of a fold are empty.
    """
    out: list[LevelBins] = []
    for k in range(n_folds):
        tr = fold != k
        if not tr.any():
            raise ValueError(f"fold {k}: no training rows outside the fold")
        out.append(_fit_level(lv[tr], y[tr]))
    return out


def predict_by_fold(models: Sequence[Predictor], x: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Cross-fitted predictions: the rows of fold k by model k (rows with fold -1 get NaN).

    Args:
        models: Model k trained without fold k.
        x: (n, 4) features.
        fold: (n,) fold of every row.

    Returns:
        (n,) predictions.
    """
    out = np.full(x.shape[0], np.nan)
    for k, m in enumerate(models):
        sel = fold == k
        if sel.any():
            out[sel] = m.predict(x[sel])
    return out


def predict_mean(models: Sequence[Predictor], x: np.ndarray) -> np.ndarray:
    """Mean prediction of all fold models (the targets).

    Args:
        models: Fold models.
        x: (n, 4) features.

    Returns:
        (n,) mean predictions.
    """
    return np.mean([m.predict(x) for m in models], axis=0)


def _predict_units(models: Sequence[Predictor], feats: tuple[np.ndarray, np.ndarray, np.ndarray],
                   cols: np.ndarray, log_d1: np.ndarray, c: float, unit_fold: np.ndarray) -> np.ndarray:
    """Cross-fitted predictions of every pseudo-unit at the calibration columns cols, (N_u, cols.size)."""
    n_u = feats[0].shape[0]
    out = np.empty((n_u, cols.size))
    step = max(1, PRED_ROWS // max(cols.size, 1))
    for c0 in range(0, n_u, step):
        sl = slice(c0, c0 + step)
        x = feature_matrix(feats[0][sl][:, cols], feats[1][sl][:, cols], feats[2][sl][:, cols],
                           log_d1[sl][:, None], c)
        rows_fold = np.repeat(unit_fold[sl], cols.size)
        out[sl] = predict_by_fold(models, x.reshape(-1, 4), rows_fold).reshape(-1, cols.size)
    return out


def _floored(models: Sequence[Predictor], feats_u: tuple[np.ndarray, np.ndarray, np.ndarray], h_cal: np.ndarray,
             log_d1_u: np.ndarray, c: float, unit_fold: np.ndarray, x_t: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray, float]:
    """h of the pseudo-units on H_cal and of the targets on the test times, floored at the 1% quantile of the former.

    Returns:
        (h_u (N_u, |H_cal|), h_t (n_test, n_t), floor).

    Raises:
        RuntimeError: If the floor is not positive.
    """
    h_u = _predict_units(models, feats_u, h_cal, log_d1_u, c, unit_fold)
    fin = h_u[np.isfinite(h_u)]
    floor = float(np.quantile(fin, FLOOR_Q)) if fin.size else NAN
    if not (math.isfinite(floor) and floor > 0):
        raise RuntimeError(f"scale floor {floor} is not positive")
    n_t, n_test = x_t.shape[0], x_t.shape[1]
    h_t = predict_mean(models, x_t.reshape(-1, 4)).reshape(n_t, n_test).T
    return np.maximum(h_u, floor), np.maximum(h_t, floor), floor


# ----------------------------------------------------------------------------- evaluation


def evaluate(abs_err: np.ndarray, keep: np.ndarray, w: np.ndarray, alpha: float = ALPHA
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-target coverage, mean width, interval score and kappa of half-widths w (constant or time-varying).

    Args:
        abs_err: (n_test, n_t) absolute test errors (anything where keep is False).
        keep: (n_test, n_t) valid test pairs.
        w: (n_t,) constant or (n_test, n_t) time-varying half-widths (inf allowed).
        alpha: Level of the Winkler score 2w + (2/alpha)(|e| - w)_+ and of kappa (the 1 - alpha quantile).

    Returns:
        (cov, width, is, n_pairs, kappa): cov = share of valid pairs with |e| <= w; width = mean of 2w over the
        valid pairs (inf if one is unbounded); is = mean interval score (NaN if a pair is unbounded); kappa = the
        ceil((1 - alpha) n)-th smallest |e| / w over the valid pairs (|e| / inf = 0; 0 / 0 = 0; e / 0 = inf), the
        factor by which w must be multiplied for a time coverage of exactly 1 - alpha. All NaN without a pair.
    """
    keep = np.asarray(keep, dtype=bool)
    err = np.where(keep, abs_err, 0.0)
    ww = np.broadcast_to(np.asarray(w, dtype=np.float64)[None, :] if np.ndim(w) == 1 else np.asarray(w), err.shape)
    n_pairs = keep.sum(axis=0)
    has = n_pairs > 0
    nn = np.maximum(n_pairs, 1)
    cov = np.where(has, (keep & (err <= ww)).sum(axis=0) / nn, np.nan)
    fin = np.isfinite(ww)
    unb = (keep & ~fin).any(axis=0)
    wf = np.where(fin, ww, 0.0)
    width = np.where(keep, 2.0 * wf, 0.0).sum(axis=0) / nn
    isc = np.where(keep, 2.0 * wf + (2.0 / alpha) * np.maximum(err - wf, 0.0), 0.0).sum(axis=0) / nn
    width = np.where(has, np.where(unb, np.inf, width), np.nan)
    isc = np.where(has & ~unb, isc, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ww > 0, err / ww, np.where(err > 0, np.inf, 0.0))
    ratio = np.where(keep, ratio, np.nan)
    kappa = np.asarray(eo.needed_halfwidth(ratio.T, alpha), dtype=np.float64)
    return cov, width, isc, n_pairs, kappa


# ----------------------------------------------------------------------------- one deployment


@dataclass(frozen=True)
class E11Output:
    """Rows of one deployment.

    Attributes:
        targets: targets.csv rows (target x base x variant).
        deploy: deploy.csv row.
        prep: The prepared deployment (only with keep_prepared, for the tests).
        extra: Arrays for the tests (neighbours, features, mu, mu^s, shrinkage, h), only with keep_prepared.
    """

    targets: pd.DataFrame
    deploy: dict[str, object]
    prep: ea.Prepared | None = None
    extra: dict[str, object] | None = None


def _test_times(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, prep: ea.Prepared) -> np.ndarray:
    """Test times of the deployment, drawn again as prepare_deployment does (checked against prep).

    Raises:
        RuntimeError: If the deployment or the calibration times differ from prep.
    """
    unobs, obs, _f, _kc = ec.deployment(ds, scheme, i, cfg)
    _ts_train, ts_cal, _ts_val, ts_test = ec.times(ds, obs, scheme, i, cfg)
    kept = prep.kept
    if (kept is None or not np.array_equal(unobs, prep.unobs) or not np.array_equal(obs, prep.obs)
            or not np.array_equal(ts_cal, kept.ts_cal) or ts_test.size != prep.n_test):
        raise RuntimeError(f"{prep.key}: redrawn deployment or times differ from prepare_deployment")
    return ts_test


def _pad(values: np.ndarray, n: int) -> list[float]:
    """values as floats, NaN padded to n."""
    out = [float(v) for v in np.asarray(values, dtype=np.float64)[:n]]
    return out + [NAN] * (n - len(out))


def run_deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, *, keep_prepared: bool = False) -> E11Output:
    """One deployment: rebuild it as E7, fit the difficulty model, the shrinkage and the scale models, compute the
    14 variants on both bases.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings with k_u = 100 and alpha = 0.1.
        keep_prepared: Return the prepared deployment and intermediate arrays too (tests).

    Returns:
        E11Output.

    Raises:
        ValueError: If cfg.alpha or cfg.delta is not 0.1.
        RuntimeError: If prepare_deployment kept no arrays, or the redrawn masks, times or standardisation do not
            agree with the prepared deployment, or a scale floor is not positive.
    """
    if not np.isclose(cfg.alpha, ALPHA) or not np.isclose(cfg.delta, DELTA):
        raise ValueError(f"E11 is defined at alpha = {ALPHA}, delta = {DELTA}")
    t_all = time.perf_counter()
    load1 = os.getloadavg()[0]
    sec: dict[str, float] = dict.fromkeys(STAGES, 0.0)
    prep = ea.prepare_deployment(ds, scheme, i, cfg, keep_arrays=True, keep_scores=True)
    sec["prepare"] = time.perf_counter() - t_all
    kept, dbg = prep.kept, prep.debug
    if kept is None or dbg is None:
        raise RuntimeError(f"{prep.key}: prepare_deployment kept no scores or test errors")
    parts = prep.key
    name, sch, dep = parts

    t0 = time.perf_counter()
    ts_test = _test_times(ds, scheme, i, cfg, prep)
    masks = ec.gamma_masks(ds, prep.obs, cfg, parts)
    sensor_u, _mask_u = ec.unit_index(masks)
    if not np.array_equal(sensor_u, prep.unit_sensor):
        raise RuntimeError(f"{parts}: redrawn Gamma does not give prep.unit_sensor")
    st = eo.Standardizer.fit(prep.phi_u)
    if not np.array_equal(st.transform(prep.phi_u), prep.z_u):
        raise RuntimeError(f"{parts}: standardisation does not reproduce prep.z_u")
    z_t = st.transform(prep.phi_t)
    sec["gamma"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    l4_m, l4_pac, _m = e10.product_matches(z_t, prep.z_u, ds.dist[prep.unobs], prep.unit_sensor, LAM, ds.r_sph, K_U,
                                           cfg.m_max)
    sec["match"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    nb_u = unit_neighbours(ds.dist, prep.obs, masks.masks)
    nb_t = context_neighbours(ds.dist, prep.unobs, prep.obs)
    feats_u = _features_by_chunk(ds, kept.ts_cal, nb_u)
    lt, st_, vt = (a.T.astype(np.float32) for a in context_features(ds.values, ds.valid, ts_test, nb_t))
    c = float(kept.eps)
    x_t = feature_matrix(lt, st_, vt, prep.phi_t[:, 0][:, None], c)  # (n_t, n_test, 4); float32 inputs as units
    log_d1_u = prep.phi_u[:, 0]
    sec["features"] = time.perf_counter() - t0

    n_cal = prep.n_cal
    h_fit = ea.half_columns(n_cal, parts)
    h_cal = np.setdiff1d(np.arange(n_cal), h_fit, assume_unique=True)
    tag = ea.alpha_tag(ALPHA)
    nt = prep.unobs.size
    n_sens = ds.dist.shape[0]
    edges = d1_edges(log_d1_u)
    has_units = np.unique(prep.unit_sensor)
    row: dict[str, object] = {"dataset": name, "scheme": sch, "deploy": dep, "n_unobserved": int(nt),
                              "n_observed": int(prep.obs.size), "n_units": int(prep.phi_u.shape[0]),
                              "n_cal": int(n_cal), "n_fit": int(h_fit.size), "n_cal_half": int(h_cal.size),
                              "n_test": int(ts_test.size), "n_d1_bins": int(edges.size + 1),
                              **{f"d1_edge{j + 1}": v for j, v in enumerate(_pad(edges, N_D1_BINS - 1))}}
    frames: list[pd.DataFrame] = []
    log_bits: list[str] = []
    extra: dict[str, object] = {"z_t": z_t, "masks": masks, "nb_u": nb_u, "nb_t": nb_t, "feats_u": feats_u,
                                "x_t": x_t, "ts_test": ts_test, "h_fit": h_fit, "h_cal": h_cal, "l4_m": l4_m,
                                "l4_pac": l4_pac}
    for base in BASES:
        t0 = time.perf_counter()
        s = kept.scores[base]
        q_fit = np.asarray(eo.needed_halfwidth(s[:, h_fit], ALPHA), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            logq = np.where(np.isfinite(q_fit) & (q_fit > 0), np.log(q_fit), np.nan)
        fit = e10.fit_difficulty(logq, prep.z_u, prep.unit_sensor)
        xi_full = fit.xi_of(n_sens)
        xt_u = e10.unit_xi(ds.dist, prep.obs, masks.masks, xi_full)
        xt_t = e10.point_xi(ds.dist, prep.unobs, prep.obs, xi_full)
        mu_u = fit.b0 + prep.z_u @ fit.b + xt_u
        mu_t = fit.b0 + z_t @ fit.b + xt_t
        shr = fit_shrinkage(xt_u, self_effects(logq, prep.z_u, prep.unit_sensor, fit), log_d1_u, edges)
        mus_u = fit.b0 + prep.z_u @ fit.b + shr.beta_of(log_d1_u) * xt_u
        mus_t = fit.b0 + z_t @ fit.b + shr.beta_of(prep.phi_t[:, 0]) * xt_t
        e_u, e_t, es_u, es_t = np.exp(mu_u), np.exp(mu_t), np.exp(mus_u), np.exp(mus_t)
        sec["model"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        seed = stable_seed("e11-gbm", name, sch, dep, base)
        rng = np.random.default_rng(seed)
        unit_fold = sensor_folds(has_units, n_sens, N_FOLDS, rng)[prep.unit_sensor]
        s_fit = s[:, h_fit].astype(np.float64) / es_u[:, None]
        rows_u, cols_f = np.nonzero(np.isfinite(s_fit))
        pick = np.sort(rng.choice(rows_u.size, size=min(GBM_MAX_SAMPLES, rows_u.size), replace=False))
        tr_u, tr_t = rows_u[pick], h_fit[cols_f[pick]]
        x_tr = feature_matrix(feats_u[0][tr_u, tr_t], feats_u[1][tr_u, tr_t], feats_u[2][tr_u, tr_t],
                              log_d1_u[tr_u], c)
        models = fit_fold_models(x_tr, s_fit[rows_u[pick], cols_f[pick]], unit_fold[tr_u], N_FOLDS, seed)
        hg_u, hg_t, floor_g = _floored(models, feats_u, h_cal, log_d1_u, c, unit_fold, x_t)
        sec["gbm"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        all_t = h_fit[cols_f]
        lv = np.log(np.maximum(feats_u[0][rows_u, all_t].astype(np.float64), 0.0) + c)
        lvl = fit_level_models(lv, s_fit[rows_u, cols_f], unit_fold[rows_u], N_FOLDS)
        hl_u, hl_t, floor_l = _floored(lvl, feats_u, h_cal, log_d1_u, c, unit_fold, x_t)
        sec["level"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        s_half = s[:, h_cal]
        n_norm = s_half.astype(np.float64) / e_u[:, None]
        ns_norm = s_half.astype(np.float64) / es_u[:, None]
        q_cal = np.asarray(eo.needed_halfwidth(s_half, ALPHA), dtype=np.float64)
        qn_units, qns_units = q_cal / e_u, q_cal / es_u
        tl_norm = s_half.astype(np.float64) / (es_u[:, None] * hl_u)
        tg_norm = s_half.astype(np.float64) / (es_u[:, None] * hg_u)
        qt_units = np.asarray(eo.needed_halfwidth(tg_norm, ALPHA), dtype=np.float64)
        q_all = prep.q_units[(base, tag)]
        all_idx = np.arange(s.shape[0])[None, :]
        w: dict[str, np.ndarray] = {
            "gamma_global": np.full(nt, float(eo.ours_m_batch(s, all_idx, ALPHA)[0])),
            "g": eo.ours_m_batch(s, prep.m_idx, ALPHA),
            "n_match": eo.ours_m_batch(n_norm, prep.m_idx, ALPHA) * e_t,
            "ns_match": eo.ours_m_batch(ns_norm, prep.m_idx, ALPHA) * es_t,
            "n_l4": eo.ours_m_batch(n_norm, l4_m, ALPHA) * e_t,
            "ns_l4": eo.ours_m_batch(ns_norm, l4_m, ALPHA) * es_t,
            "t_level": (eo.ours_m_batch(tl_norm, prep.m_idx, ALPHA) * es_t)[None, :] * hl_t,
            "t_gbm": (eo.ours_m_batch(tg_norm, prep.m_idx, ALPHA) * es_t)[None, :] * hg_t,
            "t_gbm_l4": (eo.ours_m_batch(tg_norm, l4_m, ALPHA) * es_t)[None, :] * hg_t,
            "pac": eo.ours_pac_batch(q_all, prep.pac_idx, DELTA),
            "pac_n": eo.ours_pac_batch(qn_units, prep.pac_idx, DELTA) * e_t,
            "pac_ns": eo.ours_pac_batch(qns_units, prep.pac_idx, DELTA) * es_t,
            "pac_ns_l4": eo.ours_pac_batch(qns_units, l4_pac, DELTA) * es_t,
            "pac_t": (eo.ours_pac_batch(qt_units, prep.pac_idx, DELTA) * es_t)[None, :] * hg_t,
        }
        ms = {"pac": (q_all, prep.pac_idx), "pac_n": (qn_units, prep.pac_idx), "pac_ns": (qns_units, prep.pac_idx),
              "pac_ns_l4": (qns_units, l4_pac), "pac_t": (qt_units, prep.pac_idx)}
        q0 = prep.q_targets[(base, tag)]
        mus = {"mu": mu_t, "mus": mus_t}
        for var in VARIANTS:
            cov, width, isc, n_pairs, kappa = evaluate(dbg.abs_err[base], dbg.keep, w[var], ALPHA)
            m_col = (e10._pac_valid_count(*ms[var]).astype(np.float64) if var in ms else np.full(nt, np.nan))
            frames.append(pd.DataFrame({
                "dataset": name, "scheme": sch, "deploy": dep, "sensor": prep.unobs, "base": base, "variant": var,
                "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": q0, "kappa": kappa,
                "mu": mus[MU_OF[var]] if var in MU_OF else np.full(nt, np.nan),
                "log_d1": prep.phi_t[:, 0], "n_dom": prep.n_dom, "flag": prep.flag, "m": m_col,
            }))
            if var in ("g", "n_match", "t_gbm", "pac"):
                tot = n_pairs.sum()
                log_bits.append(f"{base} {var} {np.nansum(cov * n_pairs) / tot if tot else NAN:.3f}")
        sec["variants"] += time.perf_counter() - t0
        row.update({f"b{j + 1}_{base}": float(fit.b[j]) for j in range(fit.b.size)})
        row.update({f"b0_{base}": fit.b0, f"n_xi_{base}": int(fit.sensors.size),
                    f"xi_sd_{base}": float(np.std(fit.xi)), f"n_fit_units_{base}": fit.n_fit,
                    f"n_shrink_units_{base}": shr.n_used,
                    **{f"beta{j + 1}_{base}": v for j, v in enumerate(_pad(shr.betas, N_D1_BINS))},
                    **{f"beta_raw{j + 1}_{base}": v for j, v in enumerate(_pad(shr.raw, N_D1_BINS))},
                    f"n_gbm_{base}": int(pick.size), f"n_level_{base}": int(rows_u.size),
                    f"gbm_iter_{base}": float(np.mean([m.n_iter_ for m in models])),
                    f"h_floor_gbm_{base}": floor_g, f"h_floor_level_{base}": floor_l})
        extra[base] = {"mu_u": mu_u, "mu_t": mu_t, "mus_u": mus_u, "mus_t": mus_t, "shrink": shr, "hg_u": hg_u,
                       "hg_t": hg_t, "hl_u": hl_u, "hl_t": hl_t, "unit_fold": unit_fold, "w": w}
    sec["total"] = time.perf_counter() - t_all
    row.update({"load1": load1, **{f"sec_{k}": sec[k] for k in STAGES},
                **{f"sec_prep_{k}": v for k, v in prep.seconds.items()}})
    logger.info("%s %s #%d |T|=%d |O|=%d N_u=%d | cov %s | %.1fs (prepare %.1f, gamma %.1f, match %.1f, features "
                "%.1f, model %.1f, gbm %.1f, level %.1f, variants %.1f)", name, sch, dep, nt, prep.obs.size,
                prep.phi_u.shape[0], ", ".join(log_bits), sec["total"], sec["prepare"], sec["gamma"], sec["match"],
                sec["features"], sec["model"], sec["gbm"], sec["level"], sec["variants"])
    targets = pd.concat(frames, ignore_index=True)[list(TARGET_COLUMNS)]
    return E11Output(targets=targets, deploy=row, prep=prep if keep_prepared else None,
                     extra=extra if keep_prepared else None)


# ----------------------------------------------------------------------------- run


def _thread_info() -> str:
    """Thread pools seen by threadpoolctl (library: threads)."""
    return ", ".join(f"{d.get('internal_api')}:{d.get('num_threads')}" for d in threadpool_info()) or "none"


def _cmd_run(args: argparse.Namespace) -> None:
    """The run subcommand (every native thread pool limited to 1 thread)."""
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    with threadpool_limits(limits=1):
        _run(args)


def _run(args: argparse.Namespace) -> None:
    """Body of the run subcommand."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=K_U)
    targets: list[pd.DataFrame] = []
    deploys: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        targets, deploys, failures, done = e10._resume_state(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    command = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    env = e10._environment(args.data_dir, args.datasets)
    code_dir = Path(__file__).resolve().parent
    env["code_sha256"] = {f: e10._sha256(code_dir / f) for f in CODE_FILES if (code_dir / f).exists()}
    env["thread_pools"] = _thread_info()
    snapshot = {
        "config": dataclasses.asdict(cfg),
        "e11": {"design": "plan/E11_design.md v0", "alpha": ALPHA, "delta": DELTA, "bases": list(BASES),
                "score": "abs", "k_u": K_U, "lambda": LAM, "k_feat": K_FEAT, "n_d1_bins": N_D1_BINS,
                "gbm": GBM_PARAMS, "gbm_max_samples": GBM_MAX_SAMPLES, "n_folds": N_FOLDS, "floor_q": FLOOR_Q,
                "n_level_bins": N_LEVEL_BINS, "k_idw": e10.K_IDW, "idw_eps_km": e10.IDW_EPS_KM,
                "shrink": e10.SHRINK, "m_max": cfg.m_max, "variants": list(VARIANTS),
                "h_fit": "e7_assumptions.half_columns (seed e7-assump-half)",
                "prepare": "e7_assumptions.prepare_deployment(keep_arrays=True, keep_scores=True)",
                "plan_deploys": PLAN_DEPLOYS, "new_seeds": ["stable_seed('e11-gbm', dataset, scheme, deploy, base)"]},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": command, "environment": env,
    }
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(snapshot, indent=2, default=str))
    logger.info("E11 -> %s; datasets %s; schemes %s; deployments %d..%s; thread pools %s", args.out_dir,
                args.datasets, args.schemes, args.deploy_start,
                "plan" if args.deploy_end is None else args.deploy_end - 1, env["thread_pools"])
    last_write = time.monotonic()
    for name in args.datasets:
        ds = e10.load_dataset(args.data_dir, name, cfg)
        end = PLAN_DEPLOYS[name] if args.deploy_end is None else args.deploy_end
        for scheme in args.schemes:
            for i in range(args.deploy_start, end):
                if (name, scheme, i) in done:
                    continue
                try:
                    out = run_deployment(ds, scheme, i, cfg)
                except FAILURES as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "error": repr(exc)})
                    continue
                targets.append(out.targets)
                deploys.append(out.deploy)
                done.add((name, scheme, i))
                if time.monotonic() - last_write >= WRITE_EVERY_SEC:
                    e10.write_outputs(args.out_dir, targets, deploys, failures)
                    last_write = time.monotonic()
            failures = [f for f in failures if (str(f["dataset"]), str(f["scheme"]), int(f["deploy"])) not in done]
            e10.write_outputs(args.out_dir, targets, deploys, failures)
            last_write = time.monotonic()
        del ds
    logger.info("done: %d deployments, %d failures -> %s", len(done), len(failures), args.out_dir)


# ----------------------------------------------------------------------------- report: per-deployment metrics


def location_metrics(width: np.ndarray, q0: np.ndarray, cov: np.ndarray, kappa: np.ndarray,
                     level: float = LOC_TARGET) -> dict[str, float]:
    """Table-3 numbers of one deployment x base x variant on the set A (q0, width and kappa finite).

    Args:
        width: Mean width 2w of every target (inf: unbounded).
        q0: Needed half-widths (NaN without a pair).
        cov: Time coverage.
        kappa: Factor on w for a time coverage of exactly 0.9.
        level: Location share of the needed-width comparison (0.88).

    Returns:
        n, excl (share of the targets with a finite q0 left out because the width is unbounded), loc (share of A
        with cov >= 0.9), wbar (mean width on A), loc_uni (share of A with wbar / 2 >= q0), diff (loc - loc_uni),
        need (kappa at rank ceil(level |A|) times wbar), uni (2 q0 at the same rank), need_ratio (need / uni), rho
        (Spearman of the width and q0 on A).
    """
    width, q0, cov, kappa = (np.asarray(a, dtype=np.float64) for a in (width, q0, cov, kappa))
    has0 = np.isfinite(q0)
    a = has0 & np.isfinite(width) & np.isfinite(kappa)
    n = int(a.sum())
    out = {"n": float(n), "excl": float(np.mean(~np.isfinite(width[has0]))) if has0.any() else NAN}
    if n == 0:
        return {**out, **dict.fromkeys(("loc", "wbar", "loc_uni", "diff", "need", "uni", "need_ratio", "rho"), NAN)}
    wa, q0a = width[a], q0[a]
    loc = float(np.mean(cov[a] >= LOC_LEVEL - LOC_TOL))
    wbar = float(wa.mean())
    loc_uni = float(np.mean(wbar / 2.0 >= q0a))
    rank = max(1, math.ceil(level * n - 1e-9))
    need = float(np.sort(kappa[a])[rank - 1]) * wbar
    uni = 2.0 * float(np.sort(q0a)[rank - 1])
    return {**out, "loc": loc, "wbar": wbar, "loc_uni": loc_uni, "diff": loc - loc_uni, "need": need, "uni": uni,
            "need_ratio": need / uni if uni > 0 else NAN, "rho": e10._spearman(wa, q0a)}


def per_deploy_metrics(t: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset x scheme x base x variant x deployment with the numbers of tables 1-4.

    Args:
        t: targets.csv rows.

    Returns:
        Columns dataset, scheme, base, variant, deploy, cov, loc_all, width, inf, is (e10.deploy_metrics with q =
        width / 2) and the location_metrics keys prefixed with a_.
    """
    rows: list[dict[str, object]] = []
    for (name, scheme, base, var, dep), g in t.groupby(["dataset", "scheme", "base", "variant", "deploy"],
                                                       sort=False):
        wid = g["width"].to_numpy(dtype=np.float64)
        dm = e10.deploy_metrics(pd.DataFrame({"n_pairs": g["n_pairs"].to_numpy(), "cov": g["cov"].to_numpy(),
                                              "q": wid / 2.0, "is": g["is"].to_numpy()}))
        lm = location_metrics(wid, g["q0"].to_numpy(), g["cov"].to_numpy(), g["kappa"].to_numpy())
        rows.append({"dataset": str(name), "scheme": str(scheme), "base": str(base), "variant": str(var),
                     "deploy": int(dep), "cov": dm["cov"], "loc_all": dm["loc"], "width": dm["width"],
                     "inf": dm["inf"], "is": dm["is"], **{f"a_{k}": v for k, v in lm.items()}})
    return pd.DataFrame(rows)


def _cells(pdm: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(dataset, scheme, base) in display order."""
    out = []
    for name in e10._order(pdm["dataset"].tolist(), DATASETS):
        sub = pdm[pdm["dataset"] == name]
        for scheme in e10._order(sub["scheme"].tolist(), SCHEMES):
            for base in e10._order(sub[sub["scheme"] == scheme]["base"].tolist(), BASES):
                out.append((name, scheme, base))
    return out


def _cell_rows(pdm: pd.DataFrame, name: str, scheme: str, base: str) -> pd.DataFrame:
    """Per-deployment rows of one cell."""
    return pdm[(pdm["dataset"] == name) & (pdm["scheme"] == scheme) & (pdm["base"] == base)]


def _paired(cell: pd.DataFrame, var: str, ref: str, col: str, kind: str) -> list[float]:
    """Per-deployment ratio (kind 'ratio') or difference ('diff') of col between var and ref."""
    a = cell[cell["variant"] == var].set_index("deploy")[col]
    b = cell[cell["variant"] == ref].set_index("deploy")[col]
    common = a.index.intersection(b.index)
    out: list[float] = []
    for d in sorted(common):
        x, y = float(a[d]), float(b[d])
        if kind == "diff":
            out.append(x - y)
        else:
            out.append(x / y if y > 0 and math.isfinite(y) else NAN)
    return out


def _nominal(covs: np.ndarray) -> tuple[bool, object]:
    """(nominal, interval) of the per-deployment pooled coverages: mean >= 89% and CI upper >= 90%."""
    iv = t_interval(covs)
    return bool(iv.n >= 2 and iv.mean >= NOMINAL_MEAN - 1e-12 and iv.hi >= NOMINAL_UPPER - 1e-12), iv


# ----------------------------------------------------------------------------- selection rule (design 1)


def cell_summary(pdm: pd.DataFrame) -> pd.DataFrame:
    """Per dataset x scheme x base x variant: nominal, mean paired IS ratio to g, mean location share on A, the
    paired location-share difference to pac (mean and t 95% CI over deployments), mean paired needed-width ratio
    to pac (the inputs of the selection rule).

    Args:
        pdm: per_deploy_metrics rows.

    Returns:
        Columns dataset, scheme, base, variant, nominal, is_ratio, loc, loc_diff, loc_lo, loc_hi, loc_n (paired
        deployments with a finite difference; lo and hi NaN below 2), need_ratio.
    """
    rows: list[dict[str, object]] = []
    for name, scheme, base in _cells(pdm):
        cell = _cell_rows(pdm, name, scheme, base)
        for var in e10._order(cell["variant"].tolist(), VARIANTS):
            sub = cell[cell["variant"] == var]
            nominal, _iv = _nominal(sub["cov"].to_numpy(dtype=np.float64))
            dl = t_interval(_paired(cell, var, "pac", "a_loc", "diff"))
            rows.append({"dataset": name, "scheme": scheme, "base": base, "variant": var, "nominal": nominal,
                         "is_ratio": e10._mean(_paired(cell, var, "g", "is", "ratio")),
                         "loc": e10._mean(sub["a_loc"].to_numpy(dtype=np.float64)),
                         "loc_diff": dl.mean, "loc_lo": dl.lo, "loc_hi": dl.hi, "loc_n": dl.n,
                         "need_ratio": e10._mean(_paired(cell, var, "pac", "a_need", "ratio"))})
    return pd.DataFrame(rows, columns=["dataset", "scheme", "base", "variant", "nominal", "is_ratio", "loc",
                                       "loc_diff", "loc_lo", "loc_hi", "loc_n", "need_ratio"])


def _geomean(x: Sequence[float]) -> tuple[float, int]:
    """Geometric mean of the finite positive values and their number."""
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a) & (a > 0)]
    return (float(np.exp(np.log(a).mean())) if a.size else NAN), int(a.size)


@dataclass(frozen=True)
class FailCell:
    """A cell where a PAC variant fails the filter: its location-share difference to pac over deployments."""

    dataset: str
    scheme: str
    base: str
    diff: Interval


def select_variants(summary: pd.DataFrame, env: Sequence[str] = ENV_DATASETS,
                    schemes: Sequence[str] = SELECT_SCHEMES, tol: float = TIE_TOL
                    ) -> tuple[pd.DataFrame, str | None, str | None]:
    """The selection rule of design section 1 on a cell summary.

    M family (gamma_global ... t_gbm_l4): keep a variant if it is nominal in every environment-network cell (every
    hold-out present, both bases) where g is nominal (a missing row counts as not nominal); among those, the
    smallest geometric mean of is_ratio over the environment cells of the given schemes x bases; a simpler variant
    (earlier in VARIANTS) wins when its geometric mean is within tol of the smallest. PAC family (pac ... pac_t):
    on the environment-network cells of the given schemes x bases where pac exists, a cell fails when the paired
    location-share difference variant - pac (t 95% CI over deployments, cell_summary loc_*) has an upper bound
    below 0, or fewer than 2 paired deployments (a missing row included); keep a variant with no failing cell.
    The metric is the geometric mean of need_ratio (needed width over pac's) on the same cells; the same tie rule.

    Args:
        summary: cell_summary rows.
        env: Environment networks.
        schemes: Hold-outs of the metric (and of the PAC filter).
        tol: Relative tie tolerance.

    Returns:
        (rows: family, variant, kept, failing cells, checked cells, geometric mean, cells in the mean, fail_cells
        (PAC: FailCell list; M: empty list);
        selected M variant or None; selected PAC variant or None).
    """
    s = summary[summary["dataset"].isin(list(env))]
    present = [v for v in VARIANTS if v in set(s["variant"])]
    rows: list[dict[str, object]] = []
    for fam, members, ref, metric in (("M", M_VARIANTS, "g", "is_ratio"), ("PAC", PAC_VARIANTS, "pac", "need_ratio")):
        refs = s[s["variant"] == ref].set_index(["dataset", "scheme", "base"])
        if fam == "PAC":
            refs = refs[refs.index.get_level_values("scheme").isin(list(schemes))]
        for var in (v for v in members if v in present):
            mine = s[s["variant"] == var].set_index(["dataset", "scheme", "base"])
            checked = fail = 0
            fail_cells: list[FailCell] = []
            for key, r in refs.iterrows():
                if fam == "M":
                    if not bool(r["nominal"]):
                        continue
                    checked += 1
                    fail += int(key not in mine.index or not bool(mine.loc[key, "nominal"]))
                    continue
                checked += 1
                if key in mine.index:
                    m = mine.loc[key]
                    iv = Interval(float(m["loc_diff"]), float(m["loc_lo"]), float(m["loc_hi"]), int(m["loc_n"]))
                else:
                    iv = Interval(NAN, NAN, NAN, 0)
                if iv.n < 2 or not iv.hi >= 0.0:
                    fail += 1
                    fail_cells.append(FailCell(str(key[0]), str(key[1]), str(key[2]), iv))
            sel = mine[mine.index.get_level_values("scheme").isin(list(schemes))]
            gm, n = _geomean(sel[metric].tolist())
            rows.append({"family": fam, "variant": var, "kept": fail == 0, "fail": fail, "checked": checked,
                         "geomean": gm, "n_cells": n, "fail_cells": fail_cells})
    tab = pd.DataFrame(rows, columns=["family", "variant", "kept", "fail", "checked", "geomean", "n_cells",
                                      "fail_cells"])
    chosen: dict[str, str | None] = {}
    for fam in ("M", "PAC"):
        cand = tab[(tab["family"] == fam) & tab["kept"] & np.isfinite(tab["geomean"].astype(float))]
        if cand.empty:
            chosen[fam] = None
            continue
        best = float(cand["geomean"].min())
        close = cand[cand["geomean"].astype(float) / best - 1.0 < tol]
        chosen[fam] = str(close.iloc[0]["variant"])  # rows are in VARIANTS order: the first is the simplest
    return tab, chosen["M"], chosen["PAC"]


# ----------------------------------------------------------------------------- report: tables


def _e10_check(t: pd.DataFrame, e10_paths: Sequence[Path]) -> list[list[object]]:
    """Rows of the n_match / pac_n check against the per-target coverage of the E10 pilot (equal covered counts)."""
    dirs = e10._find_dirs(e10_paths, "deploy.csv")
    keys = set(map(tuple, t[KEY].drop_duplicates().astype(str).to_numpy().tolist()))
    parts = []
    for d in dirs:
        if not (d / "targets.csv").is_file():
            continue
        s = pd.read_csv(d / "targets.csv", usecols=[*KEY, "sensor", "base", "variant", "cov", "n_pairs"])
        s = s[s["variant"].isin(["n_match", "pac_n"])]
        s = s[[(str(a), str(b), str(c)) in keys for a, b, c in zip(s["dataset"], s["scheme"], s["deploy"],
                                                                     strict=True)]]
        if len(s):
            parts.append(s)
    if not parts:
        return []
    ref = pd.concat(parts, ignore_index=True).drop_duplicates([*KEY, "sensor", "base", "variant"])
    rows: list[list[object]] = []
    mine_all = t[t["variant"].isin(["n_match", "pac_n"])]
    for (name, scheme, base, var), g in mine_all.groupby(["dataset", "scheme", "base", "variant"], sort=False):
        j = g[[*KEY, "sensor", "base", "variant", "cov", "n_pairs"]].merge(
            ref, on=[*KEY, "sensor", "base", "variant"], how="inner", suffixes=("", "_e10"))
        label = [e10._cell(str(name), str(scheme)), e10.BASE_NAMES.get(str(base), str(base)), str(var)]
        if j.empty:
            rows.append([*label, 0, 0, "—", "—"])
            continue
        a, b = j["cov"].to_numpy(dtype=float), j["cov_e10"].to_numpy(dtype=float)
        n, n2 = j["n_pairs"].to_numpy(dtype=float), j["n_pairs_e10"].to_numpy(dtype=float)
        bad = (np.isnan(a) != np.isnan(b)) | (n != n2)
        both = ~np.isnan(a) & ~np.isnan(b)
        bad[both] |= np.rint(a[both] * n[both]) != np.rint(b[both] * n2[both])
        diff = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
        rows.append([*label, int(j[KEY].drop_duplicates().shape[0]), len(j), f"{diff:.2g}", int(bad.sum())])
    return rows


def table1_rows(pdm: pd.DataFrame) -> list[list[object]]:
    """Table 1 (as E10 table 1, width = the mean width column)."""
    rows: list[list[object]] = []
    for name, scheme, base in _cells(pdm):
        cell = _cell_rows(pdm, name, scheme, base)
        for var in e10._order(cell["variant"].tolist(), VARIANTS):
            sub = cell[cell["variant"] == var].sort_values("deploy")
            covs = sub["cov"].to_numpy(dtype=np.float64)
            nominal, iv = _nominal(covs)
            fin = covs[np.isfinite(covs)]
            rows.append([e10._cell(name, scheme), e10.BASE_NAMES.get(base, base), var, len(sub), e10._pct(iv.mean),
                         e10._ci(iv), e10._pct(float(np.quantile(fin, 0.1))) if fin.size else "—",
                         e10._pct(float(np.mean(fin < LOW_DEPLOY))) if fin.size else "—",
                         e10._pct(e10._mean(sub["loc_all"])), e10._g(e10._mean(sub["width"])),
                         e10._pct(e10._mean(sub["inf"])), e10._g(e10._mean(sub["is"])),
                         "yes" if nominal else ("too few deployments" if iv.n < 2 else "no")])
    return rows


def table2_rows(pdm: pd.DataFrame) -> list[list[object]]:
    """Table 2: paired with g per deployment (coverage difference, width ratio, IS ratio) and IS ratio to
    gamma_global."""
    rows: list[list[object]] = []
    for name, scheme, base in _cells(pdm):
        cell = _cell_rows(pdm, name, scheme, base)
        for var in e10._order(cell["variant"].tolist(), VARIANTS):
            if var == "g":
                continue
            dc = _paired(cell, var, "g", "cov", "diff")
            if not dc:
                continue
            rows.append([e10._cell(name, scheme), e10.BASE_NAMES.get(base, base), var, len(dc),
                         e10._mean_ci(t_interval(dc), 100.0, 1, signed=True),
                         e10._mean_ci(t_interval(_paired(cell, var, "g", "width", "ratio")), 1.0, 3),
                         e10._mean_ci(t_interval(_paired(cell, var, "g", "is", "ratio")), 1.0, 3),
                         e10._mean_ci(t_interval(_paired(cell, var, "gamma_global", "is", "ratio")), 1.0, 3)])
    return rows


def table3_rows(pdm: pd.DataFrame) -> list[list[object]]:
    """Table 3: location level against the uniform half-width of the same mean."""
    rows: list[list[object]] = []
    for name, scheme, base in _cells(pdm):
        cell = _cell_rows(pdm, name, scheme, base)
        for var in e10._order(cell["variant"].tolist(), VARIANTS):
            sub = cell[cell["variant"] == var]
            rho = e10._mean(sub["a_rho"])
            rows.append([e10._cell(name, scheme), e10.BASE_NAMES.get(base, base), var, len(sub),
                         e10._pct(e10._mean(sub["a_excl"])), e10._pct(e10._mean(sub["a_loc"])),
                         e10._g(e10._mean(sub["a_wbar"])), e10._pct(e10._mean(sub["a_loc_uni"])),
                         e10._mean_ci(t_interval(sub["a_diff"].to_numpy(dtype=np.float64)), 100.0, 1, signed=True),
                         e10._mean_ci(t_interval(sub["a_need_ratio"].to_numpy(dtype=np.float64)), 1.0, 3),
                         f"{rho:.2f}" if np.isfinite(rho) else "—"])
    return rows


def _fail_cell_text(c: FailCell) -> str:
    """One failing PAC cell: name, base and the location-share difference to pac in pp, mean [95% CI]."""
    name = f"{e10._cell(c.dataset, c.scheme)} · {e10.BASE_NAMES.get(c.base, c.base)}"
    if c.diff.n < 2:
        return f"{name}: deployments {c.diff.n}"
    return f"{name}: {e10._mean_ci(c.diff, 100.0, 1, signed=True)}"


def table4_rows(tab: pd.DataFrame) -> list[list[object]]:
    """Table 4: the selection rule step by step; PAC rows list the failing cells ("all passed" when none)."""
    rows: list[list[object]] = []
    for r in tab.itertuples():
        if r.family == "PAC":
            cells = list(r.fail_cells) if isinstance(r.fail_cells, list) else []
            failed = "; ".join(_fail_cell_text(c) for c in cells) if cells else "all passed"
        else:
            failed = "—"
        rows.append([r.family, r.variant, "yes" if r.kept else "no", f"{r.fail}/{r.checked}", failed,
                     e10._g(float(r.geomean)), int(r.n_cells)])
    return rows


def table5_rows(dep: pd.DataFrame) -> list[list[object]]:
    """Table 5: median beta of every bin (dataset x hold-out x base) and the median number of bins."""
    rows: list[list[object]] = []
    for name in e10._order(dep["dataset"].astype(str).tolist(), DATASETS):
        sub = dep[dep["dataset"] == name]
        for scheme in e10._order(sub["scheme"].astype(str).tolist(), SCHEMES):
            g = sub[sub["scheme"] == scheme]
            for base in BASES:
                cols = [f"beta{j + 1}_{base}" for j in range(N_D1_BINS)]
                if not set(cols) <= set(g.columns):
                    continue
                meds = [g[c].median() for c in cols]
                rows.append([e10._cell(name, scheme), e10.BASE_NAMES.get(base, base), len(g),
                             f"{g['n_d1_bins'].median():.0f}",
                             *(f"{m:.3f}" if np.isfinite(m) else "—" for m in meds)])
    return rows


def table6_rows(dep: pd.DataFrame) -> list[list[object]]:
    """Table 6: median seconds per deployment of every step, by dataset x hold-out."""
    rows: list[list[object]] = []
    for name in e10._order(dep["dataset"].astype(str).tolist(), DATASETS):
        sub = dep[dep["dataset"] == name]
        for scheme in e10._order(sub["scheme"].astype(str).tolist(), SCHEMES):
            g = sub[sub["scheme"] == scheme]
            rows.append([e10._cell(name, scheme), len(g), f"{g['n_units'].median():.0f}",
                         *(f"{g[f'sec_{s}'].median():.1f}" if f"sec_{s}" in g.columns else "—" for s in STAGES)])
    return rows


def write_report(run_paths: Sequence[Path], e7_paths: Sequence[Path], e10_paths: Sequence[Path], out_path: Path,
                 command: str = "") -> str:
    """Write the report of design section 4 (tables 0-6).

    Args:
        run_paths: E11 run directories or their parents.
        e7_paths: E7 / E6 run directories or parents with sites.csv (check of g and pac); may be empty.
        e10_paths: E10 pilot run directories or parents (check of n_match and pac_n); may be empty.
        out_path: Markdown file.
        command: Command line recorded in the report.

    Returns:
        The markdown text.
    """
    t, dep, fails, dirs = e10.load_runs(run_paths)
    pdm = per_deploy_metrics(t)
    lines = ["# E11 development round: shrinkage, local matching, time adaptation (generated by the script)", "",
             (f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; design `plan/E11_design.md` v0; all numbers "
              "are computed by `code/e11_dev.py report` from the CSV files of the directories below."),
             f"- Directories read: {', '.join(f'`{d}`' for d in dirs)}; {len(dep)} deployments, {len(fails)} failures.",
             f"- Command: `{command}`" if command else "", "",
             ("Conventions: α = 0.10, δ = 0.10; the pooled coverage of a deployment "
              "is weighted by valid pairs; across deployments, mean and "
              "t-distribution 95% CI; nominal = mean ≥ 89% and CI upper end ≥ 90%; "
              "location share = share of the targets with valid pairs whose coverage "
              "over time is ≥ 90%, first within a deployment, then averaged over "
              "deployments; width = mean of 2w of a target over its valid pairs, "
              "weighted by valid pairs within a deployment, bounded targets only; "
              "the interval score likewise only over bounded targets."), ""]
    lines += ["## 0. Checks", "", "### 0.1 `g`, `pac` and the per-target coverage of E7", ""]
    chk = e10._e7_check(t, e7_paths) if e7_paths else []
    if chk:
        lines += ["The sites.csv of E7 is written with 6 significant digits; the criterion is equal coverage counts round(cov × number of valid pairs).", ""]
        lines += md_table(["dataset · hold-out", "predictor", "variant", "matched deployments", "matched targets", "largest absolute difference", "targets with different counts"],
                          chk, "lllrrrr")
    else:
        lines += ["No `--e7` directory given or no matched deployments.", ""]
    lines += ["### 0.2 `n_match`, `pac_n` and the per-target coverage of the E10 trial run", ""]
    chk10 = _e10_check(t, e10_paths) if e10_paths else []
    if chk10:
        lines += ["Criterion: equal numbers of valid pairs, equal coverage counts round(cov × number of valid pairs).", ""]
        lines += md_table(["dataset · hold-out", "predictor", "variant", "matched deployments", "matched targets", "largest absolute difference", "targets with different counts"],
                          chk10, "lllrrrr")
    else:
        lines += ["No `--e10` directory given or no matched deployments.", ""]
    lines += ["## 1. Each dataset × hold-out × predictor × variant", ""]
    lines += md_table(["dataset · hold-out", "predictor", "variant", "deployments", "pooled coverage %", "95% CI", "deployment P10 %",
                       "deployments < 85% %", "location share %", "mean width", "unbounded targets %", "interval score", "nominal"],
                      table1_rows(pdm), "lllrrrrrrrrrl")
    lines += ["## 2. Paired comparison with `g` (by deployment)", "",
              ("Coverage differences in percentage points; width ratio, interval-score "
               "ratio = variant / `g` (bounded part); last column = interval-score "
               "ratio variant / `gamma_global`; mean [95% CI]."), ""]
    lines += md_table(["dataset · hold-out", "predictor", "variant", "deployments", "coverage difference pp", "width ratio", "interval-score ratio",
                       "interval-score ratio (to `gamma_global`)"], table2_rows(pdm), "lllrrrrr")
    lines += ["## 3. Location level", "",
              ("Set A = targets whose q0, width and kappa are all finite ('excluded %' = "
               "share of targets with finite q0 but unbounded width). Mean width w̄ = mean "
               "over A of the mean widths of the targets; uniform half-width = w̄ / 2, the "
               "same half-width for all targets, its location share = mean(w̄ / 2 ≥ q0). "
               "Required width ratio = (the ⌈0.88|A|⌉-th smallest kappa on A × w̄) / (2 × "
               "the ⌈0.88|A|⌉-th smallest q0), < 1 means the shape is more economical. ρ "
               "is the mean over deployments of the within-deployment Spearman(mean width "
               "of a target, q0)."), ""]
    lines += md_table(["dataset · hold-out", "predictor", "variant", "deployments", "excluded %", "location share %", "mean width w̄", "uniform half-width location share %",
                       "difference pp [95% CI]", "88% required width ratio", "ρ(width, q0)"], table3_rows(pdm), "lllrrrrrrrr")
    summary = cell_summary(pdm)
    tab, m_sel, p_sel = select_variants(summary)
    lines += ["## 4. Selection rule (design, section 1)", "",
              ("M series: first keep the variants that are 'nominal in "
               "every environmental cell (all hold-outs × both predictors) "
               "in which `g` is nominal' (failing cells/checked cells); "
               "metric = geometric mean, over the cluster and isolated "
               "cells of the environmental networks × both predictors, of "
               "the 'paired ratio of the interval score to that of `g` "
               "(mean over deployments)'. PAC series: on the cluster and "
               "isolated cells of the environmental networks × both "
               "predictors, compute the deployment-paired difference "
               "'variant − `pac`' of the location share (set A); a cell "
               "fails when the upper end of its 95% CI is < 0 or it has "
               "fewer than 2 deployments, and the variants without a "
               "failing cell are kept ('cells not passed' lists the cell "
               "names and the differences, in percentage points, mean [95% "
               "CI]); metric = geometric mean, over the same cells, of the "
               "'paired ratio of the 88% required width to that of `pac`'. "
               "When the smallest and a simpler one differ by less than 1%, "
               "the simpler one is taken."), ""]
    lines += md_table(["series", "variant", "kept", "failing cells/checked cells", "cells not passed", "geometric mean", "cells"], table4_rows(tab),
                      "lllllrr")
    lines += [f"Chosen by the rule: M series `{m_sel}`; PAC series `{p_sel}`.", ""]
    lines += ["## 5. Shrinkage coefficient β (median over deployments per bin, bin 1 = smallest d1)", ""]
    lines += md_table(["dataset · hold-out", "predictor", "deployments", "bins", *(f"β{j + 1}" for j in range(N_D1_BINS))],
                      table5_rows(dep), "llrr" + "r" * N_D1_BINS)
    lines += ["## 6. Seconds per deployment (median)", ""]
    lines += md_table(["dataset · hold-out", "deployments", "pseudo-units", *STAGES], table6_rows(dep), "lrr" + "r" * len(STAGES))
    if len(fails):
        lines += ["## Failed deployments", ""]
        lines += md_table(["dataset", "hold-out", "deployment", "error"],
                          [[r.dataset, r.scheme, r.deploy, str(r.error)[:120]] for r in fails.itertuples()], "llrl")
    text = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    return text


def _cmd_report(args: argparse.Namespace) -> None:
    """The report subcommand."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    command = f"{shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    write_report(list(args.runs), list(args.e7), list(args.e10), args.out, command)
    logger.info("report -> %s", args.out)


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments of the two subcommands."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="compute the 14 variants of the given deployments")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", required=True, choices=list(DATASETS))
    run.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    run.add_argument("--deploy-start", type=int, default=0)
    run.add_argument("--deploy-end", type=int, default=None,
                     help="exclusive; default the design's count of each dataset (PLAN_DEPLOYS)")
    run.add_argument("--resume", action="store_true",
                     help="allow an existing --out-dir and skip the deployments already in its deploy.csv")
    run.set_defaults(func=_cmd_run)
    rep = sub.add_parser("report", help="write the report from one or more run directories")
    rep.add_argument("--runs", type=Path, nargs="+", required=True)
    rep.add_argument("--e7", type=Path, nargs="*", default=[])
    rep.add_argument("--e10", type=Path, nargs="*", default=[])
    rep.add_argument("--out", type=Path, default=Path("evidence/E11_dev.md"))
    rep.set_defaults(func=_cmd_report)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the subcommand.

    Args:
        argv: Arguments (default sys.argv[1:]).
    """
    args = _parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
