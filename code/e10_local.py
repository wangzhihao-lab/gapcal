"""E10 pilot: put the location into the calibration (local x deployment matching), design plan/E10_design.md v0.

Specification: plan/E10_design.md sections 2 (shared quantities), 3 (variants), 3.1 (difficulty model), 3.2 (pac_n),
4 (outputs and report), 5 (tests), 6 (runs). Every deployment is rebuilt by
code/e7_assumptions.prepare_deployment(keep_arrays=True, keep_scores=True) with the E7 settings (k_u = 100): the
deployment, times, LR, the local semivariogram of KRG, Gamma, the pseudo-units with their standardised configurations
z_u, the Ours-M matching (prep.m_idx), the Ours-PAC matching (prep.pac_idx), n_dom, flag, the abs scores S[u, t] of
every pseudo-unit on the calibration times, the absolute test errors E[t, v] and the needed half-widths q0_v of the
targets. The masks of Gamma are drawn again with e7_common.gamma_masks (same seeds) to know the mask M of every
pseudo-unit (checked: unit_index gives prep.unit_sensor).

Variants (alpha = 0.10, delta = 0.10, bases KRG and LR, time-constant half-width q_v, interval yhat +- q_v):
* g: Ours-M, ours_m_batch(S, prep.m_idx) on all calibration times (= E7 cov__<base>__ours_m__abs);
* g_half: the same on the calibration times H_cal (the complement of e7_assumptions.half_columns);
* l2, l4, l8, l16: product-kernel matching D^2 = |z_u - z_v|^2 + (dist(a(u), v) / (lambda r))^2, the k_u = 100
  nearest pseudo-units, ours_m_batch on all calibration times;
* n_match, n_global: scores normalised by a difficulty model fitted on H_fit (design 3.1), ours_m on H_cal with the
  Ours-M units (n_match) or with every pseudo-unit (n_global), rescaled by exp(mu_v);
* pac: Ours-PAC, ours_pac_batch(prep.q_units, prep.pac_idx) (= E7 cov__<base>__ours_pac__abs);
* pac_n: the normalised needed half-widths Q_u^cal / exp(mu_u) of the Ours-PAC units, rank pac_rank(m, delta),
  times exp(mu_v);
* pac_l4, pac_l8: the product kernel (lambda = 4, 8) ordered by D, the nearest pseudo-unit of each sensor, m =
  min(50, available), ours_pac on Q_u of all calibration times.
Difficulty model (design 3.1): log Q_u^fit = b0 + b.z_u + xi_a(u) + eps; b by the within-sensor least squares
(sensors with at least 2 valid units), m_a the sensor mean of log Q - b.z, b0 the mean of m_a, xi_a = n_a / (n_a + 5)
(m_a - b0); xi is interpolated to a point from the 5 nearest visible sensors with a xi (inverse distance, 1 / (d +
0.001 km)); a pseudo-unit (a, M) sees O minus M, a target sees O; mu = b0 + b.z + xi_tilde. No new random draws.

Subcommands:
* run: writes in --out-dir targets.csv (deployment x target x base x variant), deploy.csv (one row per deployment:
  sizes, the fitted difficulty models of both bases, seconds per step, load1), config.json, failures.csv. Files are
  written to .tmp and renamed, deploy.csv last; a write happens after a deployment when 600 s have passed since the
  last write, and at the end of every dataset x scheme block. --resume keeps only the deployments of deploy.csv.
  --deploy-end is exclusive (default the design's count of the dataset).
* report: reads run directories (or their parents) and writes the report of design section 4 (tables 1-4)
  and the check of g and pac against the per-target coverage of E7 (--e7: E7 / E6 run directories or parents with
  sites.csv); every number is computed here.

Run (from the project root; one process, BLAS 1 thread):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/e10_local.py run --data-dir data --out-dir runs/e10_$STAMP/aqi36 \
    --log-file logs/e10_${STAMP}_aqi36.log --datasets aqi36 --deploy-start 0 --deploy-end 30 \
    > logs/e10_${STAMP}_aqi36.out 2>&1 &
Report (from the project root):
    .venv/bin/python -I code/e10_local.py report \
    --runs runs/e10_<stamp> --e7 runs/e7_20261109_201509 runs/e6_20261110 --out evidence/E10_pilot.md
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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e7_assumptions as ea
import e7_common as ec
import e7_ours as eo
import uk_e6
import uk_gate1
from uk_e7_report import Interval, md_table, t_interval
from uk_gate1 import Dataset

__all__ = [
    "DATASETS",
    "PLAN_DEPLOYS",
    "VARIANTS",
    "Difficulty",
    "E10Output",
    "coverage_and_score",
    "deploy_metrics",
    "fit_difficulty",
    "idw",
    "load_dataset",
    "load_runs",
    "location_metrics",
    "main",
    "point_xi",
    "product_matches",
    "run_deployment",
    "unit_xi",
    "write_outputs",
    "write_report",
]

logger = logging.getLogger(__name__)

ALPHA = 0.10
DELTA = 0.10
BASES = ea.BASES  # ("krg", "lr")
SCHEMES = ea.SCHEMES  # ("random", "cluster", "isolated")
K_U = ea.K_U_PIT  # 100
LAMBDAS = (2.0, 4.0, 8.0, 16.0)
PAC_LAMBDAS = (4.0, 8.0)
K_IDW = 5
IDW_EPS_KM = 0.001
SHRINK = 5.0
LOC_LEVEL = 0.9
LOC_TOL = 1e-12
LOC_TARGET = 0.88  # table 3: mean half-width needed for this location share
NOMINAL_MEAN, NOMINAL_UPPER = 0.89, 0.90
LOW_DEPLOY = 0.85
WRITE_EVERY_SEC = 600.0
E6_DATASETS = tuple(uk_e6.E6_TRAIN_FRAC)  # aurn_pm25, nrel_al, aqs_pm25
DATASETS = ("aqi36", "aqi437", "metr_la", "pems_bay", *E6_DATASETS)
PLAN_DEPLOYS = {"aqi36": 30, "aqi437": 30, "aurn_pm25": 30, "nrel_al": 30, "aqs_pm25": 10, "metr_la": 20,
                "pems_bay": 20}  # per scheme (design 6)
VARIANTS = ("g", "g_half", "l2", "l4", "l8", "l16", "n_match", "n_global", "pac", "pac_n", "pac_l4", "pac_l8")
N_VARIANTS = ("n_match", "n_global", "pac_n")
PAC_VARIANTS = ("pac", "pac_n", "pac_l4", "pac_l8")
TABLE2_VARIANTS = ("g_half", "l2", "l4", "l8", "l16", "n_match", "n_global")
TABLE3_VARIANTS = ("g", "n_match", "pac", "pac_n", "pac_l4", "pac_l8")
KEY = ["dataset", "scheme", "deploy"]
TARGET_COLUMNS = ("dataset", "scheme", "deploy", "sensor", "base", "variant", "q", "cov", "is", "n_pairs", "q0", "mu",
                  "q_need", "log_d1", "n_dom", "flag", "m")
STAGES = ("prepare", "gamma", "match", "model", "variants", "total")
CODE_FILES = ("e10_local.py", "uk_e6.py", "uk_e7_report.py", *ea.CODE_FILES)
ENV_THREADS = ea.ENV_THREADS
FAILURES = ea.FAILURES
NAN = float("nan")
DATASET_NAMES = {"aqi36": "AQI-36", "aqi437": "AQI-437", "metr_la": "METR-LA", "pems_bay": "PEMS-BAY",
                 "aurn_pm25": "AURN", "nrel_al": "NREL-AL", "aqs_pm25": "AQS"}
SCHEME_NAMES = {"random": "random", "cluster": "cluster", "isolated": "isolated"}
BASE_NAMES = {"krg": "KRG", "lr": "LR"}


# ----------------------------------------------------------------------------- data


def load_dataset(data_dir: Path, name: str, cfg: ec.E7Config) -> Dataset:
    """Load a dataset; the E6 datasets are first registered with uk_e6.register (once per process).

    Args:
        data_dir: The project's data directory.
        name: One of DATASETS.
        cfg: E7 settings.

    Returns:
        The Dataset.

    Raises:
        ValueError: If the name is unknown.
    """
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}")
    if name in E6_DATASETS and name not in uk_gate1.TRAIN_FRAC:
        uk_e6.register()
    return ec.load(data_dir, name, cfg)


# ----------------------------------------------------------------------------- matching with the location


def product_matches(
    z_t: np.ndarray, z_u: np.ndarray, dist_t: np.ndarray, unit_sensor: np.ndarray, lam: float, r: float, k: int,
    m_max: int, chunk: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Product-kernel matching D^2(u, v) = |z_u - z_v|^2 + (dist(a(u), v) / (lam r))^2 (design 3).

    Ties in D are broken by pool order (stable sort, as e7_ours.match_targets). lam = inf orders by the
    configuration distance alone (the Ours-M matching).

    Args:
        z_t: (n_t, 3) standardised configurations of the targets.
        z_u: (N_u, 3) standardised configurations of the pseudo-units.
        dist_t: (n_t, n_sensors) distances (km) from every target to every sensor of the dataset.
        unit_sensor: (N_u,) own sensor a(u) of every pseudo-unit.
        lam: Scale lambda (inf allowed).
        r: Scale r (km), the dataset's r_sph.
        k: Pseudo-units kept per target (the local Ours-M set).
        m_max: Maximum number of PAC units (one per sensor).
        chunk: Targets per distance block.

    Returns:
        (m_idx, pac_idx, m): (n_t, min(k, N_u)) the k nearest units by D; (n_t, m_max) the nearest unit of every
        sensor by D, -1 padded; (n_t,) number of PAC units.

    Raises:
        ValueError: If the pool is empty or the scale is not positive.
    """
    nt, nu = z_t.shape[0], z_u.shape[0]
    if nu == 0:
        raise ValueError("empty pseudo-unit pool")
    if not (lam > 0 and r > 0):
        raise ValueError(f"lambda {lam} and r {r} must be positive")
    unit_sensor = np.asarray(unit_sensor)
    kk = min(k, nu)
    m_idx = np.empty((nt, kk), dtype=int)
    pac_idx = np.full((nt, m_max), -1, dtype=int)
    m = np.zeros(nt, dtype=int)
    for c0 in range(0, nt, chunk):
        dz = cdist(z_t[c0 : c0 + chunk], z_u)
        if math.isinf(lam):
            key = dz
        else:
            key = dz**2 + (dist_t[c0 : c0 + chunk][:, unit_sensor] / (lam * r)) ** 2
        order = np.argsort(key, axis=1, kind="stable")
        for row in range(order.shape[0]):
            v = c0 + row
            o = order[row]
            m_idx[v] = o[:kk]
            _, first = np.unique(unit_sensor[o], return_index=True)
            per_sensor = o[np.sort(first)][:m_max]
            pac_idx[v, : per_sensor.size] = per_sensor
            m[v] = per_sensor.size
    return m_idx, pac_idx, m


# ----------------------------------------------------------------------------- difficulty model


@dataclass(frozen=True)
class Difficulty:
    """Fitted difficulty model log Q_u = b0 + b.z_u + xi_a(u) + eps (design 3.1).

    Attributes:
        b: (3,) within-sensor slope.
        b0: Intercept (mean of the sensor means m_a).
        sensors: (n_s,) sensors with at least one valid unit.
        n_a: (n_s,) their valid units.
        m_a: (n_s,) raw sensor effects, mean of log Q - b.z.
        xi: (n_s,) shrunk effects n_a / (n_a + shrink) (m_a - b0).
        n_fit: Valid units used.
    """

    b: np.ndarray
    b0: float
    sensors: np.ndarray
    n_a: np.ndarray
    m_a: np.ndarray
    xi: np.ndarray
    n_fit: int

    def xi_of(self, n_sensors: int) -> np.ndarray:
        """(n_sensors,) xi by dataset index, NaN for sensors without a valid unit."""
        out = np.full(n_sensors, np.nan)
        out[self.sensors] = self.xi
        return out


def fit_difficulty(logq: np.ndarray, z: np.ndarray, sensor: np.ndarray, shrink: float = SHRINK) -> Difficulty:
    """Fit the additive difficulty model on the units with a finite log Q (design 3.1 item 2).

    Args:
        logq: (N,) log Q_u^fit, non-finite for units that do not take part.
        z: (N, p) standardised configurations.
        sensor: (N,) own sensor of every unit.
        shrink: Shrinkage constant of the sensor effects.

    Returns:
        Difficulty.

    Raises:
        ValueError: If no unit has a finite log Q.
    """
    logq = np.asarray(logq, dtype=np.float64)
    ok = np.isfinite(logq)
    if not ok.any():
        raise ValueError("no unit with a valid needed half-width for the difficulty model")
    y, x, s = logq[ok], np.asarray(z, dtype=np.float64)[ok], np.asarray(sensor)[ok]
    sensors, inv, n_a = np.unique(s, return_inverse=True, return_counts=True)
    n_s = sensors.size
    y_mean = np.bincount(inv, weights=y, minlength=n_s) / n_a
    x_mean = np.stack([np.bincount(inv, weights=x[:, j], minlength=n_s) for j in range(x.shape[1])], axis=1) / n_a[:, None]
    multi = n_a[inv] >= 2
    p = x.shape[1]
    if multi.sum() > 0:
        xd = x[multi] - x_mean[inv[multi]]
        yd = y[multi] - y_mean[inv[multi]]
        b = np.linalg.lstsq(xd, yd, rcond=None)[0]
    else:
        b = np.zeros(p)
    resid = y - x @ b
    m_a = np.bincount(inv, weights=resid, minlength=n_s) / n_a
    b0 = float(m_a.mean())
    xi = n_a / (n_a + shrink) * (m_a - b0)
    return Difficulty(b=b, b0=b0, sensors=sensors, n_a=n_a, m_a=m_a, xi=xi, n_fit=int(ok.sum()))


def idw(d: np.ndarray, vals: np.ndarray, k: int = K_IDW, eps: float = IDW_EPS_KM) -> np.ndarray:
    """Inverse-distance interpolation from the k nearest candidates, weights 1 / (d + eps).

    Args:
        d: (n, p) distances (km) from n points to p candidates (all usable).
        vals: (p,) values of the candidates.
        k: Nearest candidates used (fewer if p < k; ties by candidate order).
        eps: Distance offset (km).

    Returns:
        (n,) interpolated values; 0 where there is no candidate.
    """
    d = np.asarray(d, dtype=np.float64)
    n, p = d.shape
    if p == 0:
        return np.zeros(n)
    kk = min(k, p)
    pos = np.argsort(d, axis=1, kind="stable")[:, :kk]
    dd = np.take_along_axis(d, pos, axis=1)
    w = 1.0 / (dd + eps)
    return (w * np.asarray(vals, dtype=np.float64)[pos]).sum(axis=1) / w.sum(axis=1)


def unit_xi(dist: np.ndarray, obs: np.ndarray, masks: Sequence[np.ndarray], xi_full: np.ndarray, k: int = K_IDW,
            eps: float = IDW_EPS_KM) -> np.ndarray:
    """xi_tilde of every pseudo-unit (a, M): interpolated from the sensors of O minus M that have a xi.

    Args:
        dist: (n_sensors, n_sensors) distances (km).
        obs: Observed sensors O.
        masks: Sorted masked sensors of every mask, in the order of e7_common.unit_index.
        xi_full: (n_sensors,) xi by dataset index, NaN where none.
        k: Nearest visible sensors.
        eps: Distance offset (km).

    Returns:
        (N_u,) xi_tilde in the canonical pseudo-unit order (masks in order, sensors of a mask as stored).
    """
    out: list[np.ndarray] = []
    has = obs[np.isfinite(xi_full[obs])]
    for mk in masks:
        cand = np.setdiff1d(has, mk, assume_unique=True)
        out.append(idw(dist[np.ix_(mk, cand)], xi_full[cand], k, eps))
    return np.concatenate(out) if out else np.zeros(0)


def point_xi(dist: np.ndarray, points: np.ndarray, obs: np.ndarray, xi_full: np.ndarray, k: int = K_IDW,
             eps: float = IDW_EPS_KM) -> np.ndarray:
    """xi_tilde of target points: interpolated from the sensors of O that have a xi.

    Args:
        dist: (n_sensors, n_sensors) distances (km).
        points: Target sensors.
        obs: Observed sensors O.
        xi_full: (n_sensors,) xi by dataset index, NaN where none.
        k: Nearest visible sensors.
        eps: Distance offset (km).

    Returns:
        (len(points),) xi_tilde.
    """
    cand = obs[np.isfinite(xi_full[obs])]
    return idw(dist[np.ix_(points, cand)], xi_full[cand], k, eps)


# ----------------------------------------------------------------------------- evaluation


def coverage_and_score(abs_err: np.ndarray, keep: np.ndarray, q: np.ndarray, alpha: float = ALPHA
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-target time coverage and mean Winkler interval score of a time-constant half-width.

    Args:
        abs_err: (n_test, n_t) absolute test errors (anything where keep is False).
        keep: (n_test, n_t) valid test pairs.
        q: (n_t,) half-widths (inf allowed).
        alpha: Level of the interval score 2q + (2/alpha)(|e| - q)_+.

    Returns:
        (cov, is, n_pairs): cov = share of valid pairs with |e| <= q (NaN without a pair; 1 for q = inf); is = mean
        interval score over the valid pairs (NaN without a pair or for q = inf); n_pairs.
    """
    keep = np.asarray(keep, dtype=bool)
    q = np.asarray(q, dtype=np.float64)
    err = np.where(keep, abs_err, 0.0)
    n_pairs = keep.sum(axis=0)
    covered = (keep & (err <= q[None, :])).sum(axis=0)
    has = n_pairs > 0
    cov = np.full(q.size, np.nan)
    cov[has] = covered[has] / n_pairs[has]
    fin = np.isfinite(q)
    qq = np.where(fin, q, 0.0)
    isc = np.where(keep, 2.0 * qq[None, :] + (2.0 / alpha) * np.maximum(err - qq[None, :], 0.0), 0.0)
    score = np.full(q.size, np.nan)
    ok = has & fin
    score[ok] = isc.sum(axis=0)[ok] / n_pairs[ok]
    return cov, score, n_pairs


def _pac_valid_count(q_units: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Number of selected units with a valid (non-NaN) Q, the m of the PAC rank."""
    sel = np.where(idx >= 0, q_units[np.maximum(idx, 0)], np.nan)
    return (~np.isnan(sel)).sum(axis=1)


# ----------------------------------------------------------------------------- one deployment


@dataclass(frozen=True)
class E10Output:
    """Rows of one deployment.

    Attributes:
        targets: targets.csv rows (target x base x variant).
        deploy: deploy.csv row.
        prep: The prepared deployment (only with keep_prepared, for the tests).
        extra: Arrays for the tests (l matches, z_t, mu), only with keep_prepared.
    """

    targets: pd.DataFrame
    deploy: dict[str, object]
    prep: ea.Prepared | None = None
    extra: dict[str, object] | None = None


def run_deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, *, keep_prepared: bool = False) -> E10Output:
    """One deployment: rebuild it as E7, fit the difficulty model, compute every variant on both bases.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings with k_u = 100 and alpha = 0.1.
        keep_prepared: Return the prepared deployment and the matches too (tests).

    Returns:
        E10Output.

    Raises:
        ValueError: If cfg.alpha is not 0.1.
        RuntimeError: If prepare_deployment kept no arrays, or the redrawn masks or the standardisation do not agree
            with the prepared deployment.
    """
    if not np.isclose(cfg.alpha, ALPHA) or not np.isclose(cfg.delta, DELTA):
        raise ValueError(f"E10 is defined at alpha = {ALPHA}, delta = {DELTA}")
    t_all = time.perf_counter()
    load1 = os.getloadavg()[0]
    sec: dict[str, float] = {}
    prep = ea.prepare_deployment(ds, scheme, i, cfg, keep_arrays=True, keep_scores=True)
    sec["prepare"] = time.perf_counter() - t_all
    kept, dbg = prep.kept, prep.debug
    if kept is None or dbg is None:
        raise RuntimeError(f"{prep.key}: prepare_deployment kept no scores or test errors")
    parts = prep.key

    t0 = time.perf_counter()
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
    dist_t = ds.dist[prep.unobs]
    l_idx: dict[float, np.ndarray] = {}
    lp_idx: dict[float, np.ndarray] = {}
    for lam in LAMBDAS:
        mi, pi, _m = product_matches(z_t, prep.z_u, dist_t, prep.unit_sensor, lam, ds.r_sph, K_U, cfg.m_max)
        l_idx[lam] = mi
        if lam in PAC_LAMBDAS:
            lp_idx[lam] = pi
    sec["match"] = time.perf_counter() - t0

    n_cal = prep.n_cal
    h_fit = ea.half_columns(n_cal, parts)
    h_cal = np.setdiff1d(np.arange(n_cal), h_fit, assume_unique=True)
    tag = ea.alpha_tag(ALPHA)
    name, sch, dep = parts
    nt = prep.unobs.size
    frames: list[pd.DataFrame] = []
    row: dict[str, object] = {"dataset": name, "scheme": sch, "deploy": dep, "n_unobserved": int(nt),
                              "n_observed": int(prep.obs.size), "n_units": int(prep.phi_u.shape[0]),
                              "n_cal": int(n_cal), "n_fit": int(h_fit.size), "n_cal_half": int(h_cal.size)}
    t_model = t_var = 0.0
    mu_t_all: dict[str, np.ndarray] = {}
    mu_u_all: dict[str, np.ndarray] = {}
    log_bits: list[str] = []
    for base in BASES:
        t0 = time.perf_counter()
        s = kept.scores[base]
        q_fit = np.asarray(eo.needed_halfwidth(s[:, h_fit], ALPHA), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            logq = np.where(np.isfinite(q_fit) & (q_fit > 0), np.log(q_fit), np.nan)
        fit = fit_difficulty(logq, prep.z_u, prep.unit_sensor)
        xi_full = fit.xi_of(ds.dist.shape[0])
        mu_u = fit.b0 + prep.z_u @ fit.b + unit_xi(ds.dist, prep.obs, masks.masks, xi_full)
        mu_t = fit.b0 + z_t @ fit.b + point_xi(ds.dist, prep.unobs, prep.obs, xi_full)
        mu_t_all[base], mu_u_all[base] = mu_t, mu_u
        t_model += time.perf_counter() - t0

        t0 = time.perf_counter()
        s_half = s[:, h_cal]
        e_u, e_t = np.exp(mu_u), np.exp(mu_t)
        s_norm = s_half.astype(np.float64) / e_u[:, None]
        q_cal = np.asarray(eo.needed_halfwidth(s_half, ALPHA), dtype=np.float64)
        qn_units = q_cal / e_u
        q_all = prep.q_units[(base, tag)]
        all_idx = np.arange(s.shape[0])[None, :]
        qs: dict[str, np.ndarray] = {
            "g": eo.ours_m_batch(s, prep.m_idx, ALPHA),
            "g_half": eo.ours_m_batch(s_half, prep.m_idx, ALPHA),
        }
        for lam in LAMBDAS:
            qs[f"l{lam:g}"] = eo.ours_m_batch(s, l_idx[lam], ALPHA)
        qs["n_match"] = eo.ours_m_batch(s_norm, prep.m_idx, ALPHA) * e_t
        qs["n_global"] = float(eo.ours_m_batch(s_norm, all_idx, ALPHA)[0]) * e_t
        qs["pac"] = eo.ours_pac_batch(q_all, prep.pac_idx, DELTA)
        qs["pac_n"] = eo.ours_pac_batch(qn_units, prep.pac_idx, DELTA) * e_t
        ms: dict[str, np.ndarray] = {"pac": _pac_valid_count(q_all, prep.pac_idx),
                                     "pac_n": _pac_valid_count(qn_units, prep.pac_idx)}
        for lam in PAC_LAMBDAS:
            qs[f"pac_l{lam:g}"] = eo.ours_pac_batch(q_all, lp_idx[lam], DELTA)
            ms[f"pac_l{lam:g}"] = _pac_valid_count(q_all, lp_idx[lam])
        with np.errstate(invalid="ignore"):
            q_need = e_t * np.array([np.nanmedian(qn_units[r]) if np.isfinite(qn_units[r]).any() else np.nan
                                     for r in prep.m_idx])
        q0 = prep.q_targets[(base, tag)]
        for var in VARIANTS:
            q = np.asarray(qs[var], dtype=np.float64)
            cov, score, n_pairs = coverage_and_score(dbg.abs_err[base], dbg.keep, q, ALPHA)
            frames.append(pd.DataFrame({
                "dataset": name, "scheme": sch, "deploy": dep, "sensor": prep.unobs, "base": base, "variant": var,
                "q": q, "cov": cov, "is": score, "n_pairs": n_pairs, "q0": q0,
                "mu": mu_t if var in N_VARIANTS else np.full(nt, np.nan),
                "q_need": q_need if var == "n_match" else np.full(nt, np.nan),
                "log_d1": prep.phi_t[:, 0], "n_dom": prep.n_dom, "flag": prep.flag,
                "m": ms[var].astype(np.float64) if var in ms else np.full(nt, np.nan),
            }))
            if var in ("g", "n_match", "pac"):
                tot = n_pairs.sum()
                log_bits.append(f"{base} {var} {np.nansum(cov * n_pairs) / tot if tot else NAN:.3f}")
        t_var += time.perf_counter() - t0
        row.update({f"b{j + 1}_{base}": float(fit.b[j]) for j in range(fit.b.size)})
        row.update({f"b0_{base}": fit.b0, f"n_xi_{base}": int(fit.sensors.size),
                    f"xi_sd_{base}": float(np.std(fit.xi)), f"n_fit_units_{base}": fit.n_fit})
    sec["model"] = t_model
    sec["variants"] = t_var
    sec["total"] = time.perf_counter() - t_all
    row.update({"load1": load1, **{f"sec_{k}": sec[k] for k in STAGES},
                **{f"sec_prep_{k}": v for k, v in prep.seconds.items()}})
    logger.info("%s %s #%d |T|=%d |O|=%d N_u=%d | cov %s | %.1fs (prepare %.1f, gamma %.1f, match %.1f, model %.1f, "
                "variants %.1f)", name, sch, dep, nt, prep.obs.size, prep.phi_u.shape[0], ", ".join(log_bits),
                sec["total"], sec["prepare"], sec["gamma"], sec["match"], sec["model"], sec["variants"])
    targets = pd.concat(frames, ignore_index=True)[list(TARGET_COLUMNS)]
    extra: dict[str, object] = {"z_t": z_t, "l_idx": l_idx, "lp_idx": lp_idx, "masks": masks, "mu_t": mu_t_all,
                                "mu_u": mu_u_all, "h_cal": h_cal}
    return E10Output(targets=targets, deploy=row, prep=prep if keep_prepared else None,
                     extra=extra if keep_prepared else None)


# ----------------------------------------------------------------------------- outputs


def _write_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV to path.tmp and rename it."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, float_format="%.10g")
    os.replace(tmp, path)


def write_outputs(out_dir: Path, targets: list[pd.DataFrame], deploys: list[dict[str, object]],
                  failures: list[dict[str, object]]) -> None:
    """Rewrite targets.csv, failures.csv and, last, deploy.csv from all rows so far (each via .tmp and rename).

    Args:
        out_dir: Output directory.
        targets: Frames of targets.csv.
        deploys: Rows of deploy.csv.
        failures: Failed deployments not done since.
    """
    parts = [f for f in targets if len(f)]
    if parts:
        _write_atomic(pd.concat(parts, ignore_index=True), out_dir / "targets.csv")
    _write_atomic(pd.DataFrame(failures, columns=[*KEY, "error"]), out_dir / "failures.csv")
    if deploys:
        _write_atomic(pd.DataFrame(deploys), out_dir / "deploy.csv")


def _sha256(path: Path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment(data_dir: Path, names: list[str]) -> dict[str, object]:
    """Versions, thread variables and sha256 of the inputs and of the code."""
    inputs = {}
    for name in names:
        for path in (data_dir / "clean" / f"{name}.npz", data_dir / "clean" / f"{name}_road.npz"):
            if path.exists():
                inputs[path.name] = _sha256(path)
    code_dir = Path(__file__).resolve().parent
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__,
        "env": {k: os.environ.get(k) for k in ENV_THREADS}, "input_sha256": inputs,
        "code_sha256": {f: _sha256(code_dir / f) for f in CODE_FILES if (code_dir / f).exists()},
    }


def _resume_state(out_dir: Path) -> tuple[list[pd.DataFrame], list[dict[str, object]], list[dict[str, object]],
                                          set[tuple[str, str, int]]]:
    """Rows already in out_dir: only the deployments of deploy.csv count as done."""
    dep = pd.read_csv(out_dir / "deploy.csv")
    done = {(str(r.dataset), str(r.scheme), int(r.deploy)) for r in dep.itertuples()}
    targets: list[pd.DataFrame] = []
    if (out_dir / "targets.csv").exists():
        t = pd.read_csv(out_dir / "targets.csv")
        own = np.array([(str(a), str(b), int(c)) in done for a, b, c in zip(t["dataset"], t["scheme"], t["deploy"],
                                                                              strict=True)], dtype=bool)
        targets.append(t[own].reset_index(drop=True))
    failures: list[dict[str, object]] = []
    if (out_dir / "failures.csv").exists():
        f = pd.read_csv(out_dir / "failures.csv")
        failures = [r for r in f.to_dict("records") if (str(r["dataset"]), str(r["scheme"]), int(r["deploy"]))
                    not in done]
    return targets, dep.to_dict("records"), failures, done


def _cmd_run(args: argparse.Namespace) -> None:
    """The run subcommand."""
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    cfg = dataclasses.replace(ec.E7Config(), k_u=K_U)
    targets: list[pd.DataFrame] = []
    deploys: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        targets, deploys, failures, done = _resume_state(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    command = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    snapshot = {
        "config": dataclasses.asdict(cfg),
        "e10": {"design": "plan/E10_design.md v0", "alpha": ALPHA, "delta": DELTA, "bases": list(BASES),
                "score": "abs", "k_u": K_U, "lambdas": list(LAMBDAS), "pac_lambdas": list(PAC_LAMBDAS),
                "k_idw": K_IDW, "idw_eps_km": IDW_EPS_KM, "shrink": SHRINK, "m_max": cfg.m_max,
                "variants": list(VARIANTS), "h_fit": "e7_assumptions.half_columns (seed e7-assump-half)",
                "prepare": "e7_assumptions.prepare_deployment(keep_arrays=True, keep_scores=True)",
                "plan_deploys": PLAN_DEPLOYS, "new_seeds": []},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": command, "environment": _environment(args.data_dir, args.datasets),
    }
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(snapshot, indent=2, default=str))
    logger.info("E10 -> %s; datasets %s; schemes %s; deployments %d..%s", args.out_dir, args.datasets, args.schemes,
                args.deploy_start, "plan" if args.deploy_end is None else args.deploy_end - 1)
    last_write = time.monotonic()
    for name in args.datasets:
        ds = load_dataset(args.data_dir, name, cfg)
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
                    write_outputs(args.out_dir, targets, deploys, failures)
                    last_write = time.monotonic()
            failures = [f for f in failures if (str(f["dataset"]), str(f["scheme"]), int(f["deploy"])) not in done]
            write_outputs(args.out_dir, targets, deploys, failures)
            last_write = time.monotonic()
        del ds
    logger.info("done: %d deployments, %d failures -> %s", len(done), len(failures), args.out_dir)


# ----------------------------------------------------------------------------- report: metrics


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho over the pairs where both are finite (NaN below 3 pairs or for a constant variable)."""
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return NAN
    return float(stats.spearmanr(a, b).statistic)


def deploy_metrics(g: pd.DataFrame) -> dict[str, float]:
    """Table-1 numbers of one deployment x base x variant.

    Args:
        g: targets.csv rows of one deployment, base and variant.

    Returns:
        cov (pooled over valid pairs, sum cov n_pairs / sum n_pairs), loc (share of targets with a pair and cov >=
        0.9), width (pair-weighted mean 2q over the targets with a pair and finite q), inf (share of targets with a
        pair and q = inf), is (pair-weighted mean interval score over the finite targets).
    """
    n = g["n_pairs"].to_numpy(dtype=np.float64)
    cov = g["cov"].to_numpy(dtype=np.float64)
    q = g["q"].to_numpy(dtype=np.float64)
    isc = g["is"].to_numpy(dtype=np.float64)
    has = n > 0
    fin = has & np.isfinite(q)
    tot = n[has].sum()
    return {
        "cov": float((cov[has] * n[has]).sum() / tot) if tot else NAN,
        "loc": float(np.mean(cov[has] >= LOC_LEVEL - LOC_TOL)) if has.any() else NAN,
        "width": float((2.0 * q[fin] * n[fin]).sum() / n[fin].sum()) if fin.any() else NAN,
        "inf": float(np.mean(~np.isfinite(q[has]))) if has.any() else NAN,
        "is": float((isc[fin] * n[fin]).sum() / n[fin].sum()) if fin.any() else NAN,
    }


def location_metrics(q: np.ndarray, q0: np.ndarray, cov: np.ndarray, level: float = LOC_TARGET) -> dict[str, float]:
    """Table-3 numbers of one deployment x base x variant, on the targets with finite q and q0 (set A).

    Args:
        q: Half-widths of the variant.
        q0: Needed half-widths of the targets (NaN without a pair).
        cov: Time coverage of the variant.
        level: Location share of the needed-width comparison (0.88).

    Returns:
        n (|A|), excl (share of targets with a finite q0 left out because q = inf), loc (share of A with cov >= 0.9),
        qbar (mean q on A), loc_uni (share of A with qbar >= q0), diff (loc - loc_uni), need_ratio (mean half-width
        reaching the location share level with the shape of q, over the uniform half-width reaching it), rho
        (Spearman of q and q0 on A).
    """
    q, q0, cov = (np.asarray(a, dtype=np.float64) for a in (q, q0, cov))
    has0 = np.isfinite(q0)
    a = has0 & np.isfinite(q)
    n = int(a.sum())
    out = {"n": float(n), "excl": float(np.mean(~np.isfinite(q[has0]))) if has0.any() else NAN}
    if n == 0:
        return {**out, "loc": NAN, "qbar": NAN, "loc_uni": NAN, "diff": NAN, "need_ratio": NAN, "rho": NAN}
    qa, q0a = q[a], q0[a]
    loc = float(np.mean(cov[a] >= LOC_LEVEL - LOC_TOL))
    qbar = float(qa.mean())
    loc_uni = float(np.mean(qbar >= q0a))
    rank = max(1, math.ceil(level * n - 1e-9))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(qa > 0, q0a / qa, np.where(q0a > 0, np.inf, 0.0))
    c = float(np.sort(ratio)[rank - 1])
    uni = float(np.sort(q0a)[rank - 1])
    need = c * qbar if math.isfinite(c) else math.inf
    need_ratio = need / uni if uni > 0 else NAN
    return {**out, "loc": loc, "qbar": qbar, "loc_uni": loc_uni, "diff": loc - loc_uni, "need_ratio": need_ratio,
            "rho": _spearman(qa, q0a)}


# ----------------------------------------------------------------------------- report: reading


def _find_dirs(paths: Sequence[Path], marker: str) -> list[Path]:
    """Directories among paths and their immediate subdirectories that contain the marker file."""
    found: list[Path] = []
    for p in paths:
        if (p / marker).is_file():
            found.append(p)
        elif p.is_dir():
            found += sorted(c for c in p.iterdir() if c.is_dir() and (c / marker).is_file())
        else:
            logger.warning("%s does not exist; skipped", p)
    return found


def load_runs(paths: Sequence[Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]]:
    """Read run directories (or their parents); a deployment found twice keeps the first; only deployments of
    deploy.csv count.

    Args:
        paths: Run directories or parents of run directories.

    Returns:
        (targets, deploy, failures, run directories read).

    Raises:
        FileNotFoundError: If no run directory has a deploy.csv.
    """
    dirs = _find_dirs(paths, "deploy.csv")
    if not dirs:
        raise FileNotFoundError(f"no deploy.csv in {[str(p) for p in paths]}")
    seen: set[tuple[str, str, int]] = set()
    tabs, deps, fails = [], [], []
    for d in dirs:
        dep = pd.read_csv(d / "deploy.csv")
        keys = [(str(a), str(b), int(c)) for a, b, c in zip(dep["dataset"], dep["scheme"], dep["deploy"], strict=True)]
        new = {k for k in keys if k not in seen}
        if len(new) < len(set(keys)):
            logger.warning("%s: %d deployments already read from an earlier directory; keeping the first", d,
                           len(set(keys)) - len(new))
        dep = dep[np.array([k in new for k in keys], dtype=bool)]
        if (d / "targets.csv").is_file():
            t = pd.read_csv(d / "targets.csv")
            own = np.array([(str(a), str(b), int(c)) in new for a, b, c in zip(t["dataset"], t["scheme"],
                                                                                 t["deploy"], strict=True)], dtype=bool)
            tabs.append(t[own])
        deps.append(dep)
        seen |= new
        if (d / "failures.csv").is_file():
            f = pd.read_csv(d / "failures.csv")
            if len(f):
                fails.append(f)
    targets = pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame(columns=list(TARGET_COLUMNS))
    failures = pd.concat(fails, ignore_index=True) if fails else pd.DataFrame(columns=[*KEY, "error"])
    if len(failures):
        failures = failures[[(str(a), str(b), int(c)) not in seen for a, b, c in
                             zip(failures["dataset"], failures["scheme"], failures["deploy"], strict=True)]]
    return targets, pd.concat(deps, ignore_index=True), failures, dirs


def _e7_check(t: pd.DataFrame, e7_paths: Sequence[Path]) -> list[list[object]]:
    """Rows of the g / pac check against the per-target coverage of E7 / E6 (sites.csv).

    E7 wrote sites.csv with float_format %.6g, so a target agrees when its covered count round(cov n_pairs) is the
    same on both sides (exact: 1 / n_pairs is far above the 6-digit rounding) and both are NaN or both are not.
    """
    dirs = _find_dirs(e7_paths, "sites.csv")
    keys = set(map(tuple, t[["dataset", "scheme", "deploy"]].drop_duplicates().astype(str).to_numpy().tolist()))
    want = {f"cov__{b}__{m}__abs" for b in BASES for m in ("ours_m", "ours_pac")}
    parts = []
    for d in dirs:
        s = pd.read_csv(d / "sites.csv", usecols=lambda c: c in {*KEY, "sensor", *want})
        s = s[[(str(a), str(b), str(c)) in keys for a, b, c in zip(s["dataset"], s["scheme"], s["deploy"],
                                                                     strict=True)]]
        if len(s):
            parts.append(s)
    if not parts:
        return []
    e7 = pd.concat(parts, ignore_index=True).drop_duplicates([*KEY, "sensor"])
    rows: list[list[object]] = []
    for (name, scheme, base), g in t[t["variant"].isin(["g", "pac"])].groupby(["dataset", "scheme", "base"],
                                                                                sort=False):
        for var, method in (("g", "ours_m"), ("pac", "ours_pac")):
            col = f"cov__{base}__{method}__abs"
            label = [_cell(str(name), str(scheme)), BASE_NAMES.get(str(base), str(base)), var]
            if col not in e7.columns:
                rows.append([*label, 0, 0, "—", "—"])
                continue
            mine = g[g["variant"] == var][[*KEY, "sensor", "cov", "n_pairs"]]
            j = mine.merge(e7[[*KEY, "sensor", col]], on=[*KEY, "sensor"], how="inner")
            if j.empty:
                rows.append([*label, 0, 0, "—", "—"])
                continue
            a, b = j["cov"].to_numpy(dtype=float), j[col].to_numpy(dtype=float)
            n = j["n_pairs"].to_numpy(dtype=float)
            nan_a, nan_b = np.isnan(a), np.isnan(b)
            bad = nan_a != nan_b
            both = ~nan_a & ~nan_b
            bad[both] = np.rint(a[both] * n[both]) != np.rint(b[both] * n[both])
            diff = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
            rows.append([*label, int(j[KEY].drop_duplicates().shape[0]), len(j), f"{diff:.2g}", int(bad.sum())])
    return rows


# ----------------------------------------------------------------------------- report: formatting


def _pct(x: float) -> str:
    """Percentage with one decimal (— if not finite)."""
    return f"{100.0 * x:.1f}" if np.isfinite(x) else "—"


def _ci(iv: Interval, scale: float = 100.0, digits: int = 1) -> str:
    """[lo, hi] of an interval (— below 2 values)."""
    if iv.n < 2 or not np.isfinite(iv.lo):
        return "—"
    return f"[{scale * iv.lo:.{digits}f}, {scale * iv.hi:.{digits}f}]"


def _mean_ci(iv: Interval, scale: float = 1.0, digits: int = 2, signed: bool = False) -> str:
    """mean [lo, hi]."""
    if iv.n == 0 or not np.isfinite(iv.mean):
        return "—"
    f = f"{{:{'+' if signed else ''}.{digits}f}}"
    m = f.format(scale * iv.mean)
    if iv.n < 2 or not np.isfinite(iv.lo):
        return f"{m} [—]"
    return f"{m} [{f.format(scale * iv.lo)}, {f.format(scale * iv.hi)}]"


def _g(x: float, digits: int = 4) -> str:
    """Number with significant digits (∞, —)."""
    if not np.isfinite(x):
        return "∞" if x == math.inf else "—"
    return f"{x:.{digits}g}"


def _mean(x: Sequence[float] | np.ndarray) -> float:
    """Mean of the finite values (NaN if none)."""
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else NAN


def _order(values: Sequence[str], order: Sequence[str]) -> list[str]:
    """Distinct values in the given order, unknown ones sorted at the end."""
    vals = list(dict.fromkeys(values))
    return [v for v in order if v in vals] + sorted(v for v in vals if v not in order)


def _cells(t: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(dataset, scheme, base) in display order."""
    out = []
    for name in _order(t["dataset"].astype(str).tolist(), DATASETS):
        sub = t[t["dataset"] == name]
        for scheme in _order(sub["scheme"].astype(str).tolist(), SCHEMES):
            for base in _order(sub[sub["scheme"] == scheme]["base"].astype(str).tolist(), BASES):
                out.append((name, scheme, base))
    return out


def _cell(name: str, scheme: str) -> str:
    """Display name of a dataset x hold-out cell."""
    return f"{DATASET_NAMES.get(name, name)} · {SCHEME_NAMES.get(scheme, scheme)}"


def table1_rows(t: pd.DataFrame) -> list[list[object]]:
    """Rows of table 1 (dataset x hold-out x base x variant).

    Args:
        t: targets.csv rows.

    Returns:
        Rows: cell, base, variant, deployments, pooled coverage mean (%), 95% CI, P10, share of deployments below 85%,
        location share (%), bounded width 2q, share of unbounded targets (%), interval score, nominal.
    """
    rows: list[list[object]] = []
    for name, scheme, base in _cells(t):
        cell = t[(t["dataset"] == name) & (t["scheme"] == scheme) & (t["base"] == base)]
        for var in _order(cell["variant"].astype(str).tolist(), VARIANTS):
            per = [deploy_metrics(g) for _, g in cell[cell["variant"] == var].groupby("deploy", sort=True)]
            covs = np.array([p["cov"] for p in per])
            iv = t_interval(covs)
            fin = covs[np.isfinite(covs)]
            nominal = (iv.n >= 2 and iv.mean >= NOMINAL_MEAN - 1e-12 and iv.hi >= NOMINAL_UPPER - 1e-12)
            rows.append([_cell(name, scheme), BASE_NAMES.get(base, base), var, len(per), _pct(iv.mean), _ci(iv),
                         _pct(float(np.quantile(fin, 0.1))) if fin.size else "—",
                         _pct(float(np.mean(fin < LOW_DEPLOY))) if fin.size else "—",
                         _pct(_mean([p["loc"] for p in per])), _g(_mean([p["width"] for p in per])),
                         _pct(_mean([p["inf"] for p in per])), _g(_mean([p["is"] for p in per])),
                         "yes" if nominal else ("too few deployments" if iv.n < 2 else "no")])
    return rows


def table2_rows(t: pd.DataFrame) -> list[list[object]]:
    """Rows of table 2: per deployment paired with g; coverage difference (pp), width ratio, interval-score ratio."""
    rows: list[list[object]] = []
    for name, scheme, base in _cells(t):
        cell = t[(t["dataset"] == name) & (t["scheme"] == scheme) & (t["base"] == base)]
        ref = {d: deploy_metrics(g) for d, g in cell[cell["variant"] == "g"].groupby("deploy", sort=True)}
        for var in TABLE2_VARIANTS:
            sub = cell[cell["variant"] == var]
            if sub.empty or not ref:
                continue
            dc, wr, ir = [], [], []
            for d, g in sub.groupby("deploy", sort=True):
                if d not in ref:
                    continue
                m, r = deploy_metrics(g), ref[d]
                dc.append(m["cov"] - r["cov"])
                wr.append(m["width"] / r["width"] if r["width"] > 0 else NAN)
                ir.append(m["is"] / r["is"] if r["is"] > 0 else NAN)
            rows.append([_cell(name, scheme), BASE_NAMES.get(base, base), var, len(dc),
                         _mean_ci(t_interval(dc), 100.0, 1, signed=True), _mean_ci(t_interval(wr), 1.0, 3),
                         _mean_ci(t_interval(ir), 1.0, 3)])
    return rows


def table3_rows(t: pd.DataFrame) -> list[list[object]]:
    """Rows of table 3 (location level): variant against the uniform half-width of the same mean, per deployment."""
    rows: list[list[object]] = []
    for name, scheme, base in _cells(t):
        cell = t[(t["dataset"] == name) & (t["scheme"] == scheme) & (t["base"] == base)]
        for var in TABLE3_VARIANTS:
            sub = cell[cell["variant"] == var]
            if sub.empty:
                continue
            per, rho_need = [], []
            for _, g in sub.groupby("deploy", sort=True):
                per.append(location_metrics(g["q"].to_numpy(), g["q0"].to_numpy(), g["cov"].to_numpy()))
                if var == "n_match":
                    rho_need.append(_spearman(g["q_need"].to_numpy(), g["q0"].to_numpy()))
            rows.append([_cell(name, scheme), BASE_NAMES.get(base, base), var, len(per),
                         _pct(_mean([p["excl"] for p in per])), _pct(_mean([p["loc"] for p in per])),
                         _g(_mean([p["qbar"] for p in per])), _pct(_mean([p["loc_uni"] for p in per])),
                         _mean_ci(t_interval([p["diff"] for p in per]), 100.0, 1, signed=True),
                         _mean_ci(t_interval([p["need_ratio"] for p in per]), 1.0, 3),
                         f"{_mean([p['rho'] for p in per]):.2f}" if np.isfinite(_mean([p["rho"] for p in per]))
                         else "—",
                         f"{_mean(rho_need):.2f}" if var == "n_match" and np.isfinite(_mean(rho_need)) else "—"])
    return rows


def table4_rows(dep: pd.DataFrame) -> list[list[object]]:
    """Rows of table 4: median seconds per deployment of every step, by dataset x hold-out."""
    rows: list[list[object]] = []
    for name in _order(dep["dataset"].astype(str).tolist(), DATASETS):
        sub = dep[dep["dataset"] == name]
        for scheme in _order(sub["scheme"].astype(str).tolist(), SCHEMES):
            g = sub[sub["scheme"] == scheme]
            rows.append([_cell(name, scheme), len(g), f"{g['n_units'].median():.0f}",
                         *(f"{g[f'sec_{s}'].median():.1f}" for s in STAGES)])
    return rows


def write_report(run_paths: Sequence[Path], e7_paths: Sequence[Path], out_path: Path, command: str = "") -> str:
    """Write the pilot report (design section 4).

    Args:
        run_paths: E10 run directories or their parents.
        e7_paths: E7 / E6 run directories or parents with sites.csv (check of g and pac); may be empty.
        out_path: Markdown file.
        command: Command line recorded in the report.

    Returns:
        The markdown text.
    """
    t, dep, fails, dirs = load_runs(run_paths)
    lines = ["# E10 trial run: adding the location to the calibration (generated by the script)", "",
             (f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}; design `plan/E10_design.md` v0; all numbers "
             "computed by `code/e10_local.py report` from the CSV files of the directories below."),
             f"- Directories read: {', '.join(f'`{d}`' for d in dirs)}; deployments {len(dep)}, failures {len(fails)}.",
             f"- Command: `{command}`" if command else "", "",
             ("Conventions: α = 0.10, δ = 0.10; the pooled coverage of a deployment "
             "is weighted by valid pairs; across deployments, mean and "
             "t-distribution 95% CI; nominal = mean ≥ 89% and CI upper end ≥ 90%; "
             "location share = share of the targets with valid pairs whose coverage "
             "over time is ≥ 90%, first within a deployment, then averaged over "
             "deployments; width 2q only over bounded targets, weighted by valid "
             "pairs; the interval score likewise only over bounded targets."), ""]
    lines += ["## 0. Check of `g`, `pac` against the per-target coverage of E7", ""]
    chk = _e7_check(t, e7_paths) if e7_paths else []
    if chk:
        lines += ["The sites.csv of E7 is written with 6 significant digits, so the 'largest absolute difference' is not 0; the criterion is equal coverage counts round(cov × number of valid pairs).", ""]
        lines += md_table(["dataset · hold-out", "predictor", "variant", "matched deployments", "matched targets", "largest absolute difference", "targets with different counts"],
                          chk, "lllrrrr")
    else:
        lines += ["No `--e7` directory given or no matched deployments.", ""]
    lines += ["## 1. Each dataset × hold-out × predictor × variant", ""]
    lines += md_table(["dataset · hold-out", "predictor", "variant", "deployments", "pooled coverage %", "95% CI", "deployment P10 %",
                       "deployments < 85% %", "location share %", "mean width 2q", "unbounded targets %", "interval score", "nominal"],
                      table1_rows(t), "lllrrrrrrrrrl")
    lines += ["## 2. Paired comparison with `g` (by deployment)", "",
              "Coverage differences in percentage points; width ratio, interval-score ratio = variant / `g` (bounded part); mean [95% CI].", ""]
    lines += md_table(["dataset · hold-out", "predictor", "variant", "deployments", "coverage difference pp", "width ratio", "interval-score ratio"], table2_rows(t),
                      "lllrrrr")
    lines += ["## 3. Location level", "",
              ("Set A = targets with finite q0 and bounded q of the variant ('excluded "
              "%' is the share of targets with finite q0 but unbounded q, which are "
              "excluded). Uniform half-width = the mean q̄ of the variant's "
              "half-widths over A, used for all targets; its location share = mean(q̄ "
              "≥ q0). Required half-width ratio = the mean half-width when the shape "
              "of the variant is kept and scaled as a whole until the location share "
              "reaches exactly 88%, divided by the value at which the uniform "
              "half-width reaches 88% (< 1 means the shape is more economical). "
              "Spearman is the mean over deployments of the within-deployment rank "
              "correlation."), ""]
    lines += md_table(["dataset · hold-out", "predictor", "variant", "deployments", "excluded %", "location share %", "mean half-width q̄", "uniform half-width location share %",
                       "difference pp [95% CI]", "88% required half-width ratio", "ρ(q, q0)", "ρ(q_need, q0)"], table3_rows(t),
                      "lllrrrrrrrrr")
    lines += ["## 4. Seconds per deployment (median)", ""]
    lines += md_table(["dataset · hold-out", "deployments", "pseudo-units", *(f"{s}" for s in STAGES)], table4_rows(dep),
                      "lrr" + "r" * len(STAGES))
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
    write_report(list(args.runs), list(args.e7), args.out, command)
    logger.info("report -> %s", args.out)


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments of the two subcommands."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="compute the variants of the given deployments")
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
    rep.add_argument("--out", type=Path, default=Path("evidence/E10_pilot.md"))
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
