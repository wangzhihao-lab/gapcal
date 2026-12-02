"""E15: the leave-one-out pool with an extrapolating location scale (plan/E13_design.md section 16).

Thin driver that changes no existing file. Pool = the leave-one-out units u_a = (a, O minus {a}), a in O (the masks
of e12_ours.loo_masks, scores by e7_common.unit_residuals exactly as e12_ours.ablation). Calibration times are split
into H_fit / H_cal by the existing rule (e7_assumptions.half_columns, the same draw e12_ours uses for the deployment).
Every variant pools the normalised H_cal scores of all leave-one-out units into one sample and takes the
(n + 1)-corrected split-conformal quantile (e12_ours.pooled_split_q, the quantile of loo_t_sc); the half-width at a
target is q_hat sigma(target) (times the time factor for loo_nt_sc).

* loo_d1_sc: sigma(u) = exp(a + c log d1(u)); (a, c) = ordinary least squares of log Q_a on log d1(u_a) across the
  leave-one-out units, Q_a = e7_ours.needed_halfwidth of the unit's H_fit scores at alpha (as e11_dev.py:741-743).
* loo_n_sc: sigma(u) = exp(b0 + b.z_u + beta xi_tilde_u). z = the configuration (log d1, log d5, n_r) of
  e7_common.pseudo_units / target_geometry, standardised with the mean and standard deviation of the leave-one-out
  units (e7_ours.Standardizer); (b0, b) = least squares of log Q_a on z_a; xi_a = its residual; xi_tilde =
  inverse-distance interpolation of the other sensors' xi (e10_local.unit_xi / point_xi: 5 nearest, weights
  1 / (d + 0.001 km); a unit never uses its own xi, a target uses all of O); beta = least squares through the origin
  of xi_a on xi_tilde_a, one number per network, clipped to [0, 1].
* loo_nt_sc: loo_n_sc times the time factor h of loo_t_sc (e12_ours.fit_scale: same features, model,
  hyper-parameters, 5 sensor folds, 1% floor, same seed stable_seed("e12-gbm-loo", ...), same fold and subsample
  draws), trained on the location-normalised scores s / exp(mu_u) instead of the raw scores.
* loo_global_sc, loo_t_sc: recomputed for reconciliation with `e12_ours.py run`, through the same code as the new
  rows with sigma = 1 (loo_global_sc on all calibration times, as e12_ours.py:368; loo_t_sc on H_cal with the time
  factor fitted on the raw scores, as e12_ours.py:352-355, 369).

Readings of points the design leaves open (also in config.json, "readings"):
 1. The deployment is prepared without the pool Gamma's scores and GBMs (prepare_loo): only the steps of
    e7_assumptions.prepare_deployment and e11_dev.run_deployment that the rows need, in their order.
 2. The standardisation uses all leave-one-out units (also those without a finite log Q_a), as e11_dev fits its
    Standardizer on all Gamma units.
 3. Only units with a finite, positive Q_a enter the regressions; the others still have a sigma and are calibrated.
 4. xi_a is the raw least-squares residual (no shrinkage n_a / (n_a + 5) as in e10_local.fit_difficulty).
 5. Only units with a finite xi_a are interpolation sources; beta uses the units where xi_a and xi_tilde_a are
    finite; an empty denominator gives beta = 0 (as e11_dev.fit_shrinkage).
 6. log d1 is not standardised in loo_d1_sc. Least squares by numpy.linalg.lstsq(rcond=None) on [1, x].
 7. The three new rows calibrate on H_cal and fit on H_fit; loo_global_sc keeps all calibration times.
 8. Half-width order (q sigma_t) h_t, as t_gbm (e11_dev.py:796); mu in targets.csv is log sigma_t of the new rows.
 9. The time factor of loo_nt_sc uses the seed, sensor folds and subsample generator of loo_t_sc (so with sigma = 1
    it is loo_t_sc's time factor, the design's acceptance check); log d1 stays one of its features.
10. Every scale is fitted per base (KRG, LR) from that base's scores, as e11_dev fits its difficulty model.

Outputs (in --out-dir): targets.csv (e11_dev.TARGET_COLUMNS; variants OUTPUT_VARIANTS, both bases), deploy.csv (one
row per deployment: sizes, fitted coefficients, quantiles, GBM sizes, stage seconds), failures.csv, config.json
(config.resume_<stamp>.json on --resume). `compare --new DIR --old DIR` compares the shared variants and columns
of two output directories as written.

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e15_loo_scale.py run --splits-dir splits/cloud_c9i_20261111 --data-dir data \
    --out-dir runs/_e15_try_$STAMP --log-file runs/_e15_try_$STAMP/run.log \
    --datasets aqi36 --schemes cluster --deploy-start 30 --deploy-end 31
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import re
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_assumptions as ea
import e7_common as ec
import e7_ours as eo
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e12_splits as es
import uk_e7 as drv
from uk_gate1 import Dataset, stable_seed

__all__ = [
    "CHECK_VARIANTS",
    "NEW_VARIANTS",
    "OUTPUT_VARIANTS",
    "D1Scale",
    "LooDeployment",
    "NScale",
    "compare_dirs",
    "fit_d1_scale",
    "fit_n_scale",
    "located_halfwidths",
    "loo_logq",
    "loo_time_factor",
    "main",
    "ols",
    "origin_beta",
    "prepare_loo",
    "run_one",
]

logger = logging.getLogger(__name__)

ALPHA = e11.ALPHA
BASES = e11.BASES
NEW_VARIANTS = ("loo_d1_sc", "loo_n_sc", "loo_nt_sc")
CHECK_VARIANTS = ("loo_global_sc", "loo_t_sc")
OUTPUT_VARIANTS = (*CHECK_VARIANTS, *NEW_VARIANTS)
STAGES = ("prepare", "loo_res", "loo_feat", "gbm_t", "gbm_nt", "variants", "total")
CODE_FILES = ("e15_loo_scale.py", *e12o.CODE_FILES)
SEED_TAG = "e12-gbm-loo"  # the seed of loo_t_sc (e12_ours.py:352), used by both time factors
TARGET_KEY = ["dataset", "scheme", "deploy", "sensor", "base", "variant"]
DEPLOY_KEY = ["dataset", "scheme", "deploy"]
TIMING_PREFIX = ("sec_", "load1")
NAN = float("nan")
READINGS = [" ".join(item.split()) for item in re.split(
    r"\n\s*(?=\d+\. )", (__doc__ or "").split("Readings of points")[1].split("Outputs (in")[0])[1:]]


# ----------------------------------------------------------------------------- the location scales (pure)


def loo_logq(scores: np.ndarray, h_fit: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """log Q_a of every unit: the needed half-width of its H_fit scores, NaN unless finite and positive.

    The rule of e11_dev.py:741-743 (the difficulty model's target).

    Args:
        scores: (n_units, n_cal) scores, NaN invalid.
        h_fit: Calibration columns of H_fit.
        alpha: Level of the needed half-width.

    Returns:
        (n_units,) log Q_a.
    """
    q = np.asarray(eo.needed_halfwidth(np.asarray(scores)[:, h_fit], alpha), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(q) & (q > 0), np.log(q), np.nan)


def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Ordinary least squares of y on [1, x] over the rows with a finite y.

    Args:
        y: (n,) responses, non-finite rows left out.
        x: (n,) or (n, p) regressors.

    Returns:
        (intercept, (p,) slopes, (n,) use mask).

    Raises:
        ValueError: If no row has a finite y.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    use = np.isfinite(y)
    if not use.any():
        raise ValueError("no leave-one-out unit with a valid needed half-width")
    design = np.column_stack([np.ones(int(use.sum())), x[use]])
    coef = np.linalg.lstsq(design, y[use], rcond=None)[0]
    return float(coef[0]), coef[1:], use


@dataclass(frozen=True)
class D1Scale:
    """loo_d1_sc: log sigma = a + c log d1.

    Attributes:
        a: Intercept.
        c: Slope on log d1.
        n_fit: Units in the regression.
        mu_u: (n_units,) log sigma of the units.
        mu_t: (n_t,) log sigma of the targets.
    """

    a: float
    c: float
    n_fit: int
    mu_u: np.ndarray
    mu_t: np.ndarray


def fit_d1_scale(logq: np.ndarray, log_d1_u: np.ndarray, log_d1_t: np.ndarray) -> D1Scale:
    """Fit loo_d1_sc's scale on the leave-one-out units and evaluate it at the units and the targets.

    Args:
        logq: (n_units,) log Q_a (loo_logq).
        log_d1_u: (n_units,) log d1 of the units (context O minus {a}).
        log_d1_t: (n_t,) log d1 of the targets (context O).

    Returns:
        D1Scale.
    """
    a, c, use = ols(logq, log_d1_u)
    cc = float(c[0])
    return D1Scale(a=a, c=cc, n_fit=int(use.sum()), mu_u=a + cc * np.asarray(log_d1_u, dtype=np.float64),
                   mu_t=a + cc * np.asarray(log_d1_t, dtype=np.float64))


@dataclass(frozen=True)
class NScale:
    """loo_n_sc: log sigma = b0 + b.z + beta xi_tilde.

    Attributes:
        b0: Intercept.
        b: (3,) slopes on the standardised configuration.
        beta: Coefficient of xi_tilde (through the origin, clipped to [0, 1]).
        beta_raw: The same before clipping (0 for an empty denominator).
        z_mean: (3,) mean of the units' configurations (the standardisation).
        z_sd: (3,) their standard deviation (1 for a constant column).
        n_fit: Units in the regression.
        n_beta: Units in the beta regression.
        xi_u: (n_units,) xi_a (NaN outside the regression).
        xt_u: (n_units,) xi_tilde of the units (from the other sensors).
        xt_t: (n_t,) xi_tilde of the targets (from all of O).
        mu_u: (n_units,) log sigma of the units.
        mu_t: (n_t,) log sigma of the targets.
    """

    b0: float
    b: np.ndarray
    beta: float
    beta_raw: float
    z_mean: np.ndarray
    z_sd: np.ndarray
    n_fit: int
    n_beta: int
    xi_u: np.ndarray
    xt_u: np.ndarray
    xt_t: np.ndarray
    mu_u: np.ndarray
    mu_t: np.ndarray


def origin_beta(xi: np.ndarray, xi_tilde: np.ndarray) -> tuple[float, float, int]:
    """Least squares through the origin of xi on xi_tilde, clipped to [0, 1] (one number per network).

    Args:
        xi: (n,) own effects (NaN: no part).
        xi_tilde: (n,) interpolated effects of the other sensors (NaN: no part).

    Returns:
        (beta clipped, beta before clipping (0 for an empty denominator, as e11_dev.fit_shrinkage), units used).
    """
    xi = np.asarray(xi, dtype=np.float64)
    xt = np.asarray(xi_tilde, dtype=np.float64)
    ok = np.isfinite(xi) & np.isfinite(xt)
    den = float(np.sum(xt[ok] ** 2))
    raw = float(np.sum(xt[ok] * xi[ok]) / den) if den > 0 else 0.0
    return float(np.clip(raw, 0.0, 1.0)), raw, int(ok.sum())


def fit_n_scale(logq: np.ndarray, phi_u: np.ndarray, phi_t: np.ndarray, sensor_u: np.ndarray, obs: np.ndarray,
                unobs: np.ndarray, dist: np.ndarray) -> NScale:
    """Fit loo_n_sc's scale on the leave-one-out units and evaluate it at the units and the targets.

    Args:
        logq: (n_units,) log Q_a (loo_logq).
        phi_u: (n_units, 3) raw configurations of the units.
        phi_t: (n_t, 3) raw configurations of the targets.
        sensor_u: (n_units,) own sensor of every unit (unit u is the single mask {sensor_u[u]}).
        obs: Observed sensors O (sorted).
        unobs: Targets.
        dist: (n_sensors, n_sensors) distances (km).

    Returns:
        NScale.
    """
    st = eo.Standardizer.fit(phi_u)
    z_u, z_t = st.transform(phi_u), st.transform(phi_t)
    b0, b, use = ols(logq, z_u)
    xi_u = np.full(z_u.shape[0], np.nan)
    xi_u[use] = np.asarray(logq, dtype=np.float64)[use] - b0 - z_u[use] @ b
    xi_full = np.full(dist.shape[0], np.nan)
    xi_full[np.asarray(sensor_u, dtype=int)] = xi_u
    masks = [np.array([a], dtype=int) for a in np.asarray(sensor_u, dtype=int)]
    xt_u = e10.unit_xi(dist, np.asarray(obs, dtype=int), masks, xi_full)
    xt_t = e10.point_xi(dist, np.asarray(unobs, dtype=int), np.asarray(obs, dtype=int), xi_full)
    beta, beta_raw, n_beta = origin_beta(xi_u, xt_u)
    return NScale(b0=b0, b=b, beta=beta, beta_raw=beta_raw, z_mean=st.mean, z_sd=st.std, n_fit=int(use.sum()),
                  n_beta=n_beta, xi_u=xi_u, xt_u=xt_u, xt_t=xt_t, mu_u=b0 + z_u @ b + beta * xt_u,
                  mu_t=b0 + z_t @ b + beta * xt_t)


def located_halfwidths(scores_cal: np.ndarray, sigma_u: np.ndarray, sigma_t: np.ndarray,
                       h_u: np.ndarray | None = None, h_t: np.ndarray | None = None, alpha: float = ALPHA
                       ) -> np.ndarray:
    """w = (q sigma_t) h_t with q the pooled split-conformal quantile of scores / (sigma_u h_u).

    e12_ours.scaled_halfwidths with idx None and pooled (the quantile of loo_t_sc). With sigma = 1 it gives
    loo_global_sc (h None, all calibration columns) and loo_t_sc (h of the raw scores, H_cal) bit for bit.

    Args:
        scores_cal: (n_units, n_cols) calibration scores, NaN invalid.
        sigma_u: (n_units,) location scale of the units.
        sigma_t: (n_t,) location scale of the targets.
        h_u: (n_units, n_cols) time factor of the units (None: 1).
        h_t: (n_test, n_t) time factor of the targets (None: constant half-widths).
        alpha: Miscoverage level.

    Returns:
        (n_test, n_t) half-widths, or (n_t,) without h_t.
    """
    su = np.asarray(sigma_u, dtype=np.float64)[:, None]
    scale_u = su if h_u is None else su * h_u
    return e12o.scaled_halfwidths(np.asarray(scores_cal, dtype=np.float64), scale_u, None, sigma_t, h_t, alpha,
                                  pooled=True)


# ----------------------------------------------------------------------------- one deployment


@dataclass(frozen=True)
class LooDeployment:
    """What the leave-one-out rows of one deployment need (prepare_loo).

    Attributes:
        key: (dataset, scheme, deployment).
        obs, unobs: O and the targets T.
        ts_cal, ts_test: Calibration and test times.
        beta, cov, eps: LR coefficients, KRG covariance, sigma floor (as KeptScores).
        abs_err: {base: (n_test, n_t)} absolute test errors.
        keep: (n_test, n_t) valid test pairs.
        q0: {base: (n_t,)} needed half-widths of the targets at alpha.
        phi_t: (n_t, 3) configurations of the targets.
        n_dom: (n_t,) dominating Gamma sensors; flag: n_dom < m_min.
        h_fit, h_cal: Calibration columns of the two halves.
        x_t: (n_t, n_test, 4) target features of the time factor.
        seconds: Stage seconds.
    """

    key: tuple[str, str, int]
    obs: np.ndarray
    unobs: np.ndarray
    ts_cal: np.ndarray
    ts_test: np.ndarray
    beta: np.ndarray
    cov: object
    eps: float
    abs_err: dict[str, np.ndarray]
    keep: np.ndarray
    q0: dict[str, np.ndarray]
    phi_t: np.ndarray
    n_dom: np.ndarray
    flag: np.ndarray
    h_fit: np.ndarray
    h_cal: np.ndarray
    x_t: np.ndarray
    seconds: float


def prepare_loo(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config) -> LooDeployment:
    """The steps of prepare_deployment and run_deployment that the leave-one-out rows use, in their order.

    Rewritten because e7_assumptions.prepare_deployment always computes the scores of every Gamma unit; the lines
    kept are e7_assumptions.py:634-640 (deployment, times, LR, variogram, sigma floor), 643-645 and 650 (Gamma
    geometry, target geometry, n_dom), 688-692 (test errors, Q_0 at alpha), e11_dev.py:711-716 (target features)
    and 720-722 (H_fit / H_cal).

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: The E11 settings.

    Returns:
        LooDeployment.
    """
    t0 = time.perf_counter()
    unobs, obs, _frac, _kc = ec.deployment(ds, scheme, i, cfg)
    ts_train, ts_cal, _ts_val, ts_test = ec.times(ds, obs, scheme, i, cfg)
    parts = (ds.name, scheme, i)
    beta = ec.train_lr(ds, obs, ts_train, cfg, parts)
    cov = ec.fit_semivariogram(ec.empirical_variogram(ds, obs, ts_train, cfg, "local"), ds.name)
    eps = ec.sigma_floor(ds, obs, ts_train, cfg)
    masks = ec.gamma_masks(ds, obs, cfg, parts)
    units = ec.pseudo_units(ds, obs, masks, cfg)
    tg = ec.target_geometry(ds, obs, unobs, cfg)
    n_dom = drv.dominance_count(tg.phi_sph, units.phi_sph, units.sensor)
    sp = ec.predict_static(ds, unobs, obs, ts_test, cfg, beta, cov, eps=eps)
    keep = sp.ok & ds.valid[ts_test][:, unobs]
    y_t = ds.values[ts_test][:, unobs]
    abs_err = {b: np.where(keep, np.abs(y_t - sp.preds[b]), np.nan) for b in BASES}
    q0 = {b: np.asarray(eo.needed_halfwidth(abs_err[b].T, ALPHA), dtype=np.float64) for b in BASES}
    nb_t = e11.context_neighbours(ds.dist, unobs, obs)
    lt, st_, vt = (a.T.astype(np.float32) for a in e11.context_features(ds.values, ds.valid, ts_test, nb_t))
    x_t = e11.feature_matrix(lt, st_, vt, tg.phi_sph[:, 0][:, None], float(eps))
    h_fit = ea.half_columns(int(ts_cal.size), parts)
    h_cal = np.setdiff1d(np.arange(ts_cal.size), h_fit, assume_unique=True)
    return LooDeployment(key=parts, obs=obs, unobs=unobs, ts_cal=ts_cal, ts_test=ts_test, beta=beta, cov=cov,
                         eps=float(eps), abs_err=abs_err, keep=keep, q0=q0, phi_t=tg.phi_sph, n_dom=n_dom,
                         flag=n_dom < cfg.m_min, h_fit=h_fit, h_cal=h_cal, x_t=x_t,
                         seconds=time.perf_counter() - t0)


def loo_time_factor(target: np.ndarray, d: LooDeployment, feats: tuple[np.ndarray, np.ndarray, np.ndarray],
                    log_d1_u: np.ndarray, sensor_u: np.ndarray, n_sensors: int, base: str) -> e12o.ScaleFit:
    """The time factor of loo_t_sc (e12_ours.py:352-355) on a given training target.

    A fresh generator from the loo_t_sc seed draws the sensor folds, then the subsample, so both time factors of a
    deployment and base use the same folds and, when the valid pairs agree, the same training pairs.

    Args:
        target: (n_units, n_cal) training target (raw scores for loo_t_sc, s / exp(mu_u) for loo_nt_sc).
        d: The prepared deployment.
        feats: (L, S, V) of the units on the calibration times.
        log_d1_u: (n_units,) log d1 of the units.
        sensor_u: (n_units,) own sensor of every unit.
        n_sensors: Sensors of the dataset.
        base: Base model.

    Returns:
        e12_ours.ScaleFit.
    """
    name, sch, dep = d.key
    seed = stable_seed(SEED_TAG, name, sch, dep, base)
    rng = np.random.default_rng(seed)
    fold = e11.sensor_folds(d.obs, n_sensors, e11.N_FOLDS, rng)[sensor_u]
    return e12o.fit_scale(target, feats, log_d1_u, d.eps, fold, d.h_fit, d.h_cal, d.x_t, seed, rng)


def run_one(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config) -> tuple[pd.DataFrame, dict[str, object]]:
    """targets.csv rows (OUTPUT_VARIANTS x bases) and the deploy.csv row of one deployment.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: The E11 settings.

    Returns:
        (targets rows, deploy row).
    """
    t_all = time.perf_counter()
    load1 = os.getloadavg()[0]
    sec = dict.fromkeys(STAGES, 0.0)
    d = prepare_loo(ds, scheme, i, cfg)
    sec["prepare"] = d.seconds
    name, sch, dep = d.key
    nt, n_sens = d.unobs.size, ds.dist.shape[0]

    # leave-one-out scores and unit features: e12_ours.py:324-331
    t0 = time.perf_counter()
    gm = e12o.loo_masks(d.obs)
    ur = ec.unit_residuals(ds, d.obs, gm, np.arange(len(gm)), d.ts_cal, cfg, d.beta, d.cov, eps=d.eps)
    sec["loo_res"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    units = ec.pseudo_units(ds, d.obs, gm, cfg)
    log_d1_u = units.phi_sph[:, 0]
    feats = e11._features_by_chunk(ds, d.ts_cal, e11.unit_neighbours(ds.dist, d.obs, gm.masks))
    sec["loo_feat"] = time.perf_counter() - t0

    row: dict[str, object] = {"dataset": name, "scheme": sch, "deploy": dep, "n_unobserved": int(nt),
                              "n_observed": int(d.obs.size), "n_cal": int(d.ts_cal.size), "n_fit": int(d.h_fit.size),
                              "n_cal_half": int(d.h_cal.size), "n_test": int(d.ts_test.size),
                              "n_loo_units": len(gm)}
    frames: list[pd.DataFrame] = []
    ones_u, ones_t = np.ones(len(gm)), np.ones(nt)
    for base in BASES:
        s = ur.scores(base, "abs")
        s_cal = s[:, d.h_cal].astype(np.float64)
        logq = loo_logq(s, d.h_fit)
        d1s = fit_d1_scale(logq, log_d1_u, d.phi_t[:, 0])
        ns = fit_n_scale(logq, units.phi_sph, d.phi_t, units.sensor, d.obs, d.unobs, ds.dist)
        sig_u, sig_t = np.exp(ns.mu_u), np.exp(ns.mu_t)

        t0 = time.perf_counter()
        h_raw = loo_time_factor(s, d, feats, log_d1_u, units.sensor, n_sens, base)
        sec["gbm_t"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        h_n = loo_time_factor(s.astype(np.float64) / sig_u[:, None], d, feats, log_d1_u, units.sensor, n_sens, base)
        sec["gbm_nt"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        w = {
            "loo_global_sc": located_halfwidths(s, ones_u, ones_t),
            "loo_t_sc": located_halfwidths(s_cal, ones_u, ones_t, h_raw.h_u, h_raw.h_t),
            "loo_d1_sc": located_halfwidths(s_cal, np.exp(d1s.mu_u), np.exp(d1s.mu_t)),
            "loo_n_sc": located_halfwidths(s_cal, sig_u, sig_t),
            "loo_nt_sc": located_halfwidths(s_cal, sig_u, sig_t, h_n.h_u, h_n.h_t),
        }
        mu = {"loo_d1_sc": d1s.mu_t, "loo_n_sc": ns.mu_t, "loo_nt_sc": ns.mu_t}
        for var in OUTPUT_VARIANTS:
            cov, width, isc, n_pairs, kappa = e11.evaluate(d.abs_err[base], d.keep, w[var], ALPHA)
            frames.append(pd.DataFrame({
                "dataset": name, "scheme": sch, "deploy": dep, "sensor": d.unobs, "base": base, "variant": var,
                "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": d.q0[base], "kappa": kappa,
                "mu": mu.get(var, np.full(nt, np.nan)), "log_d1": d.phi_t[:, 0], "n_dom": d.n_dom, "flag": d.flag,
                "m": np.full(nt, np.nan),
            }))
        sec["variants"] += time.perf_counter() - t0
        # the quantiles in normalised-score units (the q_hat inside each w above)
        q_of = {"loo_global_sc": e12o.pooled_split_q(s), "loo_t_sc": e12o.pooled_split_q(s_cal / h_raw.h_u),
                "loo_d1_sc": e12o.pooled_split_q(s_cal / np.exp(d1s.mu_u)[:, None]),
                "loo_n_sc": e12o.pooled_split_q(s_cal / sig_u[:, None]),
                "loo_nt_sc": e12o.pooled_split_q(s_cal / (sig_u[:, None] * h_n.h_u))}
        row.update({
            f"n_loo_valid_{base}": int((~np.isnan(s)).any(axis=1).sum()),
            f"n_logq_{base}": d1s.n_fit,
            f"loo_d1_a_{base}": d1s.a, f"loo_d1_c_{base}": d1s.c,
            f"loo_n_b0_{base}": ns.b0, **{f"loo_n_b{j + 1}_{base}": float(ns.b[j]) for j in range(ns.b.size)},
            f"loo_n_beta_{base}": ns.beta, f"loo_n_beta_raw_{base}": ns.beta_raw,
            f"n_beta_units_{base}": ns.n_beta, f"loo_n_xi_sd_{base}": float(np.nanstd(ns.xi_u)),
            **{f"q_{v}_{base}": q_of[v] for v in OUTPUT_VARIANTS},
            f"n_gbm_loo_{base}": h_raw.n_samples, f"n_gbm_loo_valid_{base}": h_raw.n_valid,
            f"gbm_loo_iter_{base}": h_raw.n_iter, f"h_floor_loo_{base}": h_raw.floor,
            f"n_gbm_loo_n_{base}": h_n.n_samples, f"n_gbm_loo_n_valid_{base}": h_n.n_valid,
            f"gbm_loo_n_iter_{base}": h_n.n_iter, f"h_floor_loo_n_{base}": h_n.floor,
        })
        if base == BASES[0]:  # the standardisation does not depend on the base
            row.update({**{f"loo_z_mean{j + 1}": float(v) for j, v in enumerate(ns.z_mean)},
                        **{f"loo_z_sd{j + 1}": float(v) for j, v in enumerate(ns.z_sd)}})
    sec["total"] = time.perf_counter() - t_all
    row.update({"load1": load1, **{f"sec_{k}": v for k, v in sec.items()}})
    logger.info("%s %s #%d |T|=%d |O|=%d | %.1fs (prepare %.1f, loo res %.1f, loo feat %.1f, gbm t %.1f, gbm nt %.1f)",
                name, sch, dep, nt, d.obs.size, sec["total"], sec["prepare"], sec["loo_res"], sec["loo_feat"],
                sec["gbm_t"], sec["gbm_nt"])
    return pd.concat(frames, ignore_index=True)[list(e11.TARGET_COLUMNS)], row


# ----------------------------------------------------------------------------- run


def _snapshot(args: argparse.Namespace, cfg: ec.E7Config) -> dict[str, object]:
    """config.json: design, readings, seeds, settings, splits and code sha256, command, environment."""
    command = " ".join(f"{k}={os.environ.get(k)}" for k in e11.ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    env = e10._environment(args.data_dir, args.datasets)
    env["code_sha256"] = {f: e10._sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()}
    env["thread_pools"] = e11._thread_info()
    split_files = sorted(p for name in args.datasets for p in Path(args.splits_dir).glob(f"splits_{name}_*.npz"))
    return {
        "config": dataclasses.asdict(cfg),
        "e15": {"design": "plan/E13_design.md section 16", "alpha": ALPHA, "bases": list(BASES), "score": "abs",
                "output_variants": list(OUTPUT_VARIANTS), "new_variants": list(NEW_VARIANTS),
                "check_variants": list(CHECK_VARIANTS), "quantile": "e12_ours.pooled_split_q",
                "gbm": e11.GBM_PARAMS, "gbm_max_samples": e11.GBM_MAX_SAMPLES, "n_folds": e11.N_FOLDS,
                "floor_q": e11.FLOOR_Q, "idw_k": e10.K_IDW, "idw_eps_km": e10.IDW_EPS_KM,
                "seeds": [f"stable_seed('{SEED_TAG}', dataset, scheme, deploy, base) for both time factors",
                          "e7_assumptions.half_columns (stable_seed('e7-assump-half', ...)) for H_fit / H_cal"],
                "readings": READINGS, "splits_dir": str(args.splits_dir),
                "splits_sha256": {p.name: e10._sha256(p) for p in split_files}},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": command, "environment": env,
    }


def _run(args: argparse.Namespace) -> None:
    """Body of the run subcommand (the loop of e12_ours._run)."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    targets: list[pd.DataFrame] = []
    deploys: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        targets, deploys, failures, done = e10._resume_state(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(_snapshot(args, cfg), indent=2, default=str))
    logger.info("E15 -> %s; datasets %s; schemes %s; deployments %d..%s", args.out_dir, args.datasets, args.schemes,
                args.deploy_start, "plan" if args.deploy_end is None else args.deploy_end - 1)
    last_write = time.monotonic()
    for name in args.datasets:
        ds = e10.load_dataset(args.data_dir, name, cfg)
        end = e11.PLAN_DEPLOYS[name] if args.deploy_end is None else args.deploy_end
        for scheme in args.schemes:
            for i in range(args.deploy_start, end):
                if (name, scheme, i) in done:
                    continue
                try:
                    t_rows, d_row = run_one(ds, scheme, i, cfg)
                except e11.FAILURES as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "error": repr(exc)})
                    continue
                targets.append(t_rows)
                deploys.append(d_row)
                done.add((name, scheme, i))
                if time.monotonic() - last_write >= e11.WRITE_EVERY_SEC:
                    e10.write_outputs(args.out_dir, targets, deploys, failures)
                    last_write = time.monotonic()
            failures = [f for f in failures if (str(f["dataset"]), str(f["scheme"]), int(f["deploy"])) not in done]
            e10.write_outputs(args.out_dir, targets, deploys, failures)
            last_write = time.monotonic()
        del ds
    logger.info("done: %d deployments, %d failures -> %s", len(done), len(failures), args.out_dir)


def _cmd_run(args: argparse.Namespace) -> int:
    """The run subcommand: install the frozen splits, every native thread pool limited to 1 thread."""
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    restore = es.install(args.splits_dir)
    try:
        with threadpool_limits(limits=1):
            _run(args)
    finally:
        restore()
    return 0


# ----------------------------------------------------------------------------- compare


def _read_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def compare_dirs(new: Path, old: Path, variants: Sequence[str] = CHECK_VARIANTS) -> dict[str, dict[str, object]]:
    """Compare two output directories as written (text): the rows of the given variants in targets.csv and the
    shared non-timing columns of deploy.csv, restricted to the deployments of new.

    Returns:
        {file: rows_new, rows_old, rows_diff (-1 if the keys differ), cells_diff, cols_compared, cols_diff}.
    """
    out: dict[str, dict[str, object]] = {}
    for fname, key in (("targets.csv", TARGET_KEY), ("deploy.csv", DEPLOY_KEY)):
        a, b = _read_text(new / fname), _read_text(old / fname)
        if fname == "targets.csv":
            a, b = a[a["variant"].isin(variants)], b[b["variant"].isin(variants)]
        deps = set(map(tuple, a[DEPLOY_KEY].to_numpy().tolist()))
        b = b[[tuple(r) in deps for r in b[DEPLOY_KEY].to_numpy().tolist()]]
        cols = [c for c in a.columns if c in set(b.columns) and not c.startswith(TIMING_PREFIX)]
        res: dict[str, object] = {"rows_new": len(a), "rows_old": len(b), "cols_compared": len(cols),
                                  "rows_diff": 0, "cells_diff": 0, "cols_diff": {}}
        a = a.sort_values(key).reset_index(drop=True)[cols]
        b = b.sort_values(key).reset_index(drop=True)[cols]
        if len(a) != len(b) or not a[key].equals(b[key]):
            res["rows_diff"] = -1
        else:
            ne = a.to_numpy() != b.to_numpy()
            res["rows_diff"] = int(ne.any(axis=1).sum())
            res["cells_diff"] = int(ne.sum())
            res["cols_diff"] = {c: int(n) for c, n in zip(cols, ne.sum(axis=0), strict=True) if n}
        out[fname] = res
    return out


def _cmd_compare(args: argparse.Namespace) -> int:
    res = compare_dirs(args.new, args.old, args.variants)
    lines = [f"new {args.new}", f"old {args.old}", f"variants {list(args.variants)}"]
    for fname, r in res.items():
        lines.append(f"{fname}: rows new {r['rows_new']}, rows old {r['rows_old']}, columns compared "
                     f"{r['cols_compared']}, differing rows {r['rows_diff']}, differing cells {r['cells_diff']}"
                     + (f", differing columns {r['cols_diff']}" if r["cols_diff"] else ""))
    same = all(r["rows_diff"] == 0 and int(r["rows_new"]) > 0 for r in res.values())  # type: ignore[call-overload]
    lines.append("IDENTICAL" if same else "DIFFERENT")
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if args.out is not None:
        with args.out.open("a") as fh:
            fh.write(text)
    return 0 if same else 1


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="the leave-one-out location-scale variants on the frozen splits")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--splits-dir", type=Path, required=True, help="directory of e12_splits.py dump files")
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", required=True, choices=list(e11.DATASETS))
    run.add_argument("--schemes", nargs="+", default=list(e11.SCHEMES), choices=list(e11.SCHEMES))
    run.add_argument("--deploy-start", type=int, default=0)
    run.add_argument("--deploy-end", type=int, default=None,
                     help="exclusive; default the design's count of each dataset (PLAN_DEPLOYS)")
    run.add_argument("--resume", action="store_true",
                     help="allow an existing --out-dir and skip the deployments already in its deploy.csv")
    run.set_defaults(func=_cmd_run)
    cmp = sub.add_parser("compare", help="compare the shared variants and columns of two output directories")
    cmp.add_argument("--new", type=Path, required=True)
    cmp.add_argument("--old", type=Path, required=True)
    cmp.add_argument("--variants", nargs="+", default=list(CHECK_VARIANTS))
    cmp.add_argument("--out", type=Path, default=None)
    cmp.set_defaults(func=_cmd_compare)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the subcommand.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status (compare: 0 identical, 1 different).
    """
    args = _parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
