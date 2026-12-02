"""E12 ours + ablation: the 14 frozen E11 variants and 9 ablation variants on the frozen splits (plan/E12_design.md 2.3).

Every deployment is computed by e11_dev.run_deployment(ds, scheme, i, cfg, keep_prepared=True) with the E11 settings
(E7Config with k_u = e11_dev.K_U) after e12_splits.install(--splits-dir), so the deployments and the pools Gamma are
read from the frozen files; its 14 variants are written unchanged. From the returned prep and extra the module adds
(abs scores; bases KRG and LR; H_fit / H_cal, features, GBM settings, 5 sensor folds, 1% floor and the evaluation
exactly as t_gbm, e11_dev.py:756-816):

* gam_t_global: pool Gamma; time factor h_raw = the quantile-0.9 GBM of the raw scores s (not divided by
  exp(mu)) trained on H_fit (folds of t_gbm, extra[base]["unit_fold"]; seed stable_seed("e12-gbm-raw", dataset,
  scheme, deployment, base)); q = global conformal quantile of s / h_raw over all pseudo-units on H_cal;
  w = q h_raw(x_{v,t}).
* gam_t_match: the same models; q_v over the matched units prep.m_idx; w = q_v h_raw(x_{v,t}).
* gam_nt_global: the normalisation of t_gbm (s / (exp(mu^s_u) h)); global q; w = q exp(mu^s_v) h(x_{v,t}).
* loo_global: the leave-one-out pool (one mask {o} per sensor o of O, scores by e7_common.unit_residuals on all
  calibration times); w = global q of those scores (constant).
* loo_t: leave-one-out pool; time factor h_loo = the same GBM on the raw leave-one-out scores of H_fit (5 folds by
  sensor, seed stable_seed("e12-gbm-loo", ...)); q = global quantile of s / h_loo on H_cal; w = q h_loo(x_{v,t}).

"Global" is eo.ours_m_batch(scores, [all unit rows], ALPHA), the function of gamma_global, so global and matched
differ only in the index set. The target features are extra["x_t"] (context O) for every variant.

Two more rows, loo_global_sc and loo_t_sc, are loo_global and loo_t with SCP-b's quantile (split_conformal_q of
the pooled valid pairs, pooled_split_q) in place of global_q; loo_global_sc is SCP-b itself (same scores as pool b
of e7_common.scp_pools, up to float32). They are kept until the choice between the two quantiles is made.

Two more, g_sc and t_gbm_sc, are g and t_gbm (same matched units prep.m_idx, same scores: the raw scores of every
calibration time for g, the normalised H_cal scores s / (exp(mu^s_u) h) for t_gbm) with pooled_split_q over the
matched units' valid pairs (matched_split_q) in place of ours_m_batch, i.e. without unit weights and the atom at
+inf (plan/E12_design.md 8.2): w = q_v for g_sc, w = q_v exp(mu^s_v) h(x_{v,t}) for t_gbm_sc.

Outputs (in --out-dir, written as e11_dev.py): targets.csv (TARGET_COLUMNS of e11_dev, 14 + 9 variants; mu is
mu^s for gam_nt_global and t_gbm_sc and NaN for the other new variants, m NaN), deploy.csv (the E11 row plus, per
base, the GBM sizes, iterations and floors of the two new models, the global quantiles, the leave-one-out unit counts and
sec_e12_* stage seconds), config.json, failures.csv. --no-ablation writes only the 14 E11 variants (reconciliation).
--check-scp-b also builds the cheap group's pool b (e7_common.scp_pools) and writes its SCP-b half-width and the
comparison with the leave-one-out scores into deploy.csv (scpb_* columns).

Run (from the project root; one process, every thread pool limited to 1 thread):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/e12_ours.py run --data-dir data --splits-dir splits/cloud_c9i_20261111 \
    --out-dir runs/e12_ours/aqi36_cluster_30_80 --log-file logs/e12_ours_aqi36_cluster_30_80.log \
    --datasets aqi36 --schemes cluster --deploy-start 30 --deploy-end 80 > logs/e12_ours_aqi36.out 2>&1 &
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import shlex
import sys
import time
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
import e12_splits as es
from uk_core import split_conformal_q
from uk_gate1 import Dataset, stable_seed

__all__ = [
    "ABLATION_VARIANTS",
    "Ablation",
    "ScaleFit",
    "ablation",
    "fit_scale",
    "global_q",
    "loo_masks",
    "main",
    "matched_split_q",
    "pooled_split_q",
    "scaled_halfwidths",
    "scp_b_check",
]

logger = logging.getLogger(__name__)

ALPHA = e11.ALPHA
BASES = e11.BASES
ABLATION_VARIANTS = ("gam_t_global", "gam_t_match", "gam_nt_global", "loo_global", "loo_t")
# Same leave-one-out pool and scale with the SCP-b quantile (pooled pairs, split_conformal_q) instead of the
# unit-weighted ours_m quantile; kept beside the two specified rows until the choice is made (see pooled_split_q).
SC_VARIANTS = ("loo_global_sc", "loo_t_sc")
# g and t_gbm with the same matched units and scores, but every valid pair of the matched units pooled with equal
# weight and no atom (matched_split_q): separates the unit weights + atom (level ~0.909 at k_u = 100) from matching
# (plan/E12_design.md 8.2).
MATCH_SC_VARIANTS = ("g_sc", "t_gbm_sc")
OUTPUT_VARIANTS = (*ABLATION_VARIANTS, *SC_VARIANTS, *MATCH_SC_VARIANTS)
E12_STAGES = ("loo_res", "loo_feat", "gbm_raw", "gbm_loo", "variants", "total")
CODE_FILES = ("e12_ours.py", "e12_splits.py", *e11.CODE_FILES)
NAN = float("nan")


# ----------------------------------------------------------------------------- building blocks


def loo_masks(obs: np.ndarray) -> ec.GammaMasks:
    """The leave-one-out pool as GammaMasks: one mask {o} per observed sensor o (as uk_e7.cpmda_plan builds masks).

    Args:
        obs: Observed sensors O (sorted).

    Returns:
        GammaMasks with |O| single-sensor masks in the order of O; pseudo-unit u is sensor obs[u].
    """
    obs = np.asarray(obs, dtype=int)
    n_o = obs.size
    return ec.GammaMasks(masks=tuple(np.array([o], dtype=int) for o in obs), types=np.zeros(n_o, dtype=int),
                         within=np.arange(n_o, dtype=int), fracs=np.full(n_o, 1.0 / max(n_o, 1)),
                         n_clusters=np.full(n_o, -1, dtype=int))


def global_q(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Global conformal quantile of a pool: eo.ours_m_batch over all rows (the computation of gamma_global).

    Args:
        scores: (n_units, n_times) scores, NaN invalid.
        alpha: Miscoverage level.

    Returns:
        The half-width in score units (inf if the pool cannot reach 1 - alpha).
    """
    return float(eo.ours_m_batch(scores, np.arange(scores.shape[0])[None, :], alpha)[0])


def pooled_split_q(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """SCP-b's quantile: split_conformal_q of all valid (unit, time) scores pooled with equal weight.

    Unlike global_q (one weight per unit plus an atom at +inf, Theorem 2.1(a)), every pair counts once and the
    rank is ceil((n + 1)(1 - alpha)) over the n valid pairs; with |O| = 29 units the atom alone moves global_q to
    about the 0.931 quantile.

    Args:
        scores: (n_units, n_times) scores, NaN invalid.
        alpha: Miscoverage level.

    Returns:
        The half-width in score units (inf if n is too small).
    """
    a = np.asarray(scores, dtype=np.float64)
    return split_conformal_q(a[~np.isnan(a)], alpha)


def matched_split_q(scores: np.ndarray, idx: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """pooled_split_q of every target's matched units: the quantile of g_sc and t_gbm_sc.

    The unit set is that of eo.ours_m_batch(scores, idx, alpha): -1 entries of idx (padding when fewer than k_u
    units are matched) are dropped (e7_ours.py:515), and units without a valid score add no pair, as they are left
    out of K in ours_m.

    Args:
        scores: (n_units, n_times) scores, NaN invalid.
        idx: (n_t, k) rows of scores matched to each target, -1 ignored.
        alpha: Miscoverage level.

    Returns:
        (n_t,) quantiles in score units (inf where the matched pairs are too few).
    """
    out = np.empty(idx.shape[0])
    for v in range(idx.shape[0]):
        out[v] = pooled_split_q(scores[idx[v][idx[v] >= 0]], alpha)
    return out


def scaled_halfwidths(scores_cal: np.ndarray, scale_u: np.ndarray | None, idx: np.ndarray | None,
                      pre_t: np.ndarray, scale_t: np.ndarray | None, alpha: float = ALPHA, *,
                      pooled: bool = False) -> np.ndarray:
    """Half-widths w[t, v] = (q_v pre_v) scale_t[t, v] with q_v the conformal quantile of scores_cal / scale_u.

    The multiplication order is that of t_gbm (e11_dev.py:796), so idx = prep.m_idx, pre_t = exp(mu^s_t) and the
    scales of t_gbm reproduce its half-widths bit for bit. With pooled, q_v is pooled_split_q of the (matched)
    units' valid pairs (matched_split_q) instead of the unit-weighted ours_m_batch: g_sc and t_gbm_sc.

    Args:
        scores_cal: (n_units, n_times) float64 calibration scores, NaN invalid.
        scale_u: (n_units, n_times) scale of every unit and time (None: 1).
        idx: (n_t, k) matched rows per target, -1 ignored (None: global, all rows for every target).
        pre_t: (n_t,) location factor of the targets (ones when there is none).
        scale_t: (n_test, n_t) time factor of the targets (None: constant half-widths, (n_t,) returned).
        alpha: Miscoverage level.
        pooled: Use the pooled split-conformal quantile (no unit weights, no atom at +inf).

    Returns:
        (n_test, n_t) half-widths, or (n_t,) without scale_t.
    """
    norm = scores_cal if scale_u is None else scores_cal / scale_u
    pre_t = np.asarray(pre_t, dtype=np.float64)
    if pooled:
        q = np.full(pre_t.size, pooled_split_q(norm, alpha)) if idx is None else matched_split_q(norm, idx, alpha)
    else:
        q = np.full(pre_t.size, global_q(norm, alpha)) if idx is None else eo.ours_m_batch(norm, idx, alpha)
    w = q * pre_t
    return w if scale_t is None else w[None, :] * scale_t


@dataclass(frozen=True)
class ScaleFit:
    """A cross-fitted quantile-0.9 GBM scale, as t_gbm's (e11_dev.py:756-767).

    Attributes:
        h_u: (n_units, |H_cal|) floored unit scales on H_cal.
        h_t: (n_test, n_t) floored target scales on the test times.
        floor: The 1% quantile floor.
        n_iter: Mean boosting iterations of the fold models.
        n_samples: Training pairs.
        n_valid: Valid (unit, H_fit time) pairs before subsampling.
    """

    h_u: np.ndarray
    h_t: np.ndarray
    floor: float
    n_iter: float
    n_samples: int
    n_valid: int


def fit_scale(target: np.ndarray, feats: tuple[np.ndarray, np.ndarray, np.ndarray], log_d1: np.ndarray, c: float,
              unit_fold: np.ndarray, h_fit: np.ndarray, h_cal: np.ndarray, x_t: np.ndarray, seed: int,
              rng: np.random.Generator) -> ScaleFit:
    """Fit the time factor on the given unit targets exactly as t_gbm does (e11_dev.py:760-767).

    Args:
        target: (n_units, n_cal) training target of every unit and calibration time (t_gbm: s / exp(mu^s_u)),
            NaN invalid; only the H_fit columns are used.
        feats: (L, S, V) of the units, each (n_units, n_cal) float32.
        log_d1: (n_units,) log d1 of the units.
        c: Feature offset (KeptScores.eps).
        unit_fold: (n_units,) sensor fold of every unit (-1: no fold).
        h_fit: Calibration columns of H_fit.
        h_cal: Calibration columns of H_cal.
        x_t: (n_t, n_test, 4) target features.
        seed: random_state of the fold models.
        rng: Generator for the subsample (already advanced past the fold draw, as in t_gbm).

    Returns:
        ScaleFit.

    Raises:
        ValueError: If a fold has no training rows.
        RuntimeError: If the floor is not positive.
    """
    s_fit = np.asarray(target[:, h_fit], dtype=np.float64)
    rows_u, cols_f = np.nonzero(np.isfinite(s_fit))
    pick = np.sort(rng.choice(rows_u.size, size=min(e11.GBM_MAX_SAMPLES, rows_u.size), replace=False))
    tr_u, tr_t = rows_u[pick], h_fit[cols_f[pick]]
    x_tr = e11.feature_matrix(feats[0][tr_u, tr_t], feats[1][tr_u, tr_t], feats[2][tr_u, tr_t], log_d1[tr_u], c)
    models = e11.fit_fold_models(x_tr, s_fit[rows_u[pick], cols_f[pick]], unit_fold[tr_u], e11.N_FOLDS, seed)
    h_u, h_t, floor = e11._floored(models, feats, h_cal, log_d1, c, unit_fold, x_t)
    return ScaleFit(h_u=h_u, h_t=h_t, floor=floor, n_iter=float(np.mean([m.n_iter_ for m in models])),
                    n_samples=int(pick.size), n_valid=int(rows_u.size))


# ----------------------------------------------------------------------------- the five ablation variants


@dataclass(frozen=True)
class Ablation:
    """The ablation of one deployment.

    Attributes:
        targets: targets.csv rows of the 9 new variants (OUTPUT_VARIANTS, both bases).
        deploy: deploy.csv columns to add to the E11 row.
        loo_scores: {base: (|O|, n_cal) float32 leave-one-out abs scores} (for the checks).
        loo_sensor: (|O|,) own sensor of every leave-one-out unit.
        w: {base: {variant: half-widths}} (for the checks).
    """

    targets: pd.DataFrame
    deploy: dict[str, object]
    loo_scores: dict[str, np.ndarray]
    loo_sensor: np.ndarray
    w: dict[str, dict[str, np.ndarray]]


def ablation(ds: Dataset, out: e11.E11Output, cfg: ec.E7Config) -> Ablation:
    """The 9 ablation variants (OUTPUT_VARIANTS) of one deployment from the output of e11_dev.run_deployment(keep_prepared=True).

    Args:
        ds: Dataset.
        out: E11Output with prep and extra.
        cfg: The E11 settings (as given to run_deployment).

    Returns:
        Ablation.

    Raises:
        RuntimeError: If out has no prepared deployment, or a scale floor is not positive.
        TypeError: If extra[base] is not a dict.
        ValueError: If a GBM fold has no training rows.
    """
    prep, extra = out.prep, out.extra
    if prep is None or extra is None or prep.kept is None or prep.debug is None:
        raise RuntimeError("ablation needs run_deployment(..., keep_prepared=True) with kept scores")
    t_all = time.perf_counter()
    sec = dict.fromkeys(E12_STAGES, 0.0)
    kept, dbg = prep.kept, prep.debug
    name, sch, dep = prep.key
    c = float(kept.eps)
    h_fit, h_cal = np.asarray(extra["h_fit"]), np.asarray(extra["h_cal"])
    x_t = np.asarray(extra["x_t"])
    feats_u = extra["feats_u"]
    log_d1_u = prep.phi_u[:, 0]
    nt = prep.unobs.size
    n_sens = ds.dist.shape[0]
    tag = ea.alpha_tag(ALPHA)

    t0 = time.perf_counter()
    gm = loo_masks(prep.obs)
    ur = ec.unit_residuals(ds, prep.obs, gm, np.arange(len(gm)), kept.ts_cal, cfg, kept.beta, kept.cov, eps=kept.eps)
    sec["loo_res"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    units_loo = ec.pseudo_units(ds, prep.obs, gm, cfg)
    log_d1_loo = units_loo.phi_sph[:, 0]
    nb_loo = e11.unit_neighbours(ds.dist, prep.obs, gm.masks)
    feats_loo = e11._features_by_chunk(ds, kept.ts_cal, nb_loo)
    sec["loo_feat"] = time.perf_counter() - t0

    row: dict[str, object] = {"n_loo_units": len(gm)}
    frames: list[pd.DataFrame] = []
    loo_scores: dict[str, np.ndarray] = {}
    w_all: dict[str, dict[str, np.ndarray]] = {}
    for base in BASES:
        ex = extra[base]
        if not isinstance(ex, dict):
            raise TypeError(f"extra[{base!r}] is not the dict of run_deployment")
        s = kept.scores[base]
        t0 = time.perf_counter()
        seed_raw = stable_seed("e12-gbm-raw", name, sch, dep, base)
        raw = fit_scale(s, feats_u, log_d1_u, c, ex["unit_fold"], h_fit, h_cal, x_t, seed_raw,
                        np.random.default_rng(seed_raw))
        sec["gbm_raw"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        s_loo = ur.scores(base, "abs")
        loo_scores[base] = s_loo
        seed_loo = stable_seed("e12-gbm-loo", name, sch, dep, base)
        rng = np.random.default_rng(seed_loo)
        fold_loo = e11.sensor_folds(prep.obs, n_sens, e11.N_FOLDS, rng)[units_loo.sensor]
        loo = fit_scale(s_loo, feats_loo, log_d1_loo, c, fold_loo, h_fit, h_cal, x_t, seed_loo, rng)
        sec["gbm_loo"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        s_half = s[:, h_cal].astype(np.float64)
        es_u, es_t = np.exp(ex["mus_u"]), np.exp(ex["mus_t"])
        ones = np.ones(nt)
        w = {
            "gam_t_global": scaled_halfwidths(s_half, raw.h_u, None, ones, raw.h_t),
            "gam_t_match": scaled_halfwidths(s_half, raw.h_u, prep.m_idx, ones, raw.h_t),
            "gam_nt_global": scaled_halfwidths(s_half, es_u[:, None] * ex["hg_u"], None, es_t, ex["hg_t"]),
            "loo_global": np.full(nt, global_q(s_loo)),
            "loo_t": scaled_halfwidths(s_loo[:, h_cal].astype(np.float64), loo.h_u, None, ones, loo.h_t),
            "loo_global_sc": np.full(nt, pooled_split_q(s_loo)),
            "loo_t_sc": pooled_split_q(s_loo[:, h_cal].astype(np.float64) / loo.h_u) * loo.h_t,
            # the scores, units and multiplication order of g and t_gbm (e11_dev.py:784, 790, 796)
            "g_sc": scaled_halfwidths(s.astype(np.float64), None, prep.m_idx, ones, None, pooled=True),
            "t_gbm_sc": scaled_halfwidths(s_half, es_u[:, None] * ex["hg_u"], prep.m_idx, es_t, ex["hg_t"],
                                          pooled=True),
        }
        w_all[base] = w
        q0 = prep.q_targets[(base, tag)]
        for var in OUTPUT_VARIANTS:
            cov, width, isc, n_pairs, kappa = e11.evaluate(dbg.abs_err[base], dbg.keep, w[var], ALPHA)
            frames.append(pd.DataFrame({
                "dataset": name, "scheme": sch, "deploy": dep, "sensor": prep.unobs, "base": base, "variant": var,
                "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": q0, "kappa": kappa,
                "mu": ex["mus_t"] if var in ("gam_nt_global", "t_gbm_sc") else np.full(nt, np.nan),
                "log_d1": prep.phi_t[:, 0], "n_dom": prep.n_dom, "flag": prep.flag, "m": np.full(nt, np.nan),
            }))
        sec["variants"] += time.perf_counter() - t0
        row.update({
            f"n_loo_valid_{base}": int((~np.isnan(s_loo)).any(axis=1).sum()),
            f"n_gbm_raw_{base}": raw.n_samples, f"n_gbm_raw_valid_{base}": raw.n_valid,
            f"gbm_raw_iter_{base}": raw.n_iter, f"h_floor_raw_{base}": raw.floor,
            f"n_gbm_loo_{base}": loo.n_samples, f"n_gbm_loo_valid_{base}": loo.n_valid,
            f"gbm_loo_iter_{base}": loo.n_iter, f"h_floor_loo_{base}": loo.floor,
            f"q_loo_global_{base}": float(w["loo_global"][0]) if nt else NAN,
            f"q_loo_global_sc_{base}": float(w["loo_global_sc"][0]) if nt else NAN,
            f"q_gamma_global_{base}": float(np.asarray(ex["w"]["gamma_global"])[0]) if nt else NAN,
        })
    sec["total"] = time.perf_counter() - t_all
    row.update({f"sec_e12_{k}": v for k, v in sec.items()})
    targets = pd.concat(frames, ignore_index=True)[list(e11.TARGET_COLUMNS)]
    logger.info("%s %s #%d ablation |O|=%d | %.1fs (loo res %.1f, loo feat %.1f, gbm raw %.1f, gbm loo %.1f)",
                name, sch, dep, prep.obs.size, sec["total"], sec["loo_res"], sec["loo_feat"], sec["gbm_raw"],
                sec["gbm_loo"])
    return Ablation(targets=targets, deploy=row, loo_scores=loo_scores, loo_sensor=units_loo.sensor, w=w_all)


def scp_b_check(ds: Dataset, prep: ea.Prepared, cfg: ec.E7Config, loo_scores: dict[str, np.ndarray]
                ) -> dict[str, object]:
    """Compare the leave-one-out scores with the cheap group's pool b and its SCP-b half-width.

    Pool b is e7_common.scp_pools(..., names=("b",)) on the same O, calibration times, beta, covariance and eps
    (uk_e7.py:505, 583-585); SCP-b = split_conformal_q of its flattened abs scores.

    Args:
        ds: Dataset.
        prep: The prepared deployment (kept arrays).
        cfg: The E11 settings.
        loo_scores: {base: (|O|, n_cal) leave-one-out scores} from ablation.

    Returns:
        Per base: scpb_q (SCP-b), scpb_q_loo_split (split_conformal_q of the valid leave-one-out scores, the
        SCP-b formula on our scores), scpb_q_loo_global (global_q of our scores, = loo_global), scpb_n_pool,
        scpb_n_loo (valid pairs), scpb_valid_mismatch (pairs valid in one and not the other), scpb_max_abs
        (largest |difference| on the pairs valid in both), scpb_max_rel.

    Raises:
        RuntimeError: If prep holds no kept arrays.
    """
    kept = prep.kept
    if kept is None:
        raise RuntimeError("scp_b_check needs kept arrays")
    pool = ec.scp_pools(ds, prep.obs, prep.unobs, kept.ts_cal, cfg, kept.beta, kept.cov, prep.key, eps=kept.eps,
                        names=("b",))["b"]
    pos_o = np.full(ds.dist.shape[0], -1, dtype=int)
    pos_o[prep.obs] = np.arange(prep.obs.size)
    pos_t = {int(t): j for j, t in enumerate(kept.ts_cal)}
    rows = pos_o[pool.loc]
    cols = np.array([pos_t[int(t)] for t in pool.t], dtype=int)
    out: dict[str, object] = {}
    for base, s_loo in loo_scores.items():
        sp = pool.scores(base, "abs")
        mat = np.full(s_loo.shape, np.nan)
        mat[rows, cols] = sp
        ok_pool, ok_loo = ~np.isnan(mat), ~np.isnan(s_loo)
        both = ok_pool & ok_loo
        diff = np.abs(mat[both] - s_loo[both].astype(np.float64))
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = diff / np.abs(mat[both])
        out.update({
            f"scpb_q_{base}": split_conformal_q(sp, ALPHA),
            f"scpb_q_loo_split_{base}": split_conformal_q(s_loo[ok_loo].astype(np.float64), ALPHA),
            f"scpb_q_loo_global_{base}": global_q(s_loo),
            f"scpb_n_pool_{base}": int(sp.size), f"scpb_n_loo_{base}": int(ok_loo.sum()),
            f"scpb_valid_mismatch_{base}": int((ok_pool ^ ok_loo).sum()),
            f"scpb_max_abs_{base}": float(diff.max()) if diff.size else NAN,
            f"scpb_max_rel_{base}": float(np.nanmax(rel[np.isfinite(rel)])) if np.isfinite(rel).any() else NAN,
        })
    return out


# ----------------------------------------------------------------------------- run


def run_one(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, *, with_ablation: bool = True,
            check_scp_b: bool = False) -> tuple[pd.DataFrame, dict[str, object]]:
    """One deployment: the 14 E11 rows (unchanged) and, with_ablation, the 9 ablation variants.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: The E11 settings.
        with_ablation: Add the 9 ablation variants (OUTPUT_VARIANTS).
        check_scp_b: Add the scpb_* columns (scp_b_check; needs with_ablation).

    Returns:
        (targets rows, deploy row).
    """
    out = e11.run_deployment(ds, scheme, i, cfg, keep_prepared=True)
    row = dict(out.deploy)
    if not with_ablation:
        return out.targets, row
    ab = ablation(ds, out, cfg)
    row.update(ab.deploy)
    if check_scp_b and out.prep is not None:
        t0 = time.perf_counter()
        row.update(scp_b_check(ds, out.prep, cfg, ab.loo_scores))
        row["sec_e12_scpb_check"] = time.perf_counter() - t0
    return pd.concat([out.targets, ab.targets], ignore_index=True), row


def _sha_files(paths: list[Path]) -> dict[str, str]:
    return {p.name: e10._sha256(p) for p in paths if p.exists()}


def _cmd_run(args: argparse.Namespace) -> None:
    """The run subcommand: install the frozen splits, then every native thread pool limited to 1 thread."""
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


def _run(args: argparse.Namespace) -> None:
    """Body of the run subcommand (e11_dev._run with run_one in place of run_deployment)."""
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
    env["thread_pools"] = e11._thread_info()
    split_files = sorted(p for name in args.datasets for p in Path(args.splits_dir).glob(f"splits_{name}_*.npz"))
    snapshot = {
        "config": dataclasses.asdict(cfg),
        "e12": {"design": "plan/E12_design.md 2.3", "alpha": ALPHA, "bases": list(BASES), "score": "abs",
                "k_u": e11.K_U, "gbm": e11.GBM_PARAMS, "gbm_max_samples": e11.GBM_MAX_SAMPLES,
                "n_folds": e11.N_FOLDS, "floor_q": e11.FLOOR_Q, "e11_variants": list(e11.VARIANTS),
                "ablation": not args.no_ablation, "ablation_variants": list(ABLATION_VARIANTS),
                "output_variants": list(OUTPUT_VARIANTS),
                "check_scp_b": args.check_scp_b, "splits_dir": str(args.splits_dir),
                "splits_sha256": _sha_files(split_files),
                "new_seeds": ["stable_seed('e12-gbm-raw', dataset, scheme, deploy, base)",
                              "stable_seed('e12-gbm-loo', dataset, scheme, deploy, base)"]},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": command, "environment": env,
    }
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(snapshot, indent=2, default=str))
    logger.info("E12 ours -> %s; datasets %s; schemes %s; deployments %d..%s; ablation %s; thread pools %s",
                args.out_dir, args.datasets, args.schemes, args.deploy_start,
                "plan" if args.deploy_end is None else args.deploy_end - 1, not args.no_ablation,
                env["thread_pools"])
    last_write = time.monotonic()
    for name in args.datasets:
        ds = e10.load_dataset(args.data_dir, name, cfg)
        end = e11.PLAN_DEPLOYS[name] if args.deploy_end is None else args.deploy_end
        for scheme in args.schemes:
            for i in range(args.deploy_start, end):
                if (name, scheme, i) in done:
                    continue
                try:
                    t_rows, d_row = run_one(ds, scheme, i, cfg, with_ablation=not args.no_ablation,
                                            check_scp_b=args.check_scp_b)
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


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="the 14 E11 variants and the 9 ablation variants on the frozen splits")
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
    run.add_argument("--no-ablation", action="store_true", help="only the 14 E11 variants (reconciliation)")
    run.add_argument("--check-scp-b", action="store_true",
                     help="also build pool b and write the SCP-b comparison columns (scpb_*) into deploy.csv")
    run.set_defaults(func=_cmd_run)
    args = parser.parse_args(argv)
    if args.check_scp_b and args.no_ablation:
        parser.error("--check-scp-b needs the ablation")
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
