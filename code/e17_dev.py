"""E17 development stage: floors of the time scale of gam_t_global / gam_t_match (plan/E17_design.md sections 2, 2.1).

Thin driver that changes no existing file. Every deployment is prepared exactly as e12_ours.run_one does
(e11_dev.run_deployment(ds, scheme, i, cfg, keep_prepared=True) with the E11 settings after e12_splits.install of
--splits-dir; the pool Gamma is whatever that directory stores: the geometric pool of e12_splits / e13_admin, or the
administrative pool of code/e17_fampool.py). The time scale on the raw scores is e12_ours.fit_scale with the arguments
of e12_ours.ablation (seed stable_seed("e12-gbm-raw", dataset, scheme, deployment, base)); it returns h_u, h_t already
floored at the 1% quantile f_0.01 of the finite pseudo-unit predictions on H_cal (e11_dev._floored).

Folds of the scale (--fold-by): "sensor" (default; e12_ours' folds extra[base]["unit_fold"], one fold per sensor, as
before) or "mask": all pseudo-units of one mask of Gamma share a fold, so the scale used for a mask's scores is fitted
without that mask. The mask of each pseudo-unit is e7_common.unit_index(extra["masks"])[1] (canonical unit order, the
order of prep.unit_sensor, checked); mask k goes to fold position(k) mod e11_dev.N_FOLDS, position(k) its place in a
permutation of the masks drawn with stable_seed("e17-fold-mask", dataset, scheme, deployment) (the same folds for both
bases). e12_ours.fit_scale fits exactly e11_dev.N_FOLDS models, so the number of folds is not reduced: with fewer
masks than folds (some fold would hold no mask) mask_folds raises ValueError and the deployment goes to failures.csv
(the fam pools of 2023 have 11 (AURN), 39 (AQI-437) and 43 (AQS) masks against 5 folds); a fold whose complement has
no training rows raises in e11_dev.fit_fold_models as before. Only fit_scale (the gam_t_* rows) uses these folds;
gam_nt_global keeps run_deployment's sensor folds.

Floors. For phi in PHIS = (0.01, 0.25, 0.50, 0.75) f_phi = the phi quantile (numpy linear) of the finite pseudo-unit
predictions on H_cal. The half-width code is that of e12_ours (scaled_halfwidths, the scores s[:, H_cal], matched
units prep.m_idx, unit-weighted quantile with the atom at +inf). Tag XX = 01, 25, 50, 75.

* S family (both sides floored), every phi: gam_t_global_fXX: w = q(phi) max(h_t, f_phi), q(phi) = global conformal
  quantile of s / max(h_u, f_phi) over all pseudo-units; gam_t_match_fXX: q_v(phi) over the matched units of v.
* O family (target side only, section 2.1), phi in O_PHIS = (0.25, 0.50, 0.75): gam_t_global_oXX: w = q max(h_t,
  f_phi) with the q of f01 (scores and h_u untouched); gam_t_match_oXX likewise with q_v of f01. Every O half-width
  is >= the f01 half-width of the same target and time (checked, pointwise; RuntimeError otherwise), so coverage
  cannot fall.

f_0.01 is the floor fit_scale applied (ScaleFit.floor), so with --fold-by sensor the two f01 rows are e12_ours'
gam_t_global and gam_t_match bit for bit. For phi > 0.01 f_phi is taken on the floored array: max(x, f_0.01) only
changes values below f_0.01, which sit at the bottom of the sorted array, so the phi quantile is the same as on the
raw predictions as long as both interpolation points lie above them (floor_quantile checks this and raises otherwise).
Since f_phi >= f_0.01, max(max(x, f_0.01), f_phi) = max(x, f_phi).

Reference rows from the same preparation: loo_global_sc (SCP-b: pooled_split_q of the leave-one-out abs scores on all
calibration times, e12_ours.py:368), gam_nt_global (e12_ours.py:365, from extra[base]), and the two unscaled rows
gamma_global and g, which e12_ours writes unchanged from run_deployment (e11_dev.py:789-790: the global and the matched
unit-weighted quantile of the raw scores of Gamma); here they are the rows of run_deployment's targets, unchanged. On
the fam pool gamma_global is the conformal interval of "leave one whole unit out".

Mask-weighted rows (report only, GW_VARIANTS; appended after the reference rows, so the earlier rows of targets.csv
keep their order and values). The weights are those of group conformal prediction (HCP; Lee, Barber and Willett):
every mask of Gamma with at least one valid score gets total weight 1/(K + 1), shared equally by all its valid
(pseudo-unit, time) scores on H_cal, plus 1/(K + 1) at +inf (mask_weighted_q; K = such masks). e12_ours.global_q
instead weights every pseudo-unit (row) by 1/(N_u + 1). hcp_jk: w = the mask-weighted quantile of the raw scores
s[:, H_cal], a constant half-width (no scale). gam_t_global_f01_gw: w = q_gw max(h_t, f_0.01), q_gw the mask-weighted
quantile of s / max(h_u, f_0.01) (the scale of the f01 row; multiplication order of e12_ours.scaled_halfwidths).
deploy.csv adds q_hcp_jk_<base>, q_gam_t_global_f01_gw_<base> and n_masks_valid_<base> (K) at the end of each base.

Outputs (in --out-dir, written as e12_ours): targets.csv (e11_dev.TARGET_COLUMNS; the 20 variants of OUTPUT_VARIANTS on
both bases; mu = mu^s for gam_nt_global, NaN for the e17 rows, as run_deployment for gamma_global and g; m NaN),
deploy.csv (the E11 row of run_deployment plus fold_by, n_masks, n_pseudo_units and, per base, the GBM sizes,
h_floor_raw (= f_0.01), h_floor_fXX (the floors of both families), the share of floored unit and target values per
phi, the global quantiles q_gam_t_global_fXX, and sec_e17_* stage seconds), config.json (fold_by, the variant lists),
failures.csv. `compare --new --old` compares the f01 rows (renamed to gam_t_global, gam_t_match) and the four reference
rows with an e12_ours output directory as written (text), plus the shared non-timing columns of deploy.csv.

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e17_dev.py run --splits-dir splits/cloud_c9i_20261111 --data-dir data \
    --out-dir runs/_e17_try_$STAMP --log-file runs/_e17_try_$STAMP/run.log \
    --datasets aqi36 --schemes cluster --deploy-start 30 --deploy-end 31
    (administrative pool: --splits-dir splits/admin_fam_20261112 --fold-by mask --datasets aurn_pm25
    --schemes cluster --deploy-start 1000 --deploy-end 1001)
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
from uk_gate1 import Dataset, stable_seed

__all__ = ["CALIBRATIONS", "E11_REF_VARIANTS", "FOLD_BY", "GW_VARIANTS", "OUTPUT_VARIANTS", "O_PHIS", "O_VARIANTS",
           "PHIS", "REF_VARIANTS", "check_not_narrower", "compare_dirs", "floor_quantile", "main", "mask_folds",
           "mask_weighted_q", "o_variants", "phi_tag", "phi_variants", "raise_floor", "run_one"]

logger = logging.getLogger(__name__)

ALPHA = e11.ALPHA
BASES = e11.BASES
PHIS: tuple[float, ...] = (0.01, 0.25, 0.50, 0.75)  # plan/E17_design.md section 2; PHIS[0] == e11_dev.FLOOR_Q
O_PHIS: tuple[float, ...] = (0.25, 0.50, 0.75)  # section 2.1: target-side floors
CALIBRATIONS: tuple[str, ...] = ("global", "match")
# rows of run_deployment's targets written unchanged (e12_ours writes them the same way)
E11_REF_VARIANTS: tuple[str, ...] = ("gamma_global", "g")
REF_VARIANTS: tuple[str, ...] = ("loo_global_sc", "gam_nt_global", *E11_REF_VARIANTS)
# report-only rows with mask-weighted (HCP) quantiles, appended after the reference rows
GW_VARIANTS: tuple[str, ...] = ("hcp_jk", "gam_t_global_f01_gw")
FOLD_BY: tuple[str, ...] = ("sensor", "mask")
STAGES = ("loo_res", "gbm_raw", "variants", "total")
CODE_FILES = ("e17_dev.py", *e12o.CODE_FILES)
TARGET_KEY = ["dataset", "scheme", "deploy", "sensor", "base", "variant"]
DEPLOY_KEY = ["dataset", "scheme", "deploy"]
TIMING_PREFIX = ("sec_", "load1")
# f01 rows of this driver -> the e12_ours rows they must equal (acceptance, plan/E17_design.md section 2)
E12_NAMES = {"gam_t_global_f01": "gam_t_global", "gam_t_match_f01": "gam_t_match"}
NAN = float("nan")


def phi_tag(phi: float) -> str:
    """Two-digit tag of a floor quantile: 0.01 -> "01", 0.25 -> "25".

    Raises:
        ValueError: If phi is not a whole percentage in (0, 1).
    """
    pct = round(100 * phi)
    if not (0 < pct < 100) or not math.isclose(100 * phi, pct, abs_tol=1e-9):
        raise ValueError(f"floor quantile {phi} is not a whole percentage in (0, 1)")
    return f"{pct:02d}"


def phi_variants(phis: Sequence[float] = PHIS) -> tuple[str, ...]:
    """Variant names gam_t_<calibration>_f<XX>, ordered by phi, global before match."""
    return tuple(f"gam_t_{cal}_f{phi_tag(p)}" for p in phis for cal in CALIBRATIONS)


def o_variants(phis: Sequence[float] = O_PHIS) -> tuple[str, ...]:
    """Variant names gam_t_<calibration>_o<XX> of the target-side floors, ordered by phi, global before match."""
    return tuple(f"gam_t_{cal}_o{phi_tag(p)}" for p in phis for cal in CALIBRATIONS)


PHI_VARIANTS = phi_variants()
O_VARIANTS = o_variants()
OUTPUT_VARIANTS: tuple[str, ...] = (*PHI_VARIANTS, *O_VARIANTS, *REF_VARIANTS, *GW_VARIANTS)


def mask_folds(unit_mask: np.ndarray, n_masks: int, n_folds: int, seed: int) -> np.ndarray:
    """Fold of every pseudo-unit when the folds go by mask (--fold-by mask).

    Args:
        unit_mask: (N_u,) mask index of every pseudo-unit (e7_common.unit_index).
        n_masks: Number of masks of Gamma.
        n_folds: Folds (e11_dev.N_FOLDS; fit_scale always fits that many models).
        seed: Seed of the permutation of the masks.

    Returns:
        (N_u,) fold 0..n_folds-1; mask k goes to fold position(k) mod n_folds, position(k) its place in
        default_rng(seed).permutation(n_masks).

    Raises:
        ValueError: If n_masks < n_folds (a fold would hold no mask) or a unit's mask is out of range.
    """
    unit_mask = np.asarray(unit_mask, dtype=int)
    if n_masks < n_folds:
        raise ValueError(f"{n_masks} masks < {n_folds} folds: a fold would hold no mask")
    if unit_mask.size and (unit_mask.min() < 0 or unit_mask.max() >= n_masks):
        raise ValueError("unit mask index out of range")
    perm = np.random.default_rng(seed).permutation(n_masks)
    fold_of_mask = np.empty(n_masks, dtype=int)
    fold_of_mask[perm] = np.arange(n_masks) % n_folds
    return fold_of_mask[unit_mask]


def mask_weighted_q(scores: np.ndarray, unit_mask: np.ndarray, n_masks: int, alpha: float = ALPHA) -> float:
    """Conformal quantile with equal weight per mask of Gamma (group conformal, HCP weights).

    Every mask with at least one valid (non-NaN) score gets total weight 1/(K + 1), shared equally by its N_k valid
    (pseudo-unit, time) scores over all its units and times (1/((K + 1) N_k) each); +inf gets 1/(K + 1); K is the
    number of such masks. The quantile is the smallest score whose cumulative weight reaches 1 - alpha
    (e7_ours._weighted_quantile_with_atom, same tolerance), inf if the finite weights never do. It equals
    e7_ours.ours_m([scores[unit_mask == k].ravel() for k in range(n_masks)], alpha) without copying the scores per mask.

    Args:
        scores: (N_u, n_times) scores of the pseudo-units, NaN invalid.
        unit_mask: (N_u,) mask index of every row (e7_common.unit_index).
        n_masks: Number of masks of Gamma.
        alpha: Miscoverage level.

    Returns:
        The quantile (inf if K = 0 or the masks' weight cannot reach 1 - alpha).

    Raises:
        ValueError: If scores is not 2-D, unit_mask does not have one entry per row, or a mask index is out of range.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 2:
        raise ValueError(f"scores must be 2-D, got shape {s.shape}")
    unit_mask = np.asarray(unit_mask, dtype=np.intp)
    if unit_mask.shape != (s.shape[0],):
        raise ValueError(f"unit_mask shape {unit_mask.shape} != ({s.shape[0]},)")
    if unit_mask.size and (unit_mask.min() < 0 or unit_mask.max() >= n_masks):
        raise ValueError("unit mask index out of range")
    valid = ~np.isnan(s)
    n_k = np.bincount(unit_mask, weights=valid.sum(axis=1), minlength=n_masks)
    k = int((n_k > 0).sum())
    if k == 0:
        return float("inf")
    w_mask = np.where(n_k > 0, 1.0 / ((k + 1) * np.maximum(n_k, 1.0)), 0.0)
    return eo._weighted_quantile_with_atom(s[valid], np.broadcast_to(w_mask[unit_mask][:, None], s.shape)[valid],
                                           1.0 - alpha)


def check_not_narrower(w_new: np.ndarray, w_ref: np.ndarray, what: str) -> None:
    """Raise unless w_new >= w_ref at every entry (NaN only where w_ref is NaN).

    Raises:
        RuntimeError: If some half-width of w_new is below w_ref or the NaN patterns differ.
    """
    a, b = np.asarray(w_new, dtype=np.float64), np.asarray(w_ref, dtype=np.float64)
    if a.shape != b.shape:
        raise RuntimeError(f"{what}: shape {a.shape} != {b.shape}")
    n_low = int(np.count_nonzero(a < b))
    if n_low or not np.array_equal(np.isnan(a), np.isnan(b)):
        raise RuntimeError(f"{what}: {n_low} half-widths below the f01 row (or NaN pattern differs)")


def floor_quantile(h_floored: np.ndarray, floor_base: float, phi: float) -> float:
    """The phi quantile of the raw finite unit predictions, computed from the array already floored at floor_base.

    floor_base is the e11_dev.FLOOR_Q quantile of the raw predictions; for phi == FLOOR_Q it is returned as is. For a
    larger phi the numpy (linear) quantile of the finite floored values equals that of the raw values when both
    interpolation points (sorted positions floor(phi (n - 1)) and the next) lie above the k values at or below
    floor_base, i.e. floor(phi (n - 1)) >= k: the floored and the raw sorted arrays agree there.

    Args:
        h_floored: Unit predictions after max(., floor_base) (NaN / inf ignored).
        floor_base: The floor already applied (the FLOOR_Q quantile of the raw predictions).
        phi: Floor quantile, >= e11_dev.FLOOR_Q.

    Returns:
        f_phi (>= floor_base).

    Raises:
        ValueError: If phi < FLOOR_Q, or the equivalence with the raw quantile is not guaranteed (too few values).
    """
    if math.isclose(phi, e11.FLOOR_Q):
        return float(floor_base)
    if phi < e11.FLOOR_Q:
        raise ValueError(f"floor quantile {phi} below the existing floor quantile {e11.FLOOR_Q}")
    fin = np.asarray(h_floored, dtype=np.float64)
    fin = fin[np.isfinite(fin)]
    k = int(np.count_nonzero(fin <= floor_base))
    if fin.size < 2 or math.floor(phi * (fin.size - 1)) < k:
        raise ValueError(f"phi = {phi}: {fin.size} values with {k} at or below the floor; the quantile of the floored "
                         "array is not guaranteed to equal that of the raw predictions")
    return float(np.quantile(fin, phi))


def raise_floor(h: np.ndarray, floor: float) -> np.ndarray:
    """max(h, floor) elementwise (NaN stays NaN, as e11_dev._floored)."""
    return np.maximum(h, floor)


def run_one(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, fold_by: str = "sensor"
            ) -> tuple[pd.DataFrame, dict[str, object]]:
    """targets.csv rows (OUTPUT_VARIANTS x bases) and the deploy.csv row of one deployment.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: The E11 settings.
        fold_by: Folds of the raw-score scale: "sensor" (e12_ours) or "mask" (mask_folds).

    Returns:
        (targets rows, deploy row).

    Raises:
        RuntimeError: If run_deployment kept no prepared deployment, a floor is not positive, the masks do not give
            prep.unit_sensor, or an O half-width is below its f01 half-width.
        ValueError: If fold_by is unknown, there are fewer masks than folds (fold_by mask), a GBM fold has no
            training rows or a floor quantile cannot be taken (floor_quantile).
    """
    if fold_by not in FOLD_BY:
        raise ValueError(f"unknown fold_by {fold_by!r}")
    out = e11.run_deployment(ds, scheme, i, cfg, keep_prepared=True)
    prep, extra = out.prep, out.extra
    if prep is None or extra is None or prep.kept is None or prep.debug is None:
        raise RuntimeError("e17 needs run_deployment(..., keep_prepared=True) with kept scores")
    t_all = time.perf_counter()
    sec = dict.fromkeys(STAGES, 0.0)
    kept, dbg = prep.kept, prep.debug
    name, sch, dep = prep.key
    c = float(kept.eps)
    h_fit, h_cal = np.asarray(extra["h_fit"]), np.asarray(extra["h_cal"])
    x_t = np.asarray(extra["x_t"])
    feats_u = extra["feats_u"]
    log_d1_u = prep.phi_u[:, 0]
    nt = prep.unobs.size
    tag = ea.alpha_tag(ALPHA)
    masks = extra["masks"]
    if not isinstance(masks, ec.GammaMasks):
        raise TypeError("extra['masks'] is not the GammaMasks of run_deployment")
    sensor_u, mask_u = ec.unit_index(masks)
    if not np.array_equal(sensor_u, prep.unit_sensor):
        raise RuntimeError(f"{prep.key}: the masks do not give prep.unit_sensor")
    fold_mask = (mask_folds(mask_u, len(masks), e11.N_FOLDS, stable_seed("e17-fold-mask", name, sch, dep))
                 if fold_by == "mask" else None)

    # leave-one-out scores of SCP-b (e12_ours.py:324-325, 350, 368)
    t0 = time.perf_counter()
    gm = e12o.loo_masks(prep.obs)
    ur = ec.unit_residuals(ds, prep.obs, gm, np.arange(len(gm)), kept.ts_cal, cfg, kept.beta, kept.cov, eps=kept.eps)
    sec["loo_res"] = time.perf_counter() - t0

    row: dict[str, object] = dict(out.deploy)
    row.update({"n_loo_units": len(gm), "fold_by": fold_by, "n_masks": len(masks),
                "n_pseudo_units": int(sensor_u.size)})
    frames: list[pd.DataFrame] = []
    ones = np.ones(nt)
    for base in BASES:
        ex = extra[base]
        if not isinstance(ex, dict):
            raise TypeError(f"extra[{base!r}] is not the dict of run_deployment")
        s = kept.scores[base]
        t0 = time.perf_counter()
        seed_raw = stable_seed("e12-gbm-raw", name, sch, dep, base)  # e12_ours.py:344-346
        unit_fold = ex["unit_fold"] if fold_mask is None else fold_mask
        raw = e12o.fit_scale(s, feats_u, log_d1_u, c, unit_fold, h_fit, h_cal, x_t, seed_raw,
                             np.random.default_rng(seed_raw))
        sec["gbm_raw"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        s_half = s[:, h_cal].astype(np.float64)
        s_loo = ur.scores(base, "abs")
        es_u, es_t = np.exp(ex["mus_u"]), np.exp(ex["mus_t"])
        w: dict[str, np.ndarray] = {
            "loo_global_sc": np.full(nt, e12o.pooled_split_q(s_loo)),
            "gam_nt_global": e12o.scaled_halfwidths(s_half, es_u[:, None] * ex["hg_u"], None, es_t, ex["hg_t"]),
        }
        fin_u = np.isfinite(raw.h_u)
        for phi in PHIS:
            xx = phi_tag(phi)
            f = floor_quantile(raw.h_u, raw.floor, phi)
            if not (math.isfinite(f) and f > 0):
                raise RuntimeError(f"floor f_{xx} = {f} is not positive")
            h_u, h_t = raise_floor(raw.h_u, f), raise_floor(raw.h_t, f)
            w[f"gam_t_global_f{xx}"] = e12o.scaled_halfwidths(s_half, h_u, None, ones, h_t)
            w[f"gam_t_match_f{xx}"] = e12o.scaled_halfwidths(s_half, h_u, prep.m_idx, ones, h_t)
            if any(math.isclose(phi, p) for p in O_PHIS):
                # target side only: scores and q of f01 (raw.h_u as is), h_t raised to f_phi
                for cal, idx in (("global", None), ("match", prep.m_idx)):
                    w_o = e12o.scaled_halfwidths(s_half, raw.h_u, idx, ones, h_t)
                    check_not_narrower(w_o, w[f"gam_t_{cal}_f01"], f"{prep.key} {base} gam_t_{cal}_o{xx}")
                    w[f"gam_t_{cal}_o{xx}"] = w_o
            row.update({
                f"h_floor_f{xx}_{base}": f,
                f"floored_u_f{xx}_{base}": float(np.mean(raw.h_u[fin_u] <= f)) if fin_u.any() else NAN,
                f"floored_t_f{xx}_{base}": float(np.mean(raw.h_t <= f)) if raw.h_t.size else NAN,
                f"q_gam_t_global_f{xx}_{base}": e12o.global_q(s_half / h_u),
            })
        # mask-weighted (HCP) rows, report only: raw scores unscaled, and the f01 scale (raw.h_u, raw.h_t)
        n_valid_masks = int(np.unique(mask_u[~np.isnan(s_half).all(axis=1)]).size)
        q_hcp = mask_weighted_q(s_half, mask_u, len(masks))
        q_gw = mask_weighted_q(s_half / raw.h_u, mask_u, len(masks))
        w["hcp_jk"] = np.full(nt, q_hcp)
        w["gam_t_global_f01_gw"] = (q_gw * ones)[None, :] * raw.h_t
        q0 = prep.q_targets[(base, tag)]
        for var in OUTPUT_VARIANTS:
            if var in E11_REF_VARIANTS:  # run_deployment's own rows, unchanged (as e12_ours writes them)
                tg = out.targets
                frames.append(tg[(tg["variant"] == var) & (tg["base"] == base)])
                continue
            cov, width, isc, n_pairs, kappa = e11.evaluate(dbg.abs_err[base], dbg.keep, w[var], ALPHA)
            frames.append(pd.DataFrame({
                "dataset": name, "scheme": sch, "deploy": dep, "sensor": prep.unobs, "base": base, "variant": var,
                "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": q0, "kappa": kappa,
                "mu": ex["mus_t"] if var == "gam_nt_global" else np.full(nt, np.nan),
                "log_d1": prep.phi_t[:, 0], "n_dom": prep.n_dom, "flag": prep.flag, "m": np.full(nt, np.nan),
            }))
        sec["variants"] += time.perf_counter() - t0
        row.update({
            f"n_loo_valid_{base}": int((~np.isnan(s_loo)).any(axis=1).sum()),
            f"n_gbm_raw_{base}": raw.n_samples, f"n_gbm_raw_valid_{base}": raw.n_valid,
            f"gbm_raw_iter_{base}": raw.n_iter, f"h_floor_raw_{base}": raw.floor,
            f"q_loo_global_sc_{base}": float(w["loo_global_sc"][0]) if nt else NAN,
        })
        row.update({f"q_hcp_jk_{base}": q_hcp, f"q_gam_t_global_f01_gw_{base}": q_gw,
                    f"n_masks_valid_{base}": n_valid_masks})
    sec["total"] = time.perf_counter() - t_all
    row.update({f"sec_e17_{k}": v for k, v in sec.items()})
    logger.info("%s %s #%d e17 |O|=%d | %.1fs after run_deployment (loo res %.1f, gbm raw %.1f, variants %.1f)",
                name, sch, dep, prep.obs.size, sec["total"], sec["loo_res"], sec["gbm_raw"], sec["variants"])
    return pd.concat(frames, ignore_index=True)[list(e11.TARGET_COLUMNS)], row


# ----------------------------------------------------------------------------- run


def _snapshot(args: argparse.Namespace, cfg: ec.E7Config) -> dict[str, object]:
    """config.json: design, settings, seeds, splits and code sha256, command, environment."""
    command = " ".join(f"{k}={os.environ.get(k)}" for k in e11.ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    env = e10._environment(args.data_dir, args.datasets)
    env["code_sha256"] = {f: e10._sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()}
    env["thread_pools"] = e11._thread_info()
    split_files = sorted(p for name in args.datasets for p in Path(args.splits_dir).glob(f"splits_{name}_*.npz"))
    return {
        "config": dataclasses.asdict(cfg),
        "e17": {"design": "plan/E17_design.md sections 2 and 2.1", "alpha": ALPHA, "bases": list(BASES),
                "score": "abs", "phis": list(PHIS), "o_phis": list(O_PHIS), "floor_q_existing": e11.FLOOR_Q,
                "output_variants": list(OUTPUT_VARIANTS), "s_variants": list(PHI_VARIANTS),
                "o_variants": list(O_VARIANTS), "reference_variants": list(REF_VARIANTS),
                "gw_variants": list(GW_VARIANTS),
                "gw_rule": "mask_weighted_q: each mask with a valid score weight 1/(K+1) shared by its valid "
                           "(unit, time) scores, 1/(K+1) at +inf; hcp_jk unscaled, gam_t_global_f01_gw on the f01 scale",
                "e11_reference_variants": list(E11_REF_VARIANTS), "gbm": e11.GBM_PARAMS,
                "gbm_max_samples": e11.GBM_MAX_SAMPLES, "n_folds": e11.N_FOLDS, "fold_by": args.fold_by,
                "fold_rule": ("sensor: e12_ours folds extra[base]['unit_fold']" if args.fold_by == "sensor" else
                              "mask: mask k -> position in default_rng(stable_seed('e17-fold-mask', dataset, "
                              "scheme, deploy)).permutation(n_masks) mod n_folds; fewer masks than folds raises"),
                "floor_rule": "f_phi = numpy linear quantile of the finite pseudo-unit predictions on H_cal; "
                              "S family: h_u, h_t = max(., f_phi); O family: h_t = max(h_t, f_phi), q of f01; "
                              "f_0.01 = ScaleFit.floor of e12_ours.fit_scale",
                "seeds": ["stable_seed('e12-gbm-raw', dataset, scheme, deploy, base) (e12_ours gam_t_*)",
                          "stable_seed('e17-fold-mask', dataset, scheme, deploy) (fold_by mask)",
                          "e11_dev.run_deployment seeds unchanged"],
                "splits_dir": str(args.splits_dir), "splits_sha256": {p.name: e10._sha256(p) for p in split_files}},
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
        old = pd.read_csv(args.out_dir / "deploy.csv", usecols=lambda col: col == "fold_by")
        if "fold_by" in old and set(old["fold_by"].astype(str)) - {args.fold_by}:
            raise SystemExit(f"{args.out_dir}: deploy.csv was written with fold_by {sorted(set(old['fold_by']))}, "
                             f"not {args.fold_by}")
        targets, deploys, failures, done = e10._resume_state(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(_snapshot(args, cfg), indent=2, default=str))
    logger.info("E17 dev -> %s; fold_by %s; datasets %s; schemes %s; deployments %d..%s", args.out_dir,
                args.fold_by, args.datasets, args.schemes, args.deploy_start,
                "plan" if args.deploy_end is None else args.deploy_end - 1)
    last_write = time.monotonic()
    for name in args.datasets:
        ds = e10.load_dataset(args.data_dir, name, cfg)
        end = e11.PLAN_DEPLOYS[name] if args.deploy_end is None else args.deploy_end
        for scheme in args.schemes:
            for i in range(args.deploy_start, end):
                if (name, scheme, i) in done:
                    continue
                try:
                    t_rows, d_row = run_one(ds, scheme, i, cfg, args.fold_by)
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


def compare_dirs(new: Path, old: Path, rename: dict[str, str] | None = None,
                 variants: Sequence[str] = REF_VARIANTS) -> dict[str, dict[str, object]]:
    """Compare an e17 output directory with an e12_ours one as written (text).

    targets.csv: the rows of the renamed variants (new name -> old name, default E12_NAMES) and of variants (same
    name in both), restricted to the deployments of new; deploy.csv: the shared non-timing columns.

    Returns:
        {file: rows_new, rows_old, rows_diff (-1 if the keys differ), cells_diff, cols_compared, cols_diff}.
    """
    rename = dict(E12_NAMES if rename is None else rename)
    out: dict[str, dict[str, object]] = {}
    for fname, key in (("targets.csv", TARGET_KEY), ("deploy.csv", DEPLOY_KEY)):
        a, b = _read_text(new / fname), _read_text(old / fname)
        if fname == "targets.csv":
            a = a[a["variant"].isin([*rename, *variants])].copy()
            a["variant"] = a["variant"].map(lambda v: rename.get(v, v))
            b = b[b["variant"].isin([*rename.values(), *variants])]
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
    res = compare_dirs(args.new, args.old)
    lines = [f"new {args.new}", f"old {args.old}",
             f"variants {E12_NAMES} and {list(REF_VARIANTS)}"]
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
    run = sub.add_parser("run", help="the floor variants and the reference rows on the frozen splits")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--splits-dir", type=Path, required=True, help="directory of e12_splits.py dump files")
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", required=True, choices=list(e11.DATASETS))
    run.add_argument("--schemes", nargs="+", default=list(e11.SCHEMES), choices=list(e11.SCHEMES))
    run.add_argument("--deploy-start", type=int, default=0)
    run.add_argument("--deploy-end", type=int, default=None,
                     help="exclusive; default the design's count of each dataset (PLAN_DEPLOYS)")
    run.add_argument("--fold-by", choices=list(FOLD_BY), default="sensor",
                     help="folds of the raw-score scale: by sensor (e12_ours, default) or by mask of Gamma")
    run.add_argument("--resume", action="store_true",
                     help="allow an existing --out-dir and skip the deployments already in its deploy.csv")
    run.set_defaults(func=_cmd_run)
    cmp = sub.add_parser("compare", help="compare the f01 and the four reference rows with an e12_ours output directory")
    cmp.add_argument("--new", type=Path, required=True)
    cmp.add_argument("--old", type=Path, required=True)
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
