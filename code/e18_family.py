"""E18 family quantities: what the two new theorems need, measured on the administrative (fam) deployments.

Thin driver that changes no existing file. Every deployment is prepared exactly as code/e17_dev.run_one does with
--fold-by mask (e11_dev.run_deployment(..., keep_prepared=True); e12_ours.loo_masks and e7_common.unit_residuals on
the calibration times for the leave-one-out pool; e12_ours.fit_scale with seed stable_seed("e12-gbm-raw", dataset,
scheme, deployment, base) and the mask folds e17_dev.mask_folds(..., stable_seed("e17-fold-mask", dataset, scheme,
deployment))). The functions are imported, not copied; the reference rows gam_t_global_f01, gam_t_global_f01_gw,
hcp_jk and loo_global_sc are recomputed with the expressions of e17_dev.run_one, and `check --ref-dir` compares them
with an e17_dev output of the same deployment (coverage, width and n_pairs equal as text or within 1e-12).

Notation (plan of the authors, E18). Gap deployment j: the sensors of administrative unit j are the targets T,
the others are O; the fam pool holds one mask per other kept unit k (all its sensors). Mask k is mapped to the
deployment whose target set equals its sensor set (read from the splits files of --splits-dir; checked: every mask
maps to a distinct deployment other than j, and the masks plus j cover every deployment of the dataset).
Scores: unscaled = absolute residual; normalised = absolute residual / scale (pseudo-units: ScaleFit.h_u on H_cal;
targets: ScaleFit.h_t on the test times). Every valid (location, time) pair counts once.
  C_{k|j}(q): share of the valid (pseudo-unit, H_cal time) pairs of mask k with score <= q.
  C^test_{k|j}(q): the same on the test times of the deployment (unit_residuals at extra["ts_test"], the times of
      dbg.abs_err; unscaled only).
  L_{k|j}(q): share of the valid (sensor, calibration time) pairs of the leave-one-out pool whose sensor belongs to
      unit k (each sensor of O hidden alone; all calibration times, as pooled_split_q).
  r_{k|j}: needed multiplier of mask k = e7_ours.needed_halfwidth of all its valid normalised scores (the
      ceil((1 - alpha) N_k)-th smallest, i.e. the smallest q with C_{k|j}(q) >= 1 - alpha); unscaled likewise.
Thresholds per base: q_gw = e17_dev.mask_weighted_q(normalised) (masks equal weight, atom 1/(K + 1) at +inf);
q_gw_noatom = mask_weighted_q_noatom(normalised) (every valid mask weight 1/K, no atom); q_mstar =
e12_ours.global_q(normalised); q_hcp, q_hcp_noatom the same two on the unscaled scores; q_scpb =
e12_ours.pooled_split_q(leave-one-out scores).
Per-region guarantee rows (targets.csv): fam_pac_t: q = the m-th smallest of the valid r_{k|j} (normalised),
m = e7_ours.pac_rank(K, delta) = ceil((1 - delta)(K + 1) - 1e-9), delta = 0.1, K = valid masks (inf if m > K),
half-width q h_t; fam_pac: the same on the unscaled needed half-widths, constant half-width.

Outputs in --out-dir: targets.csv (e11_dev.TARGET_COLUMNS; the six rows of OUTPUT_VARIANTS on both bases; m = K for
the fam_pac rows), deploy.csv (key, fold_by, n_masks, n_targets, n_test, per base the thresholds, K, m, q-hats,
stage seconds, peak RSS), failures.csv, config.json, and one directory family/<dataset>_<scheme>_<deploy>/ per
deployment with family.json (scalars, the mask table, mapping, sha256 of code and inputs, command) and
targets_<base>.npz (abs_err, keep, h_t of the targets on the test times, ts_test, sensors; float64).

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e18_family.py run --splits-dir splits/admin_fam_20261112 --data-dir data \
    --out-dir runs/_e18_family_try_$STAMP --log-file runs/_e18_family_try_$STAMP/run.log \
    --datasets aurn_pm25 --schemes cluster --deploy-start 1000 --deploy-end 1001
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import resource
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
import e17_dev as e17
from uk_gate1 import Dataset, stable_seed

__all__ = ["DELTA", "OUTPUT_VARIANTS", "REF_VARIANTS", "check_dir", "loo_unit_index", "main", "mask_deploys",
           "mask_needed", "mask_sorted", "mask_weighted_q_noatom", "max_jump", "pac_threshold", "run_one",
           "sorted_cdf"]

logger = logging.getLogger(__name__)

ALPHA = e11.ALPHA
DELTA = e11.DELTA
BASES = e11.BASES
FOLD_BY = "mask"
NEW_VARIANTS: tuple[str, ...] = ("fam_pac_t", "fam_pac")
REF_VARIANTS: tuple[str, ...] = ("gam_t_global_f01", "gam_t_global_f01_gw", "hcp_jk", "loo_global_sc")
OUTPUT_VARIANTS: tuple[str, ...] = (*NEW_VARIANTS, *REF_VARIANTS)
CODE_FILES = ("e18_family.py", *e17.CODE_FILES)
CDF_TOL = 1e-9  # tolerance of the definitional checks (mixture at its own quantile >= 1 - alpha)
CMP_TOL = 1e-12
NAN = float("nan")


# ----------------------------------------------------------------------------- building blocks


def mask_weighted_q_noatom(scores: np.ndarray, unit_mask: np.ndarray, n_masks: int, alpha: float = ALPHA) -> float:
    """Mask-weighted conformal quantile without the atom at +inf.

    Every mask with at least one valid score gets total weight 1/K (K such masks), shared equally by its N_k valid
    (pseudo-unit, time) scores; the quantile is the smallest score whose cumulative weight reaches 1 - alpha
    (e7_ours._weighted_quantile_with_atom, same tolerance). Same layout as e17_dev.mask_weighted_q.

    Args:
        scores: (N_u, n_times) scores, NaN invalid.
        unit_mask: (N_u,) mask index of every row.
        n_masks: Number of masks.
        alpha: Miscoverage level.

    Returns:
        The quantile (inf if K = 0).

    Raises:
        ValueError: If scores is not 2-D or unit_mask does not match its rows or is out of range.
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
    w_mask = np.where(n_k > 0, 1.0 / (k * np.maximum(n_k, 1.0)), 0.0)
    return eo._weighted_quantile_with_atom(s[valid], np.broadcast_to(w_mask[unit_mask][:, None], s.shape)[valid],
                                           1.0 - alpha)


def mask_sorted(scores: np.ndarray, row_mask: np.ndarray, n_masks: int) -> list[np.ndarray]:
    """Sorted valid scores of every mask (rows of scores grouped by row_mask; rows with -1 are skipped).

    Args:
        scores: (n_rows, n_times) scores, NaN invalid.
        row_mask: (n_rows,) mask of every row, -1 for none.
        n_masks: Number of masks.

    Returns:
        n_masks float64 arrays (possibly empty), ascending.
    """
    s = np.asarray(scores, dtype=np.float64)
    out = []
    for k in range(n_masks):
        v = s[row_mask == k].ravel()
        out.append(np.sort(v[~np.isnan(v)]))
    return out


def sorted_cdf(v: np.ndarray, q: float) -> float:
    """Share of the sorted values v that are <= q (NaN for an empty v; 1 for q = inf)."""
    return float(np.searchsorted(v, q, side="right") / v.size) if v.size else NAN


def max_jump(v: np.ndarray) -> float:
    """Largest jump of the empirical distribution function of the sorted values v (ties counted), NaN if empty."""
    if not v.size:
        return NAN
    _vals, counts = np.unique(v, return_counts=True)
    return float(counts.max() / v.size)


def mask_needed(v_by_mask: Sequence[np.ndarray], alpha: float = ALPHA) -> np.ndarray:
    """Needed multiplier / half-width of every mask: e7_ours.needed_halfwidth of its valid scores (NaN if none)."""
    return np.array([float(eo.needed_halfwidth(v, alpha)) if v.size else NAN for v in v_by_mask])


def pac_threshold(r: np.ndarray, delta: float = DELTA) -> tuple[float, int, int]:
    """Per-region (PAC) threshold: the m-th smallest valid r, m = e7_ours.pac_rank(K, delta).

    Args:
        r: Needed multipliers of the masks (NaN for masks without a valid score).
        delta: PAC level.

    Returns:
        (q-hat, K, m); q-hat = inf if m > K.
    """
    rv = np.asarray(r, dtype=np.float64)
    rv = rv[~np.isnan(rv)]
    k = int(rv.size)
    m = eo.pac_rank(k, delta)
    return float(eo.ours_pac(rv, ALPHA, delta)), k, m


def mask_deploys(masks: ec.GammaMasks, t_of_deploy: dict[int, np.ndarray], j: int) -> np.ndarray:
    """Deployment of every mask: the deployment whose target set equals the mask's sensor set.

    Args:
        masks: The fam pool of deployment j.
        t_of_deploy: {deployment: target sensors} of the dataset (splits files).
        j: The gap deployment.

    Returns:
        (n_masks,) deployment numbers.

    Raises:
        RuntimeError: If a mask matches no deployment, matches j, two masks match the same deployment, or the masks
            and j do not cover every deployment.
    """
    key = {tuple(np.sort(np.asarray(t, dtype=int)).tolist()): int(i) for i, t in t_of_deploy.items()}
    out = np.array([key.get(tuple(np.sort(np.asarray(m, dtype=int)).tolist()), -1) for m in masks.masks], dtype=int)
    if (out < 0).any():
        raise RuntimeError(f"deployment {j}: masks {np.flatnonzero(out < 0).tolist()} match no target set")
    if j in set(out.tolist()):
        raise RuntimeError(f"deployment {j}: a mask equals its own target set")
    if np.unique(out).size != out.size:
        raise RuntimeError(f"deployment {j}: two masks map to the same deployment")
    if set(out.tolist()) | {j} != set(t_of_deploy):
        raise RuntimeError(f"deployment {j}: masks + j do not cover the {len(t_of_deploy)} deployments")
    return out


def loo_unit_index(obs: np.ndarray, masks: ec.GammaMasks) -> np.ndarray:
    """Mask (unit) of every observed sensor, in the order of obs (the rows of the leave-one-out pool); -1 if none."""
    out = np.full(np.asarray(obs).size, -1, dtype=int)
    pos = {int(o): p for p, o in enumerate(np.asarray(obs).tolist())}
    for k, m in enumerate(masks.masks):
        for s in np.asarray(m).tolist():
            if out[pos[int(s)]] != -1:
                raise RuntimeError(f"sensor {s} lies in two masks")
            out[pos[int(s)]] = k
    return out


def _cdf_cols(v_by_mask: Sequence[np.ndarray], qs: dict[str, float], prefix: str) -> dict[str, list[float]]:
    """{prefix + name: [C_k(q) for every mask]} for every threshold."""
    return {f"{prefix}{name}": [sorted_cdf(v, q) for v in v_by_mask] for name, q in qs.items()}


def _mixture_check(c: np.ndarray, n: np.ndarray, atom: bool, where: str) -> float:
    """Mixture of the valid masks' C at their own quantile; raise if it is below 1 - alpha (definition)."""
    ok = n > 0
    k = int(ok.sum())
    val = float(c[ok].sum() / (k + 1) + 1.0 / (k + 1)) if atom else float(c[ok].sum() / k) if k else NAN
    if k and not val >= 1.0 - ALPHA - CDF_TOL:
        raise RuntimeError(f"{where}: mixture {val} < 1 - alpha at its own quantile")
    return val


# ----------------------------------------------------------------------------- one deployment


@dataclasses.dataclass(frozen=True)
class FamilyResult:
    """Outputs of one deployment.

    Attributes:
        targets: targets.csv rows (OUTPUT_VARIANTS x bases x targets).
        deploy: deploy.csv row.
        family: family.json content (without code / input sha256 and command, added by the caller).
        arrays: {base: arrays of targets_<base>.npz}.
    """

    targets: pd.DataFrame
    deploy: dict[str, object]
    family: dict[str, object]
    arrays: dict[str, dict[str, np.ndarray]]


def _peak_rss_mb() -> float:
    """Peak resident set size of this process in MiB (ru_maxrss: bytes on macOS, KiB on Linux)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(r / 2**20 if sys.platform == "darwin" else r / 2**10)


def run_one(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, t_of_deploy: dict[int, np.ndarray], *,
            check_cal: bool = False) -> FamilyResult:
    """Family quantities, the two per-region rows and the four reference rows of one fam deployment.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index (the gap j).
        cfg: The E11 settings.
        t_of_deploy: {deployment: target sensors} of every administrative deployment of the dataset.
        check_cal: Also recompute the pool residuals on the calibration times with the call used for the test times
            and require them to equal prep.kept.scores (shows that the test-time residuals use the same predictor).

    Returns:
        FamilyResult.

    Raises:
        RuntimeError: If the prepared deployment is incomplete, the masks do not give prep.unit_sensor or map to the
            deployments, the test times differ from those of the test errors, or a definitional check fails.
        ValueError: From e17_dev.mask_folds or e12_ours.fit_scale.
    """
    t_all = time.perf_counter()
    sec: dict[str, float] = {}
    out = e11.run_deployment(ds, scheme, i, cfg, keep_prepared=True)
    sec["run_deployment"] = time.perf_counter() - t_all
    prep, extra = out.prep, out.extra
    if prep is None or extra is None or prep.kept is None or prep.debug is None:
        raise RuntimeError("e18 needs run_deployment(..., keep_prepared=True) with kept scores")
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
    n_masks = len(masks)
    fold_mask = e17.mask_folds(mask_u, n_masks, e11.N_FOLDS, stable_seed("e17-fold-mask", name, sch, dep))
    unit_dep = mask_deploys(masks, t_of_deploy, dep)
    ts_test = np.asarray(extra["ts_test"])
    if not (ts_test.size == prep.n_test == dbg.keep.shape[0]):
        raise RuntimeError(f"{prep.key}: {ts_test.size} test times, n_test {prep.n_test}, keep {dbg.keep.shape}")

    # leave-one-out scores of SCP-b (as e17_dev.run_one) and the pool's residuals on the test times
    t0 = time.perf_counter()
    gm = e12o.loo_masks(prep.obs)
    ur = ec.unit_residuals(ds, prep.obs, gm, np.arange(len(gm)), kept.ts_cal, cfg, kept.beta, kept.cov, eps=kept.eps)
    sec["loo_res"] = time.perf_counter() - t0
    loo_mask = loo_unit_index(prep.obs, masks)
    t0 = time.perf_counter()
    all_u = np.arange(sensor_u.size)
    ur_test = ec.unit_residuals(ds, prep.obs, masks, all_u, ts_test, cfg, kept.beta, kept.cov, eps=kept.eps)
    sec["test_res"] = time.perf_counter() - t0
    checks: dict[str, object] = {"ts_test_equals_test_errors": True}
    if check_cal:
        ur_cal = ec.unit_residuals(ds, prep.obs, masks, all_u, kept.ts_cal, cfg, kept.beta, kept.cov, eps=kept.eps)
        for base in BASES:
            same = np.array_equal(ur_cal.scores(base, "abs"), kept.scores[base], equal_nan=True)
            if not same:
                raise RuntimeError(f"{prep.key} {base}: unit_residuals on ts_cal differ from prep.kept.scores")
        checks["cal_residuals_reproduced"] = True

    row: dict[str, object] = {"dataset": name, "scheme": sch, "deploy": dep, "fold_by": FOLD_BY,
                              "n_masks": n_masks, "n_units": len(t_of_deploy), "n_targets": int(nt),
                              "n_observed": int(prep.obs.size), "n_pseudo_units": int(sensor_u.size),
                              "n_test": int(ts_test.size), "n_cal": int(prep.n_cal), "n_cal_half": int(h_cal.size),
                              "n_loo_unassigned": int((loo_mask < 0).sum())}
    frames: list[pd.DataFrame] = []
    fam_bases: dict[str, object] = {}
    arrays: dict[str, dict[str, np.ndarray]] = {}
    ones = np.ones(nt)
    sec["gbm_raw"] = sec["family"] = 0.0
    for base in BASES:
        s = kept.scores[base]
        t0 = time.perf_counter()
        seed_raw = stable_seed("e12-gbm-raw", name, sch, dep, base)
        raw = e12o.fit_scale(s, feats_u, log_d1_u, c, fold_mask, h_fit, h_cal, x_t, seed_raw,
                             np.random.default_rng(seed_raw))
        sec["gbm_raw"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        s_half = s[:, h_cal].astype(np.float64)
        s_loo = ur.scores(base, "abs")
        f01 = e17.floor_quantile(raw.h_u, raw.floor, e17.PHIS[0])
        h_u, h_t = e17.raise_floor(raw.h_u, f01), e17.raise_floor(raw.h_t, f01)
        norm = s_half / raw.h_u
        if not np.array_equal(norm, s_half / h_u, equal_nan=True) or not np.array_equal(h_t, raw.h_t):
            raise RuntimeError(f"{prep.key} {base}: the f01 floor changed the scale")
        q = {"gw": e17.mask_weighted_q(norm, mask_u, n_masks), "gw_noatom": mask_weighted_q_noatom(norm, mask_u, n_masks),
             "mstar": e12o.global_q(s_half / h_u), "hcp": e17.mask_weighted_q(s_half, mask_u, n_masks),
             "hcp_noatom": mask_weighted_q_noatom(s_half, mask_u, n_masks), "scpb": e12o.pooled_split_q(s_loo)}
        vn, vr = mask_sorted(norm, mask_u, n_masks), mask_sorted(s_half, mask_u, n_masks)
        vt = mask_sorted(ur_test.scores(base, "abs"), mask_u, n_masks)
        vl = mask_sorted(s_loo, loo_mask, n_masks)
        # leave-one-out scores regrouped by unit with equal unit weights and no atom (sensors of units that are not
        # masks, loo_mask < 0, are left out): the leave-one-out counterpart of q_hcp_noatom
        assigned = loo_mask >= 0
        q["loo_eq"] = mask_weighted_q_noatom(s_loo[assigned], loo_mask[assigned], n_masks)
        r_n, r_r = mask_needed(vn), mask_needed(vr)
        qp_t, k_n, m_n = pac_threshold(r_n)
        qp_r, k_r, m_r = pac_threshold(r_r)
        w: dict[str, np.ndarray] = {
            "fam_pac_t": (qp_t * ones)[None, :] * raw.h_t,
            "fam_pac": np.full(nt, qp_r),
            "gam_t_global_f01": e12o.scaled_halfwidths(s_half, h_u, None, ones, h_t),
            "gam_t_global_f01_gw": (q["gw"] * ones)[None, :] * raw.h_t,
            "hcp_jk": np.full(nt, q["hcp"]),
            "loo_global_sc": np.full(nt, q["scpb"]),
        }
        n_of = {"N_norm": [v.size for v in vn], "N_raw": [v.size for v in vr], "N_test": [v.size for v in vt],
                "N_loo": [v.size for v in vl]}
        table: dict[str, list] = {
            "mask": list(range(n_masks)), "unit_deploy": unit_dep.tolist(), "n_sensors": masks.sizes().tolist(),
            **n_of,
            **_cdf_cols(vn, {k: q[k] for k in ("gw", "gw_noatom", "mstar")}, "C_"),
            **_cdf_cols(vr, {k: q[k] for k in ("hcp", "hcp_noatom")}, "C_"),
            **_cdf_cols(vt, {k: q[k] for k in ("hcp", "hcp_noatom")}, "Ctest_"),
            **_cdf_cols(vl, {"scpb": q["scpb"], "loo_eq": q["loo_eq"]}, "L_"),
            "r_norm": r_n.tolist(), "r_raw": r_r.tolist(),
            "jump_norm": [max_jump(v) for v in vn], "jump_raw": [max_jump(v) for v in vr],
            "jump_test": [max_jump(v) for v in vt], "jump_loo": [max_jump(v) for v in vl],
        }
        nn, nr = np.asarray(n_of["N_norm"]), np.asarray(n_of["N_raw"])
        mix = {"mix_gw": _mixture_check(np.asarray(table["C_gw"]), nn, True, f"{prep.key} {base} gw"),
               "mix_gw_noatom": _mixture_check(np.asarray(table["C_gw_noatom"]), nn, False, f"{prep.key} {base} gw0"),
               "mix_hcp": _mixture_check(np.asarray(table["C_hcp"]), nr, True, f"{prep.key} {base} hcp"),
               "mix_hcp_noatom": _mixture_check(np.asarray(table["C_hcp_noatom"]), nr, False,
                                                f"{prep.key} {base} hcp0")}
        for k, (v, r_k) in enumerate(zip(vn, r_n, strict=True)):
            if v.size and not sorted_cdf(v, r_k) >= 1.0 - ALPHA - CDF_TOL:
                raise RuntimeError(f"{prep.key} {base}: C_k(r_k) < 1 - alpha for mask {k}")
        scal = {**{f"q_{k}": v for k, v in q.items()}, "K_norm": k_n, "K_raw": k_r, "m_pac_t": m_n, "m_pac": m_r,
                "qhat_pac_t": qp_t, "qhat_pac": qp_r, **mix,
                "n_loo_pairs": int((~np.isnan(s_loo)).sum()),
                "n_loo_pairs_unassigned": int((~np.isnan(s_loo[loo_mask < 0])).sum())}
        fam_bases[base] = {"scalars": scal, "masks": table}
        arrays[base] = {"abs_err": np.asarray(dbg.abs_err[base], dtype=np.float64),
                        "keep": np.asarray(dbg.keep, dtype=bool), "h_t": np.asarray(raw.h_t, dtype=np.float64),
                        "ts_test": ts_test.astype(np.int64), "sensors": np.asarray(prep.unobs, dtype=np.int64)}
        q0 = prep.q_targets[(base, tag)]
        for var in OUTPUT_VARIANTS:
            cov, width, isc, n_pairs, kappa = e11.evaluate(dbg.abs_err[base], dbg.keep, w[var], ALPHA)
            m_col = float(k_n if var == "fam_pac_t" else k_r) if var in NEW_VARIANTS else NAN
            frames.append(pd.DataFrame({
                "dataset": name, "scheme": sch, "deploy": dep, "sensor": prep.unobs, "base": base, "variant": var,
                "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": q0, "kappa": kappa,
                "mu": np.full(nt, np.nan), "log_d1": prep.phi_t[:, 0], "n_dom": prep.n_dom, "flag": prep.flag,
                "m": np.full(nt, m_col),
            }))
        sec["family"] += time.perf_counter() - t0
        row.update({f"{k}_{base}": v for k, v in scal.items() if not k.startswith("mix_")})
    sec["total"] = time.perf_counter() - t_all
    row.update({f"sec_e18_{k}": v for k, v in sec.items()})
    row["peak_rss_mb"] = _peak_rss_mb()
    family = {"schema": "e18_family/1", "dataset": name, "scheme": sch, "deploy": dep, "alpha": ALPHA, "delta": DELTA,
              "fold_by": FOLD_BY, "n_units": len(t_of_deploy), "n_masks": n_masks, "n_targets": int(nt),
              "n_test": int(ts_test.size), "n_cal_half": int(h_cal.size), "n_cal": int(prep.n_cal),
              "n_loo_unassigned_sensors": int((loo_mask < 0).sum()), "unit_deploys": unit_dep.tolist(),
              "checks": checks, "bases": fam_bases, "seconds": sec}
    logger.info("%s %s #%d e18 K=%d |T|=%d | %.1fs (run_deployment %.1f, loo %.1f, test res %.1f, gbm %.1f)",
                name, sch, dep, n_masks, nt, sec["total"], sec["run_deployment"], sec["loo_res"], sec["test_res"],
                sec["gbm_raw"])
    return FamilyResult(targets=pd.concat(frames, ignore_index=True)[list(e11.TARGET_COLUMNS)], deploy=row,
                        family=family, arrays=arrays)


def family_dir(out_dir: Path, dataset: str, scheme: str, deploy: int) -> Path:
    """Directory of the per-deployment files."""
    return Path(out_dir) / "family" / f"{dataset}_{scheme}_{int(deploy)}"


def write_family(out_dir: Path, res: FamilyResult, meta: dict[str, object]) -> Path:
    """Write family.json and targets_<base>.npz of one deployment (each via a temporary file and rename)."""
    d = family_dir(out_dir, str(res.family["dataset"]), str(res.family["scheme"]), int(res.family["deploy"]))
    d.mkdir(parents=True, exist_ok=True)
    for base, arr in res.arrays.items():
        tmp = d / f"targets_{base}.tmp.npz"
        np.savez_compressed(tmp, **arr)
        tmp.replace(d / f"targets_{base}.npz")
    tmp = d / "family.json.tmp"
    tmp.write_text(json.dumps({**res.family, **meta}, indent=1, default=str))
    tmp.replace(d / "family.json")
    return d


def targets_by_deploy(splits_dir: Path, dataset: str, scheme: str) -> dict[int, np.ndarray]:
    """{deployment: T} of a dataset's splits files, checked against admin_units.csv (deployments and sizes).

    Raises:
        RuntimeError: If admin_units.csv and the splits files disagree.
    """
    recs = es.load_splits(Path(splits_dir), [dataset]).get((dataset, scheme), {})
    t_of = {int(i): np.asarray(r["T"], dtype=int) for i, r in recs.items()}
    units = {int(r["deploy"]): int(r["n_targets"]) for r in read_units(splits_dir) if r["dataset"] == dataset}
    if set(units) != set(t_of) or any(units[i] != t_of[i].size for i in units):
        raise RuntimeError(f"{splits_dir}: admin_units.csv and the splits files of {dataset} disagree")
    return t_of


def read_units(splits_dir: Path) -> list[dict[str, object]]:
    """Rows of <splits_dir>/admin_units.csv with deploy and n_targets as int."""
    rows = pd.read_csv(Path(splits_dir) / "admin_units.csv").to_dict("records")
    for r in rows:
        r["deploy"], r["n_targets"] = int(r["deploy"]), int(r["n_targets"])
    return rows


# ----------------------------------------------------------------------------- run


def _command() -> str:
    env = " ".join(f"{k}={os.environ.get(k)}" for k in e11.ENV_THREADS if os.environ.get(k) is not None)
    return f"{env} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)


def _snapshot(args: argparse.Namespace, cfg: ec.E7Config) -> dict[str, object]:
    """config.json: settings, seeds, splits and code sha256, command, environment."""
    env = e10._environment(args.data_dir, args.datasets)
    env["code_sha256"] = {f: e10._sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()}
    env["thread_pools"] = e11._thread_info()
    split_files = sorted(p for name in args.datasets for p in Path(args.splits_dir).glob(f"splits_{name}_*.npz"))
    return {
        "config": dataclasses.asdict(cfg),
        "e18": {"alpha": ALPHA, "delta": DELTA, "bases": list(BASES), "score": "abs", "fold_by": FOLD_BY,
                "output_variants": list(OUTPUT_VARIANTS), "reference_variants": list(REF_VARIANTS),
                "thresholds": {"q_gw": "e17_dev.mask_weighted_q(s_half / h_u)",
                               "q_gw_noatom": "mask_weighted_q_noatom(s_half / h_u)",
                               "q_mstar": "e12_ours.global_q(s_half / h_u)",
                               "q_hcp": "e17_dev.mask_weighted_q(s_half)",
                               "q_hcp_noatom": "mask_weighted_q_noatom(s_half)",
                               "q_scpb": "e12_ours.pooled_split_q(leave-one-out abs scores, all calibration times)"},
                "pac_rule": "m = e7_ours.pac_rank(K, delta); q-hat = m-th smallest needed multiplier (inf if m > K)",
                "seeds": ["stable_seed('e12-gbm-raw', dataset, scheme, deploy, base)",
                          "stable_seed('e17-fold-mask', dataset, scheme, deploy)",
                          "e11_dev.run_deployment seeds unchanged"],
                "splits_dir": str(args.splits_dir), "splits_sha256": {p.name: e10._sha256(p) for p in split_files}},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": _command(), "environment": env,
    }


def _run(args: argparse.Namespace) -> None:
    """Body of the run subcommand (the loop of e17_dev._run)."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    targets: list[pd.DataFrame] = []
    deploys: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        targets, deploys, failures, done = e10._resume_state(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    snap = _snapshot(args, cfg)
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(snap, indent=2, default=str))
    env = snap["environment"]
    meta = {"code_sha256": env["code_sha256"], "inputs_sha256": {**env["input_sha256"],  # type: ignore[index]
                                                                **snap["e18"]["splits_sha256"]},  # type: ignore[index]
            "command": snap["command"]}
    last_write = time.monotonic()
    for name in args.datasets:
        ds = e10.load_dataset(args.data_dir, name, cfg)
        for scheme in args.schemes:
            t_of = targets_by_deploy(args.splits_dir, name, scheme)
            end = max(t_of) + 1 if args.deploy_end is None else args.deploy_end
            for i in range(args.deploy_start, end):
                if (name, scheme, i) in done:
                    continue
                try:
                    res = run_one(ds, scheme, i, cfg, t_of, check_cal=args.check_cal)
                except e11.FAILURES as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "error": repr(exc)})
                    continue
                write_family(args.out_dir, res, meta)
                targets.append(res.targets)
                deploys.append(res.deploy)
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


# ----------------------------------------------------------------------------- check


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise equal as floats: both NaN, equal (inf included), or within CMP_TOL relative."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        close = np.abs(a - b) <= CMP_TOL * np.maximum(1.0, np.abs(b))
    return (np.isnan(a) & np.isnan(b)) | (a == b) | close


def compare_refs(new: pd.DataFrame, ref: pd.DataFrame) -> list[str]:
    """Problems of the four reference rows of new against ref (cov, width, n_pairs per target, base, variant)."""
    key = ["dataset", "scheme", "deploy", "sensor", "base", "variant"]
    a = new[new["variant"].isin(REF_VARIANTS)]
    b = ref[ref["variant"].isin(REF_VARIANTS)]
    b = b[b["deploy"].isin(set(a["deploy"]))]
    m = a.merge(b, on=key, how="outer", suffixes=("_new", "_ref"), indicator=True)
    out = []
    if (m["_merge"] != "both").any():
        out.append(f"reference rows: {int((m['_merge'] != 'both').sum())} rows only on one side")
        m = m[m["_merge"] == "both"]
    for col in ("cov", "width", "n_pairs"):
        bad = ~_same(m[f"{col}_new"].to_numpy(), m[f"{col}_ref"].to_numpy())
        if bad.any():
            out.append(f"reference rows: {int(bad.sum())} values of {col} differ")
    if not len(m):
        out.append("reference rows: nothing compared")
    return out


def check_dir(out_dir: Path, dataset: str, scheme: str, start: int, end: int, ref_dir: Path | None = None
              ) -> tuple[list[str], list[str]]:
    """Check one output directory: (problems, notes).

    Every deployment of [start, end) has a deploy.csv row, no failures.csv row, its family directory (family.json
    of that deployment with a mask table per base and targets_<base>.npz of |T| targets), and the six rows on both
    bases for its n_targets sensors; with ref_dir, the four reference rows equal those of ref_dir/targets.csv.
    """
    out_dir = Path(out_dir)
    probs: list[str] = []
    notes: list[str] = []
    want = set(range(start, end))
    for f in ("deploy.csv", "targets.csv", "failures.csv"):
        if not (out_dir / f).exists():
            return [f"{out_dir}: {f} missing"], notes
    dep = pd.read_csv(out_dir / "deploy.csv")
    fail = pd.read_csv(out_dir / "failures.csv")
    tg = pd.read_csv(out_dir / "targets.csv")
    dep = dep[(dep["dataset"] == dataset) & (dep["scheme"] == scheme)]
    have = set(dep["deploy"].astype(int))
    if have != want:
        probs.append(f"deploy.csv deployments {sorted(have)} != {sorted(want)}")
    if len(fail):
        probs.append(f"failures.csv has {len(fail)} rows")
    for r in dep.itertuples():
        i, nt = int(r.deploy), int(r.n_targets)
        d = family_dir(out_dir, dataset, scheme, i)
        try:
            fam = json.loads((d / "family.json").read_text())
        except (OSError, json.JSONDecodeError) as exc:
            probs.append(f"#{i}: family.json unreadable ({exc!r})")
            continue
        if int(fam["deploy"]) != i or len(fam["unit_deploys"]) != int(fam["n_masks"]):
            probs.append(f"#{i}: family.json key or mapping wrong")
        for base in BASES:
            tab = fam["bases"][base]["masks"]
            if len(tab["mask"]) != int(fam["n_masks"]):
                probs.append(f"#{i} {base}: mask table has {len(tab['mask'])} rows")
            try:
                with np.load(d / f"targets_{base}.npz") as z:
                    if z["abs_err"].shape != (int(fam["n_test"]), nt) or z["h_t"].shape != z["abs_err"].shape:
                        probs.append(f"#{i} {base}: targets npz shape {z['abs_err'].shape}")
            except OSError as exc:
                probs.append(f"#{i} {base}: targets npz unreadable ({exc!r})")
            for var in OUTPUT_VARIANTS:
                n = int(((tg["deploy"] == i) & (tg["base"] == base) & (tg["variant"] == var)).sum())
                if n != nt:
                    probs.append(f"#{i} {base} {var}: {n} rows != {nt} targets")
        notes.append(f"#{i}: K={fam['n_masks']}, |T|={nt}, units {fam['n_units']}, unassigned LOO sensors "
                     f"{fam['n_loo_unassigned_sensors']}")
    if ref_dir is not None:
        ref = pd.read_csv(Path(ref_dir) / "targets.csv")
        probs.extend(compare_refs(tg, ref))
        if not any(p.startswith("reference rows") for p in probs):
            notes.append(f"reference rows equal to {ref_dir} ({REF_VARIANTS})")
    return probs, notes


def _cmd_check(args: argparse.Namespace) -> int:
    probs, notes = check_dir(args.out_dir, args.dataset, args.scheme, args.deploy_start, args.deploy_end,
                             args.ref_dir)
    for line in notes:
        sys.stdout.write(f"note: {line}\n")
    for line in probs:
        sys.stdout.write(f"PROBLEM: {line}\n")
    sys.stdout.write("OK\n" if not probs else "FAILED\n")
    return 0 if not probs else 1


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="family quantities of the fam deployments (fold by mask)")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--splits-dir", type=Path, required=True, help="fam splits directory (with admin_units.csv)")
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", required=True, choices=list(e11.DATASETS))
    run.add_argument("--schemes", nargs="+", default=["cluster"], choices=list(e11.SCHEMES))
    run.add_argument("--deploy-start", type=int, default=1000)
    run.add_argument("--deploy-end", type=int, default=None, help="exclusive; default all of admin_units.csv")
    run.add_argument("--check-cal", action="store_true",
                     help="also require the pool residuals recomputed on the calibration times to equal kept.scores")
    run.add_argument("--resume", action="store_true")
    run.set_defaults(func=_cmd_run)
    chk = sub.add_parser("check", help="check one output directory (and the reference rows against e17_dev)")
    chk.add_argument("--out-dir", type=Path, required=True)
    chk.add_argument("--dataset", required=True)
    chk.add_argument("--scheme", default="cluster")
    chk.add_argument("--deploy-start", type=int, required=True)
    chk.add_argument("--deploy-end", type=int, required=True)
    chk.add_argument("--ref-dir", type=Path, default=None, help="e17_dev output directory of the same deployments")
    chk.set_defaults(func=_cmd_check)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the subcommand.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status (check: 0 OK, 1 problems).
    """
    args = _parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
