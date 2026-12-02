"""E32: the three dissimilarity-conditioned conformal methods of Mustafa (2026) as opponents (plan/E32_design.md).

No existing file is changed. Methods (design section 1; Mustafa 2026, section 3.2, as implemented in the author's
code/conformal.py at commit 4d56cf2d of github.com/sana9145/spatial-conformal, refs/neighbors/mustafa2026_code/;
where the code and the paper differ the code is followed, see SOURCE.md there), alpha = 0.1:

* di_norm (DI-normalized): score |y - f| / ((kappa + DI) + 1e-6), kappa = 0.25 (the 1e-6 is the eps of the author's
  `normalized`); q = the k-th smallest score, k = ceil((n + 1)(1 - alpha) - 1e-9) (the author's conformal_rank),
  the largest score when k > n; interval f +- q ((kappa + DI(x)) + 1e-6).
* di_mondrian (DI-Mondrian): K = 5 bins at the empirical quantiles (numpy linear) of the calibration stations' DI,
  outer edges -inf, +inf, bin of a value = clip(digitize(DI, edges) - 1, 0, K - 1) (a query beyond the largest
  calibration DI falls in the top bin); every station takes all its calibration pairs into its bin; Q_b = the
  conformal quantile of the absolute residuals in bin b, the global one when the bin has fewer than 15 pairs; running
  maximum over the bin index; interval f +- Q_b.
* di_cqr (DI-CQR): the same bins; quantile model q_lo = f - z sigma, q_hi = f + z sigma, z = Phi^-1(0.95) (the
  kriging interval of E25); score E = max(q_lo - y, y - q_hi); interval [q_lo(x) - Q_b, q_hi(x) + Q_b], half-width
  (hi - lo) / 2 (not clipped: a negative half-width is an empty interval, counted in deploy.csv n_inverted_cqr).

DI (design section 1, adaptation marked there): geographic. d1 = distance (ds.dist, km) to the nearest station of O;
for a station of O, to the nearest other station of O (leave-one-out; the author's di_fit). D_bar = the mean
distance over the ordered pairs of distinct stations of O (sum / (n (n - 1)), the author's mean_pairwise), summed
over row blocks of O. DI = d1 / D_bar. Calibration stations = stations of O with at least one valid calibration
pair; the bin edges and the largest calibration DI are taken over them.

Pairs and predictor (design sections 1 and 3): the deployment, the times and the KRG predictor follow
code/e25_krigvar.py (e12_splits.install of --splits-dir; e7_common.deployment and times; the covariance sigma2,
phi_km, tau2 recorded in the cheap group's deploy.csv, e25_krigvar.load_cov_ref). Calibration pairs are those of
Split CP (loo_global_sc of code/e17_dev.py): e7_common.unit_residuals with e12_ours.loo_masks(O) on the calibration
times, LR coefficients e7_common.train_lr and sigma floor e7_common.sigma_floor as in prepare_deployment (they do not
enter KRG); the KRG absolute residuals (float32, as stored there) are the scores of di_norm and di_mondrian. For
di_cqr the leave-one-out prediction f and kriging variance of every calibration pair come from
e25_krigvar.krige_static_var on the leave-one-out neighbour tables (target o, context O minus o); the run stops
unless float32(|y - f|) equals the Split CP residual bit for bit on every valid pair and has the same valid pairs
(deploy.csv loo_check). Test pairs, f and sigma_OK of the hidden targets: e25_krigvar.krige_static_var with the
value-by-value check against e7_common._krige_static (pred_check), valid pairs e25_krigvar.context_ok & valid.

Outputs (in --out-dir; the cheap layout of E25, so e17_conf_report.load_group("cheap", ...) reads it; group dicp,
methods di_norm, di_mondrian, di_cqr, score abs, predictor krg): metrics.csv (three rows per deployment: the
all-target metrics of uk_e7.evaluate without cal_ / flag_ columns, plus cov_finite (as E25), hw_median,
n_pairs_beyond, and cov_beyond, cov_within = coverage of the valid test pairs whose target DI exceeds the largest
calibration DI, and of the rest), sites.csv (per target: x_km, y_km, d1_km, di, beyond, bin, n_pairs, q0_krg, the time coverage of the three methods
and of E25's kriging interval cov__krg__krig_int__abs), deploy.csv (counts, covariance and its source, D_bar,
calibration DI range, bin edges and counts, the quantiles, share_beyond, E25's quantities of the same test pairs:
mae_krg, var_min_valid, var_median_valid, e25_cov, e25_width_finite, e25_is_finite, e25_hw_median; loo_check,
pred_check; no timing column), degenerate.csv (only with --degenerate: per target the e11_dev.evaluate numbers of
DI-Mondrian with K = 1 and no running maximum, acceptance 1), failures.csv, timing.md, config.json. The log prints
no coverage or interval value.

Subcommands:
  run      the deployments [--deploy-start, --deploy-end) of one dataset and scheme; exit 1 if one failed.
  check    one output directory: every deployment once, three methods, no failure, checks identical; exit 0 / 1.
  xcheck   against GapCal's outputs (e17fam targets.csv: targets, valid pairs, n_test, q0), E25 (krigvar: the same
           test pairs, f and sigma through every value it stored) and the cheap group (mae_krg); with degenerate.csv
           also against loo_global_sc (cov, width, is); prints counts and largest differences only.
  xauthor  the author's conformal.py and aoa.py, loaded by path with importlib, against this module's functions on
           random arrays (intervals and DI within 1e-12); run with python -I from the project root.
  jobs     write cloud_status/jobs_e32_dicp.txt (one job per deployment, run then check) for cloud/run_pool_mem.py.

Run (from the project root; BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e32_di_opp.py run --splits-dir splits/e23_eea2025_fam --data-dir data_e23/eea2025 \
    --out-dir runs/_e32_try_$STAMP/eea2025/dicp/aqs_pm25_cluster_1011_1012 --log-file runs/_e32_try_$STAMP/run.log \
    --datasets aqs_pm25 --schemes cluster --deploy-start 1011 --deploy-end 1012 \
    --cov-ref-dir runs/e23_eea/eea2025/cheap/aqs_pm25_cluster_1011_1012 [--degenerate]
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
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
from types import ModuleType

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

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
import e25_krigvar as kv
import uk_e7
from uk_core import NeighbourTable, neighbour_table
from uk_gate1 import Dataset

__all__ = [
    "ALPHA",
    "GROUP",
    "KAPPA",
    "K_BINS",
    "METHODS",
    "MIN_N",
    "NORM_EPS",
    "PREDICTOR",
    "SCORE",
    "BinInfo",
    "DeployResult",
    "JobSet",
    "Z",
    "bin_quantiles",
    "check_dir",
    "conformal_quantile",
    "conformal_rank",
    "di_bins",
    "di_cqr",
    "di_edges",
    "di_mondrian",
    "di_norm",
    "di_values",
    "job_lines",
    "loo_tables",
    "main",
    "run_one",
    "write_outputs",
    "xauthor",
    "xcheck",
]

logger = logging.getLogger(__name__)

ALPHA = 0.1
KAPPA = 0.25  # DI-normalized floor, fixed in advance (paper section 3.2)
NORM_EPS = 1e-6  # eps of the author's conformal.normalized: g = (kappa + DI) + eps
K_BINS = 5
MIN_N = 15  # bins with fewer calibration pairs use the global quantile
RANK_GUARD = 1e-9  # the author's conformal_rank: ceil((m + 1)(1 - alpha) - 1e-9)
Z = kv.Z  # Phi^-1(1 - alpha / 2), the kriging interval of E25
GROUP = "dicp"
PREDICTOR = "krg"
SCORE = "abs"
METHODS = ("di_norm", "di_mondrian", "di_cqr")
KEY = ["dataset", "scheme", "deploy"]
ENV_THREADS = kv.ENV_THREADS
CODE_FILES = ("e32_di_opp.py", "e25_krigvar.py", "e7_common.py", "e7_assumptions.py", "e7_ours.py", "e10_local.py",
              "e11_dev.py", "e12_ours.py", "e12_splits.py", "uk_core.py", "uk_gate1.py", "uk_e6.py", "uk_e7.py")
FAILURES = ea.FAILURES
DESIGN = "plan/E32_design.md"
DI_BLOCK = 256  # rows of O per block of the pairwise distances
NAN = float("nan")


def site_cov(method: str) -> str:
    """sites.csv column of a method's time coverage (the cheap layout: cov__<predictor>__<method>__<score>)."""
    return f"cov__{PREDICTOR}__{method}__{SCORE}"


# ----------------------------------------------------------------------------- the methods (pure numpy)


def conformal_rank(m: int, alpha: float = ALPHA) -> int:
    """k = ceil((m + 1)(1 - alpha) - 1e-9), the author's guarded rank (conformal.conformal_rank)."""
    return int(np.ceil((m + 1) * (1 - alpha) - RANK_GUARD))


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """The k-th smallest of the m scores, k = conformal_rank(m); the largest when k > m; inf when m = 0.

    The author's conformal.conformal_quantile (np.sort, then index min(k, m) - 1); np.partition gives the same value.

    Args:
        scores: 1-D scores (no NaN).
        alpha: Miscoverage level.

    Returns:
        The quantile.
    """
    a = np.asarray(scores, dtype=np.float64).ravel()
    m = a.size
    if m == 0:
        return math.inf
    k = min(conformal_rank(m, alpha), m)
    return float(np.partition(a, k - 1)[k - 1])


def di_edges(di_units: np.ndarray, k_bins: int = K_BINS) -> np.ndarray:
    """Bin edges: numpy linear quantiles of the units' DI at 0, 1/K, ..., 1, outer edges -inf and +inf."""
    edges = np.quantile(np.asarray(di_units, dtype=np.float64), np.linspace(0, 1, k_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def di_bins(di: np.ndarray, edges: np.ndarray, k_bins: int = K_BINS) -> np.ndarray:
    """Bin of each DI value: clip(digitize(DI, edges) - 1, 0, K - 1) (bins [e_b, e_b+1); beyond the range: top bin)."""
    return np.clip(np.digitize(np.asarray(di, dtype=np.float64), edges) - 1, 0, k_bins - 1)


@dataclass(frozen=True)
class BinInfo:
    """Per-bin numbers of a binned method.

    Attributes:
        edges: (K + 1,) edges (outer ones infinite).
        q: (K,) the quantiles used (after the fallback and the running maximum).
        q_raw: (K,) the quantiles before the running maximum (after the fallback).
        counts: (K,) calibration pairs per bin.
        fallback: (K,) bins that used the global quantile.
        q_global: The global quantile.
    """

    edges: np.ndarray
    q: np.ndarray
    q_raw: np.ndarray
    counts: np.ndarray
    fallback: np.ndarray
    q_global: float


def bin_quantiles(scores: np.ndarray, bins: np.ndarray, edges: np.ndarray, k_bins: int = K_BINS,
                  alpha: float = ALPHA, monotone: bool = True, min_n: int = MIN_N) -> BinInfo:
    """Per-bin conformal quantiles (the author's conformal._di_bin_quantiles after the binning).

    Args:
        scores: (n,) calibration scores.
        bins: (n,) bin of every score.
        edges: The edges (recorded only).
        k_bins: Number of bins.
        alpha: Miscoverage level.
        monotone: Running maximum over the bin index.
        min_n: Bins with fewer scores use the global quantile.

    Returns:
        BinInfo.
    """
    s = np.asarray(scores, dtype=np.float64)
    qg = conformal_quantile(s, alpha)
    q = np.empty(k_bins)
    counts = np.zeros(k_bins, dtype=np.int64)
    fb = np.zeros(k_bins, dtype=bool)
    for b in range(k_bins):
        m = bins == b
        counts[b] = int(m.sum())
        fb[b] = counts[b] < min_n
        q[b] = qg if fb[b] else conformal_quantile(s[m], alpha)
    q_raw = q.copy()
    if monotone:
        q = np.maximum.accumulate(q)
    return BinInfo(edges=edges, q=q, q_raw=q_raw, counts=counts, fallback=fb, q_global=qg)


def di_norm(res_cal: np.ndarray, di_cal: np.ndarray, di_q: np.ndarray, alpha: float = ALPHA, kappa: float = KAPPA,
            eps: float = NORM_EPS) -> tuple[np.ndarray, float]:
    """DI-normalized half-widths (the author's di_normalized -> normalized).

    Args:
        res_cal: (n,) absolute calibration residuals |y - f|.
        di_cal: (n,) DI of each calibration pair.
        di_q: DI of the queries (any shape).
        alpha: Miscoverage level.
        kappa: Floor kappa.
        eps: The eps added to kappa + DI.

    Returns:
        (half, q): half = q ((kappa + DI(x)) + eps), and q.
    """
    s = np.asarray(res_cal, dtype=np.float64) / ((kappa + np.asarray(di_cal, dtype=np.float64)) + eps)
    q = conformal_quantile(s, alpha)
    return q * ((kappa + np.asarray(di_q, dtype=np.float64)) + eps), q


def di_mondrian(res_cal: np.ndarray, di_cal: np.ndarray, di_q: np.ndarray, alpha: float = ALPHA,
                di_units: np.ndarray | None = None, k_bins: int = K_BINS, monotone: bool = True,
                min_n: int = MIN_N) -> tuple[np.ndarray, BinInfo]:
    """DI-Mondrian half-widths (the author's di_mondrian).

    Args:
        res_cal: (n,) absolute calibration residuals.
        di_cal: (n,) DI of each calibration pair.
        di_q: DI of the queries (any shape).
        alpha: Miscoverage level.
        di_units: DI of the calibration units whose quantiles give the edges (one value per station); None: di_cal
            (one unit per pair, as in the author's setting).
        k_bins: Number of bins K.
        monotone: Running maximum.
        min_n: Smallest bin that keeps its own quantile.

    Returns:
        (half, info): half = Q_b of the query's bin.
    """
    edges = di_edges(di_cal if di_units is None else di_units, k_bins)
    info = bin_quantiles(res_cal, di_bins(di_cal, edges, k_bins), edges, k_bins, alpha, monotone, min_n)
    return info.q[di_bins(di_q, edges, k_bins)], info


def di_cqr(qlo_cal: np.ndarray, qhi_cal: np.ndarray, y_cal: np.ndarray, di_cal: np.ndarray, qlo_q: np.ndarray,
           qhi_q: np.ndarray, di_q: np.ndarray, alpha: float = ALPHA, di_units: np.ndarray | None = None,
           k_bins: int = K_BINS, monotone: bool = True, min_n: int = MIN_N
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, BinInfo]:
    """DI-CQR intervals (the author's di_cqr).

    Args:
        qlo_cal: (n,) lower quantile model at the calibration pairs.
        qhi_cal: (n,) upper quantile model at the calibration pairs.
        y_cal: (n,) calibration readings.
        di_cal: (n,) DI of each calibration pair.
        qlo_q: Lower quantile model at the queries.
        qhi_q: Upper quantile model at the queries (same shape).
        di_q: DI of the queries (broadcastable to that shape).
        alpha: Miscoverage level.
        di_units: As di_mondrian.
        k_bins: Number of bins K.
        monotone: Running maximum.
        min_n: Smallest bin that keeps its own quantile.

    Returns:
        (lo, hi, half, info): lo = q_lo - Q_b, hi = q_hi + Q_b, half = (hi - lo) / 2.
    """
    e = np.maximum(np.asarray(qlo_cal, dtype=np.float64) - y_cal, y_cal - np.asarray(qhi_cal, dtype=np.float64))
    edges = di_edges(di_cal if di_units is None else di_units, k_bins)
    info = bin_quantiles(e, di_bins(di_cal, edges, k_bins), edges, k_bins, alpha, monotone, min_n)
    qv = info.q[di_bins(di_q, edges, k_bins)]
    lo = np.asarray(qlo_q, dtype=np.float64) - qv
    hi = np.asarray(qhi_q, dtype=np.float64) + qv
    return lo, hi, (hi - lo) / 2.0, info


def di_values(dist: np.ndarray, obs: np.ndarray, targets: np.ndarray, block: int = DI_BLOCK
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Geographic DI of the stations of O (leave-one-out) and of the targets, against O.

    No matrix over the whole network is formed or factorised: rows of O are taken in blocks.

    Args:
        dist: (n, n) distances (km).
        obs: Stations of O (the fitting set).
        targets: Query stations (not in O).
        block: Rows per block.

    Returns:
        (di_obs, di_t, d1_obs, d1_t, d_bar): DI and nearest distances of O (to the nearest other station of O) and of
        the targets (to the nearest station of O); d_bar = sum over ordered pairs of distinct stations / (n (n - 1)).

    Raises:
        ValueError: If O has fewer than two stations or d_bar is not positive.
    """
    obs = np.asarray(obs, dtype=int)
    targets = np.asarray(targets, dtype=int)
    n = obs.size
    if n < 2:
        raise ValueError("DI needs at least two stations in O")
    total = 0.0
    d1_obs = np.empty(n)
    for b0 in range(0, n, block):
        rows = np.arange(b0, min(n, b0 + block))
        sub = np.array(dist[np.ix_(obs[rows], obs)], dtype=np.float64)
        total += float(sub.sum())
        sub[np.arange(rows.size), rows] = np.inf
        d1_obs[rows] = sub.min(axis=1)
    d_bar = total / (n * (n - 1))
    if not (math.isfinite(d_bar) and d_bar > 0.0):
        raise ValueError(f"mean pairwise distance {d_bar} is not positive")
    d1_t = np.empty(targets.size)
    for b0 in range(0, targets.size, block):
        sl = slice(b0, min(targets.size, b0 + block))
        d1_t[sl] = np.asarray(dist[np.ix_(targets[sl], obs)], dtype=np.float64).min(axis=1)
    return d1_obs / d_bar, d1_t / d_bar, d1_obs, d1_t, d_bar


# ----------------------------------------------------------------------------- one deployment


def loo_tables(dist: np.ndarray, obs: np.ndarray, k_search: int) -> NeighbourTable:
    """Leave-one-out neighbour tables of the stations of O, stacked.

    Row u is neighbour_table(dist, [obs[u]], O minus obs[u], k_search): the table e7_common.unit_residuals builds
    (through _predict_static) for the pseudo-unit of the leave-one-out mask {obs[u]}.

    Args:
        dist: (n, n) distances (km).
        obs: Stations of O.
        k_search: Neighbours kept (cfg.k_krig_search).

    Returns:
        NeighbourTable with |O| rows.
    """
    obs = np.asarray(obs, dtype=int)
    idx: list[np.ndarray] = []
    dd: list[np.ndarray] = []
    for u in range(obs.size):
        ctx = np.setdiff1d(obs, obs[u : u + 1], assume_unique=True)
        tab = neighbour_table(dist, obs[u : u + 1], ctx, k_search)
        idx.append(tab.idx[0])
        dd.append(tab.dist[0])
    return NeighbourTable(idx=np.stack(idx), dist=np.stack(dd))


@dataclass(frozen=True)
class DeployResult:
    """Outputs of one deployment: metrics.csv rows, sites.csv rows, the deploy.csv row, degenerate.csv rows, seconds."""

    metrics: list[dict[str, object]]
    sites: pd.DataFrame
    deploy: dict[str, object]
    degenerate: pd.DataFrame | None = None
    seconds: dict[str, float] = field(default_factory=dict)


def _bin_cols(prefix: str, info: BinInfo) -> dict[str, object]:
    """deploy.csv columns of a binned method: quantiles after and before the running maximum, fallbacks."""
    out: dict[str, object] = {}
    for b in range(info.q.size):
        out[f"q_{prefix}_{b}"] = float(info.q[b])
        out[f"q_{prefix}_raw_{b}"] = float(info.q_raw[b])
    out[f"q_{prefix}_global"] = info.q_global
    out[f"n_fallback_{prefix}"] = int(info.fallback.sum())
    return out


def _method_metrics(abs_t: np.ndarray, keep: np.ndarray, half: np.ndarray, beyond_t: np.ndarray
                    ) -> tuple[dict[str, object], np.ndarray]:
    """uk_e7.evaluate on all targets (cal_ / flag_ dropped), cov_finite, hw_median, coverage beyond / within.

    Args:
        abs_t: (n_times, n_targets) absolute test errors.
        keep: (n_times, n_targets) valid test pairs.
        half: (n_times, n_targets) half-widths.
        beyond_t: (n_targets,) target DI above the largest calibration DI.

    Returns:
        (metrics, time coverage per target).
    """
    met, loc = uk_e7.evaluate(abs_t, keep, half, ALPHA, np.zeros(keep.shape[1], dtype=bool))
    met = {k: v for k, v in met.items() if not k.startswith(("cal_", "flag_"))}
    cov_pair = keep & (np.where(keep, abs_t, 0.0) <= np.where(keep, half, 0.0))
    bey = keep & beyond_t[None, :]
    wit = keep & ~beyond_t[None, :]
    n_b, n_w = int(bey.sum()), int(wit.sum())
    fin = keep & np.isfinite(half)
    n_fin = int(fin.sum())
    met.update({"cov_finite": float((cov_pair & fin).sum() / n_fin) if n_fin else NAN,
                "hw_median": float(np.median(half[keep])) if keep.any() else NAN, "n_pairs_beyond": n_b,
                "cov_beyond": float((cov_pair & bey).sum() / n_b) if n_b else NAN,
                "cov_within": float((cov_pair & wit).sum() / n_w) if n_w else NAN})
    return met, loc


def run_one(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, cov_ref: kv.CovRef, *, verify: bool = True,
            degenerate: bool = False) -> DeployResult:
    """The three methods on one deployment.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings (E7Config with k_u = 100).
        cov_ref: Recorded covariance parameters (the cheap group).
        verify: Recompute the test predictions with e7_common._krige_static and require equality value by value.
        degenerate: Also compute DI-Mondrian with K = 1 and no running maximum (degenerate.csv, acceptance 1).

    Returns:
        DeployResult.

    Raises:
        kv.CovRefError: No usable reference covariance.
        RuntimeError: Predictions differ from e7_common._krige_static, the leave-one-out predictions do not give the
            Split CP residuals, or a valid pair has no kriging variance.
        ValueError: From the LR fit, the sigma floor or the DI.
    """
    sec: dict[str, float] = {}
    t_all = time.perf_counter()
    cov, cov_source = cov_ref.lookup(ds.name, scheme, i)
    unobs, obs, frac, kc = ec.deployment(ds, scheme, i, cfg)
    ts_train, ts_cal, ts_val, ts_test = ec.times(ds, obs, scheme, i, cfg)
    beta = ec.train_lr(ds, obs, ts_train, cfg, (ds.name, scheme, i))
    eps = ec.sigma_floor(ds, obs, ts_train, cfg)
    sec["fit"] = time.perf_counter() - t_all

    # calibration pairs and scores of Split CP (e17_dev.run_one: loo_masks, unit_residuals, scores krg abs)
    t0 = time.perf_counter()
    gm = e12o.loo_masks(obs)
    ur = ec.unit_residuals(ds, obs, gm, np.arange(len(gm)), ts_cal, cfg, beta, cov, eps=eps)
    s_loo = ur.scores(PREDICTOR, "abs")  # (|O|, n_cal) float32, NaN where not a calibration pair
    sec["loo_res"] = time.perf_counter() - t0

    # leave-one-out prediction and kriging variance of the same pairs
    t0 = time.perf_counter()
    kt = ec._krige_table(ds, cov, cfg)
    f_c, _ok_c, var_c, n_sys_c = kv.krige_static_var(ds, ts_cal, loo_tables(ds.dist, obs, cfg.k_krig_search), kt,
                                                      cfg)
    valid_c = ~np.isnan(s_loo.T)  # (n_cal, |O|)
    y_c = ds.values[ts_cal][:, obs]
    res32 = np.where(valid_c, np.abs(y_c - f_c), np.nan).astype(np.float32)
    if not np.array_equal(res32, s_loo.T, equal_nan=True):
        n_diff = int(np.count_nonzero(~((res32 == s_loo.T) | (np.isnan(res32) & np.isnan(s_loo.T)))))
        raise RuntimeError(f"{ds.name} {scheme} #{i}: {n_diff} leave-one-out residuals differ from Split CP's")
    if np.isnan(var_c[valid_c]).any():
        raise RuntimeError(f"{ds.name} {scheme} #{i}: a calibration pair has no kriging variance")
    with np.errstate(invalid="ignore"):
        n_neg_c = int(np.count_nonzero(var_c[valid_c] < 0.0))
    sig_c = np.sqrt(np.maximum(var_c, 0.0))
    sec["loo_var"] = time.perf_counter() - t0

    # test pairs: f and sigma_OK of the hidden targets (as e25_krigvar.run_one)
    t0 = time.perf_counter()
    tab_k = neighbour_table(ds.dist, unobs, obs, cfg.k_krig_search)
    pred, _ok_k, var, n_sys = kv.krige_static_var(ds, ts_test, tab_k, kt, cfg)
    check = "skipped"
    if verify:
        ref, _ = ec._krige_static(ds, ts_test, tab_k, kt, cfg)
        if not np.array_equal(ref, pred):
            raise RuntimeError(f"{ds.name} {scheme} #{i}: {int(np.count_nonzero(ref != pred))} predictions differ "
                               "from e7_common._krige_static")
        check = "identical"
    keep = kv.context_ok(ds, ts_test, unobs, obs, cfg) & ds.valid[ts_test][:, unobs]
    if np.isnan(var[keep]).any():
        raise RuntimeError(f"{ds.name} {scheme} #{i}: a valid test pair has no kriging variance")
    half_k, n_neg = kv.halfwidths(np.where(keep, var, np.nan))  # E25's z sigma_OK
    sig_t = np.sqrt(np.maximum(np.where(keep, var, np.nan), 0.0))  # Z * sig_t is half_k bit for bit
    y = ds.values[ts_test][:, unobs]
    abs_t = np.abs(y - pred)
    sec["test"] = time.perf_counter() - t0

    # DI and the three methods
    t0 = time.perf_counter()
    di_o, di_t, _d1_o, d1_t, d_bar = di_values(ds.dist, obs, unobs)
    cal_units = valid_c.any(axis=0)
    if not cal_units.any():
        raise RuntimeError(f"{ds.name} {scheme} #{i}: no calibration pair")
    di_units = di_o[cal_units]
    di_max = float(di_units.max())
    _rows, cols = np.nonzero(valid_c)
    di_pair = di_o[cols]
    res = s_loo.T[valid_c].astype(np.float64)
    nt_t, n_tg = keep.shape
    half_n, q_n = di_norm(res, di_pair, di_t)
    half_m, info_m = di_mondrian(res, di_pair, di_t, di_units=di_units)
    lo_c, hi_c, half_c, info_c = di_cqr(f_c[valid_c] - Z * sig_c[valid_c], f_c[valid_c] + Z * sig_c[valid_c],
                                        y_c[valid_c].astype(np.float64), di_pair, pred - Z * sig_t,
                                        pred + Z * sig_t, np.broadcast_to(di_t[None, :], (nt_t, n_tg)),
                                        di_units=di_units)
    del lo_c, hi_c
    halves = {"di_norm": np.broadcast_to(half_n[None, :], (nt_t, n_tg)),
              "di_mondrian": np.broadcast_to(half_m[None, :], (nt_t, n_tg)), "di_cqr": half_c}
    beyond_t = di_t > di_max
    sec["methods"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    metrics: list[dict[str, object]] = []
    sites = pd.DataFrame({"dataset": ds.name, "scheme": scheme, "deploy": int(i), "sensor": unobs,
                          "x_km": ds.xy[unobs, 0], "y_km": ds.xy[unobs, 1], "d1_km": d1_t, "di": di_t,
                          "beyond": beyond_t, "bin": di_bins(di_t, info_m.edges), "n_pairs": keep.sum(axis=0)})
    for meth in METHODS:
        met, loc = _method_metrics(abs_t, keep, halves[meth], beyond_t)
        metrics.append({"dataset": ds.name, "scheme": scheme, "deploy": int(i), "predictor": PREDICTOR,
                        "method": meth, "score": SCORE, **met})
        sites[site_cov(meth)] = loc
    met_k, loc_k = uk_e7.evaluate(abs_t, keep, half_k, ALPHA, np.zeros(n_tg, dtype=bool))
    err_t = np.where(keep, abs_t, np.nan)
    sites["q0_krg"] = np.asarray(eo.needed_halfwidth(err_t.T, ALPHA), dtype=np.float64)
    sites[kv.SITE_COV] = loc_k
    v_keep = var[keep]
    n_pairs_beyond = int((keep & beyond_t[None, :]).sum())
    n_keep = int(keep.sum())
    deploy: dict[str, object] = {
        "dataset": ds.name, "scheme": scheme, "deploy": int(i), "n_sensors": int(ds.values.shape[1]),
        "n_unobserved": int(unobs.size), "n_observed": int(obs.size), "frac_target": frac, "k_clusters": kc,
        "n_train_t": int(ts_train.size), "n_cal_t": int(ts_cal.size), "n_val_t": int(ts_val.size),
        "n_test_t": int(ts_test.size), "n_test_pairs": n_keep, "n_cal_pairs": int(res.size),
        "n_cal_stations": int(cal_units.sum()), "sigma2": cov.sigma2, "phi_km": cov.phi_km, "tau2": cov.tau2,
        "cov_source": cov_source, "alpha": ALPHA, "kappa": KAPPA, "norm_eps": NORM_EPS, "k_bins": K_BINS,
        "min_n": MIN_N, "z": Z, "d_bar_km": d_bar, "di_cal_min": float(di_units.min()), "di_cal_max": di_max,
        "di_t_min": float(di_t.min()) if di_t.size else NAN, "di_t_max": float(di_t.max()) if di_t.size else NAN,
        **{f"edge_{b}": float(info_m.edges[b]) for b in range(1, K_BINS)},
        **{f"n_cal_bin_{b}": int(info_m.counts[b]) for b in range(K_BINS)},
        "q_di_norm": q_n, **_bin_cols("mondrian", info_m), **_bin_cols("cqr", info_c),
        "n_inverted_cqr": int((keep & (half_c < 0.0)).sum()), "n_targets_beyond": int(beyond_t.sum()),
        "n_pairs_beyond": n_pairs_beyond, "share_beyond": n_pairs_beyond / n_keep if n_keep else NAN,
        "n_krig_systems_test": n_sys, "n_krig_systems_cal": n_sys_c, "n_var_negative": n_neg,
        "n_var_negative_cal": n_neg_c, "var_min_valid": float(v_keep.min()) if v_keep.size else NAN,
        "var_median_valid": float(np.median(v_keep)) if v_keep.size else NAN,
        "mae_krg": float(abs_t[keep].mean()) if keep.any() else NAN, "e25_cov": met_k["cov"],
        "e25_width_finite": met_k["width_finite"], "e25_is_finite": met_k["is_finite"],
        "e25_hw_median": float(np.median(half_k[keep])) if keep.any() else NAN, "loo_check": "identical",
        "pred_check": check,
    }
    deg = None
    if degenerate:
        _h1, info1 = di_mondrian(res, di_pair, di_t, di_units=di_units, k_bins=1, monotone=False)
        q1 = float(info1.q[0])
        cov1, width1, is1, np1, _kap = e11.evaluate(err_t, keep, np.full(n_tg, q1), ALPHA)
        rank_uk = int(np.ceil((res.size + 1) * (1.0 - ALPHA)))
        deg = pd.DataFrame({"dataset": ds.name, "scheme": scheme, "deploy": int(i), "sensor": unobs, "q_k1": q1,
                            "q_split": e12o.pooled_split_q(s_loo), "n_cal_pairs": int(res.size),
                            "rank_author": conformal_rank(res.size), "rank_split": rank_uk, "cov": cov1,
                            "width": width1, "is": is1, "n_pairs": np1})
    sec["evaluate"] = time.perf_counter() - t0
    sec["total"] = time.perf_counter() - t_all
    logger.info("%s %s #%d |T|=%d |O|=%d cal pairs %d test pairs %d beyond-range targets %d pred %s loo identical "
                "negative var %d/%d cov %s | %.1fs (fit %.1f, loo res %.1f, loo var %.1f, test %.1f, methods %.1f)",
                ds.name, scheme, i, unobs.size, obs.size, res.size, n_keep, int(beyond_t.sum()), check, n_neg,
                n_neg_c, cov_source, sec["total"], sec["fit"], sec["loo_res"], sec["loo_var"], sec["test"],
                sec["methods"])
    return DeployResult(metrics=metrics, sites=sites, deploy=deploy, degenerate=deg, seconds=sec)


# ----------------------------------------------------------------------------- outputs


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write df without index (full precision) to path.tmp, then rename it."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def write_outputs(out_dir: Path, results: Sequence[DeployResult], failures: Sequence[dict[str, object]]) -> None:
    """Write metrics.csv, sites.csv, degenerate.csv, deploy.csv (last: it marks what is done), failures.csv, timing.md.

    Args:
        out_dir: Output directory.
        results: Results of the deployments done.
        failures: One dict per failed deployment (dataset, scheme, deploy, error).
    """
    if failures:
        _write_csv(pd.DataFrame(list(failures), columns=[*KEY, "error"]), out_dir / "failures.csv")
    if not results:
        return
    _write_csv(pd.DataFrame([m for r in results for m in r.metrics]), out_dir / "metrics.csv")
    _write_csv(pd.concat([r.sites for r in results], ignore_index=True), out_dir / "sites.csv")
    degs = [r.degenerate for r in results if r.degenerate is not None]
    if degs:
        _write_csv(pd.concat(degs, ignore_index=True), out_dir / "degenerate.csv")
    _write_csv(pd.DataFrame([r.deploy for r in results]), out_dir / "deploy.csv")
    stages = ("fit", "loo_res", "loo_var", "test", "methods", "evaluate", "total")
    lines = ["| dataset | scheme | deploy | " + " | ".join(f"sec_{k}" for k in stages) + " |",
             "|---|---|---|" + "---|" * len(stages)]
    for r in results:
        d = r.deploy
        lines.append(f"| {d['dataset']} | {d['scheme']} | {d['deploy']} | "
                     + " | ".join(f"{r.seconds.get(k, 0.0):.2f}" for k in stages) + " |")
    (out_dir / "timing.md").write_text("\n".join(lines) + "\n")


def _environment(data_dir: Path, names: Sequence[str]) -> dict[str, object]:
    """Platform, library versions, thread pools and variables, sha256 of the inputs and of the code."""
    inputs = {}
    for name in names:
        path = data_dir / "clean" / f"{name}.npz"
        if path.exists():
            inputs[path.name] = kv._sha256(path)
    pools = [{k: d.get(k) for k in ("user_api", "internal_api", "num_threads", "version")} for d in threadpool_info()]
    np_blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "numpy_blas": f"{np_blas.get('name')} {np_blas.get('version')}",
        "threadpools": pools, "env": {k: os.environ.get(k) for k in ENV_THREADS}, "input_sha256": inputs,
        "code_sha256": {f: kv._sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()},
    }


def _command() -> str:
    """The command line of this process with the thread variables."""
    env = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    return f"{env} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)


def _snapshot(args: argparse.Namespace, cfg: ec.E7Config, ref: kv.CovRef) -> dict[str, object]:
    """config.json: design, methods and settings, reference covariance, splits and data sha256, command, environment."""
    split_files = sorted(p for name in args.datasets for p in Path(args.splits_dir).glob(f"splits_{name}_*.npz"))
    return {
        "e32": {"design": DESIGN, "group": GROUP, "methods": list(METHODS), "score": SCORE, "predictor": PREDICTOR,
                "alpha": ALPHA, "kappa": KAPPA, "norm_eps": NORM_EPS, "k_bins": K_BINS, "min_n": MIN_N,
                "rank": "ceil((n + 1)(1 - alpha) - 1e-9), the largest score when above n", "z": Z,
                "di": "geographic: d1 / mean distance over ordered pairs of distinct stations of O; stations of O "
                "leave-one-out", "bins": "numpy linear quantiles of the calibration stations' DI, outer edges "
                "infinite, running maximum", "quantile_model": "f -+ z sigma_OK (E25)",
                "calibration_pairs": "Split CP (loo_global_sc): unit_residuals of loo_masks(O) on the calibration "
                "times", "author_code": "refs/neighbors/mustafa2026_code (commit 4d56cf2d)",
                "pred_check": "e7_common._krige_static equal value by value", "degenerate": bool(args.degenerate),
                "splits_dir": str(args.splits_dir), "splits_sha256": {p.name: kv._sha256(p) for p in split_files},
                "cov_ref_dir": str(args.cov_ref_dir), "cov_ref_sha256": ref.sha256},
        "config": dataclasses.asdict(cfg),
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": _command(), "environment": _environment(args.data_dir, args.datasets),
    }


def _run(args: argparse.Namespace, ref: kv.CovRef) -> int:
    """Body of the run subcommand: every deployment of the range, the outputs rewritten after each one."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e10.K_U)
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(_snapshot(args, cfg, ref), indent=2, default=str))
    results: list[DeployResult] = []
    failures: list[dict[str, object]] = []
    for name in args.datasets:
        ds = e10.load_dataset(args.data_dir, name, cfg)
        for scheme in args.schemes:
            for i in range(args.deploy_start, args.deploy_end):
                try:
                    results.append(run_one(ds, scheme, i, cfg, ref, verify=not args.no_verify,
                                           degenerate=args.degenerate))
                except FAILURES as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "error": repr(exc)})
                write_outputs(args.out_dir, results, failures)
        del ds
    logger.info("done: %d deployments, %d failures -> %s", len(results), len(failures), args.out_dir)
    return 1 if failures or not results else 0


def _cmd_run(args: argparse.Namespace) -> int:
    """The run subcommand: splits installed, every native thread pool limited to 1 thread."""
    if args.deploy_end <= args.deploy_start:
        raise SystemExit("--deploy-end must exceed --deploy-start")
    try:
        ref = kv.load_cov_ref(args.cov_ref_dir)
    except kv.CovRefError as exc:
        raise SystemExit(f"--cov-ref-dir: {exc}") from exc
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    restore = es.install(args.splits_dir)
    try:
        with threadpool_limits(limits=1):
            return _run(args, ref)
    finally:
        restore()


# ----------------------------------------------------------------------------- check one output directory


def check_dir(out_dir: Path, dataset: str, scheme: str, start: int, end: int) -> list[str]:
    """Problems of one output directory (empty when complete and clean; no value is reported).

    Every deployment of [start, end) has one deploy.csv row and three metrics.csv rows (krg, the three methods, abs),
    sites.csv holds n_unobserved rows per deployment, pred_check and loo_check are "identical", no negative variance
    on a valid test pair, cov_source names a reference file, no failures.csv row.
    """
    probs: list[str] = []
    want = set(range(start, end))
    files = {f: out_dir / f for f in ("metrics.csv", "sites.csv", "deploy.csv")}
    probs += [f"{out_dir}: no {f}" for f, p in files.items() if not p.is_file()]
    if (out_dir / "failures.csv").is_file() and len(pd.read_csv(out_dir / "failures.csv")):
        probs.append(f"{out_dir}: failures.csv has rows")
    if probs:
        return probs
    met, sites, dep = (pd.read_csv(p) for p in files.values())
    dsub = dep[(dep["dataset"].astype(str) == dataset) & (dep["scheme"].astype(str) == scheme)]
    got = dsub["deploy"].astype(int).tolist()
    if sorted(got) != sorted(want) or len(got) != len(set(got)):
        probs.append(f"{out_dir}: deploy.csv deployments {sorted(got)} != {sorted(want)}")
    msub = met[(met["dataset"].astype(str) == dataset) & (met["scheme"].astype(str) == scheme)]
    for i in sorted(want):
        rows = msub[msub["deploy"].astype(int) == i]
        if sorted(rows["method"].astype(str)) != sorted(METHODS) or len(rows) != len(METHODS):
            probs.append(f"{out_dir}: deployment {i}: metrics.csv methods {sorted(rows['method'].astype(str))}")
    if not ((met["predictor"] == PREDICTOR) & (met["score"] == SCORE)).all():
        probs.append(f"{out_dir}: metrics.csv has rows other than {PREDICTOR} {SCORE}")
    n_sites = sites.groupby("deploy").size()
    for r in dep.itertuples(index=False):
        if int(n_sites.get(int(r.deploy), 0)) != int(r.n_unobserved):
            probs.append(f"{out_dir}: deployment {r.deploy}: sites.csv rows != n_unobserved")
        for col in ("pred_check", "loo_check"):
            if str(getattr(r, col)) != "identical":
                probs.append(f"{out_dir}: deployment {r.deploy}: {col} {getattr(r, col)}")
        if int(r.n_var_negative) != 0:
            probs.append(f"{out_dir}: deployment {r.deploy}: {int(r.n_var_negative)} negative test variances")
        src = str(r.cov_source)
        if src in ("", "nan", "local"):
            probs.append(f"{out_dir}: deployment {r.deploy}: covariance not from a reference ({src})")
    return probs


# ----------------------------------------------------------------------------- cross-check with other groups


def _rows_of(df: pd.DataFrame, key: tuple[str, str, int]) -> pd.DataFrame:
    """Rows of one deployment (empty frame when df is empty)."""
    if df.empty:
        return df
    return df[(df["dataset"].astype(str) == key[0]) & (df["scheme"].astype(str) == key[1])
              & (df["deploy"].astype(int) == key[2])]


def _rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Largest |a - b| / max(|b|, 1e-300) (0 where both are NaN, inf where only one is)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    both = np.isnan(a) & np.isnan(b)
    one = np.isnan(a) ^ np.isnan(b)
    with np.errstate(invalid="ignore"):
        d = np.where(both, 0.0, np.abs(a - b) / np.maximum(np.abs(b), 1e-300))
    d = np.where(one, np.inf, d)
    return float(np.max(d)) if d.size else 0.0


def _abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Largest |a - b| (0 where both are NaN, inf where only one is)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    both = np.isnan(a) & np.isnan(b)
    with np.errstate(invalid="ignore"):
        d = np.where(both, 0.0, np.abs(a - b))
    d = np.where(np.isnan(a) ^ np.isnan(b), np.inf, d)
    return float(np.max(d)) if d.size else 0.0


@dataclass
class _Worst:
    """Largest differences seen over the deployments of an xcheck."""

    vals: dict[str, float] = field(default_factory=dict)

    def add(self, name: str, v: float) -> float:
        """Record v under name (keeps the largest) and return it."""
        self.vals[name] = max(self.vals.get(name, 0.0), v) if math.isfinite(v) else math.inf
        return v


def xcheck(dicp: Sequence[Path], ref: Sequence[Path], krigvar: Sequence[Path] = (), cheap: Sequence[Path] = (),
           q0_rtol: float = 1e-9, e25_rtol: float = 1e-12, mae_atol: float = 1e-12, deg_atol: float = 1e-9
           ) -> tuple[list[str], bool]:
    """Compare this group's deployments with GapCal's outputs, E25 and the cheap group.

    Per deployment: against e17fam targets.csv (base krg) the target set, the valid pairs per target, n_test and q0
    (relative <= q0_rtol; written with 10 significant digits); against E25 (krigvar: deploy.csv, metrics.csv krig_int,
    sites.csv) n_test_pairs, the target set and valid pairs, and mae_krg, var_min_valid, var_median_valid, the kriging
    interval's cov, width_finite, is_finite, hw_median and per-target q0_krg and coverage (relative <= e25_rtol): f
    and sigma of the test pairs through every value E25 stored; against cheap mae_krg (<= mae_atol); with
    degenerate.csv, per target |cov|, |width|, |is| of DI-Mondrian K = 1 without running maximum against e17fam's
    loo_global_sc (the gate, design acceptance 1, is |cov| and |width| <= deg_atol; |is| is reported), and how many
    values differ once written with %.10g as e17fam writes them.

    Returns:
        (lines, ok); no coverage or interval value is printed, only counts and largest differences.
    """
    dd = kv._block_dirs(dicp, "deploy.csv")
    d_dep, d_sites = kv._read_all(dd, "deploy.csv"), kv._read_all(dd, "sites.csv")
    d_deg = kv._read_all(dd, "degenerate.csv")
    rd = kv._block_dirs(ref, "targets.csv")
    r_dep = kv._read_all(rd, "deploy.csv")
    r_t = pd.concat([pd.read_csv(d / "targets.csv", dtype={"cov": str, "width": str, "is": str}) for d in rd],
                    ignore_index=True) if rd else pd.DataFrame()
    if len(r_t):
        r_t = r_t[r_t["base"].astype(str) == PREDICTOR]
    kd = kv._block_dirs(krigvar, "deploy.csv") if krigvar else []
    k_dep, k_sites, k_met = (kv._read_all(kd, f) for f in ("deploy.csv", "sites.csv", "metrics.csv"))
    cd = kv._block_dirs(cheap, "deploy.csv") if cheap else []
    c_dep = kv._read_all(cd, "deploy.csv")
    lines: list[str] = []
    ok = bool(len(d_dep))
    w = _Worst()
    for r in d_dep.sort_values(KEY).itertuples(index=False):
        key = (str(r.dataset), str(r.scheme), int(r.deploy))
        ms = _rows_of(d_sites, key).set_index("sensor")
        bits: list[str] = []
        good = True
        rt = _rows_of(r_t, key)
        if rt.empty:
            bits.append("e17fam missing")
            good = False
        else:
            per = rt.groupby("sensor").agg(n_pairs=("n_pairs", "nunique"), n=("n_pairs", "first"),
                                           q0n=("q0", "nunique"), q0=("q0", "first"))
            same_t = set(per.index.astype(int)) == set(ms.index.astype(int))
            same_p = same_t and bool((per["n_pairs"] == 1).all()) and bool(
                (per["n"].astype(int) == ms.loc[per.index, "n_pairs"].astype(int)).all())
            rdep = _rows_of(r_dep, key)
            same_n = len(rdep) == 1 and int(rdep["n_test"].iloc[0]) == int(r.n_test_t)
            rel = w.add("q0 vs e17fam (rel)", _rel_diff(ms.loc[per.index, "q0_krg"], per["q0"])) if same_t \
                else math.inf
            good &= same_t and same_p and same_n and rel <= q0_rtol
            bits.append(f"e17fam: targets {'same' if same_t else 'DIFFER'}, pairs {'same' if same_p else 'DIFFER'}, "
                        f"n_test {'same' if same_n else 'DIFFER'}, q0 rel {rel:.2e}")
            dg = _rows_of(d_deg, key)
            if len(dg):
                lg = rt[rt["variant"].astype(str) == "loo_global_sc"].set_index("sensor")
                dg = dg.set_index("sensor")
                same_dt = set(lg.index.astype(int)) == set(dg.index.astype(int))
                if not same_dt:
                    bits.append("degenerate: target set DIFFERS")
                    good = False
                else:
                    gaps = []
                    n_str = 0
                    for c in ("cov", "width", "is"):
                        mine = dg.loc[lg.index, c].to_numpy(dtype=np.float64)
                        theirs = lg[c].to_numpy(dtype=np.float64)
                        gaps.append(w.add(f"degenerate {c} (abs)", _abs_diff(mine, theirs)))
                        n_str += int(sum(f"{a:.10g}" != t for a, t in zip(mine, lg[c].astype(str), strict=True)))
                    w.add("degenerate values differing at %.10g", float(n_str))
                    good &= max(gaps[:2]) <= deg_atol  # design acceptance 1: coverage and width; is reported
                    bits.append(f"degenerate vs loo_global_sc: |cov| {gaps[0]:.2e}, |width| {gaps[1]:.2e}, "
                                f"|is| {gaps[2]:.2e}, differing at %.10g {n_str}, rank author/split "
                                f"{int(dg['rank_author'].iloc[0])}/{int(dg['rank_split'].iloc[0])}")
        if kd:
            kdp, ks = _rows_of(k_dep, key), _rows_of(k_sites, key).set_index("sensor")
            km = _rows_of(k_met, key)
            km = km[km["method"].astype(str) == kv.METHOD]
            if len(kdp) != 1 or len(km) != 1:
                bits.append("E25 missing")
                good = False
            else:
                same_t = set(ks.index.astype(int)) == set(ms.index.astype(int))
                same_np = same_t and int(kdp["n_test_pairs"].iloc[0]) == int(r.n_test_pairs) and bool(
                    (ks.loc[ms.index, "n_pairs"].astype(int).to_numpy() == ms["n_pairs"].astype(int).to_numpy()).all())
                pairs = [("mae_krg", kdp["mae_krg"], r.mae_krg), ("var_min_valid", kdp["var_min_valid"],
                                                                   r.var_min_valid),
                         ("var_median_valid", kdp["var_median_valid"], r.var_median_valid),
                         ("cov", km["cov"], r.e25_cov), ("width_finite", km["width_finite"], r.e25_width_finite),
                         ("is_finite", km["is_finite"], r.e25_is_finite), ("hw_median", km["hw_median"],
                                                                            r.e25_hw_median)]
                rels = [w.add(f"E25 {n} (rel)", _rel_diff([mine], theirs.to_numpy())) for n, theirs, mine in pairs]
                if same_t:
                    rels.append(w.add("E25 q0_krg (rel)", _rel_diff(ms["q0_krg"], ks.loc[ms.index, "q0_krg"])))
                    rels.append(w.add("E25 target coverage (rel)",
                                      _rel_diff(ms[kv.SITE_COV], ks.loc[ms.index, kv.SITE_COV])))
                worst = max(rels) if rels else math.inf
                good &= same_t and same_np and worst <= e25_rtol
                bits.append(f"E25: targets {'same' if same_t else 'DIFFER'}, pairs {'same' if same_np else 'DIFFER'}, "
                            f"largest rel diff {worst:.2e}")
        if cd:
            cdp = _rows_of(c_dep, key)
            if len(cdp) != 1:
                bits.append("cheap missing")
                good = False
            else:
                dm = w.add("cheap mae_krg (abs)", abs(float(cdp["mae_krg"].iloc[0]) - float(r.mae_krg)))
                good &= dm <= mae_atol
                bits.append(f"cheap |mae_krg diff| {dm:.2e}")
        ok &= good
        lines.append(f"{key[0]} {key[1]} #{key[2]}: {'; '.join(bits)} -> {'OK' if good else 'FAIL'}")
    lines.append(f"{len(d_dep)} deployments; largest: " + ", ".join(f"{k} {v:.2e}" for k, v in w.vals.items())
                 + f" -> {'OK' if ok else 'FAIL'}")
    return lines, ok


# ----------------------------------------------------------------------------- the author's code (acceptance 3)


def _load_by_path(path: Path, name: str) -> ModuleType:
    """Load a module from a file path with importlib (its directory is not put on sys.path)."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gap(a: Sequence[np.ndarray], b: Sequence[np.ndarray]) -> float:
    """Largest |a_j - b_j| over paired arrays (inf where the NaN / inf patterns differ)."""
    out = 0.0
    for x, y in zip(a, b, strict=True):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.shape != y.shape or not np.array_equal(np.isfinite(x), np.isfinite(y)):
            return math.inf
        fin = np.isfinite(x)
        if not np.array_equal(x[~fin], y[~fin], equal_nan=True):
            return math.inf
        if fin.any():
            out = max(out, float(np.max(np.abs(x[fin] - y[fin]))))
    return out


def xauthor(author_dir: Path, n_cases: int = 300, seed: int = 20261125, tol: float = 1e-12) -> tuple[list[str], bool]:
    """The author's di_normalized, di_mondrian, di_cqr, conformal_quantile and dissimilarity_index against ours.

    Random small arrays only (the author's experiments are not run). Calibration sizes 3-400 (bins below min_n = 15
    use the global quantile), K in {1, 2, 3, 5, 8}, monotone or not, ties in the DI, queries beyond both ends of the
    calibration range, CQR scores with negative corrections. Every calibration point is its own unit here (the
    author's setting); our runs pass the station DIs as di_units. DI: points in the plane with both columns scaled to
    the same standard deviation over the fitting set, so the author's standardisation scales every distance by one
    common factor, which cancels in d1 / D_bar.

    Args:
        author_dir: Directory holding the author's conformal.py and aoa.py.
        n_cases: Random cases per function.
        seed: Generator seed.
        tol: Largest allowed absolute difference.

    Returns:
        (lines, ok).
    """
    cf = _load_by_path(Path(author_dir) / "conformal.py", "mustafa2026_conformal")
    aoa = _load_by_path(Path(author_dir) / "aoa.py", "mustafa2026_aoa")
    rng = np.random.default_rng(seed)
    worst = {"conformal_quantile": 0.0, "di_normalized": 0.0, "di_mondrian": 0.0, "di_cqr": 0.0,
             "dissimilarity_index": 0.0}
    counts = dict.fromkeys(worst, 0)
    fallback_seen = beyond_seen = inverted_seen = 0
    for c in range(n_cases):
        n = int(rng.choice([3, 9, 14, 19, 29, 40, 99, 157, 400]))
        nq = int(rng.integers(1, 60))
        k_bins = int(rng.choice([1, 2, 3, 5, 8]))
        mono = bool(rng.integers(0, 2))
        min_n = int(rng.choice([1, 15]))
        di_cal = rng.gamma(2.0, 0.3, n)
        if c % 3 == 0:
            di_cal = np.round(di_cal, 1)  # ties
        di_q = np.concatenate([rng.uniform(-0.1, 1.5 * float(di_cal.max()) + 0.1, nq - 1), [di_cal.max() * 2.0]])
        mu_cal = rng.normal(0.0, 3.0, n)
        y_cal = mu_cal + rng.normal(0.0, 1.0, n) * (0.5 + di_cal)
        mu_q = rng.normal(0.0, 3.0, nq)
        s = np.abs(y_cal - mu_cal)
        worst["conformal_quantile"] = max(worst["conformal_quantile"], _gap(
            [np.array([cf.conformal_quantile(s, ALPHA)])], [np.array([conformal_quantile(s, ALPHA)])]))
        counts["conformal_quantile"] += 1
        lo, hi, half = cf.di_normalized(mu_cal, y_cal, di_cal, mu_q, di_q, ALPHA)
        h, _q = di_norm(s, di_cal, di_q)
        worst["di_normalized"] = max(worst["di_normalized"], _gap([lo, hi, half], [mu_q - h, mu_q + h, h]))
        counts["di_normalized"] += 1
        lo, hi, half, cnt = cf.di_mondrian(mu_cal, y_cal, di_cal, mu_q, di_q, ALPHA, K=k_bins, monotone=mono,
                                           min_n=min_n, return_info=True)
        h, info = di_mondrian(s, di_cal, di_q, k_bins=k_bins, monotone=mono, min_n=min_n)
        g = _gap([lo, hi, half, np.asarray(cnt, dtype=np.float64)], [mu_q - h, mu_q + h, h, info.counts])
        worst["di_mondrian"] = max(worst["di_mondrian"], g)
        counts["di_mondrian"] += 1
        fallback_seen += int(info.fallback.any())
        beyond_seen += int((di_q > di_cal.max()).any())
        sig_cal = rng.uniform(0.2, 3.0, n)
        sig_q = rng.uniform(0.05, 3.0, nq)
        qlo_cal, qhi_cal = mu_cal - Z * sig_cal, mu_cal + Z * sig_cal
        qlo_q, qhi_q = mu_q - Z * sig_q, mu_q + Z * sig_q
        lo, hi, half, cnt = cf.di_cqr(qlo_cal, qhi_cal, y_cal, di_cal, qlo_q, qhi_q, di_q, ALPHA, K=k_bins,
                                      monotone=mono, min_n=min_n, return_info=True)
        lo2, hi2, h2, info2 = di_cqr(qlo_cal, qhi_cal, y_cal, di_cal, qlo_q, qhi_q, di_q, k_bins=k_bins,
                                     monotone=mono, min_n=min_n)
        worst["di_cqr"] = max(worst["di_cqr"], _gap([lo, hi, half, np.asarray(cnt, dtype=np.float64)],
                                                    [lo2, hi2, h2, info2.counts]))
        counts["di_cqr"] += 1
        inverted_seen += int((h2 < 0).any())
        # DI: fitting set and queries in the plane, columns scaled to unit sd over the fitting set
        n_fit = int(rng.integers(2, 60))
        pts = rng.normal(0.0, 1.0, (n_fit + nq, 2)) * rng.uniform(0.5, 5.0, 2)
        pts = pts / pts[:n_fit].std(axis=0)
        dist = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
        di_qa, di_fa, _thr = aoa.dissimilarity_index(pts[:n_fit], pts[n_fit:])
        di_o, di_t, _d1o, _d1t, _db = di_values(dist, np.arange(n_fit), np.arange(n_fit, n_fit + nq),
                                                block=int(rng.integers(1, 9)))
        worst["dissimilarity_index"] = max(worst["dissimilarity_index"], _gap([di_fa, di_qa], [di_o, di_t]))
        counts["dissimilarity_index"] += 1
    lines = [(f"author code: {Path(author_dir)} (conformal.py sha256 "
              f"{kv._sha256(Path(author_dir) / 'conformal.py')}, aoa.py sha256 "
              f"{kv._sha256(Path(author_dir) / 'aoa.py')})"),
             (f"cases {n_cases}, seed {seed}; cases with a fallback bin {fallback_seen}, with queries beyond the "
              f"calibration DI {beyond_seen}, with an inverted DI-CQR interval {inverted_seen}")]
    ok = True
    for name, v in worst.items():
        good = v <= tol
        ok &= good
        lines.append(f"{name}: {counts[name]} cases, largest |difference| {v:.3e} -> {'OK' if good else 'FAIL'}")
    lines.append(f"all within {tol:g}: {'OK' if ok else 'FAIL'}")
    return lines, ok


# ----------------------------------------------------------------------------- job list


@dataclass(frozen=True)
class JobSet:
    """Deployments of one data group (one job per deployment).

    Attributes:
        label: Data group under runs/e32_dicp (y2024, y2022, aurn2024, eea2024, eea2025).
        data_dir: Data directory.
        splits_dir: Splits directory (that of GapCal's e17fam run of the same deployments).
        dataset: Dataset name.
        first: First deployment.
        end: End of the deployments (exclusive).
        cov_ref: Cheap group directory with the recorded covariance.
    """

    label: str
    data_dir: str
    splits_dir: str
    dataset: str
    first: int
    end: int
    cov_ref: str


SCHEME = "cluster"
JOB_SETS: tuple[JobSet, ...] = (
    JobSet("eea2024", "data_e23/eea2024", "splits/e23_eea2024_fam", "aqs_pm25", 1000, 1023,
           "runs/e23_eea/eea2024/cheap"),
    JobSet("eea2025", "data_e23/eea2025", "splits/e23_eea2025_fam", "aqs_pm25", 1000, 1023,
           "runs/e23_eea/eea2025/cheap"),
    JobSet("y2024", "data_e17/y2024", "splits/e17_conf_y2024_fam", "aqs_pm25", 1000, 1046, "runs/e17_conf/y2024/cheap"),
    JobSet("y2022", "data_e17/y2022", "splits/e17_conf_y2022_fam", "aqs_pm25", 1000, 1042, "runs/e17_conf/y2022/cheap"),
    JobSet("aurn2024", "data_e17/aurn2024", "splits/e17_conf_aurn2024_fam", "aurn_pm25", 1000, 1012,
           "runs/e17_conf/aurn2024/cheap"),
)
OUT_ROOT = "runs/e32_dicp"
LOG_PREFIX = "logs/e32_dicp_"
PY = ".venv/bin/python -I code/e32_di_opp.py"


def job_lines(sets: Sequence[JobSet] = JOB_SETS, root: Path = _ROOT) -> list[str]:
    """Lines "<id>\\t<class>\\t<command>": run then check, one deployment per job, --cov-ref-dir the cheap block.

    The sets are interleaved (one deployment of each set in turn), so a memory budget that fits one EEA job beside an
    AQS job keeps every slot busy.
    """
    out: list[str] = []
    cache: dict[str, kv.CovRef | None] = {}
    n_max = max(js.end - js.first for js in sets)
    order = [(js, js.first + k) for k in range(n_max) for js in sets if js.first + k < js.end]
    for js, a in order:
        b = a + 1
        stem = f"{js.dataset}_{SCHEME}_{a}_{b}"
        out_dir = f"{OUT_ROOT}/{js.label}/{GROUP}/{stem}"
        rng = f"--deploy-start {a} --deploy-end {b}"
        cref = kv._ref_block(root, js.cov_ref, js.dataset, SCHEME, a, b, cache)
        cmd = (f"{PY} run --splits-dir {js.splits_dir} --data-dir {js.data_dir} --out-dir {out_dir} "
               f"--log-file {LOG_PREFIX}{js.label}_{stem}.log --datasets {js.dataset} --schemes {SCHEME} {rng} "
               f"--cov-ref-dir {cref} ${{POOL_RESUME:-}} && {PY} check --out-dir {out_dir} "
               f"--dataset {js.dataset} --scheme {SCHEME} {rng}")
        out.append(f"e32_{js.label}_{stem}\te32_{js.label}\t{cmd}")
    return out


def _check_sets(root: Path, sets: Sequence[JobSet] = JOB_SETS) -> list[str]:
    """Problems of the job sets: data, splits and e17fam outputs present; every deployment has one usable reference
    covariance; the deployments are those of admin_units.csv when the splits directory has one."""
    probs: list[str] = []
    for js in sets:
        if not (root / js.data_dir / "clean" / f"{js.dataset}.npz").is_file():
            probs.append(f"{js.label}: no data file")
        sp = root / js.splits_dir
        if not any(sp.glob(f"splits_{js.dataset}_{SCHEME}_*.npz")):
            probs.append(f"{js.label}: no splits in {sp}")
        units = sp / "admin_units.csv"
        if units.is_file():
            u = pd.read_csv(units)
            want = set(u.loc[u["dataset"].astype(str) == js.dataset, "deploy"].astype(int))
            if want != set(range(js.first, js.end)):
                probs.append(f"{js.label}: {js.end - js.first} deployments != admin_units.csv {len(want)}")
        try:
            ref = kv.load_cov_ref(root / js.cov_ref)
        except kv.CovRefError as exc:
            probs.append(str(exc))
            continue
        for i in range(js.first, js.end):
            try:
                ref.lookup(js.dataset, SCHEME, i)
            except kv.CovRefError as exc:
                probs.append(str(exc))
    return probs


# ----------------------------------------------------------------------------- CLI


def _cmd_check(args: argparse.Namespace) -> int:
    """The check subcommand: prints OK or the problems; exit 0 / 1."""
    probs = check_dir(args.out_dir, args.dataset, args.scheme, args.deploy_start, args.deploy_end)
    sys.stdout.write("".join(f"{p}\n" for p in probs) if probs else f"OK {args.out_dir}\n")
    return 1 if probs else 0


def _emit(lines: list[str], out: Path | None) -> None:
    """Print the lines and append them to out (if given)."""
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as fh:
            fh.write(text)


def _cmd_xcheck(args: argparse.Namespace) -> int:
    """The xcheck subcommand: one line per deployment and a summary; exit 0 / 1."""
    lines, ok = xcheck(args.dicp, args.ref, args.krigvar or (), args.cheap or (), args.q0_rtol, args.e25_rtol,
                       args.mae_atol, args.deg_atol)
    _emit(lines, args.out)
    return 0 if ok else 1


def _cmd_xauthor(args: argparse.Namespace) -> int:
    """The xauthor subcommand; exit 0 / 1."""
    lines, ok = xauthor(args.author_dir, args.cases, args.seed, args.tol)
    _emit(lines, args.out)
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
    run = sub.add_parser("run", help="the three methods on the stored splits")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--splits-dir", type=Path, required=True, help="directory of e12_splits.py dump files")
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", required=True, choices=list(e10.DATASETS))
    run.add_argument("--schemes", nargs="+", required=True, choices=list(e10.SCHEMES))
    run.add_argument("--deploy-start", type=int, required=True)
    run.add_argument("--deploy-end", type=int, required=True, help="exclusive")
    run.add_argument("--cov-ref-dir", type=Path, required=True,
                     help="cheap block directory (or its group directory) whose deploy.csv gives the covariance")
    run.add_argument("--no-verify", action="store_true", help="skip the check against e7_common._krige_static")
    run.add_argument("--degenerate", action="store_true",
                     help="also write degenerate.csv (DI-Mondrian K = 1, no running maximum; acceptance 1)")
    run.add_argument("--resume", action="store_true", help="allow an existing --out-dir (everything is recomputed)")
    run.set_defaults(func=_cmd_run)
    chk = sub.add_parser("check", help="completeness of one output directory")
    chk.add_argument("--out-dir", type=Path, required=True)
    chk.add_argument("--dataset", required=True)
    chk.add_argument("--scheme", required=True)
    chk.add_argument("--deploy-start", type=int, required=True)
    chk.add_argument("--deploy-end", type=int, required=True)
    chk.set_defaults(func=_cmd_check)
    xc = sub.add_parser("xcheck", help="against e17fam, E25 and the cheap group")
    xc.add_argument("--dicp", type=Path, nargs="+", required=True, help="dicp block directories or parents")
    xc.add_argument("--ref", type=Path, nargs="+", required=True, help="e17fam block directories or parents")
    xc.add_argument("--krigvar", type=Path, nargs="+", default=None, help="E25 krigvar block directories or parents")
    xc.add_argument("--cheap", type=Path, nargs="+", default=None, help="cheap block directories or parents")
    xc.add_argument("--q0-rtol", type=float, default=1e-9)
    xc.add_argument("--e25-rtol", type=float, default=1e-12)
    xc.add_argument("--mae-atol", type=float, default=1e-12)
    xc.add_argument("--deg-atol", type=float, default=1e-9)
    xc.add_argument("--out", type=Path, default=None, help="append the lines to this file")
    xc.set_defaults(func=_cmd_xcheck)
    xa = sub.add_parser("xauthor", help="the author's functions against ours on random arrays")
    xa.add_argument("--author-dir", type=Path, required=True, help="directory with the author's conformal.py, aoa.py")
    xa.add_argument("--cases", type=int, default=300)
    xa.add_argument("--seed", type=int, default=20261125)
    xa.add_argument("--tol", type=float, default=1e-12)
    xa.add_argument("--out", type=Path, default=None, help="append the lines to this file")
    xa.set_defaults(func=_cmd_xauthor)
    jb = sub.add_parser("jobs", help="write the job list for cloud/run_pool_mem.py")
    jb.add_argument("--out", type=Path, default=Path("cloud_status/jobs_e32_dicp.txt"))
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
