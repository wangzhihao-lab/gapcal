"""E7 opponents: spatial and group/conditional conformal baselines on plain arrays.

Every entry point takes NumPy arrays (residuals, sensor positions, times, configuration
features, distances, working-covariance parameters) and returns half-widths or intervals.
Nothing here reads data files or imports ``e7_common.py``. Specifications:
``plan/E7_design.md`` section 4.1 (column "choices made by the authors"), ``plan/E7_specs_spatialCP.md``
and ``plan/E7_specs_group_conditional.md``.

Conventions
-----------
* Observed sensors (the set O of one deployment) are referred to by their position
  0..n_obs-1 in the observed-set arrays ("O-local index"); targets (the set T) by their
  position 0..n_target-1. Distances are in km; ``alpha`` is the miscoverage level.
* A half-width of ``+inf`` is an unbounded interval (counted as covering, reported apart).
* Pooled methods (GeoCP, OmniST, ClusterCP, CondConf) take absolute residuals of one base
  predictor; LSCP-JX takes signed residuals.

Entry points
------------
GeoCP (Lou et al., Algorithm 1 and Appendix C)
    ``geocp_halfwidths``, ``geocp_select_bandwidth``
OmniST Mondrian groups (Vashishtha, p.7)
    ``omnist_mondrian``
ClusterCP (Kim et al., Algorithm 2)
    ``cluster_cp``
CondConf (Gibbs, Cherian and Candes, (4.2), (4.3), Algorithm 1)
    ``stratified_time_sample``, ``condconf_basis``, ``condconf_thresholds``
LSCP-JX (Jiang and Xie, Algorithm 1) with a Meinshausen quantile forest
    ``sorted_neighbours``, ``neighbour_residual_features``, ``qrf_fit``, ``qrf_weights``,
    ``qrf_quantiles``, ``lscp_jx_intervals``, ``lscp_jx_fit``, ``lscp_jx_predict``, ``lscp_jx``
Snapshot kriging family: Sequential Whitening (Sen, Algorithm 1), split GSCP (Sen (4)(5)),
sLSCP (Mao (12)(13), Sen's split version), naive split (Sen (1))
    ``CovParams``, ``snapshot_geometry``, ``random_fit_cal_split``, ``sw_snapshot``,
    ``gscp_snapshot``, ``slscp_snapshot``, ``naive_snapshot``, ``snapshot_all``,
    ``sw_calibration_scores``, ``sw_target_intervals``, ``gscp_calibration_scores``,
    ``gscp_target_intervals``, ``pooled_threshold``, ``slscp_select_eta``

Imported by the E7 driver and by ``code/e7_opponents_bench.py``; not run on its own.
"""

from __future__ import annotations

import logging
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import linprog
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor

# isort: split
from uk_core import geocp_quantiles, split_conformal_q

__all__ = [
    "GEOCP_BANDWIDTH_MULTIPLIERS",
    "SLSCP_ETA_MULTIPLIERS",
    "ClusterCalibration",
    "CondConfResult",
    "CovParams",
    "GroupCalibration",
    "LSCPJXModel",
    "LSCPJXResult",
    "QRFModel",
    "SnapshotGeometry",
    "SnapshotIntervals",
    "cluster_cp",
    "condconf_basis",
    "condconf_thresholds",
    "geocp_halfwidths",
    "geocp_select_bandwidth",
    "gscp_calibration_scores",
    "gscp_snapshot",
    "gscp_target_intervals",
    "interval_score",
    "lscp_jx",
    "lscp_jx_fit",
    "lscp_jx_intervals",
    "lscp_jx_predict",
    "naive_snapshot",
    "neighbour_residual_features",
    "omnist_mondrian",
    "pooled_threshold",
    "qrf_fit",
    "qrf_quantiles",
    "qrf_weights",
    "random_fit_cal_split",
    "slscp_select_eta",
    "slscp_snapshot",
    "snapshot_all",
    "snapshot_geometry",
    "sorted_neighbours",
    "stable_seed",
    "stratified_time_sample",
    "sw_calibration_scores",
    "sw_snapshot",
    "sw_target_intervals",
]

logger = logging.getLogger(__name__)

GEOCP_BANDWIDTH_MULTIPLIERS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SLSCP_ETA_MULTIPLIERS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)

_ETA_EPS = 1e-6  # dual value counted as 1 - alpha when within this of it (HiGHS tolerance 1e-7)
_QUANTILE_SLACK = 1e-10  # rounding slack of cumulative QRF weights
_JITTER = 1e-9  # relative diagonal jitter of the working covariance
_NU_FLOOR = 1e-12  # relative floor on kriging variances


def stable_seed(*parts: object) -> int:
    """Process-independent seed from the given parts (crc32, never hash()).

    Args:
        *parts: Values joined with "|" before hashing.

    Returns:
        Seed in [0, 2**32).
    """
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2**32


def interval_score(abs_resid: np.ndarray, half: np.ndarray, alpha: float) -> np.ndarray:
    """Winkler interval score of symmetric intervals, 2h + (2/alpha)(|r| - h)_+.

    Args:
        abs_resid: Absolute residuals |y - centre|.
        half: Half-widths (broadcast against abs_resid); +inf gives +inf.
        alpha: Miscoverage level.

    Returns:
        Interval scores, same shape as the broadcast inputs.
    """
    with np.errstate(invalid="ignore"):
        return 2.0 * half + (2.0 / alpha) * np.maximum(abs_resid - half, 0.0)


# --------------------------------------------------------------------------------------------
# GeoCP
# --------------------------------------------------------------------------------------------


def geocp_halfwidths(
    cal_scores: np.ndarray,
    cal_sensor: np.ndarray,
    dist_query: np.ndarray,
    bandwidth_km: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GeoCP half-widths of both variants (wraps ``uk_core.geocp_quantiles``).

    Args:
        cal_scores: Absolute calibration residuals of the pool, shape (n_cal,), any order.
        cal_sensor: O-local index of the sensor of each residual, shape (n_cal,).
        dist_query: Distances in km from each query location (a target) to every observed
            sensor, shape (n_query, n_obs).
        bandwidth_km: Gaussian bandwidth b; weight exp(-0.5 (d / b)^2).
        alpha: Miscoverage level.

    Returns:
        Tuple (q_alg1, q_atom), each (n_query,): Algorithm 1 (weights normalised over the
        calibration residuals, always finite) and Appendix C (the query keeps weight K(0) = 1;
        +inf where the calibration weights cannot reach 1 - alpha).
    """
    s = np.asarray(cal_scores, dtype=float)
    loc = np.asarray(cal_sensor, dtype=int)
    order = np.argsort(s, kind="stable")
    return geocp_quantiles(s[order], loc[order], np.asarray(dist_query, dtype=float), bandwidth_km, alpha)


def _choose_by_coverage_then_score(grid: list[dict[str, float]], name: str, alpha: float) -> float:
    """Among rows with validation coverage >= 1 - alpha the smallest interval score, else max coverage."""
    ok = [r for r in grid if r[f"{name}_val_cov"] >= 1.0 - alpha]
    if ok:
        best = min(ok, key=lambda r: (r[f"{name}_val_is"], -r["bandwidth_km"]))
    else:
        best = max(grid, key=lambda r: (r[f"{name}_val_cov"], r["bandwidth_km"]))
    return float(best["bandwidth_km"])


def geocp_select_bandwidth(
    cal_scores: np.ndarray,
    cal_sensor: np.ndarray,
    dist_oo: np.ndarray,
    nn_median_km: float,
    alpha: float,
    multipliers: Sequence[float] = GEOCP_BANDWIDTH_MULTIPLIERS,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Leave-one-sensor-out bandwidth choice for GeoCP inside O (design 4.1).

    Every residual of the pool is a validation point; its half-width is computed from the
    residuals of the *other* sensors only (its own sensor gets weight 0), with the validation
    sensor's location as the query. Rule: among bandwidths whose validation coverage is at
    least 1 - alpha, the one with the smallest mean interval score (ties: larger bandwidth);
    if none reaches 1 - alpha, the one with the highest coverage (ties: larger bandwidth).
    Each variant (Algorithm 1, Appendix C) gets its own choice.

    Args:
        cal_scores: Absolute residuals of the pool, shape (n_cal,).
        cal_sensor: O-local sensor index of each residual, shape (n_cal,).
        dist_oo: Distances in km between observed sensors, shape (n_obs, n_obs).
        nn_median_km: Median nearest-neighbour distance of the dataset (grid unit).
        alpha: Miscoverage level.
        multipliers: Grid of bandwidths in units of nn_median_km.

    Returns:
        Tuple (chosen, grid): chosen bandwidth in km per variant ("geocp", "geocp_atom"),
        and one row per bandwidth with validation coverage, mean interval score and share
        of infinite half-widths per variant.

    Raises:
        ValueError: If the pool holds residuals of fewer than two sensors.
    """
    s = np.asarray(cal_scores, dtype=float)
    loc = np.asarray(cal_sensor, dtype=int)
    order = np.argsort(s, kind="stable")
    s_sorted, l_sorted = s[order], loc[order]
    u_loc, inv = np.unique(loc, return_inverse=True)
    if u_loc.size < 2:
        raise ValueError("bandwidth cross-validation needs residuals of at least two sensors")
    dq = np.array(dist_oo[u_loc], dtype=float)
    dq[np.arange(u_loc.size), u_loc] = np.inf  # own sensor excluded: kernel weight exp(-inf) = 0
    grid: list[dict[str, float]] = []
    for mult in multipliers:
        b = float(mult) * nn_median_km
        q1_u, q2_u = geocp_quantiles(s_sorted, l_sorted, dq, b, alpha)
        row: dict[str, float] = {"multiplier": float(mult), "bandwidth_km": b}
        for name, q_u in (("geocp", q1_u), ("geocp_atom", q2_u)):
            q = q_u[inv]
            row[f"{name}_val_cov"] = float(np.mean(s <= q))
            row[f"{name}_val_is"] = float(np.mean(interval_score(s, q, alpha)))
            row[f"{name}_val_inf"] = float(np.mean(np.isinf(q)))
        grid.append(row)
    chosen = {name: _choose_by_coverage_then_score(grid, name, alpha) for name in ("geocp", "geocp_atom")}
    return chosen, grid


# --------------------------------------------------------------------------------------------
# OmniST Mondrian groups and ClusterCP
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupCalibration:
    """Result of the OmniST Mondrian calibration.

    Attributes:
        half: Half-width per target, shape (n_target,).
        group: Group used for each target, shape (n_target,).
        edges: Inner group bounds (quantiles of the pool d1), shape (n_groups - 1,).
        q_group: Half-width per group (+inf for an empty group or one with < 9 residuals).
        n_group: Pool residuals per group.
    """

    half: np.ndarray
    group: np.ndarray
    edges: np.ndarray
    q_group: np.ndarray
    n_group: np.ndarray


def _nearest_nonempty(counts: np.ndarray) -> np.ndarray:
    """Map every group index to itself if non-empty, else to the nearest non-empty lower one (else upper)."""
    nonempty = np.flatnonzero(counts > 0)
    remap = np.empty(counts.size, dtype=int)
    for g in range(counts.size):
        lower = nonempty[nonempty <= g]
        remap[g] = lower[-1] if lower.size else nonempty[nonempty >= g][0]
    return remap


def omnist_mondrian(
    pool_scores: np.ndarray,
    pool_d1: np.ndarray,
    target_d1: np.ndarray,
    alpha: float,
    n_groups: int = 5,
) -> GroupCalibration:
    """OmniST's Mondrian fix: split conformal per group of distance-to-nearest-context (p.7).

    Groups are (e_{g-1}, e_g] with inner bounds e = the 1/5..4/5 quantiles of the pool d1
    (first group closed at the bottom, last group open at the top). A target is grouped by
    its own d1 to O; a target beyond the largest pool d1 falls in the last group, and a
    target whose group holds no pool residual (possible only at the top end when d1 has
    ties) is moved to the nearest lower non-empty group. Each group uses the
    ceil((n_g + 1)(1 - alpha))-th smallest residual (+inf if n_g < 9 at alpha = 0.1).

    Args:
        pool_scores: Absolute residuals of the pool, shape (n_pool,).
        pool_d1: Distance in km from the masked sensor of each residual to its nearest
            context sensor at that time, shape (n_pool,).
        target_d1: Distance in km from each target to its nearest observed sensor, (n_target,).
        alpha: Miscoverage level.
        n_groups: Number of groups (5 in the design).

    Returns:
        GroupCalibration with the half-width of every target.

    Raises:
        ValueError: If the pool is empty or the two pool arrays differ in shape.
    """
    s = np.asarray(pool_scores, dtype=float)
    d1 = np.asarray(pool_d1, dtype=float)
    if s.size == 0 or s.shape != d1.shape:
        raise ValueError("pool_scores and pool_d1 must be non-empty and of the same shape")
    edges = np.quantile(d1, np.arange(1, n_groups) / n_groups)
    g_pool = np.searchsorted(edges, d1, side="left")
    n_g = np.bincount(g_pool, minlength=n_groups)
    q_g = np.full(n_groups, np.inf)
    for g in np.flatnonzero(n_g):
        q_g[g] = split_conformal_q(s[g_pool == g], alpha)
    g_t = _nearest_nonempty(n_g)[np.searchsorted(edges, np.asarray(target_d1, dtype=float), side="left")]
    return GroupCalibration(half=q_g[g_t], group=g_t, edges=edges, q_group=q_g, n_group=n_g)


@dataclass(frozen=True)
class ClusterCalibration:
    """Result of ClusterCP.

    Attributes:
        half: Half-width per target, shape (n_target,).
        cluster: Cluster of each target (nearest k-means centre), shape (n_target,).
        q_cluster: Half-width per cluster (the global one where the cluster fell back).
        n_cluster: Pool residuals per cluster.
        fallback: True where the cluster has fewer than n_min residuals.
        q_global: Global split-conformal half-width.
        centers: k-means centres in the planar coordinates, shape (n_clusters, 2).
    """

    half: np.ndarray
    cluster: np.ndarray
    q_cluster: np.ndarray
    n_cluster: np.ndarray
    fallback: np.ndarray
    q_global: float
    centers: np.ndarray


def cluster_cp(
    pool_scores: np.ndarray,
    pool_sensor: np.ndarray,
    xy_obs: np.ndarray,
    xy_target: np.ndarray,
    alpha: float,
    seed: int,
    n_min: int = 50,
    n_clusters: int | None = None,
) -> ClusterCalibration:
    """Kim et al.'s cluster-wise calibration (Algorithm 2) with absolute residuals.

    k-means (n_init = 10) on the planar coordinates of O with C = max(2, round(|O| / 10))
    clusters; a residual belongs to the cluster of its masked sensor; a target to the
    nearest centre. Each cluster uses split conformal with the (n_c + 1) correction; a
    cluster with fewer than n_min residuals uses the global half-width. Kim's max(., 0)
    CQR score is not used (the base predictors give points, not quantiles).

    Args:
        pool_scores: Absolute residuals of the pool, shape (n_pool,).
        pool_sensor: O-local sensor index of each residual, shape (n_pool,).
        xy_obs: Planar coordinates in km of the observed sensors, shape (n_obs, 2).
        xy_target: Planar coordinates in km of the targets, shape (n_target, 2).
        alpha: Miscoverage level.
        seed: k-means random_state.
        n_min: Smallest cluster that keeps its own quantile (50 in the design).
        n_clusters: Override of C (default max(2, round(n_obs / 10)), capped at n_obs).

    Returns:
        ClusterCalibration with the half-width of every target.

    Raises:
        ValueError: If there are fewer than two observed sensors.
    """
    s = np.asarray(pool_scores, dtype=float)
    xy_o = np.asarray(xy_obs, dtype=float)
    n_obs = xy_o.shape[0]
    if n_obs < 2:
        raise ValueError("ClusterCP needs at least two observed sensors")
    c = max(2, round(n_obs / 10)) if n_clusters is None else int(n_clusters)
    c = min(c, n_obs)
    km = KMeans(n_clusters=c, n_init=10, random_state=seed).fit(xy_o)
    lab_pool = km.labels_[np.asarray(pool_sensor, dtype=int)]
    n_c = np.bincount(lab_pool, minlength=c)
    q_global = split_conformal_q(s, alpha)
    q_c = np.full(c, q_global)
    fallback = n_c < n_min
    for j in np.flatnonzero(~fallback):
        q_c[j] = split_conformal_q(s[lab_pool == j], alpha)
    lab_t = km.predict(np.asarray(xy_target, dtype=float))
    return ClusterCalibration(
        half=q_c[lab_t], cluster=lab_t, q_cluster=q_c, n_cluster=n_c, fallback=fallback,
        q_global=q_global, centers=km.cluster_centers_,
    )


# --------------------------------------------------------------------------------------------
# CondConf (Gibbs, Cherian and Candes)
# --------------------------------------------------------------------------------------------


def stratified_time_sample(times: np.ndarray, n_sample: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of n_sample pool entries spread as evenly as possible over the distinct times.

    Round-robin: one random entry of every time (times in random order), then a second
    entry of every time that has one, and so on, until n_sample entries are taken.

    Args:
        times: Time index of every pool entry, shape (n_pool,).
        n_sample: Number of entries to keep.
        rng: Random generator.

    Returns:
        Sorted indices into the pool, shape (min(n_sample, n_pool),).
    """
    t = np.asarray(times)
    n = t.size
    if n_sample >= n:
        return np.arange(n)
    perm = rng.permutation(n)
    tp = t[perm]
    order = np.argsort(tp, kind="stable")
    ts = tp[order]
    starts = np.r_[0, np.flatnonzero(ts[1:] != ts[:-1]) + 1]
    rank_sorted = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
    rank = np.empty(n, dtype=int)
    rank[order] = rank_sorted
    _, t_inv = np.unique(tp, return_inverse=True)
    priority = rng.permutation(t_inv.max() + 1)[t_inv]
    take = np.lexsort((priority, rank))[:n_sample]
    return np.sort(perm[take])


def condconf_basis(feat_cal: np.ndarray, feat_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Basis Phi = [1, standardised features] with the calibration mean and sd.

    Features that are constant on the calibration sample are dropped (they are collinear
    with the intercept there, and a test value off that constant would force an infinite
    threshold).

    Args:
        feat_cal: Calibration features, shape (n, p), e.g. [log d1, log d5, n_r].
        feat_test: Target features, shape (n_test, p).

    Returns:
        Tuple (phi_cal, phi_test) of shapes (n, 1 + p') and (n_test, 1 + p').

    Raises:
        ValueError: If any feature is not finite (floor distances before taking logs).
    """
    fc = np.atleast_2d(np.asarray(feat_cal, dtype=float))
    ft = np.atleast_2d(np.asarray(feat_test, dtype=float))
    if not (np.all(np.isfinite(fc)) and np.all(np.isfinite(ft))):
        raise ValueError("CondConf features must be finite")
    mu = fc.mean(axis=0)
    sd = fc.std(axis=0)
    keep = sd > 0
    if not np.all(keep):
        logger.info("CondConf basis: dropping %d calibration-constant feature(s)", int((~keep).sum()))
    zc = (fc[:, keep] - mu[keep]) / sd[keep]
    zt = (ft[:, keep] - mu[keep]) / sd[keep]
    return np.column_stack([np.ones(fc.shape[0]), zc]), np.column_stack([np.ones(ft.shape[0]), zt])


@dataclass(frozen=True)
class CondConfResult:
    """CondConf thresholds.

    Attributes:
        threshold: S* per target (half-width of |residual| intervals); +inf when the
            dual value 1 - alpha is infeasible (target features outside what the
            calibration basis can balance).
        n_lp: Number of LPs solved per target.
    """

    threshold: np.ndarray
    n_lp: np.ndarray


def _dual_last(c: np.ndarray, a_eq: np.ndarray, b_eq: np.ndarray, alpha: float) -> float:
    """Solve the dual LP (4.2) without regularisation and return eta_{n+1}."""
    res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=(-alpha, 1.0 - alpha), method="highs")
    if res.status != 0:
        raise RuntimeError(f"HiGHS failed on the CondConf dual: status {res.status} ({res.message})")
    return float(res.x[-1])


def _condconf_one(
    scores: np.ndarray, phi_cal: np.ndarray, phi_row: np.ndarray, alpha: float, tol: float, max_doublings: int
) -> tuple[float, int]:
    """Algorithm 1 of Gibbs et al. (bisection on S) for one target; returns (S*, LPs solved)."""
    n = scores.size
    a_eq = np.ascontiguousarray(np.vstack([phi_cal, phi_row[None, :]]).T)
    b_eq = np.zeros(a_eq.shape[0])
    level = 1.0 - alpha - _ETA_EPS
    c = np.zeros(n + 1)
    c[-1] = -1.0
    n_lp = 1
    if _dual_last(c, a_eq, b_eq, alpha) < level:
        return float("inf"), n_lp
    c = np.append(-scores, 0.0)

    def eta(s_val: float) -> float:
        c[-1] = -s_val
        return _dual_last(c, a_eq, b_eq, alpha)

    hi = max(float(scores.max()), 1.0)
    for _ in range(max_doublings):
        n_lp += 1
        if eta(hi) >= level:
            break
        hi *= 2.0
    else:
        return float("inf"), n_lp
    lo = min(float(scores.min()), -1.0)
    for _ in range(max_doublings):
        n_lp += 1
        if eta(lo) < level:
            break
        lo *= 2.0
    else:
        raise RuntimeError("CondConf bisection: no lower end with eta_{n+1} < 1 - alpha")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        n_lp += 1
        if eta(mid) < level:
            lo = mid
        else:
            hi = mid
    return hi, n_lp


def condconf_thresholds(
    scores: np.ndarray,
    phi_cal: np.ndarray,
    phi_test: np.ndarray,
    alpha: float,
    rel_tol: float = 1e-3,
    max_doublings: int = 60,
) -> CondConfResult:
    """Conditional calibration of Gibbs et al. with a finite-dimensional linear class.

    One-sided (scores are |residual|), not randomised: the interval of target x is
    {y : |y - f(x)| <= S*} with S* the largest S whose dual solution of (4.2) has
    eta_{n+1} < 1 - alpha (criterion (4.3)); eta_{n+1}(S) is non-decreasing (Theorem 4),
    so S* is found by Algorithm 1 (doubling, then bisection) to within rel_tol times the
    score scale, the scale being the unconditional split-conformal half-width. The upper
    end of the final bracket is returned (conservative). Each LP is solved by
    ``scipy.optimize.linprog(method="highs")``; eta at the bound 1 - alpha is accepted
    within 1e-6.

    Args:
        scores: Calibration scores, shape (n,).
        phi_cal: Basis at the calibration points, shape (n, d); include a constant column.
        phi_test: Basis at the targets, shape (n_test, d).
        alpha: Miscoverage level.
        rel_tol: Bisection tolerance relative to the score scale.
        max_doublings: Cap on the doubling steps of the bracket.

    Returns:
        CondConfResult with S* and the number of LPs per target.

    Raises:
        ValueError: If the shapes do not match.
        RuntimeError: If HiGHS fails on an LP.
    """
    s = np.asarray(scores, dtype=float)
    pc = np.atleast_2d(np.asarray(phi_cal, dtype=float))
    pt = np.atleast_2d(np.asarray(phi_test, dtype=float))
    if pc.shape[0] != s.size or pc.shape[1] != pt.shape[1]:
        raise ValueError("phi_cal must be (n, d) with n = len(scores) and phi_test (n_test, d)")
    scale = split_conformal_q(s, alpha)
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.max(np.abs(s))) or 1.0
    tol = rel_tol * scale
    out = np.empty(pt.shape[0])
    n_lp = np.empty(pt.shape[0], dtype=int)
    for j in range(pt.shape[0]):
        out[j], n_lp[j] = _condconf_one(s, pc, pt[j], alpha, tol, max_doublings)
    return CondConfResult(threshold=out, n_lp=n_lp)


# --------------------------------------------------------------------------------------------
# LSCP-JX (Jiang and Xie) with a Meinshausen quantile regression forest
# --------------------------------------------------------------------------------------------


def sorted_neighbours(
    dist_qo: np.ndarray, k_search: int, self_index: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Observed sensors of every query sorted by distance (the query itself excluded).

    Args:
        dist_qo: Distances in km from each query to every observed sensor, (n_query, n_obs).
        k_search: How many nearest observed sensors to keep.
        self_index: O-local index of each query when the queries are observed sensors
            (excluded from their own list); None for targets.

    Returns:
        Tuple (idx, dist), each (n_query, k): O-local indices nearest first and distances.

    Raises:
        ValueError: If no neighbour is left.
    """
    d = np.array(dist_qo, dtype=float)
    nq, n_obs = d.shape
    if self_index is not None:
        d[np.arange(nq), np.asarray(self_index, dtype=int)] = np.inf
    k = min(int(k_search), n_obs - (0 if self_index is None else 1))
    if k < 1:
        raise ValueError("no neighbour left")
    order = np.argsort(d, axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(d, order, axis=1)


def neighbour_residual_features(
    resid: np.ndarray,
    rows: np.ndarray,
    queries: np.ndarray,
    nbr_idx: np.ndarray,
    nbr_dist: np.ndarray,
    k: int,
    with_distance: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """LSCP-JX features: residuals of the k nearest observed sensors valid at that time.

    For sample s (time rows[s], query queries[s]) the neighbour list nbr_idx[queries[s]]
    is scanned nearest first and the first k sensors with a finite residual at that time
    are used. Missing slots (fewer than k valid in the list) take the mean of the valid
    ones (0 if none) and, for the distance part, the farthest searched distance.

    Args:
        resid: Leave-one-out residuals of the observed sensors, (n_times, n_obs); NaN = invalid.
        rows: Row of resid (time) of every sample, shape (n_s,).
        queries: Row of nbr_idx (query) of every sample, shape (n_s,).
        nbr_idx: Sorted neighbour lists from ``sorted_neighbours``, (n_query, K).
        nbr_dist: Their distances in km, (n_query, K).
        k: Number of neighbours (10 in the design).
        with_distance: Append the k neighbour distances (the variant favourable to LSCP-JX).

    Returns:
        Tuple (feats, ok): feats (n_s, k) or (n_s, 2k) with residuals nearest first (then
        distances); ok marks samples with at least one valid neighbour.
    """
    v = np.asarray(resid, dtype=float)[np.asarray(rows)[:, None], nbr_idx[np.asarray(queries)]]
    dq = nbr_dist[np.asarray(queries)]
    valid = np.isfinite(v)
    cum = np.cumsum(valid, axis=1)
    sel = valid & (cum <= k)
    n_sel = sel.sum(axis=1)
    fill = np.where(sel, v, 0.0).sum(axis=1) / np.maximum(n_sel, 1)
    res_f = np.empty((v.shape[0], k))
    dist_f = np.empty((v.shape[0], k))
    for j in range(k):
        mj = sel & (cum == j + 1)
        has = mj.any(axis=1)
        res_f[:, j] = np.where(has, np.where(mj, v, 0.0).sum(axis=1), fill)
        dist_f[:, j] = np.where(has, np.where(mj, dq, 0.0).sum(axis=1), dq[:, -1])
    feats = np.hstack([res_f, dist_f]) if with_distance else res_f
    return feats, n_sel > 0


@dataclass(frozen=True)
class QRFModel:
    """Quantile regression forest (Meinshausen 2006) on top of a scikit-learn forest.

    Training samples are stored sorted by response, so column j of the weight matrix is
    the j-th smallest training response.

    Attributes:
        forest: The fitted RandomForestRegressor.
        y_sorted: Training responses in ascending order, shape (n_train,).
        node_offset: Offset of each tree's node ids in the global leaf numbering, (B,).
        leaf_weight: 1 / (B * number of training samples in the leaf), per global node id.
        membership: Sparse (n_nodes_total, n_train) 0/1 matrix, sample i in leaf l.
    """

    forest: RandomForestRegressor
    y_sorted: np.ndarray
    node_offset: np.ndarray
    leaf_weight: np.ndarray
    membership: sp.csr_array


def qrf_fit(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_trees: int = 200,
    min_samples_leaf: int = 10,
    max_features: str | float = "sqrt",
) -> QRFModel:
    """Fit a quantile regression forest: a random forest plus leaf co-occurrence weights.

    Weight of training sample i at query x: (1/B) sum_b 1{i in leaf_b(x)} / #leaf_b(x),
    where #leaf counts all training samples dropped into the leaf (Meinshausen 2006),
    not only the in-bag ones; the weights of a query sum to one.

    Args:
        x: Training features, shape (n, p).
        y: Training responses, shape (n,).
        seed: Forest random_state.
        n_trees: Number of trees B (200 in the design).
        min_samples_leaf: Minimum leaf size (10 in the design).
        max_features: Features tried per split ("sqrt" in the design).

    Returns:
        QRFModel.
    """
    order = np.argsort(np.asarray(y, dtype=float), kind="stable")
    xs = np.asarray(x, dtype=float)[order]
    ys = np.asarray(y, dtype=float)[order]
    forest = RandomForestRegressor(
        n_estimators=n_trees, min_samples_leaf=min_samples_leaf, max_features=max_features,
        random_state=seed, n_jobs=1,
    ).fit(xs, ys)
    leaves = forest.apply(xs)
    n_nodes = np.array([est.tree_.node_count for est in forest.estimators_], dtype=np.int64)
    offset = np.r_[0, np.cumsum(n_nodes)[:-1]]
    gid = (leaves + offset[None, :]).ravel()
    n_total = int(n_nodes.sum())
    n, b = leaves.shape
    counts = np.bincount(gid, minlength=n_total)
    leaf_weight = np.zeros(n_total)
    leaf_weight[counts > 0] = 1.0 / (b * counts[counts > 0])
    membership = sp.csr_array(
        (np.ones(gid.size), (gid, np.repeat(np.arange(n), b))), shape=(n_total, n)
    )
    return QRFModel(forest=forest, y_sorted=ys, node_offset=offset, leaf_weight=leaf_weight, membership=membership)


def qrf_weights(model: QRFModel, x_query: np.ndarray) -> sp.csr_array:
    """QRF weights of every training sample at every query.

    Args:
        model: Fitted QRFModel.
        x_query: Query features, shape (n_query, p).

    Returns:
        Sparse (n_query, n_train) matrix with sorted column indices (ascending training
        response); every row sums to one.
    """
    leaves = model.forest.apply(np.asarray(x_query, dtype=float))
    nq, b = leaves.shape
    gid = (leaves + model.node_offset[None, :]).ravel()
    q = sp.csr_array(
        (model.leaf_weight[gid], (np.repeat(np.arange(nq), b), gid)), shape=(nq, model.leaf_weight.size)
    )
    w = sp.csr_array(q @ model.membership)
    w.sort_indices()
    return w


def _row_quantiles(w: sp.csr_array, y_sorted: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Weighted quantiles inf{e : sum_i w_i 1{y_i <= e} >= p} of every row of w.

    Level 0 gives the smallest response with positive weight, level 1 the largest.
    """
    nq = w.shape[0]
    lens = np.diff(w.indptr)
    if np.any(lens == 0):
        raise ValueError("a query has no positive QRF weight")
    row_of = np.repeat(np.arange(nq), lens)
    cum = np.cumsum(w.data)
    start = np.zeros(nq)
    start[1:] = cum[w.indptr[1:-1] - 1]
    key = 2.0 * row_of + (cum - start[row_of])
    last = w.indptr[1:] - 1
    out = np.empty((nq, levels.size))
    base = 2.0 * np.arange(nq)
    for j, p in enumerate(levels):
        pos = np.minimum(np.searchsorted(key, base + p - _QUANTILE_SLACK, side="left"), last)
        out[:, j] = y_sorted[w.indices[pos]]
    return out


def qrf_quantiles(model: QRFModel, x_query: np.ndarray, levels: Sequence[float], chunk: int = 2000) -> np.ndarray:
    """QRF conditional quantiles at the given levels.

    Args:
        model: Fitted QRFModel.
        x_query: Query features, shape (n_query, p).
        levels: Quantile levels in [0, 1].
        chunk: Queries per sparse product (memory bound).

    Returns:
        Array (n_query, len(levels)), non-decreasing along the levels when they are sorted.
    """
    xq = np.asarray(x_query, dtype=float)
    lv = np.asarray(levels, dtype=float)
    out = np.empty((xq.shape[0], lv.size))
    for start in range(0, xq.shape[0], chunk):
        out[start : start + chunk] = _row_quantiles(qrf_weights(model, xq[start : start + chunk]), model.y_sorted, lv)
    return out


def lscp_jx_intervals(
    model: QRFModel, x_query: np.ndarray, alpha: float, n_beta: int = 11, chunk: int = 2000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LSCP-JX residual bounds: [Q(beta*), Q(1 - alpha + beta*)] with the shortest beta.

    beta runs over {0, alpha/10, ..., alpha} (n_beta = 11 points); ties go to the smaller
    beta. Q(0) is the smallest residual with positive weight (the paper's beta = 0 end).

    Args:
        model: QRF fitted on (neighbour residuals, own signed residual) samples.
        x_query: Query features, shape (n_query, p).
        alpha: Miscoverage level.
        n_beta: Points of the beta grid.
        chunk: Queries per sparse product.

    Returns:
        Tuple (lo, hi, beta), each (n_query,): the interval of the residual is [lo, hi], so
        the prediction interval is [f + lo, f + hi].
    """
    betas = np.linspace(0.0, alpha, n_beta)
    q = qrf_quantiles(model, x_query, np.concatenate([betas, 1.0 - alpha + betas]), chunk=chunk)
    lo_all, hi_all = q[:, :n_beta], q[:, n_beta:]
    j = np.argmin(hi_all - lo_all, axis=1)
    rows = np.arange(q.shape[0])
    return lo_all[rows, j], hi_all[rows, j], betas[j]


@dataclass(frozen=True)
class LSCPJXModel:
    """A fitted LSCP-JX quantile forest and the feature settings it was trained with.

    Attributes:
        qrf: The quantile regression forest.
        k: Neighbours per feature vector.
        with_distance: Whether the neighbour distances are features.
        k_search: Length of the nearest-neighbour lists scanned for valid residuals.
        n_train: Number of (sensor, time) training samples.
    """

    qrf: QRFModel
    k: int
    with_distance: bool
    k_search: int
    n_train: int


@dataclass(frozen=True)
class LSCPJXResult:
    """LSCP-JX intervals of all queries at all test times.

    Attributes:
        lo: Lower residual bound, shape (n_test_times, n_query).
        hi: Upper residual bound, same shape; the interval is [f + lo, f + hi].
        beta: Chosen beta, same shape.
        ok: True where the query had at least one valid neighbour residual.
        n_train: Number of (sensor, time) samples the forest was trained on.
    """

    lo: np.ndarray
    hi: np.ndarray
    beta: np.ndarray
    ok: np.ndarray
    n_train: int


def lscp_jx_fit(
    resid_cal: np.ndarray,
    dist_oo: np.ndarray,
    seed: int,
    k: int = 10,
    n_train: int = 20_000,
    with_distance: bool = False,
    k_search: int = 40,
    n_trees: int = 200,
    min_samples_leaf: int = 10,
) -> LSCPJXModel:
    """Train the LSCP-JX quantile forest on (sensor, calibration time) samples inside O.

    Samples: (sensor i, time t) pairs with a valid residual, n_train of them drawn
    uniformly; response = signed residual of i at t; features = signed residuals of the k
    nearest other observed sensors valid at t (nearest first; plus their distances if
    with_distance).

    Args:
        resid_cal: Leave-one-out residuals of O at the calibration times, (n_cal_times, n_obs),
            NaN where invalid.
        dist_oo: Distances in km between observed sensors, (n_obs, n_obs).
        seed: Seed of the sample draw and of the forest.
        k: Neighbours per feature vector (10 in the design).
        n_train: Training samples (20,000 in the design).
        with_distance: Variant with the neighbour distances as extra features.
        k_search: Length of the nearest-neighbour lists scanned for valid residuals.
        n_trees: Trees (200 in the design).
        min_samples_leaf: Leaf size (10 in the design).

    Returns:
        LSCPJXModel.

    Raises:
        ValueError: If no training sample has a valid neighbour.
    """
    rc = np.asarray(resid_cal, dtype=float)
    nbr_o, dnb_o = sorted_neighbours(dist_oo, k_search, self_index=np.arange(rc.shape[1]))
    rng = np.random.default_rng(seed)
    tt, ss = np.nonzero(np.isfinite(rc))
    if tt.size > n_train:
        pick = np.sort(rng.choice(tt.size, size=n_train, replace=False))
        tt, ss = tt[pick], ss[pick]
    x, ok = neighbour_residual_features(rc, tt, ss, nbr_o, dnb_o, k, with_distance)
    if not np.any(ok):
        raise ValueError("no training sample with a valid neighbour residual")
    qrf = qrf_fit(x[ok], rc[tt[ok], ss[ok]], seed, n_trees=n_trees, min_samples_leaf=min_samples_leaf)
    return LSCPJXModel(qrf=qrf, k=k, with_distance=with_distance, k_search=k_search, n_train=int(ok.sum()))


def lscp_jx_predict(
    model: LSCPJXModel,
    resid_test: np.ndarray,
    dist_query: np.ndarray,
    alpha: float,
    self_index: np.ndarray | None = None,
) -> LSCPJXResult:
    """LSCP-JX intervals at the test times for a set of query locations.

    Args:
        model: Fitted LSCPJXModel.
        resid_test: Leave-one-out residuals of O at the test times, (n_test_times, n_obs).
        dist_query: Distances in km from the queries to the observed sensors, (n_query, n_obs);
            the targets, or dist_oo for an in-sample check on O itself.
        alpha: Miscoverage level.
        self_index: O-local index of each query when the queries are observed sensors
            (excluded from their own neighbours); None for targets.

    Returns:
        LSCPJXResult of shape (n_test_times, n_query).
    """
    rt = np.asarray(resid_test, dtype=float)
    nbr, dnb = sorted_neighbours(dist_query, model.k_search, self_index=self_index)
    nq = nbr.shape[0]
    nt_test = rt.shape[0]
    rows = np.repeat(np.arange(nt_test), nq)
    qs = np.tile(np.arange(nq), nt_test)
    xq, okq = neighbour_residual_features(rt, rows, qs, nbr, dnb, model.k, model.with_distance)
    lo, hi, beta = lscp_jx_intervals(model.qrf, xq, alpha)
    shape = (nt_test, nq)
    return LSCPJXResult(
        lo=lo.reshape(shape), hi=hi.reshape(shape), beta=beta.reshape(shape), ok=okq.reshape(shape),
        n_train=model.n_train,
    )


def lscp_jx(
    resid_cal: np.ndarray,
    resid_test: np.ndarray,
    dist_oo: np.ndarray,
    dist_to: np.ndarray,
    alpha: float,
    seed: int,
    k: int = 10,
    n_train: int = 20_000,
    with_distance: bool = False,
    k_search: int = 40,
    n_trees: int = 200,
    min_samples_leaf: int = 10,
) -> LSCPJXResult:
    """LSCP-JX (Jiang and Xie, Algorithm 1) for the targets: ``lscp_jx_fit`` then ``lscp_jx_predict``.

    Targets take the residuals of their k nearest observed sensors at each test time as
    features; the interval of the target residual comes from ``lscp_jx_intervals``.

    Args:
        resid_cal: Leave-one-out residuals of O at the calibration times, (n_cal_times, n_obs),
            NaN where invalid.
        resid_test: Leave-one-out residuals of O at the test times, (n_test_times, n_obs).
        dist_oo: Distances in km between observed sensors, (n_obs, n_obs).
        dist_to: Distances in km from targets to observed sensors, (n_target, n_obs).
        alpha: Miscoverage level.
        seed: Seed of the sample draw and of the forest.
        k: Neighbours per feature vector (10 in the design).
        n_train: Training samples (20,000 in the design).
        with_distance: Variant with the neighbour distances as extra features.
        k_search: Length of the nearest-neighbour lists scanned for valid residuals.
        n_trees: Trees (200 in the design).
        min_samples_leaf: Leaf size (10 in the design).

    Returns:
        LSCPJXResult of shape (n_test_times, n_target).

    Raises:
        ValueError: If no training sample has a valid neighbour.
    """
    model = lscp_jx_fit(resid_cal, dist_oo, seed, k=k, n_train=n_train, with_distance=with_distance,
                        k_search=k_search, n_trees=n_trees, min_samples_leaf=min_samples_leaf)
    return lscp_jx_predict(model, resid_test, dist_to, alpha)


# --------------------------------------------------------------------------------------------
# Snapshot kriging family: SW, split GSCP, sLSCP, naive split
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CovParams:
    """Working covariance C(h) = sigma2 exp(-h / phi_km) + tau2 1{same sensor}.

    The nugget sits on the diagonal only: two distinct sensors at distance 0 get sigma2,
    not sigma2 + tau2 (independent measurement errors; keeps the matrix positive definite).

    Attributes:
        sigma2: Partial sill (> 0).
        phi_km: Range in km (> 0).
        tau2: Nugget (>= 0).
    """

    sigma2: float
    phi_km: float
    tau2: float


@dataclass(frozen=True)
class SnapshotGeometry:
    """Static pieces of the snapshot methods for one deployment.

    Attributes:
        dist_oo: Distances in km between observed sensors, (n_obs, n_obs).
        dist_to: Distances in km from targets to observed sensors, (n_target, n_obs).
        cov: Working covariance parameters.
        k_oo: sigma2 exp(-dist_oo / phi), (n_obs, n_obs) (no nugget).
        k_to: sigma2 exp(-dist_to / phi), (n_target, n_obs).
        c00: Variance of a new reading, sigma2 + tau2.
    """

    dist_oo: np.ndarray
    dist_to: np.ndarray
    cov: CovParams
    k_oo: np.ndarray
    k_to: np.ndarray
    c00: float


def snapshot_geometry(dist_oo: np.ndarray, dist_to: np.ndarray, cov: CovParams) -> SnapshotGeometry:
    """Precompute the working-covariance kernels of one deployment.

    Args:
        dist_oo: Distances in km between observed sensors, (n_obs, n_obs).
        dist_to: Distances in km from targets to observed sensors, (n_target, n_obs).
        cov: Working covariance parameters.

    Returns:
        SnapshotGeometry.

    Raises:
        ValueError: If the parameters are not positive (tau2 may be 0) or shapes disagree.
    """
    if not (cov.sigma2 > 0 and cov.phi_km > 0 and cov.tau2 >= 0):
        raise ValueError(f"invalid covariance parameters {cov}")
    d_oo = np.asarray(dist_oo, dtype=float)
    d_to = np.asarray(dist_to, dtype=float)
    if d_oo.shape[0] != d_oo.shape[1] or d_to.shape[1] != d_oo.shape[0]:
        raise ValueError("dist_oo must be (n_obs, n_obs) and dist_to (n_target, n_obs)")
    return SnapshotGeometry(
        dist_oo=d_oo, dist_to=d_to, cov=cov,
        k_oo=cov.sigma2 * np.exp(-d_oo / cov.phi_km), k_to=cov.sigma2 * np.exp(-d_to / cov.phi_km),
        c00=float(cov.sigma2 + cov.tau2),
    )


@dataclass(frozen=True)
class SnapshotIntervals:
    """Intervals of all targets at one time.

    Attributes:
        center: Interval centre per target, (n_target,).
        half: Half-width per target, +inf where unbounded, (n_target,).
        unbounded: True where the interval is the whole line, (n_target,).
    """

    center: np.ndarray
    half: np.ndarray
    unbounded: np.ndarray


def random_fit_cal_split(
    valid_idx: np.ndarray, rng: np.random.Generator, fit_frac: float = 2.0 / 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Random 2:1 split of the valid observed sensors into fitting and calibration sets.

    The calibration order is the order of the random permutation (Sen's ordering rule
    "given by the split").

    Args:
        valid_idx: O-local indices of the sensors with a valid reading at this time.
        rng: Random generator.
        fit_frac: Share of the fitting set (2/3).

    Returns:
        Tuple (fit_idx, cal_idx) with round(fit_frac * n) fitting sensors.
    """
    perm = rng.permutation(np.asarray(valid_idx, dtype=int))
    n_fit = round(fit_frac * perm.size)
    return perm[:n_fit], perm[n_fit:]


def _cov_block(geom: SnapshotGeometry, idx: np.ndarray) -> np.ndarray:
    """Working covariance of the sensors idx (in that order), nugget and jitter on the diagonal."""
    s = geom.k_oo[np.ix_(idx, idx)]
    s[np.diag_indices_from(s)] += geom.cov.tau2 + _JITTER * geom.c00
    return s


def _residuals(z: np.ndarray, fit_idx: np.ndarray, cal_idx: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Mean model = fitting-set mean; returns (f_hat, r_fit, r_cal)."""
    zf = z[fit_idx]
    zc = z[cal_idx]
    if fit_idx.size == 0:
        raise ValueError("empty fitting set")
    if not (np.all(np.isfinite(zf)) and np.all(np.isfinite(zc))):
        raise ValueError("non-finite reading in the fitting or calibration set")
    f_hat = float(zf.mean())
    return f_hat, zf - f_hat, zc - f_hat


@dataclass(frozen=True)
class _SnapCore:
    """Intermediate quantities of one snapshot (see ``_snapshot_core``)."""

    f_hat: float
    r_cal: np.ndarray
    e_cal: np.ndarray | None  # SW whitened calibration residuals (signed)
    sw_mu: np.ndarray | None  # SW target kriging mean (all data), residual scale
    sw_nu: np.ndarray | None
    g_score: np.ndarray | None  # GSCP standardised |calibration residual|
    g_dev: np.ndarray | None  # GSCP |r_i - mu_F(s_i)|
    g_nu_cal: np.ndarray | None
    g_mu: np.ndarray | None  # GSCP target kriging mean (fitting set only)
    g_nu: np.ndarray | None


def _snapshot_core(
    z: np.ndarray,
    fit_idx: np.ndarray,
    cal_idx: np.ndarray,
    geom: SnapshotGeometry,
    want_sw: bool,
    want_gscp: bool,
    want_targets: bool,
) -> _SnapCore:
    """One factorisation per snapshot.

    SW: Cholesky L of the working covariance of [F, C] (C in its given order); whitened
    residuals e = L^{-1} r (Sen Lemma 2: equal to the sequential standardisation (7)(8));
    targets: W = L^{-1} K solved for all targets at once, mu = W^T e, nu = c00 - |W|^2.
    GSCP only conditions on F: the leading block of L is chol(Sigma_F), so the calibration
    and target kriging on F come from the same factor; without SW only chol(Sigma_F) is formed.
    """
    fit_idx = np.asarray(fit_idx, dtype=int)
    cal_idx = np.asarray(cal_idx, dtype=int)
    f_hat, r_f, r_c = _residuals(z, fit_idx, cal_idx)
    n_f = fit_idx.size
    c00 = geom.c00
    floor = _NU_FLOOR * c00
    out: dict[str, np.ndarray | None] = dict.fromkeys(
        ("e_cal", "sw_mu", "sw_nu", "g_score", "g_dev", "g_nu_cal", "g_mu", "g_nu"))
    if want_sw:
        idx = np.concatenate([fit_idx, cal_idx])
        chol = cholesky(_cov_block(geom, idx), lower=True, check_finite=False)
        e = solve_triangular(chol, np.concatenate([r_f, r_c]), lower=True, check_finite=False)
        out["e_cal"] = e[n_f:]
        w = None
        if want_targets:
            w = solve_triangular(chol, geom.k_to[:, idx].T, lower=True, check_finite=False)
            out["sw_mu"] = w.T @ e
            out["sw_nu"] = np.maximum(c00 - np.einsum("ij,ij->j", w, w), floor)
        if want_gscp:
            e_f = e[:n_f]
            blk = chol[n_f:, :n_f]  # row i = (L_F^{-1} k_i)^T
            mu_c = blk @ e_f
            nu_c = np.maximum(c00 - np.einsum("ij,ij->i", blk, blk), floor)
            out["g_dev"] = np.abs(r_c - mu_c)
            out["g_nu_cal"] = nu_c
            out["g_score"] = out["g_dev"] / np.sqrt(nu_c)
            if want_targets and w is not None:
                w_f = w[:n_f]
                out["g_mu"] = w_f.T @ e_f
                out["g_nu"] = np.maximum(c00 - np.einsum("ij,ij->j", w_f, w_f), floor)
    elif want_gscp:
        chol_f = cholesky(_cov_block(geom, fit_idx), lower=True, check_finite=False)
        e_f = solve_triangular(chol_f, r_f, lower=True, check_finite=False)
        b = solve_triangular(chol_f, geom.k_oo[np.ix_(fit_idx, cal_idx)], lower=True, check_finite=False)
        mu_c = b.T @ e_f
        nu_c = np.maximum(c00 - np.einsum("ij,ij->j", b, b), floor)
        out["g_dev"] = np.abs(r_c - mu_c)
        out["g_nu_cal"] = nu_c
        out["g_score"] = out["g_dev"] / np.sqrt(nu_c)
        if want_targets:
            w_f = solve_triangular(chol_f, geom.k_to[:, fit_idx].T, lower=True, check_finite=False)
            out["g_mu"] = w_f.T @ e_f
            out["g_nu"] = np.maximum(c00 - np.einsum("ij,ij->j", w_f, w_f), floor)
    return _SnapCore(f_hat=f_hat, r_cal=r_c, **out)


def _intervals(center: np.ndarray, sd: np.ndarray, q: float | np.ndarray) -> SnapshotIntervals:
    """Intervals center +- q * sd; q may be +inf (scalar or per target)."""
    q_arr = np.broadcast_to(np.asarray(q, dtype=float), sd.shape)
    with np.errstate(invalid="ignore"):
        half = np.where(np.isinf(q_arr), np.inf, q_arr * sd)
    return SnapshotIntervals(center=np.asarray(center, dtype=float), half=half, unbounded=~np.isfinite(half))


def _slscp_q(score: np.ndarray, cal_idx: np.ndarray, dist_query: np.ndarray, eta_km: float, alpha: float) -> np.ndarray:
    """Mao (12)(13) thresholds: Gaussian weights of the calibration scores, query self-weight at +inf."""
    if score.size == 0:
        return np.full(dist_query.shape[0], np.inf)
    order = np.argsort(score, kind="stable")
    return geocp_quantiles(score[order], np.asarray(cal_idx, dtype=int)[order], dist_query, eta_km, alpha)[1]


def sw_snapshot(
    z: np.ndarray, fit_idx: np.ndarray, cal_idx: np.ndarray, geom: SnapshotGeometry, alpha: float
) -> SnapshotIntervals:
    """Sequential Whitening (Sen, Algorithm 1) at one time.

    Mean model f = fitting-set mean (no covariates); residuals r = z - f; the calibration
    scores |e_i| are the whitened residuals of C in the given order; threshold = the
    ceil((1 - alpha)(m + 1))-th smallest of {|e_1|, ..., |e_m|, +inf} (unbounded if m < 9
    at alpha = 0.1); target interval f + mu(s0) +- q nu(s0)^{1/2} with simple kriging of
    the residuals on all of F and C (step 9, all targets in one triangular solve).

    Args:
        z: Readings of the observed sensors at this time, (n_obs,); only fit and cal entries
            are read and must be finite.
        fit_idx: O-local indices of the fitting set.
        cal_idx: O-local indices of the calibration set, in calibration order.
        geom: Snapshot geometry (distances and working covariance).
        alpha: Miscoverage level.

    Returns:
        SnapshotIntervals of every target.
    """
    core = _snapshot_core(z, fit_idx, cal_idx, geom, want_sw=True, want_gscp=False, want_targets=True)
    q = split_conformal_q(np.abs(core.e_cal), alpha)
    return _intervals(core.f_hat + core.sw_mu, np.sqrt(core.sw_nu), q)


def gscp_snapshot(
    z: np.ndarray, fit_idx: np.ndarray, cal_idx: np.ndarray, geom: SnapshotGeometry, alpha: float
) -> SnapshotIntervals:
    """Split GSCP (Sen (4)(5)) at one time: kriging conditioned on the fitting set only.

    Scores |r_i - mu_F(s_i)| / nu_F(s_i)^{1/2} on C; threshold as in SW; interval
    f + mu_F(s0) +- q nu_F(s0)^{1/2}.

    Args:
        z: Readings of the observed sensors at this time, (n_obs,).
        fit_idx: O-local indices of the fitting set.
        cal_idx: O-local indices of the calibration set.
        geom: Snapshot geometry.
        alpha: Miscoverage level.

    Returns:
        SnapshotIntervals of every target.
    """
    core = _snapshot_core(z, fit_idx, cal_idx, geom, want_sw=False, want_gscp=True, want_targets=True)
    q = split_conformal_q(core.g_score, alpha)
    return _intervals(core.f_hat + core.g_mu, np.sqrt(core.g_nu), q)


def slscp_snapshot(
    z: np.ndarray,
    fit_idx: np.ndarray,
    cal_idx: np.ndarray,
    geom: SnapshotGeometry,
    alpha: float,
    eta_km: float,
) -> SnapshotIntervals:
    """Smoothed LSCP, Sen's split version (Mao (12)(13)) at one time.

    GSCP's standardised calibration scores get weights exp(-d_i^2 / 2 eta^2) by distance
    to the target, normalised with the target's own weight 1 (i.e. w_{n+1} = 1 / (1 +
    sum_j exp(-d_j^2 / 2 eta^2)), sum over the calibration set), which sits at +inf; the
    threshold is the weighted 1 - alpha quantile, +inf (unbounded) when the calibration
    weights cannot reach 1 - alpha. Centre and scale as in GSCP. The weighted quantile is
    the Appendix-C branch of ``uk_core.geocp_quantiles`` with bandwidth eta (same weights).

    Args:
        z: Readings of the observed sensors at this time, (n_obs,).
        fit_idx: O-local indices of the fitting set.
        cal_idx: O-local indices of the calibration set.
        geom: Snapshot geometry.
        alpha: Miscoverage level.
        eta_km: Kernel bandwidth eta in km.

    Returns:
        SnapshotIntervals of every target.
    """
    core = _snapshot_core(z, fit_idx, cal_idx, geom, want_sw=False, want_gscp=True, want_targets=True)
    q = _slscp_q(core.g_score, cal_idx, geom.dist_to, eta_km, alpha)
    return _intervals(core.f_hat + core.g_mu, np.sqrt(core.g_nu), q)


def naive_snapshot(
    z: np.ndarray, fit_idx: np.ndarray, cal_idx: np.ndarray, geom: SnapshotGeometry, alpha: float
) -> SnapshotIntervals:
    """Naive split conformal of Sen (1) at one time: f +- the conformal quantile of |r_C|.

    Args:
        z: Readings of the observed sensors at this time, (n_obs,).
        fit_idx: O-local indices of the fitting set.
        cal_idx: O-local indices of the calibration set.
        geom: Snapshot geometry (only the number of targets is used).
        alpha: Miscoverage level.

    Returns:
        SnapshotIntervals of every target (same centre and half-width for all).
    """
    f_hat, _, r_c = _residuals(z, np.asarray(fit_idx, dtype=int), np.asarray(cal_idx, dtype=int))
    n_t = geom.dist_to.shape[0]
    return _intervals(np.full(n_t, f_hat), np.ones(n_t), split_conformal_q(np.abs(r_c), alpha))


def snapshot_all(
    z: np.ndarray,
    fit_idx: np.ndarray,
    cal_idx: np.ndarray,
    geom: SnapshotGeometry,
    alpha: float,
    eta_km: float,
) -> dict[str, SnapshotIntervals]:
    """SW, GSCP, sLSCP and naive split at one time from a single factorisation.

    Same results as ``sw_snapshot``, ``gscp_snapshot``, ``slscp_snapshot`` and
    ``naive_snapshot`` on the same split (up to rounding).

    Args:
        z: Readings of the observed sensors at this time, (n_obs,).
        fit_idx: O-local indices of the fitting set.
        cal_idx: O-local indices of the calibration set, in calibration order.
        geom: Snapshot geometry.
        alpha: Miscoverage level.
        eta_km: sLSCP bandwidth in km.

    Returns:
        Dict with keys "sw", "gscp", "slscp", "naive".
    """
    core = _snapshot_core(z, fit_idx, cal_idx, geom, want_sw=True, want_gscp=True, want_targets=True)
    sd_g = np.sqrt(core.g_nu)
    n_t = geom.dist_to.shape[0]
    return {
        "sw": _intervals(core.f_hat + core.sw_mu, np.sqrt(core.sw_nu), split_conformal_q(np.abs(core.e_cal), alpha)),
        "gscp": _intervals(core.f_hat + core.g_mu, sd_g, split_conformal_q(core.g_score, alpha)),
        "slscp": _intervals(core.f_hat + core.g_mu, sd_g, _slscp_q(core.g_score, cal_idx, geom.dist_to, eta_km, alpha)),
        "naive": _intervals(np.full(n_t, core.f_hat), np.ones(n_t), split_conformal_q(np.abs(core.r_cal), alpha)),
    }


def sw_calibration_scores(
    z: np.ndarray, fit_idx: np.ndarray, cal_idx: np.ndarray, geom: SnapshotGeometry, signed: bool = False
) -> np.ndarray:
    """Whitened calibration scores at one calibration time (for the pooled SW version).

    Args:
        z: Readings of the observed sensors at this time, (n_obs,).
        fit_idx: O-local indices of the fitting set.
        cal_idx: O-local indices of the calibration set, in calibration order.
        geom: Snapshot geometry.
        signed: Return e_i instead of |e_i|.

    Returns:
        Array (m,) of |e_i| (or e_i), in calibration order.
    """
    core = _snapshot_core(z, fit_idx, cal_idx, geom, want_sw=True, want_gscp=False, want_targets=False)
    return core.e_cal if signed else np.abs(core.e_cal)


def sw_target_intervals(
    z: np.ndarray,
    fit_idx: np.ndarray,
    cal_idx: np.ndarray,
    geom: SnapshotGeometry,
    q: float | np.ndarray,
) -> SnapshotIntervals:
    """SW target intervals at one test time for a given threshold (e.g. pooled over times).

    Args:
        z: Readings of the observed sensors at this time, (n_obs,).
        fit_idx: O-local indices of the fitting set (defines the mean model).
        cal_idx: O-local indices of the calibration set.
        geom: Snapshot geometry.
        q: Threshold on the whitened scale, scalar or per target; +inf gives unbounded.

    Returns:
        SnapshotIntervals with centre f + mu_{F u C}(s0) and half-width q nu_{F u C}(s0)^{1/2}.
    """
    core = _snapshot_core(z, fit_idx, cal_idx, geom, want_sw=True, want_gscp=False, want_targets=True)
    return _intervals(core.f_hat + core.sw_mu, np.sqrt(core.sw_nu), q)


def gscp_calibration_scores(
    z: np.ndarray, fit_idx: np.ndarray, cal_idx: np.ndarray, geom: SnapshotGeometry
) -> np.ndarray:
    """GSCP standardised calibration scores at one calibration time.

    Args:
        z: Readings of the observed sensors at this time, (n_obs,).
        fit_idx: O-local indices of the fitting set.
        cal_idx: O-local indices of the calibration set.
        geom: Snapshot geometry.

    Returns:
        Array (m,) of |r_i - mu_F(s_i)| / nu_F(s_i)^{1/2}.
    """
    return _snapshot_core(z, fit_idx, cal_idx, geom, want_sw=False, want_gscp=True, want_targets=False).g_score


def gscp_target_intervals(
    z: np.ndarray,
    fit_idx: np.ndarray,
    cal_idx: np.ndarray,
    geom: SnapshotGeometry,
    q: float | np.ndarray,
) -> SnapshotIntervals:
    """GSCP target intervals at one test time for a given threshold.

    Args:
        z: Readings of the observed sensors at this time, (n_obs,).
        fit_idx: O-local indices of the fitting set.
        cal_idx: O-local indices of the calibration set (only fixes the mean model's data).
        geom: Snapshot geometry.
        q: Threshold on the standardised scale, scalar or per target.

    Returns:
        SnapshotIntervals with centre f + mu_F(s0) and half-width q nu_F(s0)^{1/2}.
    """
    core = _snapshot_core(z, fit_idx, cal_idx, geom, want_sw=False, want_gscp=True, want_targets=True)
    return _intervals(core.f_hat + core.g_mu, np.sqrt(core.g_nu), q)


def pooled_threshold(scores: np.ndarray | Sequence[np.ndarray], alpha: float) -> float:
    """Split-conformal threshold of scores pooled over calibration times (design C1(b)).

    Args:
        scores: One array of scores, or one array per calibration time.
        alpha: Miscoverage level.

    Returns:
        The ceil((N + 1)(1 - alpha))-th smallest of the N pooled scores (+inf if too few).
    """
    if isinstance(scores, np.ndarray):
        flat = scores.ravel()
    else:
        flat = np.concatenate([np.ravel(s) for s in scores]) if len(scores) else np.empty(0)
    return split_conformal_q(flat, alpha)


def slscp_select_eta(
    snapshots: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    geom: SnapshotGeometry,
    nn_median_km: float,
    alpha: float,
    multipliers: Sequence[float] = SLSCP_ETA_MULTIPLIERS,
    unbounded_penalty: Sequence[float] | None = None,
) -> tuple[float, list[dict[str, float]]]:
    """Choose the sLSCP bandwidth inside O by the interval score (design 4.1).

    Every calibration sensor of every given snapshot is a validation point: its threshold
    comes from the other calibration sensors' GSCP scores weighted by distance to it, with
    its own weight 1 at +inf (Sen's "validate on calibration observations and weight each
    one by the others", p.29). Interval score in reading units (half-width q nu_F^{1/2}).
    An unbounded validation interval has an infinite score, so the rule is lexicographic:
    the smallest share of unbounded validation intervals, then the smallest mean interval
    score over the bounded ones (ties: larger eta).

    With ``unbounded_penalty`` (design 4.1b) an unbounded validation interval of snapshot s
    scores the finite value unbounded_penalty[s] instead (e.g. the range of the O readings
    at that time), and the rule is the smallest mean interval score over all validation
    points (ties: larger eta); every grid row then also holds "val_is_penalised".

    Args:
        snapshots: Triples (z, fit_idx, cal_idx) at calibration times (any number).
        geom: Snapshot geometry (only dist_oo and the covariance are used).
        nn_median_km: Grid unit in km (the median nearest-neighbour distance of the dataset
            in the original design; any distance scale can be passed).
        alpha: Miscoverage level.
        multipliers: Grid of eta in units of nn_median_km.
        unbounded_penalty: None (lexicographic rule above, the default), or one finite
            interval score per snapshot for its unbounded validation intervals.

    Returns:
        Tuple (eta_km, grid) with one row per eta: share unbounded, mean interval score and
        coverage of the bounded validation intervals, number of validation points (and the
        penalised mean interval score when unbounded_penalty is given).

    Raises:
        ValueError: If no snapshot has at least two calibration sensors, or the penalties
            are not one finite value per snapshot.
    """
    pen = None if unbounded_penalty is None else np.asarray(unbounded_penalty, dtype=float)
    if pen is not None and (pen.shape != (len(snapshots),) or not np.all(np.isfinite(pen))):
        raise ValueError("unbounded_penalty must hold one finite value per snapshot")
    etas = [float(m) * nn_median_km for m in multipliers]
    n_val = 0
    unb = np.zeros(len(etas))
    is_sum = np.zeros(len(etas))
    cov_sum = np.zeros(len(etas))
    n_b = np.zeros(len(etas))
    pen_sum = np.zeros(len(etas))
    for s_idx, (z, fit_idx, cal_idx) in enumerate(snapshots):
        cal = np.asarray(cal_idx, dtype=int)
        m = cal.size
        if m < 2:
            continue
        core = _snapshot_core(z, fit_idx, cal, geom, want_sw=False, want_gscp=True, want_targets=False)
        sd = np.sqrt(core.g_nu_cal)
        order = np.argsort(core.g_score, kind="stable")
        dq = np.array(geom.dist_oo[cal], dtype=float)
        dq[np.arange(m), cal] = np.inf
        for j, eta in enumerate(etas):
            q = geocp_quantiles(core.g_score[order], cal[order], dq, eta, alpha)[1]
            bounded = np.isfinite(q)
            half = q[bounded] * sd[bounded]
            dev = core.g_dev[bounded]
            unb[j] += m - bounded.sum()
            is_sum[j] += interval_score(dev, half, alpha).sum()
            cov_sum[j] += (dev <= half).sum()
            n_b[j] += bounded.sum()
            if pen is not None:
                pen_sum[j] += pen[s_idx] * (m - bounded.sum())
        n_val += m
    if n_val == 0:
        raise ValueError("no snapshot with at least two calibration sensors")
    grid = [
        {
            "multiplier": float(mult), "eta_km": eta, "n_val": float(n_val), "unbounded_frac": unb[j] / n_val,
            "val_is_bounded": is_sum[j] / n_b[j] if n_b[j] else float("inf"),
            "val_cov_bounded": cov_sum[j] / n_b[j] if n_b[j] else float("nan"),
        }
        for j, (mult, eta) in enumerate(zip(multipliers, etas, strict=True))
    ]
    if pen is None:
        best = min(grid, key=lambda r: (r["unbounded_frac"], r["val_is_bounded"], -r["eta_km"]))
    else:
        for j, row in enumerate(grid):
            row["val_is_penalised"] = float((is_sum[j] + pen_sum[j]) / n_val)
        best = min(grid, key=lambda r: (r["val_is_penalised"], -r["eta_km"]))
    return float(best["eta_km"]), grid
