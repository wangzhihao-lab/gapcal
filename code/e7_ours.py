"""Ours for E7: matching, calibratability, Ours-M, Ours-PAC, the separated variant, a_0 and the block m*.

Specification: plan/E7_design.md sections 3.2-3.5; theory in plan/theory_P1-P3.md sections 2.2, 2.5,
3.2, 3.4, 4.3b, 4.4 and 5.

* Configurations phi = (log d1, log d5, n_r) are standardised with the mean and standard deviation of the
  pseudo-unit pool; matching is Euclidean in the standardised space and uses no labels.
* Two-sided calibratability (diagnostic since design 3.5): D_k(v) is the distance to the k_u-th nearest
  pseudo-unit; tau is the 0.99 quantile, over (at most 5,000 subsampled) pseudo-units, of the distance to
  the k_u-th nearest pseudo-unit in another mask. D_k(v) > tau flags v as not calibratable; Ours-PAC also
  needs m(v) >= 9 distinct sensors.
* One-sided calibratability (design 3.5 item 2, Theorem 3.3): sparse-order coordinates
  z = (log d1, log d5, -n_r), standardised with the pool (every component grows with sparsity);
  Delta+(v, u) = || max(0, z_v - z_u) ||_2 is how much sparser v is than u; D_k+(v) is the k_u-th smallest
  Delta+ over the pool and tau+ the 0.99 quantile of the same statistic of (at most 5,000) pseudo-units
  against the pseudo-units of other masks. D_k+(v) > tau+ flags v; Ours-PAC also needs m(v) >= 9. A target
  that is denser than k_u pseudo-units in every component is never flagged.
* Influence overlap a_0(v) (design 3.5 item 4): share of test times at which the k nearest valid O sensors
  of v contain the own sensor of a matched pseudo-unit (the separation condition of Theorem 1.1).
* Ours-M (Theorem 2.1(a)): the k_u nearest pseudo-units (duplicates of a sensor allowed); every unit has total
  weight 1/(k_u + 1), shared equally by its valid calibration residuals, plus an atom 1/(k_u + 1) at +inf;
  the half-width is the 1 - alpha weighted quantile.
* Ours-PAC (Theorem 2.1(b) / 1.1): pseudo-units by increasing distance, the nearest one per sensor, up to
  m_max; Q_u is the ceil((1 - alpha) n)-th smallest valid residual of unit u; the half-width is the r-th
  smallest Q, r = ceil((1 - delta)(m + 1)), and +inf when r > m.
* Separated variant: greedy, in the same order, units whose sensors are pairwise and from the target at
  least d apart (physical distance).

Imported by code/e7_ours_smoke.py and the E7 worker; not run on its own.
"""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

_CODE_DIR = str(Path(__file__).resolve().parent)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from e7_common import E7Config, GammaMasks
from uk_core import neighbour_table
from uk_gate1 import Dataset, feature_transform, geometry

__all__ = [
    "BlockMStar",
    "Matches",
    "OneSidedCalib",
    "Standardizer",
    "block_descriptor",
    "block_mstar",
    "calib_threshold",
    "calib_threshold_onesided",
    "calibratable_flags",
    "calibratable_flags_onesided",
    "influence_overlap",
    "match_targets",
    "needed_halfwidth",
    "onesided_dk",
    "ours_m",
    "ours_m_batch",
    "ours_pac",
    "ours_pac_batch",
    "pac_rank",
    "separated_pac",
    "sparse_coords",
]

logger = logging.getLogger(__name__)

_RANK_TOL = 1e-9
_CDF_TOL = 1e-10


# ----------------------------------------------------------------------------- standardisation


@dataclass(frozen=True)
class Standardizer:
    """Column-wise standardisation with the mean and standard deviation of a reference set.

    Attributes:
        mean: (p,) column means.
        std: (p,) column standard deviations (1 where a column is constant).
    """

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Standardizer:
        """Fit on a reference set.

        Args:
            x: (N, p) reference rows (the pseudo-unit pool).

        Returns:
            The fitted Standardizer.

        Raises:
            ValueError: If x has no rows.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] == 0:
            raise ValueError("cannot standardise with an empty reference set")
        sd = x.std(axis=0)
        return cls(mean=x.mean(axis=0), std=np.where(sd < 1e-12, 1.0, sd))

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardise rows (N, p) with the reference mean and standard deviation."""
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std


# ----------------------------------------------------------------------------- calibratability and matching


def calib_threshold(z_pool: np.ndarray, mask_ids: np.ndarray, cfg: E7Config, seed: int) -> float:
    """Threshold tau: tau_quantile of each pseudo-unit's distance to its k_u-th nearest unit in another mask.

    Args:
        z_pool: (N_u, p) standardised configurations of the pseudo-units.
        mask_ids: (N_u,) mask of every pseudo-unit.
        cfg: E7 settings (k_u, tau_quantile, tau_max_units).
        seed: Seed of the subsample of at most tau_max_units pseudo-units.

    Returns:
        tau (inf if the quantile falls on units without k_u units in other masks).

    Raises:
        ValueError: If the pool is empty.
    """
    n = z_pool.shape[0]
    if n == 0:
        raise ValueError("empty pseudo-unit pool")
    mask_ids = np.asarray(mask_ids)
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(n, size=cfg.tau_max_units, replace=False)) if n > cfg.tau_max_units else np.arange(n)
    _, counts = np.unique(mask_ids, return_counts=True)
    kq = int(min(n, cfg.k_u + counts.max()))
    dist, idx = cKDTree(z_pool).query(z_pool[sub], k=kq)
    dist = np.asarray(dist).reshape(sub.size, kq)
    idx = np.asarray(idx).reshape(sub.size, kq)
    other = mask_ids[idx] != mask_ids[sub][:, None]
    cum = np.cumsum(other, axis=1)
    has = cum[:, -1] >= cfg.k_u
    pos = np.argmax(cum >= cfg.k_u, axis=1)
    dk = np.where(has, dist[np.arange(sub.size), pos], np.inf)
    if np.all(np.isfinite(dk)):
        return float(np.quantile(dk, cfg.tau_quantile))
    return float(np.quantile(dk, cfg.tau_quantile, method="inverted_cdf"))


@dataclass(frozen=True)
class Matches:
    """Geometric matches of the targets in the pseudo-unit pool.

    Attributes:
        m_idx: (n_t, k) the k = min(k_u, N_u) nearest pseudo-units (Ours-M), nearest first.
        m_dist: (n_t, k) their standardised distances.
        pac_idx: (n_t, m_max) the nearest pseudo-unit of each sensor, by distance (Ours-PAC), -1 padded.
        pac_dist: (n_t, m_max) their distances, NaN padded.
        m: (n_t,) number of PAC units, min(m_max, number of distinct sensors in the pool).
        d1: (n_t,) D_1(v), distance to the nearest pseudo-unit.
        dk: (n_t,) D_k(v), distance to the k_u-th nearest pseudo-unit (inf if the pool has fewer).
        sensor_order: Per target, the nearest pseudo-unit of every distinct sensor, by distance.
    """

    m_idx: np.ndarray
    m_dist: np.ndarray
    pac_idx: np.ndarray
    pac_dist: np.ndarray
    m: np.ndarray
    d1: np.ndarray
    dk: np.ndarray
    sensor_order: tuple[np.ndarray, ...]


def match_targets(
    z_targets: np.ndarray, z_pool: np.ndarray, pool_sensor: np.ndarray, cfg: E7Config, chunk: int = 256
) -> Matches:
    """Match every target to the pseudo-unit pool in standardised configuration space.

    Args:
        z_targets: (n_t, p) standardised configurations of the targets.
        z_pool: (N_u, p) standardised configurations of the pseudo-units.
        pool_sensor: (N_u,) masked sensor of every pseudo-unit.
        cfg: E7 settings (k_u, m_max).
        chunk: Targets per distance block.

    Returns:
        Matches (ties in distance are broken by pool order).

    Raises:
        ValueError: If the pool is empty.
    """
    nt, nu = z_targets.shape[0], z_pool.shape[0]
    if nu == 0:
        raise ValueError("empty pseudo-unit pool")
    pool_sensor = np.asarray(pool_sensor)
    k = min(cfg.k_u, nu)
    m_idx = np.empty((nt, k), dtype=int)
    m_dist = np.empty((nt, k))
    pac_idx = np.full((nt, cfg.m_max), -1, dtype=int)
    pac_dist = np.full((nt, cfg.m_max), np.nan)
    m = np.zeros(nt, dtype=int)
    orders: list[np.ndarray] = []
    for c0 in range(0, nt, chunk):
        dmat = cdist(z_targets[c0 : c0 + chunk], z_pool)
        order = np.argsort(dmat, axis=1, kind="stable")
        for r in range(dmat.shape[0]):
            v = c0 + r
            o = order[r]
            m_idx[v] = o[:k]
            m_dist[v] = dmat[r, o[:k]]
            _, first = np.unique(pool_sensor[o], return_index=True)
            per_sensor = o[np.sort(first)]
            orders.append(per_sensor)
            mm = min(cfg.m_max, per_sensor.size)
            pac_idx[v, :mm] = per_sensor[:mm]
            pac_dist[v, :mm] = dmat[r, per_sensor[:mm]]
            m[v] = mm
    dk = m_dist[:, k - 1].copy() if nu >= cfg.k_u else np.full(nt, np.inf)
    return Matches(m_idx=m_idx, m_dist=m_dist, pac_idx=pac_idx, pac_dist=pac_dist, m=m,
                   d1=m_dist[:, 0].copy(), dk=dk, sensor_order=tuple(orders))


def calibratable_flags(matches: Matches, tau: float, cfg: E7Config) -> tuple[np.ndarray, np.ndarray]:
    """Calibratability flags of the targets (only geometry).

    Args:
        matches: Output of match_targets.
        tau: Threshold of calib_threshold.
        cfg: E7 settings (m_min).

    Returns:
        (ok_m, ok_pac): ok_m is D_k(v) <= tau; ok_pac additionally needs m(v) >= m_min.
    """
    ok_m = matches.dk <= tau
    return ok_m, ok_m & (matches.m >= cfg.m_min)


# ----------------------------------------------------------------------------- one-sided calibratability

_SPARSE_SIGN = np.array([1.0, 1.0, -1.0])


def sparse_coords(z: np.ndarray) -> np.ndarray:
    """Standardised (log d1, log d5, n_r) -> sparse-order coordinates (log d1, log d5, -n_r).

    Standardising -n_r with the pool's mean and standard deviation equals negating the standardised n_r, so
    the same Standardizer serves both; every component of the result grows with sparsity.

    Args:
        z: (N, 3) configurations standardised with the pseudo-unit pool (Standardizer).

    Returns:
        (N, 3) sparse-order coordinates.

    Raises:
        ValueError: If z is not (N, 3).
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 3:
        raise ValueError(f"expected (N, 3) configurations, got shape {z.shape}")
    return z * _SPARSE_SIGN


def _onesided_sq(zq: np.ndarray, zr: np.ndarray) -> np.ndarray:
    """Squared Delta+ of query rows against reference rows: sum_j max(0, zq_j - zr_j)^2, (n_q, n_r)."""
    out = np.zeros((zq.shape[0], zr.shape[0]))
    for j in range(zq.shape[1]):
        diff = zq[:, j, None] - zr[None, :, j]
        np.maximum(diff, 0.0, out=diff)
        out += diff * diff
    return out


def onesided_dk(
    z_targets: np.ndarray, z_pool: np.ndarray, k_u: int, chunk: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """D_1+(v) and D_k+(v): the smallest and the k_u-th smallest Delta+(v, u) over the pseudo-unit pool.

    Args:
        z_targets: (n_t, 3) standardised configurations (log d1, log d5, n_r) of the targets.
        z_pool: (N_u, 3) standardised configurations of the pseudo-units.
        k_u: Rank of D_k+.
        chunk: Targets per block.

    Returns:
        (d1_plus, dk_plus), each (n_t,); dk_plus is inf if the pool has fewer than k_u units.

    Raises:
        ValueError: If the pool is empty.
    """
    zt, zp = sparse_coords(z_targets), sparse_coords(z_pool)
    nt, nu = zt.shape[0], zp.shape[0]
    if nu == 0:
        raise ValueError("empty pseudo-unit pool")
    d1 = np.empty(nt)
    dk = np.full(nt, np.inf)
    for c0 in range(0, nt, chunk):
        d2 = _onesided_sq(zt[c0 : c0 + chunk], zp)
        d1[c0 : c0 + chunk] = np.sqrt(d2.min(axis=1))
        if nu >= k_u:
            dk[c0 : c0 + chunk] = np.sqrt(np.partition(d2, k_u - 1, axis=1)[:, k_u - 1])
    return d1, dk


def calib_threshold_onesided(
    z_pool: np.ndarray, mask_ids: np.ndarray, cfg: E7Config, seed: int, chunk: int = 256
) -> float:
    """Threshold tau+: tau_quantile of each pseudo-unit's k_u-th smallest Delta+ to units of other masks.

    The subsample of at most tau_max_units pseudo-units is drawn exactly as in calib_threshold, so the same
    seed gives the same reference units for both thresholds.

    Args:
        z_pool: (N_u, 3) standardised configurations (log d1, log d5, n_r) of the pseudo-units.
        mask_ids: (N_u,) mask of every pseudo-unit.
        cfg: E7 settings (k_u, tau_quantile, tau_max_units).
        seed: Seed of the subsample.
        chunk: Reference units per block.

    Returns:
        tau+ (inf if the quantile falls on units without k_u units in other masks).

    Raises:
        ValueError: If the pool is empty.
    """
    zp = sparse_coords(z_pool)
    n = zp.shape[0]
    if n == 0:
        raise ValueError("empty pseudo-unit pool")
    if n < cfg.k_u:
        return float("inf")
    mask_ids = np.asarray(mask_ids)
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(n, size=cfg.tau_max_units, replace=False)) if n > cfg.tau_max_units else np.arange(n)
    dk = np.empty(sub.size)
    for c0 in range(0, sub.size, chunk):
        s = sub[c0 : c0 + chunk]
        d2 = _onesided_sq(zp[s], zp)
        d2[mask_ids[s][:, None] == mask_ids[None, :]] = np.inf
        dk[c0 : c0 + chunk] = np.sqrt(np.partition(d2, cfg.k_u - 1, axis=1)[:, cfg.k_u - 1])
    if np.all(np.isfinite(dk)):
        return float(np.quantile(dk, cfg.tau_quantile))
    return float(np.quantile(dk, cfg.tau_quantile, method="inverted_cdf"))


@dataclass(frozen=True)
class OneSidedCalib:
    """One-sided calibratability of the targets (Theorem 3.3; design 3.5 item 2).

    Attributes:
        ok_m: (n_t,) D_k+(v) <= tau+.
        ok_pac: (n_t,) ok_m and m(v) >= m_min (m from the two-sided matching used by Ours-PAC).
        d1_plus: (n_t,) D_1+(v).
        dk_plus: (n_t,) D_k+(v).
        tau_plus: The threshold tau+.
    """

    ok_m: np.ndarray
    ok_pac: np.ndarray
    d1_plus: np.ndarray
    dk_plus: np.ndarray
    tau_plus: float


def calibratable_flags_onesided(
    z_targets: np.ndarray, z_pool: np.ndarray, pool_mask: np.ndarray, m: np.ndarray, cfg: E7Config, seed: int
) -> OneSidedCalib:
    """One-sided calibratability flags (only geometry): flag v if D_k+(v) > tau+.

    The intervals still use the two-sided nearest pseudo-units (Theorem 1.1); only the flag is one-sided.

    Args:
        z_targets: (n_t, 3) standardised configurations (log d1, log d5, n_r) of the targets.
        z_pool: (N_u, 3) standardised configurations of the pseudo-units.
        pool_mask: (N_u,) mask of every pseudo-unit.
        m: (n_t,) number of Ours-PAC units of every target (Matches.m).
        cfg: E7 settings (k_u, m_min, tau_quantile, tau_max_units).
        seed: Seed of the subsample of tau+ (use the seed of calib_threshold to share its subsample).

    Returns:
        OneSidedCalib.
    """
    tau_plus = calib_threshold_onesided(z_pool, pool_mask, cfg, seed)
    d1p, dkp = onesided_dk(z_targets, z_pool, cfg.k_u)
    ok_m = dkp <= tau_plus
    return OneSidedCalib(ok_m=ok_m, ok_pac=ok_m & (np.asarray(m) >= cfg.m_min), d1_plus=d1p, dk_plus=dkp,
                         tau_plus=tau_plus)


def separated_pac(
    matches: Matches, pool_sensor: np.ndarray, targets: np.ndarray, dist: np.ndarray, d_sep: float, m_max: int
) -> tuple[np.ndarray, np.ndarray]:
    """Separated Ours-PAC units: greedy, by configuration distance, physically d_sep apart.

    A unit is taken if its sensor is at least d_sep from the target and from the sensor of every unit
    taken before; candidates are the per-sensor nearest units (a later unit of the same sensor is never
    farther than d_sep from it, so this equals the greedy pass over all units).

    Args:
        matches: Output of match_targets.
        pool_sensor: (N_u,) masked sensor of every pseudo-unit.
        targets: (n_t,) target sensors, in the order of the matches.
        dist: (n, n) physical distance matrix (km).
        d_sep: Separation distance d (km).
        m_max: Maximum number of units.

    Returns:
        (sep_idx, m_sep): (n_t, m_max) selected pseudo-units (-1 padded) and their number (n_t,).
    """
    pool_sensor = np.asarray(pool_sensor)
    nt = len(matches.sensor_order)
    sep_idx = np.full((nt, m_max), -1, dtype=int)
    m_sep = np.zeros(nt, dtype=int)
    for v in range(nt):
        blocked = dist[targets[v]] < d_sep
        taken = 0
        for u in matches.sensor_order[v]:
            s = pool_sensor[u]
            if blocked[s]:
                continue
            sep_idx[v, taken] = u
            taken += 1
            if taken == m_max:
                break
            blocked |= dist[s] < d_sep
        m_sep[v] = taken
    return sep_idx, m_sep


# ----------------------------------------------------------------------------- half-widths


def _rank(level: float, n: int) -> int:
    """ceil(level * n) with a tolerance against floating-point excess (e.g. 0.9 * 30 -> 27)."""
    return math.ceil(level * n - _RANK_TOL)


def pac_rank(m: int, delta: float) -> int:
    """Rank r = ceil((1 - delta)(m + 1)) of Ours-PAC (r > m means an infinite half-width)."""
    return _rank(1.0 - delta, m + 1)


def _weighted_quantile_with_atom(vals: np.ndarray, w: np.ndarray, level: float) -> float:
    """Smallest value whose cumulative weight reaches level; inf if the finite weights never do."""
    if vals.size == 0:
        return float("inf")
    order = np.argsort(vals, kind="stable")
    cw = np.cumsum(w[order])
    hit = np.flatnonzero(cw >= level - _CDF_TOL)
    return float(vals[order[hit[0]]]) if hit.size else float("inf")


def ours_m(residual_arrays: np.ndarray | Sequence[np.ndarray], alpha: float) -> float:
    """Ours-M half-width: equal-weight pooling of units plus an atom at +inf (Theorem 2.1(a)).

    Every unit with at least one valid residual gets total weight 1/(K + 1), shared equally by its valid
    residuals; +inf gets 1/(K + 1); K is the number of such units. The half-width is
    inf{q : (1/(K + 1)) sum_i F_i(q) >= 1 - alpha}.

    Args:
        residual_arrays: (K, n_times) array with NaN for invalid entries, or a sequence of 1-D arrays (one
            per unit, NaN dropped). Units without a valid residual are left out of K.
        alpha: Miscoverage level.

    Returns:
        The half-width (inf if the units' weight cannot reach 1 - alpha, e.g. K < (1 - alpha) / alpha).
    """
    level = 1.0 - alpha
    if isinstance(residual_arrays, np.ndarray) and residual_arrays.ndim == 2:
        r = residual_arrays
        valid = ~np.isnan(r)
        n_i = valid.sum(axis=1)
        k = int((n_i > 0).sum())
        if k == 0:
            return float("inf")
        w_i = np.where(n_i > 0, 1.0 / ((k + 1) * np.maximum(n_i, 1)), 0.0)
        return _weighted_quantile_with_atom(r[valid].astype(np.float64),
                                            np.broadcast_to(w_i[:, None], r.shape)[valid], level)
    rows = [np.asarray(a, dtype=np.float64).ravel() for a in residual_arrays]
    rows = [a[~np.isnan(a)] for a in rows]
    rows = [a for a in rows if a.size > 0]
    k = len(rows)
    if k == 0:
        return float("inf")
    vals = np.concatenate(rows)
    w = np.concatenate([np.full(a.size, 1.0 / ((k + 1) * a.size)) for a in rows])
    return _weighted_quantile_with_atom(vals, w, level)


def ours_m_batch(unit_res: np.ndarray, idx: np.ndarray, alpha: float) -> np.ndarray:
    """Ours-M half-widths of many targets.

    Args:
        unit_res: (n_units, n_times) residuals of the pseudo-units (NaN invalid).
        idx: (n_t, k) rows of unit_res matched to each target (-1 entries are ignored).
        alpha: Miscoverage level.

    Returns:
        (n_t,) half-widths.
    """
    out = np.empty(idx.shape[0])
    for v in range(idx.shape[0]):
        rows = idx[v][idx[v] >= 0]
        out[v] = ours_m(unit_res[rows], alpha)
    return out


def needed_halfwidth(res: np.ndarray, alpha: float) -> float | np.ndarray:
    """Needed half-width Q_u(alpha): the ceil((1 - alpha) n)-th smallest valid residual.

    Args:
        res: 1-D residuals of one unit, or 2-D (n_units, n_times); NaN marks invalid entries.
        alpha: Miscoverage level.

    Returns:
        A float for 1-D input, an (n_units,) array for 2-D input; NaN where a unit has no valid residual.
    """
    a = np.asarray(res, dtype=np.float64)
    if a.ndim == 1:
        v = a[~np.isnan(a)]
        if v.size == 0:
            return float("nan")
        r = min(max(_rank(1.0 - alpha, v.size), 1), v.size)
        return float(np.partition(v, r - 1)[r - 1])
    n_i = (~np.isnan(a)).sum(axis=1)
    s = np.sort(a, axis=1)
    r = np.array([min(max(_rank(1.0 - alpha, int(n)), 1), max(int(n), 1)) for n in n_i])
    q = s[np.arange(a.shape[0]), r - 1]
    return np.where(n_i > 0, q, np.nan)


def ours_pac(Q: np.ndarray, alpha: float, delta: float) -> float:
    """Ours-PAC half-width: the r-th smallest needed half-width, r = ceil((1 - delta)(m + 1)).

    Args:
        Q: (m,) needed half-widths of the matched units at level alpha (NaN entries dropped), or a 2-D
            (m, n_times) residual array from which they are computed with needed_halfwidth(., alpha).
        alpha: Miscoverage level (used only for 2-D input).
        delta: PAC level.

    Returns:
        The half-width; inf if r > m (in particular m < 9 for delta = 0.1).
    """
    q = np.asarray(Q, dtype=np.float64)
    if q.ndim == 2:
        q = np.asarray(needed_halfwidth(q, alpha), dtype=np.float64)
    q = q[~np.isnan(q)]
    m = q.size
    r = pac_rank(m, delta)
    if r > m:
        return float("inf")
    return float(np.partition(q, r - 1)[r - 1])


def ours_pac_batch(q_units: np.ndarray, idx: np.ndarray, delta: float) -> np.ndarray:
    """Ours-PAC half-widths of many targets.

    Args:
        q_units: (n_units,) needed half-widths (NaN for units without valid residuals).
        idx: (n_t, m_max) rows of q_units matched to each target, -1 padded.
        delta: PAC level.

    Returns:
        (n_t,) half-widths.
    """
    out = np.empty(idx.shape[0])
    for v in range(idx.shape[0]):
        rows = idx[v][idx[v] >= 0]
        out[v] = ours_pac(q_units[rows], 0.0, delta)
    return out


# ----------------------------------------------------------------------------- a_0 and block m*


def influence_overlap(
    ds: Dataset, obs: np.ndarray, targets: np.ndarray, match_idx: np.ndarray, pool_sensor: np.ndarray,
    ts: np.ndarray, cfg: E7Config,
) -> np.ndarray:
    """Influence overlap a_0(v) (design 3.5 item 4; only geometry and the missingness of O).

    S(v) is the set of the own sensors of the pseudo-units matched to v (not their whole masks). At every
    time where v has a valid neighbour, the influence set is the k nearest valid O sensors among the
    k_search nearest (gate-1 rule); a_0(v) is the share of those times at which it contains a sensor of S(v),
    i.e. at which v and one of its pseudo-units are not separated in influence (Theorem 1.1).

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        targets: (n_t,) target sensors.
        match_idx: (n_t, m) pseudo-units matched to each target (-1 entries ignored), e.g. Matches.m_idx
            (Ours-M) or Matches.pac_idx (Ours-PAC).
        pool_sensor: (N_u,) own sensor of every pseudo-unit (PseudoUnits.sensor).
        ts: Times (the test times of the deployment); the readings of the targets are not used.
        cfg: E7 settings (k, k_search).

    Returns:
        (n_t,) a_0, NaN if v has no time with a valid neighbour (0 if no pseudo-unit is matched).
    """
    targets = np.asarray(targets, dtype=int)
    pool_sensor = np.asarray(pool_sensor)
    tab = neighbour_table(ds.dist, targets, obs, cfg.k_search)
    mv = ds.valid[ts[:, None, None], tab.idx[None, :, :]]
    sel = mv & (np.cumsum(mv, axis=2) <= cfg.k)
    n_sel = sel.sum(axis=2)
    a0 = np.full(targets.size, np.nan)
    for v in range(targets.size):
        okt = n_sel[:, v] > 0
        if not okt.any():
            continue
        ids = match_idx[v][match_idx[v] >= 0]
        if ids.size == 0:
            a0[v] = 0.0
            continue
        inside = np.isin(tab.idx[v], np.unique(pool_sensor[ids]))
        a0[v] = float((sel[okt, v, :] & inside[None, :]).any(axis=1).mean())
    return a0


def block_descriptor(ds: Dataset, members: np.ndarray, context: np.ndarray) -> np.ndarray:
    """Block descriptor (log|A|, median and 90% quantile of the members' log d1, median n_r).

    Args:
        ds: Dataset.
        members: Sensors of the block A.
        context: Its context sensors.

    Returns:
        (4,) descriptor.
    """
    g = geometry(ds.dist[np.ix_(members, context)], ds.r_sph)
    ld1 = feature_transform(g)[:, 0]
    return np.array([np.log(members.size), np.median(ld1), np.quantile(ld1, 0.9), np.median(g[:, 2])])


@dataclass(frozen=True)
class BlockMStar:
    """Deployment-level m* (Corollary 1.3 with the whole T as one unit).

    Attributes:
        m_star: Masks selected greedily: descriptor distance <= h, pairwise and from T at least d apart.
        n_within_h: Masks with standardised descriptor distance <= h.
        nearest: Smallest standardised descriptor distance from T to a mask.
        selected: Indices of the selected masks.
    """

    m_star: int
    n_within_h: int
    nearest: float
    selected: np.ndarray


def block_mstar(
    ds: Dataset, obs: np.ndarray, unobs: np.ndarray, masks: GammaMasks, cfg: E7Config, d_sep: float,
    h: float = 1.0,
) -> BlockMStar:
    """m* of the whole deployment: how many Gamma masks look like T and are physically separated.

    Descriptors of the masks (against O minus M_k) and of T (against O) are standardised with the masks'
    mean and standard deviation. Masks within distance h of T are visited by increasing distance and kept
    if their minimum physical distance to T and to every kept mask is at least d_sep.

    Args:
        ds: Dataset.
        obs: Observed sensors O.
        unobs: Targets T.
        masks: The static masks.
        cfg: E7 settings (unused; kept for a uniform interface).
        d_sep: Separation distance d (km).
        h: Descriptor-distance radius (1 = one standard deviation).

    Returns:
        BlockMStar.
    """
    del cfg
    desc = np.stack([block_descriptor(ds, mk, np.setdiff1d(obs, mk, assume_unique=True)) for mk in masks.masks])
    st = Standardizer.fit(desc)
    z = st.transform(desc)
    zt = st.transform(block_descriptor(ds, np.asarray(unobs, dtype=int), obs)[None, :])[0]
    dd = np.linalg.norm(z - zt, axis=1)
    cand = np.flatnonzero(dd <= h)
    cand = cand[np.argsort(dd[cand], kind="stable")]
    selected: list[int] = []
    for k in cand:
        mk = masks.masks[k]
        if ds.dist[np.ix_(mk, unobs)].min() < d_sep:
            continue
        if any(ds.dist[np.ix_(mk, masks.masks[j])].min() < d_sep for j in selected):
            continue
        selected.append(int(k))
    return BlockMStar(m_star=len(selected), n_within_h=int(cand.size), nearest=float(dd.min()),
                      selected=np.asarray(selected, dtype=int))
