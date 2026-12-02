"""Core pieces of the U-K premise check.

Geometry (great-circle distances), the three hold-out schemes, the three
predictors (IDW, kNN mean, linear regression on the readings of the k nearest
observed sensors), split conformal, and GeoConformal (arXiv 2412.08661):

* GeoCP, Algorithm 1 of the paper: Gaussian distance decay
  w_i = exp(-0.5 * (d_i / b)^2), weights normalised over the calibration points
  only, q = score_(k) with k the smallest index whose cumulative weight >= 1 - eps.
  This is also the default of the authors' package (include_test_atom=False).
* GeoCP + test atom, Appendix C of v3: the test point keeps its own weight
  K(0) = 1 in the normaliser; if the calibration weights cannot reach 1 - eps
  the interval is infinite.

Imported by uk_pilot.py; not run on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

__all__ = [
    "EARTH_RADIUS_KM",
    "NeighbourTable",
    "fit_lr",
    "gather_predictions",
    "geocp_quantiles",
    "haversine_matrix",
    "holdout_cluster",
    "holdout_isolated",
    "holdout_random",
    "local_xy_km",
    "neighbour_table",
    "split_conformal_q",
]

EARTH_RADIUS_KM = 6371.0088


def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distances in km.

    Args:
        lat: Latitudes in degrees, shape (n,).
        lon: Longitudes in degrees, shape (n,).

    Returns:
        Symmetric (n, n) matrix of distances in km with zero diagonal.
    """
    phi = np.radians(lat)[:, None]
    lam = np.radians(lon)[:, None]
    dphi = phi - phi.T
    dlam = lam - lam.T
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi) * np.cos(phi.T) * np.sin(dlam / 2.0) ** 2
    d = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    np.fill_diagonal(d, 0.0)
    return d


def local_xy_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Equirectangular projection around the centroid, in km (for k-means only)."""
    lat0 = np.radians(lat.mean())
    x = EARTH_RADIUS_KM * np.cos(lat0) * np.radians(lon - lon.mean())
    y = EARTH_RADIUS_KM * np.radians(lat - lat.mean())
    return np.column_stack([x, y])


def holdout_random(n: int, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Random hold-out: round(frac * n) sensors drawn uniformly."""
    size = int(round(frac * n))
    return np.sort(rng.choice(n, size=size, replace=False))


def holdout_cluster(
    xy: np.ndarray, frac: float, n_clusters: int, seed: int, rng: np.random.Generator
) -> np.ndarray:
    """Clustered hold-out: k-means on coordinates, whole clusters until about frac * n.

    Clusters are visited once in random order; a cluster is added only if it brings
    the hold-out size closer to round(frac * n).

    Args:
        xy: Planar coordinates in km, shape (n, 2).
        frac: Target hold-out fraction.
        n_clusters: Number of k-means clusters.
        seed: k-means random_state.
        rng: Generator for the cluster order.

    Returns:
        Sorted indices of the held-out sensors.
    """
    n = xy.shape[0]
    target = int(round(frac * n))
    labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(xy)
    chosen: list[int] = []
    for c in rng.permutation(n_clusters):
        members = np.flatnonzero(labels == c)
        if abs(len(chosen) + members.size - target) < abs(len(chosen) - target):
            chosen.extend(members.tolist())
    return np.sort(np.asarray(chosen, dtype=int))


def holdout_isolated(dist: np.ndarray, frac: float) -> np.ndarray:
    """Isolated hold-out: the frac * n sensors with the largest nearest-neighbour distance."""
    n = dist.shape[0]
    d = dist + np.diag(np.full(n, np.inf))
    nn = d.min(axis=1)
    size = int(round(frac * n))
    order = np.argsort(-nn, kind="stable")
    return np.sort(order[:size])


@dataclass(frozen=True)
class NeighbourTable:
    """Context sensors of each target, sorted by distance.

    Attributes:
        idx: (n_targets, K) indices of context sensors, nearest first.
        dist: (n_targets, K) their distances in km.
    """

    idx: np.ndarray
    dist: np.ndarray


def neighbour_table(dist: np.ndarray, targets: np.ndarray, context: np.ndarray, k_search: int) -> NeighbourTable:
    """Sort the context sensors of every target by great-circle distance.

    Args:
        dist: Full (n, n) distance matrix in km.
        targets: Indices of the sensors to predict.
        context: Indices of the sensors whose readings may be used.
        k_search: How many nearest context sensors to keep (missing readings are skipped).

    Returns:
        NeighbourTable with the k_search nearest context sensors per target.
    """
    d = dist[np.ix_(targets, context)]
    k = min(k_search, context.size)
    order = np.argsort(d, axis=1, kind="stable")[:, :k]
    return NeighbourTable(idx=context[order], dist=np.take_along_axis(d, order, axis=1))


def gather_predictions(
    values: np.ndarray,
    valid: np.ndarray,
    ts: np.ndarray,
    table: NeighbourTable,
    k: int,
    dist_floor_km: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """kNN mean, IDW and linear-regression features for targets at times ts.

    At each time the k nearest context sensors with a valid reading are used.

    Args:
        values: (T, n) readings.
        valid: (T, n) validity mask.
        ts: Time indices, shape (nt,).
        table: Neighbour table of the targets.
        k: Number of neighbours.
        dist_floor_km: Floor on distances in the IDW weights (co-located sensors).

    Returns:
        Tuple (knn, idw, feats, ok): knn and idw are (nt, n_targets); feats is
        (nt, n_targets, k) with the readings of the 1st..kth nearest valid
        neighbour (missing slots filled with the kNN mean); ok marks where at
        least one valid neighbour exists.
    """
    v = values[ts][:, table.idx]
    m = valid[ts][:, table.idx]
    cum = np.cumsum(m, axis=2)
    sel = m & (cum <= k)
    n_sel = sel.sum(axis=2)
    vz = np.where(sel, v, 0.0)
    knn = vz.sum(axis=2) / np.maximum(n_sel, 1)
    w = sel / np.maximum(table.dist, dist_floor_km)[None, :, :]
    idw = (w * vz).sum(axis=2) / np.maximum(w.sum(axis=2), 1e-12)
    feats = np.empty(v.shape[:2] + (k,), dtype=np.float64)
    for j in range(k):
        mj = sel & (cum == j + 1)
        fj = np.where(mj, v, 0.0).sum(axis=2)
        feats[..., j] = np.where(mj.any(axis=2), fj, knn)
    ok = n_sel > 0
    return knn, idw, feats, ok


def fit_lr(feats: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ordinary least squares with intercept; returns coefficients (k + 1,)."""
    x = np.column_stack([np.ones(feats.shape[0]), feats])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta


def split_conformal_q(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal half-width: the ceil((n+1)(1-alpha))-th smallest score."""
    n = scores.size
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    return float(np.partition(scores, rank - 1)[rank - 1])


def geocp_quantiles(
    sorted_scores: np.ndarray,
    sorted_locs: np.ndarray,
    dist_query: np.ndarray,
    bandwidth: float,
    alpha: float,
    chunk: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """GeoConformal half-widths for a set of query locations.

    Args:
        sorted_scores: Calibration scores in ascending order, shape (m,).
        sorted_locs: Sensor index of each sorted score, shape (m,).
        dist_query: (n_query, n) distances in km from each query location to every sensor.
        bandwidth: Gaussian bandwidth b in km.
        alpha: Miscoverage level eps.
        chunk: Query rows processed at once (memory bound).

    Returns:
        Tuple (q_alg1, q_atom), each (n_query,): Algorithm 1 (normalised over the
        calibration points) and the Appendix-C version with the test atom
        (np.inf where the calibration weights cannot reach 1 - eps).
    """
    nq = dist_query.shape[0]
    q1 = np.empty(nq)
    q2 = np.empty(nq)
    b2 = bandwidth * bandwidth
    cal_sensors = np.unique(sorted_locs)
    for start in range(0, nq, chunk):
        d_s = dist_query[start : start + chunk]
        dmin = d_s[:, cal_sensors].min(axis=1, keepdims=True)
        # Kernel per sensor first (relative to the nearest calibration sensor), then
        # expanded to the sorted scores; the shift cancels in Algorithm 1.
        # Columns of sensors outside the calibration set may overflow; they are never used.
        with np.errstate(over="ignore"):
            k_rel = np.exp(-0.5 * (d_s * d_s - dmin * dmin) / b2)
        c = np.cumsum(k_rel[:, sorted_locs], axis=1)
        tot = c[:, -1:]
        k1 = np.argmax(c >= (1.0 - alpha) * tot, axis=1)
        q1[start : start + chunk] = sorted_scores[k1]
        with np.errstate(over="ignore"):
            atom_rel = np.exp(0.5 * dmin * dmin / b2)
        ok = c >= (1.0 - alpha) * (tot + atom_rel)
        has = ok[:, -1]
        k2 = np.argmax(ok, axis=1)
        q2[start : start + chunk] = np.where(has, sorted_scores[k2], np.inf)
    return q1, q2
