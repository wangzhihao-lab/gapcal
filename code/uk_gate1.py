"""U-K gate check 1 (E1-E4, E6, E8 of the U-K pre-review), one worker process.

For every dataset x hold-out scheme x deployment i:
  * Deployment: T (unobserved) and O = the rest. The hold-out fraction f ~ U[0.15, 0.25].
      - random: round(f n) sensors drawn uniformly;
      - cluster: k-means on planar coordinates with K ~ U{8..15}; clusters visited in random
        order, a cluster is added when it brings |T| closer to round(f n) (premise-check rule);
      - isolated (sampled): round(f n) sensors drawn uniformly from the 40% of sensors with the
        largest distance to their nearest other sensor.
  * Predictors as in the premise check: IDW (1/d), kNN mean and linear regression on the
    readings of the k = 5 nearest valid observed sensors; LR trained on random 20% masks
    inside O in the train window.
  * Four calibrations on the same calibration times of the eval window (split conformal, 90%):
      a) random 20% mask inside O (the common practice of the premise check);
      b) leave-one-sensor-out: every O sensor predicted from all other O sensors;
      c) random mask of round(|T| / n * |O|) sensors inside O;
      d) OmniST-style: residuals of the O sensors themselves without masking (own reading is
         part of the context).
  * Coverage on T at evaluation times disjoint from the calibration times, pooled over the
    valid (sensor, time) pairs, as in the premise check.
  * E3 (METR-LA, PEMS-BAY): road-network distance from every T sensor to O (symmetric minimum
    of the two directions, and each direction).
  * E8, label-free predicted coverage: a pool of residuals of sensors masked inside O (a, a
    200-time subsample of b, c, and random disc-shaped block masks) with configuration features
    (log distance to the nearest and to the 5th nearest context sensor, number of context
    sensors within radius r = median distance of a sensor to its 5th nearest other sensor). For
    every T sensor the 1,000 nearest pool samples in standardized feature space give the local
    share of residuals within the half-width; the deployment prediction is the mean over the T
    sensors. Only O readings and geometry are used. Spherical features for every dataset; road
    features as well for METR-LA and PEMS-BAY.

Ground truth of T is never used to fit, calibrate or predict coverage; it is only evaluated.

Outputs in --out-dir: config.json, deploy_level.csv, sensor_level.csv (rewritten after every
dataset x scheme block).

Run (one worker; code/run_gate1.sh starts two of them and then the report):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONHASHSEED=0 .venv/bin/python -I code/uk_gate1.py --data-dir data \
    --out-dir runs/gate1_<stamp>/w1 --log-file logs/gate1_<stamp>_w1.log \
    --datasets metr_la aqi437 --n-random 300 --n-cluster 300 --n-isolated 300

"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import platform
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uk_core import (  # noqa: E402
    NeighbourTable,
    fit_lr,
    gather_predictions,
    haversine_matrix,
    local_xy_km,
    neighbour_table,
    split_conformal_q,
)

logger = logging.getLogger(__name__)

PREDICTORS = ("idw", "knn", "lr")
VARIANTS = ("a", "b", "c", "d")
SCHEMES = ("random", "cluster", "isolated")
TRAIN_FRAC = {"metr_la": 0.7, "pems_bay": 0.7, "aqi36": 0.5, "aqi437": 0.5}
ROAD_DATASETS = ("metr_la", "pems_bay")


@dataclass(frozen=True)
class Gate1Config:
    """Resolved settings (snapshotted to config.json)."""

    alpha: float = 0.1
    frac_lo: float = 0.15
    frac_hi: float = 0.25
    k_clusters_lo: int = 8
    k_clusters_hi: int = 15
    isolated_pool_frac: float = 0.4
    mask_frac: float = 0.2
    k: int = 5
    k_search: int = 30
    n_train_t: int = 2000
    n_cal_t: int = 1000
    n_val_t: int = 500
    n_test_t: int = 2000
    min_valid_frac: float = 0.5
    dist_floor_km: float = 0.001
    batch_t: int = 100
    e8_loo_t: int = 200
    e8_block_lo: float = 0.05
    e8_block_hi: float = 0.25
    e8_k_eff: int = 1000
    radius_rank: int = 5


def stable_seed(*parts: object) -> int:
    """Process-independent seed from the given parts (crc32, never hash())."""
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2**32


@dataclass(frozen=True)
class Dataset:
    """A cleaned dataset with its geometry (distances in km)."""

    name: str
    values: np.ndarray
    valid: np.ndarray
    dist: np.ndarray
    xy: np.ndarray
    r_sph: float
    road: np.ndarray | None
    road_dir: np.ndarray | None
    r_road: float | None
    road_cap_km: float | None


def kth_neighbour_median(d: np.ndarray, k: int) -> float:
    """Median over sensors of the distance to the k-th nearest other sensor."""
    n = d.shape[0]
    dd = d + np.diag(np.full(n, np.inf))
    return float(np.median(np.partition(dd, k - 1, axis=1)[:, k - 1]))


def load_dataset(data_dir: Path, name: str, cfg: Gate1Config) -> Dataset:
    """Load data/clean/<name>.npz (and <name>_road.npz for the traffic data); no pickles allowed.

    Unreachable road pairs (no route through the listed sensors) are set to twice the largest
    finite symmetric road distance, so they rank as the farthest.
    """
    with np.load(data_dir / "clean" / f"{name}.npz", allow_pickle=False) as z:
        values = z["values"].astype(np.float64)
        valid = z["valid"].astype(bool)
        lat, lon, ids = z["lat"], z["lon"], z["ids"]
    dist = haversine_matrix(lat, lon)
    road = road_dir = None
    r_road = cap = None
    if name in ROAD_DATASETS:
        with np.load(data_dir / "clean" / f"{name}_road.npz", allow_pickle=False) as z:
            if not np.array_equal(z["ids"], ids):
                raise ValueError(f"{name}: road matrix ids differ from the dataset ids")
            rd = z["road_km"].astype(np.float64)
        sym = np.minimum(rd, rd.T)
        cap = float(2.0 * np.max(sym[np.isfinite(sym)]))
        road = np.where(np.isfinite(sym), sym, cap)
        road_dir = np.where(np.isfinite(rd), rd, cap)
        r_road = kth_neighbour_median(road, cfg.radius_rank)
    return Dataset(
        name=name, values=values, valid=valid, dist=dist, xy=local_xy_km(lat, lon),
        r_sph=kth_neighbour_median(dist, cfg.radius_rank), road=road, road_dir=road_dir,
        r_road=r_road, road_cap_km=cap,
    )


# ----------------------------------------------------------------------------- hold-outs


def holdout_random(n: int, f: float, rng: np.random.Generator) -> np.ndarray:
    """Random hold-out of round(f n) sensors."""
    size = max(1, int(round(f * n)))
    return np.sort(rng.choice(n, size=size, replace=False))


def holdout_cluster(xy: np.ndarray, f: float, n_clusters: int, km_seed: int, rng: np.random.Generator) -> np.ndarray:
    """Clustered hold-out (premise-check rule) with a fallback if no cluster fits.

    Args:
        xy: Planar coordinates in km.
        f: Target hold-out fraction.
        n_clusters: Number of k-means clusters.
        km_seed: k-means random_state.
        rng: Generator for the cluster order.

    Returns:
        Sorted indices of the held-out sensors.
    """
    n = xy.shape[0]
    target = max(1, int(round(f * n)))
    labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=km_seed).fit_predict(xy)
    chosen: list[int] = []
    for c in rng.permutation(n_clusters):
        members = np.flatnonzero(labels == c)
        if abs(len(chosen) + members.size - target) < abs(len(chosen) - target):
            chosen.extend(members.tolist())
    if not chosen:
        sizes = np.bincount(labels, minlength=n_clusters)
        chosen = np.flatnonzero(labels == int(np.argmin(np.abs(sizes - target)))).tolist()
    return np.sort(np.asarray(chosen, dtype=int))


def holdout_isolated_sampled(dist: np.ndarray, f: float, pool_frac: float, rng: np.random.Generator) -> np.ndarray:
    """round(f n) sensors drawn from the pool_frac share with the largest nearest-neighbour distance."""
    n = dist.shape[0]
    nn = (dist + np.diag(np.full(n, np.inf))).min(axis=1)
    pool_size = int(np.ceil(pool_frac * n))
    pool = np.argsort(-nn, kind="stable")[:pool_size]
    size = min(max(1, int(round(f * n))), pool_size)
    return np.sort(rng.choice(pool, size=size, replace=False))


def sample_times(
    ds: Dataset, observed: np.ndarray, cfg: Gate1Config, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train, calibration, validation and test times; same rule as the premise check.

    Eligible times have at least cfg.min_valid_frac of O reporting (decided on O only); the
    first TRAIN_FRAC of the steps is the train window, the rest the eval window, from which
    disjoint calibration, validation and test times are drawn.
    """
    n_t = ds.values.shape[0]
    split = int(np.floor(TRAIN_FRAC[ds.name] * n_t))
    eligible = ds.valid[:, observed].mean(axis=1) >= cfg.min_valid_frac
    train_pool = np.flatnonzero(eligible[:split])
    eval_pool = split + np.flatnonzero(eligible[split:])
    ts_train = np.sort(rng.choice(train_pool, size=min(cfg.n_train_t, train_pool.size), replace=False))
    need = cfg.n_cal_t + cfg.n_val_t + cfg.n_test_t
    scale = min(1.0, eval_pool.size / need)
    n_cal, n_val, n_test = int(cfg.n_cal_t * scale), int(cfg.n_val_t * scale), int(cfg.n_test_t * scale)
    pick = rng.choice(eval_pool, size=n_cal + n_val + n_test, replace=False)
    return ts_train, np.sort(pick[:n_cal]), np.sort(pick[n_cal : n_cal + n_val]), np.sort(pick[n_cal + n_val :])


# ----------------------------------------------------------------------------- samples


@dataclass
class Samples:
    """Predictions for sensors whose reading is hidden (or not, for variant d)."""

    knn: np.ndarray
    idw: np.ndarray
    feats: np.ndarray
    y: np.ndarray
    loc: np.ndarray
    t: np.ndarray
    geo_sph: np.ndarray | None
    geo_road: np.ndarray | None

    def preds(self, beta: np.ndarray) -> dict[str, np.ndarray]:
        """Predictions of the three predictors (LR with coefficients beta)."""
        return {"idw": self.idw, "knn": self.knn, "lr": beta[0] + self.feats @ beta[1:]}

    def subset(self, sel: np.ndarray) -> Samples:
        """Rows selected by a boolean mask or an index array."""
        return Samples(
            self.knn[sel], self.idw[sel], self.feats[sel], self.y[sel], self.loc[sel], self.t[sel],
            None if self.geo_sph is None else self.geo_sph[sel],
            None if self.geo_road is None else self.geo_road[sel],
        )


def concat_samples(parts: list[Samples]) -> Samples:
    """Concatenate sample sets (geometry kept only if every part has it)."""
    def cat(name: str) -> np.ndarray | None:
        arrs = [getattr(p, name) for p in parts]
        return None if any(a is None for a in arrs) else np.concatenate(arrs)

    return Samples(*(cat(f.name) for f in dataclasses.fields(Samples)))


def geometry(d: np.ndarray, r: float) -> np.ndarray:
    """Configuration features from distances to the context (last axis).

    Returns:
        Array (..., 3): nearest distance, 5th nearest distance (farthest if fewer), count within r.
    """
    kk = min(4, d.shape[-1] - 1)
    part = np.partition(d, [0, kk], axis=-1)
    return np.stack([part[..., 0], part[..., kk], (d <= r).sum(axis=-1).astype(np.float64)], axis=-1)


def gather_batched(
    values: np.ndarray, valid: np.ndarray, ts: np.ndarray, nb_idx: np.ndarray, nb_dist: np.ndarray, k: int, floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """uk_core.gather_predictions with one neighbour table per time: tables are (B, m, K)."""
    v = values[ts[:, None, None], nb_idx]
    mv = valid[ts[:, None, None], nb_idx]
    cum = np.cumsum(mv, axis=2)
    sel = mv & (cum <= k)
    n_sel = sel.sum(axis=2)
    vz = np.where(sel, v, 0.0)
    knn = vz.sum(axis=2) / np.maximum(n_sel, 1)
    w = sel / np.maximum(nb_dist, floor)
    idw = (w * vz).sum(axis=2) / np.maximum(w.sum(axis=2), 1e-12)
    feats = np.empty(v.shape[:2] + (k,), dtype=np.float64)
    for j in range(k):
        mj = sel & (cum == j + 1)
        fj = np.where(mj, v, 0.0).sum(axis=2)
        feats[..., j] = np.where(mj.any(axis=2), fj, knn)
    return knn, idw, feats, n_sel > 0


def random_mask_samples(
    ds: Dataset, observed: np.ndarray, ts: np.ndarray, m: int, cfg: Gate1Config,
    rng: np.random.Generator, with_geo: bool,
) -> Samples:
    """A fresh random m-subset of O masked at every time and predicted from the rest of O."""
    n_o = observed.size
    out: list[Samples] = []
    for start in range(0, ts.size, cfg.batch_t):
        tb = ts[start : start + cfg.batch_t]
        order = np.argsort(rng.random((tb.size, n_o)), axis=1)
        masked, context = observed[order[:, :m]], observed[order[:, m:]]
        d = ds.dist[masked[:, :, None], context[:, None, :]]
        ks = min(cfg.k_search, context.shape[1])
        o = np.argsort(d, axis=2, kind="stable")[:, :, :ks]
        nb_idx = np.take_along_axis(np.broadcast_to(context[:, None, :], d.shape), o, axis=2)
        nb_dist = np.take_along_axis(d, o, axis=2)
        knn, idw, feats, ok = gather_batched(ds.values, ds.valid, tb, nb_idx, nb_dist, cfg.k, cfg.dist_floor_km)
        keep = ok & ds.valid[tb[:, None], masked]
        geo_s = geometry(d, ds.r_sph)[keep] if with_geo else None
        geo_r = None
        if with_geo and ds.road is not None:
            geo_r = geometry(ds.road[masked[:, :, None], context[:, None, :]], ds.r_road)[keep]
        out.append(Samples(
            knn[keep], idw[keep], feats[keep], ds.values[tb[:, None], masked][keep], masked[keep],
            np.broadcast_to(tb[:, None], masked.shape)[keep], geo_s, geo_r,
        ))
    return concat_samples(out)


def static_table(dist: np.ndarray, observed: np.ndarray, k_search: int, exclude_self: bool) -> NeighbourTable:
    """Neighbour table of every O sensor among O (with or without itself)."""
    d = dist[np.ix_(observed, observed)].copy()
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    k = min(k_search, observed.size - (1 if exclude_self else 0))
    o = np.argsort(d, axis=1, kind="stable")[:, :k]
    return NeighbourTable(idx=observed[o], dist=np.take_along_axis(d, o, axis=1))


def static_samples(
    ds: Dataset, observed: np.ndarray, ts: np.ndarray, table: NeighbourTable, cfg: Gate1Config,
    geo_s: np.ndarray | None, geo_r: np.ndarray | None,
) -> Samples:
    """Every O sensor predicted at every time with a fixed table (leave-one-out or in-sample)."""
    out: list[Samples] = []
    for start in range(0, ts.size, cfg.batch_t):
        tb = ts[start : start + cfg.batch_t]
        knn, idw, feats, ok = gather_predictions(ds.values, ds.valid, tb, table, cfg.k, cfg.dist_floor_km)
        keep = ok & ds.valid[tb][:, observed]
        shape = keep.shape
        out.append(Samples(
            knn[keep], idw[keep], feats[keep], ds.values[tb][:, observed][keep],
            np.broadcast_to(observed[None, :], shape)[keep], np.broadcast_to(tb[:, None], shape)[keep],
            None if geo_s is None else np.broadcast_to(geo_s[None], shape + (3,))[keep],
            None if geo_r is None else np.broadcast_to(geo_r[None], shape + (3,))[keep],
        ))
    return concat_samples(out)


def block_mask_samples(
    ds: Dataset, observed: np.ndarray, ts: np.ndarray, cfg: Gate1Config, rng: np.random.Generator
) -> Samples:
    """Disc-shaped block masks inside O (E8 pool only): a random O sensor and its nearest O sensors.

    The block size is round(u |O|) with u ~ U[e8_block_lo, e8_block_hi], one block per time.
    """
    n_o = observed.size
    d_oo = ds.dist[np.ix_(observed, observed)]
    out: list[Samples] = []
    for t in ts:
        c = int(rng.integers(n_o))
        m = int(np.clip(round(rng.uniform(cfg.e8_block_lo, cfg.e8_block_hi) * n_o), 1, n_o - cfg.k))
        order = np.argsort(d_oo[c], kind="stable")
        masked, context = observed[np.sort(order[:m])], observed[np.sort(order[m:])]
        table = neighbour_table(ds.dist, masked, context, cfg.k_search)
        knn, idw, feats, ok = gather_predictions(ds.values, ds.valid, np.array([t]), table, cfg.k, cfg.dist_floor_km)
        keep = ok[0] & ds.valid[t, masked]
        geo_s = geometry(ds.dist[np.ix_(masked, context)], ds.r_sph)[keep]
        geo_r = None if ds.road is None else geometry(ds.road[np.ix_(masked, context)], ds.r_road)[keep]
        out.append(Samples(
            knn[0, keep], idw[0, keep], feats[0, keep], ds.values[t, masked][keep], masked[keep],
            np.full(int(keep.sum()), t), geo_s, geo_r,
        ))
    return concat_samples(out)


# ----------------------------------------------------------------------------- E8


def feature_transform(g: np.ndarray) -> np.ndarray:
    """(N, 3) geometry -> log nearest distance, log 5th distance, count within r."""
    return np.column_stack([np.log(np.maximum(g[:, 0], 1e-3)), np.log(np.maximum(g[:, 1], 1e-3)), g[:, 2]])


def e8_neighbours(pool_geo: np.ndarray, t_geo: np.ndarray, k_eff: int) -> np.ndarray:
    """Indices of the k_eff nearest pool samples of every T sensor in standardized feature space."""
    x = feature_transform(pool_geo)
    xt = feature_transform(t_geo)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd < 1e-12] = 1.0
    kq = min(k_eff, x.shape[0])
    _, idx = cKDTree((x - mu) / sd).query((xt - mu) / sd, k=kq)
    return idx.reshape(xt.shape[0], kq)


# ----------------------------------------------------------------------------- one deployment


def draw_deployment(ds: Dataset, scheme: str, i: int, cfg: Gate1Config) -> tuple[np.ndarray, float, int]:
    """T for deployment i of a scheme; returns (T, f, number of k-means clusters or -1)."""
    n = ds.values.shape[1]
    hrng = np.random.default_rng(stable_seed("gate1-holdout", ds.name, scheme, i))
    f = float(hrng.uniform(cfg.frac_lo, cfg.frac_hi))
    if scheme == "random":
        return holdout_random(n, f, hrng), f, -1
    if scheme == "cluster":
        kc = int(hrng.integers(cfg.k_clusters_lo, cfg.k_clusters_hi + 1))
        km_seed = stable_seed("gate1-kmeans", ds.name, i) % 2**31
        return holdout_cluster(ds.xy, f, kc, km_seed, hrng), f, kc
    if scheme == "isolated":
        return holdout_isolated_sampled(ds.dist, f, cfg.isolated_pool_frac, hrng), f, -1
    raise ValueError(f"unknown scheme {scheme}")


def run_deployment(ds: Dataset, scheme: str, i: int, cfg: Gate1Config) -> tuple[dict, list[dict]]:
    """One deployment: returns the deployment row and the T-sensor rows."""
    t0 = time.perf_counter()
    n = ds.values.shape[1]
    unobs, f, kc = draw_deployment(ds, scheme, i, cfg)
    obs = np.setdiff1d(np.arange(n), unobs, assume_unique=True)
    rng = np.random.default_rng(stable_seed("gate1-run", ds.name, scheme, i))
    ts_train, ts_cal, _ts_val, ts_test = sample_times(ds, obs, cfg, rng)
    m_a = max(1, int(round(cfg.mask_frac * obs.size)))
    m_c = max(1, int(round(unobs.size / n * obs.size)))
    has_road = ds.road is not None

    train = random_mask_samples(ds, obs, ts_train, m_a, cfg, rng, with_geo=False)
    beta = fit_lr(train.feats, train.y)
    cal_a = random_mask_samples(ds, obs, ts_cal, m_a, cfg, rng, with_geo=True)
    cal_c = random_mask_samples(ds, obs, ts_cal, m_c, cfg, rng, with_geo=True)
    d_oo = ds.dist[np.ix_(obs, obs)].copy()
    np.fill_diagonal(d_oo, np.inf)
    loo_geo_s = geometry(d_oo, ds.r_sph)
    loo_geo_r = None
    if has_road:
        r_oo = ds.road[np.ix_(obs, obs)].copy()
        np.fill_diagonal(r_oo, np.inf)
        loo_geo_r = geometry(r_oo, ds.r_road)
    cal_b = static_samples(ds, obs, ts_cal, static_table(ds.dist, obs, cfg.k_search, True), cfg, loo_geo_s, loo_geo_r)
    cal_d = static_samples(ds, obs, ts_cal, static_table(ds.dist, obs, cfg.k_search, False), cfg, None, None)
    blk = block_mask_samples(ds, obs, ts_cal, cfg, rng)
    loo_times = rng.choice(ts_cal, size=min(cfg.e8_loo_t, ts_cal.size), replace=False)
    pool = concat_samples([cal_a, cal_b.subset(np.isin(cal_b.t, loo_times)), cal_c, blk])
    cals = {"a": cal_a, "b": cal_b, "c": cal_c, "d": cal_d}

    tab_t = neighbour_table(ds.dist, unobs, obs, cfg.k_search)
    knn_t, idw_t, feats_t, ok_t = gather_predictions(ds.values, ds.valid, ts_test, tab_t, cfg.k, cfg.dist_floor_km)
    pred_t = {"idw": idw_t, "knn": knn_t, "lr": beta[0] + feats_t @ beta[1:]}
    y_t = ds.values[ts_test][:, unobs]
    keep_t = ok_t & ds.valid[ts_test][:, unobs]
    n_pairs = keep_t.sum(axis=0)
    geo_t_s = geometry(ds.dist[np.ix_(unobs, obs)], ds.r_sph)
    geo_t_r = geometry(ds.road[np.ix_(unobs, obs)], ds.r_road) if has_road else None
    feature_sets = {"sph": (pool.geo_sph, geo_t_s)}
    if has_road:
        feature_sets["road"] = (pool.geo_road, geo_t_r)
    nbrs = {name: e8_neighbours(pg, tg, cfg.e8_k_eff) for name, (pg, tg) in feature_sets.items()}

    row: dict = {
        "dataset": ds.name, "scheme": scheme, "deploy": i, "n_sensors": n, "n_unobserved": int(unobs.size),
        "n_observed": int(obs.size), "frac_target": f, "frac_actual": unobs.size / n, "k_clusters": kc,
        "mask_a": m_a, "mask_c": m_c, "n_train_t": int(ts_train.size), "n_cal_t": int(ts_cal.size),
        "n_test_t": int(ts_test.size), "n_test_pairs": int(keep_t.sum()), "n_train_rows": int(train.y.size),
        **{f"n_cal_{v}": int(c.y.size) for v, c in cals.items()}, "n_pool_e8": int(pool.y.size),
        "n_pool_block": int(blk.y.size),
        "cal_a_d1_median": float(np.median(cal_a.geo_sph[:, 0])), "cal_a_d1_p95": float(np.quantile(cal_a.geo_sph[:, 0], 0.95)),
        "t_d1_median": float(np.median(geo_t_s[:, 0])), "t_d1_p90": float(np.quantile(geo_t_s[:, 0], 0.9)),
        "t_beyond_pool_max_sph": float(np.mean(geo_t_s[:, 0] > pool.geo_sph[:, 0].max())),
        "t_beyond_pool_p99_sph": float(np.mean(geo_t_s[:, 0] > np.quantile(pool.geo_sph[:, 0], 0.99))),
    }
    if has_road:
        row.update({
            "t_d1road_median": float(np.median(geo_t_r[:, 0])),
            "t_beyond_pool_max_road": float(np.mean(geo_t_r[:, 0] > pool.geo_road[:, 0].max())),
            "t_beyond_pool_p99_road": float(np.mean(geo_t_r[:, 0] > np.quantile(pool.geo_road[:, 0], 0.99))),
        })
    sensors: list[dict] = []
    for j, s in enumerate(unobs):
        srow = {"dataset": ds.name, "scheme": scheme, "deploy": i, "sensor": int(s), "n_pairs": int(n_pairs[j]),
                "d1_sph": float(geo_t_s[j, 0]), "d5_sph": float(geo_t_s[j, 1]), "nr_sph": float(geo_t_s[j, 2])}
        if has_road:
            srow.update({
                "d1_road": float(geo_t_r[j, 0]), "d5_road": float(geo_t_r[j, 1]), "nr_road": float(geo_t_r[j, 2]),
                "d1_road_down": float(ds.road_dir[s, obs].min()), "d1_road_up": float(ds.road_dir[obs, s].min()),
                "road_unreachable": int(geo_t_r[j, 0] >= ds.road_cap_km),
            })
        sensors.append(srow)

    pool_preds = pool.preds(beta)
    for p in PREDICTORS:
        test_abs = np.where(keep_t, np.abs(y_t - pred_t[p]), np.nan)
        pooled = test_abs[keep_t]
        pool_abs = np.abs(pool.y - pool_preds[p])
        row[f"{p}_mae_test"] = float(np.mean(pooled))
        row[f"{p}_q_needed"] = float(np.quantile(pooled, 1.0 - cfg.alpha))
        abs_sum = np.nansum(test_abs, axis=0)
        for j in range(unobs.size):
            sensors[j][f"{p}_abs_err_sum"] = float(abs_sum[j])
        for v, c in cals.items():
            scores = np.abs(c.y - c.preds(beta)[p])
            q = split_conformal_q(scores, cfg.alpha)
            covered = (test_abs <= q) & keep_t
            row[f"{p}_{v}_q"] = q
            row[f"{p}_{v}_mae_cal"] = float(np.mean(scores))
            row[f"{p}_{v}_cov"] = float(covered.sum() / keep_t.sum())
            cov_counts = covered.sum(axis=0)
            per_sensor = cov_counts / np.maximum(n_pairs, 1)
            row[f"{p}_{v}_share_sensors_below80"] = float(np.mean(per_sensor[n_pairs > 0] < 0.8))
            for j in range(unobs.size):
                sensors[j][f"{p}_{v}_covered"] = int(cov_counts[j])
            pool_cov = pool_abs <= q
            for name, idx in nbrs.items():
                row[f"{p}_{v}_pred_{name}"] = float(pool_cov[idx].mean(axis=1).mean())
    row["seconds"] = time.perf_counter() - t0
    logger.info(
        "%s %s #%d |T|=%d K=%d cov a/b/c/d idw=%.3f/%.3f/%.3f/%.3f lr=%.3f/%.3f/%.3f/%.3f "
        "pred_a_sph(lr)=%.3f (%.1fs)",
        ds.name, scheme, i, unobs.size, kc,
        *(row[f"idw_{v}_cov"] for v in VARIANTS), *(row[f"lr_{v}_cov"] for v in VARIANTS),
        row["lr_a_pred_sph"], row["seconds"],
    )
    return row, sensors


# ----------------------------------------------------------------------------- self-check


def self_check(ds: Dataset, cfg: Gate1Config) -> None:
    """gather_batched must equal uk_core.gather_predictions on per-time tables (raises otherwise)."""
    rng = np.random.default_rng(stable_seed("gate1-selfcheck", ds.name))
    n = ds.values.shape[1]
    obs = np.sort(rng.choice(n, size=int(0.8 * n), replace=False))
    ts = np.sort(rng.choice(ds.values.shape[0], size=7, replace=False))
    m = max(1, int(round(0.2 * obs.size)))
    order = np.argsort(rng.random((ts.size, obs.size)), axis=1)
    masked, context = obs[order[:, :m]], obs[order[:, m:]]
    d = ds.dist[masked[:, :, None], context[:, None, :]]
    o = np.argsort(d, axis=2, kind="stable")[:, :, : cfg.k_search]
    nb_idx = np.take_along_axis(np.broadcast_to(context[:, None, :], d.shape), o, axis=2)
    nb_dist = np.take_along_axis(d, o, axis=2)
    got = gather_batched(ds.values, ds.valid, ts, nb_idx, nb_dist, cfg.k, cfg.dist_floor_km)
    for b, t in enumerate(ts):
        ref = gather_predictions(ds.values, ds.valid, np.array([t]),
                                 neighbour_table(ds.dist, masked[b], context[b], cfg.k_search), cfg.k, cfg.dist_floor_km)
        for g, r in zip(got, ref):
            if not np.allclose(np.asarray(g[b], dtype=float), np.asarray(r[0], dtype=float), equal_nan=True):
                raise AssertionError(f"{ds.name}: batched gather differs from uk_core at time {t}")
    logger.info("%s self-check passed (batched gather == uk_core.gather_predictions on %d times)", ds.name, ts.size)


# ----------------------------------------------------------------------------- main


def environment_snapshot(data_dir: Path, names: list[str]) -> dict:
    """Versions, platform and sha256 of the cleaned inputs."""
    hashes = {}
    for name in names:
        for suffix in ("", "_road"):
            path = data_dir / "clean" / f"{name}{suffix}.npz"
            if path.exists():
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "clean_npz_sha256": hashes,
    }


def main() -> None:
    """Parse arguments and run every requested dataset x scheme x deployment."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--n-random", type=int, default=300)
    parser.add_argument("--n-cluster", type=int, default=300)
    parser.add_argument("--n-isolated", type=int, default=300)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=False)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()],
    )
    cfg = Gate1Config()
    counts = {"random": args.n_random, "cluster": args.n_cluster, "isolated": args.n_isolated}
    snapshot = {"config": dataclasses.asdict(cfg), "train_frac": TRAIN_FRAC, "datasets": args.datasets,
                "deployments_per_scheme": counts, "environment": environment_snapshot(args.data_dir, args.datasets),
                "argv": sys.argv}
    (args.out_dir / "config.json").write_text(json.dumps(snapshot, indent=2))
    logger.info("gate1 worker -> %s; datasets %s; deployments %s", args.out_dir, args.datasets, counts)

    rows: list[dict] = []
    sens: list[dict] = []
    for name in args.datasets:
        ds = load_dataset(args.data_dir, name, cfg)
        logger.info("%s loaded: steps=%d sensors=%d r_sph=%.3f km r_road=%s", name, *ds.values.shape, ds.r_sph,
                    "-" if ds.r_road is None else f"{ds.r_road:.3f} km")
        if args.self_check:
            self_check(ds, cfg)
        for scheme in SCHEMES:
            for i in range(counts[scheme]):
                r, s = run_deployment(ds, scheme, i, cfg)
                rows.append(r)
                sens.extend(s)
            pd.DataFrame(rows).to_csv(args.out_dir / "deploy_level.csv", index=False)
            pd.DataFrame(sens).to_csv(args.out_dir / "sensor_level.csv", index=False)
    logger.info("worker done: %d deployments", len(rows))


if __name__ == "__main__":
    main()
