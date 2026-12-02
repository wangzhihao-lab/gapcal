"""Tests of code/e7_common.py on the cleaned AQI data and against the gate-1 run.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests -o log_cli=true --log-cli-level=INFO
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
from uk_core import gather_predictions, neighbour_table, split_conformal_q
from uk_gate1 import Dataset, draw_deployment, feature_transform, gather_batched, geometry, stable_seed

logger = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
GATE1_DIR = ROOT / "runs" / "gate1_20261109_0945" / "w1"
CFG = ec.E7Config()

pytestmark = pytest.mark.skipif(not (DATA_DIR / "clean" / "aqi36.npz").exists(), reason="cleaned data missing")


@dataclass(frozen=True)
class Deploy:
    """One deployment with its fitted predictors and sigma floor."""

    ds: Dataset
    scheme: str
    i: int
    unobs: np.ndarray
    obs: np.ndarray
    ts_train: np.ndarray
    ts_cal: np.ndarray
    ts_test: np.ndarray
    beta: np.ndarray
    cov: ec.CovParams
    eps: float


def _deploy(ds: Dataset, scheme: str, i: int) -> Deploy:
    """Deployment i of a scheme with LR, the local variogram and the sigma floor fitted."""
    unobs, obs, _f, _kc = ec.deployment(ds, scheme, i, CFG)
    ts_train, ts_cal, _ts_val, ts_test = ec.times(ds, obs, scheme, i, CFG)
    parts = (ds.name, scheme, i)
    return Deploy(ds, scheme, i, unobs, obs, ts_train, ts_cal, ts_test,
                  ec.train_lr(ds, obs, ts_train, CFG, parts), ec.fit_variogram(ds, obs, ts_train, CFG),
                  ec.sigma_floor(ds, obs, ts_train, CFG))


def _used_neighbours(ds: Dataset, target: int, context: np.ndarray, t: int, k: int, k_search: int) -> np.ndarray:
    """The k nearest valid context sensors among the k_search nearest (reference implementation)."""
    order = context[np.argsort(ds.dist[target, context], kind="stable")][:k_search]
    return order[ds.valid[t, order]][:k]


@pytest.fixture(scope="module")
def aqi36() -> Dataset:
    """AQI-36."""
    return ec.load(DATA_DIR, "aqi36", CFG)


@pytest.fixture(scope="module")
def aqi437() -> Dataset:
    """AQI-437."""
    return ec.load(DATA_DIR, "aqi437", CFG)


@pytest.fixture(scope="module")
def dep36(aqi36: Dataset) -> Deploy:
    """AQI-36, random hold-out, deployment 0."""
    return _deploy(aqi36, "random", 0)


@pytest.fixture(scope="module")
def gate1_deploy() -> pd.DataFrame:
    """Deployment-level table of gate check 1 (worker 1: AQI-437 and AQI-36)."""
    path = GATE1_DIR / "deploy_level.csv"
    if not path.exists():
        pytest.skip("gate-1 deploy_level.csv missing")
    return pd.read_csv(path)


def _gate1_row(table: pd.DataFrame, name: str, scheme: str, i: int) -> pd.Series:
    """The gate-1 row of one deployment."""
    sel = table[(table["dataset"] == name) & (table["scheme"] == scheme) & (table["deploy"] == i)]
    assert len(sel) == 1
    return sel.iloc[0]


# ----------------------------------------------------------------------------- configuration and gate-1 identity


def test_config_agrees_with_gate1() -> None:
    """Shared settings equal the embedded gate-1 configuration; a disagreeing one is refused."""
    assert CFG.alpha == CFG.gate1.alpha
    assert CFG.k == CFG.gate1.k
    assert CFG.k_search == CFG.gate1.k_search
    assert CFG.n_gamma == 250
    assert ec.MASK_TYPES[-1] == "small"
    with pytest.raises(ValueError, match="alpha"):
        ec.E7Config(alpha=0.2)
    with pytest.raises(ValueError, match="small_sizes"):
        ec.E7Config(small_sizes=(0, 1))
    with pytest.raises(ValueError, match="sigma_floor_frac"):
        ec.E7Config(sigma_floor_frac=0.0)


@pytest.mark.parametrize("scheme", ["random", "cluster", "isolated"])
def test_deployment_and_predictions_match_gate1(aqi36: Dataset, gate1_deploy: pd.DataFrame, scheme: str) -> None:
    """Same T, same times and the same IDW / kNN test errors as gate check 1 (deployments 0 and 1)."""
    for i in (0, 1):
        unobs, obs, _f, _kc = ec.deployment(aqi36, scheme, i, CFG)
        ref_t, _f2, _kc2 = draw_deployment(aqi36, scheme, i, CFG.gate1)
        assert np.array_equal(unobs, ref_t)
        assert np.intersect1d(unobs, obs).size == 0
        assert unobs.size + obs.size == aqi36.values.shape[1]
        ts_train, ts_cal, _ts_val, ts_test = ec.times(aqi36, obs, scheme, i, CFG)
        row = _gate1_row(gate1_deploy, "aqi36", scheme, i)
        assert unobs.size == row["n_unobserved"]
        assert (ts_train.size, ts_cal.size, ts_test.size) == (row["n_train_t"], row["n_cal_t"], row["n_test_t"])
        beta = np.zeros(CFG.k + 1)
        cov = ec.CovParams(sigma2=1.0, phi_km=10.0, tau2=0.1)
        sp = ec.predict_static(aqi36, unobs, obs, ts_test, CFG, beta, cov, eps=1.0)
        keep = sp.ok & aqi36.valid[ts_test][:, unobs]
        assert keep.sum() == row["n_test_pairs"]
        y = aqi36.values[ts_test][:, unobs]
        for p in ("idw", "knn"):
            mae = float(np.mean(np.abs(y - sp.preds[p])[keep]))
            assert mae == pytest.approx(row[f"{p}_mae_test"], rel=1e-9)


def test_target_geometry_matches_gate1(aqi36: Dataset) -> None:
    """phi(v, O) and d1 of the targets equal the gate-1 sensor table (AQI-36, cluster, deployment 0)."""
    path = GATE1_DIR / "sensor_level.csv"
    if not path.exists():
        pytest.skip("gate-1 sensor_level.csv missing")
    cols = ["dataset", "scheme", "deploy", "sensor", "d1_sph", "d5_sph", "nr_sph"]
    table = pd.read_csv(path, usecols=cols)
    ref = table[(table["dataset"] == "aqi36") & (table["scheme"] == "cluster") & (table["deploy"] == 0)]
    unobs, obs, _f, _kc = ec.deployment(aqi36, "cluster", 0, CFG)
    tg = ec.target_geometry(aqi36, obs, unobs, CFG)
    ref = ref.set_index("sensor").loc[unobs]
    assert np.allclose(tg.d1, ref["d1_sph"].to_numpy(), rtol=1e-12)
    raw = np.column_stack([ref["d1_sph"], ref["d5_sph"], ref["nr_sph"]]).astype(float)
    assert np.allclose(tg.phi_sph, feature_transform(raw), rtol=1e-12)


def test_scp_b_matches_gate1(dep36: Deploy, gate1_deploy: pd.DataFrame) -> None:
    """The leave-one-out pool gives the gate-1 SCP-b half-width and test coverage for IDW and kNN."""
    pools = ec.scp_pools(dep36.ds, dep36.obs, dep36.unobs, dep36.ts_cal, CFG, dep36.beta, dep36.cov,
                         (dep36.ds.name, dep36.scheme, dep36.i), eps=dep36.eps)
    row = _gate1_row(gate1_deploy, "aqi36", "random", 0)
    sp = ec.predict_static(dep36.ds, dep36.unobs, dep36.obs, dep36.ts_test, CFG, dep36.beta, dep36.cov,
                           eps=dep36.eps)
    keep = sp.ok & dep36.ds.valid[dep36.ts_test][:, dep36.unobs]
    y = dep36.ds.values[dep36.ts_test][:, dep36.unobs]
    for p in ("idw", "knn"):
        q = split_conformal_q(pools["b"].residuals(p), CFG.alpha)
        assert q == pytest.approx(row[f"{p}_b_q"], rel=1e-12)
        cov = float(((np.abs(y - sp.preds[p]) <= q) & keep).sum() / keep.sum())
        assert cov == pytest.approx(row[f"{p}_b_cov"], rel=1e-12)
    assert len(pools["b"]) == row["n_cal_b"]
    for name in ec.POOL_NAMES:
        pool = pools[name]
        assert set(pool.preds) == set(ec.PREDICTORS)
        assert all(np.all(np.isfinite(v)) for v in pool.preds.values())
        assert pool.phi_sph.shape == (len(pool), 3)
        assert np.allclose(np.maximum(pool.d1, 1e-3), np.exp(pool.phi_sph[:, 0]))
        assert pool.sigma.shape == (len(pool),)
        assert np.all(pool.sigma >= dep36.eps)
        for p in ec.PREDICTORS:
            assert np.array_equal(pool.scores(p, "abs"), pool.residuals(p))
            assert np.allclose(pool.scores(p, "norm") * pool.sigma, pool.residuals(p), rtol=1e-12)
    only_a = ec.scp_pools(dep36.ds, dep36.obs, dep36.unobs, dep36.ts_cal, CFG, dep36.beta, dep36.cov,
                          (dep36.ds.name, dep36.scheme, dep36.i), eps=dep36.eps, names=("a",))
    assert list(only_a) == ["a"]
    assert np.array_equal(only_a["a"].sigma, pools["a"].sigma)
    assert np.array_equal(only_a["a"].preds["krg"], pools["a"].preds["krg"])
    with pytest.raises(ValueError, match="unknown pools"):
        ec.scp_pools(dep36.ds, dep36.obs, dep36.unobs, dep36.ts_cal, CFG, dep36.beta, dep36.cov,
                     (dep36.ds.name, dep36.scheme, dep36.i), eps=dep36.eps, names=("d",))


# ----------------------------------------------------------------------------- sigma_hat and scores


def test_gather_sd_matches_originals(dep36: Deploy) -> None:
    """IDW, kNN, LR features and ok equal uk_core / uk_gate1 element by element; sd is the dispersion used."""
    ds, obs, unobs = dep36.ds, dep36.obs, dep36.unobs
    ts = dep36.ts_test[:150]
    tab = neighbour_table(ds.dist, unobs, obs, CFG.k_search)
    ref = gather_predictions(ds.values, ds.valid, ts, tab, CFG.k, CFG.gate1.dist_floor_km)
    new = ec.gather_predictions_sd(ds.values, ds.valid, ts, tab, CFG.k, CFG.gate1.dist_floor_km)
    for a, b in zip(ref, new[:4], strict=True):
        assert np.array_equal(a, b)
    assert np.array_equal(dep36.beta[0] + ref[2] @ dep36.beta[1:], dep36.beta[0] + new[2] @ dep36.beta[1:])
    sd = new[4]
    checked = 0
    for b, t in enumerate(ts[:60]):
        for j, v in enumerate(unobs):
            used = _used_neighbours(ds, int(v), obs, int(t), CFG.k, CFG.k_search)
            if used.size == 0:
                assert not new[3][b, j]
                continue
            assert sd[b, j] == pytest.approx(float(np.std(ds.values[t, used])), rel=1e-9, abs=1e-12)
            checked += 1
    assert checked > 200
    # Per-time tables (random masks), as in uk_gate1.random_mask_samples.
    rng = np.random.default_rng(stable_seed("test-gather-batched"))
    tb = ts[:40]
    order = np.argsort(rng.random((tb.size, obs.size)), axis=1)
    m = 6
    masked, context = obs[order[:, :m]], obs[order[:, m:]]
    d = ds.dist[masked[:, :, None], context[:, None, :]]
    o = np.argsort(d, axis=2, kind="stable")[:, :, : min(CFG.k_search, context.shape[1])]
    nb_idx = np.take_along_axis(np.broadcast_to(context[:, None, :], d.shape), o, axis=2)
    nb_dist = np.take_along_axis(d, o, axis=2)
    ref_b = gather_batched(ds.values, ds.valid, tb, nb_idx, nb_dist, CFG.k, CFG.gate1.dist_floor_km)
    new_b = ec.gather_batched_sd(ds.values, ds.valid, tb, nb_idx, nb_dist, CFG.k, CFG.gate1.dist_floor_km)
    for a, b in zip(ref_b, new_b[:4], strict=True):
        assert np.array_equal(a, b)
    assert new_b[4].shape == new_b[0].shape
    for b in range(0, tb.size, 7):
        for j in range(m):
            used = nb_idx[b, j][ds.valid[tb[b], nb_idx[b, j]]][: CFG.k]
            ref_sd = float(np.std(ds.values[tb[b], used])) if used.size else 0.0
            assert new_b[4][b, j] == pytest.approx(ref_sd, rel=1e-9, abs=1e-12)


def test_sigma_floor_and_target_sigma(dep36: Deploy) -> None:
    """eps is 5% of the train-window O std; sigma_hat = max(std of the k used readings, eps), NaN if no neighbour."""
    ds, obs = dep36.ds, dep36.obs
    m = ds.valid[dep36.ts_train][:, obs]
    assert dep36.eps == pytest.approx(0.05 * float(ds.values[dep36.ts_train][:, obs][m].std()), rel=1e-12)
    assert dep36.eps > 0.0
    sp = ec.predict_static(ds, dep36.unobs, obs, dep36.ts_test, CFG, dep36.beta, dep36.cov, eps=dep36.eps)
    assert sp.sigma.shape == sp.ok.shape == sp.preds["lr"].shape
    assert np.all(sp.sigma[sp.ok] >= dep36.eps)
    assert np.all(np.isnan(sp.sigma[~sp.ok]))
    floored = 0
    for b, t in enumerate(dep36.ts_test[:80]):
        for j, v in enumerate(dep36.unobs):
            used = _used_neighbours(ds, int(v), obs, int(t), CFG.k, CFG.k_search)
            if used.size == 0:
                continue
            ref = max(float(np.std(ds.values[t, used])), dep36.eps)
            assert sp.sigma[b, j] == pytest.approx(ref, rel=1e-9)
            floored += int(ref == dep36.eps)
    logger.info("AQI-36 random #0: eps = %.3f; sigma_hat median %.2f; %d of the checked entries floored",
                dep36.eps, float(np.nanmedian(sp.sigma)), floored)
    big = ec.predict_static(ds, dep36.unobs, obs, dep36.ts_test[:50], CFG, dep36.beta, dep36.cov, eps=1e9)
    assert np.all(big.sigma[big.ok] == 1e9)


def test_scores_shapes_and_invalid_entries(dep36: Deploy) -> None:
    """norm scores have the shape of abs ones, NaN exactly where abs is NaN, and abs = norm * sigma_hat."""
    ds = dep36.ds
    g = ec.gamma_masks(ds, dep36.obs, CFG, (ds.name, dep36.scheme, dep36.i))
    ids = np.random.default_rng(stable_seed("test-scores")).choice(int(g.sizes().sum()), size=15, replace=False)
    ts = dep36.ts_cal[:300]
    ur = ec.unit_residuals(ds, dep36.obs, g, ids, ts, CFG, dep36.beta, dep36.cov, eps=dep36.eps)
    assert len(ur) == ids.size
    for p in ec.PREDICTORS:
        a, n = ur.scores(p, "abs"), ur.scores(p, "norm")
        assert a.shape == n.shape == (ids.size, ts.size)
        assert n.dtype == np.float32
        assert np.array_equal(np.isnan(a), np.isnan(n))
        fin = ~np.isnan(a)
        assert fin.any() and (~fin).any()
        assert np.all(n[fin] >= 0.0)
        assert np.allclose(n[fin] * ur.sigma[fin], a[fin], rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError, match="score"):
        ur.scores("lr", "relative")
    sp = ec.predict_static(ds, dep36.unobs, dep36.obs, dep36.ts_test, CFG, dep36.beta, dep36.cov, eps=dep36.eps)
    y = ds.values[dep36.ts_test][:, dep36.unobs]
    valid = ds.valid[dep36.ts_test][:, dep36.unobs]
    sa, sn = sp.scores(y, "krg", "abs", valid), sp.scores(y, "krg", "norm", valid)
    keep = sp.ok & valid
    assert np.array_equal(~np.isnan(sa), keep)
    assert np.array_equal(~np.isnan(sn), keep)
    assert np.allclose(sn[keep] * sp.sigma[keep], sa[keep], rtol=1e-12)
    q = np.linspace(1.0, 2.0, dep36.unobs.size)
    q[0] = np.inf
    hw_abs = ec.to_original_units(q, sp.sigma, "abs")
    hw_norm = ec.to_original_units(q, sp.sigma, "norm")
    assert hw_abs.shape == hw_norm.shape == sp.sigma.shape
    assert np.all(hw_abs == q[None, :])
    assert np.all(np.isinf(hw_norm[sp.ok[:, 0], 0]))
    assert np.allclose(hw_norm[:, 1:][keep[:, 1:]], (q[None, 1:] * sp.sigma[:, 1:])[keep[:, 1:]], rtol=1e-12)
    assert np.all(np.isnan(hw_norm[~sp.ok]))
    assert np.allclose(ec.to_original_units(2.0, sp.sigma, "norm")[sp.ok], 2.0 * sp.sigma[sp.ok])


# ----------------------------------------------------------------------------- KRG


def _direct_ok(ds: Dataset, target: int, context: np.ndarray, t: int, cov: ec.CovParams) -> float:
    """Ordinary kriging of one (target, time) from scratch (reference implementation)."""
    used = _used_neighbours(ds, target, context, t, CFG.k_krig, CFG.k_krig_search)
    c = cov.matrix(ds.dist[np.ix_(used, used)])
    k = used.size
    a = np.zeros((k + 1, k + 1))
    a[:k, :k] = c
    a[:k, k] = 1.0
    a[k, :k] = 1.0
    b = np.append(cov.cross(ds.dist[target, used]), 1.0)
    w = np.linalg.solve(a, b)[:k]
    return float(w @ ds.values[t, used])


def test_krg_batched_equals_direct(dep36: Deploy) -> None:
    """Batched KRG (shared systems, padding) equals a per-system ordinary-kriging solve."""
    ds = dep36.ds
    rng = np.random.default_rng(stable_seed("test-krg-direct"))
    ts = np.sort(rng.choice(dep36.ts_test, size=25, replace=False))
    sp = ec.predict_static(ds, dep36.unobs, dep36.obs, ts, CFG, dep36.beta, dep36.cov, eps=dep36.eps)
    checked = 0
    for b, t in enumerate(ts):
        for j, v in enumerate(dep36.unobs):
            if not sp.ok[b, j]:
                continue
            ref = _direct_ok(ds, int(v), dep36.obs, int(t), dep36.cov)
            assert sp.preds["krg"][b, j] == pytest.approx(ref, rel=1e-8, abs=1e-8)
            checked += 1
    assert checked > 100


def test_krg_pure_nugget_is_neighbour_mean(dep36: Deploy) -> None:
    """With an (almost) pure nugget the kriging weights are equal: KRG is the mean of the k_krig used sensors."""
    ds = dep36.ds
    cov = ec.CovParams(sigma2=1e-9, phi_km=10.0, tau2=1.0)
    ts = dep36.ts_test[:40]
    sp = ec.predict_static(ds, dep36.unobs, dep36.obs, ts, CFG, dep36.beta, cov, eps=dep36.eps)
    for b, t in enumerate(ts):
        for j, v in enumerate(dep36.unobs):
            if not sp.ok[b, j]:
                continue
            used = _used_neighbours(ds, int(v), dep36.obs, int(t), CFG.k_krig, CFG.k_krig_search)
            assert sp.preds["krg"][b, j] == pytest.approx(ds.values[t, used].mean(), rel=1e-6)


def test_krg_mae_same_order_as_idw(dep36: Deploy) -> None:
    """KRG and IDW test MAE on AQI-36 (random, deployment 0) are of the same order (numbers logged)."""
    sp = ec.predict_static(dep36.ds, dep36.unobs, dep36.obs, dep36.ts_test, CFG, dep36.beta, dep36.cov,
                           eps=dep36.eps)
    keep = sp.ok & dep36.ds.valid[dep36.ts_test][:, dep36.unobs]
    y = dep36.ds.values[dep36.ts_test][:, dep36.unobs]
    mae = {p: float(np.mean(np.abs(y - sp.preds[p])[keep])) for p in ec.PREDICTORS}
    logger.info("AQI-36 random #0 test MAE: %s; KRG/IDW = %.3f; cov %s",
                {p: round(v, 3) for p, v in mae.items()}, mae["krg"] / mae["idw"], dep36.cov)
    assert 0.2 < mae["krg"] / mae["idw"] < 5.0


@pytest.mark.parametrize("name", ["aqi36", "aqi437"])
def test_variogram_parameters_positive(name: str, aqi36: Dataset, aqi437: Dataset) -> None:
    """Local fit: sill, range and nugget positive and finite, the curve follows the bins; global: lag by definition."""
    ds = aqi36 if name == "aqi36" else aqi437
    _unobs, obs, _f, _kc = ec.deployment(ds, "random", 0, CFG)
    ts_train, _c, _v, _t = ec.times(ds, obs, "random", 0, CFG)
    cov = ec.fit_variogram(ds, obs, ts_train, CFG)
    for value in (cov.sigma2, cov.phi_km, cov.tau2):
        assert np.isfinite(value)
        assert value > 0.0
    ev = ec.empirical_variogram(ds, obs, ts_train, CFG)
    assert ev.scope == "local"
    assert ev.n_bins == CFG.vario_bins
    rel = np.abs(cov.semivariogram(ev.h) / ev.gamma - 1.0)
    logger.info("%s local variogram %s, max lag %.1f km, max relative misfit %.3f", name, cov, ev.max_lag, rel.max())
    assert rel.max() < 0.5
    d_oo = ds.dist[np.ix_(obs, obs)]
    ev_g = ec.empirical_variogram(ds, obs, ts_train, CFG, scope="global")
    assert ev_g.scope == "global"
    assert ev_g.max_lag == pytest.approx(0.5 * float(d_oo.max()), rel=1e-12)
    assert ev_g.n_bins == 20
    assert 3 <= ev_g.h.size <= 20
    assert np.all(ev_g.h <= ev_g.max_lag + 1e-9)
    assert ev.max_lag <= ev_g.max_lag + 1e-9
    cov_g = ec.fit_variogram(ds, obs, ts_train, CFG, scope="global")
    assert cov_g == ec.fit_semivariogram(ev_g, name)
    for value in (cov_g.sigma2, cov_g.phi_km, cov_g.tau2):
        assert np.isfinite(value)
        assert value > 0.0
    rel_g = np.abs(cov_g.semivariogram(ev_g.h) / ev_g.gamma - 1.0)
    logger.info("%s global variogram %s, max lag %.1f km, %d bins, max relative misfit %.3f",
                name, cov_g, ev_g.max_lag, ev_g.h.size, rel_g.max())
    with pytest.raises(ValueError, match="scope"):
        ec.empirical_variogram(ds, obs, ts_train, CFG, scope="regional")


def test_pool_a_krg_and_sigma_on_the_same_masks(dep36: Deploy) -> None:
    """KRG and sigma_hat of pool a equal the static ones with the context of that time's replayed random mask."""
    ds, obs, ts = dep36.ds, dep36.obs, dep36.ts_cal
    parts = (ds.name, dep36.scheme, dep36.i)
    pools = ec.scp_pools(ds, obs, dep36.unobs, ts, CFG, dep36.beta, dep36.cov, parts, eps=dep36.eps)
    pool = pools["a"]
    m = pool.mask_size
    rng = np.random.default_rng(stable_seed("e7-scp-a", *parts))
    masks: dict[int, np.ndarray] = {}
    for start in range(0, ts.size, CFG.gate1.batch_t):
        tb = ts[start : start + CFG.gate1.batch_t]
        order = np.argsort(rng.random((tb.size, obs.size)), axis=1)
        for b, t in enumerate(tb):
            masks[int(t)] = obs[order[b, :m]]
    pick = np.random.default_rng(stable_seed("test-pool-a")).choice(len(pool), size=30, replace=False)
    for s in pick:
        t, a = int(pool.t[s]), int(pool.loc[s])
        assert a in masks[t]
        context = np.setdiff1d(obs, masks[t])
        sp = ec.predict_static(ds, np.array([a]), context, np.array([t]), CFG, dep36.beta, dep36.cov,
                               eps=dep36.eps)
        assert sp.ok[0, 0]
        for p in ec.PREDICTORS:
            assert pool.preds[p][s] == pytest.approx(sp.preds[p][0, 0], rel=1e-9, abs=1e-9)
        assert pool.sigma[s] == pytest.approx(sp.sigma[0, 0], rel=1e-9)


# ----------------------------------------------------------------------------- Gamma and pseudo-units


@pytest.mark.parametrize("name", ["aqi36", "aqi437"])
def test_gamma_masks(name: str, aqi36: Dataset, aqi437: Dataset) -> None:
    """250 masks, 50 per type, sizes in range, context >= k + 1, reproducible, exclusion keeps the small masks."""
    ds = aqi36 if name == "aqi36" else aqi437
    _unobs, obs, _f, _kc = ec.deployment(ds, "cluster", 0, CFG)
    parts = (ds.name, "cluster", 0)
    g = ec.gamma_masks(ds, obs, CFG, parts)
    assert len(g) == CFG.n_gamma == 250
    names, counts = np.unique(g.type_names(), return_counts=True)
    assert dict(zip(names.tolist(), counts.tolist(), strict=True)) == dict.fromkeys(ec.MASK_TYPES, CFG.n_per_type)
    n_o = obs.size
    d_oo = ds.dist[np.ix_(obs, obs)] + np.diag(np.full(n_o, np.inf))
    iso_pool = set(obs[np.argsort(-d_oo.min(axis=1), kind="stable")[: int(np.ceil(CFG.isolated_pool_frac * n_o))]])
    small_sizes = []
    for mk, kind, f in zip(g.masks, g.type_names(), g.fracs, strict=True):
        assert np.all(np.isin(mk, obs))
        assert np.unique(mk).size == mk.size
        assert n_o - mk.size >= CFG.k + 1
        if kind == "small":
            assert 1 <= mk.size <= 3
            assert f == pytest.approx(mk.size / n_o)
            small_sizes.append(mk.size)
            continue
        lo, hi = CFG.frac_range(str(kind))
        assert lo <= f <= hi
        if kind != "cluster":
            assert mk.size == max(1, round(f * n_o))
            assert max(1, round(lo * n_o)) <= mk.size <= round(hi * n_o)
        if kind == "isolated":
            assert set(mk.tolist()) <= iso_pool
    assert set(small_sizes) == {1, 2, 3}
    g2 = ec.gamma_masks(ds, obs, CFG, parts)
    assert all(np.array_equal(a, b) for a, b in zip(g.masks, g2.masks, strict=True))
    assert np.array_equal(g.types, g2.types)
    g3 = ec.gamma_masks(ds, obs, CFG, parts, exclude_type="cluster")
    assert len(g3) == CFG.n_gamma
    names3, counts3 = np.unique(g3.type_names(), return_counts=True)
    assert dict(zip(names3.tolist(), counts3.tolist(), strict=True)) == {
        "random": 67, "disc": 67, "isolated": 66, "small": CFG.n_per_type}
    full = {(int(t), int(j)): mk for t, j, mk in zip(g.types, g.within, g.masks, strict=True)}
    for t, j, mk in zip(g3.types, g3.within, g3.masks, strict=True):
        if j < CFG.n_per_type:
            assert np.array_equal(full[(int(t), int(j))], mk)
    with pytest.raises(ValueError, match="small"):
        ec.gamma_masks(ds, obs, CFG, parts, exclude_type="small")


def test_disc_and_small_masks_are_discs(aqi36: Dataset) -> None:
    """Disc and small masks are a centre and its nearest O sensors: no unmasked O sensor is closer to it."""
    _unobs, obs, _f, _kc = ec.deployment(aqi36, "random", 1, CFG)
    g = ec.gamma_masks(aqi36, obs, CFG, (aqi36.name, "random", 1))
    n_small = 0
    for mk, kind in zip(g.masks, g.type_names(), strict=True):
        if kind not in ("disc", "small"):
            continue
        n_small += kind == "small"
        rest = np.setdiff1d(obs, mk)
        radius = aqi36.dist[np.ix_(mk, mk)].max(axis=1)
        centre_ok = [aqi36.dist[c, rest].min() >= radius[j] - 1e-9 for j, c in enumerate(mk)]
        assert any(centre_ok)
    assert n_small == CFG.n_per_type


def test_pseudo_units_geometry_and_order(dep36: Deploy) -> None:
    """Pseudo-units follow unit_index and carry the gate-1 geometry against O minus M_k."""
    ds = dep36.ds
    g = ec.gamma_masks(ds, dep36.obs, CFG, (ds.name, dep36.scheme, dep36.i))
    units = ec.pseudo_units(ds, dep36.obs, g, CFG)
    sensor, mask = ec.unit_index(g)
    assert np.array_equal(units.sensor, sensor)
    assert np.array_equal(units.mask, mask)
    assert len(units) == int(g.sizes().sum())
    rng = np.random.default_rng(stable_seed("test-units"))
    for u in rng.choice(len(units), size=20, replace=False):
        ctx = np.setdiff1d(dep36.obs, g.masks[units.mask[u]])
        raw = geometry(ds.dist[units.sensor[u], ctx][None, :], ds.r_sph)
        assert np.allclose(units.phi_sph[u], feature_transform(raw)[0])
        assert units.d1[u] == pytest.approx(raw[0, 0])
        assert units.mtype[u] == g.types[units.mask[u]]


def test_unit_residuals_match_predict_static(dep36: Deploy) -> None:
    """unit_residuals equals |y - predict_static| and its sigma_hat on the unit's static context, NaN where invalid."""
    ds = dep36.ds
    g = ec.gamma_masks(ds, dep36.obs, CFG, (ds.name, dep36.scheme, dep36.i))
    sensor, mask = ec.unit_index(g)
    small = np.flatnonzero(g.types[mask] == ec.MASK_TYPES.index("small"))
    rng = np.random.default_rng(stable_seed("test-unit-res"))
    ids = np.concatenate([rng.choice(sensor.size, size=12, replace=False), rng.choice(small, size=3, replace=False)])
    ts = dep36.ts_cal[:200]
    ur = ec.unit_residuals(ds, dep36.obs, g, ids, ts, CFG, dep36.beta, dep36.cov, eps=dep36.eps)
    assert ur.sigma.dtype == np.float32
    for r, u in enumerate(ids):
        ctx = np.setdiff1d(dep36.obs, g.masks[mask[u]])
        sp = ec.predict_static(ds, np.array([sensor[u]]), ctx, ts, CFG, dep36.beta, dep36.cov, eps=dep36.eps)
        keep = sp.ok[:, 0] & ds.valid[ts, sensor[u]]
        for p in ec.PREDICTORS:
            assert ur.residuals[p].dtype == np.float32
            assert np.array_equal(np.isnan(ur.residuals[p][r]), ~keep)
            ref = np.abs(ds.values[ts, sensor[u]] - sp.preds[p][:, 0])[keep]
            assert np.allclose(ur.residuals[p][r][keep], ref, rtol=1e-6, atol=1e-4)
        assert np.array_equal(np.isnan(ur.sigma[r]), ~sp.ok[:, 0])
        assert np.allclose(ur.sigma[r][sp.ok[:, 0]], sp.sigma[sp.ok[:, 0], 0], rtol=1e-6)
    empty = ec.unit_residuals(ds, dep36.obs, g, np.zeros(0, dtype=int), ts, CFG, dep36.beta, dep36.cov,
                              eps=dep36.eps)
    assert len(empty) == 0
    assert empty.scores("lr", "norm").shape == (0, ts.size)
