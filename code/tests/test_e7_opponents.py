"""Tests of code/e7_opponents.py on synthetic Gaussian fields.

Two synthetic designs (exponential covariance plus nugget, independent times):

* Random hold-out, exchangeable by construction: T is a uniformly random subset of the
  network; at every calibration time the pool masks |T| random O sensors and predicts them
  from all other sensors of the network (O minus the mask, plus T), so a masked sensor and
  a target play the same role. Each method must cover close to 90 %: the coverage averaged
  over R independent deployments must lie within t_{0.995, R-1} times the between-
  deployment standard error (at least 0.01) of the method's reference value. References:
  0.9 for the pooled methods; ceil(0.9 (m + 1)) / (m + 1) for the per-time split methods
  (SW, GSCP, naive split with m calibration sensors per time); methods that count
  unbounded intervals as covered (GeoCP Appendix C, sLSCP) are checked one-sided.
  LSCP-JX on leave-one-out kNN residuals (the design's features) is logged, not asserted:
  those features are not exchangeable between calibration sensors and targets (the
  calibration sensor's own reading enters its neighbours' leave-one-out predictions, a
  target's never does), so it undercovers even here. Its code path is asserted on
  residuals without that coupling (reading minus the mean of O at that time), with and
  without the distance features: the target coverage must equal the coverage of the same
  forest on O sensors at the test times (in-distribution reference, paired difference
  within t times its SE, at least 0.01), and lie in [0.9 - tol, 0.95]; the quantile
  forest has no finite-sample guarantee and with leaf size 10 it is a little conservative
  when the conditional law is sharp (LSCP-JX is scored on the first 100 test times, the
  reference on 50 O sensors x 100 times, for speed). sLSCP is also run with a wider eta grid (up to 64 x
  the nearest-neighbour median), because the design grid (up to 4 x) leaves almost every
  interval unbounded.
* Hole hold-out: T = every sensor within a disc; the pool is the usual SCP-a pool (20 %
  random masks inside O, context = rest of O). Only checks that everything runs and the
  structural facts of spec C6 hold (sLSCP unbounded and GeoCP Appendix C infinite in the
  hole); the coverage numbers are logged, with no threshold.

Run (numbers in the log):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .venv/bin/python -I -m pytest \
    code/tests/test_e7_opponents.py -o log_cli=true --log-cli-level=INFO
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from scipy.linalg import cholesky
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import e7_opponents as e7
from uk_core import split_conformal_q

logger = logging.getLogger(__name__)

ALPHA = 0.1
K_PRED = 5  # kNN-mean base predictor
WIDE_ETA = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)  # sLSCP grid beyond the design's (up to 4)
TRUE_COV = e7.CovParams(sigma2=1.0, phi_km=6.0, tau2=0.1)
SIDE_KM = 30.0


# --------------------------------------------------------------------------------------------
# Synthetic data
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Field:
    """Gaussian field on random points: xy (N, 2) km, dist (N, N), values (n_times, N)."""

    xy: np.ndarray
    dist: np.ndarray
    values: np.ndarray
    nn_median_km: float
    r_km: float


def make_field(seed: int, n_points: int, n_times: int, cov: e7.CovParams = TRUE_COV) -> Field:
    """Exponential-plus-nugget Gaussian field with mean 10 on uniform points in a square."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0.0, SIDE_KM, size=(n_points, 2))
    dist = cdist(xy, xy)
    sig = cov.sigma2 * np.exp(-dist / cov.phi_km) + cov.tau2 * np.eye(n_points)
    chol = cholesky(sig, lower=True)
    values = 10.0 + rng.standard_normal((n_times, n_points)) @ chol.T
    d = dist + np.diag(np.full(n_points, np.inf))
    srt = np.sort(d, axis=1)
    return Field(xy=xy, dist=dist, values=values, nn_median_km=float(np.median(srt[:, 0])),
                 r_km=float(np.median(srt[:, 4])))


@dataclass(frozen=True)
class Deployment:
    """Arrays of one deployment, in the form the opponents eat (O-local sensor indices)."""

    obs: np.ndarray
    tgt: np.ndarray
    cal_times: np.ndarray
    test_times: np.ndarray
    dist_oo: np.ndarray
    dist_to: np.ndarray
    pool_resid: np.ndarray
    pool_sensor: np.ndarray
    pool_time: np.ndarray
    pool_feat: np.ndarray  # columns d1, d5, n_r
    tgt_resid: np.ndarray  # (n_test, n_t)
    tgt_feat: np.ndarray  # (n_t, 3)
    loo_cal: np.ndarray  # (n_cal, n_obs)
    loo_test: np.ndarray  # (n_test, n_obs)
    unc_cal: np.ndarray  # reading minus the mean of O at that time, (n_cal, n_obs)
    unc_test: np.ndarray  # (n_test, n_obs)
    unc_tgt: np.ndarray  # (n_test, n_t)


def _config(d: np.ndarray, order: np.ndarray, r_km: float) -> np.ndarray:
    """Columns d1, d5 and number of context sensors within r_km."""
    rows = np.arange(d.shape[0])
    return np.column_stack([d[rows, order[:, 0]], d[rows, order[:, 4]], (d < r_km).sum(axis=1)])


def build_deployment(
    field: Field, tgt: np.ndarray, cal_times: np.ndarray, test_times: np.ndarray, exchangeable: bool,
    rng: np.random.Generator,
) -> Deployment:
    """Pool, target residuals and leave-one-out residuals with the kNN-mean predictor.

    exchangeable=True: each calibration time masks |T| random O sensors and predicts them
    from every other sensor of the network (T included); False: the SCP-a pool (20 % of O
    masked, context = rest of O).
    """
    n = field.dist.shape[0]
    obs = np.setdiff1d(np.arange(n), tgt)
    o_local = np.full(n, -1)
    o_local[obs] = np.arange(obs.size)
    allowed = np.zeros(n, dtype=bool)
    allowed[obs] = True
    if exchangeable:
        allowed[tgt] = True
        n_mask = tgt.size
    else:
        n_mask = round(0.2 * obs.size)
    res, sen, tim, feat = [], [], [], []
    for t in cal_times:
        m_ids = rng.choice(obs, size=n_mask, replace=False)
        ctx = allowed.copy()
        ctx[m_ids] = False
        ctx_ids = np.flatnonzero(ctx)
        d = field.dist[np.ix_(m_ids, ctx_ids)]
        order = np.argsort(d, axis=1, kind="stable")
        res.append(field.values[t, m_ids] - field.values[t, ctx_ids[order[:, :K_PRED]]].mean(axis=1))
        sen.append(o_local[m_ids])
        tim.append(np.full(m_ids.size, t))
        feat.append(_config(d, order, field.r_km))
    d_to = field.dist[np.ix_(tgt, obs)]
    order_t = np.argsort(d_to, axis=1, kind="stable")
    vt = field.values[test_times]
    tgt_resid = vt[:, tgt] - vt[:, obs[order_t[:, :K_PRED]]].mean(axis=2)
    d_oo = field.dist[np.ix_(obs, obs)]
    d_loo = d_oo + np.diag(np.full(obs.size, np.inf))
    nb = obs[np.argsort(d_loo, axis=1, kind="stable")[:, :K_PRED]]
    vc = field.values[cal_times]
    mc = vc[:, obs].mean(axis=1, keepdims=True)
    mt = vt[:, obs].mean(axis=1, keepdims=True)
    return Deployment(
        obs=obs, tgt=tgt, cal_times=cal_times, test_times=test_times, dist_oo=d_oo, dist_to=d_to,
        pool_resid=np.concatenate(res), pool_sensor=np.concatenate(sen), pool_time=np.concatenate(tim),
        pool_feat=np.vstack(feat), tgt_resid=tgt_resid, tgt_feat=_config(d_to, order_t, field.r_km),
        loo_cal=vc[:, obs] - vc[:, nb].mean(axis=2), loo_test=vt[:, obs] - vt[:, nb].mean(axis=2),
        unc_cal=vc[:, obs] - mc, unc_test=vt[:, obs] - mt, unc_tgt=vt[:, tgt] - mt,
    )


def _log_feats(f: np.ndarray, floor_km: float) -> np.ndarray:
    """CondConf features log d1, log d5, n_r (distances floored)."""
    return np.column_stack([np.log(np.maximum(f[:, 0], floor_km)), np.log(np.maximum(f[:, 1], floor_km)), f[:, 2]])


# --------------------------------------------------------------------------------------------
# Running every method on one deployment
# --------------------------------------------------------------------------------------------


@dataclass
class Score:
    """Coverage (unbounded counted as covered), mean width of bounded intervals, unbounded share."""

    cover: float
    width: float
    unbounded: float


def _score_sym(abs_resid: np.ndarray, half: np.ndarray) -> Score:
    half = np.broadcast_to(half, abs_resid.shape)
    fin = np.isfinite(half)
    return Score(cover=float(np.mean(abs_resid <= half)), width=float(np.mean(2.0 * half[fin])) if fin.any()
                 else float("inf"), unbounded=float(np.mean(~fin)))


def run_methods(
    field: Field, dep: Deployment, seed: int, n_condconf_targets: int, n_qrf_train: int,
    jx_runs: tuple[tuple[str, str, bool], ...],
) -> dict[str, Score]:
    """All opponents on one deployment; coverage over (test time, target) pairs.

    jx_runs: LSCP-JX runs as (name, residuals "loo" or "unc", with_distance).
    """
    out: dict[str, Score] = {}
    rng = np.random.default_rng(seed)
    a = np.abs(dep.pool_resid)
    abs_t = np.abs(dep.tgt_resid)
    out["split"] = _score_sym(abs_t, np.full(dep.tgt.size, split_conformal_q(a, ALPHA)))

    chosen, _ = e7.geocp_select_bandwidth(a, dep.pool_sensor, dep.dist_oo, field.nn_median_km, ALPHA)
    out["geocp_alg1"] = _score_sym(abs_t, e7.geocp_halfwidths(a, dep.pool_sensor, dep.dist_to, chosen["geocp"],
                                                              ALPHA)[0])
    out["geocp_atom"] = _score_sym(abs_t, e7.geocp_halfwidths(a, dep.pool_sensor, dep.dist_to, chosen["geocp_atom"],
                                                              ALPHA)[1])

    out["omnist"] = _score_sym(abs_t, e7.omnist_mondrian(a, dep.pool_feat[:, 0], dep.tgt_feat[:, 0], ALPHA).half)
    xy_o, xy_t = field.xy[dep.obs], field.xy[dep.tgt]
    out["clustercp"] = _score_sym(abs_t, e7.cluster_cp(a, dep.pool_sensor, xy_o, xy_t, ALPHA, seed=seed).half)

    pick = e7.stratified_time_sample(dep.pool_time, 1000, rng)
    sub_t = np.sort(rng.choice(dep.tgt.size, size=min(n_condconf_targets, dep.tgt.size), replace=False))
    floor = 0.05 * field.nn_median_km
    phi_c, phi_t = e7.condconf_basis(_log_feats(dep.pool_feat[pick], floor), _log_feats(dep.tgt_feat[sub_t], floor))
    cc = e7.condconf_thresholds(a[pick], phi_c, phi_t, ALPHA)
    out["condconf"] = _score_sym(abs_t[:, sub_t], cc.threshold)

    for name, kind, with_d in jx_runs:
        rc, rt, ry = (dep.loo_cal, dep.loo_test, dep.tgt_resid) if kind == "loo" else (dep.unc_cal, dep.unc_test,
                                                                                         dep.unc_tgt)
        rt, ry = rt[:N_JX_TIMES], ry[:N_JX_TIMES]  # LSCP-JX on the first test times only (speed)
        model = e7.lscp_jx_fit(rc, dep.dist_oo, seed=seed, n_train=n_qrf_train, with_distance=with_d)
        r = e7.lscp_jx_predict(model, rt, dep.dist_to, ALPHA)
        cov = (ry >= r.lo) & (ry <= r.hi)
        out[name] = Score(cover=float(cov.mean()), width=float(np.mean(r.hi - r.lo)), unbounded=0.0)
        # in-distribution reference: the same forest on O sensors at fresh times (subsample for speed)
        sub = np.sort(rng.choice(dep.obs.size, size=min(N_REF_SENSORS, dep.obs.size), replace=False))
        rt_ref = rt[:N_REF_TIMES]
        r = e7.lscp_jx_predict(model, rt_ref, dep.dist_oo[sub], ALPHA, self_index=sub)
        cov = (rt_ref[:, sub] >= r.lo) & (rt_ref[:, sub] <= r.hi)
        out[name + "@O"] = Score(cover=float(cov.mean()), width=float(np.mean(r.hi - r.lo)), unbounded=0.0)

    out.update(run_snapshot_methods(field, dep, TRUE_COV, rng))
    return out


def run_snapshot_methods(field: Field, dep: Deployment, cov: e7.CovParams, rng: np.random.Generator,
                         prefix: str = "") -> dict[str, Score]:
    """SW, GSCP, sLSCP, naive split per test time, and SW pooled over the calibration times."""
    geom = e7.snapshot_geometry(dep.dist_oo, dep.dist_to, cov)
    valid = np.arange(dep.obs.size)
    snaps = []
    for t in dep.cal_times[:20]:
        f, c = e7.random_fit_cal_split(valid, rng)
        snaps.append((field.values[t, dep.obs], f, c))
    eta, _ = e7.slscp_select_eta(snaps, geom, field.nn_median_km, ALPHA)
    eta_wide, _ = e7.slscp_select_eta(snaps, geom, field.nn_median_km, ALPHA, multipliers=WIDE_ETA)
    scores = []
    for t in dep.cal_times:
        f, c = e7.random_fit_cal_split(valid, rng)
        scores.append(e7.sw_calibration_scores(field.values[t, dep.obs], f, c, geom))
    q_pool = e7.pooled_threshold(scores, ALPHA)
    names = ("sw", "gscp", "slscp", "naive", "sw_pool", "slscp_wide")
    dev = {k: [] for k in names}
    half = {k: [] for k in names}
    for t in dep.test_times:
        z, y = field.values[t, dep.obs], field.values[t, dep.tgt]
        f, c = e7.random_fit_cal_split(valid, rng)
        res = e7.snapshot_all(z, f, c, geom, ALPHA, eta)
        res["sw_pool"] = e7.sw_target_intervals(z, f, c, geom, q_pool)
        res["slscp_wide"] = e7.slscp_snapshot(z, f, c, geom, ALPHA, eta_wide)
        for k in names:
            dev[k].append(np.abs(y - res[k].center))
            half[k].append(res[k].half)
    return {prefix + k: _score_sym(np.vstack(dev[k]), np.vstack(half[k])) for k in names}


# --------------------------------------------------------------------------------------------
# Exact identities
# --------------------------------------------------------------------------------------------


def _small_geometry(seed: int, n_obs: int = 40, n_t: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 20, size=(n_obs + n_t, 2))
    d = cdist(xy, xy)
    return d[:n_obs, :n_obs], d[n_obs:, :n_obs], rng.normal(5.0, 2.0, size=n_obs)


def test_sw_whitening_equals_sequential_standardisation() -> None:
    """Sen Lemma 2: inverse-Cholesky whitening = conditional standardisation (7)(8); step 9 = last row of L^{-1}."""
    cov = e7.CovParams(sigma2=1.3, phi_km=4.0, tau2=0.2)
    d_oo, d_to, z = _small_geometry(1)
    geom = e7.snapshot_geometry(d_oo, d_to, cov)
    perm = np.random.default_rng(2).permutation(d_oo.shape[0])
    fit, cal = perm[:26], perm[26:]
    e_fast = e7.sw_calibration_scores(z, fit, cal, geom, signed=True)

    idx = np.concatenate([fit, cal])
    sig = cov.sigma2 * np.exp(-d_oo[np.ix_(idx, idx)] / cov.phi_km) + cov.tau2 * np.eye(idx.size)
    r = z[idx] - z[fit].mean()
    e_ref = np.empty(cal.size)
    for i in range(cal.size):
        k = fit.size + i
        s_ii = sig[:k, :k]
        mu = sig[k, :k] @ np.linalg.solve(s_ii, r[:k])
        nu = sig[k, k] - sig[k, :k] @ np.linalg.solve(s_ii, sig[:k, k])
        e_ref[i] = (r[k] - mu) / np.sqrt(nu)
    np.testing.assert_allclose(e_fast, e_ref, rtol=1e-6, atol=1e-9)

    iv = e7.sw_target_intervals(z, fit, cal, geom, q=1.0)
    k_t = cov.sigma2 * np.exp(-d_to[:, idx] / cov.phi_km)
    for j in range(d_to.shape[0]):
        full = np.block([[sig, k_t[j][:, None]], [k_t[j][None, :], np.array([[cov.sigma2 + cov.tau2]])]])
        last = np.linalg.inv(np.linalg.cholesky(full))[-1]
        a_vec, d_last = last[:-1], last[-1]
        np.testing.assert_allclose(iv.center[j], z[fit].mean() - a_vec @ r / d_last, rtol=1e-6)
        np.testing.assert_allclose(iv.half[j], 1.0 / d_last, rtol=1e-6)

    # the single-factorisation path gives the same SW and GSCP as the separate entry points
    both = e7.snapshot_all(z, fit, cal, geom, ALPHA, eta_km=3.0)
    for name, fn in (("sw", e7.sw_snapshot), ("gscp", e7.gscp_snapshot), ("naive", e7.naive_snapshot)):
        single = fn(z, fit, cal, geom, ALPHA)
        np.testing.assert_allclose(both[name].center, single.center, rtol=1e-8)
        np.testing.assert_allclose(both[name].half, single.half, rtol=1e-8)
    sl = e7.slscp_snapshot(z, fit, cal, geom, ALPHA, eta_km=3.0)
    np.testing.assert_allclose(both["slscp"].half, sl.half, rtol=1e-8)


def test_gscp_matches_direct_kriging_on_fitting_set() -> None:
    """GSCP scores and target moments equal kriging with Sigma_F^{-1} (Sen (4)(5))."""
    cov = e7.CovParams(sigma2=0.8, phi_km=3.0, tau2=0.05)
    d_oo, d_to, z = _small_geometry(3)
    geom = e7.snapshot_geometry(d_oo, d_to, cov)
    perm = np.random.default_rng(4).permutation(d_oo.shape[0])
    fit, cal = perm[:25], perm[25:]
    f_hat = z[fit].mean()
    s_ff = cov.sigma2 * np.exp(-d_oo[np.ix_(fit, fit)] / cov.phi_km) + cov.tau2 * np.eye(fit.size)
    inv = np.linalg.inv(s_ff)
    k_cf = cov.sigma2 * np.exp(-d_oo[np.ix_(cal, fit)] / cov.phi_km)
    mu = k_cf @ inv @ (z[fit] - f_hat)
    nu = cov.sigma2 + cov.tau2 - np.einsum("ij,jk,ik->i", k_cf, inv, k_cf)
    np.testing.assert_allclose(e7.gscp_calibration_scores(z, fit, cal, geom), np.abs(z[cal] - f_hat - mu) / np.sqrt(nu),
                               rtol=1e-6)
    k_tf = cov.sigma2 * np.exp(-d_to[:, fit] / cov.phi_km)
    iv = e7.gscp_target_intervals(z, fit, cal, geom, q=2.0)
    np.testing.assert_allclose(iv.center, f_hat + k_tf @ inv @ (z[fit] - f_hat), rtol=1e-6)
    np.testing.assert_allclose(iv.half, 2.0 * np.sqrt(cov.sigma2 + cov.tau2 - np.einsum("ij,jk,ik->i", k_tf, inv, k_tf)),
                               rtol=1e-6)


def test_snapshot_unbounded_when_calibration_set_small() -> None:
    """m < 9 at alpha = 0.1: the threshold is the (m+1)-th of {|e|, +inf}, so the interval is unbounded."""
    d_oo, d_to, z = _small_geometry(5, n_obs=20)
    geom = e7.snapshot_geometry(d_oo, d_to, TRUE_COV)
    fit, cal = np.arange(12), np.arange(12, 20)
    for fn in (e7.sw_snapshot, e7.gscp_snapshot, e7.naive_snapshot):
        assert np.all(fn(z, fit, cal, geom, ALPHA).unbounded)
    assert not np.any(e7.sw_snapshot(z, np.arange(11), np.arange(11, 20), geom, ALPHA).unbounded)


def test_condconf_constant_basis_is_split_conformal() -> None:
    """Phi = [1]: S* is the ceil((n+1)(1-alpha))-th smallest score, within the bisection tolerance."""
    rng = np.random.default_rng(6)
    for n, alpha in ((150, 0.1), (299, 0.1), (77, 0.2)):
        s = np.abs(rng.standard_normal(n)) * 3.0
        res = e7.condconf_thresholds(s, np.ones((n, 1)), np.ones((2, 1)), alpha)
        q = split_conformal_q(s, alpha)
        tol = 1e-3 * q
        assert np.all(res.threshold >= q - 1e-9) and np.all(res.threshold <= q + tol), (res.threshold, q)


def test_condconf_disjoint_groups_is_groupwise_split() -> None:
    """Disjoint group indicators: S* is the within-group split-conformal quantile (infinite for n_G < 9)."""
    rng = np.random.default_rng(7)
    sizes, scales = (120, 60, 30, 5), (1.0, 2.0, 5.0, 1.0)
    groups = np.repeat(np.arange(4), sizes)
    s = np.abs(rng.standard_normal(groups.size)) * np.repeat(scales, sizes)
    phi_c = (groups[:, None] == np.arange(4)[None, :]).astype(float)
    res = e7.condconf_thresholds(s, phi_c, np.eye(4), ALPHA)
    for g in range(4):
        q = split_conformal_q(s[groups == g], ALPHA)
        if np.isinf(q):
            assert np.isinf(res.threshold[g])
        else:
            assert q - 1e-9 <= res.threshold[g] <= q + 1e-3 * split_conformal_q(s, ALPHA), (g, res.threshold[g], q)


def test_slscp_large_eta_is_gscp() -> None:
    """eta -> infinity gives equal weights 1/(m+1) (Mao (12)): sLSCP reduces to split GSCP."""
    d_oo, d_to, z = _small_geometry(13, n_obs=40)
    geom = e7.snapshot_geometry(d_oo, d_to, TRUE_COV)
    fit, cal = np.arange(14), np.arange(14, 40)  # m = 26, 0.9 (m + 1) = 24.3 is not an integer
    g = e7.gscp_snapshot(z, fit, cal, geom, ALPHA)
    s = e7.slscp_snapshot(z, fit, cal, geom, ALPHA, eta_km=1e6)
    np.testing.assert_allclose(s.half, g.half, rtol=1e-12)
    np.testing.assert_allclose(s.center, g.center, rtol=1e-12)
    tiny = e7.slscp_snapshot(z, fit, cal, geom, ALPHA, eta_km=1e-3)  # only the target's own weight left
    assert np.all(tiny.unbounded)


def test_stratified_time_sample_is_balanced() -> None:
    rng = np.random.default_rng(8)
    times = np.repeat(np.arange(50), rng.integers(5, 30, size=50))
    pick = e7.stratified_time_sample(times, 400, rng)
    counts = np.bincount(times[pick], minlength=50)
    cap = np.bincount(times, minlength=50)
    full = counts == cap
    assert pick.size == 400 and np.unique(pick).size == 400
    assert counts[~full].max() - counts[~full].min() <= 1 and np.all(counts[full] <= counts[~full].max())


def test_qrf_weights_sum_to_one_and_quantiles_monotone() -> None:
    rng = np.random.default_rng(9)
    x = rng.standard_normal((3000, 5))
    y = x[:, 0] + rng.standard_normal(3000) * (0.5 + np.abs(x[:, 1]))
    model = e7.qrf_fit(x, y, seed=1, n_trees=50)
    xq = rng.standard_normal((300, 5))
    w = e7.qrf_weights(model, xq)
    np.testing.assert_allclose(np.asarray(w.sum(axis=1)).ravel(), 1.0, atol=1e-12)
    assert np.all(w.data > 0)
    levels = np.linspace(0.0, 1.0, 41)
    q = e7.qrf_quantiles(model, xq, levels, chunk=97)
    assert np.all(np.diff(q, axis=1) >= 0)
    # level 0 and 1 are the extremes of the weighted support; level p by brute force
    dense = w.toarray()
    for i in range(0, 300, 37):
        supp = model.y_sorted[dense[i] > 0]
        assert q[i, 0] == supp.min() and q[i, -1] == supp.max()
        cdf = np.cumsum(dense[i])
        for j, p in ((10, levels[10]), (36, levels[36])):
            assert q[i, j] == model.y_sorted[np.argmax(cdf >= p - 1e-10)]
    lo, hi, beta = e7.lscp_jx_intervals(model, xq, ALPHA)
    assert np.all(hi >= lo) and np.all((beta >= 0) & (beta <= ALPHA + 1e-12))


def test_omnist_groups_and_edges() -> None:
    rng = np.random.default_rng(10)
    d1 = np.round(rng.exponential(2.0, size=5000), 1)  # many ties, as with a finite sensor set
    s = rng.exponential(1.0, size=5000) * (1.0 + d1)
    tgt_d1 = np.array([0.0, d1.min(), np.median(d1), d1.max(), 10 * d1.max()])
    res = e7.omnist_mondrian(s, d1, tgt_d1, ALPHA)
    g_pool = np.searchsorted(res.edges, d1, side="left")
    for g in range(5):
        if res.n_group[g]:
            assert res.q_group[g] == split_conformal_q(s[g_pool == g], ALPHA)
    assert res.group[0] == 0 and res.group[1] == 0
    assert res.group[-1] == res.group[-2] == np.flatnonzero(res.n_group)[-1]
    assert np.all(np.isfinite(res.half))


def test_cluster_cp_fallback_to_global() -> None:
    rng = np.random.default_rng(11)
    xy = np.vstack([rng.normal(c, 0.5, size=(10, 2)) for c in ((0, 0), (20, 0), (0, 20))])
    sensor = np.concatenate([np.repeat(np.arange(10), 40), np.repeat(np.arange(10, 20), 40), np.arange(20, 30)])
    s = rng.exponential(1.0, size=sensor.size) * np.where(sensor < 10, 1.0, 3.0)
    res = e7.cluster_cp(s, sensor, xy, np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]]), ALPHA, seed=0, n_clusters=3)
    small = res.cluster[2]
    assert res.n_cluster[small] == 10 and res.fallback[small] and res.half[2] == split_conformal_q(s, ALPHA)
    big = res.cluster[0]
    assert not res.fallback[big] and res.half[0] == split_conformal_q(s[sensor < 10], ALPHA)


def test_geocp_bandwidth_cv_excludes_own_sensor() -> None:
    """The validation half-width of sensor j uses only the residuals of the other sensors."""
    rng = np.random.default_rng(12)
    n_obs = 12
    xy = rng.uniform(0, 10, size=(n_obs, 2))
    d_oo = cdist(xy, xy)
    sensor = np.repeat(np.arange(n_obs), 30)
    s = rng.exponential(1.0, size=sensor.size) * (1.0 + sensor / 4.0)
    s[sensor == 0] = 50.0  # a sensor that its own residuals would cover trivially
    _, grid = e7.geocp_select_bandwidth(s, sensor, d_oo, nn_median_km=1.0, alpha=ALPHA, multipliers=(0.5, 2.0))
    for row in grid:
        cov1 = cov2 = 0.0
        for j in range(n_obs):
            keep = sensor != j
            q1, q2 = e7.geocp_halfwidths(s[keep], sensor[keep], d_oo[j : j + 1], row["bandwidth_km"], ALPHA)
            cov1 += np.sum(s[sensor == j] <= q1[0])
            cov2 += np.sum(s[sensor == j] <= q2[0])
        assert row["geocp_val_cov"] == pytest.approx(cov1 / s.size)
        assert row["geocp_atom_val_cov"] == pytest.approx(cov2 / s.size)
    assert grid[0]["geocp_val_cov"] < 1.0  # sensor 0 is not covered by the others' residuals


# --------------------------------------------------------------------------------------------
# Coverage on synthetic deployments
# --------------------------------------------------------------------------------------------


N_POINTS = 300
N_TARGET = 75
N_CAL, N_TEST = 200, 200
R_DEPLOY = 6

ONE_SIDED = {"geocp_atom", "slscp", "slscp_wide"}  # unbounded intervals counted as covered
NOT_ASSERTED = {"lscp_jx", "lscp_jx@O"}  # leave-one-out features not exchangeable (module docstring); logged only
JX_PAIRED = {"lscp_jx_unc", "lscp_jx_dist_unc"}  # checked against the same forest on O ("@O")
JX_UPPER = 0.95
N_REF_SENSORS, N_REF_TIMES = 50, 100  # size of the in-distribution LSCP-JX reference
N_JX_TIMES = 100  # test times evaluated for LSCP-JX
JX_EXCHANGEABLE = (("lscp_jx", "loo", False), ("lscp_jx_unc", "unc", False), ("lscp_jx_dist_unc", "unc", True))
JX_HOLE = (("lscp_jx", "loo", False), ("lscp_jx_dist", "loo", True))


def _reference(name: str, n_obs: int) -> float:
    if name in ("sw", "gscp", "naive"):
        m = n_obs - round(2.0 / 3.0 * n_obs)
        return float(np.ceil((1 - ALPHA) * (m + 1)) / (m + 1))
    return 1.0 - ALPHA


def test_random_holdout_coverage_near_nominal() -> None:
    """Exchangeable random hold-out: every method covers close to 90 % (tolerance from the SE)."""
    runs: list[dict[str, Score]] = []
    for i in range(R_DEPLOY):
        field = make_field(e7.stable_seed("e7-test-field", i), N_POINTS, N_CAL + N_TEST)
        rng = np.random.default_rng(e7.stable_seed("e7-test-deploy", i))
        tgt = np.sort(rng.choice(N_POINTS, size=N_TARGET, replace=False))
        dep = build_deployment(field, tgt, np.arange(N_CAL), np.arange(N_CAL, N_CAL + N_TEST), True, rng)
        runs.append(run_methods(field, dep, seed=e7.stable_seed("e7-test-methods", i), n_condconf_targets=30,
                                n_qrf_train=5000, jx_runs=JX_EXCHANGEABLE))
    t_crit = stats.t.ppf(0.995, R_DEPLOY - 1)
    failures = []
    logger.info("random hold-out, %d deployments: method  coverage (SE)  reference  tolerance  width  unbounded",
                R_DEPLOY)
    for name in runs[0]:
        cov = np.array([r[name].cover for r in runs])
        se = cov.std(ddof=1) / np.sqrt(R_DEPLOY)
        tol = max(t_crit * se, 0.01)
        ref = _reference(name, N_POINTS - N_TARGET)
        width = np.mean([r[name].width for r in runs])
        unb = np.mean([r[name].unbounded for r in runs])
        logger.info("  %-16s %.4f (%.4f)  %.4f  %.4f  %.3f  %.4f%s", name, cov.mean(), se, ref, tol, width, unb,
                    "  (not asserted)" if name in NOT_ASSERTED else "")
        if name in NOT_ASSERTED or name.endswith("@O"):
            continue
        if name in JX_PAIRED:
            diff = cov - np.array([r[name + "@O"].cover for r in runs])
            tol_d = max(t_crit * diff.std(ddof=1) / np.sqrt(R_DEPLOY), 0.01)
            logger.info("    %s minus same forest on O: %+.4f (tolerance %.4f)", name, diff.mean(), tol_d)
            if abs(diff.mean()) > tol_d or not (ref - tol <= cov.mean() <= JX_UPPER):
                failures.append(f"{name}: {cov.mean():.4f}, paired difference {diff.mean():+.4f} +- {tol_d:.4f}")
            continue
        low_ok = cov.mean() >= ref - tol
        high_ok = name in ONE_SIDED or cov.mean() <= ref + tol
        if not (low_ok and high_ok):
            failures.append(f"{name}: {cov.mean():.4f} vs {ref:.4f} +- {tol:.4f}")
    assert not failures, failures


def test_hole_holdout_runs_and_shows_c6_behaviour() -> None:
    """Targets in one big hole, SCP-a pool: record the numbers; sLSCP and GeoCP Appendix C go unbounded."""
    field = make_field(e7.stable_seed("e7-test-hole-field"), N_POINTS, N_CAL + N_TEST)
    centre = np.array([SIDE_KM / 2, SIDE_KM / 2])
    rad = np.linalg.norm(field.xy - centre, axis=1)
    tgt = np.flatnonzero(rad <= 0.25 * SIDE_KM)
    rng = np.random.default_rng(e7.stable_seed("e7-test-hole"))
    dep = build_deployment(field, tgt, np.arange(N_CAL), np.arange(N_CAL, N_CAL + N_TEST), False, rng)
    res = run_methods(field, dep, seed=e7.stable_seed("e7-test-hole-methods"), n_condconf_targets=30,
                      n_qrf_train=8000, jx_runs=JX_HOLE)
    wrong = e7.CovParams(sigma2=TRUE_COV.sigma2, phi_km=TRUE_COV.phi_km / 3.0, tau2=TRUE_COV.tau2)
    res.update(run_snapshot_methods(field, dep, wrong, rng, prefix="phi/3:"))
    logger.info("hole hold-out: %d targets (min distance to O %.1f-%.1f km), %d observed; method coverage width "
                "unbounded", tgt.size, dep.dist_to.min(axis=1).min(), dep.dist_to.min(axis=1).max(), dep.obs.size)
    for name, sc in res.items():
        logger.info("  %-18s %.4f  %.3f  %.4f", name, sc.cover, sc.width, sc.unbounded)
    assert all(np.isfinite(sc.cover) for sc in res.values())
    assert res["slscp"].unbounded > 0.0
    # GeoCP Appendix C at the smallest grid bandwidth: infinite at the target deepest in the hole
    a = np.abs(dep.pool_resid)
    deep = int(np.argmax(dep.dist_to.min(axis=1)))
    b0 = e7.GEOCP_BANDWIDTH_MULTIPLIERS[0] * field.nn_median_km
    q1, q2 = e7.geocp_halfwidths(a, dep.pool_sensor, dep.dist_to[deep : deep + 1], b0, ALPHA)
    assert np.isinf(q2[0]) and np.isfinite(q1[0])
    chosen, _ = e7.geocp_select_bandwidth(a, dep.pool_sensor, dep.dist_oo, field.nn_median_km, ALPHA)
    q_atom = e7.geocp_halfwidths(a, dep.pool_sensor, dep.dist_to, chosen["geocp_atom"], ALPHA)[1]
    logger.info("GeoCP bandwidths chosen in O: %s; Appendix C infinite on %d of %d targets", chosen,
                int(np.isinf(q_atom).sum()), q_atom.size)
