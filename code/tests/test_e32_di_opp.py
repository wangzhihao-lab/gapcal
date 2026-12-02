"""Tests of code/e32_di_opp.py: the three methods, the DI, the leave-one-out path, the outputs and the job list.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e32_di_opp.py -q
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e11_vs_opponents as vo
import e12_ours as e12o
import e17_conf_report as cr
import e25_krigvar as kv
import e32_di_opp as dp
import uk_e7_report as er
from uk_core import neighbour_table, split_conformal_q
from uk_gate1 import Dataset

CFG = dataclasses.replace(ec.E7Config(), k_krig=6, k_krig_search=10, krig_systems=7, krig_rows=50)
REF_COV = ec.CovParams(sigma2=3.123456789012345, phi_km=47.77777777777778, tau2=0.3141592653589793)


# ----------------------------------------------------------------------------- quantiles and bins


def test_conformal_rank_and_quantile() -> None:
    """The guarded rank of the author's code; the largest score above n; inf without a score."""
    assert dp.conformal_rank(19, 0.1) == 18
    # at alpha = 0.1 the guard never changes the rank (checked up to 2e6 when written); uk_core's split_conformal_q
    # uses the unguarded rank
    assert all(dp.conformal_rank(m) == int(np.ceil((m + 1) * (1.0 - 0.1))) for m in range(1, 20000))
    s = np.arange(1.0, 20.0)
    assert dp.conformal_quantile(s) == 18.0 == split_conformal_q(s, 0.1)
    five = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    assert dp.conformal_quantile(five) == 5.0 and math.isinf(split_conformal_q(five, 0.1))  # k = 6 > 5
    assert math.isinf(dp.conformal_quantile(np.array([])))
    rng = np.random.default_rng(0)
    for n in (99, 100, 1234, 5001):  # away from the floating-point edge both ranks agree
        x = rng.normal(size=n)
        assert dp.conformal_quantile(x) == split_conformal_q(x, 0.1)


def test_edges_and_bins() -> None:
    """Linear quantile edges with infinite outer edges; [e_b, e_b+1) bins; values beyond either end clipped."""
    e = dp.di_edges(np.array([0.0, 1.0, 2.0, 3.0, 4.0]), 2)
    assert e[0] == -np.inf and e[1] == 2.0 and e[2] == np.inf
    assert dp.di_bins(np.array([-1.0, 0.0, 1.99, 2.0, 4.0, 9.0]), e, 2).tolist() == [0, 0, 0, 1, 1, 1]
    e5 = dp.di_edges(np.linspace(0.0, 1.0, 11), 5)
    assert np.allclose(e5[1:-1], [0.2, 0.4, 0.6, 0.8])


def test_bin_quantiles_fallback_and_running_max() -> None:
    """A bin below min_n takes the global quantile; the running maximum lifts later bins."""
    scores = np.r_[np.full(30, 5.0), np.full(30, 1.0), np.full(3, 9.0)]
    bins = np.r_[np.zeros(30, int), np.ones(30, int), np.full(3, 2)]
    info = dp.bin_quantiles(scores, bins, np.array([-np.inf, 1.0, 2.0, np.inf]), 3, 0.1, True, 15)
    assert info.q_raw.tolist() == [5.0, 1.0, info.q_global] and info.fallback.tolist() == [False, False, True]
    assert info.q.tolist() == [5.0, 5.0, max(5.0, info.q_global)] and info.counts.tolist() == [30, 30, 3]
    flat = dp.bin_quantiles(scores, bins, np.array([-np.inf, 1.0, 2.0, np.inf]), 3, 0.1, False, 15)
    assert flat.q.tolist() == flat.q_raw.tolist()


def test_station_edges_keep_a_station_in_one_bin() -> None:
    """Edges from the station DIs; every pair of a station falls in the station's bin."""
    di_st = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    reps = np.array([1, 50, 2, 30, 3, 40])
    di_pair = np.repeat(di_st, reps)
    res = np.arange(di_pair.size, dtype=float)
    _h, info = dp.di_mondrian(res, di_pair, np.array([0.0]), di_units=di_st, k_bins=3, min_n=1)
    assert np.allclose(info.edges[1:-1], np.quantile(di_st, [1 / 3, 2 / 3]))
    b_st = dp.di_bins(di_st, info.edges, 3)
    assert info.counts.tolist() == [int(reps[b_st == b].sum()) for b in range(3)]


def test_k1_without_running_max_is_split_cp() -> None:
    """DI-Mondrian with K = 1 and no running maximum is split conformal on the pooled pairs."""
    rng = np.random.default_rng(3)
    res = np.abs(rng.normal(size=4321))
    di = rng.gamma(2.0, 0.2, res.size)
    half, info = dp.di_mondrian(res, di, np.array([0.0, 5.0]), k_bins=1, monotone=False)
    assert half.tolist() == [split_conformal_q(res, 0.1)] * 2 and info.counts.tolist() == [res.size]


def test_di_norm_by_hand() -> None:
    """s = r / ((kappa + DI) + 1e-6); half = q ((kappa + DI(x)) + 1e-6)."""
    res = np.array([1.0, 2.0, 3.0])
    di = np.array([0.0, 0.75, 0.25])
    half, q = dp.di_norm(res, di, np.array([1.0]), alpha=0.5)
    s = res / ((0.25 + di) + 1e-6)
    assert q == float(np.sort(s)[math.ceil(4 * 0.5 - 1e-9) - 1])
    assert half[0] == q * ((0.25 + 1.0) + 1e-6)


def test_di_cqr_symmetric_model_and_inverted() -> None:
    """With q_lo, q_hi = f -+ z sigma the interval is f -+ (z sigma + Q); a negative half-width is kept."""
    rng = np.random.default_rng(5)
    f = rng.normal(size=200)
    sig = np.full(200, 2.0)
    y = f + rng.normal(scale=0.1, size=200)  # the model interval over-covers: Q < 0
    di = rng.uniform(size=200)
    fq = np.array([0.0, 1.0])
    sq = np.array([2.0, 0.01])
    lo, hi, half, info = dp.di_cqr(f - dp.Z * sig, f + dp.Z * sig, y, di, fq - dp.Z * sq, fq + dp.Z * sq,
                                   np.array([0.5, 0.5]), k_bins=1)
    assert info.q[0] < 0 and np.allclose(half, dp.Z * sq + info.q[0], rtol=0, atol=1e-14)
    assert half[1] < 0 and lo[1] > hi[1]


# ----------------------------------------------------------------------------- DI


def test_di_values_by_hand_and_blocks() -> None:
    """d1 leave-one-out within O, d1 of targets against O, mean distance over ordered pairs; blocks do not matter."""
    xy = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [3.0, 4.0], [10.0, 0.0], [0.0, 0.0]])
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    obs = np.array([0, 1, 2, 5])  # 5 is co-located with 0
    tg = np.array([3, 4])
    di_o, di_t, d1_o, d1_t, d_bar = dp.di_values(dist, obs, tg)
    sub = dist[np.ix_(obs, obs)]
    assert d_bar == pytest.approx(sub.sum() / (4 * 3), rel=1e-15)
    assert d1_o.tolist() == [0.0, 3.0, 4.0, 0.0] and d1_t.tolist() == [3.0, 7.0]
    for blk in (1, 2, 3):
        a = dp.di_values(dist, obs, tg, block=blk)
        assert np.allclose(a[0], di_o, rtol=1e-15) and np.allclose(a[1], di_t, rtol=1e-15)
    with pytest.raises(ValueError):
        dp.di_values(dist, np.array([0]), tg)


def test_no_factorisation_in_the_driver() -> None:
    """Acceptance 5: no Cholesky or other factorisation call in the driver (kriging systems are 31 x 31 solves)."""
    src = (CODE_DIR / "e32_di_opp.py").read_text()
    assert "cholesky" not in src and "cho_factor" not in src and "linalg" not in src


# ----------------------------------------------------------------------------- the deployment path


def _dataset(xy: np.ndarray, values: np.ndarray, valid: np.ndarray, name: str = "toy") -> Dataset:
    """A Dataset with Euclidean distances (km) between the given points."""
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    return Dataset(name=name, values=values, valid=valid, dist=dist, xy=xy, r_sph=1.0, road=None, road_dir=None,
                   r_road=None, road_cap_km=None)


def _toy(n: int = 60, n_t: int = 80, seed: int = 3, missing: float = 0.1) -> Dataset:
    """Random network with a spatial trend and missing readings."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0.0, 100.0, (n, 2))
    xy[1] = xy[20]
    values = rng.normal(20.0, 5.0, (n_t, n)) + 0.1 * xy[:, 0][None, :]
    valid = rng.random((n_t, n)) > missing
    return _dataset(xy, values, valid)


def _ref(tmp_path: Path, deploys: tuple[int, ...] = (1000,)) -> kv.CovRef:
    """A cheap-style reference covariance for the toy deployments."""
    d = tmp_path / "cheap"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"dataset": "toy", "scheme": "cluster", "deploy": i, "sigma2": REF_COV.sigma2,
                   "phi_km": REF_COV.phi_km, "tau2": REF_COV.tau2, "mae_krg": 1.0} for i in deploys]).to_csv(
        d / "deploy.csv", index=False)
    return kv.load_cov_ref(d)


@pytest.fixture
def fixed(monkeypatch: pytest.MonkeyPatch) -> Dataset:
    """The toy network with a fixed deployment (targets 0..7) and fixed times."""
    ds = _toy()
    targets = np.arange(8)
    context = np.setdiff1d(np.arange(ds.values.shape[1]), targets)

    def deployment(ds_: Dataset, scheme: str, i: int, cfg: ec.E7Config | None = None
                   ) -> tuple[np.ndarray, np.ndarray, float, int]:
        return targets, context, 0.2, -1

    def times(ds_: Dataset, obs: np.ndarray, scheme: str, i: int, cfg: ec.E7Config | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return np.arange(0, 40), np.arange(40, 55), np.arange(55, 58), np.arange(58, 80)

    monkeypatch.setattr(ec, "deployment", deployment)
    monkeypatch.setattr(ec, "times", times)
    return ds


def test_loo_tables_match_unit_residual_tables(fixed: Dataset) -> None:
    """Row u of the stacked table is the table unit_residuals builds for the mask {obs[u]}."""
    _t, obs, _f, _k = ec.deployment(fixed, "cluster", 1000, CFG)
    tab = dp.loo_tables(fixed.dist, obs, CFG.k_krig_search)
    for u in (0, 5, obs.size - 1):
        one = neighbour_table(fixed.dist, obs[u : u + 1], np.setdiff1d(obs, obs[u : u + 1]), CFG.k_krig_search)
        assert np.array_equal(tab.idx[u], one.idx[0]) and np.array_equal(tab.dist[u], one.dist[0])


def test_run_one_outputs_and_readers(fixed: Dataset, tmp_path: Path) -> None:
    """run_one: Split CP pairs reproduced, K = 1 equals pooled_split_q, columns for the readers, equal bytes twice."""
    ref = _ref(tmp_path)
    res = dp.run_one(fixed, "cluster", 1000, CFG, ref, degenerate=True)
    dep = res.deploy
    assert dep["loo_check"] == "identical" and dep["pred_check"] == "identical" and dep["n_var_negative"] == 0
    assert dep["cov_source"].endswith("cheap/deploy.csv") and dep["sigma2"] == REF_COV.sigma2
    deg = res.degenerate
    assert deg is not None
    if int(deg["rank_author"].iloc[0]) == int(deg["rank_split"].iloc[0]):
        assert (deg["q_k1"] == deg["q_split"]).all()
    assert [m["method"] for m in res.metrics] == list(dp.METHODS)
    out1, out2 = tmp_path / "a", tmp_path / "b"
    for d in (out1, out2):
        d.mkdir()
        dp.write_outputs(d, [dp.run_one(fixed, "cluster", 1000, CFG, ref, degenerate=True)], [])
    for f in ("metrics.csv", "sites.csv", "deploy.csv", "degenerate.csv"):
        assert (out1 / f).read_bytes() == (out2 / f).read_bytes()
    met, sites, dep_df = (pd.read_csv(out1 / f) for f in ("metrics.csv", "sites.csv", "deploy.csv"))
    assert set(er.METRIC_KEY) | {"cov", "share_loc90", "width_finite", "share_pairs_inf", "is_finite", "is_mean",
                                 "n_test_pairs", "cov_finite", "cov_within", "cov_beyond",
                                 "n_pairs_beyond"} <= set(met.columns)
    assert set(er.SITE_KEY) | {"n_pairs", "q0_krg", "di", "beyond", kv.SITE_COV,
                               *(dp.site_cov(m) for m in dp.METHODS)} <= set(sites.columns)
    assert not any(c.startswith(("sec", "load")) for c in dep_df.columns)
    g = er.read_group("cheap", [out1])
    fr = vo.opponent_frame(g.metrics, cr.OPP_SOURCE["cheap"])
    assert sorted(fr["method"]) == sorted(dp.METHODS) and (fr["base"] == dp.PREDICTOR).all()
    assert dp.check_dir(out1, "toy", "cluster", 1000, 1001) == []
    assert dp.check_dir(out1, "toy", "cluster", 1000, 1002) != []
    # E25 on the same deployment and covariance: the same test pairs, f and sigma
    e25 = kv.run_one(fixed, "cluster", 1000, CFG, cov_ref=ref)
    for c in ("mae_krg", "var_min_valid", "var_median_valid", "n_test_pairs"):
        assert e25.deploy[c] == dep[c]
    assert e25.metrics["cov"] == dep["e25_cov"] and e25.metrics["is_finite"] == dep["e25_is_finite"]
    assert np.array_equal(e25.sites["q0_krg"].to_numpy(), res.sites["q0_krg"].to_numpy(), equal_nan=True)


def test_split_cp_scores_are_the_e17_ones(fixed: Dataset, tmp_path: Path) -> None:
    """The calibration residuals are unit_residuals of loo_masks(O) (e17_dev's loo_global_sc path)."""
    ref = _ref(tmp_path)
    res = dp.run_one(fixed, "cluster", 1000, CFG, ref, degenerate=True)
    _t, obs, _f, _k = ec.deployment(fixed, "cluster", 1000, CFG)
    ts_train, ts_cal, _v, _ts = ec.times(fixed, obs, "cluster", 1000, CFG)
    beta = ec.train_lr(fixed, obs, ts_train, CFG, ("toy", "cluster", 1000))
    eps = ec.sigma_floor(fixed, obs, ts_train, CFG)
    gm = e12o.loo_masks(obs)
    s = ec.unit_residuals(fixed, obs, gm, np.arange(len(gm)), ts_cal, CFG, beta, REF_COV, eps=eps).scores("krg")
    assert res.deploy["n_cal_pairs"] == int((~np.isnan(s)).sum())
    assert res.degenerate is not None and res.degenerate["q_split"].iloc[0] == e12o.pooled_split_q(s)


# ----------------------------------------------------------------------------- job list


def test_job_lines() -> None:
    """146 jobs, unique ids, run then check, the output layout runs/e32_dicp/<set>/dicp/<chunk>."""
    lines = dp.job_lines()
    ids = [ln.split("\t")[0] for ln in lines]
    assert len(lines) == 46 + 42 + 12 + 23 + 23 and len(ids) == len(set(ids))
    assert all(len(ln.split("\t")) == 3 for ln in lines)
    assert all("${POOL_RESUME:-}" in ln and ".venv/bin/python -I code/e32_di_opp.py check" in ln for ln in lines)
    assert all(" --out-dir runs/e32_dicp/" in ln and "/dicp/" in ln for ln in lines)
    assert all("/cheap" in ln.split("--cov-ref-dir ")[1].split()[0] for ln in lines)
    assert len({ln.split("\t")[1] for ln in lines[:5]}) == 5  # the sets are interleaved
    assert dp._check_sets(ROOT) == [] or not (ROOT / "data_e17").exists()
