"""Tests of code/e7_assumptions.py: PIT, violation and distance of CDFs, permutation size, bins, tables, report,
and the identity with the E7 smoke run on AQI-36 random hold-out deployment 0 (slow: reads the data, about 5 s).
Design v1 (plan/assumption_check_design.md 1.1): sensor-level values and the size of their permutation test under
extreme within-sensor correlation, the Q2/Q3 cell condition, the dominance PIT (m_dom = n_dom on AQI-36, dom_fail
under M on synthetic data) and the fixed 1,000 test times of the noise-aligned Q_0.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e7_assumptions.py -o log_cli=true --log-cli-level=INFO
"""

from __future__ import annotations

import dataclasses
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.spatial.distance import cdist

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_assumptions as ea
import e7_common as ec
import e7_ours as eo
import uk_e7 as drv
from uk_gate1 import Dataset, stable_seed

logger = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
SMOKE_SITES = ROOT / "runs" / "e7_smoke_20261109_195832" / "sites.csv"
CFG = dataclasses.replace(ec.E7Config(), k_u=ea.K_U_PIT)
HAS_DATA = (DATA_DIR / "clean" / "aqi36.npz").exists()
# slow tests (real data, about 5 s in all) follow the directory's practice: skipped only if the inputs are missing
needs_data = pytest.mark.skipif(not (HAS_DATA and SMOKE_SITES.exists()), reason="cleaned data or E7 smoke missing")


# ----------------------------------------------------------------------------- PIT


def test_randomized_pit_by_hand() -> None:
    """Ties are spread by V over the tied ranks; NaN units are not counted; NaN Q_0 or no unit gives NaN."""
    qu = np.array([[1.0, 2.0, 2.0, 3.0, np.nan]] * 3 + [[np.nan] * 5])
    q0 = np.array([2.0, 2.0, 2.0, 2.0])
    pit, k = ea.randomized_pit(q0, qu, np.array([0.0, 0.5, 1.0, 0.5]))
    assert k.tolist() == [4, 4, 4, 0]
    np.testing.assert_allclose(pit[:3], [1 / 5, 2.5 / 5, 4 / 5])
    assert np.isnan(pit[3])
    pit, _ = ea.randomized_pit(np.array([np.nan, 0.5, 9.0]), qu[:3], np.full(3, 0.25))
    assert np.isnan(pit[0]) and pit[1] == pytest.approx(0.25 / 5) and pit[2] == pytest.approx(4.25 / 5)
    with pytest.raises(ValueError):
        ea.randomized_pit(q0, qu[:2], np.zeros(4))


def test_pit_uniform_on_iid_and_with_ties() -> None:
    """Exchangeable Q_0 and Q_u give a uniform PIT, also with heavy ties (only with the randomisation)."""
    rng = np.random.default_rng(20261109)
    n, k = 4000, 100
    pit, kk = ea.randomized_pit(rng.lognormal(size=n), rng.lognormal(size=(n, k)), rng.random(n))
    assert (kk == k).all()
    d = ea.ks_uniform(pit)
    assert d == pytest.approx(stats.kstest(pit, "uniform").statistic, abs=1e-12)
    assert d < 0.03 and abs(np.mean(pit > 0.9) - 0.1) < 0.015
    q0, qu = rng.integers(0, 4, size=n).astype(float), rng.integers(0, 4, size=(n, 20)).astype(float)
    pit_r, _ = ea.randomized_pit(q0, qu, rng.random(n))
    pit_c, _ = ea.randomized_pit(q0, qu, np.full(n, 0.5))
    logger.info("PIT KS: iid %.4f, ties randomised %.4f, ties without randomisation %.4f", d, ea.ks_uniform(pit_r),
                ea.ks_uniform(pit_c))
    assert ea.ks_uniform(pit_r) < 0.03 and abs(np.mean(pit_r > 0.9) - 0.1) < 0.015
    assert ea.ks_uniform(pit_c) > 0.05  # about twice the 1% KS critical value 1.63 / sqrt(4000) = 0.026


# ----------------------------------------------------------------------------- V, K and the permutation threshold


def _brute_vk(dense: np.ndarray, sparse: np.ndarray) -> tuple[float, float]:
    """V and K by evaluating both empirical CDFs at every pooled value."""
    grid = np.unique(np.concatenate([dense, sparse]))
    fd = np.array([np.mean(dense <= q) for q in grid])
    fs = np.array([np.mean(sparse <= q) for q in grid])
    return float(max(0.0, np.max(fs - fd))), float(np.max(np.abs(fs - fd)))


def test_ks_pair_by_hand_and_brute_force() -> None:
    """V is the one-sided excess of the sparser cell's CDF; ties are compared after the whole tie run."""
    v, k = ea.ks_pair(np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0]))
    assert v == 0.0 and k == pytest.approx(1 / 3)
    v, k = ea.ks_pair(np.array([2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0]))
    assert v == pytest.approx(1 / 3) and k == pytest.approx(1 / 3)
    v, k = ea.ks_pair(np.array([1.0, 1.0, 2.0]), np.array([1.0, 2.0, 2.0]))
    assert v == 0.0 and k == pytest.approx(1 / 3)
    v, k = ea.ks_pair(np.array([1.0, 2.0, 2.0]), np.array([1.0, 1.0, 2.0]))
    assert v == pytest.approx(1 / 3) and k == pytest.approx(1 / 3)
    v, k = ea.ks_pair(np.array([5.0, 5.0]), np.array([5.0, 5.0, 5.0]))
    assert v == 0.0 and k == 0.0
    rng = np.random.default_rng(3)
    for _ in range(200):
        a = rng.integers(0, 6, size=rng.integers(1, 15)).astype(float)
        b = rng.integers(0, 6, size=rng.integers(1, 15)).astype(float)
        assert ea.ks_pair(a, b) == pytest.approx(_brute_vk(a, b), abs=1e-12)
    with pytest.raises(ValueError):
        ea.ks_pair(np.zeros(0), np.ones(3))


def test_permutation_threshold_size_and_power() -> None:
    """Two cells from one distribution: V > V_95 and K > K_95 about 5% of the time; a violation is detected."""
    rng = np.random.default_rng(20261110)
    n_rep, n_a, n_b = 1000, 47, 61
    rej_v = rej_k = 0
    for r in range(n_rep):
        a, b = rng.normal(size=n_a), rng.normal(size=n_b)
        v, k = ea.ks_pair(a, b)
        vp, kp = ea.ks_permutation(a, b, ea.N_PERM, np.random.default_rng(r))
        assert vp.shape == kp.shape == (ea.N_PERM,) and np.all(vp >= 0.0) and np.all(kp >= vp - 1e-12)
        rej_v += bool(v > np.quantile(vp, ea.PERM_QUANTILE))
        rej_k += bool(k > np.quantile(kp, ea.PERM_QUANTILE))
    hits = 0
    for r in range(100):
        a, b = rng.normal(size=n_a), rng.normal(loc=-1.0, size=n_b)  # sparser cell needs less: violates M
        v, _k = ea.ks_pair(a, b)
        vp, _kp = ea.ks_permutation(a, b, ea.N_PERM, np.random.default_rng(10_000 + r))
        hits += bool(v > np.quantile(vp, ea.PERM_QUANTILE))
    logger.info("permutation rejection under H0: V %.3f, K %.3f; power of V at a shift of 1 sd %.2f",
                rej_v / n_rep, rej_k / n_rep, hits / 100)
    assert 0.03 <= rej_v / n_rep <= 0.075 and 0.03 <= rej_k / n_rep <= 0.075
    assert hits >= 95


def test_sensor_values_and_pair_stats() -> None:
    """Sensor values are per-sensor medians in sensor order (any input order); pair_stats is ks_pair plus the
    permutation quantiles, with V and its threshold NaN for an incomparable pair and no thresholds without rng."""
    q = np.array([5.0, 1.0, 3.0, 2.0, 9.0, 4.0, 7.0])
    s = np.array([7, 2, 2, 7, 4, 2, 7])
    vals, sens = ea.sensor_values(q, s)
    assert sens.tolist() == [2, 4, 7]
    np.testing.assert_allclose(vals, [3.0, 9.0, 5.0])  # {1, 3, 4}, {9}, {2, 5, 7}
    vals, sens = ea.sensor_values(np.array([4.0, 1.0, 2.0, 8.0]), np.array([1, 1, 1, 1]))
    assert sens.tolist() == [1] and vals.tolist() == [3.0]  # even count: mean of 2 and 4
    rng = np.random.default_rng(5)
    for _ in range(50):
        n = int(rng.integers(1, 40))
        q, s = rng.lognormal(size=n), rng.integers(0, 6, n)
        vals, sens = ea.sensor_values(q, s)
        assert sens.tolist() == sorted(set(s.tolist()))
        np.testing.assert_allclose(vals, [np.median(q[s == j]) for j in sens], rtol=1e-15, atol=0.0)
    e_vals, e_sens = ea.sensor_values(np.zeros(0), np.zeros(0, dtype=int))
    assert e_vals.size == 0 and e_sens.size == 0
    with pytest.raises(ValueError):
        ea.sensor_values(np.array([1.0, np.nan]), np.array([0, 1]))
    with pytest.raises(ValueError):
        ea.sensor_values(np.array([1.0, 2.0]), np.array([0]))
    a, b = rng.normal(size=20), rng.normal(size=25)
    v, k, v95, k95 = ea.pair_stats(a, b, True, np.random.default_rng(9))
    vp, kp = ea.ks_permutation(a, b, ea.N_PERM, np.random.default_rng(9))
    assert (v, k) == ea.ks_pair(a, b)
    assert v95 == np.quantile(vp, ea.PERM_QUANTILE) and k95 == np.quantile(kp, ea.PERM_QUANTILE)
    v, k, v95, k95 = ea.pair_stats(a, b, False, np.random.default_rng(9))
    assert np.isnan(v) and np.isnan(v95) and k == ea.ks_pair(a, b)[1] and np.isfinite(k95)
    v, k, v95, k95 = ea.pair_stats(a, b, True, None)
    assert np.isfinite(v) and np.isnan(v95) and np.isnan(k95)


def test_sensor_level_permutation_size_under_sensor_correlation() -> None:
    """Every sensor's units (3-6 masks) in a cell share one identical Q, two cells from one distribution: the
    unit-level permutation test rejects far more often than 5%, the sensor-level one about 5%."""
    rng = np.random.default_rng(20261112)
    n_rep, s_a, s_b = 400, 17, 23
    rej_unit = rej_sens = 0
    for r in range(n_rep):
        ka, kb = rng.integers(3, 7, s_a), rng.integers(3, 7, s_b)
        qa, qb = rng.lognormal(size=s_a), rng.lognormal(size=s_b)
        xa, xb = np.repeat(qa, ka), np.repeat(qb, kb)
        sa, sb = np.repeat(np.arange(s_a), ka), np.repeat(np.arange(s_a, s_a + s_b), kb)
        pa, pb = rng.permutation(xa.size), rng.permutation(xb.size)  # unit order is irrelevant
        xa, sa, xb, sb = xa[pa], sa[pa], xb[pb], sb[pb]
        va, ida = ea.sensor_values(xa, sa)
        vb, idb = ea.sensor_values(xb, sb)
        assert np.array_equal(va, qa) and np.array_equal(vb, qb)
        assert np.array_equal(ida, np.arange(s_a)) and np.array_equal(idb, np.arange(s_a, s_a + s_b))
        v, _k, v95, _k95 = ea.pair_stats(xa, xb, True, np.random.default_rng(r))
        rej_unit += bool(v > v95)
        v, _k, v95, _k95 = ea.pair_stats(va, vb, True, np.random.default_rng(10**6 + r))
        rej_sens += bool(v > v95)
    logger.info("H0 with identical Q within a sensor (%d + %d sensors, 3-6 units each): rejection of V > V95 at the "
                "unit level %.3f, at the sensor level %.3f (%d repetitions)", s_a, s_b, rej_unit / n_rep,
                rej_sens / n_rep, n_rep)
    assert rej_unit / n_rep > 0.25
    assert 0.02 <= rej_sens / n_rep <= 0.085


# ----------------------------------------------------------------------------- bins and order


def test_tertile_bins_and_merging() -> None:
    """Values on a boundary go to the lower bin; coinciding boundaries and empty bins are merged."""
    lab, edges = ea.tertile_bins(np.arange(9.0))
    assert lab.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    np.testing.assert_allclose(edges, [8 / 3, 16 / 3])
    lab, edges = ea.tertile_bins(np.array([0.0, 0, 0, 0, 1, 1, 1, 1, 2]))  # tied boundaries 0 and 1
    assert lab.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2] and edges.tolist() == [0.0, 1.0]
    lab, edges = ea.tertile_bins(np.r_[np.zeros(70), np.ones(30)])  # both tertiles 0 (n_r style)
    assert lab.tolist() == [0] * 70 + [1] * 30 and edges.tolist() == [0.0]
    lab, edges = ea.tertile_bins(-np.r_[np.zeros(20), np.ones(60), np.full(20, 2.0)])  # -n_r, tertiles both -1
    assert np.bincount(lab).tolist() == [80, 20] and edges.tolist() == [-1.0]
    assert lab[:20].tolist() == [1] * 20  # n_r = 0 is the sparse bin
    lab, edges = ea.tertile_bins(np.full(10, 5.0))
    assert lab.tolist() == [0] * 10 and edges.size == 0
    lab, edges = ea.tertile_bins(np.array([0.0, 1.0, 1.0, 4.0, 9.0]))  # edges 1 and 3, nothing in (1, 3]
    assert lab.tolist() == [0, 0, 0, 1, 1]
    np.testing.assert_allclose(edges, [3.0])
    lab3, _ = ea.cell_bins(np.column_stack([np.arange(9.0), -np.arange(9.0), np.zeros(9)]))
    assert lab3[:, 0].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2] and lab3[:, 1].tolist() == [2, 2, 2, 1, 1, 1, 0, 0, 0]
    assert (lab3[:, 2] == 0).all()
    with pytest.raises(ValueError):
        ea.tertile_bins(np.array([1.0, np.nan]))


def test_cell_order() -> None:
    """c precedes c' if c' is in no lower bin anywhere and in a higher bin somewhere."""
    assert ea.cell_precedes(np.array([0, 0, 0]), np.array([0, 0, 1]))
    assert ea.cell_precedes(np.array([0, 1, 0]), np.array([2, 1, 2]))
    assert not ea.cell_precedes(np.array([0, 0, 1]), np.array([0, 0, 0]))
    assert not ea.cell_precedes(np.array([1, 0, 0]), np.array([0, 1, 0]))
    assert not ea.cell_precedes(np.array([0, 1, 0]), np.array([1, 0, 0]))
    assert not ea.cell_precedes(np.array([1, 1, 1]), np.array([1, 1, 1]))


def test_half_columns_fixed() -> None:
    """The half is a fixed, seeded subset of 500 of the 1,000 calibration times."""
    a = ea.half_columns(1000, ("aqi36", "random", 0))
    assert a.size == 500 and np.unique(a).size == 500 and np.all(np.diff(a) > 0) and a.max() < 1000
    assert np.array_equal(a, ea.half_columns(1000, ("aqi36", "random", 0)))
    assert not np.array_equal(a, ea.half_columns(1000, ("aqi36", "random", 1)))


def test_q0_half_columns_fixed() -> None:
    """The noise-aligned Q_0 uses a fixed, seeded subset of exactly 1,000 of the 2,000 test times (positions)."""
    parts = ("aqi36", "random", 0)
    a = ea.q0_half_columns(2000, parts)
    assert a.size == ea.N_Q0_HALF == 1000 and np.unique(a).size == 1000 and np.all(np.diff(a) > 0)
    assert a.min() >= 0 and a.max() < 2000
    assert np.array_equal(a, ea.q0_half_columns(2000, parts))
    for other in (("aqi36", "random", 1), ("aqi36", "cluster", 0), ("aqi437", "random", 0)):
        assert not np.array_equal(a, ea.q0_half_columns(2000, other))
    assert not np.array_equal(a, ea.half_columns(2000, parts))  # its own seed label, not e7-assump-half
    with pytest.raises(ValueError):
        ea.q0_half_columns(999, parts)


# ----------------------------------------------------------------------------- tables on a synthetic deployment


def _fake_prepared(key: tuple[str, str, int], seed: int, n_u: int = 900, n_t: int = 150) -> ea.Prepared:
    """A deployment with i.i.d. needed half-widths (targets and units exchangeable) and random geometry."""
    rng = np.random.default_rng(seed)
    ld1 = rng.uniform(0.0, 3.0, n_u)
    phi_u = np.column_stack([ld1, ld1 + rng.uniform(0.5, 1.5, n_u), rng.integers(0, 6, n_u).astype(float)])
    z_u = eo.Standardizer.fit(phi_u).transform(phi_u)
    q_units: dict[tuple[str, str], np.ndarray] = {}
    q_targets: dict[tuple[str, str], np.ndarray] = {}
    q_half: dict[str, np.ndarray] = {}
    for b in ea.BASES:
        u0, t0 = rng.lognormal(size=n_u), rng.lognormal(size=n_t)
        u0[:5] = np.nan  # units without a valid residual
        t0[0] = np.nan  # a target without a valid test pair
        for a in ea.ALPHAS:
            q_units[(b, ea.alpha_tag(a))] = u0 * (1.6 - 4.0 * a)
            q_targets[(b, ea.alpha_tag(a))] = t0 * (1.6 - 4.0 * a)
        q_half[b] = u0 * rng.uniform(0.9, 1.1, n_u)
    m = rng.integers(20, 51, n_t)
    pac_idx = np.full((n_t, 50), -1)
    pac_dist = np.full((n_t, 50), np.nan)
    for v in range(n_t):
        pac_idx[v, : m[v]] = rng.choice(n_u, m[v], replace=False)
        pac_dist[v, : m[v]] = np.sort(rng.uniform(0.0, 2.0, m[v]))
    n_dom = rng.integers(0, 30, n_t)
    n_pairs = np.full(n_t, 2000)
    n_pairs[0] = 0
    # drawn in the order of the original constructor call, so the v0 fields are unchanged
    phi_t = np.column_stack([rng.uniform(0, 3, n_t), rng.uniform(1, 4, n_t), rng.integers(0, 6, n_t)])
    unit_sensor = rng.integers(0, 60, n_u)
    m_idx = np.stack([rng.choice(n_u, 100, replace=False) for _ in range(n_t)])
    m_dist = np.sort(rng.uniform(0.0, 1.0, (n_t, 100)), axis=1)
    d1_plus = rng.uniform(0.0, 1.0, n_t)
    # v1 fields from a separate generator: noise-aligned Q_0 and the dominating units of the random geometry
    rng1 = np.random.default_rng([seed, 1])
    q_targets_half = {}
    for b in ea.BASES:
        f = rng1.uniform(0.8, 1.25, n_t)
        for a in ea.ALPHAS:
            q_targets_half[(b, ea.alpha_tag(a))] = q_targets[(b, ea.alpha_tag(a))] * f
    n_pairs_half = np.full(n_t, 1000)
    n_pairs_half[0] = 0
    z_t = eo.Standardizer.fit(phi_u).transform(phi_t)
    dom_idx, m_dom = ea.dominance_units(phi_t, phi_u, z_t, z_u, unit_sensor)
    return ea.Prepared(
        key=key, unobs=np.arange(n_t) + 1000, obs=np.arange(60), n_cal=1000, n_test=2000, phi_t=phi_t,
        phi_u=phi_u, z_u=z_u, unit_sensor=unit_sensor, m_idx=m_idx, m_dist=m_dist, pac_idx=pac_idx,
        pac_dist=pac_dist, m=m, n_dom=n_dom, flag=n_dom < CFG.m_min, dom_idx=dom_idx, m_dom=m_dom, d1_plus=d1_plus,
        need=np.arange(n_u), q_units=q_units, q_half=q_half, q_targets=q_targets, q_targets_half=q_targets_half,
        n_pairs=n_pairs, n_pairs_half=n_pairs_half, seconds={},
    )


def test_target_rows_synthetic() -> None:
    """One row per target x base x alpha; PIT, h and the Ours-PAC half-width agree with direct computations."""
    prep = _fake_prepared(("aqi36", "random", 0), seed=1)
    tab = ea.target_rows(prep, CFG)
    nt = prep.unobs.size
    assert len(tab) == nt * len(ea.BASES) * len(ea.ALPHAS)
    assert not tab.duplicated(["deploy", "sensor", "base", "alpha"]).any()
    t = tab[(tab["base"] == "krg") & np.isclose(tab["alpha"], 0.10)].reset_index(drop=True)
    qu = prep.q_units[("krg", "0.10")]
    assert np.isnan(t.loc[0, "pit_m"]) and not bool(t.loc[0, "pac_fail"])
    v = 7
    q_hat = eo.ours_pac(qu[prep.pac_idx[v, : prep.m[v]]], 0.0, CFG.delta)
    assert t.loc[v, "q_pac"] == pytest.approx(q_hat)
    assert bool(t.loc[v, "pac_fail"]) == (prep.q_targets[("krg", "0.10")][v] > q_hat)
    assert t.loc[v, "h_m"] == prep.m_dist[v, 99]
    assert t.loc[v, "h_pac_max"] == pytest.approx(np.nanmax(prep.pac_dist[v]))
    assert t.loc[v, "k_pac"] == np.isfinite(qu[prep.pac_idx[v, : prep.m[v]]]).sum()
    u = t["pit_m"].to_numpy()
    assert np.all((u[1:] > 0.0) & (u[1:] < 1.0))
    assert np.array_equal(ea.target_rows(prep, CFG)["pit_m"].to_numpy(), tab["pit_m"].to_numpy(), equal_nan=True)


def test_deployment_cells_synthetic() -> None:
    """Cells partition the valid units; pairs are all pairs of used cells, comparable ones stored (denser, sparser);
    V and K equal a recomputation; permutation thresholds only at alpha = 0.10; one IQR row per used cell."""
    prep = _fake_prepared(("aqi36", "cluster", 3), seed=2)
    cells, pairs, iqr = ea.deployment_cells(prep.key, prep.phi_u, prep.z_u, prep.unit_sensor, prep.q_units,
                                            prep.q_half)
    labels, _edges = ea.cell_bins(prep.phi_u * np.array([1.0, 1.0, -1.0]))
    cell = labels[:, 0] * 9 + labels[:, 1] * 3 + labels[:, 2]
    for base in ea.BASES:
        for alpha in ea.ALPHAS:
            q = prep.q_units[(base, ea.alpha_tag(alpha))]
            c = cells[(cells["base"] == base) & np.isclose(cells["alpha"], alpha)]
            assert c["n_units"].sum() == np.isfinite(q).sum() and not c["cell"].duplicated().any()
            used = c.loc[c["used"], "cell"].tolist()
            assert (c.loc[c["used"], "n_units"] >= ea.MIN_CELL_UNITS).all()
            p = pairs[(pairs["base"] == base) & np.isclose(pairs["alpha"], alpha)]
            assert len(p) == math.comb(len(used), 2)
            for r in p.itertuples():
                ba = np.array([r.cell_a // 9, (r.cell_a // 3) % 3, r.cell_a % 3])
                bb = np.array([r.cell_b // 9, (r.cell_b // 3) % 3, r.cell_b % 3])
                assert r.comparable == ea.cell_precedes(ba, bb)
                assert not ea.cell_precedes(bb, ba)
                xa = q[(cell == r.cell_a) & np.isfinite(q)]
                xb = q[(cell == r.cell_b) & np.isfinite(q)]
                v, k = ea.ks_pair(xa, xb)
                assert r.K == pytest.approx(k) and (r.V == pytest.approx(v) if r.comparable else np.isnan(r.V))
                main = math.isclose(alpha, ea.ALPHA_MAIN)
                assert np.isfinite(r.K_perm95) == main
                assert np.isfinite(r.V_perm95) == (main and r.comparable)
        q_used = cells[(cells["base"] == base) & np.isclose(cells["alpha"], ea.ALPHA_MAIN) & cells["used"]]
        i = iqr[iqr["base"] == base]
        assert sorted(i["cell"]) == sorted(q_used["cell"])
        np.testing.assert_allclose(i["ratio"], i["iqr_full"] / i["iqr_half"])
    assert pairs["comparable"].any() and (~pairs["comparable"]).any()
    again = ea.deployment_cells(prep.key, prep.phi_u, prep.z_u, prep.unit_sensor, prep.q_units, prep.q_half)[1]
    pd.testing.assert_frame_equal(pairs, again)


def test_deployment_cells_sensor_level_synthetic() -> None:
    """Q2/Q3 cells need >= 30 valid units and >= 8 distinct sensors (a large cell with 3 sensors drops out of the
    pairs but stays in Q4); the sens_* columns equal a recomputation from the per-sensor medians, with the
    documented seed of the sensor-level permutations at alpha = 0.10 only."""
    prep = _fake_prepared(("aqi36", "random", 5), seed=4)
    labels, _edges = ea.cell_bins(prep.phi_u * np.array([1.0, 1.0, -1.0]))
    cell = labels[:, 0] * 9 + labels[:, 1] * 3 + labels[:, 2]
    big = int(np.bincount(cell).argmax())
    sensor = prep.unit_sensor.copy()
    sensor[cell == big] %= 3  # the largest cell keeps its units but has only 3 sensors
    cells, pairs, iqr = ea.deployment_cells(prep.key, prep.phi_u, prep.z_u, sensor, prep.q_units, prep.q_half)
    n_checked = 0
    for base in ea.BASES:
        for alpha in ea.ALPHAS:
            q = prep.q_units[(base, ea.alpha_tag(alpha))]
            fin = np.isfinite(q)
            c = cells[(cells["base"] == base) & np.isclose(cells["alpha"], alpha)].set_index("cell")
            for cid, row in c.iterrows():
                assert row["n_sensors"] == np.unique(sensor[(cell == cid) & fin]).size
            ok = (c["n_units"] >= ea.MIN_CELL_UNITS) & (c["n_sensors"] >= ea.MIN_CELL_SENSORS)
            assert (c["used"] == ok).all()
            assert c.loc[big, "n_units"] >= ea.MIN_CELL_UNITS and c.loc[big, "n_sensors"] <= 3
            assert not c.loc[big, "used"]
            p = pairs[(pairs["base"] == base) & np.isclose(pairs["alpha"], alpha)]
            assert len(p) == math.comb(int(ok.sum()), 2) and big not in set(p["cell_a"]) | set(p["cell_b"])
            main = math.isclose(alpha, ea.ALPHA_MAIN)
            for r in p.itertuples():
                ma, mb = (cell == r.cell_a) & fin, (cell == r.cell_b) & fin
                sa, sb = ea.sensor_values(q[ma], sensor[ma])[0], ea.sensor_values(q[mb], sensor[mb])[0]
                assert r.sens_n_a == sa.size == c.loc[r.cell_a, "n_sensors"] and r.sens_n_b == sb.size
                assert r.n_a == ma.sum() and r.n_b == mb.sum()
                v, k = ea.ks_pair(sa, sb)
                assert r.sens_K == pytest.approx(k)
                assert r.sens_V == pytest.approx(v) if r.comparable else np.isnan(r.sens_V)
                assert np.isfinite(r.sens_K_perm95) == main
                assert np.isfinite(r.sens_V_perm95) == (main and r.comparable)
                if main and n_checked < 40:
                    rng = np.random.default_rng(stable_seed("e7-assump-perm-sensor", *prep.key, base, r.cell_a,
                                                            r.cell_b))
                    vp, kp = ea.ks_permutation(sa, sb, ea.N_PERM, rng)
                    assert r.sens_K_perm95 == pytest.approx(np.quantile(kp, ea.PERM_QUANTILE))
                    if r.comparable:
                        assert r.sens_V_perm95 == pytest.approx(np.quantile(vp, ea.PERM_QUANTILE))
                    n_checked += 1
        assert big in set(iqr.loc[iqr["base"] == base, "cell"])  # Q4 keeps the v0 condition
    assert n_checked == 40


def test_outputs_and_report_synthetic(tmp_path: Path) -> None:
    """write_outputs -> load_runs (a deployment found twice keeps the first) -> write_report with the Q1 numbers."""
    runs = []
    for r, deploys in enumerate(((0, 1), (1, 2))):
        d = tmp_path / f"run{r}"
        d.mkdir()
        frames: dict[str, list[pd.DataFrame]] = {name: [] for name in ea.TABLES}
        for i in deploys:
            prep = _fake_prepared(("aqi36", "random", i), seed=10 * r + i)
            frames["targets"].append(ea.target_rows(prep, CFG))
            cells, pairs, iqr = ea.deployment_cells(prep.key, prep.phi_u, prep.z_u, prep.unit_sensor,
                                                    prep.q_units, prep.q_half)
            frames["cells"].append(cells)
            frames["pairs"].append(pairs)
            frames["iqr"].append(iqr)
        ea.write_outputs(d, frames, [])
        runs.append(d)
    tabs = ea.load_runs(runs)
    t = tabs["targets"]
    assert sorted(t["deploy"].unique()) == [0, 1, 2]
    first = pd.read_csv(runs[0] / "targets.csv")
    pd.testing.assert_frame_equal(t[t["deploy"] == 1].reset_index(drop=True),
                                  first[first["deploy"] == 1].reset_index(drop=True))
    text = ea.write_report(runs, tmp_path / "out" / "report.md")
    assert (tmp_path / "out" / "report.md").read_text() == text
    for head in ("## Q1", "### Q1.4", "## Q2", "## Q3", "## Q4"):
        assert head in text
    g = t[(t["base"] == "krg") & np.isclose(t["alpha"], 0.10) & np.isfinite(t["q0"])]
    p = float(np.mean(g["pit_m"] > 0.9))
    assert f"| aqi36 | random | krg | 3 | {len(g)} | {p:.3f} |" in text
    logger.info("synthetic report: Pr(U>0.9) M = %.3f over %d targets", p, len(g))


def _brute_dominance(phi_t: np.ndarray, phi_u: np.ndarray, z_t: np.ndarray, z_u: np.ndarray, sensor: np.ndarray,
                     v: int) -> tuple[list[int], int]:
    """Nearest dominating unit of every sensor of target v by a direct loop, and the n_dom of uk_e7."""
    sign = np.array([1.0, 1.0, -1.0])
    dom = np.flatnonzero(np.all(phi_u * sign >= phi_t[v] * sign, axis=1))
    d = cdist(z_t[v : v + 1], z_u)[0]
    best: dict[int, int] = {}
    for u in dom:  # pool order: the first of equally near units wins
        s = int(sensor[u])
        if s not in best or d[u] < d[best[s]]:
            best[s] = int(u)
    n_dom = int(drv.dominance_count(phi_t[v : v + 1], phi_u, sensor)[0])
    return sorted(best.values(), key=lambda u: (d[u], u)), n_dom


def _monotone_prepared(seed: int, slope: float, n_u: int = 3000, n_t: int = 1000, n_sensors: int = 120) -> ea.Prepared:
    """A deployment whose needed half-widths grow with sparsity: Q = exp(slope * s) * R with s = log d1 + log d5 -
    0.5 n_r (larger in every sparse-order component), R i.i.d. lognormal; targets and units drawn alike. slope > 0:
    M holds (a dominating unit's Q is stochastically larger than Q_0); 0: exchangeable; < 0: M violated."""
    base = _fake_prepared(("aqi36", "random", 90), seed=seed, n_u=n_u, n_t=n_t)
    rng = np.random.default_rng([seed, 2])

    def draw(n: int) -> np.ndarray:
        ld1 = rng.uniform(0.0, 3.0, n)
        return np.column_stack([ld1, ld1 + rng.uniform(0.5, 1.5, n), rng.integers(0, 6, n).astype(float)])

    phi_u, phi_t = draw(n_u), draw(n_t)
    st = eo.Standardizer.fit(phi_u)
    z_u, z_t = st.transform(phi_u), st.transform(phi_t)
    sensor = rng.integers(0, n_sensors, n_u)
    dom_idx, m_dom = ea.dominance_units(phi_t, phi_u, z_t, z_u, sensor)
    sev_u = phi_u[:, 0] + phi_u[:, 1] - 0.5 * phi_u[:, 2]
    sev_t = phi_t[:, 0] + phi_t[:, 1] - 0.5 * phi_t[:, 2]
    q_units, q_targets, q_targets_half = {}, {}, {}
    for b in ea.BASES:
        qu = np.exp(slope * sev_u) * rng.lognormal(size=n_u)
        qu[:10] = np.nan  # units without a valid residual stay selectable, their Q is dropped (k_dom <= m_dom)
        q0 = np.exp(slope * sev_t) * rng.lognormal(size=n_t)
        q0h = np.exp(slope * sev_t) * rng.lognormal(size=n_t)
        for a in ea.ALPHAS:
            q_units[(b, ea.alpha_tag(a))], q_targets[(b, ea.alpha_tag(a))] = qu, q0
            q_targets_half[(b, ea.alpha_tag(a))] = q0h
    return dataclasses.replace(base, phi_t=phi_t, phi_u=phi_u, z_u=z_u, unit_sensor=sensor, dom_idx=dom_idx,
                               m_dom=m_dom, n_dom=m_dom, flag=m_dom < CFG.m_min, q_units=q_units, q_targets=q_targets,
                               q_targets_half=q_targets_half)


def test_dominance_pit_under_monotonicity_synthetic() -> None:
    """Q2' on synthetic deployments: the kept units are the nearest dominating unit of every sensor (m_dom = n_dom);
    exchangeable Q gives the exact rank rate and a uniform U_dom; under M the dom_fail rate is at most delta plus
    sampling tolerance; a violation of M is detected."""
    rates = {}
    for slope in (0.0, 0.3, -0.5):
        prep = _monotone_prepared(seed=11, slope=slope)
        if slope == 0.0:
            z_t = eo.Standardizer.fit(prep.phi_u).transform(prep.phi_t)
            for v in range(0, prep.unobs.size, 97):
                want, n_dom = _brute_dominance(prep.phi_t, prep.phi_u, z_t, prep.z_u, prep.unit_sensor, v)
                got = prep.dom_idx[v][prep.dom_idx[v] >= 0].tolist()
                assert got == want and prep.m_dom[v] == len(want) == n_dom
            assert np.array_equal(prep.m_dom, drv.dominance_count(prep.phi_t, prep.phi_u, prep.unit_sensor))
        tab = ea.target_rows(prep, CFG)
        t = tab[(tab["base"] == "krg") & np.isclose(tab["alpha"], 0.10)].reset_index(drop=True)
        assert (t["m_dom"] == prep.m_dom).all() and (t["k_dom"] <= t["m_dom"]).all() and (t["k_dom"] < t["m_dom"]).any()
        assert np.isinf(t.loc[t["k_dom"] < ea.M_DOM_MIN, "q_dom"]).all()
        assert not t.loc[t["k_dom"] < ea.M_DOM_MIN, "dom_fail"].any()
        assert t.loc[t["k_dom"] == 0, "pit_dom"].isna().all()
        qu = prep.q_units[("krg", "0.10")]
        for v in range(0, len(t), 101):  # q_dom is the Ours-PAC rank statistic of the kept units
            sel = prep.dom_idx[v][prep.dom_idx[v] >= 0]
            assert t.loc[v, "q_dom"] == eo.ours_pac(qu[sel], 0.0, 0.1)
        d = t[t["m_dom"] >= ea.M_DOM_MIN]
        n = len(d)
        rate, tail = float(d["dom_fail"].mean()), float(np.mean(d["pit_dom"] > 0.9))
        k = d["k_dom"].to_numpy()
        exact = float(np.mean([(kk + 1 - eo.pac_rank(int(kk), 0.1)) / (kk + 1) for kk in k]))
        tol = 3.0 * math.sqrt(0.1 * 0.9 / n)
        rates[slope] = rate
        logger.info("slope %+.1f: %d targets with m_dom >= 9 (median m_dom %.0f), dom_fail %.3f (exchangeable rank "
                    "rate %.3f), Pr(U_dom > 0.9) %.3f", slope, n, float(np.median(d["m_dom"])), rate, exact, tail)
        assert n >= 500
        if slope == 0.0:
            assert abs(rate - exact) <= tol and abs(tail - 0.1) <= tol and exact <= 0.1
        elif slope > 0:
            assert rate <= 0.1 + tol
        else:
            assert rate > 0.1 + tol
    assert rates[0.3] < rates[0.0] < rates[-0.5]


def test_report_v1_synthetic(tmp_path: Path) -> None:
    """The report's noise-aligned Q1 table, sensor-level Q2 table, unit-level control and Q2' rows carry the numbers
    of the tables."""
    frames: dict[str, list[pd.DataFrame]] = {name: [] for name in ea.TABLES}
    for i in (0, 1):
        prep = _fake_prepared(("aqi36", "random", i), seed=30 + i)
        frames["targets"].append(ea.target_rows(prep, CFG))
        cells, pairs, iqr = ea.deployment_cells(prep.key, prep.phi_u, prep.z_u, prep.unit_sensor, prep.q_units,
                                                prep.q_half)
        frames["cells"].append(cells)
        frames["pairs"].append(pairs)
        frames["iqr"].append(iqr)
    ea.write_outputs(tmp_path, frames, [])
    text = ea.write_report([tmp_path], tmp_path / "report.md")
    for head in ("### Q1.1 α = 0.10, aligned version (for the reading)", "### Q1.2 α = 0.10, original version", "### Q2.1 α = 0.10, sensor level (for the reading)",
                 "### Q2.2 α = 0.10, unit level (contrast", "## Q2′", "### Q2′.1", "### Q2′.2", "## Q3", "## Q4"):
        assert head in text
    tabs = ea.load_runs([tmp_path])  # the report reads the CSVs
    t = tabs["targets"]
    k = t[(t["base"] == "krg") & np.isclose(t["alpha"], 0.10)]
    g = k[np.isfinite(k["q0_half"])]
    p_half = float(np.mean(g["pit_m_half"] > 0.9))
    assert f"| aqi36 | random | krg | 2 | {len(g)} | {p_half:.3f} |" in text
    d = k[np.isfinite(k["q0"]) & (k["m_dom"] >= ea.M_DOM_MIN)]
    r_dom, r_pac = float(d["dom_fail"].mean()), float(d["pac_fail"].mean())
    q21 = text[text.index("### Q2′.1"):text.index("### Q2′.2")]  # judged table: Q_0 noise-aligned (authors)
    q22 = text[text.index("### Q2′.2"):text.index("### Q2′.3")]  # check table: Q_0 on all test times
    assert (f"| aqi36 | random | krg | 2 | {len(d)} | {float(np.median(d['m_dom'])):.0f} | {r_dom:.3f} | "
            f"{float(np.mean(d['pit_dom'] > 0.9)):.3f} | {r_pac:.3f} | {r_dom - r_pac:.3f} |") in q22
    dh = k[np.isfinite(k["q0_half"]) & (k["m_dom"] >= ea.M_DOM_MIN)]
    r_dom_h, r_pac_h = float(dh["dom_fail_half"].mean()), float(dh["pac_fail_half"].mean())
    qd, qp = dh["q_dom"].to_numpy(dtype=float), dh["q_pac"].to_numpy(dtype=float)
    okw = np.isfinite(qd) & np.isfinite(qp) & (qp > 0)
    ratio = float(np.median(qd[okw] / qp[okw])) if okw.any() else float("nan")
    assert (f"| aqi36 | random | krg | 2 | {len(dh)} | {float(np.median(dh['m_dom'])):.0f} | {r_dom_h:.3f} | "
            f"{float(np.mean(dh['pit_dom_half'] > 0.9)):.3f} | {r_pac_h:.3f} | {r_dom_h - r_pac_h:.3f} | "
            f"{ea._md(ratio, 2)} |") in q21
    p = tabs["pairs"]
    c = p[(p["base"] == "krg") & np.isclose(p["alpha"], 0.10) & p["comparable"].astype(bool)]
    for pre in ("sens_", ""):
        v, v95 = c[f"{pre}V"].to_numpy(), c[f"{pre}V_perm95"].to_numpy()
        share, excess = float(np.mean(v > v95)), float(np.max(np.maximum(v - v95, 0.0)))
        assert (f"| {len(c)} | {share:.3f} | {float(v.max()):.3f} | {excess:.3f} | {float(np.median(v95)):.3f} |"
                in text)
    logger.info("synthetic v1 report: Pr(U>0.9) M aligned %.3f, dom_fail %.3f vs PAC %.3f over %d targets", p_half,
                r_dom, r_pac, len(d))


# ----------------------------------------------------------------------------- AQI-36: identity with E7 (slow)


@pytest.fixture(scope="module")
def aqi36() -> Dataset:
    """The AQI-36 dataset."""
    return ec.load(DATA_DIR, "aqi36", CFG)


@pytest.fixture(scope="module")
def prep36(aqi36: Dataset) -> ea.Prepared:
    """AQI-36, random hold-out, deployment 0, rebuilt as E7, with the debug arrays."""
    return ea.prepare_deployment(aqi36, "random", 0, CFG, keep_arrays=True)


def _coverage(err: np.ndarray, keep: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Location coverage of half-widths q as uk_e7.evaluate computes it."""
    covered = keep & (np.where(keep, err, 0.0) <= np.asarray(q, dtype=np.float64)[None, :])
    return covered.sum(axis=0) / keep.sum(axis=0)


@needs_data
def test_identity_with_e7_smoke_aqi36_random0(prep36: ea.Prepared) -> None:
    """pac_fail equals E7's Ours-PAC location coverage < 0.9 target by target (KRG and LR); n_dom, flag, m, D_k,
    D_1+ and the Ours-PAC and Ours-M (k_u = 100) coverages equal the smoke run's sites.csv."""
    sites = pd.read_csv(SMOKE_SITES)
    s = sites[(sites["dataset"] == "aqi36") & (sites["scheme"] == "random") & (sites["deploy"] == 0)]
    s = s.set_index("sensor")
    tab = ea.target_rows(prep36, CFG)
    dbg = prep36.debug
    assert dbg is not None
    row_of = np.full(prep36.phi_u.shape[0], -1, dtype=int)
    row_of[prep36.need] = np.arange(prep36.need.size)
    agree = {}
    for base in ea.BASES:
        t = tab[(tab["base"] == base) & np.isclose(tab["alpha"], 0.10)].set_index("sensor")
        assert t.index.tolist() == s.index.tolist()
        want = (s[f"cov__{base}__ours_pac__abs"] < 0.9).to_numpy()
        got = t["pac_fail"].to_numpy(dtype=bool)
        agree[base] = int((got == want).sum())
        assert np.array_equal(got, want), base
        np.testing.assert_allclose(_coverage(dbg.abs_err[base], dbg.keep, t["q_pac"].to_numpy()),
                                   s[f"cov__{base}__ours_pac__abs"], rtol=1e-5, atol=0.0)
        q_m = eo.ours_m_batch(np.sort(dbg.unit_res.scores(base, "abs"), axis=1), row_of[prep36.m_idx], 0.10)
        np.testing.assert_allclose(_coverage(dbg.abs_err[base], dbg.keep, q_m), s[f"cov__{base}__ours_m__abs"],
                                   rtol=1e-5, atol=0.0)
        assert (t["n_dom"].to_numpy() == s["n_dom"].to_numpy()).all()
        assert (t["flag"].to_numpy(dtype=bool) == s["flag"].to_numpy(dtype=bool)).all()
        assert (t["m"].to_numpy() == s["m"].to_numpy()).all()
        assert (t["n_pairs"].to_numpy() == s["n_pairs"].to_numpy()).all()
        np.testing.assert_allclose(t["h_m"], s["Dk"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(t["d1_plus"], s["D1_plus"], rtol=1e-5, atol=1e-6)
        assert ((t["pit_m"] > 0.0) & (t["pit_m"] < 1.0)).all()
    logger.info("AQI-36 random #0: pac_fail agrees with E7 on %s of %d targets; failures KRG %d, LR %d",
                agree, len(s), int((s["cov__krg__ours_pac__abs"] < 0.9).sum()),
                int((s["cov__lr__ours_pac__abs"] < 0.9).sum()))


@needs_data
def test_other_units_independent_of_batch(aqi36: Dataset, prep36: ea.Prepared) -> None:
    """Q_u of units inside and outside E7's set, recomputed in one mixed call, equal the stored values exactly."""
    unobs, obs, _f, _k = ec.deployment(aqi36, "random", 0, CFG)
    ts_train, ts_cal, _v, _t = ec.times(aqi36, obs, "random", 0, CFG)
    parts = (aqi36.name, "random", 0)
    beta = ec.train_lr(aqi36, obs, ts_train, CFG, parts)
    cov = ec.fit_semivariogram(ec.empirical_variogram(aqi36, obs, ts_train, CFG, "local"), aqi36.name)
    eps = ec.sigma_floor(aqi36, obs, ts_train, CFG)
    masks = ec.gamma_masks(aqi36, obs, CFG, parts)
    rest = np.setdiff1d(np.arange(prep36.phi_u.shape[0]), prep36.need)
    assert rest.size > 0 and np.array_equal(unobs, prep36.unobs)
    ids = np.sort(np.r_[prep36.need[::97][:5], rest[::53][:5]])
    ur = ec.unit_residuals(aqi36, obs, masks, ids, ts_cal, CFG, beta, cov, eps=eps)
    half = ea.half_columns(ts_cal.size, parts)
    for base in ea.BASES:
        res = ur.scores(base, "abs")
        for alpha in ea.ALPHAS:
            want = np.asarray(eo.needed_halfwidth(res, alpha), dtype=np.float64)
            assert np.array_equal(prep36.q_units[(base, ea.alpha_tag(alpha))][ids], want, equal_nan=True)
        half_q = np.asarray(eo.needed_halfwidth(res[:, half], 0.10), dtype=np.float64)
        assert np.array_equal(prep36.q_half[base][ids], half_q, equal_nan=True)


@needs_data
def test_cells_on_aqi36(prep36: ea.Prepared) -> None:
    """The real deployment gives used cells, comparable pairs with V in [0, 1] and thresholds at alpha = 0.10."""
    cells, pairs, iqr = ea.deployment_cells(prep36.key, prep36.phi_u, prep36.z_u, prep36.unit_sensor,
                                            prep36.q_units, prep36.q_half)
    main = pairs[np.isclose(pairs["alpha"], 0.10) & pairs["comparable"]]
    assert cells["used"].any() and len(main) > 0 and len(iqr) > 0
    assert main["V"].between(0.0, 1.0).all() and main["V_perm95"].between(0.0, 1.0).all()
    n_valid = np.isfinite(prep36.q_units[("krg", "0.10")]).sum()
    c = cells[(cells["base"] == "krg") & np.isclose(cells["alpha"], 0.10)]
    assert c["n_units"].sum() == n_valid
    logger.info("AQI-36 random #0: %d pseudo-units, %d used cells (KRG), %d comparable pairs at 0.10, share V > V95 "
                "%.3f", prep36.phi_u.shape[0], int(c["used"].sum()), len(main) // len(ea.BASES),
                float(np.mean(main["V"] > main["V_perm95"])))


@needs_data
def test_dominance_and_noise_aligned_aqi36_random0(aqi36: Dataset, prep36: ea.Prepared) -> None:
    """AQI-36 random #0: m_dom (distinct sensors of the kept dominating units) equals n_dom and the smoke run's
    sites.csv; every kept unit is the nearest dominating unit of its sensor; the noise-aligned Q_0 uses exactly
    1,000 of the test times (none a calibration time) and equals a recomputation on them."""
    sites = pd.read_csv(SMOKE_SITES)
    s = sites[(sites["dataset"] == "aqi36") & (sites["scheme"] == "random") & (sites["deploy"] == 0)]
    s = s.set_index("sensor")
    assert np.array_equal(prep36.m_dom, prep36.n_dom)
    assert np.array_equal(prep36.m_dom, s.loc[prep36.unobs, "n_dom"].to_numpy())
    z_t = eo.Standardizer.fit(prep36.phi_u).transform(prep36.phi_t)
    for v in range(prep36.unobs.size):
        want, n_dom = _brute_dominance(prep36.phi_t, prep36.phi_u, z_t, prep36.z_u, prep36.unit_sensor, v)
        got = prep36.dom_idx[v][prep36.dom_idx[v] >= 0]
        assert got.tolist() == want and n_dom == prep36.n_dom[v]
        assert np.unique(prep36.unit_sensor[got]).size == got.size == prep36.m_dom[v]
    tab = ea.target_rows(prep36, CFG)
    assert (tab["m_dom"] == tab["n_dom"]).all() and (tab["k_dom"] <= tab["m_dom"]).all()
    _unobs, obs, _f, _k = ec.deployment(aqi36, "random", 0, CFG)
    _ts_train, ts_cal, _ts_val, ts_test = ec.times(aqi36, obs, "random", 0, CFG)
    cols = ea.q0_half_columns(ts_test.size, prep36.key)
    chosen = ts_test[cols]
    assert cols.size == 1000 and np.unique(chosen).size == 1000
    assert np.isin(chosen, ts_test).all() and not np.isin(chosen, ts_cal).any()
    dbg = prep36.debug
    assert dbg is not None
    for base in ea.BASES:
        for alpha in ea.ALPHAS:
            at = ea.alpha_tag(alpha)
            want_q = np.asarray(eo.needed_halfwidth(dbg.abs_err[base][cols].T, alpha), dtype=np.float64)
            assert np.array_equal(prep36.q_targets_half[(base, at)], want_q, equal_nan=True)
    assert np.array_equal(prep36.n_pairs_half, dbg.keep[cols].sum(axis=0))
    t = tab[(tab["base"] == "krg") & np.isclose(tab["alpha"], 0.10)]
    logger.info("AQI-36 random #0: m_dom = n_dom = %s; valid test pairs %s of 2,000 and %s of the 1,000",
                prep36.m_dom.tolist(), prep36.n_pairs.tolist(), prep36.n_pairs_half.tolist())
    assert (t["pac_fail"] == ((t["q0"] > t["q_pac"]) & np.isfinite(t["q0"]))).all()
