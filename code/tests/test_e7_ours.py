"""Tests of code/e7_ours.py: half-widths, the exchangeable-unit guarantees, matching and calibratability.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests -o log_cli=true --log-cli-level=INFO
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e7_ours as eo
from uk_core import neighbour_table
from uk_gate1 import stable_seed

logger = logging.getLogger(__name__)

CFG = ec.E7Config()
ALPHA = 0.1
DELTA = 0.1


def _brute_ours_m(rows: list[np.ndarray], alpha: float) -> float:
    """Smallest q with (1 / (K + 1)) sum_i F_i(q) >= 1 - alpha over the candidate values; inf otherwise."""
    rows = [r[~np.isnan(r)] for r in rows]
    rows = [r for r in rows if r.size > 0]
    k = len(rows)
    for q in np.unique(np.concatenate(rows)):
        if sum(float(np.mean(r <= q)) for r in rows) / (k + 1) >= 1.0 - alpha - 1e-12:
            return float(q)
    return math.inf


def _units(rng: np.random.Generator, n_units: int, n: int, nan_frac: float) -> np.ndarray:
    """Heterogeneous i.i.d. units: |N(0, s^2)| residuals with a log-normal scale per unit, some NaN."""
    scale = rng.lognormal(0.0, 0.5, size=n_units)
    res = np.abs(rng.standard_normal((n_units, n))) * scale[:, None]
    res[rng.random((n_units, n)) < nan_frac] = np.nan
    return res


# ----------------------------------------------------------------------------- half-widths


def test_ours_m_matches_brute_force() -> None:
    """Weighted quantile with the +inf atom equals a brute-force search, for 2-D and list input."""
    rng = np.random.default_rng(stable_seed("test-ours-m-brute"))
    for trial in range(40):
        k = int(rng.integers(9, 30))
        rows = [np.round(rng.gamma(2.0, 3.0, size=int(rng.integers(1, 25))), 1) for _ in range(k)]
        for r in rows:
            r[rng.random(r.size) < 0.2] = np.nan
        alpha = float(rng.choice([0.05, 0.1, 0.2]))
        ref = _brute_ours_m(rows, alpha)
        assert eo.ours_m(rows, alpha) == ref, trial
        width = max(r.size for r in rows)
        dense = np.full((k, width), np.nan)
        for j, r in enumerate(rows):
            dense[j, : r.size] = r
        assert eo.ours_m(dense, alpha) == ref, trial


def test_ours_m_needs_enough_units() -> None:
    """With K units the finite weight is K / (K + 1): below 1 - alpha the half-width is infinite."""
    rng = np.random.default_rng(stable_seed("test-ours-m-small"))
    assert math.isinf(eo.ours_m(rng.random((8, 20)), ALPHA))
    assert math.isfinite(eo.ours_m(rng.random((9, 20)), ALPHA))
    all_nan = np.full((12, 5), np.nan)
    assert math.isinf(eo.ours_m(all_nan, ALPHA))


def test_needed_halfwidth_definition() -> None:
    """Q_u(alpha) is the smallest residual q with F_u(q) >= 1 - alpha (NaN ignored), row-wise too."""
    rng = np.random.default_rng(stable_seed("test-needed"))
    res = np.round(rng.gamma(2.0, 2.0, size=(50, 37)), 1)
    res[rng.random(res.shape) < 0.3] = np.nan
    res[3] = np.nan
    q_rows = eo.needed_halfwidth(res, ALPHA)
    for j in range(res.shape[0]):
        v = res[j][~np.isnan(res[j])]
        if v.size == 0:
            assert np.isnan(q_rows[j])
            assert np.isnan(eo.needed_halfwidth(res[j], ALPHA))
            continue
        ref = min(q for q in v if np.mean(v <= q) >= 1.0 - ALPHA - 1e-12)
        assert q_rows[j] == ref
        assert eo.needed_halfwidth(res[j], ALPHA) == ref


def test_pac_rank_and_infinite_half_width() -> None:
    """r = ceil((1 - delta)(m + 1)) without floating-point excess; r > m gives +inf (m < 9 at delta 0.1)."""
    assert eo.pac_rank(29, DELTA) == 27
    assert eo.pac_rank(50, DELTA) == 46
    assert eo.pac_rank(9, DELTA) == 9
    assert eo.pac_rank(8, DELTA) == 9
    q = np.arange(1.0, 10.0)
    assert eo.ours_pac(q, ALPHA, DELTA) == 9.0
    assert math.isinf(eo.ours_pac(q[:8], ALPHA, DELTA))
    assert eo.ours_pac(np.append(q, np.nan), ALPHA, DELTA) == 9.0
    batch = eo.ours_pac_batch(q, np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 2, -1, -1, -1, -1, -1, -1]]), DELTA)
    assert batch[0] == 9.0
    assert math.isinf(batch[1])


# ----------------------------------------------------------------------------- Theorem 2.1 on exchangeable units


@pytest.mark.parametrize("m", [29, 50])
def test_ours_pac_exact_on_exchangeable_units(m: int) -> None:
    """Pr(F_0(q) >= 1 - alpha) = r / (m + 1) >= 1 - delta when the true unit is exchangeable with m units."""
    rng = np.random.default_rng(stable_seed("test-pac-mc", m))
    reps, n = 3000, 40
    hits = 0
    for _ in range(reps):
        units = _units(rng, m + 1, n, nan_frac=0.1)
        j0 = int(rng.integers(m + 1))
        q = eo.ours_pac(np.delete(units, j0, axis=0), ALPHA, DELTA)
        f0 = units[j0][~np.isnan(units[j0])]
        hits += bool(np.mean(f0 <= q) >= 1.0 - ALPHA - 1e-12)
    p = hits / reps
    exact = eo.pac_rank(m, DELTA) / (m + 1)
    se = math.sqrt(exact * (1.0 - exact) / reps)
    logger.info("Ours-PAC m=%d: Pr(F0 >= 0.9) = %.4f (exact %.4f, se %.4f)", m, p, exact, se)
    assert abs(p - exact) <= 4.0 * se
    assert p >= 1.0 - DELTA - 4.0 * se


def test_ours_m_marginal_on_exchangeable_units() -> None:
    """E[F_0(q)] lies in [1 - alpha, 1 - alpha + (1 + 1/n_min) / (m + 1)] up to Monte Carlo error."""
    rng = np.random.default_rng(stable_seed("test-ours-m-mc"))
    m, n, reps = 29, 40, 3000
    f0s = np.empty(reps)
    n_min = n
    for r in range(reps):
        units = _units(rng, m + 1, n, nan_frac=0.1)
        n_min = min(n_min, int((~np.isnan(units)).sum(axis=1).min()))
        j0 = int(rng.integers(m + 1))
        q = eo.ours_m(np.delete(units, j0, axis=0), ALPHA)
        f0 = units[j0][~np.isnan(units[j0])]
        f0s[r] = np.mean(f0 <= q)
    mean, se = float(f0s.mean()), float(f0s.std(ddof=1) / math.sqrt(reps))
    upper = 1.0 - ALPHA + (1.0 + 1.0 / n_min) / (m + 1)
    logger.info("Ours-M m=%d: E[F0] = %.4f (se %.4f), bounds [%.3f, %.4f]", m, mean, se, 1.0 - ALPHA, upper)
    assert mean >= 1.0 - ALPHA - 4.0 * se
    assert mean <= upper + 4.0 * se


# ----------------------------------------------------------------------------- matching, separation, calibratability


def test_match_targets_dedupe_and_order() -> None:
    """Ours-M keeps duplicates of a sensor; Ours-PAC keeps the nearest unit of each sensor, by distance."""
    cfg = ec.E7Config(k_u=6, m_max=4)
    x = np.array([0.0, 0.1, 0.2, 0.3, 1.0, 1.1, 2.0, 3.0])
    z_pool = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    sensors = np.array([5, 5, 7, 5, 8, 7, 9, 10])
    mt = eo.match_targets(np.zeros((1, 3)), z_pool, sensors, cfg)
    assert mt.m_idx[0].tolist() == [0, 1, 2, 3, 4, 5]
    assert mt.pac_idx[0].tolist() == [0, 2, 4, 6]
    assert mt.m[0] == 4
    assert mt.d1[0] == 0.0
    assert mt.dk[0] == pytest.approx(1.1)
    assert mt.sensor_order[0].tolist() == [0, 2, 4, 6, 7]
    cfg_big = ec.E7Config(k_u=6, m_max=50)
    mt2 = eo.match_targets(np.array([[2.9, 0.0, 0.0]]), z_pool, sensors, cfg_big)
    assert mt2.m[0] == 5
    assert mt2.pac_idx[0, :5].tolist() == [7, 6, 5, 4, 3]
    assert np.all(mt2.pac_idx[0, 5:] == -1)
    assert np.all(np.isnan(mt2.pac_dist[0, 5:]))


def test_separated_pac_small_example() -> None:
    """Greedy separation on a line: units too close to the target or to a kept unit are skipped."""
    cfg = ec.E7Config(k_u=6, m_max=4)
    x_cfg = np.array([0.0, 0.1, 0.2, 0.3, 1.0, 1.1, 2.0, 3.0])
    z_pool = np.column_stack([x_cfg, np.zeros_like(x_cfg), np.zeros_like(x_cfg)])
    sensors = np.array([5, 5, 7, 5, 8, 7, 9, 10])
    mt = eo.match_targets(np.zeros((1, 3)), z_pool, sensors, cfg)
    pos = np.append(np.arange(11.0), 6.0)
    dist = np.abs(pos[:, None] - pos[None, :])
    sep_idx, m_sep = eo.separated_pac(mt, sensors, np.array([11]), dist, d_sep=1.5, m_max=4)
    assert m_sep[0] == 2
    assert sep_idx[0, :2].tolist() == [4, 7]
    assert np.all(sep_idx[0, 2:] == -1)


def test_separated_pac_constraints_and_greedy() -> None:
    """Kept units are pairwise and from the target >= d apart; every skipped candidate violates that."""
    rng = np.random.default_rng(stable_seed("test-sep"))
    n_sensors, n_units = 60, 400
    xy = rng.uniform(0.0, 50.0, size=(n_sensors + 3, 2))
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    sensors = rng.integers(0, n_sensors, size=n_units)
    z_pool = rng.standard_normal((n_units, 3))
    z_t = rng.standard_normal((3, 3))
    targets = np.arange(n_sensors, n_sensors + 3)
    mt = eo.match_targets(z_t, z_pool, sensors, CFG)
    d_sep = 8.0
    sep_idx, m_sep = eo.separated_pac(mt, sensors, targets, dist, d_sep, CFG.m_max)
    for v in range(3):
        kept = set(sep_idx[v, : m_sep[v]].tolist())
        ks = sensors[sep_idx[v, : m_sep[v]]]
        assert np.all(dist[targets[v], ks] >= d_sep)
        sub = dist[np.ix_(ks, ks)] + np.diag(np.full(ks.size, np.inf))
        assert ks.size < 2 or sub.min() >= d_sep
        so_far: list[int] = []
        for u in mt.sensor_order[v]:
            if len(so_far) == CFG.m_max:
                break
            s = int(sensors[u])
            blocked = dist[targets[v], s] < d_sep or any(dist[s, w] < d_sep for w in so_far)
            assert (int(u) in kept) == (not blocked)
            if not blocked:
                so_far.append(s)
        assert len(so_far) == m_sep[v]


def test_calib_threshold_small_example() -> None:
    """tau uses the k_u-th nearest unit in another mask (hand-computed one-dimensional pool)."""
    x = np.array([0.0, 0.1, 1.0, 1.15, 5.0])
    z = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    masks = np.array([0, 0, 1, 1, 2])
    expected = np.array([1.15, 1.05, 1.0, 1.15, 4.0])
    assert eo.calib_threshold(z, masks, ec.E7Config(k_u=2, tau_quantile=1.0), seed=0) == pytest.approx(4.0)
    tau_med = eo.calib_threshold(z, masks, ec.E7Config(k_u=2, tau_quantile=0.5), seed=0)
    assert tau_med == pytest.approx(float(np.quantile(expected, 0.5)))


def test_calibratability_flags() -> None:
    """A target far from the pool is flagged, one inside it is not; Ours-PAC also needs m >= 9 sensors."""
    rng = np.random.default_rng(stable_seed("test-calib"))
    n_units = 3000
    z_pool = rng.standard_normal((n_units, 3))
    masks = rng.integers(0, 60, size=n_units)
    sensors = rng.integers(0, 200, size=n_units)
    tau = eo.calib_threshold(z_pool, masks, CFG, seed=1)
    z_t = np.array([[0.0, 0.0, 0.0], [0.5, -0.3, 0.2], [6.0, 6.0, 6.0], [0.0, 0.0, 9.0]])
    mt = eo.match_targets(z_t, z_pool, sensors, CFG)
    ok_m, ok_pac = eo.calibratable_flags(mt, tau, CFG)
    assert ok_m.tolist() == [True, True, False, False]
    assert ok_pac.tolist() == [True, True, False, False]
    few = rng.integers(0, 6, size=n_units)
    mt_few = eo.match_targets(z_t, z_pool, few, CFG)
    ok_m2, ok_pac2 = eo.calibratable_flags(mt_few, tau, CFG)
    assert ok_m2.tolist() == [True, True, False, False]
    assert not ok_pac2.any()
    assert np.all(mt_few.m == 6)


# ----------------------------------------------------------------------------- one-sided calibratability


def test_sparse_coords_and_onesided_small_example() -> None:
    """Delta+ only counts the components in which v is sparser; -n_r flips the count (hand-computed pool)."""
    z = np.array([[0.2, -1.0, 3.0]])
    assert np.array_equal(eo.sparse_coords(z), np.array([[0.2, -1.0, -3.0]]))
    with pytest.raises(ValueError):
        eo.sparse_coords(np.zeros((2, 2)))
    x = np.array([0.0, 0.1, 1.0, 1.15, 5.0])
    pool = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    masks = np.array([0, 0, 1, 1, 2])
    # k_u = 2: 2nd smallest max(0, x_u' - x_u) over units u of other masks.
    expected = np.array([0.0, 0.0, 0.9, 1.05, 4.0])
    cfg1 = ec.E7Config(k_u=2, tau_quantile=1.0)
    assert eo.calib_threshold_onesided(pool, masks, cfg1, seed=0) == pytest.approx(4.0)
    tau_med = eo.calib_threshold_onesided(pool, masks, ec.E7Config(k_u=2, tau_quantile=0.5), seed=0)
    assert tau_med == pytest.approx(float(np.quantile(expected, 0.5)))
    targets = np.array([[0.5, 0.0, 0.0], [6.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0]])
    d1p, dkp = eo.onesided_dk(targets, pool, k_u=2)
    assert d1p.tolist() == pytest.approx([0.0, 1.0, 0.0, 0.0, 2.0])
    assert dkp.tolist() == pytest.approx([0.0, 4.85, 0.0, 0.0, 2.0])
    _d1, dk_big = eo.onesided_dk(targets, pool, k_u=6)
    assert np.all(np.isinf(dk_big))
    assert math.isinf(eo.calib_threshold_onesided(pool, masks, ec.E7Config(k_u=6), seed=0))


def test_onesided_flags_dense_and_sparse() -> None:
    """A target denser than every pseudo-unit is not flagged (the two-sided rule flags it); a sparser one is."""
    rng = np.random.default_rng(stable_seed("test-onesided"))
    n_units = 3000
    z_pool = rng.standard_normal((n_units, 3))
    masks = rng.integers(0, 60, size=n_units)
    sensors = rng.integers(0, 200, size=n_units)
    # Standardised (log d1, log d5, n_r): dense = near sensors and many within r; sparse = the opposite.
    z_t = np.array([[-6.0, -6.0, 6.0], [6.0, 6.0, -6.0], [0.0, 0.0, 0.0], [-6.0, -6.0, -6.0]])
    mt = eo.match_targets(z_t, z_pool, sensors, CFG)
    tau = eo.calib_threshold(z_pool, masks, CFG, seed=3)
    ok_two, _ok_two_pac = eo.calibratable_flags(mt, tau, CFG)
    one = eo.calibratable_flags_onesided(z_t, z_pool, masks, mt.m, CFG, seed=3)
    assert ok_two.tolist() == [False, False, True, False]
    assert one.ok_m.tolist() == [True, False, True, False]
    assert one.ok_pac.tolist() == one.ok_m.tolist()
    assert one.dk_plus[0] == 0.0
    assert one.dk_plus[2] == 0.0
    assert one.dk_plus[1] > one.tau_plus > 0.0
    assert np.all(one.dk_plus <= mt.dk + 1e-12)
    assert np.all(one.d1_plus <= one.dk_plus)
    few = eo.calibratable_flags_onesided(z_t, z_pool, masks, np.full(4, 5), CFG, seed=3)
    assert not few.ok_pac.any()
    assert few.ok_m.tolist() == one.ok_m.tolist()
    logger.info("one-sided tau+ %.3f (two-sided tau %.3f); D_k+ %s; D_k %s", one.tau_plus, tau,
                np.round(one.dk_plus, 2).tolist(), np.round(mt.dk, 2).tolist())


# ----------------------------------------------------------------------------- a_0 and block m* on real data


@pytest.fixture(scope="module")
def aqi36_pool() -> tuple:
    """AQI-36 cluster deployment 0 with its Gamma, pseudo-units and matches."""
    if not (ROOT / "data" / "clean" / "aqi36.npz").exists():
        pytest.skip("cleaned data missing")
    ds = ec.load(ROOT / "data", "aqi36", CFG)
    unobs, obs, _f, _kc = ec.deployment(ds, "cluster", 0, CFG)
    _tr, _cal, _val, ts_test = ec.times(ds, obs, "cluster", 0, CFG)
    masks = ec.gamma_masks(ds, obs, CFG, (ds.name, "cluster", 0))
    units = ec.pseudo_units(ds, obs, masks, CFG)
    tg = ec.target_geometry(ds, obs, unobs, CFG)
    st = eo.Standardizer.fit(units.phi_sph)
    mt = eo.match_targets(st.transform(tg.phi_sph), st.transform(units.phi_sph), units.sensor, CFG)
    return ds, unobs, obs, ts_test, masks, units, mt


def test_influence_overlap_matches_direct_count(aqi36_pool: tuple) -> None:
    """a_0(v) equals a per-time count of influence sets holding an own sensor of a matched pseudo-unit."""
    ds, unobs, obs, ts_test, _masks, units, mt = aqi36_pool
    ts = ts_test[:300]
    tab = neighbour_table(ds.dist, unobs, obs, CFG.k_search)
    for match_idx in (mt.m_idx, mt.pac_idx):
        a0 = eo.influence_overlap(ds, obs, unobs, match_idx, units.sensor, ts, CFG)
        assert a0.shape == (unobs.size,)
        assert np.all((a0 >= 0.0) & (a0 <= 1.0))
        for v in range(unobs.size):
            ids = match_idx[v][match_idx[v] >= 0]
            own = set(units.sensor[ids].tolist())
            hits, n_ok = 0, 0
            for t in ts:
                infl = [s for s in tab.idx[v] if ds.valid[t, s]][: CFG.k]
                if not infl:
                    continue
                n_ok += 1
                hits += any(s in own for s in infl)
            assert a0[v] == pytest.approx(hits / n_ok)
        logger.info("AQI-36 cluster #0 influence overlap (%d matched): %s", match_idx.shape[1],
                    np.round(a0, 3).tolist())
    none = np.full((unobs.size, 3), -1)
    assert np.all(eo.influence_overlap(ds, obs, unobs, none, units.sensor, ts, CFG) == 0.0)
    every = np.tile(np.arange(obs.size), (unobs.size, 1))
    assert np.all(eo.influence_overlap(ds, obs, unobs, every, obs, ts, CFG) == 1.0)


def test_block_mstar(aqi36_pool: tuple) -> None:
    """Selected masks are within h of T in descriptor space and physically d apart from T and each other."""
    ds, unobs, obs, _ts, masks, _units, _mt = aqi36_pool
    for h in (1.0, 3.0):
        bm = eo.block_mstar(ds, obs, unobs, masks, CFG, ds.r_sph, h=h)
        assert 0 <= bm.m_star <= bm.n_within_h <= len(masks)
        assert bm.selected.size == bm.m_star
        for a, j in enumerate(bm.selected):
            assert ds.dist[np.ix_(masks.masks[j], unobs)].min() >= ds.r_sph
            for k in bm.selected[:a]:
                assert ds.dist[np.ix_(masks.masks[j], masks.masks[k])].min() >= ds.r_sph
        logger.info("AQI-36 cluster #0 block m* (h=%.0f): %d of %d masks within h (nearest %.2f)",
                    h, bm.m_star, bm.n_within_h, bm.nearest)
