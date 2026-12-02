"""Tests of code/e11_dev.py (design plan/E11_design.md section 5).

1. AQI-36 cluster deployment 1 (slow, real data): g, pac, n_match and pac_n give the per-target covered counts and
   valid pairs of the E10 pilot (runs/e10_20261110/aqi36/targets.csv); every variant is present; the calibration
   times redrawn for the test times are those of prepare_deployment.
2. Features: one point by hand (5 neighbours, two missing readings, V NaN at t = 0); the neighbours of every
   pseudo-unit lie in O minus its mask and are its 5 nearest there; ties go to the smaller sensor index.
3. Shrinkage: synthetic xi_self = 0.5 xi_tilde gives beta about 0.5 in every bin, independent effects about 0;
   the isotonic fit by hand; clipping to [0, 1]; the leave-one-out effect by hand; merged edges.
4. Cross-fitting: multiplying one sensor's targets by 10 leaves the predictions of its fold (its own included)
   unchanged to 1e-9 and changes those of the other folds (GBM and t_level).
5. kappa: q0 / q for a constant half-width; a time-varying example by hand; w times kappa covers >= 90%.
6. Selection rule: a small summary table by hand (filter, geometric means, the 1% tie rule) and the selected
   variants in the report of a synthetic run directory; the PAC filter from per-deployment rows (paired
   location-share difference to pac, t 95% CI by hand: a mean slightly below pac with CI upper >= 0 passes, CI
   upper < 0 fails, fewer than 2 deployments fails) and the failing cells in table 4.
7. Writing and resuming (slow): 1 deployment, then --resume to 2, equal byte for byte to one run of 2 (targets.csv;
   deploy.csv without the timing columns sec_* and load1).

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e11_dev.py -o log_cli=true --log-cli-level=INFO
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

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e7_ours as eo
import e11_dev as e11
from uk_gate1 import stable_seed

logger = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
E10_TARGETS = ROOT / "runs" / "e10_20261110" / "aqi36" / "targets.csv"
CFG = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
needs_data = pytest.mark.skipif(
    not ((DATA_DIR / "clean" / "aqi36.npz").exists() and E10_TARGETS.exists()),
    reason="cleaned data or the E10 pilot output missing")


@pytest.fixture(scope="module")
def aqi36_cluster1() -> tuple[object, e11.E11Output]:
    """AQI-36 cluster deployment 1, with the prepared deployment and the intermediate arrays."""
    ds = e11.e10.load_dataset(DATA_DIR, "aqi36", CFG)
    return ds, e11.run_deployment(ds, "cluster", 1, CFG, keep_prepared=True)


# ----------------------------------------------------------------------------- 1. identity with E10


@needs_data
def test_matches_e10_pilot(aqi36_cluster1: tuple[object, e11.E11Output]) -> None:
    """g, pac, n_match, pac_n: same valid pairs and covered counts as the E10 pilot, target by target."""
    _ds, out = aqi36_cluster1
    t = out.targets
    ref = pd.read_csv(E10_TARGETS)
    ref = ref[(ref["dataset"] == "aqi36") & (ref["scheme"] == "cluster") & (ref["deploy"] == 1)]
    assert len(ref)
    for base in e11.BASES:
        for var in ("g", "pac", "n_match", "pac_n"):
            mine = t[(t["base"] == base) & (t["variant"] == var)].set_index("sensor").sort_index()
            want = ref[(ref["base"] == base) & (ref["variant"] == var)].set_index("sensor").sort_index()
            assert list(mine.index) == list(want.index)
            n = mine["n_pairs"].to_numpy()
            np.testing.assert_array_equal(n, want["n_pairs"].to_numpy())
            np.testing.assert_array_equal(np.rint(mine["cov"].to_numpy() * n), np.rint(want["cov"].to_numpy() * n))
            np.testing.assert_allclose(mine["q0"].to_numpy(), want["q0"].to_numpy(), rtol=1e-9)
    assert set(t["variant"]) == set(e11.VARIANTS)
    assert len(t) == out.prep.unobs.size * len(e11.BASES) * len(e11.VARIANTS)
    assert out.extra["ts_test"].size == out.prep.n_test


# ----------------------------------------------------------------------------- 2. features


def test_features_by_hand() -> None:
    """L, S, V of one point with 5 neighbours (sensors 1..5), two missing readings, t = 0 first."""
    values = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0],
                       [0.0, 2.0, 2.5, 5.0, 4.0, 1.0, 9.0],
                       [0.0, 4.0, 3.0, 6.0, -8.0, 2.0, 9.0]])
    valid = np.ones_like(values, dtype=bool)
    valid[1, 2] = False  # sensor 2 missing at t = 1
    valid[2, 4] = False  # sensor 4 missing at t = 2
    nb = np.array([[1, 2, 3, 4, 5]])
    lv, sp, ch = e11.context_features(values, valid, np.array([0, 1, 2]), nb)
    r0, r1, r2 = [1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 5.0, 4.0, 1.0], [4.0, 3.0, 6.0, 2.0]
    np.testing.assert_allclose(lv[:, 0], [np.mean(r0), np.mean(r1), np.mean(r2)])
    np.testing.assert_allclose(sp[:, 0], [np.std(r0, ddof=1), np.std(r1, ddof=1), np.std(r2, ddof=1)])
    assert np.isnan(ch[0, 0])  # first time of the data
    # t = 1: sensors valid at 0 and 1 are 1, 3, 4, 5: |2-1|, |5-3|, |4-4|, |1-5|
    # t = 2: sensors valid at 1 and 2 are 1, 3, 5: |4-2|, |6-5|, |2-1|
    np.testing.assert_allclose(ch[1:, 0], [np.mean([1, 2, 0, 4]), np.mean([2, 1, 1])])
    # one valid reading: S NaN; none: L NaN; padding counts as missing
    v2 = valid.copy()
    v2[0, [2, 3, 4, 5]] = False
    lv2, sp2, _ = e11.context_features(values, v2, np.array([0]), np.array([[1, 2, 3, 4, 5], [6, -1, -1, -1, -1]]))
    assert lv2[0, 0] == 1.0 and np.isnan(sp2[0, 0]) and lv2[0, 1] == 9.0 and np.isnan(sp2[0, 1])
    x = e11.feature_matrix(np.array([-1.0, 2.0]), np.array([0.0, np.nan]), np.array([1.0, 3.0]), 0.5, 0.1)
    np.testing.assert_allclose(x[0], [math.log(0.1), math.log(0.1), math.log(1.1), 0.5])
    assert np.isnan(x[1, 1]) and x[1, 0] == pytest.approx(math.log(2.1))


def test_neighbours_ties_and_context() -> None:
    """Ties go to the smaller sensor index; a pseudo-unit's neighbours exclude its own mask."""
    pos = np.array([0.0, 1.0, -1.0, 2.0, -2.0, 3.0, 10.0])
    dist = np.abs(pos[:, None] - pos[None, :])
    nb = e11.context_neighbours(dist, np.array([0]), np.array([6, 4, 3, 2, 1]), k=3)
    np.testing.assert_array_equal(nb, [[1, 2, 3]])  # 1 and 2 tie at 1 km, 3 and 4 tie at 2 km
    obs = np.array([1, 2, 3, 4, 5, 6])
    got = e11.unit_neighbours(dist, obs, (np.array([1, 2]), np.array([5])), k=2)
    # unit 1 sees 3, 4, 5, 6: 3 (1 km), 5 (2 km); unit 2: 4 (1 km), 3 (3 km); unit 5 sees 1, 2, 3, 4, 6: 3, 1
    np.testing.assert_array_equal(got, [[3, 5], [4, 3], [3, 1]])


@needs_data
def test_unit_context_excludes_mask(aqi36_cluster1: tuple[object, e11.E11Output]) -> None:
    """Every pseudo-unit's 5 neighbours are in O minus its mask and are the 5 nearest there."""
    ds, out = aqi36_cluster1
    masks = out.extra["masks"].masks
    nb_u = out.extra["nb_u"]
    obs = out.prep.obs
    r = 0
    for mk in masks:
        ctx = np.setdiff1d(obs, mk)
        for a in mk:
            row = nb_u[r]
            assert not np.isin(row, mk).any() and np.isin(row, ctx).all()
            d = ds.dist[a, ctx]
            assert np.sort(ds.dist[a, row]).tolist() == np.sort(d)[: e11.K_FEAT].tolist()
            r += 1
    assert r == out.prep.unit_sensor.size


# ----------------------------------------------------------------------------- 3. shrinkage


def test_shrinkage_synthetic_and_by_hand() -> None:
    """beta about 0.5 / 0 on synthetic data; isotonic and clipping by hand; leave-one-out effects by hand."""
    rng = np.random.default_rng(stable_seed("e11-test-shrink"))
    n = 5000
    log_d1 = rng.uniform(0.0, 1.0, n)
    edges = e11.d1_edges(log_d1)
    assert edges.size == 4
    xt = rng.normal(0.0, 1.0, n)
    half = e11.fit_shrinkage(xt, 0.5 * xt + rng.normal(0.0, 0.05, n), log_d1, edges)
    np.testing.assert_allclose(half.betas, 0.5, atol=0.03)
    indep = e11.fit_shrinkage(xt, rng.normal(0.0, 1.0, n), log_d1, edges)
    assert np.all(indep.betas >= 0.0) and np.all(indep.betas < 0.08)
    np.testing.assert_allclose(e11.fit_shrinkage(xt, 2.0 * xt, log_d1, edges).betas, 1.0)
    np.testing.assert_allclose(e11.fit_shrinkage(xt, -xt, log_d1, edges).betas, 0.0)
    nan_self = np.where(np.arange(n) % 2 == 0, np.nan, 0.5 * xt)  # units without xi_self do not take part
    sh = e11.fit_shrinkage(xt, nan_self, log_d1, edges)
    assert sh.n_used == n // 2
    np.testing.assert_allclose(sh.betas, 0.5, atol=1e-12)
    # targets: the bin of their own log d1, beyond both ends the end bins
    np.testing.assert_array_equal(half.bin_of(np.array([-5.0, 0.5, 5.0])), [0, 2, 4])

    # isotonic (non-increasing) by hand: 0.2, 0.5 pool to 0.35; 0.3 (w 2), 0.6 pool to 0.4; then 0.35 < 0.4 pools
    # everything to (0.2 + 0.5 + 0.6 + 0.6) / 5 = 0.38; 0.1 stays
    got = e11.isotonic_nonincreasing(np.array([0.2, 0.5, 0.3, 0.6, 0.1]), np.array([1.0, 1.0, 2.0, 1.0, 1.0]))
    np.testing.assert_allclose(got, [0.38, 0.38, 0.38, 0.38, 0.1])
    np.testing.assert_allclose(e11.isotonic_nonincreasing(np.array([0.0, 0.7]), np.array([0.0, 1.0])), [0.7, 0.7])

    # by hand: per-bin raw beta, an empty bin (0) and the isotonic step with the weights sum xi_tilde^2
    xt_h = np.array([1.0, 2.0, 1.0, 1.0, 3.0])
    xs_h = np.array([0.2, 0.4, 0.9, 0.5, 9.0])
    d1_h = np.array([0.0, 0.0, 1.0, 1.0, 3.0])
    sh = e11.fit_shrinkage(xt_h, xs_h, d1_h, np.array([0.5, 1.5, 2.5]))
    # bins 0: (0.2 + 0.8) / 5 = 0.2; 1: (0.9 + 0.5) / 2 = 0.7; 2: empty -> 0; 3: 27 / 9 = 3 -> 1
    np.testing.assert_allclose(sh.raw, [0.2, 0.7, 0.0, 1.0])
    np.testing.assert_allclose(sh.weights, [5.0, 2.0, 0.0, 9.0])
    # 0.2, 0.7 pool to (1 + 1.4) / 7; then the empty bin 0 (weight 0) pools with 1 (weight 9) to 1, and then
    # 0.342.. < 1 pools all: (1 + 1.4 + 9) / 16
    np.testing.assert_allclose(sh.betas, [11.4 / 16] * 4)

    # merged edges: many ties at the minimum
    np.testing.assert_allclose(e11.d1_edges(np.array([0.0] * 8 + [1.0, 2.0])), [0.0, 0.2])

    # leave-one-out effect: sensor 0 units z1 = 0, 1 with log Q = 1, 3 (b = 2), sensor 1 one unit, one invalid unit
    z_h = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    logq = np.array([1.0, 3.0, 4.0, np.nan])
    sens = np.array([0, 0, 1, 0])
    fit = e11.e10.fit_difficulty(logq, z_h, sens)
    assert fit.b0 == pytest.approx(-2.5)
    got = e11.self_effects(logq, z_h, sens, fit)
    np.testing.assert_allclose(got[:2], [1.0 + 2.5, 1.0 + 2.5])  # the other unit's log Q - b.z = 1, minus b0
    assert np.isnan(got[2]) and np.isnan(got[3])
    z3 = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0], [5.0, 0, 0]])
    lq3 = np.array([1.0, 3.0, 2.0, 4.0])
    s3 = np.array([0, 0, 0, 1])
    f3 = e11.e10.fit_difficulty(lq3, z3, s3)
    r3 = lq3 - z3 @ f3.b
    np.testing.assert_allclose(e11.self_effects(lq3, z3, s3, f3)[:3],
                               [(r3[1] + r3[2]) / 2 - f3.b0, (r3[0] + r3[2]) / 2 - f3.b0,
                                (r3[0] + r3[1]) / 2 - f3.b0])


# ----------------------------------------------------------------------------- 4. cross-fitting


def _synthetic_scale(scale_sensor: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """10 sensors x 300 rows: x, y (sensor scale_sensor times 10), row sensor, sensor folds."""
    rng = np.random.default_rng(stable_seed("e11-test-crossfit"))
    sensor = np.repeat(np.arange(10), 300)
    x = rng.normal(0.0, 1.0, (sensor.size, 4))
    x[rng.random(sensor.size) < 0.05, 1] = np.nan
    y = np.exp(0.5 * x[:, 0]) * rng.exponential(1.0, sensor.size)
    if scale_sensor is not None:
        y = np.where(sensor == scale_sensor, 10.0 * y, y)
    folds = e11.sensor_folds(np.arange(10), 10, 5, np.random.default_rng(7))
    return x, y, sensor, folds


def test_crossfit_isolates_own_fold() -> None:
    """Scaling sensor 3's targets by 10 leaves its fold's predictions unchanged and changes the other folds."""
    x, y, sensor, folds = _synthetic_scale(None)
    _x, y10, _s, _f = _synthetic_scale(3)
    assert sorted(np.bincount(folds)) == [2] * 5
    row_fold = folds[sensor]
    own = row_fold == folds[3]
    seed = stable_seed("e11-test-gbm")
    p = e11.predict_by_fold(e11.fit_fold_models(x, y, row_fold, 5, seed), x, row_fold)
    m10 = e11.fit_fold_models(x, y10, row_fold, 5, seed)
    p10 = e11.predict_by_fold(m10, x, row_fold)
    np.testing.assert_allclose(p10[own], p[own], rtol=0, atol=1e-9)
    assert np.all(np.isfinite(p)) and np.abs(p10[~own] - p[~own]).max() > 1e-3
    np.testing.assert_allclose(e11.predict_mean(m10, x[:5]), np.mean([m.predict(x[:5]) for m in m10], axis=0))

    lv = x[:, 0].copy()
    lv[::50] = np.nan
    lp = e11.predict_by_fold(e11.fit_level_models(lv, y, row_fold, 5), lv[:, None], row_fold)
    lp10 = e11.predict_by_fold(e11.fit_level_models(lv, y10, row_fold, 5), lv[:, None], row_fold)
    np.testing.assert_allclose(lp10[own], lp[own], rtol=0, atol=1e-9)
    assert np.abs(lp10[~own] - lp[~own]).max() > 1e-3


def test_level_bins_by_hand() -> None:
    """t_level: decile bins of the level, NaN its own bin, ratio of 0.9 quantiles; empty bin 1."""
    lv = np.array([0.0] * 10 + [1.0] * 10 + [np.nan] * 10)
    y = np.concatenate([np.arange(1.0, 11.0), 10.0 * np.arange(1.0, 11.0), np.full(10, 5.0)])
    m = e11.fit_level_models(lv, y, np.ones(30, dtype=int), 1)[0]  # the single model sees every row
    total = float(eo.needed_halfwidth(y, 0.1))  # 27th smallest of 30: 1-4, eleven 5s, 6-9, 10, 10, 20, ..., 70
    assert total == 70.0
    np.testing.assert_allclose(m.predict(np.array([[0.0], [1.0], [np.nan]])), [9.0 / 70, 90.0 / 70, 5.0 / 70])


@needs_data
def test_crossfit_folds_in_deployment(aqi36_cluster1: tuple[object, e11.E11Output]) -> None:
    """In a deployment every sensor's pseudo-units share one fold, and h is floored and positive."""
    _ds, out = aqi36_cluster1
    for base in e11.BASES:
        ex = out.extra[base]
        uf = ex["unit_fold"]
        for a in np.unique(out.prep.unit_sensor):
            assert np.unique(uf[out.prep.unit_sensor == a]).size == 1
        assert set(np.unique(uf)) == set(range(e11.N_FOLDS))
        for key in ("hg_u", "hg_t", "hl_u", "hl_t"):
            assert np.all(ex[key] > 0) and np.all(np.isfinite(ex[key]))
        assert ex["hg_u"].min() == pytest.approx(out.deploy[f"h_floor_gbm_{base}"])


# ----------------------------------------------------------------------------- 5. kappa


def test_kappa_and_evaluate() -> None:
    """kappa = q0 / q for constant w; a time-varying example by hand; w kappa covers at least 90%."""
    rng = np.random.default_rng(stable_seed("e11-test-kappa"))
    err = rng.exponential(1.0, (40, 3))
    keep = rng.random((40, 3)) > 0.2
    q = np.array([1.0, 2.0, np.inf])
    cov, width, isc, n, kappa = e11.evaluate(err, keep, q, 0.1)
    q0 = np.asarray(eo.needed_halfwidth(np.where(keep, err, np.nan).T, 0.1))
    np.testing.assert_array_equal(kappa[:2], q0[:2] / q[:2])
    assert kappa[2] == 0.0 and width[2] == np.inf and np.isnan(isc[2]) and cov[2] == 1.0
    np.testing.assert_array_equal(n, keep.sum(axis=0))
    cov10, isc10, _n10 = e11.e10.coverage_and_score(err, keep, q, 0.1)
    np.testing.assert_array_equal(cov, cov10)
    np.testing.assert_allclose(isc[:2], isc10[:2], rtol=1e-12)
    np.testing.assert_allclose(width[:2], 2.0 * q[:2])

    e = np.arange(1.0, 11.0)[:, None]
    w = np.array([1.0] * 5 + [10.0] * 5)[:, None]
    cov, width, isc, n, kappa = e11.evaluate(e, np.ones((10, 1), dtype=bool), w, 0.1)
    # ratios 1..5 and 0.6..1.0: the 9th smallest is 4
    assert kappa[0] == pytest.approx(4.0) and cov[0] == pytest.approx(0.6) and n[0] == 10
    assert width[0] == pytest.approx(11.0) and isc[0] == pytest.approx(31.0)

    wt = rng.uniform(0.2, 2.0, (40, 3))
    _c, _w, _i, _n, kap = e11.evaluate(err, keep, wt, 0.1)
    cov_k, *_ = e11.evaluate(err, keep, wt * (kap[None, :] * (1 + 1e-12)), 0.1)  # 1e-12: rounding of e / w * w
    assert np.all(cov_k >= 0.9 - 1e-12)
    cov_less, *_ = e11.evaluate(err, keep, wt * (kap[None, :] * (1 - 1e-9)), 0.1)
    assert np.all(cov_less < 0.9)
    none = e11.evaluate(err, np.zeros_like(keep), wt, 0.1)
    assert all(np.isnan(a).all() for a in (none[0], none[1], none[2], none[4]))


# ----------------------------------------------------------------------------- 6. selection rule


def _summary_row(name: str, scheme: str, var: str, nominal: bool, is_ratio: float, need: float,
                 dloc: tuple[float, float, int] = (0.0, 0.0, 30)) -> dict[str, object]:
    """One row of a hand-made cell summary (base KRG); dloc = (mean, CI upper, n) of the location-share difference
    to pac (the lower bound is set to mean - (upper - mean))."""
    mean, hi, n = dloc
    return {"dataset": name, "scheme": scheme, "base": "krg", "variant": var, "nominal": nominal,
            "is_ratio": is_ratio, "loc": 0.9, "loc_diff": mean, "loc_lo": 2 * mean - hi if n >= 2 else np.nan,
            "loc_hi": hi if n >= 2 else np.nan, "loc_n": n, "need_ratio": need}


def test_selection_rule_by_hand() -> None:
    """Filter, geometric means and the 1% rule on a small summary; the traffic cells take no part."""
    cells = [("aqi36", "cluster"), ("aqi36", "isolated"), ("aqi36", "random"), ("aqi437", "cluster"),
             ("aqi437", "isolated"), ("aqi437", "random")]
    g_nom = [True, True, True, False, True, True]
    spec_m = {  # variant: (nominal per cell, IS ratio per cell)
        "g": (g_nom, [1.0] * 6),
        "gamma_global": ([True, True, False, True, True, True], [0.5] * 6),  # fails aqi36 random
        "n_match": ([True] * 6, [0.9, 0.8, 1.0, 1.0, 0.9, 1.0]),
        "ns_match": ([True, True, True, False, True, True], [0.89, 0.8, 1.0, 1.0, 0.9, 1.0]),  # g not nominal there
        "t_gbm": ([True] * 6, [0.95, 0.95, 0.95, 0.95, 0.95, 0.95]),
    }
    ok = (0.01, 0.02, 30)
    spec_p = {  # variant: (location-share difference to pac per cell, needed-width ratio per cell)
        "pac": ([(0.0, 0.0, 30)] * 6, [1.0] * 6),
        # mean below pac in aqi36 cluster but CI upper >= 0: passes
        "pac_n": ([(-0.005, 0.01, 30), ok, ok, ok, ok, ok], [0.9, 0.8, 1.0, 0.85, 0.95, 1.0]),
        # CI upper < 0 in aqi36 isolated: fails; aqi36 random (also < 0) is not checked
        "pac_ns": ([ok, (-0.02, -0.002, 30), (-0.1, -0.05, 30), ok, ok, ok], [0.5] * 6),
        # one paired deployment in aqi437 cluster: fails
        "pac_t": ([ok, ok, ok, (0.02, np.nan, 1), ok, ok], [0.95, 0.8, 1.0, 0.85, 0.95, 1.0]),
    }
    rows = []
    for var, (nom, isr) in spec_m.items():
        rows += [_summary_row(nm, sc, var, b, r, np.nan) for (nm, sc), b, r in zip(cells, nom, isr, strict=True)]
    for var, (dl, need) in spec_p.items():
        rows += [_summary_row(nm, sc, var, True, np.nan, r, d) for (nm, sc), d, r in zip(cells, dl, need,
                                                                                          strict=True)]
    # pac_ns_l4 only in the aqi36 cells: the two aqi437 cells count as failing
    rows += [_summary_row(nm, sc, "pac_ns_l4", True, np.nan, 0.4, ok) for nm, sc in cells[:3]]
    rows.append(_summary_row("metr_la", "cluster", "t_gbm", False, 0.1, np.nan))  # traffic: ignored
    rows.append(_summary_row("metr_la", "cluster", "g", True, 1.0, np.nan))
    rows.append(_summary_row("metr_la", "cluster", "pac", True, np.nan, 1.0))
    rows.append(_summary_row("metr_la", "cluster", "pac_ns", True, np.nan, 0.1, (-0.5, -0.4, 30)))
    tab, m_sel, p_sel = e11.select_variants(pd.DataFrame(rows))
    tab = tab.set_index("variant")
    gm_n = (0.9 * 0.8 * 0.9 * 1.0) ** 0.25  # cluster and isolated cells: aqi36 0.9, 0.8; aqi437 1.0, 0.9
    gm_ns = (0.89 * 0.8 * 0.9 * 1.0) ** 0.25
    assert tab.loc["n_match", "geomean"] == pytest.approx(gm_n) and tab.loc["n_match", "n_cells"] == 4
    assert tab.loc["ns_match", "geomean"] == pytest.approx(gm_ns) and gm_ns < gm_n < gm_ns * 1.01
    assert not tab.loc["gamma_global", "kept"] and tab.loc["gamma_global", "fail"] == 1
    assert tab.loc["gamma_global", "checked"] == 5 and tab.loc["ns_match", "kept"]
    assert tab.loc["t_gbm", "kept"] and tab.loc["t_gbm", "geomean"] == pytest.approx(0.95)
    assert m_sel == "n_match"  # ns_match is better by less than 1%; n_match is simpler
    # PAC filter: environment cluster and isolated cells only (4 here)
    assert tab.loc["pac", "kept"] and tab.loc["pac", "checked"] == 4
    assert tab.loc["pac_n", "kept"] and tab.loc["pac_n", "fail"] == 0 and tab.loc["pac_n", "fail_cells"] == []
    assert not tab.loc["pac_ns", "kept"] and tab.loc["pac_ns", "fail"] == 1 and tab.loc["pac_ns", "checked"] == 4
    (fc,) = tab.loc["pac_ns", "fail_cells"]
    assert (fc.dataset, fc.scheme, fc.base, fc.diff.n) == ("aqi36", "isolated", "krg", 30)
    assert fc.diff.mean == pytest.approx(-0.02) and fc.diff.hi == pytest.approx(-0.002)
    assert not tab.loc["pac_t", "kept"] and tab.loc["pac_t", "fail"] == 1
    assert [(c.dataset, c.scheme, c.diff.n) for c in tab.loc["pac_t", "fail_cells"]] == [("aqi437", "cluster", 1)]
    assert not tab.loc["pac_ns_l4", "kept"] and tab.loc["pac_ns_l4", "fail"] == 2
    assert [c.diff.n for c in tab.loc["pac_ns_l4", "fail_cells"]] == [0, 0]
    assert tab.loc["pac_n", "geomean"] == pytest.approx((0.9 * 0.8 * 0.85 * 0.95) ** 0.25)
    assert tab.loc["pac_t", "geomean"] == pytest.approx((0.95 * 0.8 * 0.85 * 0.95) ** 0.25)
    assert p_sel == "pac_n"  # pac_ns and pac_ns_l4 (narrower) and pac_t are filtered out


def test_selection_in_report(tmp_path: Path) -> None:
    """A synthetic run directory: table 4 of the report names the variants the rule gives by hand."""
    rows = []
    covs = {"g": 0.85, "n_match": 0.92, "t_gbm": 0.95, "pac": 0.97, "pac_n": 0.97}
    iss = {"g": 10.0, "n_match": 8.0, "t_gbm": 9.0, "pac": 12.0, "pac_n": 11.0}
    widths = {"g": 4.0, "n_match": 4.0, "t_gbm": 4.0, "pac": 6.0, "pac_n": 5.0}
    for scheme in ("cluster", "isolated"):
        for dep in (0, 1):
            for s in range(3):
                for var, cv in covs.items():
                    rows.append({"dataset": "aqi36", "scheme": scheme, "deploy": dep, "sensor": s, "base": "krg",
                                 "variant": var, "cov": cv + 0.01 * dep, "width": widths[var],
                                 "is": iss[var], "n_pairs": 10, "q0": 1.0 + s, "kappa": (1.0 + s) * 2 / widths[var],
                                 "mu": np.nan, "log_d1": 0.0, "n_dom": 10, "flag": False, "m": np.nan})
    d = tmp_path / "run"
    d.mkdir()
    pd.DataFrame(rows).to_csv(d / "targets.csv", index=False)
    pd.DataFrame([{"dataset": "aqi36", "scheme": sc, "deploy": k, "n_units": 100, "n_d1_bins": 5,
                   **{f"sec_{s}": 1.0 for s in e11.STAGES}} for sc in ("cluster", "isolated") for k in (0, 1)]
                 ).to_csv(d / "deploy.csv", index=False)
    text = e11.write_report([d], [], [], tmp_path / "rep.md")
    # g is not nominal (85-86%), so the filter checks nothing; IS ratios 0.8 (n_match) and 0.9 (t_gbm)
    # needed width: kappa at rank ceil(0.88 * 3) = 3 is 3 * 2 / width, times the width -> 6 for every variant
    # -> pac_n ratio 1.0 = pac: pac is simpler
    # location share on A: every cov >= 90% -> 1 for pac and pac_n in each deployment; differences 0, CI [0, 0]
    assert "Chosen by the rule: M series `n_match`; PAC series `pac`." in text
    line = next(ln for ln in text.splitlines() if ln.startswith("| M | n_match |"))
    assert [c.strip() for c in line.strip("|").split("|")] == ["M", "n_match", "yes", "0/0", "—", "0.8", "2"]
    line = next(ln for ln in text.splitlines() if ln.startswith("| PAC | pac_n |"))
    assert [c.strip() for c in line.strip("|").split("|")] == ["PAC", "pac_n", "yes", "0/2", "all passed", "1", "2"]


T975_3 = 3.182446305284263  # t quantile 0.975 with 3 degrees of freedom


def test_pac_filter_ci_by_hand() -> None:
    """PAC filter from per-deployment rows: paired differences to pac, t 95% CI by hand, and table 4's text.

    AQI-36 KRG, 4 deployments, pac location shares 0.80, 0.82, 0.78, 0.81.
    * pac_n, cluster: differences -0.01, 0.01, -0.02, 0 -> mean -0.005, sd = sqrt(5e-4 / 3) = 0.0129099,
      upper = -0.005 + 3.18245 * 0.0129099 / 2 = +0.01554 >= 0: passes although its mean is below pac's.
    * pac_t, cluster: differences -0.03, -0.02, -0.04, -0.03 -> mean -0.03, sd = sqrt(2e-4 / 3) = 0.0081650,
      upper = -0.03 + 3.18245 * 0.0081650 / 2 = -0.01701 < 0: fails.
    * pac_ns, cluster: only deployment 0 -> 1 paired deployment: fails.
    * isolated: every variant pac + 0.01 (CI [+0.01, +0.01]): passes; METR-LA (traffic) much lower: ignored.
    """
    pac_loc = [0.80, 0.82, 0.78, 0.81]
    cluster = {"pac": [0.0] * 4, "pac_n": [-0.01, 0.01, -0.02, 0.0], "pac_t": [-0.03, -0.02, -0.04, -0.03],
               "pac_ns": [-0.01]}
    rows = []
    for name, scheme in (("aqi36", "cluster"), ("aqi36", "isolated"), ("metr_la", "cluster")):
        for var, dl in cluster.items():
            for dep in range(4 if var != "pac_ns" or scheme == "isolated" else 1):
                if name == "metr_la":
                    d = 0.0 if var == "pac" else -0.5
                else:
                    d = dl[dep] if scheme == "cluster" else (0.0 if var == "pac" else 0.01)
                rows.append({"dataset": name, "scheme": scheme, "base": "krg", "variant": var, "deploy": dep,
                             "cov": 0.9, "is": 1.0, "a_loc": pac_loc[dep] + d, "a_need": 1.0})
    summary = e11.cell_summary(pd.DataFrame(rows))
    tab, _m_sel, p_sel = e11.select_variants(summary)
    tab = tab.set_index("variant")
    s = summary.set_index(["dataset", "scheme", "variant"])
    half_n = T975_3 * math.sqrt(5e-4 / 3) / 2
    half_t = T975_3 * math.sqrt(2e-4 / 3) / 2
    assert s.loc[("aqi36", "cluster", "pac_n"), "loc_diff"] == pytest.approx(-0.005)
    assert s.loc[("aqi36", "cluster", "pac_n"), "loc_hi"] == pytest.approx(-0.005 + half_n)
    assert -0.005 + half_n == pytest.approx(0.015543, abs=1e-6)
    assert s.loc[("aqi36", "cluster", "pac_t"), "loc_hi"] == pytest.approx(-0.03 + half_t)
    assert -0.03 + half_t == pytest.approx(-0.017008, abs=1e-6)
    assert s.loc[("aqi36", "cluster", "pac_ns"), "loc_n"] == 1
    assert tab.loc["pac_n", "kept"] and tab.loc["pac_n", "checked"] == 2
    assert not tab.loc["pac_t", "kept"] and tab.loc["pac_t", "fail"] == 1
    assert not tab.loc["pac_ns", "kept"] and tab.loc["pac_ns", "fail"] == 1
    assert p_sel == "pac"  # pac and pac_n tie on the needed-width ratio (1.0): pac is simpler
    rows4 = {r[1]: r for r in e11.table4_rows(tab.reset_index())}
    cell = "AQI-36 · cluster · KRG"
    assert rows4["pac_n"][4] == "all passed"
    lo_t = 100 * (-0.03 - half_t)
    assert rows4["pac_t"][4] == f"{cell}: -3.0 [{lo_t:+.1f}, -1.7]" == f"{cell}: -3.0 [-4.3, -1.7]"
    assert rows4["pac_ns"][4] == f"{cell}: deployments 1"


# ----------------------------------------------------------------------------- 7. writing and resuming


@needs_data
def test_resume_equals_one_run(tmp_path: Path) -> None:
    """1 deployment then --resume to 2 equal one run of 2 (targets.csv bytes; deploy.csv without timing)."""
    a, b = tmp_path / "a", tmp_path / "b"
    common = ["--data-dir", str(DATA_DIR), "--datasets", "aqi36", "--schemes", "random"]
    e11.main(["run", "--out-dir", str(a), "--log-file", str(tmp_path / "a.log"), *common, "--deploy-end", "1"])
    e11.main(["run", "--out-dir", str(a), "--log-file", str(tmp_path / "a.log"), *common, "--deploy-end", "2",
              "--resume"])
    e11.main(["run", "--out-dir", str(b), "--log-file", str(tmp_path / "b.log"), *common, "--deploy-end", "2"])
    assert (a / "targets.csv").read_bytes() == (b / "targets.csv").read_bytes()
    da, db = pd.read_csv(a / "deploy.csv"), pd.read_csv(b / "deploy.csv")
    keep = [c for c in da.columns if not (c.startswith("sec_") or c == "load1")]
    assert list(da.columns) == list(db.columns) and len(da) == 2
    assert da[keep].to_csv(index=False, float_format="%.10g") == db[keep].to_csv(index=False, float_format="%.10g")
    assert pd.read_csv(a / "failures.csv").empty
    assert not list(a.glob("*.tmp"))
    assert (a / "config.json").exists() and list(a.glob("config.resume_*.json"))
