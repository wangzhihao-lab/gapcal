"""Tests of code/e12_ours.py.

Fast (synthetic):
1. scaled_halfwidths: global quantile x unit scale x location factor x time scale, checked against hand values;
   matched quantiles by hand; global = matched with every row for every target.
2. loo_masks: one sorted single-sensor mask per observed sensor, units in O order.
3. g_sc / t_gbm_sc (matched_split_q, scaled_halfwidths(pooled=True)): quantiles and half-widths by hand; not above
   ours_m_batch when every unit has the same number of valid pairs; -1 padding of m_idx and NaN scores handled as
   ours_m_batch does (same unit set).

Slow (real AQI-36 data and the frozen cloud splits; run with E12_SLOW=1, about 6 minutes):
4. AQI-36 cluster #30 with the splits of splits/cloud_c9i_20261111: run_one returns the 14 E11 rows of
   e11_dev.run_deployment unchanged; fit_scale on t_gbm's target and folds reproduces hg_u and hg_t bit for bit;
   scaled_halfwidths with prep.m_idx reproduces t_gbm, with the global index gives gam_nt_global; loo_global is the
   global quantile of the leave-one-out scores; the leave-one-out scores equal pool b of the cheap group;
   g_sc and t_gbm_sc are present with finite half-widths, and the 14 E11 rows and the 7 earlier ablation rows equal,
   value for value, the same deployment in runs/_e12_ours_dryrun_20261111_054611/dry_aqi36 (written before the two
   variants were added).

Run from the project root:
    .venv/bin/python -m pytest code/tests/test_e12_ours.py -q            (fast only)
    E12_SLOW=1 .venv/bin/python -m pytest code/tests/test_e12_ours.py -q (fast and slow)
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e7_ours as eo
import e10_local as e10
import e11_dev as e11
import e12_ours as e12
import e12_splits as es
from uk_gate1 import stable_seed

logger = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
SPLITS = ROOT / "splits" / "cloud_c9i_20261111"
DRYRUN_AQI36 = ROOT / "runs" / "_e12_ours_dryrun_20261111_054611" / "dry_aqi36" / "targets.csv"
EARLIER_ABLATION = (*e12.ABLATION_VARIANTS, *e12.SC_VARIANTS)
CFG = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
slow = pytest.mark.skipif(
    os.environ.get("E12_SLOW") != "1" or not (DATA_DIR / "clean" / "aqi36.npz").exists() or not SPLITS.exists(),
    reason="slow real-data test: set E12_SLOW=1 (needs data/clean/aqi36.npz and the frozen splits)")


# ----------------------------------------------------------------------------- 1. composition by hand


def test_scaled_global_by_hand() -> None:
    """norm = s / scale_u = [[1, 2], [3, 2], [2.5, 3]]: weights 1/8, cumulative 0.5 first reached at 2.5."""
    s = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    scale_u = np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 2.0]])
    assert e12.global_q(s / scale_u, 0.5) == 2.5
    pre_t = np.array([1.0, 2.0])
    scale_t = np.array([[1.0, 1.0], [3.0, 0.5]])
    w = e12.scaled_halfwidths(s, scale_u, None, pre_t, scale_t, alpha=0.5)
    np.testing.assert_array_equal(w, [[2.5, 5.0], [7.5, 2.5]])
    w_const = e12.scaled_halfwidths(s, None, None, np.ones(2), None, alpha=0.5)
    # raw scores 1..6, weights 1/8: cumulative 0.5 at the 4th smallest = 4
    np.testing.assert_array_equal(w_const, [4.0, 4.0])


def test_scaled_matched_by_hand() -> None:
    """Target 0 matched to units 0, 1 (values 1, 2, 3, 2; weight 1/6): q = 2; target 1 to unit 2 (2.5, 3; 1/4): 3."""
    s = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    scale_u = np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 2.0]])
    idx = np.array([[0, 1], [2, -1]])
    scale_t = np.array([[1.0, 2.0], [4.0, 1.0], [0.5, 0.5]])
    w = e12.scaled_halfwidths(s, scale_u, idx, np.array([1.0, 10.0]), scale_t, alpha=0.5)
    np.testing.assert_array_equal(w, [[2.0, 60.0], [8.0, 30.0], [1.0, 15.0]])


def test_global_equals_match_on_all_rows() -> None:
    """Global and matched differ only in the index set (random NaN-holed scores)."""
    rng = np.random.default_rng(0)
    s = rng.gamma(2.0, size=(40, 30))
    s[rng.random(s.shape) < 0.2] = np.nan
    scale_u = rng.uniform(0.5, 2.0, size=s.shape)
    pre = rng.uniform(0.5, 2.0, size=3)
    scale_t = rng.uniform(0.5, 2.0, size=(7, 3))
    all_rows = np.tile(np.arange(40), (3, 1))
    a = e12.scaled_halfwidths(s, scale_u, None, pre, scale_t)
    b = e12.scaled_halfwidths(s, scale_u, all_rows, pre, scale_t)
    np.testing.assert_array_equal(a, b)
    assert e12.global_q(s) == float(eo.ours_m(s, e12.ALPHA))


def test_pooled_split_vs_unit_weighted() -> None:
    """Equal-size units: split rank ceil((n+1)0.9) vs the unit-weighted level 0.9 (K+1)/K with the atom."""
    s = np.arange(1.0, 31.0).reshape(3, 10)  # K = 3 units, n = 30 pairs
    assert e12.pooled_split_q(s, 0.25) == 24.0  # rank ceil(31 * 0.75) = 24
    # weights 1/40 each, atom 1/4: cumulative 0.75 at the 30th value
    assert e12.global_q(s, 0.25) == 30.0
    s[0, :5] = np.nan
    assert e12.pooled_split_q(s, 0.25) == 25.0  # 25 pairs 6..30: rank ceil(26 * 0.75) = 20 -> 25


def test_loo_masks() -> None:
    obs = np.array([2, 5, 7, 11])
    gm = e12.loo_masks(obs)
    sensor, mask = ec.unit_index(gm)
    np.testing.assert_array_equal(sensor, obs)
    np.testing.assert_array_equal(mask, np.arange(4))
    assert len(gm) == 4 and all(m.size == 1 and m.dtype.kind == "i" for m in gm.masks)
    np.testing.assert_array_equal(gm.n_clusters, -1)


# ----------------------------------------------------------------------------- 3. g_sc and t_gbm_sc

S3 = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]])
IDX3 = np.array([[0, 1, -1], [2, -1, -1]])


def test_g_sc_by_hand() -> None:
    """Target 0: units 0, 1 (1..8), rank ceil(9 * 0.5) = 5 -> 5; target 1: unit 2 (9..12), rank ceil(2.5) = 3 -> 11.

    ours_m (weights 1/12 and 1/8 plus the atom) needs cumulative 0.5: the 6th of 1..8 = 6 and the 4th of 9..12 = 12.
    """
    np.testing.assert_array_equal(e12.matched_split_q(S3, IDX3, 0.5), [5.0, 11.0])
    np.testing.assert_array_equal(e12.scaled_halfwidths(S3, None, IDX3, np.ones(2), None, 0.5, pooled=True),
                                  [5.0, 11.0])
    np.testing.assert_array_equal(eo.ours_m_batch(S3, IDX3, 0.5), [6.0, 12.0])


def test_t_gbm_sc_by_hand() -> None:
    """norm = s / scale_u = [[1, 2, 3, 4], [2.5, 3, 3.5, 4], [18, 20, 22, 24]].

    Target 0: 1, 2, 2.5, 3, 3, 3.5, 4, 4, rank 5 -> q = 3 (ours_m: 6th -> 3.5); target 1: 18..24, rank 3 -> 22 (ours_m
    24). w = (q * pre) * scale_t with pre = (2, 0.5): (6, 11) times the rows of scale_t.
    """
    scale_u = np.repeat(np.array([[1.0], [2.0], [0.5]]), 4, axis=1)
    pre = np.array([2.0, 0.5])
    scale_t = np.array([[1.0, 2.0], [0.5, 1.0]])
    np.testing.assert_array_equal(e12.matched_split_q(S3 / scale_u, IDX3, 0.5), [3.0, 22.0])
    w = e12.scaled_halfwidths(S3, scale_u, IDX3, pre, scale_t, 0.5, pooled=True)
    np.testing.assert_array_equal(w, [[6.0, 22.0], [3.0, 11.0]])
    np.testing.assert_array_equal(e12.scaled_halfwidths(S3, scale_u, IDX3, pre, scale_t, 0.5),
                                  [[7.0, 24.0], [3.5, 12.0]])


def test_matched_split_not_above_ours_m_balanced() -> None:
    """Same number n of valid pairs per unit: rank ceil(0.9 (K n + 1)) <= ceil(0.9 (K + 1) n), so q_sc <= q_M."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        n_units, n_times, n_valid, k = 60, 25, int(rng.integers(1, 26)), int(rng.integers(1, 40))
        s = rng.gamma(2.0, size=(n_units, n_times))
        for u in range(n_units):  # n_valid valid pairs in every unit, NaN elsewhere
            s[u, rng.permutation(n_times)[n_valid:]] = np.nan
        idx = np.full((8, k), -1)
        for v in range(8):
            m = int(rng.integers(1, k + 1))
            idx[v, :m] = rng.choice(n_units, size=m, replace=False)
        q_sc, q_m = e12.matched_split_q(s, idx), eo.ours_m_batch(s, idx, e12.ALPHA)
        assert (q_sc <= q_m).all(), (q_sc, q_m)
        sh = e12.scaled_halfwidths(s, None, idx, np.ones(8), None, pooled=True)
        np.testing.assert_array_equal(sh, q_sc)


def test_matched_split_padding() -> None:
    """-1 entries are dropped as in ours_m_batch: padding changes nothing; a row of only -1 gives inf in both."""
    rng = np.random.default_rng(2)
    s = rng.gamma(2.0, size=(30, 40))
    rows = [rng.choice(30, size=m, replace=False) for m in (25, 12, 30, 1)]
    idx = np.full((5, 30), -1)
    for v, r in enumerate(rows):
        idx[v, : r.size] = r
    q = e12.matched_split_q(s, idx)
    for v, r in enumerate(rows):
        assert q[v] == e12.pooled_split_q(s[r])
        assert q[v] == e12.matched_split_q(s, r[None, :])[0]
    assert np.isinf(q[4]) and np.isinf(eo.ours_m_batch(s, idx, e12.ALPHA)[4])
    # extra padding columns change nothing (ours_m_batch neither)
    wide = np.hstack([idx, np.full((5, 7), -1)])
    np.testing.assert_array_equal(e12.matched_split_q(s, wide), q)
    np.testing.assert_array_equal(eo.ours_m_batch(s, wide, e12.ALPHA), eo.ours_m_batch(s, idx, e12.ALPHA))


def test_matched_split_nan() -> None:
    """NaN scores add no pair; a unit with no valid score drops out, as it drops out of K in ours_m.

    Units 0 (1, 3, 4), 1 (all NaN), 2 (5..8): 7 pairs, rank ceil(8 * 0.5) = 4 -> 5. ours_m: K = 2, weights 1/9 and
    1/12; cumulative 0.5 reached at 6.
    """
    s = np.array([[1.0, np.nan, 3.0, 4.0], [np.nan] * 4, [5.0, 6.0, 7.0, 8.0]])
    idx = np.array([[0, 1, 2]])
    assert e12.matched_split_q(s, idx, 0.5)[0] == 5.0
    assert e12.matched_split_q(s, np.array([[0, 2]]), 0.5)[0] == 5.0
    assert eo.ours_m_batch(s, idx, 0.5)[0] == 6.0
    assert eo.ours_m_batch(s, np.array([[0, 2]]), 0.5)[0] == 6.0
    w = e12.scaled_halfwidths(s, np.full(s.shape, 2.0), idx, np.array([3.0]), np.array([[1.0], [10.0]]), 0.5,
                              pooled=True)
    np.testing.assert_array_equal(w, [[7.5], [75.0]])


# ----------------------------------------------------------------------------- 4. real deployment


@pytest.fixture(scope="module")
def aqi36_cluster30() -> Iterator[dict[str, Any]]:
    """AQI-36 cluster #30 on the frozen cloud splits: E11 output, ablation and pool-b check."""
    restore = es.install(SPLITS)
    try:
        with threadpool_limits(limits=1):
            ds = e11.e10.load_dataset(DATA_DIR, "aqi36", CFG)
            out = e11.run_deployment(ds, "cluster", 30, CFG, keep_prepared=True)
            ab = e12.ablation(ds, out, CFG)
            assert out.prep is not None
            chk = e12.scp_b_check(ds, out.prep, CFG, ab.loo_scores)
            rows, _row = e12.run_one(ds, "cluster", 30, CFG)
            yield {"ds": ds, "out": out, "ab": ab, "chk": chk, "rows": rows}
    finally:
        restore()


@slow
def test_e11_rows_unchanged(aqi36_cluster30: dict[str, Any]) -> None:
    out, rows = aqi36_cluster30["out"], aqi36_cluster30["rows"]
    old = rows[rows["variant"].isin(e11.VARIANTS)].reset_index(drop=True)
    assert len(old) == len(out.targets)
    assert old.equals(out.targets.reset_index(drop=True))
    new = rows[rows["variant"].isin(e12.OUTPUT_VARIANTS)]
    assert set(new["variant"]) == set(e12.OUTPUT_VARIANTS) and set(new["base"]) == set(e11.BASES)
    assert len(new) == len(e12.OUTPUT_VARIANTS) * len(e11.BASES) * out.prep.unobs.size
    assert len(rows) == len(old) + len(new)


@slow
def test_fit_scale_reproduces_t_gbm(aqi36_cluster30: dict[str, Any]) -> None:
    ds, out = aqi36_cluster30["ds"], aqi36_cluster30["out"]
    prep, extra = out.prep, out.extra
    name, sch, dep = prep.key
    for base in e11.BASES:
        ex = extra[base]
        seed = stable_seed("e11-gbm", name, sch, dep, base)
        rng = np.random.default_rng(seed)
        fold = e11.sensor_folds(np.unique(prep.unit_sensor), ds.dist.shape[0], e11.N_FOLDS, rng)[prep.unit_sensor]
        np.testing.assert_array_equal(fold, ex["unit_fold"])
        es_u = np.exp(ex["mus_u"])
        fit = e12.fit_scale(prep.kept.scores[base].astype(np.float64) / es_u[:, None], extra["feats_u"],
                            prep.phi_u[:, 0], float(prep.kept.eps), fold, extra["h_fit"], extra["h_cal"],
                            extra["x_t"], seed, rng)
        np.testing.assert_array_equal(fit.h_u, ex["hg_u"])
        np.testing.assert_array_equal(fit.h_t, ex["hg_t"])
        s_half = prep.kept.scores[base][:, extra["h_cal"]].astype(np.float64)
        w_m = e12.scaled_halfwidths(s_half, es_u[:, None] * ex["hg_u"], prep.m_idx, np.exp(ex["mus_t"]), ex["hg_t"])
        np.testing.assert_array_equal(w_m, ex["w"]["t_gbm"])
        w_g = e12.scaled_halfwidths(s_half, es_u[:, None] * ex["hg_u"], None, np.exp(ex["mus_t"]), ex["hg_t"])
        np.testing.assert_array_equal(w_g, aqi36_cluster30["ab"].w[base]["gam_nt_global"])


@slow
def test_ablation_values_sane(aqi36_cluster30: dict[str, Any]) -> None:
    ab, out = aqi36_cluster30["ab"], aqi36_cluster30["out"]
    t = ab.targets
    assert np.isfinite(t["cov"]).all() and (t["cov"] > 0.5).all()
    assert np.isfinite(t["is"]).all() and (t["width"] > 0).all()
    for base in e11.BASES:
        assert ab.w[base]["loo_global"][0] == e12.global_q(ab.loo_scores[base])
        assert ab.w[base]["gam_t_match"].shape == out.extra[base]["hg_t"].shape
    np.testing.assert_array_equal(ab.loo_sensor, out.prep.obs)


@slow
def test_loo_scores_equal_pool_b(aqi36_cluster30: dict[str, Any]) -> None:
    chk = aqi36_cluster30["chk"]
    logger.info("scp_b check: %s", chk)
    for base in e11.BASES:
        assert chk[f"scpb_valid_mismatch_{base}"] == 0
        assert chk[f"scpb_n_pool_{base}"] == chk[f"scpb_n_loo_{base}"]
        assert chk[f"scpb_max_rel_{base}"] < 1e-6
        # SCP-b's formula on our scores is SCP-b (float32 scores); loo_global (unit weights + atom) is larger
        sc = aqi36_cluster30["ab"].w[base]["loo_global_sc"][0]
        assert sc == chk[f"scpb_q_loo_split_{base}"]
        assert abs(sc - chk[f"scpb_q_{base}"]) <= 1e-6 * chk[f"scpb_q_{base}"]
        assert aqi36_cluster30["ab"].w[base]["loo_global"][0] == chk[f"scpb_q_loo_global_{base}"]


def _csv_round_trip(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """The frame as e12_ours writes it (e10_local.write_outputs, the same call and float format) and pandas reads it
    back.

    Args:
        df: Rows of targets.csv.
        out_dir: Empty directory for targets.csv and failures.csv.

    Returns:
        targets.csv read back with pandas defaults.
    """
    e10.write_outputs(out_dir, [df], [], [])
    return pd.read_csv(out_dir / "targets.csv")


@slow
def test_match_sc_variants(aqi36_cluster30: dict[str, Any]) -> None:
    ab, out = aqi36_cluster30["ab"], aqi36_cluster30["out"]
    nt = out.prep.unobs.size
    t = ab.targets
    for base in e11.BASES:
        w_g, w_t = ab.w[base]["g_sc"], ab.w[base]["t_gbm_sc"]
        assert w_g.shape == (nt,) and w_t.shape == out.extra[base]["hg_t"].shape
        assert np.isfinite(w_g).all() and np.isfinite(w_t).all() and (w_g > 0).all() and (w_t > 0).all()
        logger.info("%s: median g_sc / g %.4f, t_gbm_sc / t_gbm %.4f", base,
                    float(np.median(w_g / out.extra[base]["w"]["g"])),
                    float(np.median(w_t / out.extra[base]["w"]["t_gbm"])))
    new = t[t["variant"].isin(e12.MATCH_SC_VARIANTS)]
    assert len(new) == len(e12.MATCH_SC_VARIANTS) * len(e11.BASES) * nt
    assert np.isfinite(new["width"]).all() and np.isfinite(new["is"]).all()


@pytest.mark.skipif(not DRYRUN_AQI36.exists(), reason="dry-run targets.csv not found")
@slow
def test_earlier_rows_equal_dryrun(aqi36_cluster30: dict[str, Any], tmp_path: Path) -> None:
    """The 14 E11 rows and the 7 earlier ablation rows equal the dry run's (written before g_sc and t_gbm_sc)."""
    keep = (*e11.VARIANTS, *EARLIER_ABLATION)
    old = pd.read_csv(DRYRUN_AQI36)
    old = old[(old["dataset"] == "aqi36") & (old["scheme"] == "cluster") & (old["deploy"] == 30)]
    assert set(old["variant"]) == set(keep)
    rows = aqi36_cluster30["rows"]
    new = _csv_round_trip(rows[rows["variant"].isin(keep)].reset_index(drop=True), tmp_path)
    old = old.reset_index(drop=True)
    assert len(new) == len(old) == len(keep) * len(e11.BASES) * aqi36_cluster30["out"].prep.unobs.size
    pd.testing.assert_frame_equal(new, old, check_exact=True, check_dtype=False)
