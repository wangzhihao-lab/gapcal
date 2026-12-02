"""Tests of code/e18_pool_index.py on hand-made geometry.

1. Line geometry of test_e12_deficit_index (sensors x = 0, 1, 3, 6, 10 observed, 8 and 20 targets, r_sph 2.5,
   Gamma_geo = masks {0, 1}, {6, 10} with unit configurations (3, 10, 0), (2, 9, 1), (3, 6, 0), (7, 10, 0)).
   Gamma_fam = the single mask {6, 10}: its units are the last two Gamma units, so z-bar_fam is the mean of their
   standardised rows; the n_r component is (0 - 0.25) / sqrt(3/16) exactly.
2. Index by hand: one deployment, targets z = (1, 0, 0) and (3, 0, 0), b = (2, 0, 0), z-bar_loo = (-1, 0, 0),
   z-bar_geo = 0, z-bar_fam = (1, 0, 0): loo deltas 4, 8 (mean 6); geo 2, 6 (mean 4); fam 0, 4 (mean 2).
3. Summaries: loo means 1, 2, 3 and fam means 0, 0.5, 1: paired fam - loo = -1, -1.5, -2 (mean -1.5,
   half-width t_0.975,2 * 0.5 / sqrt 3).
4. scope_geometry on splits files written to a temporary directory; a T that differs between the two files raises.

Run from the project root: .venv/bin/python -m pytest code/tests/test_e18_pool_index.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e12_splits as es
import e18_pool_index as epi

X = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 8.0, 20.0])
OBS = np.arange(5)
UNOBS = np.array([5, 6])


def _ds() -> SimpleNamespace:
    return SimpleNamespace(dist=np.abs(X[:, None] - X[None, :]), r_sph=2.5, road=None)


def _gamma(masks: list[list[int]]) -> ec.GammaMasks:
    n = len(masks)
    return ec.GammaMasks(masks=tuple(np.array(m, dtype=np.int64) for m in masks), types=np.zeros(n, dtype=np.int64),
                         within=np.arange(n, dtype=np.int64), fracs=np.full(n, 0.4),
                         n_clusters=np.full(n, -1, dtype=np.int64))


def test_pool_z_by_hand() -> None:
    pz = epi.pool_z(_ds(), OBS, UNOBS, _gamma([[0, 1], [3, 4]]), _gamma([[3, 4]]), es.cfg_e11())
    assert (pz.n_geo, pz.n_fam) == (4, 2)
    z_u = (pz.dz.phi_u - pz.dz.mean) / pz.dz.std
    np.testing.assert_allclose(pz.zbar_fam, z_u[2:4].mean(axis=0), rtol=1e-12)
    assert pz.zbar_fam[2] == pytest.approx(-0.25 / np.sqrt(3.0 / 16.0))
    np.testing.assert_allclose(pz.dz.zbar_gam, 0.0, atol=1e-12)


def test_deploy_table_by_hand() -> None:
    key = {"dataset": "aqs_pm25", "scheme": "cluster", "deploy": 1000}
    geo = pd.DataFrame({**key, "sensor": [5, 6], "z1": [1.0, 3.0], "z2": 0.0, "z3": 0.0})
    gdep = pd.DataFrame([{**key, "n_tgt": 2, "n_loo": 5, "n_geo": 4, "n_fam": 2,
                          "zl1": -1.0, "zl2": 0.0, "zl3": 0.0, "zg1": 0.0, "zg2": 0.0, "zg3": 0.0,
                          "zf1": 1.0, "zf2": 0.0, "zf3": 0.0, "zt1": 2.0, "zt2": 0.0, "zt3": 0.0}])
    med = pd.DataFrame([{"dataset": "aqs_pm25", "base": b, "n_dep": 1, "b1": 2.0, "b2": 0.0, "b3": 0.0}
                        for b in ("krg", "lr")])
    t = epi.deploy_table(geo, gdep, med)
    assert len(t) == 2
    r = t[t["base"] == "krg"].iloc[0]
    assert (r["loo_mean"], r["geo_mean"], r["fam_mean"]) == pytest.approx((6.0, 4.0, 2.0))
    assert (r["loo_median"], r["fam_p90"]) == pytest.approx((6.0, 0.0 + 0.9 * 4.0))


def test_summaries_by_hand() -> None:
    tab = pd.DataFrame({"label": "L", "dataset": "d", "base": "krg", "deploy": [0, 1, 2],
                        "loo_mean": [1.0, 2.0, 3.0], "geo_mean": [-1.0, 0.0, 1.0], "fam_mean": [0.0, 0.5, 1.0]})
    s = epi.summary_table(tab).iloc[0]
    assert s["n_dep"] == 3
    assert s["loo >0 (%)"] == 1.0 and s["geo >0 (%)"] == pytest.approx(1 / 3) and s["fam >0 (%)"] == pytest.approx(2 / 3)
    half = stats.t.ppf(0.975, 2) * 1.0 / np.sqrt(3)
    assert s["loo mean [95% CI]"] == f"{2.0:+.3f} [{2.0 - half:+.3f}, {2.0 + half:+.3f}]"
    p = epi.paired_table(tab).iloc[0]
    half = stats.t.ppf(0.975, 2) * 0.5 / np.sqrt(3)
    assert p["fam - loo mean [95% CI]"] == f"{-1.5:+.3f} [{-1.5 - half:+.3f}, {-1.5 + half:+.3f}]"
    assert (p["median"], p["min"], p["max"]) == (-1.5, -2.0, -1.0)


def test_self_check() -> None:
    tab = pd.DataFrame({"dataset": "d", "deploy": [1, 2], "base": "krg", "loo_mean": [0.1, 0.2], "n_tgt": [3, 4]})
    ref = pd.DataFrame({"dataset": "d", "deploy": [1, 2], "base": "krg", "delta_mean": [0.1000004, 0.2],
                        "n_targets": [3, 5]})
    ck = epi.self_check(tab, ref)
    assert ck["n_matched"] == 2 and ck["max_abs_diff"] == pytest.approx(4e-7) and ck["n_tgt_mismatch"] == 1


def _write(dirp: Path, t_list: list[np.ndarray], full: list[ec.GammaMasks]) -> None:
    dirp.mkdir()
    recs = [{"T": t, "f": 0.3, "K": 1, "full": g, "xm": g} for t, g in zip(t_list, full, strict=True)]
    arr = es._pack(recs, [1000 + j for j in range(len(recs))], X.size)
    np.savez(dirp / es._name("splits", "toy", "cluster", 1000, 1000 + len(recs), "npz"), **arr)


def test_scope_geometry(tmp_path: Path) -> None:
    t = [UNOBS.astype(np.int64)]
    _write(tmp_path / "geo", t, [_gamma([[0, 1], [3, 4]])])
    _write(tmp_path / "fam", t, [_gamma([[3, 4]])])
    sc = epi.Scope("toy", tmp_path, tmp_path / "geo", tmp_path / "fam", ("toy",), tmp_path / "ref.csv")
    geo, gdep = epi.scope_geometry(sc, loader=lambda _d, _n: _ds())
    assert list(geo["sensor"]) == [5, 6]
    r = gdep.iloc[0]
    assert (r["deploy"], r["n_tgt"], r["n_loo"], r["n_geo"], r["n_fam"]) == (1000, 2, 5, 4, 2)
    assert r["zf3"] == pytest.approx(-0.25 / np.sqrt(3.0 / 16.0))
    assert r["zt1"] == pytest.approx(geo["z1"].mean())

    _write(tmp_path / "fam2", [np.array([4, 6], dtype=np.int64)], [_gamma([[2, 3]])])
    bad = epi.Scope("toy", tmp_path, tmp_path / "geo", tmp_path / "fam2", ("toy",), tmp_path / "ref.csv")
    with pytest.raises(RuntimeError, match="T differs"):
        epi.scope_geometry(bad, loader=lambda _d, _n: _ds())
