"""Tests of code/e17_fampool.py (the fam pool: other administrative units as pseudo-deployments). No experiment.

1. fam_masks on hand-made units: one mask per other unit in unit order, sorted, the stored field dtypes copied, type
   "cluster", within 0..n-1, fracs |M| / |O|, n_clusters -1; a mask outside O or leaving fewer than k + 1 context
   sensors raises.
2. On the real 2023 data (skipped without data/ or the base splits): make-splits of AURN into a new directory equals
   the committed splits/admin_fam_20261112 file by content; a non-empty --out-dir is refused.
3. The committed splits/admin_fam_20261112 against its base splits/admin_20261111, every dataset and deployment: T, f,
   K, xm equal the base; n_masks = kept units - 1; every full mask is exactly the sensors of another kept unit (in
   order), holds no sensor of T and none of an excluded unit; every mask leaves >= k + 1 context sensors; read back
   through e12_splits.install, e7_common.deployment and e7_common.gamma_masks return the stored values; meta.json
   records the counts and the sha256 of the written files.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e17_fampool.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import e7_common as ec
import e12_splits as es
import e13_admin as ea
import e17_fampool as ef

DATA = ROOT / "data"
BASE = ROOT / "splits" / "admin_20261111"
FAM = ROOT / "splits" / "admin_fam_20261112"
CLUSTER = ec.MASK_TYPES.index("cluster")


def _like() -> ec.GammaMasks:
    return ec.GammaMasks(masks=(np.array([1, 2], dtype=np.int64),), types=np.zeros(1, dtype=np.int64),
                         within=np.zeros(1, dtype=np.int64), fracs=np.zeros(1), n_clusters=np.zeros(1, dtype=np.int64))


def _units() -> list[ea.AdminUnit]:
    sens = [[0, 1, 2], [5, 3], [7, 8, 9, 10], [12, 11, 13]]
    return [ea.AdminUnit("region", f"u{k}", np.sort(np.array(s, dtype=np.int64))) for k, s in enumerate(sens)]


# ----------------------------------------------------------------------------- 1 fam_masks


def test_fam_masks_fields() -> None:
    units = _units()
    t = units[1].sensors
    obs = np.setdiff1d(np.arange(30), t)
    g = ef.fam_masks(units, 1, obs, 3, _like())
    assert len(g) == 3
    assert [m.tolist() for m in g.masks] == [[0, 1, 2], [7, 8, 9, 10], [11, 12, 13]]
    assert all(m.dtype == np.int64 for m in g.masks)
    assert g.types.tolist() == [CLUSTER] * 3 and g.types.dtype == np.int64
    assert g.within.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(g.fracs, np.array([3, 4, 3]) / obs.size)
    assert g.n_clusters.tolist() == [-1, -1, -1]
    assert list(g.type_names()) == ["cluster"] * 3


def test_fam_masks_rejects() -> None:
    units = _units()
    obs = np.setdiff1d(np.arange(30), units[0].sensors)
    with pytest.raises(ValueError, match="outside O"):
        ef.fam_masks(units, 0, np.setdiff1d(obs, [8]), 3, _like())
    small_obs = np.setdiff1d(np.arange(16), units[0].sensors)  # 13 observed; unit u2 leaves 9 < k + 1 = 11
    with pytest.raises(ValueError, match="k \\+ 1"):
        ef.fam_masks(units, 0, small_obs, 10, _like())


# ----------------------------------------------------------------------------- 2 generation on real data


def _need(*paths: Path) -> None:
    for p in paths:
        if not p.exists():
            pytest.skip(f"{p} not present")


def test_make_splits_matches_committed(tmp_path: Path) -> None:
    _need(DATA / "clean" / "aurn_pm25.npz", BASE / "admin_units.csv", FAM / "meta.json")
    out = tmp_path / "fam"
    written = ef.make_splits(DATA, BASE, out, ["aurn_pm25"])
    assert [p.name for p in written] == ["splits_aurn_pm25_cluster_1000-1012.npz"]
    assert (out / "admin_units.csv").read_bytes() == (BASE / "admin_units.csv").read_bytes()
    new = es.load_splits(out, ["aurn_pm25"])
    old = es.load_splits(FAM, ["aurn_pm25"])
    assert new.keys() == old.keys()
    for key, recs in new.items():
        assert sorted(recs) == sorted(old[key])
        assert all(es._same_record(recs[i], old[key][i]) for i in recs)
    with pytest.raises(FileExistsError):
        ef.make_splits(DATA, BASE, out, ["aurn_pm25"])
    assert ef.main(["make-splits", "--data-dir", str(DATA), "--base-splits-dir", str(BASE), "--out-dir",
                    str(out)]) == 2


# ----------------------------------------------------------------------------- 3 the committed fam splits


@pytest.mark.parametrize("name", list(ea.ADMIN_DATASETS))
def test_committed_fam_splits(name: str) -> None:
    _need(DATA / "clean" / f"{name}.npz", BASE / "admin_units.csv", FAM / "meta.json")
    kept, excluded = ea.admin_units(DATA, name)
    excl = np.concatenate([u.sensors for u in excluded]) if excluded else np.zeros(0, dtype=np.int64)
    fam = es.load_splits(FAM, [name])[(name, ea.ADMIN_SCHEME)]
    base = es.load_splits(BASE, [name])[(name, ea.ADMIN_SCHEME)]
    assert sorted(fam) == sorted(base) == list(range(ea.ADMIN_BASE, ea.ADMIN_BASE + len(kept)))
    k1 = es.cfg_e11().k + 1
    meta = json.loads((FAM / "meta.json").read_text())["datasets"][name]
    info = {d["deploy"]: d for d in meta["deployments"]}
    for j, unit in enumerate(kept):
        i = ea.ADMIN_BASE + j
        r, b = fam[i], base[i]
        n = r["n_sensors"]
        np.testing.assert_array_equal(r["T"], b["T"])
        np.testing.assert_array_equal(r["T"], unit.sensors)
        assert r["f"] == b["f"] and r["K"] == b["K"] and n == b["n_sensors"]
        assert es._gamma_equal(r["xm"], b["xm"])
        g = r["full"]
        others = [u for k, u in enumerate(kept) if k != j]
        assert len(g) == len(kept) - 1 == info[i]["n_masks"]
        assert int(g.sizes().sum()) == info[i]["n_pseudo_units"] == sum(u.sensors.size for u in others)
        for m, u in zip(g.masks, others, strict=True):
            np.testing.assert_array_equal(m, u.sensors)
            assert m.dtype == b["full"].masks[0].dtype
        allm = np.concatenate(g.masks)
        assert not np.isin(allm, r["T"]).any() and not np.isin(allm, excl).any()
        assert np.unique(allm).size == allm.size
        o = n - r["T"].size
        assert (o - g.sizes() >= k1).all()
        assert (g.types == CLUSTER).all() and g.types.dtype == b["full"].types.dtype
        np.testing.assert_array_equal(g.within, np.arange(len(g)))
        np.testing.assert_array_equal(g.fracs, g.sizes() / o)
        assert (g.n_clusters == -1).all()
    assert meta["npz_sha256"] == es._sha256(FAM / meta["npz"])


def test_install_reads_fam() -> None:
    _need(FAM / "meta.json")
    name = "aurn_pm25"
    stored = es.load_splits(FAM, [name])[(name, ea.ADMIN_SCHEME)]
    n = next(iter(stored.values()))["n_sensors"]
    ds = SimpleNamespace(name=name, values=np.zeros((1, n)))
    restore = es.install(FAM)
    try:
        for i, rec in stored.items():
            unobs, obs, f, kc = ec.deployment(ds, ea.ADMIN_SCHEME, i, None)
            np.testing.assert_array_equal(unobs, rec["T"])
            assert f == rec["f"] and kc == rec["K"]
            g = ec.gamma_masks(ds, obs, es.cfg_e11(), (name, ea.ADMIN_SCHEME, i))
            assert es._gamma_equal(g, rec["full"])
            sensor_u, mask_u = ec.unit_index(g)
            assert sensor_u.size == int(g.sizes().sum()) and mask_u.max() == len(g) - 1
            xm = ec.gamma_masks(ds, obs, es.cfg_e11(), (name, ea.ADMIN_SCHEME, i), exclude_type=ea.ADMIN_SCHEME)
            assert es._gamma_equal(xm, rec["xm"])
    finally:
        restore()
    assert ec.gamma_masks is es._ORIG["gamma_masks"]
