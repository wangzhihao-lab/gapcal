"""Tests of code/e12_splits.py on real AQI-36 data (first 3 deployments of each scheme).

1. dump -> install: ec.deployment and ec.gamma_masks (with and without exclude_type) return exactly the original
   values and dtypes; restore brings the originals back.
2. Errors: missing deployment, obs mismatch, unsupported exclude_type, no overwrite of an existing dump.
3. verify gives all zeros and exit code 0 on the fresh dump (and writes the TSV), counts an altered cluster mask in
   full_members / full_cluster (exit code 3), a one-ulp fracs change only in full_fracs_lastbit (exit code 0), and
   an altered T member in T_members (exit code 3).
4. e7_assumptions.prepare_deployment (AQI-36 random #0, as e11_dev.py:685) runs after install and its unobs and
   obs match the file.

Run from the project root: .venv/bin/python -m pytest code/tests/test_e12_splits.py -q
"""

from __future__ import annotations

import logging
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_assumptions as ea
import e7_common as ec
import e10_local as e10
import e12_splits as es

logger = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
SCHEMES = ("random", "cluster", "isolated")
N_DEP = 3
needs_data = pytest.mark.skipif(not (DATA_DIR / "clean" / "aqi36.npz").exists(), reason="data/clean/aqi36.npz missing")


@pytest.fixture(scope="module")
def dumped(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """AQI-36, three schemes, deployments 0-2."""
    out = tmp_path_factory.mktemp("splits")
    es.dump(DATA_DIR, out, ["aqi36"], list(SCHEMES), 0, N_DEP)
    return out


@pytest.fixture(scope="module")
def ds() -> object:
    """AQI-36 dataset."""
    return e10.load_dataset(DATA_DIR, "aqi36", es.cfg_e11())


def _assert_gamma_same(a: ec.GammaMasks, b: ec.GammaMasks) -> None:
    assert len(a.masks) == len(b.masks)
    for x, y in zip(a.masks, b.masks):
        assert x.dtype == y.dtype and np.array_equal(x, y)
    for f in es.GAMMA_FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        assert x.dtype == y.dtype and np.array_equal(x, y), f


@needs_data
def test_install_matches_originals(dumped: Path, ds: object) -> None:
    """Values and dtypes of the readers equal those of the original functions; restore works."""
    cfg = es.cfg_e11()
    orig_dep, orig_gam = ec.deployment, ec.gamma_masks
    with threadpool_limits(limits=1):
        ref = {(s, i): es.compute_one(ds, s, i, cfg) for s in SCHEMES for i in range(N_DEP)}
    restore = es.install(dumped)
    try:
        assert ec.deployment is not orig_dep and ec.gamma_masks is not orig_gam
        for (s, i), r in ref.items():
            t, o, f, k = ec.deployment(ds, s, i, cfg)
            assert t.dtype == r["T"].dtype and np.array_equal(t, r["T"])
            assert o.dtype == r["O"].dtype and np.array_equal(o, r["O"])
            assert type(f) is type(r["f"]) and f == r["f"]
            assert type(k) is type(r["K"]) and k == r["K"]
            _assert_gamma_same(ec.gamma_masks(ds, o, cfg, ("aqi36", s, i)), r["full"])
            _assert_gamma_same(ec.gamma_masks(ds, o, cfg, ("aqi36", s, i), exclude_type=s), r["xm"])
    finally:
        restore()
    assert ec.deployment is orig_dep and ec.gamma_masks is orig_gam


@needs_data
def test_errors(dumped: Path, ds: object) -> None:
    """Missing deployment, obs mismatch, unsupported exclude_type, no overwrite."""
    cfg = es.cfg_e11()
    restore = es.install(dumped)
    try:
        with pytest.raises(KeyError, match="#3"):
            ec.deployment(ds, "random", N_DEP, cfg)
        _t, o, _f, _k = ec.deployment(ds, "random", 0, cfg)
        with pytest.raises(RuntimeError, match="obs differs"):
            ec.gamma_masks(ds, o[1:], cfg, ("aqi36", "random", 0))
        with pytest.raises(ValueError, match="exclude_type"):
            ec.gamma_masks(ds, o, cfg, ("aqi36", "random", 0), exclude_type="cluster")
        with pytest.raises(KeyError):
            ec.gamma_masks(ds, o, cfg, ("aqi36", "random", N_DEP))
    finally:
        restore()
    before = {p.name: p.stat().st_mtime_ns for p in dumped.iterdir()}
    with pytest.raises(FileExistsError):
        es.dump(DATA_DIR, dumped, ["aqi36"], ["random"], 0, N_DEP)
    assert {p.name: p.stat().st_mtime_ns for p in dumped.iterdir()} == before


def _altered_copy(src: Path, dst: Path, scheme: str, alter: Callable[[dict[str, np.ndarray]], None]) -> Path:
    """Copy a splits directory and apply `alter` to the arrays of one scheme's file."""
    shutil.copytree(src, dst)
    p = dst / f"splits_aqi36_{scheme}_0000-{N_DEP:04d}.npz"
    with np.load(p) as z:
        arr = {k: z[k].copy() for k in z.files}
    alter(arr)
    p.unlink()
    with open(p, "wb") as fh:
        np.savez_compressed(fh, **arr)
    return dst


def _first_of_type(arr: dict[str, np.ndarray], t: str) -> int:
    return int(np.flatnonzero(arr["full_types"] == ec.MASK_TYPES.index(t))[0])


def _row(rows: list[dict[str, Any]], scheme: str) -> dict[str, Any]:
    return next(r for r in rows if r["scheme"] == scheme)


def _zero(row: dict[str, Any], skip: tuple[str, ...] = ()) -> bool:
    return all(row[c] == 0 for c in es.VERIFY_COLS[3:] if c != "full_cluster_masks" and c not in skip)


@needs_data
def test_verify(dumped: Path, tmp_path: Path) -> None:
    """All zeros on the fresh dump (TSV written); a changed cluster mask is detected (exit code 3)."""
    out = tmp_path / "t.tsv"
    assert es.main(["verify", "--data-dir", str(DATA_DIR), "--splits-dir", str(dumped), "--out", str(out)]) == 0
    lines = out.read_text().splitlines()
    assert lines[0].split("\t") == list(es.VERIFY_COLS) and len(lines) == 4
    rows, ok = es.verify(DATA_DIR, dumped)
    assert ok and len(rows) == 3 and all(r["n"] == N_DEP and _zero(r) for r in rows)

    def alter(arr: dict[str, np.ndarray]) -> None:
        pos = int(arr["full_mask_off"][_first_of_type(arr, "cluster")])
        arr["full_mask_concat"][pos] = (arr["full_mask_concat"][pos] + 1) % int(arr["n_sensors"])

    bad = _altered_copy(dumped, tmp_path / "bad", "cluster", alter)
    rows, ok = es.verify(DATA_DIR, bad)
    assert not ok
    row = _row(rows, "cluster")
    assert row["full_members"] == 1 and row["full_cluster"] == 1
    assert _zero(row, skip=("full_members", "full_cluster"))
    n_cluster = int(row["full_cluster_masks"].split("/")[1])
    assert row["full_cluster_masks"] == f"1/{n_cluster}" and n_cluster > 0
    assert es.main(["verify", "--data-dir", str(DATA_DIR), "--splits-dir", str(bad)]) == 3


@needs_data
def test_verify_fracs_lastbit(dumped: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A one-ulp change of one fracs value counts only in full_fracs_lastbit; exit code 0."""

    def alter(arr: dict[str, np.ndarray]) -> None:
        j = _first_of_type(arr, "random")
        arr["full_fracs"][j] = np.nextafter(arr["full_fracs"][j], np.inf)

    bad = _altered_copy(dumped, tmp_path / "ulp", "random", alter)
    rows, ok = es.verify(DATA_DIR, bad)
    assert ok
    row = _row(rows, "random")
    assert row["full_fracs_lastbit"] == 1 and _zero(row, skip=("full_fracs_lastbit",))
    assert all(_zero(r) for r in rows if r["scheme"] != "random")
    capsys.readouterr()
    assert es.main(["verify", "--data-dir", str(DATA_DIR), "--splits-dir", str(bad)]) == 0
    assert "last-bit" in capsys.readouterr().out


@needs_data
def test_verify_T_member(dumped: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A changed member of T gives T_members = 1, its deployment listed, exit code 3."""

    def alter(arr: dict[str, np.ndarray]) -> None:
        t0 = arr["T_concat"][arr["T_off"][0]:arr["T_off"][1]]
        free = np.setdiff1d(np.arange(int(arr["n_sensors"])), t0)
        arr["T_concat"][arr["T_off"][0]] = free[0]

    bad = _altered_copy(dumped, tmp_path / "T", "isolated", alter)
    rows, ok = es.verify(DATA_DIR, bad)
    assert not ok
    row = _row(rows, "isolated")
    assert row["T_members"] == 1 and row["_T_ids"] == [0]
    capsys.readouterr()
    assert es.main(["verify", "--data-dir", str(DATA_DIR), "--splits-dir", str(bad)]) == 3
    assert "T_members differ: aqi36 isolated: 0" in capsys.readouterr().out


@needs_data
def test_prepare_deployment_after_install(dumped: Path, ds: object) -> None:
    """prepare_deployment runs on the stored splits; unobs and obs are those of the file."""
    cfg = es.cfg_e11()
    rec = es.load_splits(dumped)[("aqi36", "random")][0]
    restore = es.install(dumped)
    try:
        with threadpool_limits(limits=1):
            prep = ea.prepare_deployment(ds, "random", 0, cfg, keep_arrays=True, keep_scores=True)
    finally:
        restore()
    assert np.array_equal(prep.unobs, rec["T"])
    assert np.array_equal(prep.obs, np.setdiff1d(np.arange(ds.values.shape[1]), rec["T"]))
