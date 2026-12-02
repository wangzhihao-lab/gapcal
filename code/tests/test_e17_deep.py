"""Tests of code/e17_deep.py, cloud/make_jobs_e17_deep.py and cloud/check_chunk_e17deep.py.

Fast (synthetic inputs, no network, no data):
1. Constants: E17_VARIANTS are e17_dev's f01 and O names, E13_VARIANTS are e13_deep.VARIANTS; the checker reads the
   same lists with ast.
2. unit_folds: "sensor" is the first draw of the e11-gbm generator (t_gbm's folds, as e13_deep.calibrate and
   e11_dev.run_deployment); "mask" puts every pseudo-unit of a mask in one fold and equals e17_dev.mask_folds.
3. e17_widths on synthetic calibration inputs: f01 half-widths equal fit_scale + scaled_halfwidths recomputed by
   hand, h_floor_f01 = ScaleFit.floor, floors non-decreasing, every O half-width >= f01 pointwise, O coverage >= f01,
   the eight rows per target; both fold rules run.
4. run_deployment: e13_deep.run_deployment runs unchanged, the inputs of its calibrate are kept, the e13 rows come
   after the e17 rows, and e13_deep.calibrate is restored, also when the run raises.
5. compare_dirs: identical text gives no difference; one changed cell is counted; timing and memory columns ignored.
6. Job list: cells, classes, probe chunks, --fold-by mask only on fam, the checker in every command, admin ranges
   against admin_units.csv.
7. The checker on a synthetic chunk: complete passes; an O row below f01, a missing variant, a wrong fold_by or
   an unpinned IGNNK file fail.

Slow (E17_SLOW=1; real AQI-36 data, frozen splits, KRG's inputs, about 2 minutes):
8. e17_widths on KRG's four inputs (e13_deep.krg_reference, E7's per-time sampling) reproduces value for value the
   KRG f01 and O rows that code/e17_dev.py wrote for AQI-36 cluster #30 (runs/_e17_accept_v2_20261112_044718; both
   through the same CSV writer, %.10g), and, with fold_by mask, the unrounded rows of e17_dev.run_one(..., "mask")
   computed in the test.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e17_deep.py -q
    E17_SLOW=1 .venv/bin/python -I -m pytest code/tests/test_e17_deep.py -q -s
"""

from __future__ import annotations

import csv
import dataclasses
import itertools
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _d in (ROOT / "code", ROOT / "cloud"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import check_chunk_e17deep as ck
import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_ours as e12
import e12_splits as es
import e13_deep as e13
import e17_deep as ed
import e17_dev as e17
import make_jobs_e17_deep as mk
from uk_gate1 import stable_seed

DATA_DIR = ROOT / "data"
SPLITS = ROOT / "splits" / "cloud_c9i_20261111"
REF_V2 = ROOT / "runs" / "_e17_accept_v2_20261112_044718" / "aqi36_c30" / "targets.csv"
slow = pytest.mark.skipif(
    os.environ.get("E17_SLOW") != "1" or not (DATA_DIR / "clean" / "aqi36.npz").exists() or not SPLITS.exists(),
    reason="slow real-data test: set E17_SLOW=1 (needs data/clean/aqi36.npz and the frozen splits)")


# ----------------------------------------------------------------------------- synthetic inputs


@dataclass
class FakeDs:
    """The attributes of a Dataset that e17_widths and the stub run read."""

    name: str
    dist: np.ndarray


def _captured(seed: int = 0, n_sens: int = 40, n_obs: int = 30, n_t: int = 6, n_cal: int = 96,
              n_test: int = 72) -> tuple[FakeDs, ed.Captured]:
    """Synthetic calibration inputs: 15 masks of 2 observed sensors, scores growing with the context level."""
    rng = np.random.default_rng(seed)
    obs, unobs = np.arange(n_obs), np.arange(n_obs, n_obs + n_t)
    masks_l = tuple(np.array([2 * k, 2 * k + 1]) for k in range(n_obs // 2))
    masks = ec.GammaMasks(masks=masks_l, types=np.zeros(len(masks_l), dtype=int),
                          within=np.arange(len(masks_l)), fracs=np.full(len(masks_l), 0.05),
                          n_clusters=np.full(len(masks_l), -1))
    unit_sensor, _ = ec.unit_index(masks)
    n_u = unit_sensor.size
    level = rng.lognormal(3.0, 0.6, size=(n_u, n_cal)).astype(np.float32)
    spread = rng.lognormal(1.0, 0.5, size=(n_u, n_cal)).astype(np.float32)
    change = rng.lognormal(0.5, 0.5, size=(n_u, n_cal)).astype(np.float32)
    s = (0.3 * level * rng.lognormal(0.0, 0.5, size=(n_u, n_cal))).astype(np.float32)
    s[rng.random(s.shape) < 0.05] = np.nan
    log_d1_u = rng.normal(2.0, 0.3, size=n_u)
    lt, st_, vt = (rng.lognormal(m, 0.6, size=(n_t, n_test)) for m in (3.0, 1.0, 0.5))
    log_d1_t = rng.normal(2.5, 0.3, size=n_t)
    x_t = e11.feature_matrix(lt, st_, vt, log_d1_t[:, None], 1.0)
    abs_err = (0.3 * lt.T * rng.lognormal(0.2, 0.6, size=(n_test, n_t)))
    keep = rng.random((n_test, n_t)) > 0.05
    abs_err = np.where(keep, abs_err, np.nan)
    phi_t = np.column_stack([log_d1_t, rng.normal(size=(n_t, 2))])
    geo = e13.Geometry(key=("fake", "cluster", 7), unobs=unobs, obs=obs, frac=0.2, k_clusters=-1,
                       ts_train=np.arange(10), eps=1.0, masks=masks, phi_u=np.column_stack([log_d1_u,
                       rng.normal(size=(n_u, 2))]), z_u=rng.normal(size=(n_u, 3)), unit_sensor=unit_sensor,
                       phi_t=phi_t, z_t=rng.normal(size=(n_t, 3)),
                       m_idx=np.stack([rng.permutation(n_u)[:12] for _ in range(n_t)]),
                       n_dom=np.full(n_t, 50), flag=np.zeros(n_t, dtype=bool))
    h_fit = np.arange(0, n_cal // 2)
    h_cal = np.arange(n_cal // 2, n_cal)
    times = e13.TimeScheme(name="blocks", ts_cal=np.arange(n_cal), ts_test=np.arange(n_cal, n_cal + n_test),
                           h_fit=h_fit, h_cal=h_cal, cal_blocks=np.zeros(0, dtype=int),
                           test_blocks=np.zeros(0, dtype=int))
    feats = e13.Features(feats_u=(level, spread, change), x_t=x_t, log_d1_u=log_d1_u,
                         feats_loo=(level[:n_obs], spread[:n_obs], change[:n_obs]), log_d1_loo=log_d1_u[:n_obs],
                         loo_sensor=obs)
    scores = e13.BaseScores(s_gamma=s, s_loo=s[:n_obs], abs_err=abs_err, keep=keep)
    return FakeDs(name="fake", dist=np.ones((n_sens, n_sens))), ed.Captured(geo=geo, times=times, feats=feats,
                                                                            scores=scores)


# ----------------------------------------------------------------------------- 1, 2: constants and folds


def test_constants() -> None:
    assert ed.E17_VARIANTS == (*e17.phi_variants((0.01,)), *e17.o_variants())
    assert ed.E13_VARIANTS == e13.VARIANTS
    assert ed.OUTPUT_VARIANTS == (*ed.E17_VARIANTS, *ed.E13_VARIANTS)
    assert ed.BASE == e13.BASE
    base, variants = ck.expected()
    assert base == ed.BASE and variants == ed.OUTPUT_VARIANTS


def test_unit_folds() -> None:
    ds, cap = _captured()
    geo = cap.geo
    name, sch, dep = geo.key
    rng = np.random.default_rng(stable_seed("e11-gbm", name, sch, dep, "ignnk"))
    want = e11.sensor_folds(np.unique(geo.unit_sensor), ds.dist.shape[0], e11.N_FOLDS, rng)[geo.unit_sensor]
    np.testing.assert_array_equal(ed.unit_folds(geo, ds.dist.shape[0], "ignnk", "sensor"), want)
    fm = ed.unit_folds(geo, ds.dist.shape[0], "ignnk", "mask")
    _, mask_u = ec.unit_index(geo.masks)
    for k in range(len(geo.masks)):
        assert len(set(fm[mask_u == k])) == 1
    np.testing.assert_array_equal(fm, e17.mask_folds(mask_u, len(geo.masks), e11.N_FOLDS,
                                                     stable_seed("e17-fold-mask", name, sch, dep)))
    assert set(fm) == set(range(e11.N_FOLDS))
    with pytest.raises(ValueError):
        ed.unit_folds(geo, ds.dist.shape[0], "ignnk", "unit")


# ----------------------------------------------------------------------------- 3: the e17 rows


@pytest.mark.parametrize("fold_by", ["sensor", "mask"])
def test_e17_widths_synthetic(fold_by: str) -> None:
    ds, cap = _captured(1)
    res = ed.e17_widths(ds, cap, "ignnk", fold_by)  # type: ignore[arg-type]
    geo, times, feats, scores = cap.geo, cap.times, cap.feats, cap.scores
    name, sch, dep = geo.key
    seed = stable_seed("e12-gbm-raw", name, sch, dep, "ignnk")
    raw = e12.fit_scale(scores.s_gamma, feats.feats_u, feats.log_d1_u, geo.eps,
                        ed.unit_folds(geo, ds.dist.shape[0], "ignnk", fold_by), times.h_fit, times.h_cal, feats.x_t,
                        seed, np.random.default_rng(seed))
    s_half = scores.s_gamma[:, times.h_cal].astype(np.float64)
    ones = np.ones(geo.unobs.size)
    np.testing.assert_array_equal(res.w["gam_t_global_f01"], e12.scaled_halfwidths(s_half, raw.h_u, None, ones,
                                                                                    raw.h_t))
    np.testing.assert_array_equal(res.w["gam_t_match_f01"], e12.scaled_halfwidths(s_half, raw.h_u, geo.m_idx, ones,
                                                                                   raw.h_t))
    rec = res.record
    assert rec["h_floor_f01_ignnk"] == raw.floor == rec["h_floor_raw_ignnk"]
    floors = [rec[f"h_floor_f{e17.phi_tag(p)}_ignnk"] for p in ed.FLOOR_PHIS]
    assert all(b >= a > 0 for a, b in itertools.pairwise(floors))
    assert floors[-1] > floors[0]
    assert rec["fold_by"] == fold_by
    t = res.targets
    assert list(t.columns) == list(e11.TARGET_COLUMNS)
    assert len(t) == len(ed.E17_VARIANTS) * geo.unobs.size and set(t["variant"]) == set(ed.E17_VARIANTS)
    assert t["mu"].isna().all() and (t["base"] == "ignnk").all()
    for cal in ("global", "match"):
        f01 = t[t["variant"] == f"gam_t_{cal}_f01"].set_index("sensor")
        for p in e17.O_PHIS:
            var = f"gam_t_{cal}_o{e17.phi_tag(p)}"
            assert (res.w[var] >= res.w[f"gam_t_{cal}_f01"]).all()
            o = t[t["variant"] == var].set_index("sensor")
            assert (o["width"] >= f01["width"]).all() and (o["cov"] >= f01["cov"]).all()
        assert np.isfinite(f01["cov"]).all() and np.isfinite(f01["width"]).all()
    big = t[t["variant"] == "gam_t_global_o75"]["width"].sum()
    assert big > t[t["variant"] == "gam_t_global_f01"]["width"].sum()


# ----------------------------------------------------------------------------- 4: run_deployment


def _fake_calibrated(cap: ed.Captured) -> e13.Calibrated:
    nt = cap.geo.unobs.size
    rows = pd.DataFrame({c: np.zeros(nt) for c in e11.TARGET_COLUMNS})
    frames = [rows.assign(dataset="fake", scheme="cluster", deploy=7, sensor=cap.geo.unobs, base="ignnk", variant=v)
              for v in e13.VARIANTS]
    return e13.Calibrated(targets=pd.concat(frames, ignore_index=True)[list(e11.TARGET_COLUMNS)], w={}, record={},
                          sec={})


def test_run_deployment_wraps_and_restores(monkeypatch: pytest.MonkeyPatch) -> None:
    ds, cap = _captured(2)
    calls: list[str] = []

    def fake_calibrate(ds_: object, geo: e13.Geometry, times: e13.TimeScheme, feats: e13.Features,
                       scores: e13.BaseScores, base: str) -> e13.Calibrated:
        calls.append(base)
        return _fake_calibrated(cap)

    def fake_run(ds_: object, scheme: str, i: int, cfg: object, bb: object) -> tuple[pd.DataFrame, dict[str, object]]:
        cal = e13.calibrate(ds_, cap.geo, cap.times, cap.feats, cap.scores, e13.BASE)
        return cal.targets, {"dataset": "fake", "scheme": scheme, "deploy": i, "n_masks": len(cap.geo.masks)}

    monkeypatch.setattr(e13, "calibrate", fake_calibrate)
    monkeypatch.setattr(e13, "run_deployment", fake_run)
    t, row = ed.run_deployment(ds, "cluster", 7, ec.E7Config(), None, "mask")  # type: ignore[arg-type]
    assert calls == ["ignnk"] and e13.calibrate is fake_calibrate
    assert list(dict.fromkeys(t["variant"])) == list(ed.OUTPUT_VARIANTS)
    assert row["fold_by"] == "mask" and row["n_masks"] == len(cap.geo.masks) and "sec_e17_gbm_raw" in row

    def failing_run(*args: object) -> tuple[pd.DataFrame, dict[str, object]]:
        raise RuntimeError("boom")

    monkeypatch.setattr(e13, "run_deployment", failing_run)
    with pytest.raises(RuntimeError, match="boom"):
        ed.run_deployment(ds, "cluster", 7, ec.E7Config(), None)  # type: ignore[arg-type]
    assert e13.calibrate is fake_calibrate


# ----------------------------------------------------------------------------- 5: compare


def test_compare_dirs(tmp_path: Path) -> None:
    new, old = tmp_path / "new", tmp_path / "old"
    for d in (new, old):
        d.mkdir()
    tg = pd.DataFrame({"dataset": "a", "scheme": "cluster", "deploy": 1, "sensor": [3, 4], "base": "ignnk",
                       "variant": "g", "cov": [0.9, 0.8]})
    extra = tg.assign(variant="gam_t_global_f01", cov=[0.1, 0.2])
    pd.concat([extra, tg]).to_csv(new / "targets.csv", index=False)
    tg.to_csv(old / "targets.csv", index=False)
    pd.DataFrame({"dataset": ["a"], "scheme": ["cluster"], "deploy": [1], "x": [1.5], "sec_total": [3.0],
                  "peak_rss_mb": [10.0], "fold_by": ["sensor"]}).to_csv(new / "deploy.csv", index=False)
    pd.DataFrame({"dataset": ["a"], "scheme": ["cluster"], "deploy": [1], "x": [1.5], "sec_total": [9.0],
                  "peak_rss_mb": [20.0]}).to_csv(old / "deploy.csv", index=False)
    res = ed.compare_dirs(new, old)
    assert res["targets.csv"]["rows_diff"] == 0 and res["targets.csv"]["rows_new"] == 2
    assert res["deploy.csv"]["rows_diff"] == 0 and res["deploy.csv"]["cols_compared"] == 4
    tg.assign(cov=[0.9, 0.7]).to_csv(old / "targets.csv", index=False)
    assert ed.compare_dirs(new, old)["targets.csv"]["cells_diff"] == 1


# ----------------------------------------------------------------------------- 6: job list


def test_job_list() -> None:
    jobs = mk.make_jobs()
    assert sum(j.end - j.start for j in jobs) == 180
    per = {s: sum(j.end - j.start for j in jobs if j.split == s) for s in mk.SPLITS}
    assert per == {"frozen": 100, "admin": 40, "fam": 40}
    assert {j.cls for j in jobs} == {"e17deep_aqi437", "e17deep_aqi36", "e17deepfam_aqi437"}
    probes = [j for j in jobs if j.probe]
    assert len(probes) == 6 and jobs[: len(probes)] == probes
    assert all(j.end - j.start == 1 for j in probes)
    assert {(j.split, j.scheme) for j in probes} == {("frozen", "cluster"), ("fam", "cluster")}
    for j in jobs:
        cmd = j.command()
        assert cmd.count("--fold-by mask") == (2 if j.split == "fam" else 0)
        assert f"--splits-dir {mk.SPLITS[j.split]}" in cmd and "cloud/check_chunk_e17deep.py" in cmd
        assert "code/e17_deep.py run" in cmd and "${POOL_RESUME:-}" in cmd
        assert j.out_dir == f"runs/e17_deep/{j.split}/{j.block}"
        assert j.log_file == f"logs/e17_deep_{j.split}_{j.block}.log"
        assert j.line().split("\t")[:2] == [j.name, j.cls]
        assert 1 <= j.end - j.start <= mk.PER_CHUNK
    covered = {(j.split, j.dataset, j.scheme, i) for j in jobs for i in range(j.start, j.end)}
    assert covered == {(c[0], c[1], c[2], i) for c in mk.CELLS for i in range(c[3], c[4])}
    assert mk.check_admin(mk.CELLS) == []
    assert mk.check_admin([("fam", "aqi437", "cluster", 1000, 1041)])
    small = mk.make_jobs(["aqi36"], limit_per_cell=1)
    assert [j.end - j.start for j in small] == [1, 1, 1]
    with pytest.raises(ValueError):
        mk.make_jobs(["aurn_pm25"])


# ----------------------------------------------------------------------------- 7: checker


def _write_chunk(out: Path, fold_by: str, pinned: bool = True) -> pd.DataFrame:
    """A complete synthetic chunk (deployment 7 of fake / cluster) as e17_deep writes it."""
    ds, cap = _captured(3)
    res = ed.e17_widths(ds, cap, "ignnk", fold_by)  # type: ignore[arg-type]
    t = pd.concat([res.targets, _fake_calibrated(cap).targets], ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    e10.write_outputs(out, [t], [{"dataset": "fake", "scheme": "cluster", "deploy": 7, **res.record}], [])
    sha = "ab" * 32
    cfg = {"e17deep": {"fold_by": fold_by, "external": {"sha256": sha, "sha256_pinned": sha if pinned else "cd"}},
           "environment": {"torch_threads": 1, "thread_pools": "openmp:1"}}
    (out / "config.json").write_text(json.dumps(cfg))
    return t


@pytest.mark.parametrize("fold_by", ["sensor", "mask"])
def test_checker(tmp_path: Path, fold_by: str) -> None:
    out = tmp_path / "chunk"
    t = _write_chunk(out, fold_by)
    problems, notes = ck.check(out, "fake", "cluster", 7, 8, fold_by)
    assert problems == [] and notes == []
    other = "mask" if fold_by == "sensor" else "sensor"
    assert len(ck.check(out, "fake", "cluster", 7, 8, other)[0]) == 2  # config.json and deploy.csv
    assert ck.check(out, "fake", "cluster", 7, 9, fold_by)[0]
    bad = t.copy()
    sel = bad.index[bad["variant"] == "gam_t_match_o50"][0]
    bad.loc[sel, "width"] = bad.loc[sel, "width"] * 0.5
    bad.to_csv(out / "targets.csv", index=False)
    assert any("O rows below f01" in p for p in ck.check(out, "fake", "cluster", 7, 8, fold_by)[0])
    t[t["variant"] != "t_gbm"].to_csv(out / "targets.csv", index=False)
    assert any("lacks 1" in p for p in ck.check(out, "fake", "cluster", 7, 8, fold_by)[0])
    _write_chunk(out, fold_by, pinned=False)
    assert any("sha256" in p for p in ck.check(out, "fake", "cluster", 7, 8, fold_by)[0])
    with (out / "failures.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([["dataset", "scheme", "deploy", "error"], ["fake", "cluster", 7, "x"]])
    assert any("failures.csv" in p for p in ck.check(out, "fake", "cluster", 7, 8, fold_by)[0])


# ----------------------------------------------------------------------------- 8: slow, KRG cross-check


@pytest.fixture
def frozen() -> Iterator[None]:
    restore = es.install(SPLITS)
    try:
        yield
    finally:
        restore()


@slow
def test_krg_matches_e17_dev(frozen: None, tmp_path: Path) -> None:
    from threadpoolctl import threadpool_limits

    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    with threadpool_limits(limits=1):
        ds = e10.load_dataset(DATA_DIR, "aqi36", cfg)
        geo, times, scores, _prep = e13.krg_reference(ds, "cluster", 30, cfg, "krg")
        cap = ed.Captured(geo=geo, times=times, feats=e13.context_inputs(ds, geo, times, cfg), scores=scores)
        mine = {fb: ed.e17_widths(ds, cap, "krg", fb).targets for fb in ("sensor", "mask")}
        ref_mask, _row = e17.run_one(ds, "cluster", 30, cfg, "mask")
    key = ["sensor", "variant"]
    cols = ["cov", "width", "is", "n_pairs", "q0", "kappa", "log_d1", "n_dom"]
    if REF_V2.exists():
        ref = pd.read_csv(REF_V2)
        ref = ref[(ref["base"] == "krg") & ref["variant"].isin(ed.E17_VARIANTS)]
        # as written: the same writer (e10_local.write_outputs, float_format %.10g), then the text read back
        e10.write_outputs(tmp_path, [mine["sensor"]], [{"dataset": "aqi36", "scheme": "cluster", "deploy": 30}], [])
        a = pd.read_csv(tmp_path / "targets.csv").sort_values(key).reset_index(drop=True)
        b = ref.sort_values(key).reset_index(drop=True)
        assert len(a) == len(b) == len(ed.E17_VARIANTS) * geo.unobs.size
        for c in cols:
            np.testing.assert_array_equal(a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float), err_msg=c)
    rm = ref_mask[(ref_mask["base"] == "krg") & ref_mask["variant"].isin(ed.E17_VARIANTS)]
    a = mine["mask"].sort_values(key).reset_index(drop=True)
    b = rm.sort_values(key).reset_index(drop=True)
    assert len(a) == len(b)
    for c in cols:
        np.testing.assert_array_equal(a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float), err_msg=c)
