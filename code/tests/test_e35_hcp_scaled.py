"""Tests of code/e35_hcp_scaled.py: sigma_OK of the pseudo-units against a dense solve, edge cases, equality with the
existing score path, the sigma_OK := 1 self-check, a whole deployment on a toy network, xcheck, the job list.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e35_hcp_scaled.py -q
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.linalg

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e10_local as e10
import e11_vs_opponents as vo
import e12_ours as e12o
import e17_dev as ed
import e35_hcp_scaled as hs
from uk_core import neighbour_table
from uk_gate1 import Dataset

COV = ec.CovParams(sigma2=2.0, phi_km=30.0, tau2=0.5)
REF_COV = ec.CovParams(sigma2=3.123456789012345, phi_km=47.77777777777778, tau2=0.3141592653589793)
CFG = dataclasses.replace(ec.E7Config(), k_krig=6, k_krig_search=10, krig_systems=7, krig_rows=50)
JITTER = 1e-10
N_T = 80
TARGETS = np.arange(8)


def _dataset(xy: np.ndarray, values: np.ndarray, valid: np.ndarray, name: str = "toy") -> Dataset:
    """A Dataset with Euclidean distances (km) between the given points."""
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    return Dataset(name=name, values=values, valid=valid, dist=dist, xy=xy, r_sph=10.0, road=None, road_dir=None,
                   r_road=None, road_cap_km=None)


def _toy(n: int = 40, n_t: int = N_T, seed: int = 0, missing: float = 0.25) -> Dataset:
    """Random network with a spatial trend and missing readings; target 1 sits on context sensor 20."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0.0, 100.0, (n, 2))
    xy[1] = xy[20]
    values = rng.normal(20.0, 5.0, (n_t, n)) + 0.1 * xy[:, 0][None, :]
    valid = rng.random((n_t, n)) > missing
    return _dataset(xy, values, valid)


def _masks(obs: np.ndarray, size: int = 3, n_masks: int = 10) -> ec.GammaMasks:
    """n_masks disjoint masks of `size` consecutive observed sensors (a fam-like pool: every unit in one mask)."""
    ms = tuple(np.sort(obs[k * size:(k + 1) * size]) for k in range(n_masks))
    n = len(ms)
    return ec.GammaMasks(masks=ms, types=np.zeros(n, dtype=int), within=np.arange(n), fracs=np.full(n, 0.1),
                         n_clusters=np.full(n, -1))


def _obs(ds: Dataset) -> np.ndarray:
    return np.setdiff1d(np.arange(ds.values.shape[1]), TARGETS)


def _dense(ds: Dataset, target: int, t: int, nb: np.ndarray, cov: ec.CovParams, k: int
           ) -> tuple[float, float] | None:
    """(prediction, sigma2_OK) of one (target, time) from a dense bordered solve with KRG's jitter; None without a
    valid neighbour. sigma2_OK is also checked against the quadratic form (sigma2 + tau2) - 2 w'c + w'Cw."""
    used = [int(j) for j in nb if ds.valid[t, j]][:k]
    if not used:
        return None
    c_mat = cov.matrix(ds.dist[np.ix_(used, used)])
    c_mat[np.diag_indices_from(c_mat)] += JITTER * (cov.sigma2 + cov.tau2)
    c = cov.cross(ds.dist[target, used])
    m = len(used)
    a = np.zeros((m + 1, m + 1))
    a[:m, :m], a[:m, m], a[m, :m] = c_mat, 1.0, 1.0
    sol = np.linalg.solve(a, np.r_[c, 1.0])
    w, mu = sol[:m], sol[m]
    c0 = cov.sigma2 + cov.tau2
    var = float(c0 - w @ c - mu)
    assert abs(var - float(c0 - 2.0 * w @ c + w @ c_mat @ w)) <= 1e-10
    return float(w @ ds.values[t, used]), var


@pytest.fixture(scope="module")
def toy() -> Dataset:
    return _toy()


# ----------------------------------------------------------------------------- sigma_OK of the pseudo-units


def test_unit_variance_matches_dense(toy: Dataset) -> None:
    """sigma2_OK of every valid (pseudo-unit, time) equals a dense solve on the context O minus M_k (1e-10); the score
    is the float32 |y - f| of that prediction; invalid pairs have NaN score and NaN variance."""
    obs = _obs(toy)
    masks = _masks(obs)
    ts = np.arange(30, 60)
    uk = hs.unit_kriging(toy, obs, masks, ts, ec._krige_table(toy, COV, CFG), CFG)
    sensor_u, mask_u = ec.unit_index(masks)
    assert uk.scores.dtype == np.float32 and uk.scores.shape == uk.var.shape == (sensor_u.size, ts.size)
    n_checked = 0
    for u, (a, k) in enumerate(zip(sensor_u, mask_u, strict=True)):
        ctx = np.setdiff1d(obs, masks.masks[k])
        nb = neighbour_table(toy.dist, np.array([a]), ctx, CFG.k_krig_search).idx[0]
        near = neighbour_table(toy.dist, np.array([a]), ctx, CFG.k_search).idx[0]
        for j, t in enumerate(ts):
            ref = _dense(toy, int(a), int(t), nb, COV, CFG.k_krig)
            valid = bool(toy.valid[t, a]) and bool(toy.valid[t, near].any())
            if ref is None or not valid:
                assert np.isnan(uk.scores[u, j]) and np.isnan(uk.var[u, j])
                continue
            assert abs(uk.var[u, j] - ref[1]) <= 1e-10
            assert uk.scores[u, j] == pytest.approx(abs(toy.values[t, a] - ref[0]), rel=1e-6, abs=1e-6)
            n_checked += 1
    assert n_checked > 0.4 * sensor_u.size * ts.size


def test_unit_scores_equal_unit_residuals(toy: Dataset) -> None:
    """The scores equal e7_common.unit_residuals' KRG residuals value by value (the array hcp_jk reads)."""
    obs = _obs(toy)
    masks = _masks(obs)
    ts = np.arange(30, 60)
    uk = hs.unit_kriging(toy, obs, masks, ts, ec._krige_table(toy, COV, CFG), CFG)
    n_u = ec.unit_index(masks)[0].size
    ref = ec.unit_residuals(toy, obs, masks, np.arange(n_u), ts, CFG, np.zeros(CFG.k + 1), COV, eps=1.0)
    assert np.array_equal(ref.scores("krg", "abs"), uk.scores, equal_nan=True)
    assert np.array_equal(np.isnan(uk.scores), np.isnan(uk.var))
    # a call with the units of the masks in another grouping gives the same rows (no dependence on the call)
    part = ec.unit_residuals(toy, obs, masks, np.arange(n_u)[::-1][:7], ts, CFG, np.zeros(CFG.k + 1), COV, eps=1.0)
    assert np.array_equal(part.scores("krg", "abs"), uk.scores[np.arange(n_u)[::-1][:7]], equal_nan=True)


def test_target_kriging_equals_existing_paths(toy: Dataset) -> None:
    """Targets: valid pairs and errors equal predict_static, the variance equals e25_krigvar.krige_static_var."""
    obs = _obs(toy)
    ts = np.arange(60, N_T)
    kt = ec._krige_table(toy, COV, CFG)
    tk = hs.target_kriging(toy, TARGETS, obs, ts, kt, CFG)
    sp = ec.predict_static(toy, TARGETS, obs, ts, CFG, np.zeros(CFG.k + 1), COV, eps=1.0)
    keep = sp.ok & toy.valid[ts][:, TARGETS]
    assert np.array_equal(keep, tk.keep)
    assert np.array_equal(np.where(keep, np.abs(toy.values[ts][:, TARGETS] - sp.preds["krg"]), np.nan), tk.abs_err,
                          equal_nan=True)
    _p, _o, var, _n = hs.kv.krige_static_var(toy, ts, neighbour_table(toy.dist, TARGETS, obs, CFG.k_krig_search),
                                             kt, CFG)
    assert np.array_equal(np.where(keep, var, np.nan), tk.var, equal_nan=True)


def test_edge_cases_one_missing_none() -> None:
    """One valid neighbour: w = 1 and sigma2_OK = c0 + C_jj - 2c; a missing neighbour is skipped; no valid neighbour
    or no reading of the unit: NaN score and NaN variance."""
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 25.0], [40.0, 0.0], [80.0, 80.0]])
    values = np.array([[1.0, 1.0, 2.0, 3.0, 9.0], [5.0, 4.0, 5.0, 6.0, 9.0], [7.0, 7.0, 8.0, 9.0, 9.0],
                       [7.0, 7.0, 8.0, 9.0, 9.0]])
    valid = np.array([[True, False, True, False, True], [True, True, False, True, True],
                      [True, False, False, False, True], [False, True, True, True, True]])
    ds = _dataset(xy, values, valid)
    obs = np.arange(4)  # sensor 4 is the target T; the pool has one mask {0}, context {1, 2, 3}
    masks = ec.GammaMasks(masks=(np.array([0]),), types=np.zeros(1, dtype=int), within=np.zeros(1, dtype=int),
                          fracs=np.full(1, 0.25), n_clusters=np.full(1, -1))
    uk = hs.unit_kriging(ds, obs, masks, np.arange(4), ec._krige_table(ds, COV, CFG), CFG)
    c0 = COV.sigma2 + COV.tau2
    c = float(COV.cross(np.array(25.0)))
    assert uk.var[0, 0] == pytest.approx(c0 + c0 * (1.0 + JITTER) - 2.0 * c, abs=1e-12)  # only sensor 2 valid
    assert uk.scores[0, 0] == np.float32(abs(1.0 - 2.0))
    ref = _dense(ds, 0, 1, np.array([1, 2, 3]), COV, CFG.k_krig)  # sensor 2 missing: 1 and 3 used
    assert ref is not None and uk.var[0, 1] == pytest.approx(ref[1], abs=1e-12)
    assert np.isnan(uk.scores[0, 2]) and np.isnan(uk.var[0, 2])  # no valid neighbour
    assert np.isnan(uk.scores[0, 3]) and np.isnan(uk.var[0, 3])  # the unit's own reading is missing
    assert np.all(uk.var[~np.isnan(uk.var)] >= COV.tau2 - 1e-9)


def test_sigma_and_scaled_scores() -> None:
    """sigma_of takes the square root and refuses a non-positive variance; scaled_scores divides, keeps NaN, and
    refuses a valid score without a finite positive sigma."""
    var = np.array([[4.0, np.nan], [0.25, 1.0]])
    assert np.array_equal(hs.sigma_of(var, "x"), np.array([[2.0, np.nan], [0.5, 1.0]]), equal_nan=True)
    for bad in (0.0, -1e-15):
        with pytest.raises(RuntimeError):
            hs.sigma_of(np.array([[1.0, bad]]), "x")
    s = np.array([[1.0, np.nan], [3.0, 2.0]], dtype=np.float32)
    st = hs.scaled_scores(s, np.array([[2.0, np.nan], [0.5, 4.0]]))
    assert np.array_equal(st, np.array([[0.5, np.nan], [6.0, 0.5]]), equal_nan=True) and st.dtype == np.float64
    for sig in (np.array([[np.nan, 1.0], [1.0, 1.0]]), np.array([[0.0, 1.0], [1.0, 1.0]])):
        with pytest.raises(RuntimeError):
            hs.scaled_scores(s, sig)
    with pytest.raises(RuntimeError):
        hs.scaled_scores(s, np.ones((3, 2)))


def _pool(seed: int = 1, n_masks: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Random float32 scores with NaN of a pool of unequal masks and the mask of every row."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 6, n_masks)
    mask_u = np.repeat(np.arange(n_masks), sizes)
    s = rng.gamma(2.0, 3.0, (mask_u.size, 40)).astype(np.float32)
    s[rng.random(s.shape) < 0.2] = np.nan
    s[0] = np.nan  # a unit without any valid score
    return s, mask_u


def test_sigma_one_reproduces_hcp_jk_and_global_q() -> None:
    """With sigma_OK := 1 the V1 path gives e17_dev's hcp_jk quantile and a constant half-width equal to it, the V2
    path gives e12_ours.global_q; scaling every sigma by c divides q by c and leaves the half-widths (rounding)."""
    s, mask_u = _pool()
    s_half = s.astype(np.float64)
    n_masks = int(mask_u.max()) + 1
    sig_t = np.ones((15, 4))
    q1, w1 = hs.scaled_halfwidths(hs.scaled_scores(s, np.ones_like(s_half)), sig_t, "mask", mask_u, n_masks)
    assert q1 == ed.mask_weighted_q(s_half, mask_u, n_masks) and np.isfinite(q1)
    assert np.all(w1 == q1)
    q2, w2 = hs.scaled_halfwidths(hs.scaled_scores(s, np.ones_like(s_half)), sig_t, "unit", mask_u, n_masks)
    assert q2 == e12o.global_q(s_half) and np.all(w2 == q2)
    c = 2.5
    q1c, w1c = hs.scaled_halfwidths(hs.scaled_scores(s, np.full(s.shape, c)), sig_t * c, "mask", mask_u, n_masks)
    assert q1c == pytest.approx(q1 / c, rel=1e-15) and np.allclose(w1c, q1, rtol=1e-15)
    with pytest.raises(ValueError):
        hs.scaled_halfwidths(s_half, sig_t, "sensor", mask_u, n_masks)


def test_v1_weights_by_mask_v2_by_unit() -> None:
    """Hand example: mask 0 holds 50 units with scaled score 1, masks 1..9 one unit each with score 10 + k. V1 gives
    every mask 1/11 (10/11 >= 0.9 is first reached at 19); V2 every unit 1/60 (54/60 = 0.9 is reached at 14)."""
    rows = [np.full(9, 1.0)] * 50 + [np.full(9, 10.0 + k) for k in range(1, 10)]
    st = np.array(rows)
    mask_u = np.r_[np.zeros(50, dtype=int), np.arange(1, 10)]
    q1, w1 = hs.scaled_halfwidths(st, np.full((2, 1), 2.0), "mask", mask_u, 10)
    q2, _ = hs.scaled_halfwidths(st, np.ones((2, 1)), "unit", mask_u, 10)
    assert q1 == 19.0 and q2 == 14.0 and np.all(w1 == 38.0)


# ----------------------------------------------------------------------------- a whole deployment


def _write_ref(path: Path, cov: ec.CovParams = REF_COV, deploy: int = 1000) -> hs.kv.CovRef:
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"dataset": "toy", "scheme": "cluster", "deploy": deploy, "sigma2": cov.sigma2,
                   "phi_km": cov.phi_km, "tau2": cov.tau2}]).to_csv(path / "deploy.csv", index=False)
    return hs.kv.load_cov_ref(path)


def _install(monkeypatch: pytest.MonkeyPatch, ds: Dataset) -> None:
    """Fixed deployment (targets 0..7), times and fam-like pool for the toy network."""
    obs = _obs(ds)

    def deployment(d: Dataset, scheme: str, i: int, cfg: ec.E7Config | None = None
                   ) -> tuple[np.ndarray, np.ndarray, float, int]:
        return TARGETS.copy(), obs.copy(), 0.2, -1

    def times(d: Dataset, o: np.ndarray, scheme: str, i: int, cfg: ec.E7Config | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return np.arange(0, 30), np.arange(30, 60), np.arange(60, 62), np.arange(62, N_T)

    def gamma_masks(d: Dataset, o: np.ndarray, cfg: ec.E7Config, seed_parts: tuple[object, ...],
                    exclude_type: str | None = None) -> ec.GammaMasks:
        return _masks(o)

    monkeypatch.setattr(ec, "deployment", deployment)
    monkeypatch.setattr(ec, "times", times)
    monkeypatch.setattr(ec, "gamma_masks", gamma_masks)


def test_run_one_toy_selfcheck_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A whole deployment: pred checks identical; the hcp_jk self-check quantile is mask_weighted_q of the raw
    scores on H_cal; two runs write equal bytes; check_dir passes; the e17fam readers read targets.csv."""
    ds = _toy(n=60, seed=3, missing=0.1)
    _install(monkeypatch, ds)
    ref = _write_ref(tmp_path / "cheap" / "toy_cluster_1000_1001")
    res = hs.run_one(ds, "cluster", 1000, CFG, cov_ref=ref)
    d = res.deploy
    assert d["pred_check_units"] == d["pred_check_targets"] == "identical" and d["n_var_negative"] == 0
    assert (d["sigma2"], d["phi_km"], d["tau2"]) == (REF_COV.sigma2, REF_COV.phi_km, REF_COV.tau2)
    obs = _obs(ds)
    masks = _masks(obs)
    n_u = ec.unit_index(masks)[0].size
    scores = ec.unit_residuals(ds, obs, masks, np.arange(n_u), np.arange(30, 60), CFG, np.zeros(CFG.k + 1), REF_COV,
                               eps=1.0).scores("krg", "abs")
    _h_fit, h_cal = hs.h_cal_columns(30, ("toy", "cluster", 1000))
    s_half = scores[:, h_cal].astype(np.float64)
    assert d["q_selfcheck_hcp_jk_krg"] == ed.mask_weighted_q(s_half, ec.unit_index(masks)[1], len(masks))
    assert d["n_cal_half"] == h_cal.size and d["n_masks"] == 10 and d["n_pseudo_units"] == n_u
    sc = res.selfcheck
    assert np.all(sc.loc[sc["variant"] == "hcp_jk", "width"].dropna() == 2.0 * d["q_selfcheck_hcp_jk_krg"])
    assert set(res.targets["variant"]) == set(hs.VARIANTS) and len(res.targets) == 2 * TARGETS.size
    for i, out in enumerate((tmp_path / "a", tmp_path / "b")):
        out.mkdir()
        hs.write_outputs(out, [res if i == 0 else hs.run_one(ds, "cluster", 1000, CFG, cov_ref=ref)], [])
    for f in ("targets.csv", "selfcheck.csv", "e25check.csv", "deploy.csv", "failures.csv"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
    assert hs.check_dir(tmp_path / "a", "toy", "cluster", 1000, 1001) == []
    assert hs.check_dir(tmp_path / "a", "toy", "cluster", 1000, 1002) != []
    t, dep, _f, _dirs = e10.load_runs([tmp_path / "a"])
    frame = vo.e11_frame(t, sorted(set(t["variant"])))
    assert set(frame["method"]) == set(hs.VARIANTS) and (frame["predictor"] == "krg").all() and len(dep) == 1
    # the local fit is refused by check_dir unless allowed
    loc = hs.run_one(ds, "cluster", 1000, CFG, cov_ref=None)
    (tmp_path / "c").mkdir()
    hs.write_outputs(tmp_path / "c", [loc], [])
    assert loc.deploy["cov_source"] == "local"
    assert any("not allowed" in p for p in hs.check_dir(tmp_path / "c", "toy", "cluster", 1000, 1001))
    assert hs.check_dir(tmp_path / "c", "toy", "cluster", 1000, 1001, allow_local=True) == []


def test_no_cholesky(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No Cholesky factorisation anywhere on the path (design section 3.5), with the reference and the local fit."""
    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("Cholesky called")

    ds = _toy(n=60, seed=3, missing=0.1)
    _install(monkeypatch, ds)
    for mod, name in ((np.linalg, "cholesky"), (scipy.linalg, "cholesky"), (scipy.linalg, "cho_factor"),
                      (scipy.linalg, "cho_solve")):
        monkeypatch.setattr(mod, name, boom)
    ref = _write_ref(tmp_path / "cheap")
    assert hs.run_one(ds, "cluster", 1000, CFG, cov_ref=ref).deploy["pred_check_units"] == "identical"
    assert hs.run_one(ds, "cluster", 1000, CFG, cov_ref=None).deploy["cov_source"] == "local"


# ----------------------------------------------------------------------------- xcheck


def _fake_refs(src: Path, root: Path) -> tuple[Path, Path]:
    """An e17fam-like and an E25-like directory made from an e35 output directory (what they must agree on)."""
    e17, e25 = root / "e17fam", root / "e25"
    e17.mkdir(parents=True)
    e25.mkdir(parents=True)
    sc = pd.read_csv(src / "selfcheck.csv", dtype=str, keep_default_na=False)
    sc.to_csv(e17 / "targets.csv", index=False)
    dep = pd.read_csv(src / "deploy.csv")
    d17 = dep[[*hs.KEY, *hs.E17_COUNTS]].copy()
    d17["q_hcp_jk_krg"] = [hs.FLOAT_FORMAT % v for v in dep["q_selfcheck_hcp_jk_krg"]]
    d17.to_csv(e17 / "deploy.csv", index=False)
    cfg = json.loads((src / "config.json").read_text())
    (e17 / "config.json").write_text(json.dumps({"e17": {"splits_sha256": cfg["e35"]["splits_sha256"]},
                                                 "environment": cfg["environment"]}))
    k = dep[[*hs.KEY, "n_test_pairs", "mae_krg", "var_min_valid", "var_median_valid", "sigma2", "phi_km",
             "tau2"]].assign(n_test_t=dep["n_test"])
    k.to_csv(e25 / "deploy.csv", index=False)
    dep[[*hs.KEY, "hw_median"]].to_csv(e25 / "metrics.csv", index=False)
    e = pd.read_csv(src / "e25check.csv")
    e.rename(columns={"cov_krig_int": hs.kv.SITE_COV}).to_csv(e25 / "sites.csv", index=False)
    return e17, e25


def test_xcheck_passes_and_detects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """xcheck passes against references that agree, notes text differences within tol, and fails on a different
    quantile, coverage cell, interval score beyond tol, covariance, or missing reference."""
    ds = _toy(n=60, seed=3, missing=0.1)
    _install(monkeypatch, ds)
    out = tmp_path / "e35"
    out.mkdir()
    hs.write_outputs(out, [hs.run_one(ds, "cluster", 1000, CFG, cov_ref=_write_ref(tmp_path / "cheap"))], [])
    (out / "config.json").write_text(json.dumps({"e35": {"splits_sha256": {"splits_toy.npz": "abc"}},
                                                 "environment": {"input_sha256": {"toy.npz": "def"}}}))
    e17, e25 = _fake_refs(out, tmp_path / "ref")
    lines, ok = hs.xcheck([out], [e17], [e25])
    assert ok, lines
    text = "\n".join(lines)
    for f in ("targets.csv", "selfcheck.csv"):
        covs = pd.read_csv(out / f, dtype=str, keep_default_na=False)["cov"]
        assert not any(c in text for c in covs if len(c) > 4)  # no coverage value is printed

    def edit(path: Path, col: str, fn: object, variant: str | None = None) -> None:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        rows = df.index if variant is None else df.index[df["variant"] == variant]
        rows = [r for r in rows if df.loc[r, col] != ""][:1]
        assert rows
        df.loc[rows, col] = [fn(df.loc[r, col]) for r in rows]  # type: ignore[operator]
        df.to_csv(path, index=False)

    cases = [("deploy.csv", "q_hcp_jk_krg", lambda v: hs.FLOAT_FORMAT % (float(v) * (1 + 1e-7)), None, False),
             ("targets.csv", "cov", lambda v: "0.5" if v != "0.5" else "0.25", "hcp_jk", False),
             ("targets.csv", "is", lambda v: hs.FLOAT_FORMAT % (float(v) * (1 + 1e-6)), "gamma_global", False),
             ("targets.csv", "is", lambda v: repr(float(v) * (1 + 1e-12)), "hcp_jk", True)]
    for fname, col, fn, variant, want in cases:
        shutil.rmtree(tmp_path / "ref")
        e17, e25 = _fake_refs(out, tmp_path / "ref")
        edit(e17 / fname, col, fn, variant)
        lines, ok = hs.xcheck([out], [e17], [e25])
        assert ok is want, (fname, col, lines)
    shutil.rmtree(tmp_path / "ref")
    e17, e25 = _fake_refs(out, tmp_path / "ref")
    edit(e25 / "deploy.csv", "sigma2", lambda v: repr(float(v) * 1.000001))
    assert hs.xcheck([out], [e17], [e25])[1] is False
    assert hs.xcheck([out], [e17])[1] is True  # E25 not compared
    assert hs.xcheck([out], [tmp_path / "nowhere"])[1] is False


# ----------------------------------------------------------------------------- job list


@pytest.mark.skipif(not (ROOT / "runs" / "e17_conf").is_dir(), reason="needs the project's runs/")
def test_job_lines() -> None:
    """972 jobs (242 frozen + 5 x 146 rule R), unique ids; EEA 2025 rule R uses the local fit and no E25; every
    other job a cheap reference; every rule R job ends with e20_timeorder check against its e17fam block."""
    lines = hs.job_lines()
    ids = [ln.split("\t")[0] for ln in lines]
    assert len(lines) == 972 and len(ids) == len(set(ids)) and all(len(ln.split("\t")) == 3 for ln in lines)
    frozen = [ln for ln in lines if "--rule R" not in ln]
    r = [ln for ln in lines if "--rule R" in ln]
    assert len(frozen) == 242 and len(r) == 730
    assert all("${POOL_RESUME:-}" in ln and " check --out-dir " in ln and " xcheck --e35 " in ln for ln in lines)
    assert all("e20_timeorder.py check" in ln for ln in r) and not any("e20_timeorder" in ln for ln in frozen)
    loc = [ln for ln in lines if "--cov-local" in ln]
    assert len(loc) == 115 and all("/eea2025/" in ln and "--rule R" in ln and "--allow-local-cov" in ln
                                   and "--e25 " not in ln and "runs/e31_eea2025_R/" in ln for ln in loc)
    assert all("--cov-ref-dir runs/" in ln and "--e25 runs/e25_krigvar/" in ln for ln in lines if ln not in loc)
    assert hs._check_sets(ROOT) == []
