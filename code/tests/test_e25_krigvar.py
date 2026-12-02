"""Tests of code/e25_krigvar.py: the kriging variance against a dense solve, edge cases, predictions, outputs.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e25_krigvar.py -q
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e11_vs_opponents as vo
import e17_conf_report as cr
import e25_krigvar as kv
import uk_e7_report as er
from uk_core import neighbour_table
from uk_gate1 import Dataset

logger = logging.getLogger(__name__)

COV = ec.CovParams(sigma2=2.0, phi_km=30.0, tau2=0.5)
CFG = dataclasses.replace(ec.E7Config(), k_krig=6, k_krig_search=10, krig_systems=7, krig_rows=50)
JITTER = 1e-10


def _dataset(xy: np.ndarray, values: np.ndarray, valid: np.ndarray, name: str = "toy") -> Dataset:
    """A Dataset with Euclidean distances (km) between the given points."""
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    return Dataset(name=name, values=values, valid=valid, dist=dist, xy=xy, r_sph=1.0, road=None, road_dir=None,
                   r_road=None, road_cap_km=None)


def _toy(n: int = 40, n_t: int = 60, seed: int = 0, missing: float = 0.25) -> Dataset:
    """Random network with a spatial trend, missing readings and one target co-located with a context sensor."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0.0, 100.0, (n, 2))
    xy[1] = xy[20]  # target 1 sits on context sensor 20
    values = rng.normal(20.0, 5.0, (n_t, n)) + 0.1 * xy[:, 0][None, :]
    valid = rng.random((n_t, n)) > missing
    return _dataset(xy, values, valid)


def _dense(ds: Dataset, target: int, t: int, nb: np.ndarray, cov: ec.CovParams, k: int
           ) -> tuple[float, float, float] | None:
    """(prediction, sigma2_OK by w'c + mu, sigma2_OK as the quadratic form) from a dense bordered solve.

    The neighbours are the first k with a valid reading at t in nb; the sensor covariance carries the same jitter as
    e7_common._krige_table (the system KRG solves). None without a valid neighbour.
    """
    used = [int(j) for j in nb if ds.valid[t, j]][:k]
    if not used:
        return None
    c_mat = cov.matrix(ds.dist[np.ix_(used, used)])
    c_mat[np.diag_indices_from(c_mat)] += JITTER * (cov.sigma2 + cov.tau2)
    c = cov.cross(ds.dist[target, used])
    m = len(used)
    a = np.zeros((m + 1, m + 1))
    a[:m, :m] = c_mat
    a[:m, m] = 1.0
    a[m, :m] = 1.0
    sol = np.linalg.solve(a, np.r_[c, 1.0])
    w, mu = sol[:m], sol[m]
    c0 = cov.sigma2 + cov.tau2
    return float(w @ ds.values[t, used]), float(c0 - w @ c - mu), float(c0 - 2.0 * w @ c + w @ c_mat @ w)


@pytest.fixture(scope="module")
def toy() -> Dataset:
    """The random toy network."""
    return _toy()


def _split(ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
    targets = np.arange(8)
    return targets, np.setdiff1d(np.arange(ds.values.shape[1]), targets)


def test_variance_matches_dense(toy: Dataset) -> None:
    """sigma2_OK of every (target, time) equals w'c + mu form and the quadratic form of a dense solve (1e-10)."""
    targets, context = _split(toy)
    ts = np.arange(toy.values.shape[0])
    tab = neighbour_table(toy.dist, targets, context, CFG.k_krig_search)
    pred, ok, var, n_sys = kv.krige_static_var(toy, ts, tab, ec._krige_table(toy, COV, CFG), CFG)
    assert n_sys > 0
    n_checked = 0
    for a, t in enumerate(ts):
        for b, v in enumerate(targets):
            ref = _dense(toy, int(v), int(t), tab.idx[b], COV, CFG.k_krig)
            if ref is None:
                assert not ok[a, b] and np.isnan(var[a, b])
                continue
            assert ok[a, b]
            assert abs(pred[a, b] - ref[0]) <= 1e-10
            assert abs(var[a, b] - ref[1]) <= 1e-10
            assert abs(ref[1] - ref[2]) <= 1e-10
            n_checked += 1
    assert n_checked > 0.5 * ts.size * targets.size


def test_one_missing_and_no_neighbour() -> None:
    """One valid neighbour: w = 1, sigma2_OK = c0 + C_jj - 2c; a missing neighbour is skipped; none: NaN, ok False."""
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 25.0], [40.0, 0.0]])
    values = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 4.0, 5.0, 6.0], [0.0, 7.0, 8.0, 9.0]])
    valid = np.array([[True, False, True, False], [True, True, False, True], [True, False, False, False]])
    ds = _dataset(xy, values, valid)
    tab = neighbour_table(ds.dist, np.array([0]), np.array([1, 2, 3]), CFG.k_krig_search)
    pred, ok, var, _n = kv.krige_static_var(ds, np.arange(3), tab, ec._krige_table(ds, COV, CFG), CFG)
    c0 = COV.sigma2 + COV.tau2
    c = float(COV.cross(np.array(25.0)))
    assert ok[0, 0] and pred[0, 0] == pytest.approx(2.0, abs=1e-12)
    assert var[0, 0] == pytest.approx(c0 + c0 * (1.0 + JITTER) - 2.0 * c, abs=1e-12)
    ref = _dense(ds, 0, 1, tab.idx[0], COV, CFG.k_krig)
    assert ref is not None and ok[1, 0]
    assert pred[1, 0] == pytest.approx(ref[0], abs=1e-12) and var[1, 0] == pytest.approx(ref[1], abs=1e-12)
    assert not ok[2, 0] and np.isnan(var[2, 0]) and pred[2, 0] == 0.0
    half, neg = kv.halfwidths(var)
    assert neg == 0 and np.isnan(half[2, 0])


def test_variance_nonnegative(toy: Dataset) -> None:
    """sigma2_OK >= tau2 (up to rounding) on every row with a neighbour, the co-located target included."""
    targets, context = _split(toy)
    ts = np.arange(toy.values.shape[0])
    tab = neighbour_table(toy.dist, targets, context, CFG.k_krig_search)
    _p, ok, var, _n = kv.krige_static_var(toy, ts, tab, ec._krige_table(toy, COV, CFG), CFG)
    assert np.all(var[ok] >= 0.0)
    assert np.all(var[ok] >= COV.tau2 - 1e-9)
    assert np.isnan(var[~ok]).all()


def test_predictions_equal_existing_path(toy: Dataset) -> None:
    """Predictions equal e7_common._krige_rows and _krige_static value by value (with and without groups)."""
    targets, context = _split(toy)
    ts = np.arange(toy.values.shape[0])
    kt = ec._krige_table(toy, COV, CFG)
    tab = neighbour_table(toy.dist, targets, context, CFG.k_krig_search)
    p_new, ok_new, _v, _n = kv.krige_static_var(toy, ts, tab, kt, CFG)
    p_old, ok_old = ec._krige_static(toy, ts, tab, kt, CFG)
    assert np.array_equal(p_new, p_old) and np.array_equal(ok_new, ok_old)
    j = np.tile(np.arange(targets.size), ts.size)
    t = np.repeat(ts, targets.size)
    for group in (None, j):
        a = kv.krige_rows_var(toy, t, tab.idx[j], tab.dist[j], kt, CFG, group)
        b = ec._krige_rows(toy, t, tab.idx[j], tab.dist[j], kt, CFG, group)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_context_ok_matches_predict_static(toy: Dataset) -> None:
    """context_ok equals the ok of e7_common.predict_static."""
    targets, context = _split(toy)
    ts = np.arange(toy.values.shape[0])
    sp = ec.predict_static(toy, targets, context, ts, CFG, np.zeros(CFG.k + 1), COV, eps=1.0)
    assert np.array_equal(kv.context_ok(toy, ts, targets, context, CFG), sp.ok)


def test_halfwidth_is_z_sigma() -> None:
    """z = Phi^-1(0.95); half-width = z sigma; a negative variance is clipped at 0 and counted."""
    assert kv.Z == float(norm.ppf(0.95)) and kv.Z == pytest.approx(1.6448536269514722, abs=1e-15)
    var = np.array([[0.25, 4.0], [-1e-15, np.nan]])
    half, neg = kv.halfwidths(var)
    assert half[0, 0] == kv.Z * 0.5 and half[0, 1] == kv.Z * 2.0
    assert half[1, 0] == 0.0 and np.isnan(half[1, 1]) and neg == 1


def _run_toy(toy: Dataset, monkeypatch: pytest.MonkeyPatch, cov_ref: kv.CovRef | None = None) -> kv.DeployResult:
    """run_one on the toy network with a fixed deployment and fixed times (local fit unless cov_ref is given)."""
    targets, context = _split(toy)

    def deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config | None = None
                   ) -> tuple[np.ndarray, np.ndarray, float, int]:
        return targets, context, 0.2, -1

    def times(ds: Dataset, obs: np.ndarray, scheme: str, i: int, cfg: ec.E7Config | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return np.arange(0, 30), np.arange(30, 40), np.arange(40, 42), np.arange(42, 60)

    monkeypatch.setattr(ec, "deployment", deployment)
    monkeypatch.setattr(ec, "times", times)
    return kv.run_one(toy, "cluster", 1000, CFG, cov_ref=cov_ref)


def test_outputs_columns_and_readers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The output files carry the columns the readers need; the cheap reader reads them; two runs give equal bytes."""
    big = _toy(n=60, n_t=60, seed=3, missing=0.1)
    ref = kv.load_cov_ref(_write_ref(tmp_path / "cheap", [_ref_row(1000)]))
    res = _run_toy(big, monkeypatch, ref)
    assert res.deploy["pred_check"] == "identical" and res.deploy["n_var_negative"] == 0
    out1, out2 = tmp_path / "a", tmp_path / "b"
    for d in (out1, out2):
        d.mkdir()
        kv.write_outputs(d, [_run_toy(big, monkeypatch, ref)], [])
    for f in ("metrics.csv", "sites.csv", "deploy.csv"):
        assert (out1 / f).read_bytes() == (out2 / f).read_bytes()
    met, sites, dep = (pd.read_csv(out1 / f) for f in ("metrics.csv", "sites.csv", "deploy.csv"))
    assert set(er.METRIC_KEY) | {"cov", "share_loc90", "width_finite", "share_pairs_inf", "is_finite", "is_mean",
                                 "n_test_pairs", "cov_finite", "width", "n_targets"} <= set(met.columns)
    assert not any(c.startswith(("cal_", "flag_")) for c in met.columns)
    assert set(er.SITE_KEY) | {"n_pairs", "q0_krg", kv.SITE_COV} <= set(sites.columns)
    assert set(er.DEPLOY_KEY) | {"n_cal_t", "n_test_t", "n_test_pairs", "mae_krg", "pred_check", "n_var_negative",
                                 "rule", "sigma2_local", "phi_km_local", "tau2_local", "cov_source"} <= set(dep.columns)
    assert not any(c.startswith(("sec", "load")) for c in dep.columns)
    assert list(sites["sensor"]) == list(range(8)) and int(dep["n_test_pairs"].iloc[0]) == int(sites["n_pairs"].sum())
    assert met["share_pairs_inf"].iloc[0] == 0.0 and met["cov_finite"].iloc[0] == met["cov"].iloc[0]
    g = er.read_group("cheap", [out1])
    f = vo.opponent_frame(g.metrics, cr.OPP_SOURCE["cheap"])
    assert len(f) == 1 and (f["method"] == kv.METHOD).all() and (f["base"] == kv.PREDICTOR).all()
    assert kv.check_dir(out1, "toy", "cluster", 1000, 1001) == []
    assert kv.check_dir(out1, "toy", "cluster", 1000, 1002) != []


def test_job_lines() -> None:
    """Job ids are unique, every line has id, class and command, and the counts are those of the job sets."""
    lines = kv.job_lines()
    ids = [ln.split("\t")[0] for ln in lines]
    assert len(ids) == len(set(ids)) and all(len(ln.split("\t")) == 3 for ln in lines)
    n_frozen = sum(len(js.blocks) for js in kv.JOB_SETS)
    n_r = sum(len(js.blocks) for js in kv.JOB_SETS if js.rule_r)
    assert len(lines) == n_frozen + 5 * n_r
    assert sum("--rule R --block 2 " in ln for ln in lines) == n_r
    assert all("${POOL_RESUME:-}" in ln and ".venv/bin/python -I code/e25_krigvar.py check" in ln for ln in lines)
    assert all(" --cov-ref-dir runs/" in ln and "/cheap" in ln.split("--cov-ref-dir ")[1].split()[0] for ln in lines)
    r_lines = [ln for ln in lines if "--rule R --block 3 " in ln]
    assert all("/R_b3/" in ln.split("--cov-ref-dir ")[1].split()[0] for ln in r_lines)
    assert kv._check_sets(ROOT) == [] or not (ROOT / "data_e17").exists()


# ----------------------------------------------------------------------------- reference covariance (design §6)

REF_COV = ec.CovParams(sigma2=3.123456789012345, phi_km=47.77777777777778, tau2=0.3141592653589793)


def _write_ref(path: Path, rows: list[dict[str, object]]) -> Path:
    """A cheap-style deploy.csv with the given rows (pandas writes the shortest repr of every float)."""
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path / "deploy.csv", index=False)
    return path


def _ref_row(deploy: int = 1000, cov: ec.CovParams = REF_COV, dataset: str = "toy") -> dict[str, object]:
    return {"dataset": dataset, "scheme": "cluster", "deploy": deploy, "n_sensors": 60, "sigma2": cov.sigma2,
            "phi_km": cov.phi_km, "tau2": cov.tau2, "mae_krg": 1.0}


def test_cov_ref_lookup_exact_and_failures(tmp_path: Path) -> None:
    """The recorded values come back bit for bit; a missing, duplicated or non-positive row raises CovRefError."""
    grp = tmp_path / "cheap"
    _write_ref(grp / "toy_cluster_1000_1002", [_ref_row(1000), _ref_row(1001)])
    _write_ref(grp / "toy_cluster_1002_1003", [_ref_row(1001), _ref_row(1002, ec.CovParams(1.0, -2.0, 0.5))])
    _write_ref(grp / "toy_cluster_1003_1004", [{k: v for k, v in _ref_row(1003).items() if k != "tau2"}])
    ref = kv.load_cov_ref(grp)
    assert len(ref.sha256) == 3
    cov, src = ref.lookup("toy", "cluster", 1000)
    assert cov == REF_COV and src.endswith("toy_cluster_1000_1002/deploy.csv")
    blk = kv.load_cov_ref(grp / "toy_cluster_1000_1002")
    assert blk.lookup("toy", "cluster", 1001)[0] == REF_COV  # unique within the block
    for i in (1001, 1002, 1003, 1004):  # twice in the group, phi < 0, no tau2 column, no row
        with pytest.raises(kv.CovRefError):
            ref.lookup("toy", "cluster", i)
    with pytest.raises(kv.CovRefError):
        ref.lookup("toy", "isolated", 1000)
    with pytest.raises(kv.CovRefError):
        kv.load_cov_ref(tmp_path / "empty")
    assert issubclass(kv.CovRefError, kv.FAILURES)  # _run records it as a failed deployment


def test_run_one_with_reference_covariance(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With a reference the kriging uses the recorded parameters: predictions (through mae_krg and q0) equal
    e7_common._krige_static with those parameters value by value; the local fit is recorded in *_local; no row fails."""
    big = _toy(n=60, n_t=60, seed=3, missing=0.1)
    targets, context = _split(big)
    ref = kv.load_cov_ref(_write_ref(tmp_path / "cheap" / "toy_cluster_1000_1001", [_ref_row(1000)]))
    local = _run_toy(big, monkeypatch)  # also installs the fixed deployment and times for the run below
    res_ref = kv.run_one(big, "cluster", 1000, CFG, cov_ref=ref)
    d = res_ref.deploy
    assert (d["sigma2"], d["phi_km"], d["tau2"]) == (REF_COV.sigma2, REF_COV.phi_km, REF_COV.tau2)
    assert (d["sigma2_local"], d["phi_km_local"], d["tau2_local"]) == (
        local.deploy["sigma2"], local.deploy["phi_km"], local.deploy["tau2"])
    assert d["sigma2_local"] != REF_COV.sigma2 and d["pred_check"] == "identical"
    assert str(d["cov_source"]).endswith("toy_cluster_1000_1001/deploy.csv") and local.deploy["cov_source"] == "local"
    ts = np.arange(42, 60)
    tab = neighbour_table(big.dist, targets, context, CFG.k_krig_search)
    pred, _ok = ec._krige_static(big, ts, tab, ec._krige_table(big, REF_COV, CFG), CFG)
    keep = kv.context_ok(big, ts, targets, context, CFG) & big.valid[ts][:, targets]
    abs_t = np.abs(big.values[ts][:, targets] - pred)
    assert d["mae_krg"] == float(abs_t[keep].mean()) and d["mae_krg"] != local.deploy["mae_krg"]
    q0 = np.asarray(kv.eo.needed_halfwidth(np.where(keep, abs_t, np.nan).T, kv.ALPHA), dtype=np.float64)
    assert np.array_equal(res_ref.sites["q0_krg"].to_numpy(), q0, equal_nan=True)
    out = tmp_path / "out"
    out.mkdir()
    kv.write_outputs(out, [res_ref], [])
    assert kv.check_dir(out, "toy", "cluster", 1000, 1001) == []
    out_local = tmp_path / "out_local"
    out_local.mkdir()
    kv.write_outputs(out_local, [local], [])
    assert any("not from a reference" in p for p in kv.check_dir(out_local, "toy", "cluster", 1000, 1001))
    with pytest.raises(kv.CovRefError):
        kv.run_one(big, "cluster", 1001, CFG, cov_ref=ref)


def test_xcheck_mae_atol(tmp_path: Path) -> None:
    """xcheck passes the cheap MAE within --mae-atol and fails it beyond (target sets and pairs equal)."""
    kd, rd, cd = tmp_path / "k", tmp_path / "r", tmp_path / "c"
    for d in (kd, rd, cd):
        d.mkdir()
    key = {"dataset": "toy", "scheme": "cluster", "deploy": 1000}
    pd.DataFrame([{**key, "n_test_t": 10, "n_test_pairs": 20, "mae_krg": 1.0}]).to_csv(kd / "deploy.csv", index=False)
    pd.DataFrame([{**key, "sensor": s, "n_pairs": 10, "q0_krg": 2.0} for s in (0, 1)]).to_csv(kd / "sites.csv",
                                                                                             index=False)
    pd.DataFrame([{**key, "sensor": s, "base": "krg", "n_pairs": 10, "q0": 2.0} for s in (0, 1)]).to_csv(
        rd / "targets.csv", index=False)
    pd.DataFrame([{**key, "n_test": 10}]).to_csv(rd / "deploy.csv", index=False)
    pd.DataFrame([{**key, "sensor": s} for s in (0, 1)]).to_csv(cd / "sites.csv", index=False)
    for mae, want in ((1.0 + 5e-13, True), (1.0 + 5e-12, False)):
        pd.DataFrame([{**key, "n_test_pairs": 20, "mae_krg": mae}]).to_csv(cd / "deploy.csv", index=False)
        assert kv.xcheck([kd], [rd], [cd])[1] is want
    assert kv.xcheck([kd], [rd], [cd], mae_atol=1e-11)[1] is True
