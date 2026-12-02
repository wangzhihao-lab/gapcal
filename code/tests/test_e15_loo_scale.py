"""Tests of code/e15_loo_scale.py (leave-one-out pool with an extrapolating location scale). Fast, synthetic data only.

1. loo_logq: the needed half-width of the H_fit columns, NaN where not finite or not positive.
2. ols / fit_d1_scale: coefficients against the closed form (hand computable), rows without a finite y left out.
3. fit_n_scale: the standardisation uses the leave-one-out units (and is applied unchanged to the targets);
   b0, b against the normal equations; xi = residual; xi_tilde of a unit never uses its own xi (changing it
   leaves the unit's xi_tilde unchanged) and equals the inverse-distance formula over the other sensors; the
   targets use every sensor of O.
4. origin_beta: through the origin, clipped to [0, 1], empty denominator 0.
5. located_halfwidths with sigma = 1 is the existing loo_global_sc / loo_t_sc expression bit for bit, and the
   normalisation by sigma = 1 leaves the scores unchanged; a constant sigma scales the half-widths by itself.
6. compare_dirs on two small output directories.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e15_loo_scale.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e7_ours as eo
import e10_local as e10
import e12_ours as e12o
import e15_loo_scale as e15


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _geometry(n_obs: int = 8, n_t: int = 3, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random planar sensors: (dist, obs, unobs) with obs = 0..n_obs-1, targets after them."""
    xy = _rng(seed).uniform(0, 50, size=(n_obs + n_t, 2))
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    return dist, np.arange(n_obs), np.arange(n_obs, n_obs + n_t)


# ----------------------------------------------------------------------------- 1


def test_loo_logq_rule() -> None:
    s = np.abs(_rng().normal(size=(4, 30))).astype(np.float32)
    s[1] = np.nan  # no valid score
    s[2, :] = 0.0  # Q = 0
    h_fit = np.arange(0, 30, 2)
    got = e15.loo_logq(s, h_fit, 0.1)
    q = np.asarray(eo.needed_halfwidth(s[:, h_fit], 0.1), dtype=np.float64)
    assert np.isnan(got[1]) and np.isnan(got[2])
    np.testing.assert_array_equal(got[[0, 3]], np.log(q[[0, 3]]))


# ----------------------------------------------------------------------------- 2


def test_ols_hand_computed_and_nan_rows() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0, 10.0])
    y = np.array([1.0, 3.0, 2.0, 4.0, np.nan])
    a, c, use = e15.ols(y, x)
    xs, ys = x[:4], y[:4]
    slope = np.sum((xs - xs.mean()) * (ys - ys.mean())) / np.sum((xs - xs.mean()) ** 2)  # 0.8
    assert slope == pytest.approx(0.8)
    assert c[0] == pytest.approx(slope) and a == pytest.approx(ys.mean() - slope * xs.mean())  # 1.3
    assert use.tolist() == [True, True, True, True, False]
    with pytest.raises(ValueError):
        e15.ols(np.full(3, np.nan), np.arange(3.0))


def test_fit_d1_scale_recovers_exact_line() -> None:
    log_d1 = np.log(np.array([1.0, 2.0, 4.0, 8.0, 3.0]))
    logq = 0.3 + 1.7 * log_d1
    logq[4] = np.nan  # left out of the fit, still evaluated
    f = e15.fit_d1_scale(logq, log_d1, np.log(np.array([16.0])))
    assert f.a == pytest.approx(0.3) and f.c == pytest.approx(1.7) and f.n_fit == 4
    np.testing.assert_allclose(f.mu_u, 0.3 + 1.7 * log_d1)
    np.testing.assert_allclose(f.mu_t, [0.3 + 1.7 * np.log(16.0)])


# ----------------------------------------------------------------------------- 3


def _n_inputs(seed: int = 3) -> tuple[np.ndarray, ...]:
    dist, obs, unobs = _geometry(seed=seed)
    rng = _rng(seed)
    phi_u = np.column_stack([rng.normal(1, 0.5, obs.size), rng.normal(2, 0.3, obs.size),
                             rng.integers(0, 5, obs.size)]).astype(np.float64)
    phi_t = np.column_stack([rng.normal(2, 0.5, unobs.size), rng.normal(3, 0.3, unobs.size),
                             rng.integers(0, 3, unobs.size)]).astype(np.float64)
    logq = 0.5 + phi_u @ np.array([0.8, -0.2, 0.05]) + rng.normal(0, 0.3, obs.size)
    logq[5] = np.nan
    return logq, phi_u, phi_t, obs, unobs, dist


def test_fit_n_scale_standardises_with_loo_units_and_fits_ols() -> None:
    logq, phi_u, phi_t, obs, unobs, dist = _n_inputs()
    f = e15.fit_n_scale(logq, phi_u, phi_t, obs, obs, unobs, dist)
    np.testing.assert_allclose(f.z_mean, phi_u.mean(axis=0))  # all units, also the one without log Q
    np.testing.assert_allclose(f.z_sd, phi_u.std(axis=0))
    z_u = (phi_u - phi_u.mean(axis=0)) / phi_u.std(axis=0)
    z_t = (phi_t - phi_u.mean(axis=0)) / phi_u.std(axis=0)
    ok = np.isfinite(logq)
    design = np.column_stack([np.ones(ok.sum()), z_u[ok]])
    coef = np.linalg.solve(design.T @ design, design.T @ logq[ok])
    assert f.b0 == pytest.approx(coef[0]) and np.allclose(f.b, coef[1:])
    assert f.n_fit == ok.sum() and np.isnan(f.xi_u[5])
    np.testing.assert_allclose(f.xi_u[ok], logq[ok] - design @ coef, atol=1e-12)
    np.testing.assert_allclose(f.mu_u, f.b0 + z_u @ f.b + f.beta * f.xt_u)
    np.testing.assert_allclose(f.mu_t, f.b0 + z_t @ f.b + f.beta * f.xt_t)


def _idw(d: np.ndarray, v: np.ndarray, k: int = 5, eps: float = 0.001) -> float:
    pos = np.argsort(d, kind="stable")[:k]
    w = 1.0 / (d[pos] + eps)
    return float((w * v[pos]).sum() / w.sum())


def test_xi_tilde_excludes_own_xi_and_targets_use_all() -> None:
    logq, phi_u, phi_t, obs, unobs, dist = _n_inputs()
    f = e15.fit_n_scale(logq, phi_u, phi_t, obs, obs, unobs, dist)
    has = np.flatnonzero(np.isfinite(f.xi_u))
    for a in obs:
        cand = has[has != a]
        assert f.xt_u[a] == pytest.approx(_idw(dist[a, cand], f.xi_u[cand]))
    for j, v in enumerate(unobs):
        assert f.xt_t[j] == pytest.approx(_idw(dist[v, has], f.xi_u[has]))
    # the own xi plays no part: interpolate with sensor 0's xi changed
    xi_full = f.xi_u.copy()
    xi_full[0] += 100.0
    xt = e10.unit_xi(dist, obs, [np.array([a]) for a in obs], np.concatenate([xi_full, np.full(unobs.size, np.nan)]))
    assert xt[0] == f.xt_u[0]
    near0 = [a for a in obs[1:] if 0 in has[has != a][np.argsort(dist[a, has[has != a]], kind="stable")[:5]]]
    assert near0 and not np.isclose(xt[near0[0]], f.xt_u[near0[0]])  # another unit does use sensor 0's xi


# ----------------------------------------------------------------------------- 4


def test_origin_beta_clipped() -> None:
    xt = np.array([1.0, -2.0, 0.5, np.nan])
    assert e15.origin_beta(2.0 * xt, xt)[:2] == (1.0, pytest.approx(2.0))
    assert e15.origin_beta(-xt, xt)[:2] == (0.0, pytest.approx(-1.0))
    xi = np.array([0.4, -1.1, 0.3, 5.0])
    beta, raw, n = e15.origin_beta(xi, xt)
    hand = (0.4 * 1.0 + 1.1 * 2.0 + 0.3 * 0.5) / (1.0 + 4.0 + 0.25)
    assert raw == pytest.approx(hand) and beta == pytest.approx(hand) and n == 3
    assert e15.origin_beta(np.ones(3), np.zeros(3)) == (0.0, 0.0, 3)


# ----------------------------------------------------------------------------- 5


def test_sigma_one_reproduces_existing_expressions_bitwise() -> None:
    rng = _rng(5)
    s = np.abs(rng.normal(size=(12, 40))).astype(np.float32)
    s[rng.random(s.shape) < 0.1] = np.nan
    h_cal = np.arange(1, 40, 2)
    s_cal = s[:, h_cal].astype(np.float64)
    h_u = rng.uniform(0.5, 2.0, size=s_cal.shape)
    h_t = rng.uniform(0.5, 2.0, size=(7, 3))
    ones_u, ones_t = np.ones(12), np.ones(3)
    # loo_global_sc of e12_ours.py:368 and loo_t_sc of e12_ours.py:369
    np.testing.assert_array_equal(e15.located_halfwidths(s, ones_u, ones_t), np.full(3, e12o.pooled_split_q(s)))
    np.testing.assert_array_equal(e15.located_halfwidths(s_cal, ones_u, ones_t, h_u, h_t),
                                  e12o.pooled_split_q(s_cal / h_u) * h_t)
    # normalising by sigma = 1 leaves the scores (the time-factor target) unchanged
    np.testing.assert_array_equal(s.astype(np.float64) / ones_u[:, None], s.astype(np.float64))
    # a constant sigma c: q scales by 1 / c, the target factor by c
    w1 = e15.located_halfwidths(s_cal, ones_u, ones_t)
    wc = e15.located_halfwidths(s_cal, np.full(12, 4.0), np.full(3, 4.0))
    np.testing.assert_allclose(wc, w1)


def test_location_scale_changes_relative_widths() -> None:
    s = np.tile(np.array([[1.0], [2.0], [4.0]]), (1, 50))
    sig_u = np.array([1.0, 2.0, 4.0])  # perfectly normalising: all normalised scores are 1
    w = e15.located_halfwidths(s, sig_u, np.array([0.5, 8.0]))
    np.testing.assert_allclose(w, [0.5, 8.0])


# ----------------------------------------------------------------------------- 6


def _write(dirpath: Path, cov: float) -> None:
    dirpath.mkdir()
    rows = []
    for var in ("loo_global_sc", "loo_t_sc", "loo_n_sc"):
        rows.append({"dataset": "aqi36", "scheme": "cluster", "deploy": 30, "sensor": 1, "base": "krg",
                     "variant": var, "cov": cov if var == "loo_n_sc" else 0.9, "width": 3.0})
    pd.DataFrame(rows).to_csv(dirpath / "targets.csv", index=False)
    pd.DataFrame([{"dataset": "aqi36", "scheme": "cluster", "deploy": 30, "n_cal": 1000, "sec_total": cov}]
                 ).to_csv(dirpath / "deploy.csv", index=False)


def test_compare_dirs(tmp_path: Path) -> None:
    _write(tmp_path / "a", 0.8)
    _write(tmp_path / "b", 0.7)
    res = e15.compare_dirs(tmp_path / "a", tmp_path / "b")
    assert res["targets.csv"]["rows_diff"] == 0 and res["targets.csv"]["rows_new"] == 2
    assert res["deploy.csv"]["rows_diff"] == 0  # sec_total is not compared
    res = e15.compare_dirs(tmp_path / "a", tmp_path / "b", ["loo_n_sc"])
    assert res["targets.csv"]["cells_diff"] == 1


def test_readings_listed() -> None:
    assert len(e15.READINGS) == 10 and e15.READINGS[0].startswith("1. ")
    assert e15.OUTPUT_VARIANTS == ("loo_global_sc", "loo_t_sc", "loo_d1_sc", "loo_n_sc", "loo_nt_sc")


# ----------------------------------------------------------------------------- 7 cloud: make_jobs, check_chunk


def test_make_jobs_e15_loo(tmp_path: Path) -> None:
    import shlex

    import make_jobs as mj

    out = tmp_path / "jobs.txt"
    assert mj.main(["--phase", "e15_loo", "--out", str(out)]) == 0
    jobs = mj.make_e15_loo_jobs()
    lines = out.read_text().splitlines()
    assert lines == [j.line() for j in jobs]
    # every deployment of E12_OURS_RANGES of the five networks, three schemes, exactly once
    want = {(ds, sch, i) for ds in mj.E15_LOO_DATASETS for sch in mj.SCHEMES
            for i in range(*mj.E12_OURS_RANGES[ds])}
    got = [(j.dataset, j.scheme, i) for j in jobs for i in range(j.start, j.end)]
    assert len(got) == len(set(got)) and set(got) == want
    assert len(want) == 660
    assert {j.cls for j in jobs} == {f"e15_{ds}" for ds in mj.E15_LOO_DATASETS}
    names = [j.name for j in jobs]
    assert len(set(names)) == len(names) and all(n.startswith("loo_") for n in names)
    probes = [j for j in jobs if j.probe]
    assert len(probes) == 10 and jobs[:10] == probes
    assert all(j.scheme == "cluster" and j.end - j.start == 1 for j in probes)
    for j in jobs:
        assert j.est_sec == pytest.approx((j.end - j.start) * 0.5 * mj.E12_SEC_PER_DEPLOY["ours"][j.dataset])
        jid, cls, cmd = j.line().split("\t")
        assert (jid, cls) == (j.name, j.cls)
        run, check = cmd.split(" && ")
        r = shlex.split(run.replace(" ${POOL_RESUME:-}", ""))
        assert r[2:4] == ["code/e15_loo_scale.py", "run"]
        assert r[r.index("--splits-dir") + 1] == mj.E12_SPLITS_DIR
        assert r[r.index("--out-dir") + 1] == f"runs/e15_loo/{j.block}"
        assert r[r.index("--log-file") + 1] == f"logs/e15_loo_{j.block}.log"
        c = shlex.split(check)
        assert c[2] == "cloud/check_chunk.py" and c[c.index("--kind") + 1] == "e15"
        assert c[c.index("--out-dir") + 1] == r[r.index("--out-dir") + 1]
        assert c[c.index("--deploy-start") + 1] == str(j.start) and c[c.index("--deploy-end") + 1] == str(j.end)
    assert "CPU hours" in mj.e15_loo_summary(jobs)
    small = mj.make_e15_loo_jobs(["aqi36"], limit_per_cell=3)
    assert sum(j.end - j.start for j in small) == 9
    with pytest.raises(ValueError):
        mj.make_e15_loo_jobs(["metr_la"])
    assert mj.main(["--phase", "e15_loo", "--out", str(out), "--datasets", "aqi36"]) == 2


def _chunk(dirpath: Path, deploys: range, variants: tuple[str, ...] = e15.OUTPUT_VARIANTS,
           bases: tuple[str, ...] = ("krg", "lr"), failures: int = 0) -> None:
    dirpath.mkdir(parents=True)
    rows = [{"dataset": "aqi36", "scheme": "cluster", "deploy": i, "sensor": 1, "base": b, "variant": v}
            for i in deploys for b in bases for v in variants]
    pd.DataFrame(rows).to_csv(dirpath / "targets.csv", index=False)
    pd.DataFrame([{"dataset": "aqi36", "scheme": "cluster", "deploy": i} for i in deploys]).to_csv(
        dirpath / "deploy.csv", index=False)
    pd.DataFrame([{"dataset": "aqi36", "scheme": "cluster", "deploy": 0, "error": "x"}] * failures,
                 columns=["dataset", "scheme", "deploy", "error"]).to_csv(dirpath / "failures.csv", index=False)


def test_check_chunk_e15(tmp_path: Path) -> None:
    import check_chunk as cc

    def problems(d: Path, end: int = 32) -> list[str]:
        return cc.check_e12("e15", d, "aqi36", "cluster", 30, end)[0]

    _chunk(tmp_path / "ok", range(30, 32))
    assert problems(tmp_path / "ok") == []
    assert cc.main(["--kind", "e15", "--out-dir", str(tmp_path / "ok"), "--dataset", "aqi36", "--scheme", "cluster",
                    "--deploy-start", "30", "--deploy-end", "32"]) == 0
    assert problems(tmp_path / "ok", 33)  # a deployment missing
    _chunk(tmp_path / "var", range(30, 32), variants=e15.OUTPUT_VARIANTS[:-1])
    assert any("lacks" in p for p in problems(tmp_path / "var"))
    _chunk(tmp_path / "extra", range(30, 32), variants=(*e15.OUTPUT_VARIANTS, "gam_nt_global"))
    assert any("unexpected variants" in p for p in problems(tmp_path / "extra"))
    _chunk(tmp_path / "base", range(30, 32), bases=("krg",))
    assert any("base lr" in p for p in problems(tmp_path / "base"))
    _chunk(tmp_path / "fail", range(30, 32), failures=1)
    assert any("failures.csv" in p for p in problems(tmp_path / "fail"))
    assert cc.expected_e15()[1] == frozenset(e15.OUTPUT_VARIANTS)
