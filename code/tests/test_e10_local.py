"""Tests of code/e10_local.py (design plan/E10_design.md section 5).

1. AQI-36 cluster deployment 1 (slow, real data): g and pac give exactly E7's per-target coverage (sites.csv
   cov__<base>__ours_m__abs, cov__<base>__ours_pac__abs; E7 wrote them with %.6g, so the check is equality of the
   written strings and of the covered counts cov * n_pairs) and q0 equals the assumption check's targets.csv
   (written with %.10g: equal as written).
2. Difficulty model on synthetic data (b and the order of xi recovered), the shrinkage and the interpolation by hand
   (with the visible set O minus M).
3. Product kernel: lambda = inf (and very large) gives prep.m_idx and prep.pac_idx; a very small lambda selects the
   pseudo-units of the sensors nearest to the target.
4. Coverage and interval score by hand, q = inf; the location metrics by hand.
5. Writing and resuming (slow): 2 deployments, then --resume to 3, equal byte for byte to one run of 3 (targets.csv;
   deploy.csv without the timing columns sec_* and load1, which are wall-clock times).
6. The report on a small synthetic directory: one row of table 1 against numbers computed by hand.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e10_local.py -o log_cli=true --log-cli-level=INFO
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
from scipy import stats

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e10_local as e10
from uk_gate1 import stable_seed

logger = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
E7_SITES = ROOT / "runs" / "e7_20261109_201509" / "aqi36_0_300" / "sites.csv"
ASSUMP_TARGETS = ROOT / "runs" / "e7_assump_20261110" / "aqi36" / "targets.csv"
CFG = dataclasses.replace(ec.E7Config(), k_u=e10.K_U)
needs_data = pytest.mark.skipif(
    not ((DATA_DIR / "clean" / "aqi36.npz").exists() and E7_SITES.exists() and ASSUMP_TARGETS.exists()),
    reason="cleaned data, E7 sites.csv or the assumption check missing")


@pytest.fixture(scope="module")
def aqi36_cluster1() -> tuple[object, e10.E10Output]:
    """AQI-36 cluster deployment 1, with the prepared deployment."""
    ds = e10.load_dataset(DATA_DIR, "aqi36", CFG)
    return ds, e10.run_deployment(ds, "cluster", 1, CFG, keep_prepared=True)


# ----------------------------------------------------------------------------- 1. identity with E7


@needs_data
def test_g_pac_q0_match_e7(aqi36_cluster1: tuple[object, e10.E10Output]) -> None:
    """g and pac give E7's per-target coverage; q0 equals the assumption check."""
    _ds, out = aqi36_cluster1
    t = out.targets
    sites = pd.read_csv(E7_SITES)
    sites = sites[(sites["scheme"] == "cluster") & (sites["deploy"] == 1)].set_index("sensor")
    sites_str = pd.read_csv(E7_SITES, dtype=str, keep_default_na=False)
    sites_str = sites_str[(sites_str["scheme"] == "cluster") & (sites_str["deploy"] == "1")]
    sites_str = sites_str.set_index(sites_str["sensor"].astype(int))
    assert len(sites) == out.prep.unobs.size
    for base in e10.BASES:
        for var, method in (("g", "ours_m"), ("pac", "ours_pac")):
            mine = t[(t["base"] == base) & (t["variant"] == var)].set_index("sensor")
            want = sites_str.loc[mine.index, f"cov__{base}__{method}__abs"]
            # E7 wrote sites.csv with float_format %.6g: equal as written, and the covered counts are equal
            assert [f"{c:.6g}" for c in mine["cov"]] == want.tolist()
            n = mine["n_pairs"].to_numpy()
            np.testing.assert_array_equal(np.rint(mine["cov"].to_numpy() * n),
                                          np.rint(want.astype(float).to_numpy() * n))
    a = pd.read_csv(ASSUMP_TARGETS, dtype=str, keep_default_na=False)
    a = a[(a["dataset"] == "aqi36") & (a["scheme"] == "cluster") & (a["deploy"] == "1")
          & np.isclose(a["alpha"].astype(float), 0.1)]
    for base in e10.BASES:
        want = a[a["base"] == base].set_index(a[a["base"] == base]["sensor"].astype(int))["q0"]
        mine = t[(t["base"] == base) & (t["variant"] == "g")].set_index("sensor")["q0"]
        assert len(want) == len(mine)
        # written with %.10g by e7_assumptions: equal as written, and within 1e-9 relative
        assert [f"{x:.10g}" for x in mine] == want.loc[mine.index].tolist()
        np.testing.assert_allclose(mine.to_numpy(), want.loc[mine.index].astype(float).to_numpy(), rtol=1e-9, atol=0)
    assert set(t["variant"]) == set(e10.VARIANTS)
    assert len(t) == out.prep.unobs.size * len(e10.BASES) * len(e10.VARIANTS)


# ----------------------------------------------------------------------------- 2. difficulty model


def test_difficulty_model_synthetic_and_by_hand() -> None:
    """b and the order of xi are recovered; shrinkage and interpolation by hand."""
    rng = np.random.default_rng(stable_seed("e10-test-difficulty"))
    n_s = 40
    b_true = np.array([0.5, -0.3, 0.2])
    xi_true = rng.normal(0.0, 0.5, n_s)
    n_a = rng.integers(30, 61, n_s)
    sensor = np.repeat(np.arange(n_s), n_a)
    z = rng.normal(0.0, 1.0, (sensor.size, 3)) + xi_true[sensor, None] * 0.3  # z correlated with the sensor effect
    logq = 1.0 + z @ b_true + xi_true[sensor] + rng.normal(0.0, 0.05, sensor.size)
    logq[::17] = np.nan  # units without a valid half-width do not take part
    fit = e10.fit_difficulty(logq, z, sensor)
    assert np.max(np.abs(fit.b - b_true)) < 0.05
    assert stats.spearmanr(fit.xi, xi_true[fit.sensors]).statistic > 0.9
    assert fit.n_fit == int(np.isfinite(logq).sum())

    # by hand: sensor 0 has units z1 = 0, 1 with log Q = 1, 3 (within slope 2); sensor 1 one unit z1 = 5, log Q = 4
    z_h = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    f = e10.fit_difficulty(np.array([1.0, 3.0, 4.0]), z_h, np.array([0, 0, 1]))
    np.testing.assert_allclose(f.b, [2.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(f.m_a, [1.0, -6.0], atol=1e-12)  # mean(1 - 0, 3 - 2); 4 - 10
    assert f.b0 == pytest.approx(-2.5)
    np.testing.assert_allclose(f.xi, [2 / 7 * 3.5, 1 / 6 * -3.5], atol=1e-12)
    np.testing.assert_array_equal(f.n_a, [2, 1])

    # interpolation: sensors on a line at 0, 1, 2.5, 4, 7 km; xi of sensor 4 missing; K = 2
    pos = np.array([0.0, 1.0, 2.5, 4.0, 7.0])
    dist = np.abs(pos[:, None] - pos[None, :])
    xi_full = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    obs = np.arange(5)
    eps = e10.IDW_EPS_KM

    def w(d: float) -> float:
        return 1.0 / (d + eps)

    got = e10.unit_xi(dist, obs, (np.array([1]), np.array([1, 2]), np.array([0, 1, 2, 3])), xi_full, k=2)
    want_1 = (w(1.0) * 1 + w(1.5) * 3) / (w(1.0) + w(1.5))  # unit (1, {1}): sees 0, 2, 3
    want_2 = (w(1.0) * 1 + w(3.0) * 4) / (w(1.0) + w(3.0))  # unit (1, {1, 2}): sees 0, 3 only
    want_3 = (w(2.5) * 1 + w(1.5) * 4) / (w(2.5) + w(1.5))  # unit (2, {1, 2})
    np.testing.assert_allclose(got[:3], [want_1, want_2, want_3], rtol=1e-12)
    np.testing.assert_allclose(got[3:], 0.0)  # mask {0..3}: no visible sensor with a xi -> 0
    gp = e10.point_xi(dist, np.array([4]), np.arange(4), xi_full, k=2)
    np.testing.assert_allclose(gp, [(w(3.0) * 4 + w(4.5) * 3) / (w(3.0) + w(4.5))], rtol=1e-12)


# ----------------------------------------------------------------------------- 3. product kernel


@needs_data
def test_product_kernel_limits(aqi36_cluster1: tuple[object, e10.E10Output]) -> None:
    """lambda = inf or huge gives the Ours-M / Ours-PAC matching; lambda tiny picks the nearest sensors."""
    ds, out = aqi36_cluster1
    prep, z_t = out.prep, out.extra["z_t"]
    dist_t = ds.dist[prep.unobs]
    for lam in (math.inf, 1e9):
        mi, pi, m = e10.product_matches(z_t, prep.z_u, dist_t, prep.unit_sensor, lam, ds.r_sph, e10.K_U, CFG.m_max)
        np.testing.assert_array_equal(mi, prep.m_idx)
        np.testing.assert_array_equal(pi, prep.pac_idx)
        np.testing.assert_array_equal(m, prep.m)
    mi, pi, _m = e10.product_matches(z_t, prep.z_u, dist_t, prep.unit_sensor, 1e-6, ds.r_sph, e10.K_U, CFG.m_max)
    for v in range(prep.unobs.size):
        d_units = dist_t[v][prep.unit_sensor]
        sel = np.zeros(prep.unit_sensor.size, dtype=bool)
        sel[mi[v]] = True
        assert d_units[sel].max() <= d_units[~sel].min()
        ps = prep.unit_sensor[pi[v][pi[v] >= 0]]
        np.testing.assert_array_equal(np.sort(dist_t[v][ps]), dist_t[v][ps])  # PAC sensors by distance
    np.testing.assert_array_equal(out.extra["l_idx"][4.0],
                                  e10.product_matches(z_t, prep.z_u, dist_t, prep.unit_sensor, 4.0, ds.r_sph,
                                                      e10.K_U, CFG.m_max)[0])


# ----------------------------------------------------------------------------- 4. coverage, interval score


def test_coverage_score_and_location_by_hand() -> None:
    """Coverage and Winkler score by hand; q = inf covers with NaN score; no pair gives NaN."""
    err = np.array([[0.5, 3.0, 1.0], [1.5, 0.1, 2.0], [np.nan, 9.0, 0.2], [0.8, np.nan, 0.4]])
    keep = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]], dtype=bool)
    q = np.array([1.0, np.inf, 0.5])
    cov, score, n = e10.coverage_and_score(err, keep, q, 0.1)
    np.testing.assert_array_equal(n, [3, 3, 0])
    assert cov[0] == pytest.approx(2 / 3) and cov[1] == 1.0 and np.isnan(cov[2])
    want0 = np.mean([2.0, 2.0 + 20.0 * 0.5, 2.0])  # errors 0.5, 1.5, 0.8 at q = 1
    assert score[0] == pytest.approx(want0)
    assert np.isnan(score[1]) and np.isnan(score[2])

    lm = e10.location_metrics(np.array([1.0, 2.0, 4.0, np.inf, 1.0]), np.array([1.0, 3.0, 2.0, 1.0, np.nan]),
                              np.array([0.9, 0.85, 0.95, 1.0, np.nan]), level=0.6)
    # A = targets 0, 1, 2 (target 3 unbounded, target 4 no q0); qbar = 7/3
    assert lm["n"] == 3 and lm["excl"] == pytest.approx(0.25)
    assert lm["loc"] == pytest.approx(2 / 3) and lm["qbar"] == pytest.approx(7 / 3)
    assert lm["loc_uni"] == pytest.approx(2 / 3)  # 7/3 >= 1, 2; < 3
    # rank ceil(0.6 * 3) = 2: ratios q0/q = 1, 1.5, 0.5 -> c = 1; uniform: 2nd smallest q0 = 2
    assert lm["need_ratio"] == pytest.approx(1.0 * (7 / 3) / 2.0)
    assert lm["rho"] == pytest.approx(stats.spearmanr([1, 2, 4], [1, 3, 2]).statistic)


# ----------------------------------------------------------------------------- 5. writing and resuming


@needs_data
def test_resume_equals_one_run(tmp_path: Path) -> None:
    """2 deployments then --resume to 3 equal one run of 3 (targets.csv bytes; deploy.csv without timing)."""
    a, b = tmp_path / "a", tmp_path / "b"
    common = ["--data-dir", str(DATA_DIR), "--datasets", "aqi36", "--schemes", "random"]
    e10.main(["run", "--out-dir", str(a), "--log-file", str(tmp_path / "a.log"), *common, "--deploy-end", "2"])
    e10.main(["run", "--out-dir", str(a), "--log-file", str(tmp_path / "a.log"), *common, "--deploy-end", "3",
              "--resume"])
    e10.main(["run", "--out-dir", str(b), "--log-file", str(tmp_path / "b.log"), *common, "--deploy-end", "3"])
    assert (a / "targets.csv").read_bytes() == (b / "targets.csv").read_bytes()
    da, db = pd.read_csv(a / "deploy.csv"), pd.read_csv(b / "deploy.csv")
    keep = [c for c in da.columns if not (c.startswith("sec_") or c == "load1")]
    assert list(da.columns) == list(db.columns) and len(da) == 3
    assert da[keep].to_csv(index=False, float_format="%.10g") == db[keep].to_csv(index=False, float_format="%.10g")
    assert pd.read_csv(a / "failures.csv").empty
    assert not list(a.glob("*.tmp"))
    assert (a / "config.json").exists() and list(a.glob("config.resume_*.json"))


# ----------------------------------------------------------------------------- 6. report


def test_report_table1_row_by_hand(tmp_path: Path) -> None:
    """A synthetic run directory: the KRG g row of table 1 equals numbers computed by hand."""
    rows = []
    spec = {0: [(1.0, 0.9, 10, 2.5), (2.0, 0.8, 30, 5.0), (math.inf, 1.0, 10, np.nan)],
            1: [(1.0, 1.0, 20, 2.0), (1.0, 0.95, 20, 3.0), (3.0, np.nan, 0, np.nan)]}
    for dep, tg in spec.items():
        for s, (q, cov, n, isc) in enumerate(tg):
            for var in ("g", "n_match", "pac"):
                rows.append({"dataset": "aqi36", "scheme": "cluster", "deploy": dep, "sensor": s, "base": "krg",
                             "variant": var, "q": q, "cov": cov, "is": isc, "n_pairs": n, "q0": 1.5, "mu": np.nan,
                             "q_need": 1.5 if var == "n_match" else np.nan, "log_d1": 0.0, "n_dom": 10,
                             "flag": False, "m": np.nan})
    d = tmp_path / "run"
    d.mkdir()
    pd.DataFrame(rows).to_csv(d / "targets.csv", index=False)
    pd.DataFrame([{"dataset": "aqi36", "scheme": "cluster", "deploy": k, "n_units": 100,
                   **{f"sec_{s}": 1.0 for s in e10.STAGES}} for k in (0, 1)]).to_csv(d / "deploy.csv", index=False)
    out = tmp_path / "rep.md"
    text = e10.write_report([d], [], out)
    assert out.read_text() == text
    pooled = np.array([(9 + 24 + 10) / 50, (20 + 19) / 40])
    m = pooled.mean()
    half = stats.t.ppf(0.975, 1) * pooled.std(ddof=1) / math.sqrt(2)
    want = ["AQI-36 · cluster", "KRG", "g", "2", f"{100 * m:.1f}", f"[{100 * (m - half):.1f}, {100 * (m + half):.1f}]",
            f"{100 * np.quantile(pooled, 0.1):.1f}", "0.0", f"{100 * np.mean([2 / 3, 1.0]):.1f}",
            f"{np.mean([140 / 40, 2.0]):.4g}", f"{100 * np.mean([1 / 3, 0.0]):.1f}",
            f"{np.mean([(25 + 150) / 40, (40 + 60) / 40]):.4g}", "yes"]
    line = next(ln for ln in text.splitlines() if ln.startswith("| AQI-36 · cluster | KRG | g |"))
    assert [c.strip() for c in line.strip("|").split("|")] == want
    assert "## 3. Location level" in text and "## 4." in text
