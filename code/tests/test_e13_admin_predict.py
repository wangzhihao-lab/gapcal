"""Tests of code/e13_admin_predict.py on hand-made numbers.

1. Line: x = (0, 1, 2, 3), y = (0.90, 0.85, 0.82, 0.75). x-bar 1.5, y-bar 0.83, Sxx 5, Sxy -0.24: slope -0.048,
   intercept 0.902; fitted (0.902, 0.854, 0.806, 0.758); residuals (-0.002, -0.004, +0.014, -0.008); sorted
   (-0.008, -0.004, -0.002, 0.014): q0.1 at position 0.3 = -0.0068, q0.9 at position 2.7 = 0.0092.
   SSres 280e-6, SStot 0.0118, R^2 = 1 - 0.00028 / 0.0118.
2. Clipping: x = -5 gives 1.142 -> 1 (and lo 1); x = 20 gives -0.058 -> 0 (hi -0.0488 -> 0); x = 1 gives 0.854,
   interval (0.8472, 0.8632).
3. Constant: y = (0.90, 0.80, 0.85, 0.95, 0.70), mean 0.84, residuals sorted (-0.14, -0.04, 0.01, 0.06, 0.11):
   q0.1 at position 0.4 = -0.10, q0.9 at position 3.6 = 0.09.
4. Median slopes: network A, three deployments, b1_krg (1, 3, 2) -> 2, b2_krg (0.5, 0.1, 0.2) -> 0.2,
   b1_lr (4, 5, 100) -> 5 (component-wise median).
5. Deployment summary of target deltas (0.1, 0.5, 0.3, 0.9): mean 0.45, median 0.4, P90 at position 2.7 of the
   sorted values = 0.5 + 0.7 * 0.4 = 0.78, share > 0.4 = 0.5. Target delta: z = (1, 0, 2), zl = (0.5, 0, 1),
   b = (2, 1, -1): 1 + 0 - 1 = 0.
6. compare: pred (0.90, 0.80, 0.70, 0.85), actual (0.88, 0.70, 0.75, 0.86); ranks (4, 2, 1, 3) vs (4, 1, 2, 3),
   sum d^2 = 2, rho = 1 - 6 * 2 / (4 * 15) = 0.8; MAE (0.02 + 0.10 + 0.05 + 0.01) / 4 = 0.045; interval pred +- 0.03:
   inside 2 of 4.
7. Actual coverage from targets.csv: n_pairs 10 / 30, cov 0.9 / 0.7 -> pooled 0.75; a deployment below 1000 is
   dropped.

Run from the project root: .venv/bin/python -m pytest code/tests/test_e13_admin_predict.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e11_dev as e11
import e13_admin_predict as eap

X = np.array([0.0, 1.0, 2.0, 3.0])
Y = np.array([0.90, 0.85, 0.82, 0.75])


def test_fit_line_hand() -> None:
    f = eap.fit_line(X, Y)
    assert f.slope == pytest.approx(-0.048)
    assert f.intercept == pytest.approx(0.902)
    assert f.r2 == pytest.approx(1.0 - 0.00028 / 0.0118)
    assert f.n == 4
    assert f.r_lo == pytest.approx(-0.0068)
    assert f.r_hi == pytest.approx(0.0092)
    assert (f.x_min, f.x_max) == (0.0, 3.0)


def test_fit_line_drops_nan_and_degenerate() -> None:
    f = eap.fit_line(np.array([0.0, 1.0, 2.0, 3.0, np.nan]), np.array([*Y, 0.1]))
    assert f.slope == pytest.approx(-0.048)
    g = eap.fit_line(np.array([1.0, 1.0, 1.0]), np.array([0.8, 0.9, 1.0]))
    assert np.isnan(g.slope) and np.isnan(g.r_lo)


def test_apply_rule_clip() -> None:
    f = eap.fit_line(X, Y)
    p, lo, hi = eap.apply_rule(f, np.array([-5.0, 20.0, 1.0]))
    assert p[0] == 1.0 and lo[0] == 1.0 and hi[0] == 1.0
    assert p[1] == 0.0 and lo[1] == 0.0 and hi[1] == 0.0
    assert p[2] == pytest.approx(0.854)
    assert lo[2] == pytest.approx(0.8472)
    assert hi[2] == pytest.approx(0.8632)


def test_const_fit_hand() -> None:
    f = eap.const_fit(np.array([0.90, 0.80, 0.85, 0.95, 0.70, np.nan]))
    assert f.intercept == pytest.approx(0.84)
    assert f.slope == 0.0 and f.n == 5
    assert f.r_lo == pytest.approx(-0.10)
    assert f.r_hi == pytest.approx(0.09)
    p, lo, hi = eap.apply_rule(f, np.array([3.0]))
    assert (p[0], lo[0], hi[0]) == pytest.approx((0.84, 0.74, 0.93))


def test_median_slopes() -> None:
    s = pd.DataFrame({"dataset": ["A"] * 3 + ["B"], "scheme": ["random", "cluster", "isolated", "random"],
                      "deploy": [1, 2, 3, 1],
                      "b1_krg": [1.0, 3.0, 2.0, 9.0], "b2_krg": [0.5, 0.1, 0.2, 9.0], "b3_krg": [0.0, 0.0, 1.0, 9.0],
                      "b1_lr": [4.0, 5.0, 100.0, 7.0], "b2_lr": [1.0, 1.0, 1.0, 7.0], "b3_lr": [0.0, 0.0, 0.0, 7.0]})
    m = eap.median_slopes(s).set_index(["dataset", "base"])
    assert m.loc[("A", "krg"), ["b1", "b2", "b3"]].tolist() == [2.0, 0.2, 0.0]
    assert m.loc[("A", "lr"), "b1"] == 5.0
    assert m.loc[("A", "krg"), "n_dep"] == 3
    assert m.loc[("B", "lr"), "b3"] == 7.0


def test_target_delta_and_summary() -> None:
    geo = pd.DataFrame({"dataset": "A", "scheme": "cluster", "deploy": 1000, "sensor": [0],
                        "z1": [1.0], "z2": [0.0], "z3": [2.0]})
    gdep = pd.DataFrame({"dataset": ["A"], "scheme": ["cluster"], "deploy": [1000], "zl1": [0.5], "zl2": [0.0],
                         "zl3": [1.0]})
    med = pd.DataFrame({"dataset": ["A", "A"], "base": ["krg", "lr"], "n_dep": [1, 1], "b1": [2.0, 0.0],
                        "b2": [1.0, 0.0], "b3": [-1.0, 1.0]})
    t = eap.target_delta(geo, gdep, med).set_index("base")
    assert t.loc["krg", "delta"] == pytest.approx(0.0)
    assert t.loc["lr", "delta"] == pytest.approx(1.0)
    d = pd.DataFrame({"dataset": "A", "scheme": "cluster", "deploy": 1000, "sensor": range(4), "base": "krg",
                      "delta": [0.1, 0.5, 0.3, 0.9]})
    s = eap.deploy_summary(d).iloc[0]
    assert s["n_tgt"] == 4
    assert s["delta_mean"] == pytest.approx(0.45)
    assert s["delta_median"] == pytest.approx(0.4)
    assert s["delta_p90"] == pytest.approx(0.78)
    assert s["share_gt"] == pytest.approx(0.5)


def test_fit_rules_and_predict() -> None:
    rows = []
    for base in eap.BASES:
        for k, (x, y) in enumerate(zip(X, Y, strict=True)):
            rows.append({"dataset": "aqi437", "scheme": "cluster" if k < 2 else "random", "deploy": k, "base": base,
                         "delta_mean": x, "delta_own": x, "cov_loo_global_sc": y, "cov_loo_t_sc": y,
                         "cov_gam_nt_global": [0.9, 0.8, 0.1, 0.1][k], "cov_t_gbm": 0.9})
    rules = eap.fit_rules(pd.DataFrame(rows))
    adm = pd.DataFrame({"dataset": ["aqi437"] * 2, "scheme": "cluster", "deploy": [1000, 1000],
                        "base": list(eap.BASES), "delta_mean": [1.0, 1.0]})
    p = eap.predict(adm, rules)
    assert p["pred_loo_global_sc"].tolist() == pytest.approx([0.854, 0.854])
    assert p["lo_loo_t_sc"].tolist() == pytest.approx([0.8472, 0.8472])
    assert p["pred_gam_nt_global"].tolist() == pytest.approx([0.85, 0.85])  # cluster deployments only
    assert p["pred_pool_loo_global_sc"].tolist() == pytest.approx([0.854, 0.854])


def _long(pred: list[float], half: float = 0.03) -> pd.DataFrame:
    n = len(pred)
    p = np.array(pred)
    return pd.DataFrame({"dataset": "aqi437", "deploy": 1000 + np.arange(n), "unit_type": "city",
                         "unit_id": [str(i) for i in range(n)], "base": "krg", "variant": "loo_global_sc",
                         "version": "network", "pred": p, "lo": p - half, "hi": p + half})


def test_compare_hand() -> None:
    actual = pd.DataFrame({"dataset": "aqi437", "deploy": 1000 + np.arange(4), "base": "krg",
                           "variant": "loo_global_sc", "cov": [0.88, 0.70, 0.75, 0.86]})
    tab = eap.compare_table(_long([0.90, 0.80, 0.70, 0.85]), actual)
    s = eap.summarise_compare(tab)
    row = s[s["set"] == "aqi437"].iloc[0]
    assert row["n"] == 4
    assert row["rho"] == pytest.approx(0.8)
    assert row["mae"] == pytest.approx(0.045)
    assert row["inside"] == pytest.approx(0.5)
    assert s[s["set"] == "all"].iloc[0]["rho"] == pytest.approx(0.8)


def test_compare_cheap_maps_to_scp_b() -> None:
    actual = pd.DataFrame({"dataset": "aqi437", "deploy": 1000 + np.arange(4), "base": "krg",
                           "variant": eap.CHEAP_METHOD, "cov": [0.88, 0.70, 0.75, 0.86]})
    tab = eap.compare_table(_long([0.90, 0.80, 0.70, 0.85]), actual)
    assert len(tab) == 4 and set(tab["variant"]) == {eap.CHEAP_METHOD}
    assert eap.summarise_compare(tab).iloc[0]["mae"] == pytest.approx(0.045)


def test_read_actual_ours(tmp_path: Path) -> None:
    rows = []
    for dep in (30, 1000):
        for sensor, (n, c) in enumerate(((10, 0.9), (30, 0.7))):
            rows.append({"dataset": "aqi437", "scheme": "cluster", "deploy": dep, "sensor": sensor, "base": "krg",
                         "variant": "loo_t_sc", "cov": c, "width": 2.0, "is": 3.0, "n_pairs": n, "q0": 1.0,
                         "kappa": 1.0, "mu": 0.0, "log_d1": 0.0, "n_dom": 0, "flag": 0, "m": 0})
    d = tmp_path / "aqi437_cluster_1000_1001"
    d.mkdir()
    pd.DataFrame(rows)[list(e11.TARGET_COLUMNS)].to_csv(d / "targets.csv", index=False)
    a = eap.read_actual_ours(tmp_path)
    assert len(a) == 1
    assert a.iloc[0]["deploy"] == 1000
    assert a.iloc[0]["cov"] == pytest.approx(0.75)
