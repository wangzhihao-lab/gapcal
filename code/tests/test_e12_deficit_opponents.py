"""Tests of code/e12_deficit_opponents.py on hand-made numbers.

Five deployments of one cell layout (aqi36, scheme s_k = random / cluster / isolated / random / cluster is irrelevant
for the deployment level) with delta = 1..5 and two fake opponents:
* A: cov = (0.95, 0.90, 0.85, 0.80, 0.75), strictly decreasing in delta -> Spearman(delta, cov) = -1.
* B: cov = (0.88, 0.91, 0.84, 0.87, 0.80) -> ranks (4, 5, 2, 3, 1), d = (-3, -3, 1, 1, 4), sum d^2 = 36,
  rho = 1 - 6 * 36 / (5 * 24) = -0.8.
Line: x = (0, 1, 2), y = (1, 3, 4): slope 1.5, intercept 7/6, R^2 = 1 - (1/6) / (14/3) = 27/28.
Bins: ten deployments with delta 1..10, five bins of two (edges at the 20/40/60/80% quantiles 2.8, 4.6, 6.4, 8.2);
cov = 0.80 + 0.01 * delta: bin means 0.815, 0.835, 0.855, 0.875, 0.895.
Missing deployment: opponent B lacks delta = 10, so its bin 5 has one deployment (cov 0.89).
Unbounded: share_pairs_inf mean 0.10 for B (> 5%) and 0.0 for A.

Run from the project root: .venv/bin/python -m pytest code/tests/test_e12_deficit_opponents.py -q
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

import e12_deficit_opponents as edo


def _delta(n: int, dataset: str = "aqi36") -> pd.DataFrame:
    return pd.DataFrame({"dataset": dataset, "scheme": "cluster", "deploy": np.arange(n), "base": "krg",
                         "delta": np.arange(1, n + 1, dtype=float), "n_tgt": 3})


def _opp(method: str, cov: list[float], inf: float = 0.0, deploys: list[int] | None = None) -> pd.DataFrame:
    d = list(range(len(cov))) if deploys is None else deploys
    return pd.DataFrame({"group": "cheap", "method": method, "score": "abs", "predictor": "krg", "base": "krg",
                         "dataset": "aqi36", "scheme": "cluster", "deploy": d, "cov": cov, "inf": inf})


def test_deploy_spearman_by_hand() -> None:
    frame = pd.concat([_opp("A", [0.95, 0.90, 0.85, 0.80, 0.75]), _opp("B", [0.88, 0.91, 0.84, 0.87, 0.80])])
    ds = edo.deploy_stats(edo.attach_delta(frame, _delta(5))).set_index("method")
    assert ds.loc["A", "rho_dep_env"] == pytest.approx(-1.0)
    assert ds.loc["B", "rho_dep_env"] == pytest.approx(-0.8)
    assert ds.loc["B", "rho_aqi36"] == pytest.approx(-0.8)
    assert ds.loc["A", "n_dep_env"] == 5
    assert ds.loc["A", "n_metr_la"] == 0


def test_linfit_by_hand() -> None:
    s, a, r2, n = edo.linfit(np.array([0.0, 1.0, 2.0]), np.array([1.0, 3.0, 4.0]))
    assert s == pytest.approx(1.5)
    assert a == pytest.approx(7.0 / 6.0)
    assert r2 == pytest.approx(27.0 / 28.0)
    assert n == 3
    assert np.isnan(edo.linfit(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0]))[0])


def test_cell_stats_by_hand() -> None:
    # three cells of one opponent: delta 0, 1, 2 and cov chosen so that gap_pp = 1, 3, 4
    rows = []
    for k, (sch, cov) in enumerate(zip(("random", "cluster", "isolated"), (0.89, 0.87, 0.86), strict=True)):
        rows.append({"group": "cheap", "method": "A", "score": "abs", "predictor": "krg", "base": "krg",
                     "dataset": "aqi36", "scheme": sch, "deploy": k, "cov": cov, "inf": 0.0, "delta": float(k)})
    cells = edo.cell_table(pd.DataFrame(rows))
    np.testing.assert_allclose(cells.set_index("scheme").loc[["random", "cluster", "isolated"], "gap_pp"],
                               [1.0, 3.0, 4.0])
    cs = edo.cell_stats(cells).iloc[0]
    assert cs["rho_cell_env"] == pytest.approx(1.0)
    assert cs["slope_pp"] == pytest.approx(1.5)
    assert cs["r2"] == pytest.approx(27.0 / 28.0)
    assert cs["n_cell_env"] == 3


def test_bins_by_hand_and_missing_deployment() -> None:
    delta = _delta(10)
    cov = list(0.80 + 0.01 * np.arange(1, 11))
    frame = pd.concat([_opp("A", cov), _opp("B", cov[:9], deploys=list(range(9)))])
    bins, edges = edo.bin_table(edo.attach_delta(frame, delta), delta)
    np.testing.assert_allclose(edges["n"], [2, 2, 2, 2, 2])
    np.testing.assert_allclose(edges["lo"], [1.0, 2.8, 4.6, 6.4, 8.2])
    b = bins.set_index("method")
    np.testing.assert_allclose(b.loc["A", [f"cov_{k}" for k in range(1, 6)]].astype(float),
                               [0.815, 0.835, 0.855, 0.875, 0.895])
    assert b.loc["B", "n_5"] == 1
    assert b.loc["B", "cov_5"] == pytest.approx(0.89)
    assert b.loc["A", "n_5"] == 2


def test_inf_flag() -> None:
    frame = pd.concat([_opp("A", [0.9] * 4, inf=0.0), _opp("B", [0.95] * 4, inf=0.10)])
    fl = edo.inf_flags(edo.attach_delta(frame, _delta(4))).set_index("method")
    assert not fl.loc["A", "unbounded"]
    assert fl.loc["B", "unbounded"]
    assert fl.loc["B", "inf_env"] == pytest.approx(0.10)


def test_gp_listed_under_both_bases(tmp_path: Path) -> None:
    d = tmp_path / "aqi36_cluster_30_31"
    d.mkdir()
    pd.DataFrame({"dataset": "aqi36", "scheme": "cluster", "deploy": [30, 30, 30, 5],
                  "predictor": ["gp", "lr", "idw", "gp"], "method": ["sw_snap_local", "condconf", "condconf",
                                                                     "sw_snap_local"],
                  "score": "abs", "cov": [0.9, 0.8, 0.7, 0.6], "share_pairs_inf": 0.0}).to_csv(d / "metrics.csv",
                                                                                               index=False)
    r = edo.read_opponents([tmp_path], "heavy", ("sw_snap_local", "condconf"))
    assert sorted(zip(r["method"], r["base"], strict=True)) == [("condconf", "lr"), ("sw_snap_local", "krg"),
                                                                ("sw_snap_local", "lr")]
    assert set(r["deploy"]) == {30}  # deploy 5 is outside E12_OURS_RANGES
