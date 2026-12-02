"""Tests of code/e13_alpha_predcheck.py on small hand-made numbers (no file is read, a few seconds).

1. Deciles: delta = 0..19 gives ten bins of two targets (right-closed np.quantile edges), mean 2k + 0.5; coverage is
   pair-weighted over the targets with n_pairs > 0.
2. Polyline: nodes (0, .90), (1, .80), (3, .60) (given unsorted, plus a NaN node): 0.5 -> .85, 2 -> .70, the end nodes
   exact, outside on either side NaN (no extrapolation).
3. gamma: median of the non-NaN log ratios (+inf kept); none -> NaN.
4. D1 table: nodes delta (0, 1, 2, 3), C90 (.90, .86, .82, .78), gamma 0.5: shifted (-.5, .5, 1.5, 2.5), the first
   below the lowest node is not counted, predictions (.88, .84, .80). Measured (.95, .93, .90, .87): errors -5, -6, -7
   (MAE 6, bias -6); naive C90 + 5 points (.91, .87, .83): errors -2, -3, -4 (MAE 3): fails, shift worse than naive.
   Measured (., .89, .85, .79): errors -1, -1, +1 (MAE 1, bias -1/3), naive +2, +2, +4 (MAE 8/3): passes, better.
   gamma < 0 drops the top decile. Bounds inclusive; no counted decile -> no verdict.
5. D3 tiers: 24, 22 -> holds; 21, 20 -> middle; 19, 0 -> below 20.
6. Missing blocks: nothing present lists every block of make_jobs --phase e13_alpha (270 ours deployments); all ours
   present -> no ours block; one deployment removed -> one partial block.
7. D3 cells and missing cells: synthetic per-deployment rows (20 deployments, coverage .955 +- .002) in 21 of the 24
   cells -> 21 nominal, middle tier, the three empty cells listed with n 0, not nominal, not complete.
   cell_rows: a method absent from the cell is listed; a cell with fewer deployments than expected is not complete.
8. D1 wiring: delta = b . (z - z-bar_LOO) from a tiny geometry, widths per deployment and log ratio.

Run from the project root: .venv/bin/python -I -m pytest code/tests/test_e13_alpha_predcheck.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_vs_opponents as vo
import e13_alpha_predcheck as pc

# ----------------------------------------------------------------------------- 1-3


def test_deciles() -> None:
    delta = np.arange(20, dtype=float)
    cov90 = np.where(np.arange(20) % 2 == 0, 0.9, 0.8)
    n90 = np.where(np.arange(20) % 2 == 0, 1.0, 3.0)
    cov95 = np.full(20, 0.95)
    cov95[1] = 0.97
    n95 = np.ones(20)
    n95[0] = 0.0  # target 0 has no pair at 95%
    c = pc.decile_curve(delta, cov90, n90, cov95, n95)
    assert list(c["n_tgt"]) == [2] * 10
    np.testing.assert_allclose(c["delta_mean"], 2 * np.arange(10) + 0.5)
    np.testing.assert_allclose(c["cov90"], (0.9 + 3 * 0.8) / 4)
    assert c["cov95"].iloc[0] == pytest.approx(0.97)  # only target 1 counts in decile 1
    np.testing.assert_allclose(c["cov95"].iloc[1:], 0.95)


def test_polyline() -> None:
    xs = np.array([3.0, 0.0, 1.0, np.nan])
    ys = np.array([0.60, 0.90, 0.80, 0.5])
    got = pc.polyline(xs, ys, np.array([0.5, 2.0, 0.0, 3.0, -0.01, 3.01, np.nan]))
    np.testing.assert_allclose(got[:4], [0.85, 0.70, 0.90, 0.60])
    assert np.isnan(got[4:]).all()
    assert np.isnan(pc.polyline(np.array([np.nan]), np.array([1.0]), np.array([0.0]))).all()


def test_gamma_median() -> None:
    g, n = pc.gamma_median(np.log([2.0, 1.5, np.nan, 1.2]))
    assert (g, n) == (pytest.approx(math.log(1.5)), 3)
    g, n = pc.gamma_median(np.array([0.1, 0.2, np.inf]))
    assert (g, n) == (pytest.approx(0.2), 3)
    g, n = pc.gamma_median(np.array([np.nan]))
    assert math.isnan(g) and n == 0


# ----------------------------------------------------------------------------- 4


def _curve(cov95: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"decile": [1, 2, 3, 4], "n_tgt": 5, "lo": 0.0, "hi": 0.0,
                         "delta_mean": [0.0, 1.0, 2.0, 3.0], "cov90": [0.90, 0.86, 0.82, 0.78], "cov95": cov95})


def test_d1_fail_and_naive() -> None:
    t = pc.d1_table(_curve([0.95, 0.93, 0.90, 0.87]), 0.5)
    np.testing.assert_allclose(t["delta_shift"], [-0.5, 0.5, 1.5, 2.5])
    assert list(t["counted"]) == [False, True, True, True]
    np.testing.assert_allclose(t["pred_shift"].iloc[1:], [0.88, 0.84, 0.80])
    np.testing.assert_allclose(t["pred_naive"], [0.95, 0.91, 0.87, 0.83])
    e = pc.d1_errors(t)
    assert e["n_counted"] == 3
    assert e["mae_shift"] == pytest.approx(6.0) and e["bias_shift"] == pytest.approx(-6.0)
    assert e["mae_naive"] == pytest.approx(3.0) and e["bias_naive"] == pytest.approx(-3.0)
    assert pc.d1_verdict(e) == ("did not pass", "no")


def test_d1_pass_and_better() -> None:
    e = pc.d1_errors(pc.d1_table(_curve([0.95, 0.89, 0.85, 0.79]), 0.5))
    assert e["mae_shift"] == pytest.approx(1.0) and e["bias_shift"] == pytest.approx(-1.0 / 3.0)
    assert e["mae_naive"] == pytest.approx(8.0 / 3.0)
    assert pc.d1_verdict(e) == ("counts as passed", "yes")


def test_d1_negative_gamma_drops_top() -> None:
    t = pc.d1_table(_curve([0.95, 0.91, 0.87, 0.83]), -0.5)
    assert list(t["counted"]) == [True, True, True, False]


def test_d1_bounds() -> None:
    base = {"n_counted": 2.0, "mae_shift": 2.0, "bias_shift": -1.5, "mae_naive": 2.0, "bias_naive": 0.0}
    assert pc.d1_verdict(base) == ("counts as passed", "yes")
    assert pc.d1_verdict({**base, "bias_shift": 1.5 + 1e-6})[0] == "did not pass"
    assert pc.d1_verdict({**base, "mae_shift": 2.0 + 1e-6})[0] == "did not pass"
    assert pc.d1_verdict({**base, "n_counted": 0.0})[0].startswith("undetermined")
    assert pc.in_range(0.76, pc.D2_RANGE) and pc.in_range(0.88, pc.D2_RANGE)
    assert not pc.in_range(0.7599, pc.D2_RANGE) and not pc.in_range(float("nan"), pc.D2_RANGE)


# ----------------------------------------------------------------------------- 5-6


def test_d3_tiers() -> None:
    assert pc.d3_tier(24).startswith("≥ 22") and pc.d3_tier(22).startswith("≥ 22")
    assert pc.d3_tier(21).startswith("20–21") and pc.d3_tier(20).startswith("20–21")
    assert pc.d3_tier(19).startswith("fewer than 20") and pc.d3_tier(0).startswith("fewer than 20")


def test_blocks() -> None:
    exp = pc._keys(pc.expected_deploys())
    assert len(exp) == 270
    none = pc.block_status({})
    assert none[none["driver"] == "ours"]["n_expected"].sum() == 270
    assert (none["n_present"] == 0).all()
    full = pc.block_status({"ours": exp})
    assert not (full["driver"] == "ours").any()
    drop = min(exp)
    part = pc.block_status({"ours": exp - {drop}})
    p = part[part["driver"] == "ours"]
    assert len(p) == 1 and int(p["n_present"].iloc[0]) == int(p["n_expected"].iloc[0]) - 1


# ----------------------------------------------------------------------------- 7


def _rows(ds: str, sc: str, base: str, n: int, method: str = pc.MAIN, cov: float = 0.955) -> pd.DataFrame:
    covs = cov + 0.002 * np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    return pd.DataFrame({"dataset": ds, "scheme": sc, "base": base, "source": "e11", "method": method, "score": "abs",
                         "predictor": base, "deploy": np.arange(30, 30 + n), "cov": covs, "loc_all": np.nan,
                         "width": 1.0, "inf_pairs": 0.0, "is": 1.0, "is_mean": np.nan, "n_pairs": 10.0,
                         "n_times": np.nan})[vo.COLUMNS]


def test_d3_missing_cells() -> None:
    n_exp = {(str(a), str(b)): int(n) for (a, b), n in
             pc.expected_deploys().groupby(["dataset", "scheme"]).size().items()}
    cells = [(d, s, b) for d in pc.D3_DATASETS for s in pc.SCHEMES for b in pc.BASES]
    skip = set(cells[:3])
    f95 = pd.concat([_rows(d, s, b, n_exp[(d, s)]) for d, s, b in cells if (d, s, b) not in skip], ignore_index=True)
    d3 = pc.run_d3(f95, pd.DataFrame(columns=vo.COLUMNS), n_exp)
    main = d3[d3["item"] == "D3"]
    assert len(main) == 24 and int(main["nominal95"].sum()) == 21
    assert pc.d3_tier(int(main["nominal95"].sum())).startswith("20–21")
    empty = main[main["n_dep"] == 0]
    assert len(empty) == 3 and not empty["nominal95"].any() and not empty["complete"].any()
    assert main[main["n_dep"] > 0]["complete"].all()
    nrel = d3[d3["item"] == "D3-NREL"]
    assert len(nrel) == 2 and (nrel["n_dep"] == 0).all()


def test_cell_rows_absent_and_partial() -> None:
    n_exp = {("aqi437", "cluster"): 20, ("aqs_pm25", "cluster"): 10}
    f = pd.concat([_rows("aqi437", "cluster", "krg", 20, "scp_b", 0.80),
                   _rows("aqs_pm25", "cluster", "krg", 7, "scp_b", 0.82)], ignore_index=True)
    rows, absent = pc.cell_rows(f, pd.DataFrame(columns=vo.COLUMNS), pc.GAP_CELLS, pc.CLASS1, "D2", n_exp)
    assert len(rows) == 2
    assert list(rows["complete"]) == [True, False]
    assert "aqi437 cluster: lscp_jx" in absent and "aqs_pm25 cluster: scp_a" in absent
    assert pc.range_verdict(rows, pc.D2_RANGE)[0] == "holds"


# ----------------------------------------------------------------------------- 8


def test_d1_wiring() -> None:
    geo = pd.DataFrame({"dataset": "aqi36", "scheme": "cluster", "deploy": [30, 30, 31, 31], "sensor": [1, 2, 1, 2],
                        "z1": [1.0, 0.0, 2.0, 0.0], "z2": 0.0, "z3": 0.0})
    gdep = pd.DataFrame({"dataset": "aqi36", "scheme": "cluster", "deploy": [30, 31], "zl1": [0.5, 1.0], "zl2": 0.0,
                         "zl3": 0.0, "zg1": 0.0, "zg2": 0.0, "zg3": 0.0})
    slopes = pd.DataFrame({"dataset": "aqi36", "scheme": "cluster", "deploy": [30, 31], "b1_krg": [2.0, 1.0],
                           "b2_krg": 0.0, "b3_krg": 0.0, "b1_lr": 1.0, "b2_lr": 0.0, "b3_lr": 0.0})

    def targets(w: dict[int, float]) -> pd.DataFrame:
        rows = [{"dataset": "aqi36", "scheme": "cluster", "deploy": d, "sensor": s, "base": b, "variant": pc.SCPB,
                 "cov": 0.9, "n_pairs": 10, "width": w[d]} for d in (30, 31) for s in (1, 2) for b in pc.BASES]
        return pd.DataFrame(rows)

    m, wd, _chk = pc.d1_inputs(geo, gdep, slopes, targets({30: 2.0, 31: 4.0}), targets({30: 3.0, 31: 4.0}))
    k = m[m["base"] == "krg"].sort_values(["deploy", "sensor"])
    np.testing.assert_allclose(k["delta"], [1.0, -1.0, 1.0, -1.0])  # 2 (1 - .5), 2 (0 - .5), 1 (2 - 1), 1 (0 - 1)
    w = wd[wd["base"] == "krg"].sort_values("deploy")
    np.testing.assert_allclose(w["log_ratio"], [math.log(1.5), 0.0])
    _tab, err, n_dep = pc.run_d1(m, wd, "krg")
    assert n_dep == 2 and err["gamma"] == pytest.approx(math.log(1.5) / 2)


def test_readings_listed() -> None:
    assert len(pc.READINGS) == 9 and all(r.startswith(f"R{k + 1} ") for k, r in enumerate(pc.READINGS))
