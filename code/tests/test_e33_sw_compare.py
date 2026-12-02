"""Tests of code/e33_sw_compare.py: our SW and GSCP code against Sen & Saha's R output on one fold.

The fixture (code/tests/fixtures/e33_sw/, written by ``e33_sw_compare.py fixture --fold 1`` from the export of
code/e33_export.R, i.e. their own functions run on their PM2.5 data, random fold 1) holds the fitting and
calibration residuals, coordinates, covariance parameters and their per-monitor intervals. The tests assert that
our unchanged ``e7_opponents`` functions give the same intervals: within 1e-7 with our diagonal jitter (1e-9 c00;
observed 7e-9 for SW, 1.4e-8 for GSCP over all 20 folds) and within 1e-11 without it (observed 2e-14 and 3e-13).
A synthetic test pins down when our sLSCP threshold equals their LSCP threshold (their rule transcribed from
Simulation_codes/Utils.R, method_scp, thr()).

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e33_sw_compare.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_opponents as eo
import e33_sw_compare as sc

FIX = Path(__file__).resolve().parent / "fixtures" / "e33_sw"
FOLD = 1


def _fold(method: str) -> tuple[dict[str, np.ndarray], pd.Series]:
    pts = sc.load_points(FIX / f"points_{method}_fold{FOLD}.csv.gz")
    th = sc.load_theta(FIX / f"theta_{method}_fold{FOLD}.csv").iloc[0]
    return sc.fold_arrays(pts, FOLD), th


@pytest.mark.parametrize("method", ["w_fc", "gscp_rf_oob"])
def test_intervals_match_author(method: str) -> None:
    """Lower and upper bounds, scores, kriging moments and threshold equal theirs at every test monitor."""
    a, th = _fold(method)
    assert int(a["n_fit"]) == 457 and int(a["n_cal"]) == 229 and len(a["y"]) == 37
    # their own coverage flag is consistent with their bounds
    assert np.array_equal(((a["y"] >= a["lower"]) & (a["y"] <= a["upper"])).astype(float), a["covered"])
    for jit, tol in ((None, 1e-7), (0.0, 1e-11)):
        ours = sc.method_fold(method, a, th, jit=jit)
        assert np.max(np.abs(ours["lower"] - a["lower"])) < tol
        assert np.max(np.abs(ours["upper"] - a["upper"])) < tol
        assert np.max(np.abs(ours["krig_m"] - a["krig_m"])) < tol
        assert np.max(np.abs(ours["krig_v"] - a["krig_v"])) < tol
        assert np.max(np.abs(ours["score"] - a["score"])) < tol  # signed for SW, |.|/sd for GSCP
        q_r = (a["upper"] - a["lower"]) / 2.0 / a["scale"]
        assert np.max(np.abs(ours["q"] - q_r)) < tol
    if method == "w_fc":
        assert abs(float(th["q"]) - np.sort(np.abs(a["score"]))[math.ceil((1 - 0.1) * 230) - 1]) == 0.0


def test_parameter_conversion_matters() -> None:
    """The BRISC phi is an inverse range: reading it as our range (phi_km = phi) breaks the agreement."""
    a, th = _fold("w_fc")
    wrong = th.copy()
    wrong["phi"] = 1.0 / float(th["phi"])  # so that the harness's 1 / phi gives phi_km = phi
    ours = sc.method_fold("w_fc", a, wrong)
    assert np.max(np.abs(ours["upper"] - a["upper"])) > 1e-3


def test_matern_matches_geor() -> None:
    """Our transcription of geoR::matern equals geoR's values at fold 1's GSCP parameters."""
    mc = pd.read_csv(FIX / f"matern_check_fold{FOLD}.csv")
    th = sc.load_theta(FIX / f"theta_gscp_rf_oob_fold{FOLD}.csv").iloc[0]
    ours = sc.geor_matern(mc["u"].to_numpy(), float(th["range"]), float(th["smooth"]))
    ref = mc["matern"].to_numpy()
    assert np.max(np.abs(ours - ref) / np.maximum(np.abs(ref), 1e-300)) < 1e-12
    assert 0.0 < float(th["smooth"]) < 0.5  # fold 1: rougher than exponential (their GSCP fits the smoothness)


def test_adapters_restore_module_state() -> None:
    """The two context managers put e7_opponents back as it was, also after an exception."""
    orig_res, orig_jit = eo._residuals, eo._JITTER
    with pytest.raises(RuntimeError), sc.author_residuals(), sc.jitter(0.0):
        assert eo._residuals is not orig_res and eo._JITTER == 0.0
        raise RuntimeError
    assert eo._residuals is orig_res and eo._JITTER == orig_jit
    # outside the block our mean model (fitting-set mean) is back
    z = np.array([1.0, 3.0, 10.0])
    f, rf, rc = eo._residuals(z, np.array([0, 1]), np.array([2]))
    assert f == 2.0 and np.array_equal(rf, [-1.0, 1.0]) and np.array_equal(rc, [8.0])


def _their_lscp_threshold(delta: np.ndarray, d: np.ndarray, eta: float, al: float) -> float:
    """Their LSCP threshold for one target (Utils.R, method_scp, thr(), finite eta), transcribed."""
    mm = delta.size
    e = np.exp(-(d**2) / (2 * eta**2))
    w = e / (1 + e.sum())
    w0 = 1 / (1 + e.sum())
    target = math.floor((mm + 1) * al) / (mm + 1) - w0
    if target <= 0:
        return math.inf
    o = np.argsort(delta, kind="stable")
    tl = np.cumsum(w[o][::-1])[::-1]
    ks = np.nonzero(tl >= target)[0]
    return 0.0 if ks.size == 0 else float(delta[o][ks.max()])


def test_lscp_rule_equals_ours_when_m_plus_1_alpha_is_integer() -> None:
    """Same Gaussian kernel and self-weight 1; their level is floor((m+1) alpha)/(m+1) instead of alpha.

    With m = 229 calibration monitors (every PM2.5 fold) (m + 1) alpha = 23 is an integer and the two thresholds
    coincide; with m = 230 theirs is never smaller than ours and is larger for some targets.
    """
    rng = np.random.default_rng(20261125)
    larger = 0
    for m, same in ((229, True), (99, True), (230, False)):
        for _ in range(200):
            delta = np.abs(rng.normal(size=m))
            d = rng.uniform(0.0, 1.2, size=m)
            eta = float(rng.choice([0.05, 0.2, 0.4]))
            theirs = _their_lscp_threshold(delta, d, eta, 0.1)
            ours = float(eo._slscp_q(delta, np.arange(m), d[None, :], eta, 0.1)[0])
            if same:
                assert theirs == ours
            else:
                assert theirs >= ours
                larger += theirs > ours
    assert larger > 0
