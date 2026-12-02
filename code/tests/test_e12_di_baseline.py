"""Tests of code/e12_di_baseline.py on hand-made numbers.

1. Line geometry (as test_e12_deficit_index): sensors at x = 0, 1, 3, 6, 10 observed, 8 and 20 targets.
   d1 = (2, 10). Pairwise distances among O: 1, 3, 6, 10, 2, 5, 9, 3, 7, 4 (sum 50, 10 pairs): dbar = 5.
   DI = (0.4, 2.0); log DI = (log 0.4, log 2).
   Leave-one-out d1 of O: 1, 1, 2, 3, 4; mean log = log(24) / 5. relative DI = log d1 - log(24) / 5.
2. Floor: two co-located observed sensors (x = 0, 0) and one at 4, target at 0: d1 = 0, DI = 0, log DI =
   log 1e-3 - log dbar with dbar = (0 + 4 + 4) / 3; leave-one-out d1 = (0, 0, 4) floored to (1e-3, 1e-3, 4).
3. monotone_down: (5, 4, 4, 3) non-increasing, 0 rises; (5, 6, 4, 5) 2 rises.
4. cell_table: gap = 0.9 - mean coverage over deployments; index means over deployments.

Run from the project root: .venv/bin/python -m pytest code/tests/test_e12_di_baseline.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e12_di_baseline as edb


def _dist(x: np.ndarray) -> np.ndarray:
    return np.abs(x[:, None] - x[None, :])


def test_line_geometry() -> None:
    """DI, log DI and relative DI against the hand values of item 1."""
    x = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 8.0, 20.0])
    g = edb.deployment_di(_dist(x), np.arange(5), np.array([5, 6]))
    np.testing.assert_allclose(g.d1, [2.0, 10.0])
    assert g.dbar == pytest.approx(5.0)
    np.testing.assert_allclose(g.di, [0.4, 2.0])
    np.testing.assert_allclose(g.log_di, [math.log(0.4), math.log(2.0)])
    assert g.mean_loo_logd1 == pytest.approx(math.log(24.0) / 5.0)
    np.testing.assert_allclose(g.rel_di, [math.log(2.0) - math.log(24.0) / 5.0,
                                          math.log(10.0) - math.log(24.0) / 5.0])


def test_floor() -> None:
    """Co-located sensors: item 2."""
    x = np.array([0.0, 0.0, 4.0, 0.0])
    g = edb.deployment_di(_dist(x), np.array([0, 1, 2]), np.array([3]))
    dbar = 8.0 / 3.0
    assert g.dbar == pytest.approx(dbar)
    np.testing.assert_allclose(g.di, [0.0])
    np.testing.assert_allclose(g.log_di, [math.log(1e-3) - math.log(dbar)])
    m = (2 * math.log(1e-3) + math.log(4.0)) / 3.0
    np.testing.assert_allclose(g.rel_di, [math.log(1e-3) - m])


def test_too_few_observed() -> None:
    """One observed sensor has no pairwise distance."""
    with pytest.raises(ValueError):
        edb.deployment_di(_dist(np.array([0.0, 1.0])), np.array([0]), np.array([1]))


def test_monotone_down() -> None:
    """Item 3."""
    assert edb.monotone_down(np.array([5.0, 4.0, 4.0, 3.0])) == (True, 0)
    assert edb.monotone_down(np.array([5.0, 6.0, 4.0, 5.0])) == (False, 2)


def test_cell_table() -> None:
    """Item 4: two deployments of one cell, one of another."""
    rows = []
    for dep, cov, v in ((0, 0.8, 1.0), (1, 0.9, 3.0)):
        rows.append({"dataset": "aqi36", "scheme": "cluster", "deploy": dep, "base": "krg", "cov": cov,
                     **{i: v for i in edb.INDEX_COLS}})
    rows.append({"dataset": "aqi36", "scheme": "random", "deploy": 0, "base": "krg", "cov": 0.91,
                 **{i: -1.0 for i in edb.INDEX_COLS}})
    c = edb.cell_table(pd.DataFrame(rows)).set_index("scheme")
    assert c.loc["cluster", "n_dep"] == 2
    assert c.loc["cluster", "di"] == pytest.approx(2.0)
    assert c.loc["cluster", "gap"] == pytest.approx(0.9 - 0.85)
    assert c.loc["random", "gap"] == pytest.approx(0.9 - 0.91)
