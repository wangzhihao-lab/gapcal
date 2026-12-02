"""Tests of code/e12_deficit_index.py on hand-made numbers.

1. Index: z_t rows (1, 0, -1) and (-0.5, 2, 0), zbar = (0.5, 1, -1), b = (2, -1, 0.5).
   delta: (0.5, -1, 0) . b = 1 + 1 + 0 = 2; (-1, 1, 1) . b = -2 - 1 + 0.5 = -2.5.
   d1 only: 2 * 0.5 = 1; 2 * (-1) = -2.
2. Standardisation on the line of test_e12_density (sensors x = 0, 1, 3, 6, 10 observed, 8 and 20 targets, r_sph
   2.5, Gamma = masks {0, 1}, {6, 10}): Gamma unit configurations (d1, d5, n_r) = (3, 10, 0), (2, 9, 1), (3, 6, 0),
   (7, 10, 0). Under uk_gate1.feature_transform the first two components are logs, so the hand values are
   mean = (mean log d1, mean log d5, 0.25) and std = population std; n_r: mean 0.25, std sqrt(3/16).
   The leave-one-out units have n_r = (1, 2, 1, 0, 0): zbar_loo,3 = (0.8 - 0.25) / sqrt(3/16).
3. Deciles of 1..20 (edges 1, 2.9, 4.8, ...): 10 bins of 2; a value equal to an inner edge goes to the lower bin.

Run from the project root: .venv/bin/python -m pytest code/tests/test_e12_deficit_index.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e12_deficit_index as edi
import e12_splits as es

X = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 8.0, 20.0])
OBS = np.arange(5)
UNOBS = np.array([5, 6])


def _ds() -> SimpleNamespace:
    return SimpleNamespace(dist=np.abs(X[:, None] - X[None, :]), r_sph=2.5, road=None)


def _gamma() -> ec.GammaMasks:
    return ec.GammaMasks(masks=(np.array([0, 1]), np.array([3, 4])), types=np.zeros(2, dtype=int),
                         within=np.arange(2), fracs=np.full(2, 0.4), n_clusters=np.full(2, -1))


def test_delta_by_hand() -> None:
    z_t = np.array([[1.0, 0.0, -1.0], [-0.5, 2.0, 0.0]])
    zbar = np.array([0.5, 1.0, -1.0])
    b = np.array([2.0, -1.0, 0.5])
    np.testing.assert_allclose(edi.delta_index(z_t, zbar, b), [2.0, -2.5])
    np.testing.assert_allclose(edi.delta_d1(z_t, zbar, b), [1.0, -2.0])
    # Gamma version with zbar = 0 is b . z
    np.testing.assert_allclose(edi.delta_index(z_t, np.zeros(3), b), z_t @ b)


def test_standardisation_by_hand() -> None:
    dz = edi.deployment_z(_ds(), OBS, UNOBS, _gamma(), es.cfg_e11())
    raw = np.array([[3, 10, 0], [2, 9, 1], [3, 6, 0], [7, 10, 0]], dtype=float)
    # the first two components are logs of the distances (checked against the raw configurations)
    np.testing.assert_allclose(np.exp(dz.phi_u[:, :2]), raw[:, :2], rtol=1e-12)
    np.testing.assert_array_equal(dz.phi_u[:, 2], raw[:, 2])
    exp_mean = np.array([np.log(raw[:, 0]).mean(), np.log(raw[:, 1]).mean(), 0.25])
    exp_std = np.array([np.log(raw[:, 0]).std(), np.log(raw[:, 1]).std(), np.sqrt(3.0 / 16.0)])
    np.testing.assert_allclose(dz.mean, exp_mean, rtol=1e-12)
    np.testing.assert_allclose(dz.std, exp_std, rtol=1e-12)
    np.testing.assert_allclose(dz.zbar_gam, 0.0, atol=1e-12)
    assert dz.n_loo == 5
    assert dz.zbar_loo[2] == pytest.approx((0.8 - 0.25) / np.sqrt(3.0 / 16.0))
    # targets: x=8 (2, 8, 2), x=20 (10, 20, 0)
    np.testing.assert_allclose(dz.z_t[:, 2], (np.array([2.0, 0.0]) - 0.25) / np.sqrt(3.0 / 16.0))
    np.testing.assert_allclose(dz.z_t[:, 0], (np.log([2.0, 10.0]) - exp_mean[0]) / exp_std[0])


def test_deciles_boundaries() -> None:
    x = np.arange(1.0, 21.0)
    lab, edges = edi.decile_labels(x)
    assert edges[0] == 1.0 and edges[-1] == 20.0
    np.testing.assert_array_equal(np.bincount(lab, minlength=10), np.full(10, 2))
    np.testing.assert_array_equal(lab, np.repeat(np.arange(10), 2))
    # a value on an inner edge: 5 values 0, 1, 2, 3, 4 into 2 bins -> edge 2; 2 goes to the lower bin
    lab2, edges2 = edi.decile_labels(np.array([0.0, 1.0, 2.0, 3.0, 4.0]), n_bins=2)
    assert edges2[1] == 2.0
    np.testing.assert_array_equal(lab2, [0, 0, 0, 1, 1])


def test_spearman_drops_nan() -> None:
    rho, _p, n = edi.spearman(np.array([1.0, 2.0, 3.0, np.nan, 5.0]), np.array([2.0, 4.0, 9.0, 1.0, np.inf]))
    assert n == 4
    assert rho == pytest.approx(1.0)
