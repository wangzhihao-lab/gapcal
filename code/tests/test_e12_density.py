"""Tests of code/e12_density.py on a hand-made line of seven sensors.

Sensors on a line at x = 0, 1, 3, 6, 10 (O, indices 0-4) and 8, 20 (targets, indices 5, 6); distance |x_i - x_j| km,
r_sph = 2.5. Hand-computed configurations (d1, d5, n_r):

* leave-one-out units (context O minus o, 4 sensors, d5 = 4th nearest): x=0 (1, 10, 1), x=1 (1, 9, 2),
  x=3 (2, 7, 1), x=6 (3, 6, 0), x=10 (4, 10, 0);
* Gamma = masks {0, 1} and {6, 10} (indices [0, 1], [3, 4]; context 3 sensors, d5 = 3rd nearest):
  x=0 (3, 10, 0), x=1 (2, 9, 1), x=6 (3, 6, 0), x=10 (7, 10, 0);
* targets (context O, 5 sensors): x=8 (2, 8, 2), x=20 (10, 20, 0).

Target x=8: loo_share_d1 = 3/5 (ties count), loo_share_dom = 1/5 (only x=10), gam_share_d1 = 4/4,
gam_share_dom = 3/4. Target x=20: all four shares 0. Leave-one-out d1 = (1, 1, 2, 3, 4): P50 2, P90 3.6, max 4;
target x=20 is above P90, x=8 is not.

Run from the project root: .venv/bin/python -m pytest code/tests/test_e12_density.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e7_common as ec
import e12_density as ed
import e12_splits as es

X = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 8.0, 20.0])
OBS = np.arange(5)
UNOBS = np.array([5, 6])


def _ds() -> SimpleNamespace:
    """The line dataset (only what the geometry reads)."""
    return SimpleNamespace(dist=np.abs(X[:, None] - X[None, :]), r_sph=2.5, road=None)


def _gamma() -> ec.GammaMasks:
    """Two masks {x=0, x=1} and {x=6, x=10}."""
    return ec.GammaMasks(masks=(np.array([0, 1]), np.array([3, 4])), types=np.zeros(2, dtype=int),
                         within=np.arange(2), fracs=np.full(2, 0.4), n_clusters=np.full(2, -1))


def test_deployment_density_hand_example() -> None:
    """Shares, quantiles and the above-P90 flag match the hand computation."""
    dd = ed.deployment_density(_ds(), OBS, UNOBS, _gamma(), es.cfg_e11())
    t = dd.targets.set_index("sensor")
    np.testing.assert_allclose(t.loc[5, ["d1", "log_d5", "n_r"]].to_numpy(dtype=float), [2.0, np.log(8.0), 2.0])
    np.testing.assert_allclose(t.loc[6, ["d1", "log_d5", "n_r"]].to_numpy(dtype=float), [10.0, np.log(20.0), 0.0])
    np.testing.assert_allclose(t.loc[5, list(ed.SHARE_COLS)].to_numpy(dtype=float), [0.6, 0.2, 1.0, 0.75])
    np.testing.assert_allclose(t.loc[6, list(ed.SHARE_COLS)].to_numpy(dtype=float), [0.0, 0.0, 0.0, 0.0])
    assert not bool(t.loc[5, "above_loo_p90"]) and bool(t.loc[6, "above_loo_p90"])
    s = dd.stats
    assert (s["n_loo"], s["n_gam"], s["n_obs"], s["n_targets"]) == (5.0, 4.0, 5.0, 2.0)
    assert s["loo_d1_p50"] == pytest.approx(2.0)
    assert s["loo_d1_p90"] == pytest.approx(3.6)
    assert s["loo_d1_max"] == pytest.approx(4.0)
    assert s["gam_d1_p50"] == pytest.approx(3.0)


def test_shares_dominance_ties_count() -> None:
    """z_u >= z_v componentwise with ties counted; a larger n_r (smaller -n_r) or smaller d1 is not as sparse."""
    phi_t = np.array([[1.0, 2.0, 3.0]])
    phi_u = np.array([[1.0, 2.0, 3.0],    # equal in every component: counts
                      [1.0, 2.0, 4.0],    # more context within r: denser
                      [0.99, 2.0, 3.0],   # nearer neighbour: denser
                      [1.5, 2.5, 0.0]])   # sparser in every component
    s_d1, s_dom = ed.shares(phi_t, phi_u)
    assert s_dom[0] == pytest.approx(0.5)
    assert s_d1[0] == pytest.approx(0.75)


def test_shares_empty_pool() -> None:
    """An empty pool gives NaN shares."""
    s_d1, s_dom = ed.shares(np.zeros((2, 3)), np.zeros((0, 3)))
    assert np.isnan(s_d1).all() and np.isnan(s_dom).all()


def test_share_bin_edges() -> None:
    """Bin edges: = 0, (0, 0.02], (0.02, 0.1], (0.1, 0.3], > 0.3."""
    x = pd.Series([0.0, 1e-9, 0.02, 0.0200001, 0.1, 0.3, 0.31])
    assert ed.share_bin(x).tolist() == ["= 0", "(0, 0.02]", "(0, 0.02]", "(0.02, 0.1]", "(0.02, 0.1]",
                                        "(0.1, 0.3]", "> 0.3"]
