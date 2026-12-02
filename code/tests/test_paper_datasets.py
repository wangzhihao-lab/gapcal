"""Tests of code/paper_datasets.py on hand-made geometry.

Seven sensors on a line at x = 0, 1, 3, 6, 10, 8, 20 (indices 0-6), distance |x_i - x_j| km. Hand-computed:

* A: T = {5, 6} (x = 8, 20). Leave-one-out NN of O = (1, 1, 2, 3, 4): median 2, 0.9 quantile 3.6.
  Target NN = (2, 10): median 6, ratio 3, share above 3.6 = 1/2, frac 2/7.
* B: T = {0} (x = 0). Leave-one-out NN of O (x = 1, 3, 6, 10, 8, 20) = (2, 2, 2, 2, 2, 10): median 2, 0.9 quantile
  6. Target NN = 1: ratio 0.5, share 0, frac 1/7.
* C: T = {4, 6} (x = 10, 20). Leave-one-out NN of O (x = 0, 1, 3, 6, 8) = (1, 1, 2, 2, 2): median 2, 0.9 quantile 2.
  Target NN = (2, 12): median 7, ratio 3.5; x = 10 equals the quantile and does not count (strict), share 1/2.
* Cell A, B, C: medians over deployments ratio 3, target NN 6, share 1/2; pooled share 2/5. The pooled median of the
  target distances (2, 10, 1, 2, 12) would be 2, not 6: the order "within, then across deployments" matters.

Run from the project root: .venv/bin/python -m pytest code/tests/test_paper_datasets.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import paper_datasets as pd_
from uk_core import EARTH_RADIUS_KM

X = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 8.0, 20.0])
DIST = np.abs(X[:, None] - X[None, :])


def _dep(deploy: int, targets: list[int]) -> pd_.Deployment:
    t = np.array(sorted(targets))
    return pd_.Deployment(deploy=deploy, targets=t, observed=np.setdiff1d(np.arange(X.size), t))


def test_nn_distances_line() -> None:
    np.testing.assert_allclose(pd_.nn_distances(DIST[:5, :5]), [1, 1, 2, 3, 4])
    with pytest.raises(ValueError):
        pd_.nn_distances(DIST[:1, :1])


@pytest.mark.parametrize(
    ("targets", "frac", "tgt_med", "loo_med", "ratio", "share", "q90"),
    [([5, 6], 2 / 7, 6.0, 2.0, 3.0, 0.5, 3.6),
     ([0], 1 / 7, 1.0, 2.0, 0.5, 0.0, 6.0),
     ([4, 6], 2 / 7, 7.0, 2.0, 3.5, 0.5, 2.0)],
)
def test_deployment_stats(targets: list[int], frac: float, tgt_med: float, loo_med: float, ratio: float,
                          share: float, q90: float) -> None:
    s = pd_.deployment_stats(DIST, _dep(0, targets))
    assert s.frac_targets == pytest.approx(frac)
    assert s.tgt_nn_med == pytest.approx(tgt_med)
    assert s.loo_nn_med == pytest.approx(loo_med)
    assert s.ratio == pytest.approx(ratio)
    assert s.share_sparse == pytest.approx(share)
    assert s.loo_q90 == pytest.approx(q90)


def test_summarize_within_then_across() -> None:
    stats = [pd_.deployment_stats(DIST, _dep(i, t)) for i, t in enumerate([[5, 6], [0], [4, 6]])]
    c = pd_.summarize_cell(stats)
    assert c["ratio"] == pytest.approx(3.0)
    assert c["tgt_nn_med"] == pytest.approx(6.0)
    assert c["share_sparse"] == pytest.approx(0.5)
    assert c["share_sparse_pooled"] == pytest.approx(0.4)
    assert c["n_targets_pooled"] == 5 and c["n_deploy"] == 3
    pooled_median = np.median(np.concatenate([s.tgt_nn for s in stats]))
    assert pooled_median == pytest.approx(2.0) and c["tgt_nn_med"] != pytest.approx(pooled_median)
    with pytest.raises(ValueError):
        pd_.summarize_cell([])


def test_load_deployments(tmp_path: Path) -> None:
    p = tmp_path / "splits_toy_cluster_0005-0008.npz"
    np.savez(p, deploy=np.array([5, 6, 7]), n_sensors=np.array(7), T_concat=np.array([6, 5, 0, 4, 6]),
             T_off=np.array([0, 2, 3, 5]))
    deps = pd_.load_deployments(p, 7, (6, 7))
    assert [d.deploy for d in deps] == [6, 7]
    np.testing.assert_array_equal(deps[1].targets, [4, 6])
    np.testing.assert_array_equal(deps[1].observed, [0, 1, 2, 3, 5])
    assert len(pd_.load_deployments(p, 7)) == 3
    with pytest.raises(RuntimeError):
        pd_.load_deployments(p, 7, (6, 8))
    with pytest.raises(RuntimeError):
        pd_.load_deployments(p, 8)


def test_dataset_summary_on_equator() -> None:
    lon = np.array([0.0, 1.0, 3.0])
    lat = np.zeros(3)
    hour = 3_600 * 10**9
    z = {"lat": lat, "lon": lon, "t_ns": np.arange(4, dtype=np.int64) * hour,
         "valid": np.array([[True, True, False]] * 4)}
    from uk_core import haversine_matrix
    r = pd_.dataset_summary("aqi36", z, haversine_matrix(lat, lon))
    deg = EARTH_RADIUS_KM * np.pi / 180.0
    assert r["nn_median_km"] == pytest.approx(deg)
    assert r["nn_p90_km"] == pytest.approx(np.quantile([1.0, 1.0, 2.0], 0.9) * deg)
    assert r["extent_diag_km"] == pytest.approx(3 * deg)
    assert r["step_min"] == pytest.approx(60.0) and r["n_steps"] == 4
    assert r["valid_share"] == pytest.approx(2 / 3)
    assert r["start_utc"] == "1970-01-01 00:00"
