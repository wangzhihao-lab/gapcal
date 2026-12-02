"""Tests of code/e13_deep.py.

Fast (synthetic data, a recording stand-in network and the official IGNNK class with random weights):
1. half_blocks: H_fit and H_cal are whole blocks, disjoint, together every column, n // 2 blocks in H_fit, fixed by
   the seed parts.
2. mask_scores: rows of S_Gamma follow e7_common.unit_index (mask after mask, sensors in mask order), NaN where the
   reading is missing; the batching of windows does not change anything.
3. No leak in the forward passes: in every input window of a mask group the nodes of M and of T are 0 whatever
   their readings, the context nodes carry reading / E; in the target group the nodes of T are 0. With the official
   IGNNK network, changing every reading of T changes neither S_Gamma nor S_LOO.

Slow (real AQI-36 data and the frozen splits; E13_SLOW=1, a few minutes):
4. calibrate on KRG's four inputs with E7's per-time sampling reproduces, value for value, the six variants that
   e12_ours wrote for AQI-36 cluster #30 in the local dry run (runs/_e12_dryrun_20261111_064757, macOS); the
   cloud run (runs/e12_ours/aqi36_cluster_30_31, Linux) is compared and its largest differences are logged.
5. run_deployment with 2 epochs on AQI-36 random #30: six variants per target, finite coverage, the two halves
   whole blocks.

Run from the project root:
    .venv/bin/python -I -m pytest code/tests/test_e13_deep.py -q                 (fast only)
    E13_SLOW=1 .venv/bin/python -I -m pytest code/tests/test_e13_deep.py -q -s   (fast and slow)
"""

from __future__ import annotations

import dataclasses
import io
import logging
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e5_ignnk as ei
import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_ours as e12
import e12_splits as es
import e13_deep as e13

logger = logging.getLogger(__name__)

DATA_DIR = ROOT / "data"
SPLITS = ROOT / "splits" / "cloud_c9i_20261111"
REF_LOCAL = ROOT / "runs" / "_e12_dryrun_20261111_064757" / "pulled" / "runs" / "e12_ours" / "aqi36_cluster_30_31"
REF_CLOUD = ROOT / "runs" / "e12_ours" / "aqi36_cluster_30_31"
CFG = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
H = 24
slow = pytest.mark.skipif(
    os.environ.get("E13_SLOW") != "1" or not (DATA_DIR / "clean" / "aqi36.npz").exists() or not SPLITS.exists(),
    reason="slow real-data test: set E13_SLOW=1 (needs data/clean/aqi36.npz and the frozen splits)")


# ----------------------------------------------------------------------------- synthetic set-up


@dataclass
class FakeData:
    """The attributes of a Dataset that the forward passes read."""

    values: np.ndarray
    valid: np.ndarray
    dist: np.ndarray


class Recorder(nn.Module):
    """Stand-in network: records every input batch and predicts 0 everywhere."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor, a_q: torch.Tensor, a_h: torch.Tensor) -> torch.Tensor:
        """Record x, return zeros of its shape."""
        del a_q, a_h
        self.inputs.append(x.clone())
        return torch.zeros_like(x)


N_SENS = 10
OBS = np.arange(8)
UNOBS = np.array([8, 9])
MASKS = ec.GammaMasks(masks=(np.array([1, 2]), np.array([5]), np.array([0, 3, 7])), types=np.zeros(3, dtype=int),
                      within=np.arange(3), fracs=np.full(3, 0.1), n_clusters=np.full(3, -1))
BLOCKS = np.array([0, 48, 96])
E_MAX = 50.0


def _data(seed: int = 0) -> FakeData:
    """Readings 100 s + (t mod 7) + 1 (sensor s, step t), a few missing; distances on a line."""
    t = np.arange(6 * H)
    values = (100.0 * np.arange(N_SENS)[None, :] + (t % 7)[:, None] + 1.0)
    valid = np.ones_like(values, dtype=bool)
    valid[5, 2] = valid[50, 7] = valid[100, 5] = False
    pos = np.random.default_rng(seed).uniform(0, 10, N_SENS)
    return FakeData(values=values, valid=valid, dist=np.abs(pos[:, None] - pos[None, :]))


def _model(net: nn.Module, dist: np.ndarray, chunk: int) -> ei.FittedIGNNK:
    """A FittedIGNNK around net with a kernel graph on dist."""
    cfg = ei.IGNNKConfig(h=H, z=8, chunk=chunk)
    adj = ei.kernel_adjacency(dist, ei.kernel_sigma(dist))
    return ei.FittedIGNNK(net=net, adj=adj, e_max=E_MAX, cfg=cfg, obs=OBS, val_nodes=OBS[:1], train_nodes=OBS[1:],
                          info=ei.TrainInfo())


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    with threadpool_limits(limits=1):
        yield


# ----------------------------------------------------------------------------- 1. halves


def test_half_blocks_whole_and_disjoint() -> None:
    parts = ("aqi36", "cluster", 30)
    for n in (42, 41, 2):
        h_fit, h_cal = e13.half_blocks(n, H, parts)
        assert h_fit.size == (n // 2) * H and h_cal.size == (n - n // 2) * H
        assert np.intersect1d(h_fit, h_cal).size == 0
        np.testing.assert_array_equal(np.sort(np.concatenate([h_fit, h_cal])), np.arange(n * H))
        assert np.all(np.diff(h_fit) > 0) and np.all(np.diff(h_cal) > 0)
        for cols in (h_fit, h_cal):
            blocks = np.unique(cols // H)
            np.testing.assert_array_equal(np.sort(cols), (blocks[:, None] * H + np.arange(H)[None, :]).ravel())
    a = e13.half_blocks(42, H, parts)
    b = e13.half_blocks(42, H, parts)
    c = e13.half_blocks(42, H, ("aqi36", "cluster", 31))
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.array_equal(a[0], c[0])


# ----------------------------------------------------------------------------- 2. row order


def test_mask_scores_row_order_and_nan() -> None:
    ds = _data()
    graph = np.union1d(OBS, UNOBS)
    ts = (BLOCKS[:, None] + np.arange(H)[None, :]).ravel()
    sensor_all, _mask_all = ec.unit_index(MASKS)
    for chunk in (512, 7, 1):
        s = e13.mask_scores(_model(Recorder(), ds.dist, chunk), ds, graph, OBS, MASKS, BLOCKS, k_search=30)
        assert s.shape == (sensor_all.size, ts.size) and s.dtype == np.float32
        expect = np.where(ds.valid[ts][:, sensor_all], np.abs(ds.values[ts][:, sensor_all]), np.nan).T
        np.testing.assert_array_equal(s, expect.astype(np.float32))
    # the missing reading of sensor 2 at step 5 (block 0) and of sensor 5 at step 100 (block 96)
    assert np.isnan(s[1, 5]) and np.isnan(s[2, 2 * H + 4])


# ----------------------------------------------------------------------------- 3. no leak


def test_mask_groups_hide_mask_and_targets() -> None:
    ds = _data()
    ds.values[:, UNOBS] = 1e6  # readings of T: must never appear
    graph = np.union1d(OBS, UNOBS)
    rec = Recorder()
    e13.mask_scores(_model(rec, ds.dist, 512), ds, graph, OBS, MASKS, BLOCKS, k_search=30)
    x = torch.cat(rec.inputs).numpy()
    assert x.shape == (len(MASKS) * BLOCKS.size, H, graph.size)
    pos = {int(n): j for j, n in enumerate(graph)}
    for g, mk in enumerate(MASKS.masks):
        xs = x[g * BLOCKS.size : (g + 1) * BLOCKS.size]
        hidden = [pos[int(n)] for n in (*mk, *UNOBS)]
        assert np.all(xs[:, :, hidden] == 0.0)
        ctx = np.setdiff1d(OBS, mk)
        for b, start in enumerate(BLOCKS):
            steps = start + np.arange(H)
            v = np.where(ds.valid[steps][:, ctx], ds.values[steps][:, ctx], 0.0) / E_MAX
            np.testing.assert_allclose(xs[b][:, [pos[int(n)] for n in ctx]], v, rtol=1e-6)


def test_target_group_hides_targets() -> None:
    ds = _data()
    ds.values[:, UNOBS] = 1e6
    graph = np.union1d(OBS, UNOBS)
    rec = Recorder()
    abs_err, keep = e13.target_errors(_model(rec, ds.dist, 512), ds, graph, OBS, UNOBS, BLOCKS, k_search=30)
    x = torch.cat(rec.inputs).numpy()
    assert np.all(x[:, :, np.searchsorted(graph, UNOBS)] == 0.0)
    assert abs_err.shape == keep.shape == (BLOCKS.size * H, UNOBS.size)
    np.testing.assert_array_equal(abs_err[keep], 1e6)


def test_official_network_ignores_target_readings() -> None:
    torch.manual_seed(0)
    net = ei.official_ignnk_class()(H, 8, 1)
    ds1, ds2 = _data(), _data()
    ds2.values[:, UNOBS] = np.random.default_rng(1).uniform(-500, 500, (ds2.values.shape[0], UNOBS.size))
    graph = np.union1d(OBS, UNOBS)
    out = []
    for ds in (ds1, ds2):
        model = _model(net, ds.dist, 5)
        out.append((e13.mask_scores(model, ds, graph, OBS, MASKS, BLOCKS, 30),
                    e13.mask_scores(model, ds, graph, OBS, e12.loo_masks(OBS), BLOCKS, 30)))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_array_equal(out[0][1], out[1][1])
    assert np.isfinite(out[0][0]).sum() > 0


# ----------------------------------------------------------------------------- 4-5. real data (slow)


@pytest.fixture(scope="module")
def frozen() -> Iterator[None]:
    restore = es.install(SPLITS)
    try:
        yield
    finally:
        restore()


@slow
def test_calibrate_reproduces_e12_on_krg(frozen: None) -> None:
    ds = e10.load_dataset(DATA_DIR, "aqi36", CFG)
    geo, times, scores, _prep = e13.krg_reference(ds, "cluster", 30, CFG, "krg")
    cal = e13.calibrate(ds, geo, times, e13.context_inputs(ds, geo, times, CFG), scores, "krg")
    assert len(cal.targets) == len(e13.VARIANTS) * geo.unobs.size
    # The reference was written with float_format="%.10g" (e10_local.write_outputs); compare what this run would
    # write, not the in-memory doubles (which differ from the file only by that rounding, at most 5e-11 relative).
    buf = io.StringIO()
    cal.targets.to_csv(buf, index=False, float_format="%.10g")
    written = pd.read_csv(io.StringIO(buf.getvalue()))
    local = e13.compare_targets(written, pd.read_csv(REF_LOCAL / "targets.csv"))
    logger.warning("against the local dry run: %s", local)
    assert local["matched"] == local["rows"]
    for col in e11.TARGET_COLUMNS:
        if col in local:
            assert local[col]["n_diff"] == 0, (col, local[col])
    if (REF_CLOUD / "targets.csv").exists():
        cloud = e13.compare_targets(cal.targets, pd.read_csv(REF_CLOUD / "targets.csv"))
        logger.warning("against the cloud run (Linux): %s", cloud)
        assert cloud["matched"] == cloud["rows"]


@slow
def test_run_deployment_two_epochs(frozen: None) -> None:
    ds = e10.load_dataset(DATA_DIR, "aqi36", CFG)
    bb = e13.make_backbone(DATA_DIR, "aqi36", epochs=2)
    rows, row = e13.run_deployment(ds, "random", 30, CFG, bb)
    nt = int(row["n_unobserved"])
    assert len(rows) == len(e13.VARIANTS) * nt and set(rows["variant"]) == set(e13.VARIANTS)
    assert (rows["base"] == e13.BASE).all()
    assert row["epochs_run"] == 2 and row["n_cal_blocks"] == 42 and row["n_fit"] == 21 * H
    assert np.isfinite(rows["cov"]).all() and np.isfinite(float(row["mae_target"]))
