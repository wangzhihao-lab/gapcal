"""Tests of code/e5_kits.py: official class loading, graph rule, increment training on O only, batched inference.

Synthetic data only (12 sensors, 432 hourly steps; d_hidden 8, 2 epochs of 2 steps of 4 windows), CPU, a few
seconds. Two tests read the project's data files (METR-LA and AQI graphs) and skip when they are absent.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e5_kits.py -o log_cli=true --log-cli-level=INFO
"""

from __future__ import annotations

import csv
import dataclasses
import inspect
import logging
import math
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e5_kits as ek

logger = logging.getLogger(__name__)

N_NODES = 12
N_STEPS = 432
N_TARGETS = 3
TRAIN_WINDOW = (0, 312)
CFG = ek.KITSConfig(d_hidden=8, epochs=2, samples_per_epoch=8, batch=4, chunk=3)
SEED = ek.stable_seed("test-e5-kits-train")
ARGS = SimpleNamespace(dataset_name="aqi36", use_adj_drop=False, use_init=False)


# ----------------------------------------------------------------------------- official reference code


def official_thresholded_gaussian_kernel(
    x: np.ndarray, theta: float | None = None, threshold: float | None = None, threshold_on_input: bool = False
) -> np.ndarray:
    """Verbatim copy of external/KITS/lib/utils/utils.py:198-205 (commit 957e201), the AQI kernel."""
    if theta is None:
        theta = np.std(x)
    weights = np.exp(-np.square(x / theta))
    if threshold is not None:
        mask = x > threshold if threshold_on_input else weights < threshold
        weights[mask] = 0.
    return weights


def official_road_similarity(dist: np.ndarray, thr: float = 0.1) -> np.ndarray:
    """external/KITS/lib/datasets/metr_la.py:59-64 (MetrLA.get_similarity; pems_bay.py:64-74 is the same) with the
    distance matrix as input."""
    finite_dist = dist.reshape(-1)
    finite_dist = finite_dist[~np.isinf(finite_dist)]
    sigma = finite_dist.std()
    adj = np.exp(-np.square(dist / sigma))
    adj[adj < thr] = 0.
    return adj


# ----------------------------------------------------------------------------- synthetic data


@dataclass(frozen=True)
class Synth:
    """Synthetic network: readings with NaN where invalid, distances, W, and a deployment (O, T, V)."""

    values: np.ndarray
    valid: np.ndarray
    dist: np.ndarray
    adj: np.ndarray
    obs: np.ndarray
    unobs: np.ndarray
    val: np.ndarray

    @property
    def train_nodes(self) -> np.ndarray:
        """O minus V."""
        return np.setdiff1d(self.obs, self.val)

    @property
    def graph(self) -> np.ndarray:
        """Deployment graph O and T."""
        return np.union1d(self.obs, self.unobs)


@pytest.fixture(scope="module")
def data() -> Synth:
    """A smooth daily field on 12 random sites (km) over 432 steps, 10% missing; |T| = 3, |V| = 1."""
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-data"))
    xy = rng.uniform(0.0, 40.0, size=(N_NODES, 2))
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    t = np.arange(N_STEPS)[:, None]
    field = 60.0 + 25.0 * np.sin(2 * np.pi * t / 24.0 + xy[None, :, 0] / 15.0) + 10.0 * xy[None, :, 1] / 40.0
    values = field + rng.normal(0.0, 3.0, size=(N_STEPS, N_NODES))
    valid = rng.random((N_STEPS, N_NODES)) > 0.1
    values[~valid] = np.nan
    unobs = np.sort(rng.choice(N_NODES, size=N_TARGETS, replace=False))
    obs = np.setdiff1d(np.arange(N_NODES), unobs)
    val = ek.split_validation(obs, CFG.val_node_frac, ek.stable_seed("test-e5-kits-val"))
    adj = ek.kernel_adjacency(dist, ek.kernel_sigma(dist), CFG.adj_threshold)
    return Synth(values=values, valid=valid, dist=dist, adj=adj, obs=obs, unobs=unobs, val=val)


def _train(
    values: np.ndarray, valid: np.ndarray, d: Synth, *, seed: int = SEED, n_total: int = N_NODES,
    extra: np.ndarray | None = None,
) -> ek.FittedKITS:
    """Train on the synthetic deployment (N = |O| + |T| by default)."""
    return ek.train_kits(values, valid, d.obs, TRAIN_WINDOW, d.val, d.adj, CFG, seed, n_total=n_total,
                         val_extra_nodes=extra)


@pytest.fixture(scope="module")
def fit(data: Synth) -> ek.FittedKITS:
    """The reference fit (2 epochs)."""
    return _train(data.values, data.valid, data)


def _same_weights(a: ek.FittedKITS, b: ek.FittedKITS) -> bool:
    """All parameters and buffers equal bit for bit."""
    sa, sb = a.net.state_dict(), b.net.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def _curve(f: ek.FittedKITS) -> list[tuple[float, float, float]]:
    """(epoch, train loss, val MAE) per epoch."""
    return [(r["epoch"], r["train_loss"], r["val_mae"]) for r in f.info.curve]


def _eval_blocks() -> np.ndarray:
    """All full 24-step blocks after the train window."""
    return np.arange(TRAIN_WINDOW[1], N_STEPS - CFG.h + 1, CFG.h)


def _mostly_close(a: np.ndarray, b: np.ndarray, scale: float) -> bool:
    """Same shape and at least 95% of the entries equal to 1e-4. A different summation order can flip a near-tie of
    the cosine argmax of kits.py:215-217 and change a few entries; a node-order or indexing error changes almost all."""
    if a.shape != b.shape:
        return False
    close = np.isclose(a, b, rtol=1e-4, atol=1e-4 * scale)
    logger.info("max |a - b| = %.3g, share close %.4f", float(np.max(np.abs(a - b))), float(close.mean()))
    return bool(close.mean() >= 0.95)


# ----------------------------------------------------------------------------- official code and shims


def test_official_files_and_class() -> None:
    """The model is the official class, executed from external/KITS with checked hashes in a private package; no
    bytecode is written, sys.path and the name einops are left as they were, and kits.py sees the torch proxy."""
    assert ek.verify_official_files() == ek.KITS_FILES
    cls = ek.official_kits_class()
    assert Path(inspect.getfile(cls)).resolve() == (ek.KITS_DIR / "lib" / "nn" / "models" / "kits.py").resolve()
    assert cls.__module__ == "_kits_official.nn.models.kits"
    assert isinstance(sys.modules[cls.__module__].torch, ek._TorchForKits)
    spatial_conv = sys.modules["_kits_official.nn.layers.spatial_conv"]
    assert sys.modules["_kits_official.nn.layers"].SpatialConvOrderK is spatial_conv.SpatialConvOrderK
    assert sys.modules["_kits_official.nn.models"].KITS is cls
    assert ek.official_epsilon() == 1e-8
    lib = sys.modules.get("lib")
    assert lib is None or not str(getattr(lib, "__file__", "")).startswith(str(ek.KITS_DIR))
    assert all(not str(p).startswith(str(ek.KITS_DIR)) for p in sys.path)
    assert not list((ek.KITS_DIR / "lib").rglob(f"*.{sys.implementation.cache_tag}.pyc"))
    einops = sys.modules.get("einops")
    assert einops is None or getattr(einops, "__file__", None) is not None
    net = cls(np.zeros((5, 5)), 1, 64, ARGS)
    assert sum(p.numel() for p in net.parameters()) == 82369


def test_hash_mismatch_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A file that differs from commit 957e201 is refused."""
    monkeypatch.setitem(ek.KITS_FILES, "lib/nn/models/kits.py", "0" * 64)
    with pytest.raises(RuntimeError, match="sha256"):
        ek.verify_official_files()


@pytest.mark.parametrize(
    ("pattern", "shape", "axes", "reference"),
    [
        ("b s n 1 -> (b s) n", (2, 3, 4, 1), {}, lambda t: t.reshape(6, 4)),
        ("b s n d -> b d n s", (2, 3, 4, 5), {}, lambda t: t.permute(0, 3, 2, 1)),
        ("b d n s -> b d s n", (2, 3, 4, 5), {}, lambda t: t.permute(0, 1, 3, 2)),
        ("b d n s -> (b s) n d", (2, 3, 4, 5), {}, lambda t: t.permute(0, 3, 2, 1).reshape(10, 4, 3)),
        ("b s n d -> (b s) n d", (2, 3, 4, 1), {}, lambda t: t.reshape(6, 4, 1)),
        ("(b s) d n -> b d n s", (6, 4, 5), {"b": 2, "s": 3}, lambda t: t.reshape(2, 3, 4, 5).permute(0, 2, 3, 1)),
        ("(b s) n d -> b d n s", (6, 4, 5), {"b": 2, "s": 3}, lambda t: t.reshape(2, 3, 4, 5).permute(0, 3, 2, 1)),
        ("b d n s -> b s n d", (2, 3, 4, 5), {}, lambda t: t.permute(0, 3, 2, 1)),
    ],
)
def test_einops_standin_matches_permute_reshape(
    pattern: str, shape: tuple[int, ...], axes: dict[str, int], reference: Callable[[torch.Tensor], torch.Tensor]
) -> None:
    """The einops stand-in gives einops' result for every pattern kits.py uses (row-major composition)."""
    t = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    assert torch.equal(ek._rearrange(t, pattern, **axes), reference(t))


def test_einops_standin_rejects_bad_patterns() -> None:
    """Patterns outside the subset or inconsistent with the tensor raise ValueError."""
    t = torch.zeros(2, 3, 4)
    for pattern, axes in (("b s n -> b s", {}), ("b s n 1 -> b s n", {}), ("(b s) n -> b s n", {}),
                          ("b s n -> b s n", {"x": 2}), ("b ... -> b", {}), ("b s n -> (b (s n))", {})):
        with pytest.raises(ValueError):
            ek._rearrange(t, pattern, **axes)


def test_where_proxy_reads_uint8_as_bool() -> None:
    """kits.py's torch.where takes a uint8 condition as condition != 0; everything else is torch's."""
    proxy = ek._TorchForKits()
    cond = torch.tensor([[1, 0], [0, 1]], dtype=torch.uint8)
    a, b = torch.arange(4.0).reshape(2, 2), torch.full((2, 2), -1.0)
    assert torch.equal(proxy.where(cond, a, b), torch.where(cond.bool(), a, b))
    (idx,) = proxy.where(torch.tensor([0.0, 2.0, 3.0]) > 1.0)
    assert idx.tolist() == [1, 2]
    assert proxy.rand is torch.rand and proxy.cat is torch.cat and proxy.norm is torch.norm


def test_forward_shapes_train_and_eval() -> None:
    """Eval forward: (b, 24, n, 1), inputs returned where the mask is 1 (kits.py:168). Training forward with a known
    set and virtual nodes: three (b, 24, n1 + n_virtual, 1) outputs and an augmented adjacency without self-loops."""
    cls = ek.official_kits_class()
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-forward"))
    n, known, n_virtual = 7, [0, 1, 2, 4, 5], 3
    w = rng.uniform(0.0, 1.0, size=(n, n))
    w[w < 0.4] = 0.0
    np.fill_diagonal(w, 0.0)
    with ek._seeded_global_rngs(0):
        net = cls(w, 1, 8, ARGS)
        mask = (torch.rand(2, 24, n, 1) > 0.3).to(torch.uint8)
        mask[:, :, -2:] = 0
        x = torch.randn(2, 24, n, 1) * mask
        net.eval()
        with torch.no_grad():
            out = net(x, mask)
        net.train()
        xs = torch.cat([x[:, :, known], torch.zeros(2, 24, n_virtual, 1)], dim=2)
        ms = torch.cat([mask[:, :, known], torch.zeros(2, 24, n_virtual, 1, dtype=torch.uint8)], dim=2)
        outs = net(xs, ms, known, n_virtual, True)
    assert out.shape == (2, 24, n, 1)
    seen = mask.bool()
    assert torch.equal(out[seen], x[seen]) and torch.isfinite(out).all()
    assert len(outs) == 3
    assert all(o.shape == (2, 24, len(known) + n_virtual, 1) and torch.isfinite(o).all() for o in outs)
    assert net.adj_aug.shape == (len(known) + n_virtual, len(known) + n_virtual)
    assert not torch.diagonal(net.adj_aug).any()


# ----------------------------------------------------------------------------- increment training strategy


def test_virtual_node_count_follows_formula() -> None:
    """int(n1 / (n1 / N + 0.2 u)) - n1 (gcn_cyc_virtual_filler.py:57, 75-78); VirtualNodeError where the official
    assert fires (line 79); the failure probability per step matches a fine grid of u."""
    for n1, n_total in ((8, 12), (24, 36), (28, 36), (29, 36), (150, 207), (1, 3)):
        for u in np.linspace(0.0, 0.999, 101):
            expected = int(n1 / (float(n1 / n_total) + 0.2 * float(u))) - n1
            if expected > 0:
                assert ek.virtual_node_count(n1, n_total, float(u)) == expected
            else:
                with pytest.raises(ek.VirtualNodeError, match="assert sub_entry_num > 0"):
                    ek.virtual_node_count(n1, n_total, float(u))
    grid = (np.arange(200_000) + 0.5) / 200_000
    for n1, n_total in ((28, 36), (27, 36), (29, 36), (8, 9), (150, 207)):
        share = float(np.mean(np.floor(n1 / (n1 / n_total + 0.2 * grid)) - n1 <= 0))
        assert ek.virtual_failure_probability(n1, n_total) == pytest.approx(share, abs=1e-4)
    assert ek.virtual_failure_probability(27, 36) == 0.0 and ek.virtual_failure_probability(8, 9) == 1.0
    assert ek.virtual_failure_probability(28, 36) == pytest.approx(1.0 - (28 / 29 - 28 / 36) / 0.2)
    with pytest.raises(ek.VirtualNodeError):
        ek.virtual_node_count(0, 5, 0.5)
    with pytest.raises(ValueError):
        ek.virtual_node_count(6, 5, 0.5)


def test_virtual_batch_layout() -> None:
    """Known set = nodes with a valid reading in the batch (lines 53-56); known nodes first, then virtual nodes with
    input 0, mask 0 and the padded target (lines 83-86); the mask is uint8 (line 85)."""
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-virtual-batch"))
    b, s, n = 3, 24, 6
    m = rng.random((b, s, n)) > 0.3
    m[:, :, 2] = False
    x = np.where(m, rng.normal(size=(b, s, n)), 0.0).astype(np.float32)
    tgt = rng.normal(size=(b, s, n)).astype(np.float32)
    xa, ma, ta, known, n_virtual = ek.virtual_batch(x, m, tgt, 9, 0.5, -1.5)
    assert known == [0, 1, 3, 4, 5]
    assert n_virtual == int(5 / (5 / 9 + 0.2 * 0.5)) - 5 > 0
    n2 = len(known) + n_virtual
    assert xa.shape == ma.shape == ta.shape == (b, s, n2, 1)
    assert xa.dtype == ta.dtype == torch.float32 and ma.dtype == torch.uint8
    np.testing.assert_array_equal(xa[:, :, :5, 0].numpy(), x[:, :, known])
    np.testing.assert_array_equal(ma[:, :, :5, 0].numpy(), m[:, :, known].astype(np.uint8))
    np.testing.assert_array_equal(ta[:, :, :5, 0].numpy(), tgt[:, :, known])
    assert not xa[:, :, 5:].any() and not ma[:, :, 5:].any() and bool((ta[:, :, 5:] == -1.5).all())


def test_training_steps_add_virtual_nodes(data: Synth, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every training step calls the official forward with reset, the known set, a uint8 mask and n1 + n_virtual
    columns; the count lies in the range of the formula and the model's augmented graph has that size."""
    official = ek.official_kits_class()
    calls: list[tuple[int, list[int], int, bool, torch.dtype, int]] = []

    class Recording(official):  # type: ignore[misc, valid-type]
        """The official class, recording its training calls."""

        def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, known_set: list[int] | None = None,
                    sub_entry_num: int | None = None, reset: bool = False) -> object:
            """Official forward; records (width, known set, n_virtual, reset, mask dtype, augmented size)."""
            out = super().forward(x, mask, known_set, sub_entry_num, reset)
            if self.training:
                calls.append((int(x.shape[2]), list(known_set or []), int(sub_entry_num or 0), bool(reset),
                              mask.dtype if mask is not None else torch.float32, int(self.adj_aug.shape[0])))
            return out

    monkeypatch.setattr(ek, "official_kits_class", lambda: Recording)
    fitted = _train(data.values, data.valid, data)
    assert isinstance(fitted.net, Recording)
    assert len(calls) == CFG.epochs * (CFG.samples_per_epoch // CFG.batch)
    n_known = int(data.train_nodes.size)
    lo = int(n_known / (n_known / N_NODES + 0.2)) - n_known
    for width, known, n_virtual, reset, dtype, n_aug in calls:
        assert reset and dtype == torch.uint8
        assert known == list(range(n_known))
        assert width == n_aug == n_known + n_virtual
        assert max(1, lo) <= n_virtual <= N_NODES - n_known
    assert fitted.info.stale_neighbour_batches == 0
    means = [r["virtual_mean"] for r in fitted.info.curve]
    assert all(max(1, lo) <= v <= N_NODES - n_known for v in means)


# ----------------------------------------------------------------------------- training


def test_training_runs_and_keeps_best_epoch(data: Synth, fit: ek.FittedKITS) -> None:
    """Two epochs run with finite losses; segment, steps, N, cosine learning rate follow the rules; the best epoch's
    weights are kept and reproduce its validation MAE."""
    info = fit.info
    seg_end, starts = ek.validation_split(TRAIN_WINDOW, CFG)
    assert info.epochs_run == 2 and len(info.curve) == 2 and info.stop_reason == "epochs"
    assert info.train_segment == (0, seg_end) and info.val_starts == starts.tolist()
    assert info.steps_per_epoch == CFG.samples_per_epoch // CFG.batch
    assert info.n_known == data.train_nodes.size and info.n_total == N_NODES and info.virtual_fail_prob == 0.0
    losses = [r["train_loss"] for r in info.curve]
    maes = [r["val_mae"] for r in info.curve]
    assert np.all(np.isfinite(losses)) and min(losses) > 0.0
    assert np.all(np.isfinite(maes)) and info.best_val_mae == min(maes) and info.best_epoch == int(np.argmin(maes))
    lrs = [r["lr"] for r in info.curve]
    assert lrs[0] == pytest.approx(CFG.lr)
    assert lrs[1] == pytest.approx(CFG.eta_min + (CFG.lr - CFG.eta_min) * (1 + math.cos(math.pi / CFG.epochs)) / 2)
    assert not fit.net.training
    pred = ek.predict(fit, data.values, data.valid, data.obs, data.train_nodes, data.val, starts)
    tidx = ek.block_times(starts, CFG.h)
    y, ok = data.values[tidx][:, :, data.val], data.valid[tidx][:, :, data.val]
    assert float(np.abs(pred - y)[ok].mean()) == pytest.approx(info.best_val_mae, rel=1e-9)


def test_scaler_uses_training_nodes_in_segment(data: Synth, fit: ek.FittedKITS) -> None:
    """Mean and standard deviation (ddof 0) of the valid readings of O minus V in the training segment."""
    seg_end = fit.info.train_segment[1]
    seg = data.values[:seg_end][:, data.train_nodes]
    ok = data.valid[:seg_end][:, data.train_nodes]
    assert fit.bias == pytest.approx(float(seg[ok].mean()), rel=1e-12)
    assert fit.scale == pytest.approx(float(seg[ok].std()), rel=1e-12)
    assert fit.info.bias == fit.bias and fit.info.scale == fit.scale


def test_training_never_reads_targets(data: Synth, fit: ek.FittedKITS) -> None:
    """Random readings (and validity, NaN) of T leave the weights, the curve and the predictions unchanged."""
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-random-T"))
    values, valid = data.values.copy(), data.valid.copy()
    values[:, data.unobs] = rng.normal(500.0, 300.0, size=(N_STEPS, data.unobs.size))
    valid[:, data.unobs] = rng.random((N_STEPS, data.unobs.size)) > 0.5
    values[~valid[:, data.unobs].all(axis=1), data.unobs[0]] = np.nan
    fit2 = _train(values, valid, data)
    assert _same_weights(fit, fit2)
    assert _curve(fit) == _curve(fit2) and fit.bias == fit2.bias and fit.scale == fit2.scale
    blocks = _eval_blocks()
    assert np.array_equal(ek.predict(fit2, data.values, data.valid, data.graph, data.obs, data.unobs, blocks),
                          ek.predict(fit, data.values, data.valid, data.graph, data.obs, data.unobs, blocks))


def test_val_nodes_and_validation_segment_only_scored(data: Synth, fit: ek.FittedKITS) -> None:
    """V's training-segment readings and everything after the train window are unused (V is not in training or the
    scaler); validation-segment readings of O change only the validation MAE, never the training losses."""
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-perturb"))
    seg_end = fit.info.train_segment[1]

    def perturbed(rows: slice, cols: np.ndarray) -> np.ndarray:
        v = data.values.copy()
        v[rows, cols] = rng.uniform(0.0, 200.0, size=v[rows, cols].shape)
        return v

    for rows, cols in ((slice(0, seg_end), data.val), (slice(TRAIN_WINDOW[1], None), np.arange(N_NODES))):
        f = _train(perturbed(rows, cols), data.valid, data)
        assert _same_weights(fit, f) and _curve(fit) == _curve(f)
        assert f.bias == fit.bias and f.scale == fit.scale
    for cols in (data.val, data.train_nodes):
        f = _train(perturbed(slice(seg_end, TRAIN_WINDOW[1]), cols), data.valid, data)
        assert [c[1] for c in _curve(f)] == [c[1] for c in _curve(fit)]
        assert [c[2] for c in _curve(f)] != [c[2] for c in _curve(fit)]


def test_val_extra_nodes_use_geometry_only(data: Synth) -> None:
    """With T in the validation graph (input 0), as the official validation on all N nodes, T's readings still do not
    matter."""
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-extra"))
    values = data.values.copy()
    values[:, data.unobs] = rng.uniform(0.0, 900.0, size=(N_STEPS, data.unobs.size))
    fits = [_train(v, data.valid, data, extra=data.unobs) for v in (data.values, values)]
    assert _same_weights(*fits) and _curve(fits[0]) == _curve(fits[1])


def test_official_assert_condition_raises(data: Synth) -> None:
    """With N = |O| (no targets) the official assert fires on the first step: VirtualNodeError, not a silent fix."""
    n_known = int(data.train_nodes.size)
    assert ek.virtual_failure_probability(n_known, int(data.obs.size)) == 1.0
    with pytest.raises(ek.VirtualNodeError, match="assert sub_entry_num > 0"):
        _train(data.values, data.valid, data, n_total=int(data.obs.size))


def test_bad_inputs_raise(data: Synth) -> None:
    """Inconsistent nodes, N, windows and settings are rejected."""
    with pytest.raises(ValueError):
        _train(data.values, data.valid, dataclasses.replace(data, val=data.unobs[:1]))
    with pytest.raises(ValueError):
        _train(data.values, data.valid, data, n_total=int(data.obs.size) - 1)
    with pytest.raises(ValueError):
        _train(data.values, data.valid, data, extra=data.obs[:1])
    with pytest.raises(ValueError):
        ek.train_kits(data.values, data.valid, data.obs, (0, N_STEPS + 1), data.val, data.adj, CFG, SEED,
                      n_total=N_NODES)
    with pytest.raises(ValueError):
        ek.KITSConfig(samples_per_epoch=4, batch=8)


def test_validation_split_rule() -> None:
    """floor(val_time_frac * length / h) blocks at the end of the train window; too short windows are rejected."""
    seg_end, starts = ek.validation_split(TRAIN_WINDOW, CFG)
    assert seg_end == 288 and starts.tolist() == [288]
    seg_end, starts = ek.validation_split((100, 2500), ek.KITSConfig())
    assert seg_end == 2500 - 10 * 24 and starts.tolist() == list(range(seg_end, 2500, 24))
    with pytest.raises(ValueError):
        ek.validation_split((0, 200), CFG)
    with pytest.raises(ValueError):
        ek.validation_split((0, 240), dataclasses.replace(CFG, val_time_frac=1.0))


def test_same_seed_same_model_and_global_rngs_restored(data: Synth, fit: ek.FittedKITS) -> None:
    """The same seed gives the same weights and curve, another seed other weights; the global random, numpy and
    torch generators are restored after training."""
    py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    again = _train(data.values, data.valid, data)
    assert random.getstate() == py_state
    np_after = np.random.get_state()
    assert np_after[0] == np_state[0] and np.array_equal(np_after[1], np_state[1]) and np_after[2:] == np_state[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    assert _same_weights(fit, again) and _curve(fit) == _curve(again)
    other = _train(data.values, data.valid, data, seed=SEED + 1)
    assert not _same_weights(fit, other)


# ----------------------------------------------------------------------------- inference


def _groups(data: Synth, n_groups: int, size: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Random static masks of O: contexts O minus M, targets M; plus the deployment group (O, T)."""
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-groups", n_groups, size))
    masks = [np.sort(rng.choice(data.obs, size=size, replace=False)) for _ in range(n_groups)]
    contexts = [np.setdiff1d(data.obs, m) for m in masks] + [data.obs]
    return contexts, [*masks, data.unobs]


def test_batched_equals_per_group(data: Synth, fit: ek.FittedKITS) -> None:
    """predict_groups (any chunk size, shared or per-group blocks) equals one predict call per group."""
    contexts, targets = _groups(data, 6, 2)
    blocks = _eval_blocks()
    single = [ek.predict(fit, data.values, data.valid, data.graph, c, t, blocks) for c, t in zip(contexts, targets)]
    for chunk in (1, 4, 1000):
        batched = ek.predict_groups(fit, data.values, data.valid, data.graph, contexts, targets, blocks, chunk=chunk)
        for a, b in zip(batched, single):
            assert a.shape == (blocks.size, CFG.h, b.shape[2])
            assert _mostly_close(a, b, fit.scale)
    per = [blocks[g % 3 :: 2] for g in range(len(contexts))]
    batched = ek.predict_groups(fit, data.values, data.valid, data.graph, contexts, targets, per)
    for g, (c, t) in enumerate(zip(contexts, targets)):
        assert _mostly_close(batched[g], ek.predict(fit, data.values, data.valid, data.graph, c, t, per[g]), fit.scale)


def test_graph_swap_follows_node_order(data: Synth, fit: ek.FittedKITS) -> None:
    """predict puts W on the graph nodes, in the given order, into model.adj (as train.py:288-291 swaps
    state_dict["model.adj"]) and restores the training adjacency: the output equals a forward pass with that submatrix
    and inputs laid out in the same order, and a permuted node order gives the same predictions."""
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-perm"))
    blocks = _eval_blocks()
    train_adj = fit.net.adj.clone()
    one_pass = dataclasses.replace(fit, cfg=dataclasses.replace(fit.cfg, chunk=1000))
    perm = rng.permutation(data.graph)
    pred = ek.predict(one_pass, data.values, data.valid, perm, data.obs, data.unobs, blocks)
    assert torch.equal(fit.net.adj, train_adj) and not fit.net.training

    tidx = ek.block_times(blocks, CFG.h)
    cpos = np.array([int(np.flatnonzero(perm == c)[0]) for c in data.obs])
    tpos = np.array([int(np.flatnonzero(perm == t)[0]) for t in data.unobs])
    ok = data.valid[tidx][:, :, data.obs]
    x = np.zeros((blocks.size, CFG.h, perm.size, 1), dtype=np.float32)
    m = np.zeros((blocks.size, CFG.h, perm.size, 1), dtype=np.uint8)
    x[:, :, cpos, 0] = np.where(ok, (data.values[tidx][:, :, data.obs] - fit.bias) / fit.scale, 0.0)
    m[:, :, cpos, 0] = ok
    net = fit.net
    try:
        net.adj = torch.from_numpy(fit.adj[np.ix_(perm, perm)].astype(np.float32))
        with torch.no_grad():
            out = net(torch.from_numpy(x), torch.from_numpy(m)).numpy()[..., 0]
    finally:
        net.adj = train_adj
    eps = ek.official_epsilon()
    np.testing.assert_array_equal(pred, out[:, :, tpos].astype(np.float64) * (fit.scale + eps) + fit.bias)

    base = ek.predict(fit, data.values, data.valid, data.graph, data.obs, data.unobs, blocks)
    assert _mostly_close(pred, base, fit.scale)


def test_non_context_inputs_are_zero(data: Synth, fit: ek.FittedKITS) -> None:
    """Readings and validity of non-context nodes (targets, other graph nodes, nodes off the graph) never reach the
    network: changing them leaves the predictions unchanged."""
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-zero"))
    graph = data.graph[1:]
    ctx = np.setdiff1d(data.obs, data.obs[::4])
    ctx = ctx[np.isin(ctx, graph)]
    tgt = np.union1d(data.obs[::4], data.unobs)
    tgt = tgt[np.isin(tgt, graph)]
    blocks = _eval_blocks()
    base = ek.predict(fit, data.values, data.valid, graph, ctx, tgt, blocks)
    other = np.setdiff1d(np.arange(N_NODES), ctx)
    values, valid = data.values.copy(), data.valid.copy()
    values[:, other] = rng.normal(0.0, 1e4, size=(N_STEPS, other.size))
    values[: N_STEPS // 2, other[0]] = np.nan
    valid[:, other] = True
    assert np.array_equal(base, ek.predict(fit, values, valid, graph, ctx, tgt, blocks))


def test_predictions_in_original_units(data: Synth, fit: ek.FittedKITS) -> None:
    """Doubling the readings, the mean and the standard deviation leaves the network input unchanged and doubles the
    predictions (outputs * (scale + epsilon) + bias)."""
    blocks = _eval_blocks()
    base = ek.predict(fit, data.values, data.valid, data.graph, data.obs, data.unobs, blocks)
    doubled = dataclasses.replace(fit, bias=2.0 * fit.bias, scale=2.0 * fit.scale)
    pred = ek.predict(doubled, 2.0 * data.values, data.valid, data.graph, data.obs, data.unobs, blocks)
    np.testing.assert_allclose(pred, 2.0 * base, rtol=1e-7, atol=1e-6 * fit.scale)


def test_predict_rejects_foreign_nodes(data: Synth, fit: ek.FittedKITS) -> None:
    """Contexts and targets must be graph nodes; blocks must stay inside the data."""
    blocks = _eval_blocks()
    with pytest.raises(ValueError):
        ek.predict(fit, data.values, data.valid, data.obs, data.obs, data.unobs, blocks)
    with pytest.raises(ValueError):
        ek.predict(fit, data.values, data.valid, data.graph, data.obs, data.unobs, np.array([N_STEPS - 3]))
    with pytest.raises(ValueError):
        ek.predict_groups(fit, data.values, data.valid, data.graph, [data.obs], [], blocks)


# ----------------------------------------------------------------------------- graph, seeds and V


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_kernel_matches_official(dtype: type) -> None:
    """kernel_sigma and kernel_adjacency equal the official road rule (metr_la.py:59-64 with train.py:178) and the
    AQI rule (utils.py:198-205 with air_quality.py:90-91) exactly, in the dtype of the distances."""
    rng = np.random.default_rng(ek.stable_seed("test-e5-kits-graph", dtype.__name__))
    n = 9
    dist = rng.uniform(0.5, 30.0, size=(n, n)).astype(dtype)
    dist[rng.random((n, n)) < 0.25] = np.inf
    np.fill_diagonal(dist, 0.0)
    official = official_road_similarity(dist)
    np.fill_diagonal(official, 0.0)
    mine = ek.kernel_adjacency(dist, ek.kernel_sigma(dist), 0.1)
    assert mine.dtype == official.dtype == dtype
    assert np.array_equal(mine, official)
    assert not np.diag(mine).any() and mine[mine > 0].min() >= 0.1

    sym = rng.uniform(0.5, 30.0, size=(n, n)).astype(dtype)
    sym = (sym + sym.T) / 2
    np.fill_diagonal(sym, 0.0)
    theta = float(np.std(sym[:5, :5]))
    official_aqi = official_thresholded_gaussian_kernel(sym, theta=theta, threshold=0.1)
    official_aqi[np.diag_indices_from(official_aqi)] = 0.
    assert np.array_equal(ek.kernel_adjacency(sym, theta, 0.1), official_aqi)


def test_metr_la_graph_is_dcrnn_without_self_loops() -> None:
    """dataset_adjacency("metr_la") is the DCRNN METR-LA graph (external/IGNNK/data/metr/adj_mat.npy, the rule of
    KITS metr_la.py:38-64) with the diagonal set to 0 (train.py:178)."""
    adj_path = ROOT / "external" / "IGNNK" / "data" / "metr" / "adj_mat.npy"
    loc_path = ROOT / "external" / "IGNNK" / "data" / "metr" / "graph_sensor_locations.csv"
    needed = [adj_path, loc_path, ROOT / "data" / "raw_metr_la" / "distances_la.csv",
              ROOT / "data" / "clean" / "metr_la.npz"]
    if not all(p.is_file() for p in needed):
        pytest.skip("METR-LA files not present")
    official = np.load(adj_path, allow_pickle=False).copy()
    np.fill_diagonal(official, 0.0)
    with open(loc_path, newline="") as f:
        ids_off = [row["sensor_id"] for row in csv.DictReader(f)]
    with np.load(ROOT / "data" / "clean" / "metr_la.npz", allow_pickle=False) as z:
        ids = [str(s) for s in z["ids"].tolist()]
    order = np.asarray([ids.index(s) for s in ids_off])
    adj, info = ek.dataset_adjacency(ROOT / "data", "metr_la")
    mine = adj[np.ix_(order, order)]
    logger.info("METR-LA sigma %.3f m, %d edges; max |W - adj_mat| %.3g", info["sigma"], info["edges"],
                float(np.max(np.abs(mine - official))))
    assert info["self_loops"] is False and not np.diag(adj).any()
    assert np.array_equal(mine > 0, official > 0)
    np.testing.assert_allclose(mine, official, rtol=0.0, atol=1e-6)


def test_aqi_theta_rule() -> None:
    """AQI-36 and AQI-437 use theta = std of the AQI-36 distance matrix; no self-loops; weights >= 0.1."""
    if not (ROOT / "data" / "clean" / "aqi36.npz").is_file():
        pytest.skip("AQI-36 not present")
    from uk_core import haversine_matrix

    with np.load(ROOT / "data" / "clean" / "aqi36.npz", allow_pickle=False) as z:
        d36 = haversine_matrix(z["lat"], z["lon"])
    adj, info = ek.dataset_adjacency(ROOT / "data", "aqi36", d36)
    assert info["sigma"] == pytest.approx(float(np.std(d36)), rel=1e-15)
    assert not np.diag(adj).any() and adj[adj > 0].min() >= 0.1
    logger.info("AQI-36 theta %.4f km, %d edges", info["sigma"], info["edges"])
    if (ROOT / "data" / "clean" / "aqi437.npz").is_file():
        _, info437 = ek.dataset_adjacency(ROOT / "data", "aqi437")
        assert info437["sigma"] == info["sigma"]


def test_seeds_and_validation_nodes() -> None:
    """stable_seed equals the gate-1 seed; V has max(1, round(0.1 |O|)) distinct sensors of O, fixed by the seed, and
    is the V of the IGNNK adapter for the same seed."""
    from uk_gate1 import stable_seed as gate1_seed

    assert ek.stable_seed("e5", "aqi36", "random", 0) == gate1_seed("e5", "aqi36", "random", 0)
    obs = np.arange(3, 40, 2)
    v1, v2 = ek.split_validation(obs, 0.1, 7), ek.split_validation(obs, 0.1, 7)
    assert np.array_equal(v1, v2) and v1.size == round(0.1 * obs.size) and np.isin(v1, obs).all()
    assert ek.split_validation(obs[:4], 0.1, 7).size == 1
    ei = pytest.importorskip("e5_ignnk")
    assert np.array_equal(v1, ei.split_validation(obs, 0.1, 7))
