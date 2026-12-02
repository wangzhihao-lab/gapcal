"""Tests of code/e5_ignnk.py: official graph rule, training on O only, batched inference.

Run from the project root:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e5_ignnk.py -o log_cli=true --log-cli-level=INFO
"""

from __future__ import annotations

import csv
import dataclasses
import inspect
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import e5_ignnk as ei

logger = logging.getLogger(__name__)

N_NODES = 30
N_STEPS = 600
N_TARGETS = 6
TRAIN_WINDOW = (0, 360)
CFG = ei.IGNNKConfig(z=16, epochs=2, lr=1e-3, chunk=7)
SEED = ei.stable_seed("test-e5-ignnk-train")


# ----------------------------------------------------------------------------- official reference code


def official_calculate_random_walk_matrix(adj_mx: np.ndarray) -> np.ndarray:
    """Verbatim copy of external/IGNNK/utils.py:264-274 (commit 09fbcee), the reference of random_walk_matrix."""
    adj_mx = sp.coo_matrix(adj_mx)
    d = np.array(adj_mx.sum(1))
    d_inv = np.power(d, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    d_mat_inv = sp.diags(d_inv)
    random_walk_mx = d_mat_inv.dot(adj_mx).tocoo()
    return random_walk_mx.toarray()


def official_kernel(dist_mx: np.ndarray, normalized_k: float = 0.1) -> np.ndarray:
    """Copy of external/IGNNK/utils.py:226-230 (load_pems_data; DCRNN gen_adj_mx), with the matrix as input."""
    distances = dist_mx[~np.isinf(dist_mx)].flatten()
    std = distances.std()
    adj_mx = np.exp(-np.square(dist_mx / std))
    adj_mx[adj_mx < normalized_k] = 0
    return adj_mx


def official_supports(a_s: np.ndarray, know_set: list[int], know_mask: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """IGNNK_train.py:129 and 320-322: subgraph of the known nodes, then of the sampled nodes, and A_q, A_h."""
    a_s = a_s[:, know_set][know_set, :]
    a_dynamic = a_s[know_mask, :][:, know_mask]
    with np.errstate(divide="ignore"):
        a_q = torch.from_numpy((official_calculate_random_walk_matrix(a_dynamic).T).astype("float32"))
        a_h = torch.from_numpy((official_calculate_random_walk_matrix(a_dynamic.T).T).astype("float32"))
    return a_q, a_h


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
    """A smooth daily field on 30 random sites (km) over 600 steps, 10% missing."""
    rng = np.random.default_rng(ei.stable_seed("test-e5-ignnk-data"))
    xy = rng.uniform(0.0, 60.0, size=(N_NODES, 2))
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    t = np.arange(N_STEPS)[:, None]
    field = 60.0 + 25.0 * np.sin(2 * np.pi * t / 24.0 + xy[None, :, 0] / 20.0) + 10.0 * xy[None, :, 1] / 60.0
    values = field + rng.normal(0.0, 3.0, size=(N_STEPS, N_NODES))
    valid = rng.random((N_STEPS, N_NODES)) > 0.1
    values[~valid] = np.nan
    unobs = np.sort(rng.choice(N_NODES, size=N_TARGETS, replace=False))
    obs = np.setdiff1d(np.arange(N_NODES), unobs)
    val = ei.split_validation(obs, CFG.val_node_frac, ei.stable_seed("test-e5-ignnk-val"))
    adj = ei.kernel_adjacency(dist, ei.kernel_sigma(dist), CFG.adj_threshold)
    return Synth(values=values, valid=valid, dist=dist, adj=adj, obs=obs, unobs=unobs, val=val)


def _train(values: np.ndarray, valid: np.ndarray, d: Synth, cfg: ei.IGNNKConfig = CFG) -> ei.FittedIGNNK:
    """Train on the synthetic deployment (n_m = |T|)."""
    return ei.train_ignnk(values, valid, d.obs, TRAIN_WINDOW, d.val, d.adj, cfg, SEED, n_mask=int(d.unobs.size))


@pytest.fixture(scope="module")
def fit(data: Synth) -> ei.FittedIGNNK:
    """The reference fit (2 epochs)."""
    return _train(data.values, data.valid, data)


def _same_weights(a: ei.FittedIGNNK, b: ei.FittedIGNNK) -> bool:
    """All parameters equal bit for bit."""
    sa, sb = a.net.state_dict(), b.net.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def _curve(f: ei.FittedIGNNK) -> list[tuple[float, float, float]]:
    """(epoch, train loss, val MAE) per epoch."""
    return [(r["epoch"], r["train_loss"], r["val_mae"]) for r in f.info.curve]


def _eval_blocks() -> np.ndarray:
    """All full 24-step blocks after the train window."""
    return np.arange(TRAIN_WINDOW[1], N_STEPS - CFG.h + 1, CFG.h)


# ----------------------------------------------------------------------------- graph


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_kernel_and_random_walk_match_official(dtype: type) -> None:
    """kernel_sigma, kernel_adjacency, random_walk_matrix, supports and build_graph equal the official code exactly."""
    rng = np.random.default_rng(ei.stable_seed("test-e5-ignnk-graph", dtype.__name__))
    n = 9
    dist = rng.uniform(0.5, 30.0, size=(n, n)).astype(dtype)
    dist[rng.random((n, n)) < 0.25] = np.inf
    np.fill_diagonal(dist, 0.0)
    dist[n - 1, :] = np.inf
    dist[:, n - 1] = np.inf
    w_off = official_kernel(dist)
    sigma = ei.kernel_sigma(dist)
    w = ei.kernel_adjacency(dist, sigma, 0.1)
    assert w.dtype == w_off.dtype == dtype
    assert np.array_equal(w, w_off)
    assert np.all(np.diag(w)[: n - 1] == 1.0) and not w[n - 1].any()
    with np.errstate(divide="ignore"):
        rw_off = official_calculate_random_walk_matrix(w)
    assert np.array_equal(ei.random_walk_matrix(w), rw_off)
    assert not ei.random_walk_matrix(w)[n - 1].any()

    know_set = [0, 1, 2, 4, 5, 6, 7, 8]
    know_mask = [0, 2, 3, 5, 7]
    a_q_off, a_h_off = official_supports(w, know_set, know_mask)
    nodes = np.asarray(know_set)[know_mask]
    g = ei.build_graph(w, nodes)
    assert torch.equal(g.a_q, a_q_off) and torch.equal(g.a_h, a_h_off)
    a_q, a_h = ei.supports(w[np.ix_(nodes, nodes)])
    assert torch.equal(a_q, a_q_off) and torch.equal(a_h, a_h_off)
    assert g.a_q.dtype == torch.float32


def test_metr_la_graph_matches_official_adj_mat() -> None:
    """dataset_adjacency("metr_la") reproduces the official METR-LA graph external/IGNNK/data/metr/adj_mat.npy."""
    adj_path = ROOT / "external" / "IGNNK" / "data" / "metr" / "adj_mat.npy"
    loc_path = ROOT / "external" / "IGNNK" / "data" / "metr" / "graph_sensor_locations.csv"
    needed = [adj_path, loc_path, ROOT / "data" / "raw_metr_la" / "distances_la.csv",
              ROOT / "data" / "clean" / "metr_la.npz"]
    if not all(p.is_file() for p in needed):
        pytest.skip("METR-LA files not present")
    official = np.load(adj_path, allow_pickle=False)
    with open(loc_path, newline="") as f:
        ids_off = [row["sensor_id"] for row in csv.DictReader(f)]
    with np.load(ROOT / "data" / "clean" / "metr_la.npz", allow_pickle=False) as z:
        ids = [str(s) for s in z["ids"].tolist()]
    order = np.asarray([ids.index(s) for s in ids_off])
    adj, info = ei.dataset_adjacency(ROOT / "data", "metr_la")
    mine = adj[np.ix_(order, order)]
    logger.info("METR-LA sigma %.3f m; max |W - adj_mat| %.3g; equal %s", info["sigma"],
                float(np.max(np.abs(mine - official))), bool(np.array_equal(mine, official)))
    assert mine.dtype == official.dtype
    assert np.array_equal(mine > 0, official > 0)
    np.testing.assert_allclose(mine, official, rtol=0.0, atol=1e-6)


def test_aqi_sigma_rule() -> None:
    """AQI-36 and AQI-437 use the std of the AQI-36 distance matrix; self-loops are kept."""
    if not (ROOT / "data" / "clean" / "aqi36.npz").is_file():
        pytest.skip("AQI-36 not present")
    from uk_core import haversine_matrix

    with np.load(ROOT / "data" / "clean" / "aqi36.npz", allow_pickle=False) as z:
        d36 = haversine_matrix(z["lat"], z["lon"])
    adj, info = ei.dataset_adjacency(ROOT / "data", "aqi36", d36)
    assert info["sigma"] == pytest.approx(float(np.std(d36)), rel=1e-15)
    assert np.all(np.diag(adj) == 1.0) and adj[adj > 0].min() >= 0.1
    logger.info("AQI-36 sigma %.4f km, %d edges", info["sigma"], int((adj > 0).sum()))


# ----------------------------------------------------------------------------- training


def test_official_class_loaded_without_bytecode(fit: ei.FittedIGNNK) -> None:
    """The network is the official class from external/IGNNK/basic_structure.py; nothing is written there."""
    cls = ei.official_ignnk_class()
    assert Path(inspect.getfile(cls)).resolve() == (ei.IGNNK_DIR / "basic_structure.py").resolve()
    assert isinstance(fit.net, cls)
    assert not (ei.IGNNK_DIR / "__pycache__").exists()
    assert "basic_structure" not in sys.modules and str(ei.IGNNK_DIR) not in sys.path


def test_training_runs_and_keeps_best_epoch(data: Synth, fit: ei.FittedIGNNK) -> None:
    """Two epochs run; segment, iteration count, n_sub, n_m and E follow the rules; the best weights are kept."""
    info = fit.info
    seg_end, starts = ei.validation_split(TRAIN_WINDOW, CFG)
    assert info.epochs_run == 2 and len(info.curve) == 2 and info.stop_reason == "epochs"
    assert info.train_segment == (0, seg_end) and info.val_starts == starts.tolist()
    assert info.iters_per_epoch == seg_end // (CFG.h * CFG.batch)
    n_know = data.train_nodes.size
    assert info.n_sub == round(CFG.sub_frac * n_know) and info.n_mask == data.unobs.size
    seg = data.values[:seg_end][:, data.train_nodes]
    assert fit.e_max == float(np.nanmax(seg[data.valid[:seg_end][:, data.train_nodes]]))
    maes = [r["val_mae"] for r in info.curve]
    assert np.all(np.isfinite(maes)) and info.best_val_mae == min(maes)
    assert info.best_epoch == int(np.argmin(maes))
    pred = ei.predict(fit, data.values, data.valid, data.obs, data.train_nodes, data.val, starts)
    y = data.values[ei.block_times(starts, CFG.h)][:, :, data.val]
    ok = data.valid[ei.block_times(starts, CFG.h)][:, :, data.val]
    assert float(np.abs(pred - y)[ok].mean()) == pytest.approx(info.best_val_mae, rel=1e-12)


def test_training_never_reads_targets(data: Synth, fit: ei.FittedIGNNK) -> None:
    """Random readings (and validity, NaN) of T leave the weights, the curve and the predictions unchanged."""
    rng = np.random.default_rng(ei.stable_seed("test-e5-ignnk-random-T"))
    values, valid = data.values.copy(), data.valid.copy()
    values[:, data.unobs] = rng.normal(500.0, 300.0, size=(N_STEPS, data.unobs.size))
    valid[:, data.unobs] = rng.random((N_STEPS, data.unobs.size)) > 0.5
    values[~valid[:, data.unobs].all(axis=1), data.unobs[0]] = np.nan
    fit2 = _train(values, valid, data)
    assert _same_weights(fit, fit2)
    assert _curve(fit) == _curve(fit2) and fit.e_max == fit2.e_max
    blocks = _eval_blocks()
    for f in (fit, fit2):
        assert np.array_equal(
            ei.predict(f, data.values, data.valid, data.obs, data.train_nodes, data.val, blocks),
            ei.predict(fit, data.values, data.valid, data.obs, data.train_nodes, data.val, blocks))
    assert np.array_equal(ei.predict(fit2, data.values, data.valid, data.graph, data.obs, data.unobs, blocks),
                          ei.predict(fit, data.values, data.valid, data.graph, data.obs, data.unobs, blocks))


def test_val_nodes_and_validation_segment_only_scored(data: Synth, fit: ei.FittedIGNNK) -> None:
    """V's training-segment readings and everything after the train window are unused; validation-segment readings
    of O change only the validation MAE, never the training losses (windows stop before the segment)."""
    rng = np.random.default_rng(ei.stable_seed("test-e5-ignnk-perturb"))
    seg_end = fit.info.train_segment[1]

    def perturbed(rows: slice, cols: np.ndarray) -> np.ndarray:
        v = data.values.copy()
        v[rows, cols] = rng.uniform(0.0, 200.0, size=v[rows, cols].shape)
        return v

    for rows, cols in ((slice(0, seg_end), data.val), (slice(TRAIN_WINDOW[1], None), np.arange(N_NODES))):
        f = _train(perturbed(rows, cols), data.valid, data)
        assert _same_weights(fit, f) and _curve(fit) == _curve(f)
    for cols in (data.val, data.train_nodes):
        f = _train(perturbed(slice(seg_end, TRAIN_WINDOW[1]), cols), data.valid, data)
        assert [c[1] for c in _curve(f)] == [c[1] for c in _curve(fit)]
        assert [c[2] for c in _curve(f)] != [c[2] for c in _curve(fit)]


def test_val_extra_nodes_use_geometry_only(data: Synth) -> None:
    """With T in the validation graph (input 0), T's readings still do not matter."""
    rng = np.random.default_rng(ei.stable_seed("test-e5-ignnk-extra"))
    values = data.values.copy()
    values[:, data.unobs] = rng.uniform(0.0, 900.0, size=(N_STEPS, data.unobs.size))
    fits = [ei.train_ignnk(v, data.valid, data.obs, TRAIN_WINDOW, data.val, data.adj, CFG, SEED,
                           n_mask=int(data.unobs.size), val_extra_nodes=data.unobs) for v in (data.values, values)]
    assert _same_weights(*fits) and _curve(fits[0]) == _curve(fits[1])


def test_bad_inputs_raise(data: Synth) -> None:
    """Inconsistent nodes, n_m and windows are rejected."""
    with pytest.raises(ValueError):
        _train(data.values, data.valid, dataclasses.replace(data, val=data.unobs[:2]))
    with pytest.raises(ValueError):
        ei.train_ignnk(data.values, data.valid, data.obs, TRAIN_WINDOW, data.val, data.adj, CFG, SEED,
                       n_mask=int(data.train_nodes.size))
    with pytest.raises(ValueError):
        ei.validation_split((0, 100), CFG)
    with pytest.raises(ValueError):
        ei.train_ignnk(data.values, data.valid, data.obs, TRAIN_WINDOW, data.val, data.adj, CFG, SEED,
                       n_mask=2, val_extra_nodes=data.obs[:1])


# ----------------------------------------------------------------------------- inference


def _groups(data: Synth, n_groups: int, size: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Random static masks of O: contexts O minus M, targets M; plus the deployment group (O, T)."""
    rng = np.random.default_rng(ei.stable_seed("test-e5-ignnk-groups", n_groups, size))
    masks = [np.sort(rng.choice(data.obs, size=size, replace=False)) for _ in range(n_groups)]
    contexts = [np.setdiff1d(data.obs, m) for m in masks] + [data.obs]
    return contexts, [*masks, data.unobs]


def test_batched_equals_per_group(data: Synth, fit: ei.FittedIGNNK) -> None:
    """predict_groups (any chunk size, shared or per-group blocks) equals one predict call per group."""
    contexts, targets = _groups(data, 8, 5)
    blocks = _eval_blocks()
    single = [ei.predict(fit, data.values, data.valid, data.graph, c, t, blocks) for c, t in zip(contexts, targets)]
    for chunk in (1, 5, 7, 1000):
        batched = ei.predict_groups(fit, data.values, data.valid, data.graph, contexts, targets, blocks, chunk=chunk)
        diff = max(float(np.max(np.abs(a - b))) for a, b in zip(batched, single))
        logger.info("chunk %d: max |batched - single| = %.3g", chunk, diff)
        for a, b in zip(batched, single):
            assert a.shape == (blocks.size, CFG.h, b.shape[2])
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5 * fit.e_max)
    per = [blocks[g % 3 :: 2] for g in range(len(contexts))]
    batched = ei.predict_groups(fit, data.values, data.valid, data.graph, contexts, targets, per)
    for g, (c, t) in enumerate(zip(contexts, targets)):
        np.testing.assert_allclose(batched[g], ei.predict(fit, data.values, data.valid, data.graph, c, t, per[g]),
                                   rtol=1e-5, atol=1e-5 * fit.e_max)


def test_non_context_inputs_are_zero(data: Synth, fit: ei.FittedIGNNK) -> None:
    """Readings of non-context nodes (targets, other graph nodes, nodes off the graph) never reach the network, and
    the output equals a forward pass with those inputs set to 0 explicitly."""
    rng = np.random.default_rng(ei.stable_seed("test-e5-ignnk-zero"))
    one_pass = dataclasses.replace(fit, cfg=dataclasses.replace(fit.cfg, chunk=1000))
    graph = data.graph[1:]
    ctx = np.setdiff1d(data.obs, data.obs[::4])
    ctx = ctx[np.isin(ctx, graph)]
    tgt = np.union1d(data.obs[::4], data.unobs)
    tgt = tgt[np.isin(tgt, graph)]
    blocks = _eval_blocks()
    base = ei.predict(one_pass, data.values, data.valid, graph, ctx, tgt, blocks)
    other = np.setdiff1d(np.arange(N_NODES), ctx)
    values, valid = data.values.copy(), data.valid.copy()
    values[:, other] = rng.normal(0.0, 1e4, size=(N_STEPS, other.size))
    values[: N_STEPS // 2, other[0]] = np.nan
    valid[:, other] = True
    assert np.array_equal(base, ei.predict(one_pass, values, valid, graph, ctx, tgt, blocks))

    tidx = ei.block_times(blocks, CFG.h)
    x = np.zeros((blocks.size, CFG.h, graph.size), dtype=np.float32)
    cpos = np.searchsorted(graph, ctx)
    x[:, :, cpos] = np.where(data.valid[tidx][:, :, ctx], data.values[tidx][:, :, ctx], 0.0) / fit.e_max
    g = ei.build_graph(fit.adj, graph)
    with torch.no_grad():
        y = fit.net(torch.from_numpy(x), g.a_q, g.a_h).numpy()
    np.testing.assert_array_equal(base, y[:, :, np.searchsorted(graph, tgt)].astype(np.float64) * fit.e_max)


def test_predictions_in_original_units(data: Synth, fit: ei.FittedIGNNK) -> None:
    """Doubling the readings and E doubles the predictions exactly (inputs are readings / E, outputs * E)."""
    blocks = _eval_blocks()
    base = ei.predict(fit, data.values, data.valid, data.graph, data.obs, data.unobs, blocks)
    scaled = dataclasses.replace(fit, e_max=2.0 * fit.e_max)
    assert np.array_equal(2.0 * base, ei.predict(scaled, 2.0 * data.values, data.valid, data.graph, data.obs,
                                                 data.unobs, blocks))


def test_predict_rejects_foreign_nodes(data: Synth, fit: ei.FittedIGNNK) -> None:
    """Contexts and targets must be graph nodes; blocks must stay inside the data."""
    blocks = _eval_blocks()
    with pytest.raises(ValueError):
        ei.predict(fit, data.values, data.valid, data.obs, data.obs, data.unobs, blocks)
    with pytest.raises(ValueError):
        ei.predict(fit, data.values, data.valid, data.graph, data.obs, data.unobs, np.array([N_STEPS - 3]))


# ----------------------------------------------------------------------------- seeds and V


def test_seeds_and_validation_nodes() -> None:
    """stable_seed equals the gate-1 seed; V has max(1, round(0.1 |O|)) distinct sensors of O, fixed by the seed."""
    from uk_gate1 import stable_seed as gate1_seed

    assert ei.stable_seed("e5", "aqi36", "random", 0) == gate1_seed("e5", "aqi36", "random", 0)
    obs = np.arange(3, 40, 2)
    v1, v2 = ei.split_validation(obs, 0.1, 7), ei.split_validation(obs, 0.1, 7)
    assert np.array_equal(v1, v2) and v1.size == round(0.1 * obs.size) and np.isin(v1, obs).all()
    assert ei.split_validation(obs[:4], 0.1, 7).size == 1
