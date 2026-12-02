"""E5 backbone adapter: the official IGNNK (Wu, Zhuang, Labbe, Sun, AAAI 2021), trained on O only; batched inference.

Official code: github.com/Kaimaoge/IGNNK, commit 09fbcee3789de13ff2767f7244b9dcd81db12e90, in external/IGNNK (read
only; the repository has no licence file, so its source never goes into a public package). Only the model class
IGNNK of basic_structure.py is used: it is loaded from its file path (sha256-checked, no bytecode written, nothing
added to sys.path, so IGNNK's utils.py cannot shadow anything). IGNNK_train.py (zero-width spaces),
IGNNK_train_metr.py (hard-coded CUDA) and the pickle / zip data loaders of utils.py are not imported; what is needed
from them is rewritten below, with the official file and lines it follows. No conformal calibration here: the E5
driver feeds the residuals to the E7 calibrators (plan/E5_design.md section 2.6).

Graph (kernel_sigma, kernel_adjacency, dataset_adjacency, build_graph):
  * W = exp(-(d / sigma)^2), weights below 0.1 set to 0, self-loops kept (W_ii = 1). This is the DCRNN rule behind
    the official METR-LA graph data/metr/adj_mat.npy (diagonal 1, smallest weight 0.1001; reproduced exactly by
    dataset_adjacency, see the tests) and utils.py:226-230 (PEMS-BAY); the paper's Eq. 5.
  * sigma: METR-LA, PEMS-BAY: std of the listed directed road distances (utils.py:226-227). AQI-36: std of the
    AQI-36 distance matrix; AQI-437: the same sigma. The IGNNK repository has no AQI setting; this is the GRIN rule
    that KITS (air_quality.py:87-89, appendix "Datasets") and TRACK (dataloader/aqi36.py:62-75) apply to all their AQI
    baselines, IGNNK included. KITS and TRACK also drop the diagonal there; we keep IGNNK's own self-loops.
  * A graph on a node set is the submatrix of the dataset-level W (IGNNK_train.py:129, 320; paper Sec. 4.1), with
    A_q = rw(W)^T and A_h = rw(W^T)^T, rw = row normalisation (utils.py:264-274, IGNNK_train.py:321-322).
Training (train_ignnk), each iteration as IGNNK_train.py:295-334 (= IGNNK_train_metr.py:153-194, paper Algorithm 1):
  * batch windows of h steps with random starts in the training segment (np.random.randint(0, L - h), line 297);
  * one random subgraph of n_sub = n_o + n_m training nodes shared by the batch (line 298), its W submatrix and
    random-walk matrices (320-322); per window n_m random subgraph nodes masked to 0 (309-312);
  * inputs = readings * observed * not-masked / E (316); labels = readings / E (327); loss = nn.MSELoss() of
    out * observed against labels * observed, i.e. all observed subgraph nodes, masked or not (332, paper Eq. 4);
    Adam (291); iterations per epoch = L // (h * batch) (296); E is a constant scale.
Protocol changes (plan/E5_design.md section 2; the model, loss and sampling are untouched):
  * Only readings of O inside the train window are read (sliced once at the start). V (val_nodes, 10% of O) never
    enters a subgraph, a loss or E. Validation segment = the last val_time_frac of the train window, cut into
    non-overlapping h-step blocks; training windows lie entirely before it.
  * After every epoch: MAE on V in the validation blocks, graph O (plus val_extra_nodes, if given, with input 0),
    O minus V as input, V input 0. The best epoch's weights are kept (the official scripts keep the best epoch by
    the MAE of the unknown nodes on the test period: IGNNK_train_metr.py:205-210, Demo_METR-LA cell 8). By default
    all epochs run, as officially; cfg.patience adds early stopping.
  * Inference (predict, predict_groups): graph = given nodes (deployment: O and T), context readings / E as input
    (missing readings 0), every other node 0, outputs * E (utils.py:357-370), on given h-step blocks; many
    (context, target) groups go through one batched forward.
Hyperparameters (IGNNKConfig, official_config): h = 24, z = 100, K = 1, lr = 1e-4, batch = 4, 750 epochs
  (README.md:70 command for METR-LA with the defaults of IGNNK_train.py:38-81, identical to Demo_METR-LA cell 2; the
  later IGNNK_train_metr.py:123-135 uses 200 epochs and lr 1e-3; TRACK reproduces IGNNK "with the hyperparameters
  reported in the original paper"). E = 80 for the speed data (IGNNK_train.py:71, applied to every non-NREL data set);
  for AQI, which has no official value, the largest valid training reading of O minus V (ours; the official NREL
  script also takes a data maximum, IGNNK_nrel_sigmaA.py:65). n_m is passed by the caller (README: n_m = n_u, i.e.
  |T|); n_o + n_m = round(0.95 |O minus V|) (README: 93.5-98.8% of the known nodes in its four commands, METR-LA
  150 / 157). Device CPU, one thread; seeds stable_seed (crc32, never hash()) for numpy and torch.

Tests (from the project root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e5_ignnk.py -o log_cli=true --log-cli-level=INFO
Smoke run (one deployment, a few epochs, timings; from the project root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e5_ignnk.py --data-dir data --out-dir <dir> --dataset aqi36 --scheme random \
    --deployment 0 --epochs 3 --n-blocks 50 --n-masks 250 --mask-frac 0.2
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib.util
import json
import logging
import math
import platform
import sys
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
import torch
from torch import nn

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
IGNNK_DIR = ROOT / "external" / "IGNNK"
IGNNK_COMMIT = "09fbcee3789de13ff2767f7244b9dcd81db12e90"
IGNNK_MODEL_SHA256 = "14cb8196792d8373b60253f78fcb243050c0d8ac29a56c6553f3502d49e53ca8"
_OFFICIAL_MODULE = "ignnk_official_basic_structure"
SPEED_E_MAX = 80.0
ROAD_CSV = {"metr_la": ("raw_metr_la", "distances_la.csv"), "pems_bay": ("raw_pems_bay", "distances_bay.csv")}

__all__ = [
    "IGNNK_COMMIT",
    "FittedIGNNK",
    "Graph",
    "IGNNKConfig",
    "TrainInfo",
    "block_times",
    "build_graph",
    "dataset_adjacency",
    "kernel_adjacency",
    "kernel_sigma",
    "listed_road_distances",
    "official_config",
    "official_ignnk_class",
    "predict",
    "predict_groups",
    "random_walk_matrix",
    "split_validation",
    "stable_seed",
    "supports",
    "train_ignnk",
    "validation_split",
]

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- configuration and records


@dataclass(frozen=True)
class IGNNKConfig:
    """IGNNK settings (sources in the module docstring).

    Attributes:
        h: Window length; the input and output width of the network (official 24).
        z: Hidden width (official 100).
        k_order: Diffusion order K (official 1).
        lr: Adam learning rate (official 1e-4).
        batch: Windows per iteration, all on one subgraph (official 4).
        epochs: Epochs (official 750).
        sub_frac: n_o + n_m as a share of the training nodes O minus V.
        e_max: Scale E; None means the largest valid reading of O minus V in the training segment.
        adj_threshold: Kernel weights below this are 0 (official 0.1).
        val_node_frac: Share of O held out as V (design 2.1: 10%).
        val_time_frac: Share of the train window (at its end) used as validation segment.
        patience: Stop after this many epochs without a better validation MAE; None runs all epochs (official).
        chunk: Windows per forward pass at inference.
    """

    h: int = 24
    z: int = 100
    k_order: int = 1
    lr: float = 1e-4
    batch: int = 4
    epochs: int = 750
    sub_frac: float = 0.95
    e_max: float | None = None
    adj_threshold: float = 0.1
    val_node_frac: float = 0.1
    val_time_frac: float = 0.1
    patience: int | None = None
    chunk: int = 512

    def __post_init__(self) -> None:
        """Check the ranges.

        Raises:
            ValueError: If a size is not positive or a fraction is outside (0, 1].
        """
        for name in ("h", "z", "k_order", "batch", "epochs", "chunk"):
            if getattr(self, name) < 1:
                raise ValueError(f"IGNNKConfig.{name} must be >= 1")
        for name in ("sub_frac", "val_node_frac", "val_time_frac"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"IGNNKConfig.{name} must lie in (0, 1]")
        if self.lr <= 0.0 or (self.e_max is not None and self.e_max <= 0.0):
            raise ValueError("lr and e_max must be positive")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be None or >= 1")


def official_config(name: str) -> IGNNKConfig:
    """Official settings for a data set: E = 80 for the speed data, the data rule for AQI.

    Args:
        name: Data set name (aqi36, aqi437, metr_la, pems_bay).

    Returns:
        The configuration.

    Raises:
        ValueError: If the data set is unknown.
    """
    if name in ("metr_la", "pems_bay"):
        return IGNNKConfig(e_max=SPEED_E_MAX)
    if name in ("aqi36", "aqi437"):
        return IGNNKConfig()
    raise ValueError(f"no IGNNK setting for {name}")


@dataclass
class TrainInfo:
    """What happened during training.

    Attributes:
        epochs_run: Epochs trained.
        best_epoch: Epoch (0-based) whose weights were kept.
        best_val_mae: Its validation MAE on V (original units).
        iters_per_epoch: L // (h * batch).
        n_sub: Subgraph size n_o + n_m.
        n_mask: Masked nodes per window n_m.
        e_max: Scale E.
        train_segment: [start, stop) of the training windows.
        val_starts: Starts of the validation blocks.
        seconds: Wall time of training.
        stop_reason: "epochs" or "patience".
        curve: Per epoch: epoch, mean train loss, validation MAE, seconds.
    """

    epochs_run: int = 0
    best_epoch: int = -1
    best_val_mae: float = math.inf
    iters_per_epoch: int = 0
    n_sub: int = 0
    n_mask: int = 0
    e_max: float = math.nan
    train_segment: tuple[int, int] = (0, 0)
    val_starts: list[int] = field(default_factory=list)
    seconds: float = 0.0
    stop_reason: str = ""
    curve: list[dict[str, float]] = field(default_factory=list)


@dataclass
class FittedIGNNK:
    """A trained IGNNK with what inference needs.

    Attributes:
        net: The official IGNNK module with the best weights.
        adj: (n, n) data-set-level adjacency W; graphs are its submatrices.
        e_max: Scale E.
        cfg: Settings used.
        obs: Observed sensors O (sorted).
        val_nodes: V (sorted).
        train_nodes: O minus V (sorted).
        info: Training record.
    """

    net: nn.Module
    adj: np.ndarray
    e_max: float
    cfg: IGNNKConfig
    obs: np.ndarray
    val_nodes: np.ndarray
    train_nodes: np.ndarray
    info: TrainInfo


@dataclass(frozen=True)
class Graph:
    """A graph on a node set.

    Attributes:
        nodes: Data-set indices of the nodes, in graph order.
        adj: Submatrix of W on the nodes.
        a_q: Forward random-walk matrix rw(W)^T (float32 tensor).
        a_h: Backward random-walk matrix rw(W^T)^T (float32 tensor).
    """

    nodes: np.ndarray
    adj: np.ndarray
    a_q: torch.Tensor
    a_h: torch.Tensor


# ----------------------------------------------------------------------------- official model class, seeds


def official_ignnk_class() -> type[nn.Module]:
    """The class IGNNK of external/IGNNK/basic_structure.py, loaded from its path without writing bytecode.

    Returns:
        The official class IGNNK(h, z, k).

    Raises:
        FileNotFoundError: If the file is missing.
        RuntimeError: If the file differs from commit 09fbcee (sha256).
        ImportError: If the module cannot be loaded.
    """
    mod = sys.modules.get(_OFFICIAL_MODULE)
    if mod is None:
        path = IGNNK_DIR / "basic_structure.py"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found (clone IGNNK at commit {IGNNK_COMMIT})")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != IGNNK_MODEL_SHA256:
            raise RuntimeError(f"{path} has sha256 {digest}, expected {IGNNK_MODEL_SHA256} (commit {IGNNK_COMMIT})")
        spec = importlib.util.spec_from_file_location(_OFFICIAL_MODULE, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        mod = importlib.util.module_from_spec(spec)
        before = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        sys.modules[_OFFICIAL_MODULE] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(_OFFICIAL_MODULE, None)
            raise
        finally:
            sys.dont_write_bytecode = before
    return mod.IGNNK


def stable_seed(*parts: object) -> int:
    """Process-independent seed from the given parts (crc32, never hash())."""
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2**32


def _torch_setup() -> None:
    """CPU, one thread."""
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)


def _as_nodes(x: np.ndarray | Sequence[int], name: str, *, sort: bool = True) -> np.ndarray:
    """Unique int64 node indices (sorted unless sort is False).

    Raises:
        ValueError: If the array is empty, not 1-D or has duplicates.
    """
    a = np.asarray(x, dtype=np.int64)
    if a.ndim != 1 or a.size == 0 or np.unique(a).size != a.size:
        raise ValueError(f"{name} must be a non-empty 1-D array of distinct indices")
    return np.sort(a) if sort else a


# ----------------------------------------------------------------------------- graphs


def kernel_sigma(dist: np.ndarray) -> float:
    """Kernel width: std of the finite entries of a distance matrix (utils.py:226-227; GRIN np.std(dist)).

    Args:
        dist: (n, n) distances, inf where no distance is listed; computed in its dtype, as officially.

    Returns:
        sigma.
    """
    d = np.asarray(dist)
    return float(d[~np.isinf(d)].flatten().std())


def kernel_adjacency(dist: np.ndarray, sigma: float, threshold: float = 0.1) -> np.ndarray:
    """W = exp(-(d / sigma)^2), weights below threshold set to 0 (utils.py:228-230); inf distances give 0.

    Args:
        dist: (n, n) distances (self-distances 0 give the self-loops W_ii = 1); computed in its dtype.
        sigma: Kernel width.
        threshold: Weights below it are set to 0.

    Returns:
        (n, n) adjacency in the dtype of dist.
    """
    w = np.exp(-np.square(np.asarray(dist) / sigma))
    w[w < threshold] = 0
    return w


def listed_road_distances(csv_path: Path, ids: np.ndarray) -> np.ndarray:
    """Directed distances listed in a DCRNN distances csv (from, to, cost), as DCRNN gen_adj_mx / utils.py:210-224.

    Args:
        csv_path: The csv (a header line is skipped).
        ids: Sensor ids of the data set in column order.

    Returns:
        (n, n) float32 matrix, inf where a pair is not listed; later rows overwrite earlier ones.
    """
    pos = {str(int(float(s))): k for k, s in enumerate(np.asarray(ids).tolist())}
    dist = np.full((len(pos), len(pos)), np.inf, dtype=np.float32)
    with open(csv_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 3 or not parts[0].replace(".", "", 1).isdigit():
                continue
            a, b = str(int(float(parts[0]))), str(int(float(parts[1])))
            if a in pos and b in pos:
                dist[pos[a], pos[b]] = float(parts[2])
    return dist


def dataset_adjacency(
    data_dir: Path | str, name: str, dist: np.ndarray | None = None, threshold: float = 0.1
) -> tuple[np.ndarray, dict[str, object]]:
    """Data-set-level W for IGNNK (rules in the module docstring).

    Args:
        data_dir: Project data directory (clean/, raw_metr_la/, raw_pems_bay/).
        name: aqi36, aqi437, metr_la or pems_bay.
        dist: Great-circle distance matrix (km) of an AQI data set (Dataset.dist); loaded if None.
        threshold: Weight threshold.

    Returns:
        (W, description with the rule, sigma and its unit).

    Raises:
        ValueError: If the data set is unknown.
    """
    data_dir = Path(data_dir)
    if name in ROAD_CSV:
        with np.load(data_dir / "clean" / f"{name}.npz", allow_pickle=False) as z:
            ids = z["ids"]
        d = listed_road_distances(data_dir.joinpath(*ROAD_CSV[name]), ids)
        sigma = kernel_sigma(d)
        return kernel_adjacency(d, sigma, threshold), {
            "rule": "DCRNN gen_adj_mx on the listed directed road distances (official METR-LA adj_mat.npy)",
            "sigma": sigma, "sigma_unit": "m", "threshold": threshold, "self_loops": True}
    if name not in ("aqi36", "aqi437"):
        raise ValueError(f"no IGNNK graph rule for {name}")
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    from uk_core import haversine_matrix

    if dist is None:
        with np.load(data_dir / "clean" / f"{name}.npz", allow_pickle=False) as z:
            dist = haversine_matrix(z["lat"], z["lon"])
    with np.load(data_dir / "clean" / "aqi36.npz", allow_pickle=False) as z:
        sigma = kernel_sigma(haversine_matrix(z["lat"], z["lon"]))
    return kernel_adjacency(dist, sigma, threshold), {
        "rule": "Gaussian kernel on great-circle distance, sigma = std of the AQI-36 distance matrix "
                "(GRIN rule used by KITS and TRACK for AQI-36 and AQI-437)",
        "sigma": sigma, "sigma_unit": "km", "threshold": threshold, "self_loops": True}


def random_walk_matrix(adj: np.ndarray) -> np.ndarray:
    """Row-normalised D^-1 W, zero rows stay zero; the scipy operations of utils.py:264-274.

    Args:
        adj: (m, m) adjacency.

    Returns:
        (m, m) dense random-walk matrix.
    """
    adj_mx = sp.coo_matrix(adj)
    d = np.array(adj_mx.sum(1))
    with np.errstate(divide="ignore"):
        d_inv = np.power(d, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.0
    d_mat_inv = sp.diags(d_inv)
    return d_mat_inv.dot(adj_mx).tocoo().toarray()


def supports(adj: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """A_q = rw(W)^T and A_h = rw(W^T)^T as float32 tensors (IGNNK_train.py:321-322, utils.py:364-365).

    Args:
        adj: (m, m) adjacency.

    Returns:
        (A_q, A_h).
    """
    a_q = torch.from_numpy((random_walk_matrix(adj).T).astype("float32"))
    a_h = torch.from_numpy((random_walk_matrix(adj.T).T).astype("float32"))
    return a_q, a_h


def build_graph(adj: np.ndarray, nodes: np.ndarray | Sequence[int]) -> Graph:
    """Graph on a node set: the submatrix of the data-set-level W and its random-walk matrices.

    Args:
        adj: (n, n) data-set-level W (kernel_adjacency or dataset_adjacency).
        nodes: Data-set indices of the nodes (order kept).

    Returns:
        The Graph.

    Raises:
        ValueError: If the nodes are not distinct indices.
    """
    nd = _as_nodes(nodes, "nodes", sort=False)
    w = adj[np.ix_(nd, nd)]
    a_q, a_h = supports(w)
    return Graph(nodes=nd, adj=w, a_q=a_q, a_h=a_h)


# ----------------------------------------------------------------------------- times and validation nodes


def split_validation(obs: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """V: max(1, round(frac |O|)) sensors of O drawn uniformly with a fixed seed (rule of uk_gate2_prep.py:335-336).

    Args:
        obs: Observed sensors O.
        frac: Share of O (0.1 in E5).
        seed: Seed (stable_seed of the deployment).

    Returns:
        Sorted V.
    """
    obs = _as_nodes(obs, "obs")
    n_v = max(1, round(frac * obs.size))
    return np.sort(np.random.default_rng(seed).choice(obs, size=n_v, replace=False))


def validation_split(train_window: tuple[int, int], cfg: IGNNKConfig) -> tuple[int, np.ndarray]:
    """Validation blocks at the end of the train window.

    Args:
        train_window: [start, stop) of the train window.
        cfg: Settings (h, batch, val_time_frac).

    Returns:
        (end of the training segment, starts of the floor(val_time_frac (stop - start) / h) validation blocks).

    Raises:
        ValueError: If there is no validation block or the training segment is shorter than h * batch steps.
    """
    t0, t1 = int(train_window[0]), int(train_window[1])
    n_vb = math.floor(cfg.val_time_frac * (t1 - t0) / cfg.h)
    if n_vb < 1:
        raise ValueError(f"train window of {t1 - t0} steps leaves no validation block of {cfg.h} steps")
    seg_end = t1 - n_vb * cfg.h
    if seg_end - t0 < max(cfg.h * cfg.batch, cfg.h + 1):
        raise ValueError(f"training segment of {seg_end - t0} steps is shorter than h * batch (or h + 1)")
    return seg_end, seg_end + cfg.h * np.arange(n_vb, dtype=np.int64)


def block_times(blocks: np.ndarray, h: int) -> np.ndarray:
    """(n_blocks, h) time indices of h-step blocks starting at blocks."""
    return np.asarray(blocks, dtype=np.int64)[:, None] + np.arange(h, dtype=np.int64)[None, :]


# ----------------------------------------------------------------------------- training


@torch.no_grad()
def _val_mae(
    net: nn.Module, x_val: torch.Tensor, graph: Graph, gpos_v: np.ndarray, y_val: np.ndarray, m_val: np.ndarray,
    e_max: float,
) -> float:
    """MAE (original units) of V in the validation blocks."""
    out = net(x_val, graph.a_q, graph.a_h).numpy()
    pred = out[:, :, gpos_v].astype(np.float64) * e_max
    return float(np.abs(pred - y_val)[m_val].mean())


def train_ignnk(
    values: np.ndarray,
    valid: np.ndarray,
    obs: np.ndarray,
    train_window: tuple[int, int],
    val_nodes: np.ndarray,
    adj: np.ndarray,
    cfg: IGNNKConfig,
    seed: int,
    *,
    n_mask: int,
    val_extra_nodes: np.ndarray | None = None,
) -> FittedIGNNK:
    """Train the official IGNNK on readings of O only and keep the epoch with the best MAE on V.

    Args:
        values: (steps, n) readings of all sensors (only the columns of O inside the train window are read).
        valid: (steps, n) validity.
        obs: Observed sensors O.
        train_window: [start, stop) steps; the last val_time_frac is the validation segment.
        val_nodes: V, a subset of O: never a subgraph node, a loss term or part of E; scored in validation.
        adj: (n, n) data-set-level W.
        cfg: Settings.
        seed: Seed of numpy (time starts, subgraphs, masks) and torch (initial weights).
        n_mask: n_m, nodes masked per training window (README n_m = n_u: pass |T|).
        val_extra_nodes: Nodes outside O added to the validation graph with input 0 (only their place in W is
            used, never their readings); None: the validation graph is O.

    Returns:
        The FittedIGNNK with the best weights.

    Raises:
        ValueError: On inconsistent nodes or windows, n_mask outside [1, n_sub - 1], no valid training reading or
            no valid V reading in the validation segment.
    """
    _torch_setup()
    t_start = time.perf_counter()
    obs = _as_nodes(obs, "obs")
    val_nodes = _as_nodes(val_nodes, "val_nodes")
    if not np.isin(val_nodes, obs).all():
        raise ValueError("val_nodes must be a subset of obs")
    train_nodes = np.setdiff1d(obs, val_nodes, assume_unique=True)
    t0, t1 = int(train_window[0]), int(train_window[1])
    if not 0 <= t0 < t1 <= values.shape[0]:
        raise ValueError(f"train window {train_window} outside [0, {values.shape[0]}]")
    h = cfg.h
    seg_end, val_starts = validation_split((t0, t1), cfg)

    # The only reads of values / valid: the columns of O inside the train window.
    ok_o = np.asarray(valid[t0:t1][:, obs], dtype=bool)
    vals_o = np.where(ok_o, np.asarray(values[t0:t1][:, obs], dtype=np.float64), 0.0)
    pos_tr = np.searchsorted(obs, train_nodes)
    pos_v = np.searchsorted(obs, val_nodes)
    seg_len = seg_end - t0
    seg_vals, seg_ok = vals_o[:seg_len, pos_tr], ok_o[:seg_len, pos_tr]
    if cfg.e_max is None:
        if not seg_ok.any():
            raise ValueError("no valid training reading")
        e_max = float(seg_vals[seg_ok].max())
    else:
        e_max = float(cfg.e_max)
    x_tr = (seg_vals / e_max).astype(np.float32)
    m_tr = seg_ok.astype(np.float32)

    n_know = train_nodes.size
    n_sub = int(min(n_know, max(n_mask + 1, round(cfg.sub_frac * n_know))))
    if not 1 <= n_mask < n_sub:
        raise ValueError(f"n_mask = {n_mask} must lie in [1, n_sub - 1] with n_sub = {n_sub}")
    iters = seg_len // (h * cfg.batch)

    extra = np.empty(0, dtype=np.int64) if val_extra_nodes is None else _as_nodes(val_extra_nodes, "val_extra_nodes")
    if np.isin(extra, obs).any():
        raise ValueError("val_extra_nodes must lie outside obs")
    g_nodes = np.union1d(obs, extra)
    graph_v = build_graph(adj, g_nodes)
    vt = block_times(val_starts - t0, h)
    x_val = np.zeros((val_starts.size, h, g_nodes.size), dtype=np.float32)
    x_val[:, :, np.searchsorted(g_nodes, train_nodes)] = vals_o[vt][:, :, pos_tr] / e_max
    y_val, m_val = vals_o[vt][:, :, pos_v], ok_o[vt][:, :, pos_v]
    if not m_val.any():
        raise ValueError("no valid reading of V in the validation segment")
    x_val_t = torch.from_numpy(x_val)
    gpos_v = np.searchsorted(g_nodes, val_nodes)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = official_ignnk_class()(h, cfg.z, cfg.k_order)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    w_s = adj[np.ix_(train_nodes, train_nodes)]
    hours = np.arange(h)
    info = TrainInfo(iters_per_epoch=iters, n_sub=n_sub, n_mask=n_mask, e_max=e_max, train_segment=(t0, seg_end),
                     val_starts=val_starts.tolist(), stop_reason="epochs")
    best_state = copy.deepcopy(net.state_dict())
    since_best = 0
    for epoch in range(cfg.epochs):
        t_ep = time.perf_counter()
        loss_sum = 0.0
        for _ in range(iters):
            starts = rng.integers(0, seg_len - h, size=cfg.batch)
            sub = np.sort(rng.choice(n_know, size=n_sub, replace=False))
            masked = np.argsort(rng.random((cfg.batch, n_sub)), axis=1)[:, :n_mask]
            tidx = starts[:, None] + hours[None, :]
            x = x_tr[tidx][:, :, sub]
            m = m_tr[tidx][:, :, sub]
            keep = np.ones((cfg.batch, n_sub), dtype=np.float32)
            np.put_along_axis(keep, masked, 0.0, axis=1)
            inputs = torch.from_numpy(x * m * keep[:, None, :])
            mask = torch.from_numpy(m)
            labels = torch.from_numpy(x)
            a_q, a_h = supports(w_s[np.ix_(sub, sub)])
            optimizer.zero_grad()
            out = net(inputs, a_q, a_h)
            loss = criterion(out * mask, labels * mask)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
        val_mae = _val_mae(net, x_val_t, graph_v, gpos_v, y_val, m_val, e_max)
        info.curve.append({"epoch": epoch, "train_loss": loss_sum / iters, "val_mae": val_mae,
                           "seconds": time.perf_counter() - t_ep})
        info.epochs_run = epoch + 1
        logger.debug("epoch %d loss %.6g val MAE %.4f", epoch, loss_sum / iters, val_mae)
        if val_mae < info.best_val_mae:
            info.best_val_mae, info.best_epoch = val_mae, epoch
            best_state = copy.deepcopy(net.state_dict())
            since_best = 0
        else:
            since_best += 1
            if cfg.patience is not None and since_best >= cfg.patience:
                info.stop_reason = "patience"
                break
    net.load_state_dict(best_state)
    info.seconds = time.perf_counter() - t_start
    logger.info("IGNNK trained: %d epochs x %d iterations, best epoch %d, val MAE %.4f, E %.4g, %.1f s",
                info.epochs_run, iters, info.best_epoch, info.best_val_mae, e_max, info.seconds)
    return FittedIGNNK(net=net, adj=adj, e_max=e_max, cfg=cfg, obs=obs, val_nodes=val_nodes,
                       train_nodes=train_nodes, info=info)


# ----------------------------------------------------------------------------- inference


@torch.no_grad()
def predict_groups(
    model: FittedIGNNK,
    values: np.ndarray,
    valid: np.ndarray,
    graph_nodes: np.ndarray,
    contexts: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    blocks: np.ndarray | Sequence[np.ndarray],
    *,
    chunk: int | None = None,
) -> list[np.ndarray]:
    """Predictions for many (context, target) groups on one graph, batched over groups and blocks.

    Args:
        model: Trained model.
        values: (steps, n) readings (only the context columns of each group are read).
        valid: (steps, n) validity.
        graph_nodes: Nodes of the graph (deployment: O and T), distinct.
        contexts: Per group, the graph nodes whose readings are input (missing readings 0); all others input 0.
        targets: Per group, the graph nodes to return.
        blocks: Starts of h-step blocks: one 1-D array for all groups, or one per group.
        chunk: Windows per forward pass (default cfg.chunk); does not change the predictions.

    Returns:
        Per group, (n_blocks, h, n_targets) float64 predictions in the original units.

    Raises:
        ValueError: If a context or target is not a graph node, the group counts differ or a block leaves the data.
    """
    _torch_setup()
    h = model.cfg.h
    size = chunk or model.cfg.chunk
    if size < 1:
        raise ValueError("chunk must be >= 1")
    graph = build_graph(model.adj, graph_nodes)
    pos = np.full(model.adj.shape[0], -1, dtype=np.int64)
    pos[graph.nodes] = np.arange(graph.nodes.size)
    n_groups = len(contexts)
    if len(targets) != n_groups:
        raise ValueError("contexts and targets must have the same length")
    shared = isinstance(blocks, np.ndarray)
    if not shared and len(blocks) != n_groups:
        raise ValueError("blocks must be one array or one array per group")
    jobs = []
    for g in range(n_groups):
        ctx = _as_nodes(contexts[g], f"contexts[{g}]", sort=False)
        tgt = _as_nodes(targets[g], f"targets[{g}]", sort=False)
        if (pos[ctx] < 0).any() or (pos[tgt] < 0).any():
            raise ValueError(f"group {g}: contexts and targets must be graph nodes")
        blk = np.asarray(blocks if shared else blocks[g], dtype=np.int64).reshape(-1)
        if blk.size and (blk.min() < 0 or blk.max() + h > values.shape[0]):
            raise ValueError(f"group {g}: a block leaves [0, {values.shape[0]})")
        jobs.append((ctx, pos[ctx], pos[tgt], blk))
    outs = [np.empty((j[3].size, h, j[2].size), dtype=np.float64) for j in jobs]
    pieces = [(g, lo, min(lo + size, j[3].size)) for g, j in enumerate(jobs) for lo in range(0, j[3].size, size)]
    batch: list[tuple[int, int, int]] = []
    n_win = 0
    for piece in [*pieces, None]:
        if piece is not None and n_win + piece[2] - piece[1] <= size:
            batch.append(piece)
            n_win += piece[2] - piece[1]
            continue
        if batch:
            x = np.zeros((n_win, h, graph.nodes.size), dtype=np.float32)
            off = 0
            for g, lo, hi in batch:
                ctx, cpos, _, blk = jobs[g]
                tidx = block_times(blk[lo:hi], h)[:, :, None]
                ok = np.asarray(valid[tidx, ctx[None, None, :]], dtype=bool)
                v = np.asarray(values[tidx, ctx[None, None, :]], dtype=np.float64)
                x[off:off + hi - lo, :, cpos] = np.where(ok, v, 0.0) / model.e_max
                off += hi - lo
            y = model.net(torch.from_numpy(x), graph.a_q, graph.a_h).numpy()
            off = 0
            for g, lo, hi in batch:
                outs[g][lo:hi] = y[off:off + hi - lo][:, :, jobs[g][2]].astype(np.float64) * model.e_max
                off += hi - lo
        batch, n_win = ([piece], piece[2] - piece[1]) if piece is not None else ([], 0)
    return outs


def predict(
    model: FittedIGNNK,
    values: np.ndarray,
    valid: np.ndarray,
    graph_nodes: np.ndarray,
    context_nodes: np.ndarray,
    target_nodes: np.ndarray,
    blocks: np.ndarray,
) -> np.ndarray:
    """Predictions for one (context, target) group (see predict_groups).

    Args:
        model: Trained model.
        values: (steps, n) readings (only the context columns are read).
        valid: (steps, n) validity.
        graph_nodes: Nodes of the graph (deployment: O and T).
        context_nodes: Graph nodes whose readings are input; all others input 0.
        target_nodes: Graph nodes to return.
        blocks: Starts of the h-step blocks.

    Returns:
        (n_blocks, h, n_targets) float64 predictions in the original units.
    """
    return predict_groups(model, values, valid, graph_nodes, [context_nodes], [target_nodes],
                          np.asarray(blocks, dtype=np.int64))[0]


# ----------------------------------------------------------------------------- smoke run


def _eval_blocks(valid: np.ndarray, obs: np.ndarray, split: int, h: int, n_blocks: int, seed: int) -> np.ndarray:
    """n_blocks h-step blocks of the evaluation window [split, steps), tiled from split, drawn without replacement
    among blocks whose steps have >= 50% of O reporting at least half of the time (gate-2 rule, decided on O)."""
    step_ok = valid[:, obs].mean(axis=1) >= 0.5
    starts = split + h * np.arange((valid.shape[0] - split) // h)
    eligible = starts[step_ok[block_times(starts, h)].mean(axis=1) >= 0.5]
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(eligible, size=min(n_blocks, eligible.size), replace=False))


def smoke(args: argparse.Namespace) -> dict[str, object]:
    """Train on one deployment for a few epochs, predict T on test blocks, time a pool of static masks.

    Args:
        args: Parsed command line (see main).

    Returns:
        The summary written to smoke.json.
    """
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    import e7_common as ec
    from uk_gate1 import TRAIN_FRAC

    name, scheme, i = args.dataset, args.scheme, args.deployment
    ds = ec.load(args.data_dir, name)
    unobs, obs, frac, _ = ec.deployment(ds, scheme, i)
    n_t = ds.values.shape[0]
    adj, ginfo = dataset_adjacency(args.data_dir, name, ds.dist if name.startswith("aqi") else None)
    cfg = dataclasses.replace(official_config(name), epochs=args.epochs)
    val = split_validation(obs, cfg.val_node_frac, stable_seed("e5-ignnk-val", name, scheme, i))
    split = int(np.floor(TRAIN_FRAC[name] * n_t))
    fitted = train_ignnk(ds.values, ds.valid, obs, (0, split), val, adj, cfg,
                         stable_seed("e5-ignnk-train", name, scheme, i), n_mask=int(unobs.size))
    for row in fitted.info.curve:
        logger.info("epoch %d: %.2f s, train loss %.5g, val MAE %.3f", row["epoch"], row["seconds"],
                    row["train_loss"], row["val_mae"])

    graph = np.union1d(obs, unobs)
    blocks = _eval_blocks(ds.valid, obs, split, cfg.h, args.n_blocks, stable_seed("e5-ignnk-smoke-blocks", name,
                                                                                  scheme, i))
    t0 = time.perf_counter()
    pred_t = predict(fitted, ds.values, ds.valid, graph, obs, unobs, blocks)
    sec_t = time.perf_counter() - t0
    ts = block_times(blocks, cfg.h).ravel()
    y, ok = ds.values[ts][:, unobs], ds.valid[ts][:, unobs]
    pred_flat = pred_t.reshape(ts.size, unobs.size)

    e7cfg = ec.E7Config()
    ts_train = ec.times(ds, obs, scheme, i, e7cfg)[0]
    beta = ec.train_lr(ds, obs, ts_train, e7cfg, (name, scheme, i))
    cov = ec.fit_variogram(ds, obs, ts_train, e7cfg, "local")
    st = ec.predict_static(ds, unobs, obs, ts, e7cfg, beta, cov, eps=ec.sigma_floor(ds, obs, ts_train, e7cfg))
    common = ok & st.ok
    mae = {"ignnk": float(np.abs(pred_flat - y)[common].mean()),
           "ignnk_all_valid": float(np.abs(pred_flat - y)[ok].mean())}
    for p in ec.PREDICTORS:
        mae[p] = float(np.abs(st.preds[p] - y)[common].mean())

    mrng = np.random.default_rng(stable_seed("e5-ignnk-smoke-masks", name, scheme, i))
    m_size = max(1, round(args.mask_frac * obs.size))
    masks = [np.sort(mrng.choice(obs, size=m_size, replace=False)) for _ in range(args.n_masks)]
    contexts = [np.setdiff1d(obs, m, assume_unique=True) for m in masks]
    t0 = time.perf_counter()
    pool = predict_groups(fitted, ds.values, ds.valid, graph, contexts, masks, blocks)
    sec_pool = time.perf_counter() - t0
    t0 = time.perf_counter()
    single = [predict(fitted, ds.values, ds.valid, graph, contexts[g], masks[g], blocks) for g in range(5)]
    sec_single5 = time.perf_counter() - t0
    max_diff = max(float(np.max(np.abs(single[g] - pool[g]))) for g in range(5))

    ep = [row["seconds"] for row in fitted.info.curve]
    sec_epoch = float(np.mean(ep[1:])) if len(ep) > 1 else float(ep[0])
    official_epochs = IGNNKConfig().epochs
    n_cal, n_test, nb = 42, 84, max(blocks.size, 1)
    est = {"train_s": official_epochs * sec_epoch, "gamma_pool_s": sec_pool * n_cal / nb,
           "scp_a_s": sec_t * n_cal / nb, "T_s": sec_t * n_test / nb}
    est["total_s"] = sum(est.values())
    summary: dict[str, object] = {
        "dataset": name, "scheme": scheme, "deployment": i, "frac_target": frac,
        "n_obs": int(obs.size), "n_targets": int(unobs.size), "n_val_nodes": int(val.size),
        "val_nodes": val.tolist(), "graph": ginfo, "config": dataclasses.asdict(cfg),
        "train": {k: v for k, v in dataclasses.asdict(fitted.info).items() if k != "val_starts"},
        "n_val_blocks": len(fitted.info.val_starts), "n_test_blocks": int(blocks.size),
        "test_pairs_common": int(common.sum()), "test_pairs_valid": int(ok.sum()), "mae_T": mae,
        "predict_T_s": sec_t, "pool": {"n_masks": args.n_masks, "mask_size": m_size, "seconds": sec_pool,
                                       "per_group_5_seconds": sec_single5, "max_abs_diff_batched_vs_single": max_diff},
        "estimate_full_deployment": {**est, "assumes": f"{official_epochs} epochs at the mean epoch time (epochs "
                                     f"2.. of this run, validation included); Gamma {args.n_masks} masks x {n_cal} "
                                     f"calibration blocks; SCP-a one mask per calibration block; T on {n_test} "
                                     "test blocks"},
        "ignnk_commit": IGNNK_COMMIT,
        "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                "scipy": scipy.__version__, "machine": platform.machine(), "threads": torch.get_num_threads()},
    }
    return summary


def main() -> None:
    """Command line of the smoke run.

    Raises:
        SystemExit: On bad arguments.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset", default="aqi36")
    ap.add_argument("--scheme", default="random")
    ap.add_argument("--deployment", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-blocks", type=int, default=50)
    ap.add_argument("--n-masks", type=int, default=250)
    ap.add_argument("--mask-frac", type=float, default=0.2)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(args.out_dir / "smoke.log"), logging.StreamHandler()])
    summary = smoke(args)
    (args.out_dir / "smoke.json").write_text(json.dumps(summary, indent=2))
    logger.info("summary: %s", json.dumps({k: summary[k] for k in ("mae_T", "pool", "estimate_full_deployment")}))


if __name__ == "__main__":
    main()
