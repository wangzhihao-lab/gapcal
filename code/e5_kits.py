"""E5 backbone adapter: the official KITS (Xu, Long, Li et al., AAAI 2025), trained on O only; batched inference.

Official code: github.com/Sam1224/KITS, commit 957e20179758ea97cce17cf40bc08c668287724f, in external/KITS (read
only; S-Lab License 1.0, quoted at the end of this docstring). Only the model is used: lib/nn/models/kits.py (class
KITS) and the files on its import path, lib/__init__.py (epsilon), lib/nn/__init__.py, lib/nn/layers/__init__.py,
lib/nn/layers/spatial_conv.py (SpatialConvOrderK) and lib/nn/models/__init__.py. They are executed from their paths
as the private package _kits_official (sha256 of every file checked against the commit, no bytecode written, nothing
added to sys.path, so the repository's top-level package "lib" is never imported by name). train.py, the Lightning
filler (lib/fillers) and the data pipeline (lib/data, lib/datasets) are not imported (they need pytorch_lightning 1.4
and torchmetrics 0.5); what is needed from them is rewritten below in plain PyTorch, with the official file and lines
it follows. No conformal calibration here: the E5 driver feeds the residuals to the E7 calibrators
(plan/E5_design.md section 2.6).

Loading in this environment (Python 3.12, torch 2.15, numpy 2.5; einops, pytorch_lightning, torchmetrics absent):
  * einops (kits.py:7 `from einops import rearrange`): when it is not importable, a stand-in (_rearrange: named axes,
    one level of parentheses, the unit axis 1, row-major composition as in einops) is put in sys.modules["einops"]
    only while the official files execute and removed right after; a real einops is used when present.
  * uint8 masks in torch.where (kits.py:168, 171). The official masks are uint8 (gcn_cyc_virtual_filler.py:85
    `.byte()` in training; pd_dataset.py:39 `astype('uint8')` for validation and test), which torch 1.8 took as the
    condition of torch.where with a deprecation warning, reading it as mask != 0. The name `torch` inside the loaded
    kits module is replaced by _TorchForKits: torch's attributes unchanged, except that where() converts a uint8
    condition of its three-argument form with != 0 at these two call sites. The masks stay uint8 because
    kits.py:172-173 (1 - mask), 216 and 229 (1. - feat_mask) reject bool tensors in current torch.
  * The other old APIs sit in files that are not loaded: np.bool (lib/utils/utils.py:11, 17; metr_la.py:99),
    pytorch_lightning.metrics and torchmetrics (lib/nn/utils/metric_base.py, metrics.py). The masked L1 of the loss
    (metric_base.py:47-52, torch.where with a uint8 mask) and the zeroing of unobserved inputs
    (imputation_dataset.py:55, the same) are rewritten with bool masks; the values do not change.
  * The CPython 3.8 .pyc files committed under lib/**/__pycache__ are ignored by Python 3.12 (other cache tag).

Graph (dataset_adjacency, kernel_adjacency):
  * AQI-36, AQI-437: W = exp(-(d / theta)^2) on great-circle distances (km), theta = std of the AQI-36 distance matrix
    for both (air_quality.py:87-89, np.std(dist[:36, :36]), "use same theta for both air and air36";
    lib/utils/utils.py:198-205), weights below 0.1 set to 0 (adj_threshold of the yaml configs).
  * METR-LA, PEMS-BAY (road="listed", the default): the same kernel on the DCRNN listed road distances
    (metr_la.py:38-64, pems_bay.py:35-74): the distances of the csv pairs (data/raw_<name>/distances_*.csv, a later row
    overwrites an earlier one), inf elsewhere, sigma = std of the finite entries, weights below 0.1 set to 0.
    road="closure" uses data/clean/<name>_road.npz instead (shortest-path closure of the same list,
    code/prepare_gate1.py:127-172, read as uk_gate1.load_dataset does). That is not the official rule: many more pairs
    are finite, so sigma and the edge set change.
  * Diagonal 0 (air_quality.py:90-91; train.py:177-178 for every data set). A graph on a node set is the submatrix of
    the data-set-level W.
Training (train_kits); one step as GCNCycVirtualFiller.training_step (lib/fillers/gcn_cyc_virtual_filler.py:45-119):
  * a batch of 32 windows of h = 24 steps with uniform random starts drawn with replacement, 5120 windows (160 steps)
    per epoch (yaml samples_per_epoch, batch_size; spatiotemporal.py:134-137 RandomSampler(replacement=True) with
    drop_last; stride-1 windows, imputation_dataset.py:37-46, temporal_dataset.py:89);
  * known set = training nodes with a valid reading anywhere in the batch, ratio = |known set| / N (lines 51-58,
    recomputed every batch because self.known_set stays None, line 37); x, mask and y restricted to it (69-71);
  * virtual nodes: int(n1 / (ratio + 0.2 u)) - n1 with u ~ U(0, 1) (75-78), appended with input 0, mask 0, y = 0
    (83-86). Where the official code stops with `assert sub_entry_num > 0` (79), virtual_node_count raises
    VirtualNodeError stating the condition; the formula is not changed;
  * the model does the rest (kits.py:83-174, unchanged): adjacency restricted to the known set (89-90); one-hop
    neighbours of the first batch cached in the model and reused by later batches (94-103, kept as it is); every
    virtual node attached to a random existing node and, with one p ~ U(0, 1) per virtual node, to each one-hop
    neighbour of it, random edge directions, edge weights U(0, 1) (109-154), self-loops removed (116-117); second
    (NCR) pass with the mask inverted (171-174);
  * loss = masked L1 of the imputation against (y - bias) / (scale + epsilon) on the mask + 1 * mean L1 of the NCR
    pass against its target (110-111; metric_base.py:47-52, 74-77; scaled_target true in the yaml,
    filler.py:100-130); window trimming is a no-op (warm_up 0: lines 35, 39-43);
  * Adam, lr 2e-4, weight decay 0 (train.py:83, 86, 247-249; README command --lr 0.0002); gradient norm clipped to 1.0
    (train.py:88-89, 277-278); CosineAnnealingLR(T_max = epochs, eta_min = 1e-4) stepped once per epoch
    (train.py:244, 253-256); at most 300 epochs, stop after 50 epochs without a strictly lower validation MAE, keep the
    epoch with the lowest one, stop on a non-finite value (train.py:84-85, 268-269, 273-286, README --patience 50;
    Lightning 1.4 EarlyStopping and ModelCheckpoint);
  * scaling: one mean and one standard deviation (ddof 0) of all valid training readings (spatiotemporal.py:106-117,
    scalers.py:75-83, scaling_axis 'global' in the yaml); inputs (x - bias) / scale and 0 where the mask is 0
    (temporal_dataset.py:238-241, imputation_dataset.py:55); outputs * (scale + epsilon) + bias (filler.py:132-162).
Protocol changes (plan/E5_design.md section 2; the network, the loss, the increment strategy and the optimisation are
untouched):
  * Only readings of O inside the train window are read (sliced once at the start); T is never read. V (val_nodes,
    10% of O, drawn by the caller) never enters a batch, the known set, a loss or the scaler.
  * N of the ratio = n_total, which the caller sets to |O| + |T|: KITS assumes the number of unobserved nodes is known
    (its N counts every node of the data set, gcn_cyc_virtual_filler.py:55-57; plan/E5_backbone_recon.md 2.5 note 2).
  * Scaler statistics from the valid readings of O minus V in the training segment (official: the observed nodes in
    the training windows), computed in float64 (official float32).
  * Validation: the last val_time_frac of the train window, cut into non-overlapping h-step blocks (official: stride-1
    windows of the validation period); training windows lie entirely before it. After every epoch: MAE (original
    units) of V on these blocks, graph O plus val_extra_nodes, O minus V as input, V and the extra nodes input 0. The
    official monitor val_mae is the MAE of the unobserved nodes (gcn_cyc_virtual_filler.py:121-150), i.e. it selects
    the model with the targets. Its validation graph holds all N nodes, so pass T as val_extra_nodes to match it (only
    T's place in W is used, never its readings).
  * Inference (predict, predict_groups): model.adj is replaced by the submatrix of W on the given graph nodes, as
    train.py:288-291 replaces state_dict["model.adj"] (no weight depends on the node count), and restored afterwards;
    context readings scaled where valid with mask 1, every other node input 0 with mask 0; eval mode, no gradients;
    outputs * (scale + epsilon) + bias. A target that is also a context node gets its own input back at its valid
    times (kits.py:168).
  * Random numbers: window starts and the u of the virtual ratio come from the run's generator
    (np.random.default_rng(seed); official: torch's sampler and np.random.random()). The global generators that kits.py
    draws from itself (random.sample, random.choice, np.random.rand, torch.rand) and the weight initialisation are
    seeded with the run seed, as pl.seed_everything does (train.py:119), and restored when training ends.
  * Threads: left to the caller (official train.py:117 sets 1; smoke --threads). CPU only.
Hyperparameters (KITSConfig, official_config): config/kits/{aqi36,aqi,la_point,bay_point}.yaml are identical: window
  24, adj_threshold 0.1, scale true with scaling_axis 'global', scaled_target true, epochs 300, samples_per_epoch 5120,
  batch_size 32, d_hidden 64; train.py defaults: lr 2e-4, patience 50, l2_reg 0, grad clip 1.0 (norm), l1_loss, cosine
  schedule with eta_min 1e-4, use_adj_drop and use_init false (the README command passes only --lr 0.0002 --patience
  50); d_in = 1. The virtual-ratio noise 0.2 and the NCR weight 1 are hard-coded (gcn_cyc_virtual_filler.py:75, 111).
  Inference batch cfg.chunk = 32 windows (the official test loader uses batch_size 32); no operation mixes windows
  (the adjacency dropout of kits.py:57-78 is the identity with use_adj_drop false), so it does not change the output.
Smoke run (smoke, main): one deployment of code/e7_common.deployment (graph O and T, N = |O| + |T|, V = 10% of O);
  trains --epochs epochs, predicts T on --n-blocks test blocks and a pool of --n-masks random masks on the same blocks,
  and writes smoke.json: seconds per epoch (validation included), per block and per window, threads, parameter count,
  and per-deployment wall and core hours at 150 and 300 epochs for 250 Gamma masks x 42 calibration blocks + 42 SCP-a
  windows + 84 test blocks (plan/E5_design.md 2.2).

Licence of the official code (external/KITS/LICENSE, retained as its condition 1 asks; this adapter copies no KITS
source, re-implements the training loop described above and is for non-commercial research only):
    S-Lab License 1.0

    Copyright YEAR S-Lab

    Redistribution and use for non-commercial purpose in source and binary forms, with or without modification, are
    permitted provided that the following conditions are met:

    1. Redistributions of source code must retain the above copyright notice, this list of conditions and the
    following disclaimer.

    2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
    following disclaimer in the documentation and/or other materials provided with the distribution.

    3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
    products derived from this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
    INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
    SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
    WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
    USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

    In the event that redistribution and/or use for commercial purpose in source or binary forms, with or without
    modification is required, please contact the contributor(s) of the work.

Tests (from the project root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e5_kits.py -o log_cli=true --log-cli-level=INFO
Smoke run (one AQI-36 deployment, a few epochs, timings; from the project root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e5_kits.py --data-dir data --out-dir runs/<dir> --dataset aqi36 --scheme random \
    --deployment 0 --epochs 3 --threads 4 --n-blocks 50 --n-masks 20
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import importlib.util
import json
import logging
import math
import platform
import random
import sys
import time
import types
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
KITS_DIR = ROOT / "external" / "KITS"
KITS_COMMIT = "957e20179758ea97cce17cf40bc08c668287724f"
# Files executed from external/KITS: path -> sha256 at commit 957e201 (parents before children). Constant table.
KITS_FILES: dict[str, str] = {
    "lib/__init__.py": "d78e48f0585469cf9df4ff9fe76daed1f075b28b72b6173d766a12dc3de825cf",
    "lib/nn/__init__.py": "33dcf7744e4ac8122ef6254aa787370f44009565b6b77eb9a5a6c77a6c0b8078",
    "lib/nn/layers/__init__.py": "c11441b45aae8ecca01a612861aeaca1b72864516ac13282a993e33b473c9845",
    "lib/nn/layers/spatial_conv.py": "913223a86df360876ce9d6b339cd0e75ec5d969bfaff7a009840f7b1f9e79a65",
    "lib/nn/models/__init__.py": "1bbacd5a4739a1ae22633f6b28e9e2275b501d7ee723c3859e5d6fa7652289df",
    "lib/nn/models/kits.py": "0f89160c36502f12a949d5cf26ce4446bc3f709aaca54b8fd8e68862b79afd34",
}
# Execution order: a file after everything it imports (spatial_conv.py:4 needs lib.epsilon, layers/__init__.py
# re-exports spatial_conv, nn/__init__.py re-exports layers, kits.py:10 imports ..layers, models/__init__.py kits).
_EXEC_ORDER = (
    "lib/__init__.py",
    "lib/nn/layers/spatial_conv.py",
    "lib/nn/layers/__init__.py",
    "lib/nn/__init__.py",
    "lib/nn/models/kits.py",
    "lib/nn/models/__init__.py",
)
_PKG = "_kits_official"
_KITS_MODULE = f"{_PKG}.nn.models.kits"
_EINOPS_STANDIN = "_kits_einops_standin"
_ABSENT = object()
VIRTUAL_RATIO_NOISE = 0.2  # gcn_cyc_virtual_filler.py:75, dynamic_ratio = ratio + 0.2 * np.random.random()
NCR_WEIGHT = 1.0  # gcn_cyc_virtual_filler.py:111, loss + 1 * NCR loss
OFFICIAL_NAMES = {"aqi36": "aqi36", "aqi437": "aqi", "metr_la": "la_point", "pems_bay": "bay_point"}
AQI_DATASETS = ("aqi36", "aqi437")
ROAD_CSV = {"metr_la": ("raw_metr_la", "distances_la.csv"), "pems_bay": ("raw_pems_bay", "distances_bay.csv")}
N_GAMMA_MASKS, N_CAL_BLOCKS, N_TEST_BLOCKS = 250, 42, 84  # per deployment (E7 Gamma; plan/E5_design.md 2.2)

__all__ = [
    "AQI_DATASETS",
    "KITS_COMMIT",
    "KITS_DIR",
    "KITS_FILES",
    "NCR_WEIGHT",
    "OFFICIAL_NAMES",
    "VIRTUAL_RATIO_NOISE",
    "FittedKITS",
    "KITSConfig",
    "TrainInfo",
    "VirtualNodeError",
    "block_times",
    "dataset_adjacency",
    "kernel_adjacency",
    "kernel_sigma",
    "listed_road_distances",
    "official_config",
    "official_epsilon",
    "official_kits_class",
    "predict",
    "predict_groups",
    "split_validation",
    "stable_seed",
    "train_kits",
    "validation_split",
    "verify_official_files",
    "virtual_batch",
    "virtual_failure_probability",
    "virtual_node_count",
]

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- configuration and records


@dataclass(frozen=True)
class KITSConfig:
    """KITS settings (sources in the module docstring).

    Attributes:
        h: Window length (official 24).
        d_hidden: Hidden width (official 64).
        lr: Adam learning rate (official 2e-4).
        eta_min: Floor of the cosine schedule (official 1e-4); T_max = epochs (train.py:255).
        weight_decay: Adam weight decay (official l2_reg 0).
        grad_clip: Maximum gradient norm (official 1.0).
        epochs: Maximum number of epochs (official 300).
        patience: Stop after this many epochs without a lower validation MAE (official 50); None runs all epochs.
        samples_per_epoch: Training windows per epoch (official 5120).
        batch: Windows per training step (official 32).
        adj_threshold: Kernel weights below this are 0 (official 0.1).
        official_name: args.dataset_name seen by KITS.__init__ (kits.py:23; only "sea_loop_point" changes anything).
        use_adj_drop: Adjacency dropout of kits.py:41-45 (official false).
        use_init: Xavier / Kaiming initialisation of kits.py:47-55 (official false).
        val_node_frac: Share of O held out as V (design 2.1: 10%).
        val_time_frac: Share of the train window (at its end) used as validation segment.
        chunk: Windows per forward pass at validation and inference.
    """

    h: int = 24
    d_hidden: int = 64
    lr: float = 2e-4
    eta_min: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    epochs: int = 300
    patience: int | None = 50
    samples_per_epoch: int = 5120
    batch: int = 32
    adj_threshold: float = 0.1
    official_name: str = "aqi36"
    use_adj_drop: bool = False
    use_init: bool = False
    val_node_frac: float = 0.1
    val_time_frac: float = 0.1
    chunk: int = 32

    def __post_init__(self) -> None:
        """Check the ranges.

        Raises:
            ValueError: If a size is not positive, a fraction is outside (0, 1], a rate is negative or
                samples_per_epoch is smaller than batch (no training step).
        """
        for name in ("h", "d_hidden", "epochs", "samples_per_epoch", "batch", "chunk"):
            if getattr(self, name) < 1:
                raise ValueError(f"KITSConfig.{name} must be >= 1")
        for name in ("val_node_frac", "val_time_frac"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"KITSConfig.{name} must lie in (0, 1]")
        if self.lr <= 0.0 or self.eta_min < 0.0 or self.weight_decay < 0.0 or self.grad_clip <= 0.0:
            raise ValueError("lr and grad_clip must be positive, eta_min and weight_decay non-negative")
        if self.samples_per_epoch < self.batch:
            raise ValueError("samples_per_epoch must be >= batch (the official loader drops the last partial batch)")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be None or >= 1")


def official_config(name: str) -> KITSConfig:
    """Official settings for a data set (the four official yaml configs are identical).

    Args:
        name: Data set name (aqi36, aqi437, metr_la, pems_bay).

    Returns:
        The configuration.

    Raises:
        ValueError: If the data set is unknown.
    """
    if name not in OFFICIAL_NAMES:
        raise ValueError(f"no KITS setting for {name}")
    return KITSConfig(official_name=OFFICIAL_NAMES[name])


class VirtualNodeError(RuntimeError):
    """The condition of the official `assert sub_entry_num > 0` (gcn_cyc_virtual_filler.py:79) occurred."""


@dataclass
class TrainInfo:
    """What happened during training.

    Attributes:
        epochs_run: Epochs trained.
        best_epoch: Epoch (0-based) whose weights were kept.
        best_val_mae: Its validation MAE on V (original units).
        steps_per_epoch: samples_per_epoch // batch.
        n_known: Training nodes |O minus V|.
        n_total: N of the virtual-node ratio.
        bias: Scaler mean.
        scale: Scaler standard deviation.
        virtual_fail_prob: Probability per step that the official assert fires, with all training nodes known.
        stale_neighbour_batches: Steps whose known set differs from the first step's, on which the one-hop
            neighbour cache of kits.py:94-103 was built (it is reused as it is, as officially).
        train_segment: [start, stop) of the training windows.
        val_starts: Starts of the validation blocks.
        threads: torch.get_num_threads() during training.
        seconds: Wall time of training.
        stop_reason: "epochs", "patience" or "non-finite".
        curve: Per epoch: epoch, lr, mean train loss, mean number of virtual nodes, validation MAE, validation
            seconds, seconds (validation included).
    """

    epochs_run: int = 0
    best_epoch: int = -1
    best_val_mae: float = math.inf
    steps_per_epoch: int = 0
    n_known: int = 0
    n_total: int = 0
    bias: float = math.nan
    scale: float = math.nan
    virtual_fail_prob: float = 0.0
    stale_neighbour_batches: int = 0
    train_segment: tuple[int, int] = (0, 0)
    val_starts: list[int] = field(default_factory=list)
    threads: int = 0
    seconds: float = 0.0
    stop_reason: str = ""
    curve: list[dict[str, float]] = field(default_factory=list)


@dataclass
class FittedKITS:
    """A trained KITS with what inference needs.

    Attributes:
        net: The official KITS module with the best weights (eval mode; model.adj = W on O minus V).
        adj: (n, n) data-set-level W (diagonal 0); graphs are its submatrices.
        bias: Scaler mean.
        scale: Scaler standard deviation.
        cfg: Settings used.
        obs: Observed sensors O (sorted).
        val_nodes: V (sorted).
        train_nodes: O minus V (sorted).
        n_total: N of the virtual-node ratio.
        info: Training record.
    """

    net: nn.Module
    adj: np.ndarray
    bias: float
    scale: float
    cfg: KITSConfig
    obs: np.ndarray
    val_nodes: np.ndarray
    train_nodes: np.ndarray
    n_total: int
    info: TrainInfo


# ----------------------------------------------------------------------------- official code: loading and shims


def _einops_groups(side: str) -> list[list[str]]:
    """Axis groups of one side of an einops pattern: "b (s n) 1" -> [["b"], ["s", "n"], []] (1 is the unit axis).

    Raises:
        ValueError: On nested or unbalanced parentheses or a token other than a name or 1 (no ellipsis).
    """
    groups: list[list[str]] = []
    current: list[str] | None = None
    for tok in side.replace("(", " ( ").replace(")", " ) ").split():
        if tok == "(":
            if current is not None:
                raise ValueError(f"nested parentheses in {side!r}")
            current = []
        elif tok == ")":
            if current is None:
                raise ValueError(f"unbalanced parentheses in {side!r}")
            groups.append(current)
            current = None
        elif tok == "1":
            if current is None:
                groups.append([])
        elif tok.isidentifier():
            if current is None:
                groups.append([tok])
            else:
                current.append(tok)
        else:
            raise ValueError(f"token {tok!r} of {side!r} is outside the supported subset of einops")
    if current is not None:
        raise ValueError(f"unbalanced parentheses in {side!r}")
    return groups


def _rearrange(tensor: torch.Tensor, pattern: str, **axes_lengths: int) -> torch.Tensor:
    """Stand-in for einops.rearrange: the subset kits.py uses; composition is row-major ("(b s)": b outer), as einops.

    Args:
        tensor: Input tensor.
        pattern: "left -> right", e.g. "(b s) d n -> b d n s".
        **axes_lengths: Sizes needed to split a composed input group (e.g. b=..., s=...).

    Returns:
        The rearranged tensor (reshape, permute, reshape; a view when torch can give one).

    Raises:
        ValueError: If the pattern is outside the subset, the axes of the two sides differ or a size does not fit.
    """
    left_side, arrow, right_side = pattern.partition("->")
    if not arrow:
        raise ValueError(f"pattern {pattern!r} has no '->'")
    left, right = _einops_groups(left_side), _einops_groups(right_side)
    names_l = [a for g in left for a in g]
    names_r = [a for g in right for a in g]
    if len(set(names_l)) != len(names_l) or sorted(names_l) != sorted(names_r):
        raise ValueError(f"pattern {pattern!r}: the axes of the two sides differ or repeat")
    if set(axes_lengths) - set(names_l):
        raise ValueError(f"pattern {pattern!r}: unknown axes {sorted(set(axes_lengths) - set(names_l))}")
    if tensor.dim() != len(left):
        raise ValueError(f"pattern {pattern!r} expects {len(left)} dimensions, got {tensor.dim()}")
    sizes = {k: int(v) for k, v in axes_lengths.items()}
    for group, dim in zip(left, tensor.shape):
        free = [a for a in group if a not in sizes]
        known = math.prod(sizes[a] for a in group if a in sizes)
        if len(free) > 1:
            raise ValueError(f"pattern {pattern!r}: cannot split {group} without more axis lengths")
        if free:
            if known <= 0 or dim % known:
                raise ValueError(f"pattern {pattern!r}: dimension {dim} does not split into {group}")
            sizes[free[0]] = dim // known
        elif known != dim:
            raise ValueError(f"pattern {pattern!r}: dimension {dim} differs from {group} = {known}")
    out = tensor.reshape([sizes[a] for a in names_l])
    out = out.permute([names_l.index(a) for a in names_r])
    return out.reshape([math.prod(sizes[a] for a in g) for g in right])


class _TorchForKits:
    """The name `torch` inside the loaded kits.py: torch's attributes, except that where() reads a uint8 condition
    of its three-argument form as condition != 0, the torch 1.8 semantics kits.py:168 and 171 rely on."""

    def __getattr__(self, name: str) -> Any:
        """torch's attribute of that name."""
        return getattr(torch, name)

    @staticmethod
    def where(condition: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        """torch.where, with a uint8 condition converted to bool (non-zero is True) in the three-argument form."""
        if (args or kwargs) and condition.dtype == torch.uint8:
            condition = condition != 0
        return torch.where(condition, *args, **kwargs)


def _einops_importable() -> bool:
    """Whether a real einops can be imported (searched on sys.path only, nothing executed)."""
    if sys.modules.get("einops") is not None:
        return True
    try:
        return importlib.util.find_spec("einops") is not None
    except (ImportError, ValueError):
        return False


def _module_name(rel: str) -> tuple[str, bool]:
    """Private module name of an official file and whether it is a package (lib/x/__init__.py -> _kits_official.x)."""
    parts = rel[: -len(".py")].split("/")
    parts[0] = _PKG
    package = parts[-1] == "__init__"
    if package:
        parts = parts[:-1]
    return ".".join(parts), package


def verify_official_files() -> dict[str, str]:
    """Check the sha256 of every official file that is executed against commit 957e201.

    Returns:
        Path (relative to external/KITS) -> sha256.

    Raises:
        FileNotFoundError: If a file is missing.
        RuntimeError: If a file differs from the commit.
    """
    digests = {}
    for rel, expected in KITS_FILES.items():
        path = KITS_DIR / rel
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found (clone KITS at commit {KITS_COMMIT})")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"{path} has sha256 {digest}, expected {expected} (commit {KITS_COMMIT})")
        digests[rel] = digest
    return digests


def _load_official() -> types.ModuleType:
    """Execute the official files as the private package _kits_official and return the kits module.

    All module objects are created and registered first (their package __path__ emptied, so no other file of the
    repository can be found), then executed in _EXEC_ORDER with bytecode writing off. einops gets the stand-in only
    while the files execute, and only if it is not importable. Afterwards the kits module sees _TorchForKits as torch.

    Returns:
        The module _kits_official.nn.models.kits.

    Raises:
        FileNotFoundError: If a file is missing.
        RuntimeError: If a file differs from commit 957e201.
        ImportError: If a module cannot be created.
    """
    mod = sys.modules.get(_KITS_MODULE)
    if mod is not None:
        return mod
    verify_official_files()
    created: list[str] = []
    modules: dict[str, types.ModuleType] = {}
    standin = not _einops_importable()
    previous_einops = sys.modules.get("einops", _ABSENT)
    before = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        for rel in KITS_FILES:
            name, package = _module_name(rel)
            spec = importlib.util.spec_from_file_location(
                name, KITS_DIR / rel, submodule_search_locations=[] if package else None)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load {KITS_DIR / rel}")
            module = importlib.util.module_from_spec(spec)
            if package:
                module.__path__ = []
            sys.modules[name] = module
            created.append(name)
            modules[rel] = module
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(sys.modules[parent], child, module)
        if standin:
            shim = types.ModuleType(_EINOPS_STANDIN, "Stand-in for einops.rearrange (the subset kits.py uses).")
            shim.rearrange = _rearrange  # type: ignore[attr-defined]
            sys.modules["einops"] = shim
        for rel in _EXEC_ORDER:
            module = modules[rel]
            module.__spec__.loader.exec_module(module)  # type: ignore[union-attr]
    except BaseException:
        for name in created:
            sys.modules.pop(name, None)
        raise
    finally:
        if standin:
            if previous_einops is _ABSENT:
                sys.modules.pop("einops", None)
            else:
                sys.modules["einops"] = previous_einops  # type: ignore[assignment]
        sys.dont_write_bytecode = before
    kits_mod = modules["lib/nn/models/kits.py"]
    kits_mod.torch = _TorchForKits()  # type: ignore[attr-defined]
    return kits_mod


def official_kits_class() -> type[nn.Module]:
    """The class KITS of external/KITS/lib/nn/models/kits.py (loaded once, see _load_official).

    Returns:
        The official class KITS(adj, d_in, d_hidden, args).

    Raises:
        FileNotFoundError: If a file is missing.
        RuntimeError: If a file differs from commit 957e201.
        ImportError: If a module cannot be loaded.
    """
    return _load_official().KITS


def official_epsilon() -> float:
    """epsilon of lib/__init__.py:26 (1e-8), used by the official scaling (filler.py:130, 162)."""
    _load_official()
    return float(sys.modules[_PKG].epsilon)


def _model_args(cfg: KITSConfig) -> types.SimpleNamespace:
    """The three fields of train.py's args that KITS.__init__ reads (kits.py:23, 41, 47)."""
    return types.SimpleNamespace(dataset_name=cfg.official_name, use_adj_drop=cfg.use_adj_drop,
                                 use_init=cfg.use_init)


# ----------------------------------------------------------------------------- seeds and nodes


def stable_seed(*parts: object) -> int:
    """Process-independent seed from the given parts (crc32, never hash())."""
    return zlib.crc32("|".join(map(str, parts)).encode()) % 2**32


@contextlib.contextmanager
def _seeded_global_rngs(seed: int) -> Iterator[None]:
    """Seed random, numpy's global generator and torch as pl.seed_everything (train.py:119); restore them on exit."""
    states = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.random.set_rng_state(states[2])


def _as_nodes(x: np.ndarray | Sequence[int], name: str, *, sort: bool = True) -> np.ndarray:
    """Unique int64 node indices (sorted unless sort is False).

    Raises:
        ValueError: If the array is empty, not 1-D or has duplicates.
    """
    a = np.asarray(x, dtype=np.int64)
    if a.ndim != 1 or a.size == 0 or np.unique(a).size != a.size:
        raise ValueError(f"{name} must be a non-empty 1-D array of distinct indices")
    return np.sort(a) if sort else a


def split_validation(obs: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """V: max(1, round(frac |O|)) sensors of O drawn uniformly with a fixed seed (same rule and draws as
    e5_ignnk.split_validation, so both backbones get the same V from the same seed).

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


def validation_split(train_window: tuple[int, int], cfg: KITSConfig) -> tuple[int, np.ndarray]:
    """Validation blocks at the end of the train window.

    Args:
        train_window: [start, stop) of the train window.
        cfg: Settings (h, val_time_frac).

    Returns:
        (end of the training segment, starts of the floor(val_time_frac (stop - start) / h) validation blocks).

    Raises:
        ValueError: If there is no validation block or the training segment is shorter than one window.
    """
    t0, t1 = int(train_window[0]), int(train_window[1])
    n_vb = math.floor(cfg.val_time_frac * (t1 - t0) / cfg.h)
    if n_vb < 1:
        raise ValueError(f"train window of {t1 - t0} steps leaves no validation block of {cfg.h} steps")
    seg_end = t1 - n_vb * cfg.h
    if seg_end - t0 < cfg.h:
        raise ValueError(f"training segment of {seg_end - t0} steps is shorter than one window of {cfg.h}")
    return seg_end, seg_end + cfg.h * np.arange(n_vb, dtype=np.int64)


def block_times(blocks: np.ndarray, h: int) -> np.ndarray:
    """(n_blocks, h) time indices of h-step blocks starting at blocks."""
    return np.asarray(blocks, dtype=np.int64)[:, None] + np.arange(h, dtype=np.int64)[None, :]


# ----------------------------------------------------------------------------- graphs


def kernel_sigma(dist: np.ndarray) -> float:
    """Kernel width: std of the finite entries of a distance matrix, in its dtype (metr_la.py:60-62; for AQI-36,
    whose distances are all finite, np.std(dist) of air_quality.py:88).

    Args:
        dist: (n, n) distances, inf where no distance is listed.

    Returns:
        sigma.
    """
    d = np.asarray(dist)
    return float(d[~np.isinf(d)].flatten().std())


def kernel_adjacency(dist: np.ndarray, sigma: float, threshold: float = 0.1) -> np.ndarray:
    """W = exp(-(d / sigma)^2), weights below threshold set to 0, diagonal 0 (lib/utils/utils.py:198-205 with
    air_quality.py:90-91; metr_la.py:63-64; train.py:178); inf distances give 0.

    Args:
        dist: (n, n) distances; computed in its dtype, as officially.
        sigma: Kernel width.
        threshold: Weights below it are set to 0.

    Returns:
        (n, n) adjacency in the dtype of dist.
    """
    w = np.exp(-np.square(np.asarray(dist) / sigma))
    w[w < threshold] = 0
    np.fill_diagonal(w, 0.0)
    return w


def listed_road_distances(csv_path: Path, ids: np.ndarray) -> np.ndarray:
    """Directed distances listed in a DCRNN distances csv (from, to, cost), as metr_la.py:43-55 / pems_bay.py:40-51.

    Args:
        csv_path: The csv (a header line is skipped).
        ids: Sensor ids of the data set in column order.

    Returns:
        (n, n) float32 matrix, inf where a pair is not listed; a later row overwrites an earlier one.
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
    data_dir: Path | str, name: str, dist: np.ndarray | None = None, threshold: float = 0.1, road: str = "listed"
) -> tuple[np.ndarray, dict[str, object]]:
    """Data-set-level W for KITS (rules in the module docstring).

    Args:
        data_dir: Project data directory (clean/, raw_metr_la/, raw_pems_bay/).
        name: aqi36, aqi437, metr_la or pems_bay.
        dist: Great-circle distance matrix (km) of an AQI data set (Dataset.dist); loaded if None.
        threshold: Weight threshold.
        road: Traffic data only: "listed" (official, DCRNN csv pairs) or "closure" (data/clean/<name>_road.npz).

    Returns:
        (W, description with the rule, sigma and its unit, threshold, number of edges).

    Raises:
        ValueError: If the data set or the road source is unknown, or the road matrix ids differ from the data set.
    """
    data_dir = Path(data_dir)
    if name in ROAD_CSV:
        with np.load(data_dir / "clean" / f"{name}.npz", allow_pickle=False) as z:
            ids = z["ids"]
        if road == "listed":
            d = listed_road_distances(data_dir.joinpath(*ROAD_CSV[name]), ids)
            rule, unit = "DCRNN listed road distances (official metr_la.py:38-64 / pems_bay.py:35-74)", "m"
        elif road == "closure":
            with np.load(data_dir / "clean" / f"{name}_road.npz", allow_pickle=False) as z:
                if not np.array_equal(z["ids"], ids):
                    raise ValueError(f"{name}: road matrix ids differ from the dataset ids")
                d = z["road_km"]
            rule, unit = "shortest-path closure of the listed road distances (not the official rule)", "km"
        else:
            raise ValueError(f"unknown road source {road!r}")
        sigma = kernel_sigma(d)
        w = kernel_adjacency(d, sigma, threshold)
        return w, {"rule": rule, "sigma": sigma, "sigma_unit": unit, "threshold": threshold, "self_loops": False,
                   "edges": int((w > 0).sum())}
    if name not in AQI_DATASETS:
        raise ValueError(f"no KITS graph rule for {name}")
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    from uk_core import haversine_matrix

    if dist is None:
        with np.load(data_dir / "clean" / f"{name}.npz", allow_pickle=False) as z:
            dist = haversine_matrix(z["lat"], z["lon"])
    with np.load(data_dir / "clean" / "aqi36.npz", allow_pickle=False) as z:
        sigma = kernel_sigma(haversine_matrix(z["lat"], z["lon"]))
    w = kernel_adjacency(dist, sigma, threshold)
    return w, {"rule": "Gaussian kernel on great-circle distance, theta = std of the AQI-36 distance matrix "
                       "(official air_quality.py:87-91)",
               "sigma": sigma, "sigma_unit": "km", "threshold": threshold, "self_loops": False,
               "edges": int((w > 0).sum())}


# ----------------------------------------------------------------------------- increment training strategy


def virtual_node_count(n_known: int, n_total: int, u: float) -> int:
    """Number of virtual nodes of one training step (gcn_cyc_virtual_filler.py:57, 75-79).

    ratio = n_known / n_total (line 57), dynamic_ratio = ratio + 0.2 u (line 75), count = int(n_known /
    dynamic_ratio) - n_known (lines 76-78).

    Args:
        n_known: Training nodes with a valid reading in the batch (n1).
        n_total: N.
        u: The U(0, 1) draw of the step.

    Returns:
        The number of virtual nodes (> 0).

    Raises:
        VirtualNodeError: If the count is <= 0, where the official code stops with `assert sub_entry_num > 0`
            (line 79); for n_known >= 1 this happens exactly when ratio + 0.2 u > n_known / (n_known + 1).
        ValueError: If n_total < n_known or u is outside [0, 1).
    """
    if n_known < 0 or n_total < max(n_known, 1) or not 0.0 <= u < 1.0:
        raise ValueError(f"need 0 <= n_known <= n_total, n_total >= 1 and 0 <= u < 1 (got {n_known}, {n_total}, {u})")
    ratio = float(n_known / n_total)
    dynamic = ratio + VIRTUAL_RATIO_NOISE * u
    count = (int(n_known / dynamic) if dynamic > 0.0 else 0) - n_known
    if count <= 0:
        raise VirtualNodeError(
            f"KITS increment training: {n_known} known nodes, N = {n_total}: ratio {ratio:.6f} + 0.2 * {u:.6f} = "
            f"{dynamic:.6f} > {n_known} / {n_known + 1} = {n_known / (n_known + 1):.6f} gives {count} virtual nodes; "
            "the official code stops here (gcn_cyc_virtual_filler.py:79 assert sub_entry_num > 0). It can happen "
            "when (|O| - |V|) / N + 0.2 exceeds n / (n + 1), e.g. AQI-36 with |T| <= 5.")
    return count


def virtual_failure_probability(n_known: int, n_total: int) -> float:
    """Probability per step that the official assert fires: P(n/N + 0.2 u > n/(n + 1)), u ~ U(0, 1).

    Args:
        n_known: Training nodes with a valid reading in the batch (normally |O minus V|).
        n_total: N.

    Returns:
        The probability in [0, 1].

    Raises:
        ValueError: If not 1 <= n_known <= n_total.
    """
    if not 1 <= n_known <= n_total:
        raise ValueError(f"need 1 <= n_known <= n_total (got {n_known}, {n_total})")
    margin = n_known / (n_known + 1) - n_known / n_total
    return float(min(1.0, max(0.0, 1.0 - margin / VIRTUAL_RATIO_NOISE)))


def virtual_batch(
    x: np.ndarray, valid: np.ndarray, target: np.ndarray, n_total: int, u: float, pad_target: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], int]:
    """One training batch of the increment strategy (gcn_cyc_virtual_filler.py:51-92).

    Args:
        x: (b, s, n) scaled inputs of the training nodes, 0 where not valid.
        valid: (b, s, n) validity.
        target: (b, s, n) scaled targets (y - bias) / (scale + epsilon).
        n_total: N.
        u: The U(0, 1) draw of the step.
        pad_target: Target of a virtual node, (0 - bias) / (scale + epsilon) as y = 0 there (line 86; never in a loss
            term because its mask is 0).

    Returns:
        (x, mask (uint8), target), each (b, s, n1 + n_virtual, 1) with the known nodes first and the virtual nodes
        (input 0, mask 0) after them (lines 83-86); the known set (positions among the n training nodes that have a
        valid reading somewhere in the batch, lines 53-56); n_virtual.

    Raises:
        VirtualNodeError: Where the official assert fires (see virtual_node_count).
    """
    known = np.flatnonzero(np.asarray(valid, dtype=bool).any(axis=(0, 1)))
    n1 = int(known.size)
    if n1 == 0:
        raise VirtualNodeError("no training node has a valid reading in the batch: the official known set is empty "
                               "and gcn_cyc_virtual_filler.py:79 assert sub_entry_num > 0 fails")
    n_virtual = virtual_node_count(n1, n_total, u)
    b, s = x.shape[:2]
    n2 = n1 + n_virtual
    xa = np.zeros((b, s, n2, 1), dtype=np.float32)
    ma = np.zeros((b, s, n2, 1), dtype=np.uint8)
    ta = np.full((b, s, n2, 1), pad_target, dtype=np.float32)
    xa[:, :, :n1, 0] = x[:, :, known]
    ma[:, :, :n1, 0] = valid[:, :, known]
    ta[:, :, :n1, 0] = target[:, :, known]
    return torch.from_numpy(xa), torch.from_numpy(ma), torch.from_numpy(ta), known.tolist(), n_virtual


def _masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MaskedMetric(F.l1_loss) on one batch (metric_base.py:47-52, 74-77): sum of |pred - target| on the mask over
    the mask count (the sum itself if the mask is empty); a uint8 mask is read as mask != 0."""
    val = F.l1_loss(pred, target, reduction="none")
    keep = mask if mask.dtype == torch.bool else mask != 0
    val = torch.where(keep, val, torch.zeros_like(val))
    count = keep.sum()
    return val.sum() / count if int(count) > 0 else val.sum()


# ----------------------------------------------------------------------------- forward passes on a graph


@contextlib.contextmanager
def _on_graph(net: nn.Module, adj: np.ndarray) -> Iterator[None]:
    """Put the adjacency of a graph into model.adj and switch to eval mode; restore both on exit.

    The official way to run a trained KITS on another node set: train.py:288-291 overwrites state_dict["model.adj"];
    kits.py:81 reads self.adj at every forward pass and no weight depends on the node count.
    """
    saved, was_training = net.adj, net.training
    net.adj = torch.from_numpy(np.ascontiguousarray(adj, dtype=np.float32))
    net.eval()
    try:
        yield
    finally:
        net.adj = saved
        net.train(was_training)


def _forward(net: nn.Module, x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Forward pass of windows on the graph in net.adj (call under no_grad, in eval mode).

    Args:
        net: The KITS module.
        x: (b, h, n) float32 scaled inputs, 0 outside the mask.
        m: (b, h, n) mask (bool or uint8); passed as uint8, as officially.

    Returns:
        (b, h, n) float32 scaled outputs (the inputs themselves where the mask is 1, kits.py:168).
    """
    out = net(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)[..., None]),
              torch.from_numpy(np.ascontiguousarray(m, dtype=np.uint8)[..., None]))
    return out[..., 0].numpy()


@torch.no_grad()
def _val_mae(
    net: nn.Module, adj_v: np.ndarray, x_val: np.ndarray, m_val: np.ndarray, gpos_v: np.ndarray,
    y_val: np.ndarray, ok_val: np.ndarray, bias: float, scale: float, chunk: int,
) -> float:
    """MAE (original units) of V in the validation blocks."""
    eps = official_epsilon()
    with _on_graph(net, adj_v):
        out = np.concatenate([_forward(net, x_val[lo:lo + chunk], m_val[lo:lo + chunk])
                              for lo in range(0, x_val.shape[0], chunk)])
    pred = out[:, :, gpos_v].astype(np.float64) * (scale + eps) + bias
    return float(np.abs(pred - y_val)[ok_val].mean())


# ----------------------------------------------------------------------------- training


def train_kits(
    values: np.ndarray,
    valid: np.ndarray,
    obs: np.ndarray,
    train_window: tuple[int, int],
    val_nodes: np.ndarray,
    adj: np.ndarray,
    cfg: KITSConfig,
    seed: int,
    *,
    n_total: int,
    val_extra_nodes: np.ndarray | None = None,
) -> FittedKITS:
    """Train the official KITS on readings of O only and keep the epoch with the best MAE on V.

    Args:
        values: (steps, n) readings of all sensors (only the columns of O inside the train window are read).
        valid: (steps, n) validity.
        obs: Observed sensors O.
        train_window: [start, stop) steps; the last val_time_frac is the validation segment.
        val_nodes: V, a subset of O: never in a batch, the known set, a loss or the scaler; scored in validation.
        adj: (n, n) data-set-level W (dataset_adjacency; diagonal 0).
        cfg: Settings.
        seed: Seed of the run's generator (window starts, virtual-ratio draws) and of the global random, numpy and
            torch generators during training (kits.py draws, initial weights); the global states are restored.
        n_total: N of the virtual-node ratio; pass |O| + |T| (KITS knows the number of unobserved nodes).
        val_extra_nodes: Nodes outside O added to the validation graph with input 0 (only their place in W is used,
            never their readings); pass T to validate on the deployment graph, as the official validation runs on all
            N nodes. None: the validation graph is O.

    Returns:
        The FittedKITS with the best weights, in eval mode.

    Raises:
        ValueError: On inconsistent nodes, windows or n_total, no valid training reading, constant readings or no
            valid V reading in the validation segment.
        VirtualNodeError: Where the official `assert sub_entry_num > 0` fires (see virtual_node_count).
        RuntimeError: If the forward pass fails on the stale one-hop neighbour cache of kits.py:94-103 (a step whose
            known set differs from the first step's).
    """
    t_start = time.perf_counter()
    obs = _as_nodes(obs, "obs")
    val_nodes = _as_nodes(val_nodes, "val_nodes")
    if not np.isin(val_nodes, obs).all():
        raise ValueError("val_nodes must be a subset of obs")
    train_nodes = np.setdiff1d(obs, val_nodes, assume_unique=True)
    if train_nodes.size == 0:
        raise ValueError("O minus V is empty")
    if n_total < obs.size:
        raise ValueError(f"n_total = {n_total} must be at least |O| = {obs.size} (N = |O| + |T|)")
    n = values.shape[1]
    if np.asarray(adj).shape != (n, n) or valid.shape != values.shape:
        raise ValueError("adj must be (n, n) and valid must have the shape of values")
    t0, t1 = int(train_window[0]), int(train_window[1])
    if not 0 <= t0 < t1 <= values.shape[0]:
        raise ValueError(f"train window {train_window} outside [0, {values.shape[0]}]")
    h = cfg.h
    seg_end, val_starts = validation_split((t0, t1), cfg)
    seg_len = seg_end - t0

    # The only reads of values / valid: the columns of O inside the train window.
    ok_o = np.asarray(valid[t0:t1][:, obs], dtype=bool)
    vals_o = np.where(ok_o, np.asarray(values[t0:t1][:, obs], dtype=np.float64), 0.0)
    pos_tr = np.searchsorted(obs, train_nodes)
    pos_v = np.searchsorted(obs, val_nodes)
    seg_vals, seg_ok = vals_o[:seg_len, pos_tr], ok_o[:seg_len, pos_tr]
    if not seg_ok.any():
        raise ValueError("no valid reading of O minus V in the training segment")
    readings = seg_vals[seg_ok]
    bias, scale = float(readings.mean()), float(readings.std())
    if not scale > 0.0:
        raise ValueError("the training readings are constant (scaler standard deviation 0)")
    eps = official_epsilon()
    x_tr = np.where(seg_ok, (seg_vals - bias) / scale, 0.0).astype(np.float32)
    t_tr = np.where(seg_ok, (seg_vals - bias) / (scale + eps), 0.0).astype(np.float32)
    pad_target = (0.0 - bias) / (scale + eps)

    extra = np.empty(0, dtype=np.int64) if val_extra_nodes is None else _as_nodes(val_extra_nodes, "val_extra_nodes")
    if np.isin(extra, obs).any():
        raise ValueError("val_extra_nodes must lie outside obs")
    g_nodes = np.union1d(obs, extra)
    adj_v = np.asarray(adj)[np.ix_(g_nodes, g_nodes)]
    vt = block_times(val_starts - t0, h)
    gpos_tr = np.searchsorted(g_nodes, train_nodes)
    ok_in = ok_o[vt][:, :, pos_tr]
    x_val = np.zeros((val_starts.size, h, g_nodes.size), dtype=np.float32)
    m_val = np.zeros((val_starts.size, h, g_nodes.size), dtype=bool)
    x_val[:, :, gpos_tr] = np.where(ok_in, (vals_o[vt][:, :, pos_tr] - bias) / scale, 0.0)
    m_val[:, :, gpos_tr] = ok_in
    y_val, ok_val = vals_o[vt][:, :, pos_v], ok_o[vt][:, :, pos_v]
    if not ok_val.any():
        raise ValueError("no valid reading of V in the validation segment")
    gpos_v = np.searchsorted(g_nodes, val_nodes)

    n_known = int(train_nodes.size)
    p_fail = virtual_failure_probability(n_known, n_total)
    if p_fail > 0.0:
        logger.warning("KITS: |O \\ V| = %d, N = %d: the official assert sub_entry_num > 0 fires with probability "
                       "%.4f per step (VirtualNodeError when it does)", n_known, n_total, p_fail)
    steps = cfg.samples_per_epoch // cfg.batch
    info = TrainInfo(steps_per_epoch=steps, n_known=n_known, n_total=int(n_total), bias=bias, scale=scale,
                     virtual_fail_prob=p_fail, train_segment=(t0, seg_end), val_starts=val_starts.tolist(),
                     threads=torch.get_num_threads(), stop_reason="epochs")
    rng = np.random.default_rng(seed)
    hours = np.arange(h)
    first_known: list[int] | None = None
    with _seeded_global_rngs(seed):
        net = official_kits_class()(np.asarray(adj)[np.ix_(train_nodes, train_nodes)], 1, cfg.d_hidden,
                                    _model_args(cfg))
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.eta_min)
        best_state = copy.deepcopy(net.state_dict())
        since_best = 0
        for epoch in range(cfg.epochs):
            t_ep = time.perf_counter()
            net.train()
            lr = float(optimizer.param_groups[0]["lr"])
            loss_sum, virtual_sum = 0.0, 0
            for _ in range(steps):
                tidx = rng.integers(0, seg_len - h + 1, size=cfg.batch)[:, None] + hours[None, :]
                xb, mb, tb, known, n_virtual = virtual_batch(x_tr[tidx], seg_ok[tidx], t_tr[tidx], n_total,
                                                             float(rng.random()), pad_target)
                stale = first_known is not None and known != first_known
                if first_known is None:
                    first_known = known
                info.stale_neighbour_batches += int(stale)
                optimizer.zero_grad()
                try:
                    imputation, imputation_cyc, target_cyc = net(xb, mb, known, n_virtual, True)
                except (KeyError, IndexError) as err:
                    if stale:
                        raise RuntimeError(
                            f"KITS forward pass failed on the one-hop neighbour cache of kits.py:94-103, built on the "
                            f"first step's {len(first_known or [])} known nodes and reused for this step's {len(known)} "
                            "(a training sensor without a valid reading in a whole batch changes the known set)"
                        ) from err
                    raise
                loss = _masked_mae(imputation, tb, mb) + NCR_WEIGHT * _masked_mae(
                    imputation_cyc, target_cyc, torch.ones_like(imputation_cyc, dtype=torch.bool))
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
                optimizer.step()
                loss_sum += float(loss.item())
                virtual_sum += n_virtual
            t_val = time.perf_counter()
            val_mae = _val_mae(net, adj_v, x_val, m_val, gpos_v, y_val, ok_val, bias, scale, cfg.chunk)
            scheduler.step()
            now = time.perf_counter()
            info.curve.append({"epoch": epoch, "lr": lr, "train_loss": loss_sum / steps,
                               "virtual_mean": virtual_sum / steps, "val_mae": val_mae,
                               "val_seconds": now - t_val, "seconds": now - t_ep})
            info.epochs_run = epoch + 1
            logger.debug("epoch %d loss %.6g val MAE %.4f %.1f s", epoch, loss_sum / steps, val_mae, now - t_ep)
            if not math.isfinite(val_mae):
                info.stop_reason = "non-finite"
                break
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
    net.eval()
    info.seconds = time.perf_counter() - t_start
    logger.info("KITS trained: %d epochs x %d steps, best epoch %d, val MAE %.4f, %d stale-cache steps, %.1f s",
                info.epochs_run, steps, info.best_epoch, info.best_val_mae, info.stale_neighbour_batches,
                info.seconds)
    return FittedKITS(net=net, adj=np.asarray(adj), bias=bias, scale=scale, cfg=cfg, obs=obs, val_nodes=val_nodes,
                      train_nodes=train_nodes, n_total=int(n_total), info=info)


# ----------------------------------------------------------------------------- inference


@torch.no_grad()
def predict_groups(
    model: FittedKITS,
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
        graph_nodes: Nodes of the graph (deployment: O and T), distinct; model.adj becomes W on them, in this order.
        contexts: Per group, the graph nodes whose readings are input where valid (mask 1); all others input 0, mask 0.
        targets: Per group, the graph nodes to return.
        blocks: Starts of h-step blocks: one 1-D array for all groups, or one per group.
        chunk: Windows per forward pass (default cfg.chunk); does not change the predictions.

    Returns:
        Per group, (n_blocks, h, n_targets) float64 predictions in the original units.

    Raises:
        ValueError: If a context or target is not a graph node, the group counts differ or a block leaves the data.
    """
    h = model.cfg.h
    size = chunk or model.cfg.chunk
    if size < 1:
        raise ValueError("chunk must be >= 1")
    nodes = _as_nodes(graph_nodes, "graph_nodes", sort=False)
    pos = np.full(model.adj.shape[0], -1, dtype=np.int64)
    pos[nodes] = np.arange(nodes.size)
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
    eps = official_epsilon()
    outs = [np.empty((j[3].size, h, j[2].size), dtype=np.float64) for j in jobs]
    pieces = [(g, lo, min(lo + size, j[3].size)) for g, j in enumerate(jobs) for lo in range(0, j[3].size, size)]
    batch: list[tuple[int, int, int]] = []
    n_win = 0
    with _on_graph(model.net, model.adj[np.ix_(nodes, nodes)]):
        for piece in [*pieces, None]:
            if piece is not None and n_win + piece[2] - piece[1] <= size:
                batch.append(piece)
                n_win += piece[2] - piece[1]
                continue
            if batch:
                x = np.zeros((n_win, h, nodes.size), dtype=np.float32)
                m = np.zeros((n_win, h, nodes.size), dtype=bool)
                off = 0
                for g, lo, hi in batch:
                    ctx, cpos, _, blk = jobs[g]
                    tidx = block_times(blk[lo:hi], h)[:, :, None]
                    ok = np.asarray(valid[tidx, ctx[None, None, :]], dtype=bool)
                    v = np.asarray(values[tidx, ctx[None, None, :]], dtype=np.float64)
                    x[off:off + hi - lo, :, cpos] = np.where(ok, (v - model.bias) / model.scale, 0.0)
                    m[off:off + hi - lo, :, cpos] = ok
                    off += hi - lo
                y = _forward(model.net, x, m)
                off = 0
                for g, lo, hi in batch:
                    scaled = y[off:off + hi - lo][:, :, jobs[g][2]].astype(np.float64)
                    outs[g][lo:hi] = scaled * (model.scale + eps) + model.bias
                    off += hi - lo
            batch, n_win = ([piece], piece[2] - piece[1]) if piece is not None else ([], 0)
    return outs


def predict(
    model: FittedKITS,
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
    """Train on one deployment for a few epochs, predict T on test blocks, time a pool of masks, estimate the cost.

    Args:
        args: Parsed command line (see main).

    Returns:
        The summary written to smoke.json (with "train_error" and no timings if the official assert fired).

    Raises:
        ValueError: If the evaluation window has no eligible block.
    """
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    import e7_common as ec
    from uk_gate1 import TRAIN_FRAC

    torch.set_num_threads(args.threads)
    name, scheme, i = args.dataset, args.scheme, args.deployment
    ds = ec.load(args.data_dir, name)
    unobs, obs, frac, _ = ec.deployment(ds, scheme, i)
    n_t = ds.values.shape[0]
    adj, ginfo = dataset_adjacency(args.data_dir, name, ds.dist if name in AQI_DATASETS else None, road=args.road)
    cfg = dataclasses.replace(official_config(name), epochs=args.epochs)
    val = split_validation(obs, cfg.val_node_frac, stable_seed("e5-kits-val", name, scheme, i))
    split = int(np.floor(TRAIN_FRAC[name] * n_t))
    n_total = int(obs.size + unobs.size)
    threads = torch.get_num_threads()
    summary: dict[str, object] = {
        "dataset": name, "scheme": scheme, "deployment": i, "frac_target": frac,
        "n_obs": int(obs.size), "n_targets": int(unobs.size), "n_val_nodes": int(val.size),
        "val_nodes": val.tolist(), "n_total": n_total,
        "virtual_fail_prob": virtual_failure_probability(int(obs.size - val.size), n_total),
        "graph": ginfo, "config": dataclasses.asdict(cfg), "threads": threads,
        "kits_commit": KITS_COMMIT, "official_files": verify_official_files(),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                "machine": platform.machine(), "einops": "installed" if _einops_importable() else "stand-in"},
    }
    try:
        fitted = train_kits(ds.values, ds.valid, obs, (0, split), val, adj, cfg,
                            stable_seed("e5-kits-train", name, scheme, i), n_total=n_total, val_extra_nodes=unobs)
    except VirtualNodeError as err:
        logger.error("training stopped: %s", err)
        summary["train_error"] = str(err)
        return summary
    for row in fitted.info.curve:
        logger.info("epoch %d: %.2f s (validation %.2f s), lr %.3g, train loss %.5g, val MAE %.3f, %.1f virtual",
                    row["epoch"], row["seconds"], row["val_seconds"], row["lr"], row["train_loss"], row["val_mae"],
                    row["virtual_mean"])

    graph = np.union1d(obs, unobs)
    blocks = _eval_blocks(ds.valid, obs, split, cfg.h, args.n_blocks,
                          stable_seed("e5-kits-smoke-blocks", name, scheme, i))
    if blocks.size == 0:
        raise ValueError("no eligible evaluation block")
    t0 = time.perf_counter()
    pred_t = predict(fitted, ds.values, ds.valid, graph, obs, unobs, blocks)
    sec_t = time.perf_counter() - t0
    ts = block_times(blocks, cfg.h).ravel()
    y, ok = ds.values[ts][:, unobs], ds.valid[ts][:, unobs]
    mae_t = float(np.abs(pred_t.reshape(ts.size, unobs.size) - y)[ok].mean())

    mrng = np.random.default_rng(stable_seed("e5-kits-smoke-masks", name, scheme, i))
    m_size = max(1, round(args.mask_frac * obs.size))
    masks = [np.sort(mrng.choice(obs, size=m_size, replace=False)) for _ in range(args.n_masks)]
    contexts = [np.setdiff1d(obs, m, assume_unique=True) for m in masks]
    t0 = time.perf_counter()
    predict_groups(fitted, ds.values, ds.valid, graph, contexts, masks, blocks)
    sec_pool = time.perf_counter() - t0

    ep = [row["seconds"] for row in fitted.info.curve]
    sec_epoch = float(np.mean(ep[1:])) if len(ep) > 1 else float(ep[0])
    sec_block_t = sec_t / blocks.size
    sec_window = sec_pool / max(1, args.n_masks * blocks.size)
    infer_s = sec_window * (N_GAMMA_MASKS * N_CAL_BLOCKS + N_CAL_BLOCKS) + sec_block_t * N_TEST_BLOCKS
    estimate: dict[str, object] = {}
    for epochs in (150, 300):
        train_s = epochs * sec_epoch
        wall_h = (train_s + infer_s) / 3600.0
        estimate[f"{epochs}_epochs"] = {"train_s": train_s, "inference_s": infer_s, "wall_hours": wall_h,
                                        "core_hours": wall_h * threads}
    estimate["assumes"] = (f"epochs at the mean epoch time (epochs 2.. of this run, validation included); "
                           f"{N_GAMMA_MASKS} Gamma masks x {N_CAL_BLOCKS} calibration blocks and {N_CAL_BLOCKS} SCP-a "
                           f"windows at the batched pool time per window; T on {N_TEST_BLOCKS} test blocks at the "
                           f"single-group time per block; {threads} threads; core hours = wall hours x threads")
    summary.update({
        "param_count": int(sum(p.numel() for p in fitted.net.parameters())),
        "train": {k: v for k, v in dataclasses.asdict(fitted.info).items() if k != "val_starts"},
        "n_val_blocks": len(fitted.info.val_starts),
        "sec_per_epoch": sec_epoch, "sec_per_epoch_all": ep,
        "n_test_blocks": int(blocks.size), "predict_T_s": sec_t, "sec_per_block_T": sec_block_t,
        "test_pairs_valid": int(ok.sum()), "mae_T": mae_t,
        "pool": {"n_masks": args.n_masks, "mask_size": m_size, "seconds": sec_pool, "sec_per_window": sec_window},
        "estimate_per_deployment": estimate,
    })
    return summary


def main() -> None:
    """Command line of the smoke run.

    Raises:
        SystemExit: On bad arguments.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset", default="aqi36", choices=sorted(OFFICIAL_NAMES))
    ap.add_argument("--scheme", default="random", choices=("random", "cluster", "isolated"))
    ap.add_argument("--deployment", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1, help="torch.set_num_threads (official train.py:117 uses 1)")
    ap.add_argument("--n-blocks", type=int, default=50)
    ap.add_argument("--n-masks", type=int, default=20)
    ap.add_argument("--mask-frac", type=float, default=0.2)
    ap.add_argument("--road", default="listed", choices=("listed", "closure"))
    args = ap.parse_args()
    if args.threads < 1 or args.epochs < 1 or args.n_blocks < 1 or args.n_masks < 1:
        ap.error("--threads, --epochs, --n-blocks and --n-masks must be >= 1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(args.out_dir / "smoke.log"), logging.StreamHandler()])
    summary = smoke(args)
    (args.out_dir / "smoke.json").write_text(json.dumps(summary, indent=2))
    logger.info("summary: %s", json.dumps({k: summary.get(k) for k in (
        "virtual_fail_prob", "param_count", "sec_per_epoch", "sec_per_block_T", "mae_T", "estimate_per_deployment",
        "train_error")}))


if __name__ == "__main__":
    main()
