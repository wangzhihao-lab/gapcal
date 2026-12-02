"""E30: KITS as the base of GapCal on the AURN 2024 whole-region deployments (plan/E28_E30_design.md section 3).

Post hoc (added after the confirmation; the paper marks it so). Thin driver that changes no existing file. Per
deployment of splits/e17_conf_aurn2024_fam (dataset aurn_pm25, scheme cluster, deployments 1000-1011), everything of
the IGNNK path of E22 (code/e22_deep_conf.py -> code/e17_deep.py -> code/e13_deep.py) is reused with the backbone
replaced by the official KITS (code/e5_kits.py: the model files of external/KITS at commit 957e201, sha256 checked;
einops stand-in; uint8 masks):

1. geometry and times: e13_deep.prepare_geometry and e13_deep.block_scheme (E5's 24-step blocks, 42 calibration and
   84 test blocks, whole-block halves H_fit / H_cal), unchanged and backbone-free, so the blocks are those of E22;
2. training once on O (train): e5_kits.train_kits on the readings of O inside [0, uk_e5_simple.eval_split), V = 10%
   of O (e5_kits.split_validation, seed stable_seed("e30-kits-val", dataset, scheme, deploy)), training seed
   stable_seed("e30-kits", dataset, scheme, deploy), val_extra_nodes = T (only its place in W), N of the virtual
   ratio by --n-total-rule (default o_plus_t: N = |O| + |T|, as code/e5_run.py), the official configuration
   (e5_kits.official_config("aqi437") = config/kits/aqi.yaml, identical to the other three yaml: 300 epochs, patience
   50, 5120 windows of 24 steps per epoch in batches of 32, lr 2e-4 cosine to 1e-4, clip 1.0, d_hidden 64); no
   tuning on the confirmation data. --epochs and --samples-per-epoch override it for dry runs only (recorded; the
   check subcommand and code/e30_report.py refuse them for the real run);
3. the four base inputs (S_Gamma, S_LOO, abs_err, keep): e13_deep.ignnk_scores unchanged, with the module attribute
   e13_deep.ei replaced during the call by a namespace whose predict_groups is e5_kits.predict_groups (the same
   positional signature; mask_scores and target_errors use nothing else of e5_ignnk);
4. calibration: e13_deep.context_inputs and e13_deep.calibrate (six rows) and e17_deep.e17_widths with --fold-by mask
   (eight rows; gam_t_global_f01 = GapCal), base name "kits" (the last part of every GBM seed), so targets.csv carries
   the fourteen variants of runs/e22_deep in the same columns; plus three rows from the same inputs (NEW_VARIANTS),
   with the expressions of code/e17_dev.py:371-376 and code/e18_family.py:359-385 on the raw-score scale that
   e17_widths fitted (e12_ours.fit_scale, recorded while e17_widths runs; checked to reproduce its GapCal row):
   gam_t_global_f01_gw (GapCal-RW: e17_dev.mask_weighted_q of s / h_u, times h_t), hcp_jk (HCP-R: mask_weighted_q of
   the raw scores, constant), fam_pac_t (GapCal-R: e18_family.pac_threshold of the per-mask needed multipliers of
   s / h_u, times h_t; column m = K).
Methods of the design: GapCal, GapCal-RW, GapCal-R, Split CP (loo_global_sc), Split CP (scaled) (loo_t_sc, the row
called "Split CP, learned scale" in the IGNNK table, code/e22_report.py), HCP-R (METHODS).

Graph (design 3, fixed before the run): KITS's kernel for air quality, W = exp(-(d / theta)^2) with d the
great-circle distance in km (uk_core.haversine_matrix of <data-dir>/clean/<dataset>.npz), theta = the standard
deviation of the whole distance matrix of all stations of the data set (np.std, diagonal included: the official
air_quality.py:88 takes np.std(dist[:36, :36]) of AQI-36, i.e. its whole matrix; e5_kits.kernel_sigma), weights
below 0.1 set to 0, diagonal 0 (e5_kits.kernel_adjacency; utils.py:198-205, air_quality.py:89-91, train.py:178).
theta and the edge counts go to config.json (kits.graph) and deploy.csv (theta_km).

Virtual nodes (--virtual-rule). KITS's increment training stops with `assert sub_entry_num > 0`
(gcn_cyc_virtual_filler.py:79) when |O \\ V| / N + 0.2 u > n / (n + 1). With N = |O| + |T| on the AURN regions
(|T| = 3-13 of 106) this happens with probability 2-44% per training step (e5_kits.virtual_failure_probability; 160
steps per epoch). "official" (default) keeps the formula: e5_kits.VirtualNodeError -> failures.csv with the reason
kits_virtual_nodes, as code/e5_run.py. "min1" is not the official formula: where the official count is <= 0 one
virtual node is added instead (e5_kits.virtual_node_count wrapped in this process; the number of such steps goes to
deploy.csv). Which rule (and which N) the real run uses is the authors' decision; both are recorded.
E30 uses --virtual-rule official --n-total-rule alpha50 (design 3, rule C).

Neighbour cache (always on; design 3, "neighbour cache"). kits.py:94-103 caches the one-hop neighbours of the known set on
the first training step and reuses them; on AURN a training sensor can lack a reading in a whole batch, the known set
changes (e.g. 88 -> 89) and the forward pass fails (e5_kits raises RuntimeError). neighbour_cache adds a forward
pre-hook to the module: before every training forward pass whose known set differs from the one the cache was built
on, model.obs_neighbors is set to None and kits.py rebuilds it from the current known set. With a constant known set
it does nothing (bit-identical to the official code). Rebuilds go to deploy.csv (neighbour_cache_rebuilds, _steps,
_rebuild_epochs, known_min, known_max), config.json (e30.kits.neighbour_cache.per_deployment) and one DEBUG line per
epoch; the cache-check subcommand is the unit check (synthetic network).

Device (--device): cpu (default; e5_kits unchanged, one torch thread) or cuda. With cuda four functions of e5_kits are
replaced in this process only (official_kits_class: the module is built on the CPU under the seeded generators, so
the initial weights are those of the CPU path, then moved; virtual_batch: tensors moved; _on_graph: model.adj on the
device; _forward: inputs moved, outputs back); kits.py's own torch.rand / eye stay on the CPU generator and are moved
by kits.py. CUDA settings for reproducibility: CUBLAS_WORKSPACE_CONFIG=:4096:8, cudnn deterministic, no benchmark,
torch.use_deterministic_algorithms(True, warn_only=True) (warnings go to the log), full fp32 (no TF32: the official
V100 computes fp32). mps: local device-placement check only (no determinism settings), not for results.

Outputs (in --out-dir, as e17_deep: written after every deployment, deploy.csv last; --resume keeps the deployments
of deploy.csv): targets.csv (e11_dev.TARGET_COLUMNS, base "kits", OUTPUT_VARIANTS), deploy.csv (sizes, training
record of KITS, seconds per stage, the e13 and e17 records, the three new thresholds, theta, rules, device),
failures.csv, config.json. Subcommands: check (an output directory against what a job must contain), compare (two
output directories as text, timing columns excluded), push-list (every file the cloud run needs, with sizes and
sha256; exit 1 if one is missing), jobs (the cloud job list cloud_status/jobs_e30_kits.txt).

Run (from the project root; one deployment, dry run on the CPU):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e30_kits_conf.py run --splits-dir splits/e17_conf_aurn2024_fam \
    --data-dir data_e17/aurn2024 --out-dir runs/_e30_dryrun_$STAMP/a --log-file runs/_e30_dryrun_$STAMP/a/run.log \
    --deploy-start 1000 --deploy-end 1001 --epochs 2 --samples-per-epoch 64 --virtual-rule min1
Cloud: cloud/RUNBOOK_e30.md.

"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import platform
import shlex
import sys
import time
import types
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_info, threadpool_limits
from torch import nn

_CODE_DIR = Path(__file__).resolve().parent
ROOT = _CODE_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e5_kits as ek
import e7_common as ec
import e7_ours as eo
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e12_splits as es
import e13_deep as e13
import e17_deep as e17d
import e17_dev as e17
import e18_family as e18
import uk_e5_simple as simple
from uk_core import haversine_matrix
from uk_gate1 import Dataset, stable_seed

__all__ = ["BASE", "CACHE_RULE", "DATASET", "GRAPH_RULE", "METHODS", "NEW_VARIANTS", "OUTPUT_VARIANTS",
           "CacheRecord", "KitsBackbone", "cache_check", "check_dir", "compare_dirs", "extra_rows", "job_lines",
           "kits_graph", "main", "make_backbone", "n_total_of", "neighbour_cache", "on_device", "push_files",
           "run_deployment", "virtual_rule"]

logger = logging.getLogger(__name__)

BASE = "kits"
DATASET = "aurn_pm25"
SCHEME = "cluster"
FOLD_BY = "mask"
ALPHA = e11.ALPHA
DEPLOY_START, DEPLOY_END = 1000, 1012  # splits/e17_conf_aurn2024_fam/meta.json (12 kept regions)
SPLITS_DIR = "splits/e17_conf_aurn2024_fam"
DATA_DIR = "data_e17/aurn2024"
RUNS_DIR = "runs/e30_kits/aurn2024"
RECHECK_DIR = "runs/_e30_recheck/aurn2024"
RECHECK_DEPLOY = 1000  # the recomputed sample, chosen before the run (coding-style, Reproducibility)
JOBS_FILE = "cloud_status/jobs_e30_kits.txt"
OFFICIAL_CONFIG_OF = "aqi437"  # e5_kits.official_config -> config/kits/aqi.yaml (the four yaml are identical)
GRAPH_THRESHOLD = 0.1
GRAPH_RULE = ("W_ij = exp(-(d_ij / theta)^2), d_ij the great-circle distance in km (uk_core.haversine_matrix), theta "
              "= std of the whole distance matrix of all stations of the data set (diagonal included), weights below "
              "0.1 set to 0, diagonal 0: KITS's kernel for air quality")
GRAPH_SOURCE = ("external/KITS/lib/datasets/air_quality.py:87-91 (theta = np.std(dist[:36, :36]), the whole AQI-36 "
                "matrix; thresholded_gaussian_kernel; diagonal 0), lib/utils/utils.py:198-205, train.py:178; "
                "e5_kits.kernel_sigma, e5_kits.kernel_adjacency")
NEW_VARIANTS: tuple[str, ...] = ("gam_t_global_f01_gw", "hcp_jk", "fam_pac_t")
OUTPUT_VARIANTS: tuple[str, ...] = (*e17d.OUTPUT_VARIANTS, *NEW_VARIANTS)
METHODS: dict[str, str] = {"GapCal": "gam_t_global_f01", "GapCal-RW": "gam_t_global_f01_gw",
                           "GapCal-R": "fam_pac_t", "Split CP": "loo_global_sc", "Split CP (scaled)": "loo_t_sc",
                           "HCP-R": "hcp_jk"}
VIRTUAL_RULES = ("official", "min1")
N_TOTAL_RULES = ("o_plus_t", "alpha50")
DEVICES = ("cpu", "cuda", "mps")
REASON_VIRTUAL = "kits_virtual_nodes"
SEED_VAL, SEED_TRAIN = "e30-kits-val", "e30-kits"
CODE_FILES = ("e30_kits_conf.py", "e5_kits.py", "e18_family.py", *e17d.CODE_FILES)
TARGET_KEY = ["dataset", "scheme", "deploy", "sensor", "base", "variant"]
DEPLOY_KEY = ["dataset", "scheme", "deploy"]
NOT_COMPARED = ("sec_", "load1", "peak_rss_mb", "train_seconds", "sec_per_")
NAN = float("nan")


# ----------------------------------------------------------------------------- graph, configuration, rules


def _sha256(path: Path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kits_graph(data_dir: Path | str, name: str = DATASET, threshold: float = GRAPH_THRESHOLD
               ) -> tuple[np.ndarray, dict[str, object]]:
    """Data-set-level W of KITS for an air-quality network (GRAPH_RULE).

    Args:
        data_dir: Data directory with clean/<name>.npz (lat, lon in degrees).
        name: Dataset name.
        threshold: Weights below it are set to 0.

    Returns:
        (W, description: rule, source, theta in km, threshold, nodes, directed edges, off-diagonal share of edges,
        mean degree, sha256 of the data file and of this driver).
    """
    path = Path(data_dir) / "clean" / f"{name}.npz"
    with np.load(path, allow_pickle=False) as z:
        dist = haversine_matrix(z["lat"], z["lon"])
    theta = ek.kernel_sigma(dist)
    adj = ek.kernel_adjacency(dist, theta, threshold)
    off = ~np.eye(adj.shape[0], dtype=bool)
    return adj, {"rule": GRAPH_RULE, "source": GRAPH_SOURCE, "theta_km": float(theta), "threshold": float(threshold),
                 "self_loops": False, "n_nodes": int(adj.shape[0]), "edges": int((adj > 0).sum()),
                 "edge_share_off_diagonal": float((adj[off] > 0).mean()),
                 "mean_degree": float((adj > 0).sum(axis=1).mean()), "data_file": str(path),
                 "data_sha256": _sha256(path), "driver": "code/e30_kits_conf.py",
                 "driver_sha256": _sha256(Path(__file__).resolve())}


def n_total_of(rule: str, n_obs: int, n_unobs: int, n_val: int) -> int:
    """N of KITS's virtual-node ratio.

    Args:
        rule: "o_plus_t" (|O| + |T|, code/e5_run.py) or "alpha50" (2 |O \\ V|: the training ratio |O \\ V| / N is the
            paper's missing ratio alpha = 50%; not the E5 rule).
        n_obs: |O|.
        n_unobs: |T|.
        n_val: |V|.

    Returns:
        N (>= |O|).

    Raises:
        ValueError: For an unknown rule or N < |O|.
    """
    if rule == "o_plus_t":
        n = n_obs + n_unobs
    elif rule == "alpha50":
        n = 2 * (n_obs - n_val)
    else:
        raise ValueError(f"unknown n_total rule {rule!r}")
    if n < n_obs:
        raise ValueError(f"N = {n} < |O| = {n_obs} under rule {rule}")
    return int(n)


@dataclass(frozen=True)
class KitsBackbone:
    """KITS's configuration, W and the run's rules (one per process).

    Attributes:
        cfg: Official configuration (epochs / samples per epoch possibly overridden).
        adj: (n, n) data-set-level W (diagonal 0).
        graph_info: kits_graph's description.
        virtual_rule: "official" or "min1".
        n_total_rule: "o_plus_t" or "alpha50".
        device: Torch device of the model.
    """

    cfg: ek.KITSConfig
    adj: np.ndarray
    graph_info: dict[str, object]
    virtual_rule: str
    n_total_rule: str
    device: torch.device


def make_backbone(data_dir: Path, epochs: int | None, samples_per_epoch: int | None, virtual: str, n_total: str,
                  device: torch.device) -> KitsBackbone:
    """The official KITS configuration with the overrides, W and the rules.

    Raises:
        ValueError: If a rule is unknown or the window is not the block length.
    """
    if virtual not in VIRTUAL_RULES or n_total not in N_TOTAL_RULES:
        raise ValueError(f"unknown rule {virtual!r} / {n_total!r}")
    cfg = ek.official_config(OFFICIAL_CONFIG_OF)
    if epochs is not None:
        cfg = dataclasses.replace(cfg, epochs=int(epochs))
    if samples_per_epoch is not None:
        cfg = dataclasses.replace(cfg, samples_per_epoch=int(samples_per_epoch))
    if cfg.h != simple.BLOCK_H:
        raise ValueError(f"KITS window {cfg.h} differs from the block length {simple.BLOCK_H}")
    adj, info = kits_graph(data_dir)
    return KitsBackbone(cfg=cfg, adj=adj, graph_info=info, virtual_rule=virtual, n_total_rule=n_total, device=device)


# ----------------------------------------------------------------------------- process-local replacements


@contextlib.contextmanager
def virtual_rule(rule: str, counter: list[int]) -> Iterator[None]:
    """For rule "min1": e5_kits.virtual_node_count returns 1 where the official formula stops; counter[0] counts it.

    Args:
        rule: "official" (nothing replaced) or "min1".
        counter: One-element list, incremented per replaced step.

    Yields:
        None; the original function is restored on exit.
    """
    if rule == "official":
        yield
        return
    orig: Callable[[int, int, float], int] = ek.virtual_node_count

    def count(n_known: int, n_total: int, u: float) -> int:
        try:
            return orig(n_known, n_total, u)
        except ek.VirtualNodeError:
            counter[0] += 1
            return 1

    ek.virtual_node_count = count
    try:
        yield
    finally:
        ek.virtual_node_count = orig


@contextlib.contextmanager
def on_device(device: torch.device) -> Iterator[None]:
    """Run e5_kits's training and inference on device (nothing replaced for the CPU).

    Args:
        device: Torch device.

    Yields:
        None; the four originals are restored on exit.
    """
    if device.type == "cpu":
        yield
        return
    orig_cls, orig_vb, orig_graph, orig_fwd = ek.official_kits_class, ek.virtual_batch, ek._on_graph, ek._forward

    def kits_class() -> Callable[..., nn.Module]:
        cls = orig_cls()

        def make(*args: Any, **kwargs: Any) -> nn.Module:
            return cls(*args, **kwargs).to(device)  # weights drawn on the CPU (seeded), then moved

        return make

    def virtual_batch(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], int]:
        x, m, t, known, n_virtual = orig_vb(*args, **kwargs)
        return x.to(device), m.to(device), t.to(device), known, n_virtual

    @contextlib.contextmanager
    def on_graph(net: nn.Module, adj: np.ndarray) -> Iterator[None]:
        saved, was_training = net.adj, net.training
        net.adj = torch.from_numpy(np.ascontiguousarray(adj, dtype=np.float32)).to(device)
        net.eval()
        try:
            yield
        finally:
            net.adj = saved
            net.train(was_training)

    def forward(net: nn.Module, x: np.ndarray, m: np.ndarray) -> np.ndarray:
        out = net(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)[..., None]).to(device),
                  torch.from_numpy(np.ascontiguousarray(m, dtype=np.uint8)[..., None]).to(device))
        return out[..., 0].cpu().numpy()

    ek.official_kits_class, ek.virtual_batch, ek._on_graph, ek._forward = kits_class, virtual_batch, on_graph, forward
    try:
        yield
    finally:
        ek.official_kits_class, ek.virtual_batch, ek._on_graph, ek._forward = orig_cls, orig_vb, orig_graph, orig_fwd


@dataclass
class CacheRecord:
    """What the neighbour-cache wrapper did during one training (neighbour_cache).

    Attributes:
        rebuilds: Training forward passes before which model.obs_neighbors was set to None because the known set
            differed from the one the cache was built on.
        steps: Training forward passes seen (training mode, reset=True).
        known_min: Smallest known set seen (-1 before any step).
        known_max: Largest known set seen (-1 before any step).
        per_epoch: Rebuilds in each epoch (closed by e5_kits._val_mae, called once at the end of every epoch).
    """

    rebuilds: int = 0
    steps: int = 0
    known_min: int = -1
    known_max: int = -1
    per_epoch: list[int] = dataclasses.field(default_factory=list)


CACHE_RULE = ("kits.py:94-103 caches the one-hop neighbours of the known set on the first training step and reuses "
              "them; before every training forward pass whose known set differs from the one the cache was built on, "
              "model.obs_neighbors is set to None so that kits.py rebuilds it from the current known set (a forward "
              "pre-hook; official files and code/e5_kits.py unchanged). With a constant known set nothing is done and "
              "the run is bit-identical to the official code (cache-check subcommand). plan/E28_E30_design.md 3")


def _hook_arg(args: tuple[Any, ...], kwargs: dict[str, Any], pos: int, name: str, default: Any) -> Any:
    """Argument `name` of kits.py's forward(x, mask, known_set, sub_entry_num, reset), positional or keyword."""
    if name in kwargs:
        return kwargs[name]
    return args[pos] if len(args) > pos else default


@contextlib.contextmanager
def neighbour_cache(record: CacheRecord) -> Iterator[None]:
    """Rebuild KITS's one-hop neighbour cache whenever the training known set changes (CACHE_RULE).

    e5_kits.official_kits_class is wrapped so that every module it builds gets a forward pre-hook; the hook only
    reads the arguments and, where the known set differs from the cached one, sets model.obs_neighbors to None.
    e5_kits._val_mae is wrapped to close the epoch's count (one DEBUG line per epoch). Both are restored, and the
    hooks removed, on exit.

    Args:
        record: Filled in place.

    Yields:
        None.
    """
    orig_cls, orig_val = ek.official_kits_class, ek._val_mae
    handles: list[Any] = []
    epoch_start = [0]

    def kits_class() -> Callable[..., nn.Module]:
        cls = orig_cls()

        def make(*args: Any, **kwargs: Any) -> nn.Module:
            net = cls(*args, **kwargs)
            built_on: list[list[int] | None] = [None]

            def hook(module: nn.Module, f_args: tuple[Any, ...], f_kwargs: dict[str, Any]) -> None:
                if not (module.training and _hook_arg(f_args, f_kwargs, 4, "reset", False)):
                    return
                known = [int(k) for k in _hook_arg(f_args, f_kwargs, 2, "known_set", [])]
                record.steps += 1
                record.known_min = len(known) if record.known_min < 0 else min(record.known_min, len(known))
                record.known_max = max(record.known_max, len(known))
                if module.obs_neighbors is None:  # kits.py builds it in this pass, on this known set
                    built_on[0] = known
                elif known != built_on[0]:
                    module.obs_neighbors = None
                    built_on[0] = known
                    record.rebuilds += 1

            handles.append(net.register_forward_pre_hook(hook, with_kwargs=True))
            return net

        return make

    def val_mae(*args: Any, **kwargs: Any) -> float:
        out = orig_val(*args, **kwargs)
        record.per_epoch.append(record.rebuilds - epoch_start[0])
        epoch_start[0] = record.rebuilds
        logger.debug("neighbour cache: epoch %d rebuilt %d times (%d in total, %d steps, known set %d-%d)",
                     len(record.per_epoch) - 1, record.per_epoch[-1], record.rebuilds, record.steps, record.known_min,
                     record.known_max)
        return out

    ek.official_kits_class, ek._val_mae = kits_class, val_mae
    try:
        yield
    finally:
        ek.official_kits_class, ek._val_mae = orig_cls, orig_val
        for h in handles:
            h.remove()


@contextlib.contextmanager
def kits_in_e13() -> Iterator[None]:
    """e13_deep's forward passes (mask_scores, target_errors) through e5_kits.predict_groups."""
    orig = e13.ei
    e13.ei = types.SimpleNamespace(predict_groups=ek.predict_groups)  # type: ignore[assignment]
    try:
        yield
    finally:
        e13.ei = orig


@contextlib.contextmanager
def recording_fit_scale(store: list[Any]) -> Iterator[None]:
    """Keep every result of e12_ours.fit_scale (e17_widths calls it once) while the block runs."""
    orig = e12o.fit_scale

    def rec(*args: Any, **kwargs: Any) -> Any:
        out = orig(*args, **kwargs)
        store.append(out)
        return out

    e12o.fit_scale = rec
    try:
        yield
    finally:
        e12o.fit_scale = orig


def device_setup(device: torch.device) -> dict[str, object]:
    """Threads and, for CUDA, the reproducibility settings; returns what was set (config.json).

    Raises:
        SystemExit: If the device is not available.
    """
    e13._thread_setup()
    rec: dict[str, object] = {"device": str(device), "torch": torch.__version__,
                              "torch_threads": torch.get_num_threads()}
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda: torch.cuda.is_available() is False")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        fp32: dict[str, str] = {}
        for label, holder, legacy in (("matmul", torch.backends.cuda.matmul, "allow_tf32"),
                                      ("cudnn_conv", getattr(torch.backends.cudnn, "conv", None), None)):
            try:
                if holder is not None and hasattr(holder, "fp32_precision"):
                    holder.fp32_precision = "ieee"
                    fp32[label] = str(holder.fp32_precision)
                elif legacy is not None:
                    setattr(holder, legacy, False)
                    fp32[label] = f"{legacy}={getattr(holder, legacy)}"
                else:
                    torch.backends.cudnn.allow_tf32 = False
                    fp32[label] = f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}"
            except (AttributeError, RuntimeError, TypeError) as exc:
                fp32[label] = f"not set: {exc!r}"
                logger.warning("fp32 setting %s not applied: %r", label, exc)
        idx = device.index if device.index is not None else torch.cuda.current_device()
        rec.update({"cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(idx),
                    "capability": ".".join(map(str, torch.cuda.get_device_capability(idx))),
                    "cudnn": torch.backends.cudnn.version(), "cudnn_deterministic": torch.backends.cudnn.deterministic,
                    "cudnn_benchmark": torch.backends.cudnn.benchmark,
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                    "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "fp32": fp32,
                    "driver_note": "nvidia-smi output is in the RUNBOOK log, not here"})
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            raise SystemExit("--device mps: not available")
        rec["note"] = "mps: device-placement check only, not for results"
    return rec


# ----------------------------------------------------------------------------- one deployment

STAGES = ("geometry", "train", "gamma_fwd", "loo_fwd", "target_fwd", "features", "difficulty", "gbm", "gbm_loo",
          "variants", "e17", "extra", "total")


def train(ds: Dataset, geo: e13.Geometry, bb: KitsBackbone, counter: list[int], cache: CacheRecord
          ) -> ek.FittedKITS:
    """Train KITS once on O (module docstring, item 2), with the neighbour cache rebuilt where the known set changes.

    Args:
        ds: Dataset.
        geo: Geometry (O, T, key).
        bb: Backbone and rules.
        counter: One-element list counting the steps where rule min1 replaced the official count.
        cache: Filled with the neighbour-cache rebuilds (neighbour_cache).

    Returns:
        The fitted KITS (best epoch on V).

    Raises:
        e5_kits.VirtualNodeError: Where the official assert fires (rule official).
    """
    name, scheme, i = geo.key
    val = ek.split_validation(geo.obs, bb.cfg.val_node_frac, stable_seed(SEED_VAL, name, scheme, i))
    n_total = n_total_of(bb.n_total_rule, int(geo.obs.size), int(geo.unobs.size), int(val.size))
    with virtual_rule(bb.virtual_rule, counter), on_device(bb.device), neighbour_cache(cache):
        return ek.train_kits(ds.values, ds.valid, geo.obs, (0, simple.eval_split(ds)), val, bb.adj, bb.cfg,
                             stable_seed(SEED_TRAIN, name, scheme, i), n_total=n_total, val_extra_nodes=geo.unobs)


def extra_rows(geo: e13.Geometry, times: e13.TimeScheme, scores: e13.BaseScores, raw: Any, w_f01: np.ndarray,
               base: str = BASE) -> tuple[pd.DataFrame, dict[str, object]]:
    """GapCal-RW, HCP-R and GapCal-R of one deployment (module docstring, item 4).

    Args:
        geo: Geometry (masks, unit order).
        times: Time scheme (H_cal).
        scores: The four base inputs.
        raw: The ScaleFit e17_widths fitted (raw scores, folds by mask, floored at f_0.01).
        w_f01: e17_widths's GapCal half-widths (checked to be reproduced from raw).
        base: Base name.

    Returns:
        (targets.csv rows of NEW_VARIANTS, deploy.csv fields).

    Raises:
        RuntimeError: If the masks do not give the unit order, the f01 floor changes the scale, or raw does not
            reproduce GapCal.
    """
    name, sch, dep = geo.key
    nt = geo.unobs.size
    sensor_u, mask_u = ec.unit_index(geo.masks)
    if not np.array_equal(sensor_u, geo.unit_sensor):
        raise RuntimeError(f"{geo.key}: the masks do not give unit_sensor")
    n_masks = len(geo.masks)
    s_half = scores.s_gamma[:, times.h_cal].astype(np.float64)
    ones = np.ones(nt)
    f01 = e17.floor_quantile(raw.h_u, raw.floor, e17.PHIS[0])
    h_u, h_t = e17.raise_floor(raw.h_u, f01), e17.raise_floor(raw.h_t, f01)
    norm = s_half / raw.h_u
    if not np.array_equal(norm, s_half / h_u, equal_nan=True) or not np.array_equal(h_t, raw.h_t):
        raise RuntimeError(f"{geo.key}: the f01 floor changed the scale")
    if not np.array_equal(e12o.scaled_halfwidths(s_half, h_u, None, ones, h_t), w_f01, equal_nan=True):
        raise RuntimeError(f"{geo.key}: the recorded scale does not reproduce e17_widths's gam_t_global_f01")
    q_gw = e17.mask_weighted_q(norm, mask_u, n_masks)  # e17_dev.py:374
    q_hcp = e17.mask_weighted_q(s_half, mask_u, n_masks)  # e17_dev.py:373
    qp_t, k_n, m_n = e18.pac_threshold(e18.mask_needed(e18.mask_sorted(norm, mask_u, n_masks)))  # e18_family.py:377-378
    w = {"gam_t_global_f01_gw": (q_gw * ones)[None, :] * raw.h_t, "hcp_jk": np.full(nt, q_hcp),
         "fam_pac_t": (qp_t * ones)[None, :] * raw.h_t}
    q0 = np.asarray(eo.needed_halfwidth(scores.abs_err.T, ALPHA), dtype=np.float64)
    frames: list[pd.DataFrame] = []
    for var in NEW_VARIANTS:
        cov, width, isc, n_pairs, kappa = e11.evaluate(scores.abs_err, scores.keep, w[var], ALPHA)
        frames.append(pd.DataFrame({
            "dataset": name, "scheme": sch, "deploy": dep, "sensor": geo.unobs, "base": base, "variant": var,
            "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": q0, "kappa": kappa,
            "mu": np.full(nt, np.nan), "log_d1": geo.phi_t[:, 0], "n_dom": geo.n_dom, "flag": geo.flag,
            "m": np.full(nt, float(k_n) if var == "fam_pac_t" else NAN),
        }))
    record: dict[str, object] = {
        f"q_gam_t_global_f01_gw_{base}": q_gw, f"q_hcp_jk_{base}": q_hcp, f"qhat_pac_t_{base}": qp_t,
        f"K_pac_t_{base}": k_n, f"m_pac_t_{base}": m_n,
        f"n_masks_valid_{base}": int(np.unique(mask_u[~np.isnan(s_half).all(axis=1)]).size)}
    return pd.concat(frames, ignore_index=True)[list(e11.TARGET_COLUMNS)], record


def _mean(values: Sequence[float]) -> float:
    """Mean, NaN for no values."""
    return float(np.mean(values)) if len(values) else NAN


def _train_fields(model: ek.FittedKITS, bb: KitsBackbone, counter: list[int], cache: CacheRecord
                  ) -> dict[str, object]:
    """deploy.csv fields of the KITS training."""
    info, curve = model.info, model.info.curve
    steps = max(int(info.steps_per_epoch), 1)
    return {
        "device": str(bb.device), "virtual_rule": bb.virtual_rule, "n_total_rule": bb.n_total_rule,
        "n_total": int(info.n_total), "n_known": int(info.n_known), "virtual_fail_prob": float(info.virtual_fail_prob),
        "virtual_min1_steps": int(counter[0]), "stale_neighbour_batches": int(info.stale_neighbour_batches),
        "neighbour_cache_rebuilds": int(cache.rebuilds), "neighbour_cache_steps": int(cache.steps),
        "known_min": int(cache.known_min), "known_max": int(cache.known_max),
        "neighbour_cache_rebuild_epochs": int(sum(1 for n in cache.per_epoch if n)),
        "epochs_max": int(bb.cfg.epochs), "patience": -1 if bb.cfg.patience is None else int(bb.cfg.patience),
        "samples_per_epoch": int(bb.cfg.samples_per_epoch), "steps_per_epoch": int(info.steps_per_epoch),
        "epochs_run": int(info.epochs_run), "best_epoch": int(info.best_epoch),
        "best_val_mae": float(info.best_val_mae), "stop_reason": str(info.stop_reason),
        "train_loss_last": float(curve[-1]["train_loss"]) if curve else NAN,
        "train_loss_best": float(curve[info.best_epoch]["train_loss"]) if info.best_epoch >= 0 else NAN,
        "val_mae_last": float(curve[-1]["val_mae"]) if curve else NAN,
        "virtual_mean_last": float(curve[-1]["virtual_mean"]) if curve else NAN,
        "bias": float(info.bias), "scale": float(info.scale), "n_val_nodes": int(model.val_nodes.size),
        "val_nodes": ";".join(str(int(v)) for v in model.val_nodes), "train_segment_end": int(info.train_segment[1]),
        "n_val_blocks": len(info.val_starts), "train_seconds": float(info.seconds),
        "sec_per_epoch": _mean([float(r["seconds"]) for r in curve]),
        "sec_per_step": _mean([(float(r["seconds"]) - float(r["val_seconds"])) / steps for r in curve]),
        "sec_per_val": _mean([float(r["val_seconds"]) for r in curve]),
        "theta_km": float(bb.graph_info["theta_km"]),  # type: ignore[arg-type]
    }


def run_deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, bb: KitsBackbone, fold_by: str = FOLD_BY
                   ) -> tuple[pd.DataFrame, dict[str, object]]:
    """One deployment: geometry, KITS trained once, the three groups of forward passes, the seventeen rows.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E11 settings.
        bb: Backbone and rules.
        fold_by: Folds of the raw-score scale (mask for the fam pool).

    Returns:
        (targets.csv rows: e17 rows, e13 rows, NEW_VARIANTS; deploy.csv row).

    Raises:
        e5_kits.VirtualNodeError: Where the official assert fires.
        RuntimeError, ValueError: From the reused functions and the checks of extra_rows.
    """
    t_all = time.perf_counter()
    load1 = os.getloadavg()[0]
    sec = dict.fromkeys(STAGES, 0.0)
    t0 = time.perf_counter()
    geo = e13.prepare_geometry(ds, scheme, i, cfg)
    times = e13.block_scheme(ds, geo)
    sec["geometry"] = time.perf_counter() - t0
    counter = [0]
    cache = CacheRecord()
    t0 = time.perf_counter()
    model = train(ds, geo, bb, counter, cache)
    sec["train"] = time.perf_counter() - t0
    with kits_in_e13(), on_device(bb.device):
        scores, sec_fwd = e13.ignnk_scores(model, ds, geo, times, cfg)
    sec.update(sec_fwd)
    t0 = time.perf_counter()
    feats = e13.context_inputs(ds, geo, times, cfg)
    sec["features"] = time.perf_counter() - t0
    cal = e13.calibrate(ds, geo, times, feats, scores, BASE)
    sec.update(cal.sec)
    store: list[Any] = []
    t0 = time.perf_counter()
    with recording_fit_scale(store):
        res = e17d.e17_widths(ds, e17d.Captured(geo=geo, times=times, feats=feats, scores=scores), BASE, fold_by)
    sec["e17"] = time.perf_counter() - t0
    if len(store) != 1:
        raise RuntimeError(f"e17_widths called fit_scale {len(store)} times")
    t0 = time.perf_counter()
    ext, ext_rec = extra_rows(geo, times, scores, store[0], res.w["gam_t_global_f01"])
    sec["extra"] = time.perf_counter() - t0
    sec["total"] = time.perf_counter() - t_all
    name, sch, dep = geo.key
    keep = scores.keep
    row: dict[str, object] = {
        "dataset": name, "scheme": sch, "deploy": dep, "base": BASE, "n_unobserved": int(geo.unobs.size),
        "n_observed": int(geo.obs.size), "frac": geo.frac, "k_clusters": geo.k_clusters,
        "n_units": int(geo.unit_sensor.size), "n_masks": len(geo.masks), "n_cal": int(times.ts_cal.size),
        "n_test": int(times.ts_test.size), "n_cal_blocks": int(times.cal_blocks.size),
        "n_test_blocks": int(times.test_blocks.size), "n_fit": int(times.h_fit.size), "n_cal_half": int(times.h_cal.size),
        **_train_fields(model, bb, counter, cache),
        "mae_target": float(scores.abs_err[keep].mean()) if keep.any() else NAN, "n_target_pairs": int(keep.sum()),
        "n_gamma_pairs": int((~np.isnan(scores.s_gamma)).sum()), "n_loo_pairs": int((~np.isnan(scores.s_loo)).sum()),
        "cal_blocks": ";".join(str(int(b)) for b in times.cal_blocks),
        **cal.record, **res.record, **ext_rec, "load1": load1, "peak_rss_mb": e13._peak_rss_mb(),
        "peak_gpu_mb": (torch.cuda.max_memory_allocated(bb.device) / 2**20 if bb.device.type == "cuda" else NAN),
        **{f"sec_{k}": sec[k] for k in STAGES},
    }
    out = pd.concat([res.targets, cal.targets, ext], ignore_index=True)[list(e11.TARGET_COLUMNS)]
    bits = []
    for label, var in METHODS.items():
        sel = out[out["variant"] == var]
        tot = sel["n_pairs"].sum()
        bits.append(f"{label} {float((sel['cov'] * sel['n_pairs']).sum() / tot) if tot else NAN:.3f}")
    logger.info("%s %s #%d |T|=%d |O|=%d N=%d | epochs %d best %d (%s) val MAE %.3f | min1 steps %d | cache rebuilds "
                "%d of %d steps (known %d-%d) | T MAE %.3f | cov %s | %.1fs (train %.1f, %.2f s/step; gamma %.1f, loo "
                "%.1f, T %.1f; e17 %.1f) | peak %.0f MB", name, sch, dep, geo.unobs.size, geo.obs.size,
                model.info.n_total, model.info.epochs_run, model.info.best_epoch, model.info.stop_reason,
                model.info.best_val_mae, counter[0], cache.rebuilds, cache.steps, cache.known_min, cache.known_max,
                row["mae_target"],
                ", ".join(bits), sec["total"], sec["train"], row["sec_per_step"], sec["gamma_fwd"], sec["loo_fwd"],
                sec["target_fwd"], sec["e17"], row["peak_rss_mb"])
    return out, row


# ----------------------------------------------------------------------------- run


def _argv_record(args: argparse.Namespace) -> dict[str, object]:
    """args for config.json."""
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"}


def _snapshot(args: argparse.Namespace, cfg: ec.E7Config, bb: KitsBackbone, dev: dict[str, object]
              ) -> dict[str, object]:
    """config.json: design, settings, graph, rules, seeds, official files, splits, code sha256, device, command."""
    command = " ".join(f"{k}={os.environ.get(k)}" for k in (*e11.ENV_THREADS, "CUBLAS_WORKSPACE_CONFIG")
                       if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    env = e10._environment(args.data_dir, [DATASET])
    env["code_sha256"] = {f: _sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()}
    env["thread_pools"] = ", ".join(f"{d.get('internal_api')}:{d.get('num_threads')}" for d in threadpool_info())
    env.update({"torch": torch.__version__, "machine": platform.machine()})
    official = ek.official_config(OFFICIAL_CONFIG_OF)
    return {
        "config": dataclasses.asdict(cfg),
        "e30": {
            "design": "plan/E28_E30_design.md 3 (post hoc)", "base": BASE, "dataset": DATASET, "alpha": ALPHA,
            "fold_by": args.fold_by, "output_variants": list(OUTPUT_VARIANTS), "new_variants": list(NEW_VARIANTS),
            "methods": METHODS,
            "kits": {"config": dataclasses.asdict(bb.cfg), "official_config": dataclasses.asdict(official),
                     "official_config_of": f"{OFFICIAL_CONFIG_OF} (config/kits/aqi.yaml; the four yaml are identical)",
                     "overridden": {k: v for k, v in (("epochs", args.epochs),
                                                      ("samples_per_epoch", args.samples_per_epoch)) if v is not None},
                     "graph": bb.graph_info, "virtual_rule": bb.virtual_rule, "n_total_rule": bb.n_total_rule,
                     "neighbour_cache": {"rule": CACHE_RULE, "per_deployment": {}},
                     "commit": ek.KITS_COMMIT, "official_files_sha256": ek.verify_official_files(),
                     "einops": "real" if ek._einops_importable() else "stand-in (e5_kits._rearrange)",
                     "seeds": [f"stable_seed('{SEED_VAL}', dataset, scheme, deploy) (V)",
                               f"stable_seed('{SEED_TRAIN}', dataset, scheme, deploy) (training)",
                               f"stable_seed('e11-gbm', dataset, scheme, deploy, '{BASE}')",
                               f"stable_seed('e12-gbm-loo', dataset, scheme, deploy, '{BASE}')",
                               f"stable_seed('e12-gbm-raw', dataset, scheme, deploy, '{BASE}')",
                               "stable_seed('e17-fold-mask', dataset, scheme, deploy)",
                               "e13_deep.block_scheme: e5-blocks, e13-half"]},
            "device": dev, "splits": e13._splits_summary(Path(args.splits_dir), [DATASET])},
        "args": _argv_record(args), "argv": sys.argv, "command": command, "environment": env,
    }


def _record_cache(cfg_path: Path, row: dict[str, object]) -> None:
    """Add one deployment's neighbour-cache counts to config.json (e30.kits.neighbour_cache.per_deployment)."""
    snap = json.loads(cfg_path.read_text())
    per = snap["e30"]["kits"].setdefault("neighbour_cache", {"rule": CACHE_RULE, "per_deployment": {}})
    per.setdefault("per_deployment", {})[str(row["deploy"])] = {
        k: row[k] for k in ("neighbour_cache_rebuilds", "neighbour_cache_steps", "neighbour_cache_rebuild_epochs",
                            "known_min", "known_max", "stale_neighbour_batches")}
    cfg_path.write_text(json.dumps(snap, indent=2, default=str))


def _run(args: argparse.Namespace, device: torch.device, dev: dict[str, object]) -> None:
    """Body of the run subcommand (outputs and resume as e17_deep._run)."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    targets: list[pd.DataFrame] = []
    deploys: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    bb = make_backbone(args.data_dir, args.epochs, args.samples_per_epoch, args.virtual_rule, args.n_total_rule,
                       device)
    if args.resume and (args.out_dir / "deploy.csv").exists():
        old = pd.read_csv(args.out_dir / "deploy.csv")
        for col, want in (("fold_by", args.fold_by), ("virtual_rule", bb.virtual_rule),
                          ("n_total_rule", bb.n_total_rule), ("epochs_max", str(bb.cfg.epochs)),
                          ("samples_per_epoch", str(bb.cfg.samples_per_epoch))):
            if col in old and set(old[col].astype(str)) - {want}:
                raise SystemExit(f"{args.out_dir}: deploy.csv has {col} {sorted(set(old[col].astype(str)))}, not {want}")
        targets, deploys, failures, done = e10._resume_state(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(_snapshot(args, cfg, bb, dev), indent=2, default=str))
    logger.info("E30 KITS -> %s; deployments %d..%d; device %s; epochs %d, %d windows per epoch; virtual rule %s; N "
                "rule %s; theta %.3f km; torch %s, %d threads", args.out_dir, args.deploy_start, args.deploy_end - 1,
                device, bb.cfg.epochs, bb.cfg.samples_per_epoch, bb.virtual_rule, bb.n_total_rule,
                bb.graph_info["theta_km"], torch.__version__, torch.get_num_threads())
    ds = e10.load_dataset(args.data_dir, DATASET, cfg)
    if ds.values.shape[1] != bb.adj.shape[0]:
        raise SystemExit(f"{DATASET}: {ds.values.shape[1]} sensors, W of {bb.adj.shape[0]} nodes")
    for i in range(args.deploy_start, args.deploy_end):
        if (DATASET, SCHEME, i) in done:
            continue
        try:
            t_rows, d_row = run_deployment(ds, SCHEME, i, cfg, bb, args.fold_by)
        except ek.VirtualNodeError as exc:
            logger.warning("%s %s #%d: KITS stopped at the official assert; recorded as %s (%s)", DATASET, SCHEME, i,
                           REASON_VIRTUAL, exc)
            failures.append({"dataset": DATASET, "scheme": SCHEME, "deploy": i, "error": f"{REASON_VIRTUAL}: {exc}"})
            e10.write_outputs(args.out_dir, targets, deploys, failures)
            continue
        except e13.FAILURES as exc:
            logger.exception("%s %s #%d failed", DATASET, SCHEME, i)
            failures.append({"dataset": DATASET, "scheme": SCHEME, "deploy": i, "error": repr(exc)})
            e10.write_outputs(args.out_dir, targets, deploys, failures)
            continue
        targets.append(t_rows)
        deploys.append(d_row)
        _record_cache(cfg_path, d_row)
        done.add((DATASET, SCHEME, i))
        failures = [f for f in failures if (str(f["dataset"]), str(f["scheme"]), int(f["deploy"])) not in done]
        e10.write_outputs(args.out_dir, targets, deploys, failures)
    loaded = sorted(str(Path(m.__file__).resolve().relative_to(ROOT)) for m in list(sys.modules.values())
                    if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == _CODE_DIR)
    logger.info("code modules loaded: %d (all top-level code/*.py, inside the push list)", len(loaded))
    logger.info("done: %d deployments, %d failures -> %s", len(done), len(failures), args.out_dir)


def _cmd_run(args: argparse.Namespace) -> int:
    """The run subcommand: frozen splits, one CPU thread, deployment after deployment."""
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    logging.captureWarnings(True)
    warnings.simplefilter("default")
    logging.getLogger(ek.__name__).setLevel(logging.DEBUG)  # one line per epoch (progress and timing on the cloud)
    logger.setLevel(logging.DEBUG)  # the neighbour-cache line per epoch (not starting "epoch": RUNBOOK 7 counts those)
    device = torch.device(args.device)
    dev = device_setup(device)
    restore = es.install(args.splits_dir)
    try:
        with threadpool_limits(limits=1):
            _run(args, device, dev)
    finally:
        restore()
    return 0


# ----------------------------------------------------------------------------- check, compare


def check_dir(out_dir: Path, start: int, end: int, data_dir: Path, virtual: str, n_total: str,
              allow_override: bool = False) -> list[str]:
    """Every way an output directory falls short of a finished job (empty list = complete).

    Args:
        out_dir: Output directory of one job.
        start: First deployment.
        end: Last deployment + 1.
        data_dir: Data directory (theta is recomputed from it).
        virtual: Expected virtual rule.
        n_total: Expected N rule.
        allow_override: Accept epochs / samples per epoch other than the official ones (dry runs).

    Returns:
        Problems, one per line.
    """
    probs: list[str] = []
    paths = {n: out_dir / n for n in ("deploy.csv", "targets.csv", "failures.csv", "config.json")}
    if paths["failures.csv"].exists():
        probs += [f"failures.csv #{r.deploy}: {str(r.error)[:300]}"
                  for r in pd.read_csv(paths["failures.csv"]).itertuples()]
    missing = [f"{out_dir}: {n} missing" for n, p in paths.items() if not p.exists()]
    if missing:
        return probs + missing
    dep, tgt = (pd.read_csv(paths[n]) for n in ("deploy.csv", "targets.csv"))
    want = set(range(start, end))
    have = [int(d) for d in dep["deploy"]] if "deploy" in dep else []
    if sorted(have) != sorted(want):
        probs.append(f"deploy.csv deployments {sorted(have)}, expected {sorted(want)}")
    official = ek.official_config(OFFICIAL_CONFIG_OF)
    fixed: dict[str, str] = {"dataset": DATASET, "scheme": SCHEME, "base": BASE, "fold_by": FOLD_BY,
                             "virtual_rule": virtual, "n_total_rule": n_total}
    if not allow_override:
        fixed.update(epochs_max=str(official.epochs), samples_per_epoch=str(official.samples_per_epoch))
    for col, w in fixed.items():
        if col not in dep:
            probs.append(f"deploy.csv has no column {col}")
            continue
        probs += [f"deploy.csv #{int(r.deploy)}: {col} = {getattr(r, col)}, expected {w}"
                  for r in dep[dep[col].astype(str) != w].itertuples()]
    if len(tgt):
        bad = sorted(set(tgt["base"].astype(str)) - {BASE}) + sorted(set(tgt["variant"].astype(str)) - set(OUTPUT_VARIANTS))
        if bad:
            probs.append(f"targets.csv: unexpected base or variants {bad}")
    for r in dep.itertuples():
        for v in OUTPUT_VARIANTS:
            sel = tgt[(tgt["deploy"] == r.deploy) & (tgt["variant"].astype(str) == v)] if len(tgt) else tgt
            if len(sel) != int(r.n_unobserved) or sel["sensor"].nunique() != int(r.n_unobserved):
                probs.append(f"targets.csv #{int(r.deploy)} {v}: {len(sel)} rows, n_unobserved {int(r.n_unobserved)}")
    _adj, graph = kits_graph(data_dir)
    for path in sorted(out_dir.glob("config*.json")):
        try:
            kits = json.loads(path.read_text())["e30"]["kits"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            probs.append(f"{path.name}: no e30.kits ({exc!r})")
            continue
        rec = kits.get("graph", {})
        for k in ("rule", "theta_km", "threshold", "self_loops", "edges", "data_sha256", "driver_sha256"):
            if rec.get(k) != graph[k]:
                probs.append(f"{path.name}: graph {k} = {rec.get(k)!r}, expected {graph[k]!r}")
        if kits.get("official_files_sha256") != ek.KITS_FILES:
            probs.append(f"{path.name}: official KITS files differ from commit {ek.KITS_COMMIT}")
    return probs


def _read_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def compare_dirs(new: Path, old: Path) -> dict[str, dict[str, object]]:
    """Compare targets.csv (all rows) and deploy.csv (shared columns, timing and memory excluded) of two output
    directories as text, restricted to the deployments of new.

    Returns:
        {file: rows_new, rows_old, rows_diff (-1 if the keys differ), cells_diff, cols_compared, cols_diff}.
    """
    out: dict[str, dict[str, object]] = {}
    for fname, key in (("targets.csv", TARGET_KEY), ("deploy.csv", DEPLOY_KEY)):
        a, b = _read_text(new / fname), _read_text(old / fname)
        deps = set(map(tuple, a[DEPLOY_KEY].to_numpy().tolist()))
        b = b[[tuple(r) in deps for r in b[DEPLOY_KEY].to_numpy().tolist()]]
        cols = [c for c in a.columns if c in set(b.columns) and not c.startswith(NOT_COMPARED)]
        res: dict[str, object] = {"rows_new": len(a), "rows_old": len(b), "cols_compared": len(cols),
                                  "rows_diff": 0, "cells_diff": 0, "cols_diff": {}}
        a = a.sort_values(key).reset_index(drop=True)[cols]
        b = b.sort_values(key).reset_index(drop=True)[cols]
        if len(a) != len(b) or not a[key].equals(b[key]):
            res["rows_diff"] = -1
        else:
            ne = a.to_numpy() != b.to_numpy()
            res["rows_diff"] = int(ne.any(axis=1).sum())
            res["cells_diff"] = int(ne.sum())
            res["cols_diff"] = {c: int(n) for c, n in zip(cols, ne.sum(axis=0), strict=True) if n}
        out[fname] = res
    return out


# ----------------------------------------------------------------------------- unit check of the cache wrapper


def _neighbours_of(adj: torch.Tensor, known: Sequence[int]) -> dict[int, list[int]]:
    """One-hop neighbours of each known node, exactly as kits.py:89-101 builds the cache."""
    sub = adj[list(known), :][:, list(known)]
    return {i: list(set(torch.where(sub[i, :] > 0)[0].tolist()) | set(torch.where(sub[:, i] > 0)[0].tolist()))
            for i in range(sub.size(0))}


@contextlib.contextmanager
def _cache_probe(log: list[dict[str, object]]) -> Iterator[None]:
    """Test only: after every training forward pass, compare model.obs_neighbors with the neighbours of the pass's
    known set (one entry per pass in log)."""
    orig_cls = ek.official_kits_class
    handles: list[Any] = []

    def kits_class() -> Callable[..., nn.Module]:
        cls = orig_cls()

        def make(*args: Any, **kwargs: Any) -> nn.Module:
            net = cls(*args, **kwargs)

            def post(module: nn.Module, f_args: tuple[Any, ...], f_kwargs: dict[str, Any], _out: Any) -> None:
                if module.training and _hook_arg(f_args, f_kwargs, 4, "reset", False):
                    known = [int(k) for k in _hook_arg(f_args, f_kwargs, 2, "known_set", [])]
                    want = _neighbours_of(module.adj, known)
                    got = module.obs_neighbors or {}
                    log.append({"n_known": len(known), "matches": {k: sorted(v) for k, v in got.items()}
                                == {k: sorted(v) for k, v in want.items()}})

            handles.append(net.register_forward_hook(post, with_kwargs=True))
            return net

        return make

    ek.official_kits_class = kits_class
    try:
        yield
    finally:
        ek.official_kits_class = orig_cls
        for h in handles:
            h.remove()


def cache_check(seed: int = 20261124) -> list[str]:
    """Unit check of neighbour_cache on a tiny synthetic network (10 nodes, 600 hours, 3 epochs of 8 steps).

    (a) Every node valid (the known set never changes): e5_kits.train_kits with and without the wrapper gives
        bit-identical weights, losses and validation MAEs, and the wrapper rebuilds nothing.
    (b) Two training nodes valid only in short stretches (the known set changes between steps): without the wrapper
        the official cache fails or is reused for another known set; with it, training runs, the cache is rebuilt at
        least once, and after every training forward pass the cache equals the neighbours of that pass's known set.

    Args:
        seed: Seed of the synthetic data and of the training.

    Returns:
        Problems (empty = passed); the findings are logged.
    """
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    n, steps = 10, 600
    xy = rng.uniform(0.0, 3.0, size=(n, 2))
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    adj = ek.kernel_adjacency(dist, ek.kernel_sigma(dist), GRAPH_THRESHOLD)
    hours = np.arange(steps)
    values = 10.0 + 3.0 * np.sin(2 * np.pi * hours[:, None] / 24 + xy[None, :, 0]) + rng.normal(0, 0.5, (steps, n))
    obs, unobs, val = np.arange(8), np.array([8, 9]), np.array([7])
    cfg = ek.KITSConfig(epochs=3, samples_per_epoch=256, batch=32, d_hidden=8, patience=None, chunk=8)
    n_total = n_total_of("alpha50", obs.size, unobs.size, val.size)
    probs: list[str] = []

    def fit(valid: np.ndarray, wrap: bool, probe: list[dict[str, object]] | None = None
            ) -> tuple[ek.FittedKITS | None, CacheRecord, str]:
        rec = CacheRecord()
        with contextlib.ExitStack() as stack:
            if wrap:
                stack.enter_context(neighbour_cache(rec))
            if probe is not None:
                stack.enter_context(_cache_probe(probe))
            try:
                return (ek.train_kits(values, valid, obs, (0, steps), val, adj, cfg, seed, n_total=n_total,
                                      val_extra_nodes=unobs), rec, "ok")
            except (RuntimeError, KeyError, IndexError) as exc:
                return None, rec, repr(exc)[:200]

    full = np.ones((steps, n), dtype=bool)
    plain, _r0, e0 = fit(full, False)
    wrapped, r1, e1 = fit(full, True)
    if plain is None or wrapped is None:
        return [f"(a) training failed: {e0} / {e1}"]
    sd0, sd1 = plain.net.state_dict(), wrapped.net.state_dict()
    same_w = sd0.keys() == sd1.keys() and all(torch.equal(sd0[k], sd1[k]) for k in sd0)
    curve_keys = ("epoch", "lr", "train_loss", "virtual_mean", "val_mae")
    same_c = [{k: r[k] for k in curve_keys} for r in plain.info.curve] == \
             [{k: r[k] for k in curve_keys} for r in wrapped.info.curve]
    logger.info("cache-check (a) constant known set: weights identical %s, curves identical %s, rebuilds %d of %d "
                "steps, known %d-%d", same_w, same_c, r1.rebuilds, r1.steps, r1.known_min, r1.known_max)
    if not (same_w and same_c):
        probs.append("(a) outputs with and without the wrapper differ")
    if r1.rebuilds != 0 or r1.steps != cfg.epochs * (cfg.samples_per_epoch // cfg.batch):
        probs.append(f"(a) rebuilds {r1.rebuilds}, steps {r1.steps}")

    gappy = full.copy()
    gappy[4:, 2] = False  # node 2 valid only in hours 0-3 (in about 22% of the 32-window batches)
    gappy[:520, 4] = False  # node 4 valid only in hours 520-539 of the 540-hour training segment (about 70%)
    probe: list[dict[str, object]] = []
    _p, r_off, e_off = fit(gappy, False)
    fitted, r2, e2 = fit(gappy, True, probe)
    sizes = sorted({int(str(p["n_known"])) for p in probe})
    bad = sum(1 for p in probe if not p["matches"])
    logger.info("cache-check (b) changing known set: without the wrapper %s; with it %s, rebuilds %d of %d steps "
                "(per epoch %s), known-set sizes %s, cache checked after %d passes, %d mismatches", e_off, e2,
                r2.rebuilds, r2.steps, r2.per_epoch, sizes, len(probe), bad)
    if fitted is None:
        probs.append(f"(b) training with the wrapper failed: {e2}")
    if r2.rebuilds < 1 or len(sizes) < 2:
        probs.append(f"(b) the known set did not change or nothing was rebuilt ({r2.rebuilds}, sizes {sizes})")
    if not probe or bad or len(probe) != r2.steps:
        probs.append(f"(b) cache checked after {len(probe)} of {r2.steps} passes, {bad} mismatches")
    if r_off.steps:
        probs.append("(b) the unwrapped run was counted")
    return probs


def _cmd_cache_check(args: argparse.Namespace) -> int:
    """The cache-check subcommand: exit 0 when both checks pass."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    with threadpool_limits(limits=1):
        probs = cache_check(args.seed)
    for p in probs:
        sys.stderr.write(f"cache-check: {p}\n")
    sys.stdout.write("cache-check: " + ("FAILED\n" if probs else "passed\n"))
    return 1 if probs else 0


# ----------------------------------------------------------------------------- push list and jobs


def push_files(data_dir: str = DATA_DIR, splits_dir: str = SPLITS_DIR, extra: Sequence[str] = ()) -> list[str]:
    """Paths (relative to the project root) the cloud run needs.

    Every top-level code/*.py (the run imports a closure of them; the run logs that every loaded module is one), the
    official KITS files with the licence, the data directory, the split directory, run_pool.sh and status.sh, the
    job list, pyproject.toml and uv.lock, and extra.
    """
    files = [str(p.relative_to(ROOT)) for p in sorted(_CODE_DIR.glob("*.py"))]
    files += [f"external/KITS/{rel}" for rel in ek.KITS_FILES] + ["external/KITS/LICENSE"]
    for d in (data_dir, splits_dir):
        files += [str(p.relative_to(ROOT)) for p in sorted((ROOT / d).rglob("*")) if p.is_file()]
    files += ["cloud/run_pool.sh", "cloud/status.sh", JOBS_FILE, "pyproject.toml", "uv.lock", *extra]
    return list(dict.fromkeys(files))


def _cmd_push_list(args: argparse.Namespace) -> int:
    """Write <prefix>.files (paths), <prefix>.sha256 (sha256sum format) and <prefix>.tsv (bytes, path); print a
    summary. Exit 1 if a file is missing (listed)."""
    files = push_files(args.data_dir, args.splits_dir, args.extra)
    missing = [f for f in files if not (ROOT / f).is_file()]
    for f in missing:
        sys.stderr.write(f"MISSING {f}\n")
    if missing:
        return 1
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    sizes = {f: (ROOT / f).stat().st_size for f in files}
    Path(f"{prefix}.files").write_text("".join(f"{f}\n" for f in files))
    Path(f"{prefix}.sha256").write_text("".join(f"{_sha256(ROOT / f)}  {f}\n" for f in files))
    Path(f"{prefix}.tsv").write_text("bytes\tpath\n" + "".join(f"{sizes[f]}\t{f}\n" for f in files))
    groups: dict[str, list[int]] = {}
    for f, n in sizes.items():
        g = "code/*.py" if f.startswith("code/") else str(Path(f).parent) if not f.startswith("external/") \
            else "external/KITS"
        groups.setdefault(g, []).append(n)
    for g, ns in groups.items():
        sys.stdout.write(f"{g}\t{len(ns)} files\t{sum(ns) / 2**20:.2f} MiB\n")
    sys.stdout.write(f"total\t{len(files)} files\t{sum(sizes.values()) / 2**20:.2f} MiB\n")
    return 0


def job_lines(virtual: str, n_total: str, device: str = "cuda", runs_dir: str = RUNS_DIR,
              recheck_dir: str = RECHECK_DIR, log_dir: str = "logs", dry_args: str = "") -> list[str]:
    """The cloud job list: one job per deployment, and the recheck of RECHECK_DEPLOY right after its job.

    Every job runs the deployment and then `check`; ids and commands are separated by one TAB (cloud/run_pool.sh).
    dry_args (local dry runs only, e.g. "--epochs 2 --samples-per-epoch 160") is appended to every run and makes the
    check accept it (--allow-override).
    """
    def job(root: str, d: int, tag: str) -> str:
        block = f"{DATASET}_{SCHEME}_{d}_{d + 1}"
        out = f"{root}/{block}"
        rules = f"--virtual-rule {virtual} --n-total-rule {n_total}"
        run = (f"CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python -I code/e30_kits_conf.py run --splits-dir "
               f"{SPLITS_DIR} --data-dir {DATA_DIR} --out-dir {out} --log-file {log_dir}/e30_{tag}_{block}.log "
               f"--deploy-start {d} --deploy-end {d + 1} --device {device} {rules}"
               + (f" {dry_args}" if dry_args else "") + " ${POOL_RESUME:-}")
        chk = (f".venv/bin/python -I code/e30_kits_conf.py check --out-dir {out} --data-dir {DATA_DIR} "
               f"--deploy-start {d} --deploy-end {d + 1} {rules}" + (" --allow-override" if dry_args else ""))
        return f"e30{tag}_{DATASET}_{d}\t{run} && {chk}"

    head = (f"# E30 KITS job list ({time.strftime('%Y-%m-%d %H:%M')}): virtual rule {virtual}, N rule {n_total}, "
            f"device {device}" + (f", DRY {dry_args}" if dry_args else "") + "; plan/E28_E30_design.md 3; "
            "cloud/RUNBOOK_e30.md")
    lines = [head]
    for d in range(DEPLOY_START, DEPLOY_END):
        lines.append(job(runs_dir, d, "kits"))
        if d == RECHECK_DEPLOY:
            lines.append(job(recheck_dir, d, "recheck"))
    return lines


def _cmd_jobs(args: argparse.Namespace) -> int:
    """Write the job list."""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(job_lines(args.virtual_rule, args.n_total_rule, args.device, args.runs_dir,
                                       args.recheck_dir, args.log_dir, args.dry_args)) + "\n")
    sys.stdout.write(f"{out}: {DEPLOY_END - DEPLOY_START + 1} jobs\n")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    """The check subcommand: exit 0 when complete, 1 with one reason per line on standard error."""
    probs = check_dir(args.out_dir, args.deploy_start, args.deploy_end, args.data_dir, args.virtual_rule,
                      args.n_total_rule, args.allow_override)
    for p in probs:
        sys.stderr.write(f"e30 check {args.out_dir}: {p}\n")
    if not probs:
        sys.stdout.write(f"e30 check {args.out_dir}: complete\n")
    return 1 if probs else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """The compare subcommand: exit 0 when identical."""
    res = compare_dirs(args.new, args.old)
    lines = [f"new {args.new}", f"old {args.old}"]
    for fname, r in res.items():
        lines.append(f"{fname}: rows new {r['rows_new']}, rows old {r['rows_old']}, columns compared "
                     f"{r['cols_compared']}, differing rows {r['rows_diff']}, differing cells {r['cells_diff']}"
                     + (f", differing columns {r['cols_diff']}" if r["cols_diff"] else ""))
    same = all(r["rows_diff"] == 0 and int(str(r["rows_new"])) > 0 for r in res.values())
    lines.append("IDENTICAL" if same else "DIFFERENT")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0 if same else 1


# ----------------------------------------------------------------------------- main


def _rules(p: argparse.ArgumentParser) -> None:
    p.add_argument("--virtual-rule", choices=list(VIRTUAL_RULES), default="official")
    p.add_argument("--n-total-rule", choices=list(N_TOTAL_RULES), default="o_plus_t")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="KITS and the seventeen rows on the AURN 2024 region deployments")
    run.add_argument("--splits-dir", type=Path, required=True)
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--deploy-start", type=int, required=True)
    run.add_argument("--deploy-end", type=int, required=True, help="exclusive")
    run.add_argument("--fold-by", choices=list(e17d.FOLD_BY), default=FOLD_BY)
    run.add_argument("--device", choices=list(DEVICES), default="cpu")
    _rules(run)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--epochs", type=int, default=None, help="dry runs only (official 300)")
    run.add_argument("--samples-per-epoch", type=int, default=None, help="dry runs only (official 5120)")
    run.set_defaults(func=_cmd_run)
    chk = sub.add_parser("check", help="an output directory against a finished job")
    chk.add_argument("--out-dir", type=Path, required=True)
    chk.add_argument("--data-dir", type=Path, required=True)
    chk.add_argument("--deploy-start", type=int, required=True)
    chk.add_argument("--deploy-end", type=int, required=True)
    _rules(chk)
    chk.add_argument("--allow-override", action="store_true", help="accept dry-run epochs / samples per epoch")
    chk.set_defaults(func=_cmd_check)
    cmp = sub.add_parser("compare", help="two output directories as text (timing columns excluded)")
    cmp.add_argument("--new", type=Path, required=True)
    cmp.add_argument("--old", type=Path, required=True)
    cmp.set_defaults(func=_cmd_compare)
    pl = sub.add_parser("push-list", help="files the cloud run needs")
    pl.add_argument("--out-prefix", required=True)
    pl.add_argument("--data-dir", default=DATA_DIR)
    pl.add_argument("--splits-dir", default=SPLITS_DIR)
    pl.add_argument("--extra", nargs="*", default=[])
    pl.set_defaults(func=_cmd_push_list)
    jb = sub.add_parser("jobs", help="write the cloud job list")
    jb.add_argument("--out", default=JOBS_FILE)
    jb.add_argument("--device", choices=list(DEVICES), default="cuda")
    jb.add_argument("--runs-dir", default=RUNS_DIR)
    jb.add_argument("--recheck-dir", default=RECHECK_DIR)
    jb.add_argument("--log-dir", default="logs")
    jb.add_argument("--dry-args", default="", help="local dry runs only, e.g. '--epochs 2 --samples-per-epoch 160'")
    _rules(jb)
    jb.set_defaults(func=_cmd_jobs)
    cc = sub.add_parser("cache-check", help="unit check of the neighbour-cache wrapper on synthetic data")
    cc.add_argument("--seed", type=int, default=20261124)
    cc.set_defaults(func=_cmd_cache_check)
    args = parser.parse_args(argv)
    if args.command in ("run", "check") and args.deploy_end <= args.deploy_start:
        parser.error("--deploy-end must exceed --deploy-start")
    return args


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the subcommand.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status.
    """
    args = _parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
