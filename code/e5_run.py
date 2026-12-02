"""E5 driver: the official deep backbones (IGNNK, KITS) under the E7 calibrators, on 24-step blocks.

Specification: plan/E5_design.md section 6 (sections 2 and 5 for the background). Per deployment, T and O are E7's
(e7_common.deployment) and the blocks are those of code/uk_e5_simple.py (42 calibration and 84 test blocks of 24 steps,
the same for every base, so the simple bases rerun there pair one to one with the deep ones):

1. Training, the train call of the adapter's smoke() (code/e5_ignnk.py, code/e5_kits.py): train window [0, split);
   V = split_validation(O, 10%) with seed stable_seed("e5-<backbone>-val", dataset, scheme, deployment) (V is never an
   input, a loss term or part of a scale; it chooses the epoch); training seed stable_seed("e5-<backbone>-train", ...);
   IGNNK n_mask = |T|; KITS n_total = |O| + |T| with T as validation-graph nodes (only their place in W); the epochs
   of the official configuration unless --epochs is given. Graph W: the adapters' dataset_adjacency (KITS: the listed
   DCRNN road distances for the traffic data, plan/E5_design.md 5).
2. Inference on the graph O and T (V back in the context), all through the adapter's predict_groups (inputs of every
   node outside the context are 0):
   * pool a: at every calibration block a fresh random round(0.2 |O|) sensors of O are masked and predicted from the
     rest of O (generator stable_seed("e5-scp-a", dataset, scheme, deployment), one draw per block in block order);
   * pool b: every O sensor predicted from the other O sensors on all calibration blocks;
   * pool c: as a with round(|T| / n |O|) sensors (generator "e5-scp-c"); the pool seeds do not depend on the backbone;
   * Gamma as uk_e7.run_deployment: E7's 250 masks, pseudo-units and matching (depth 200; Ours-M uses the first 50,
     100 or 200; Ours-PAC the nearest unit per sensor; the separated variant at d = r_sph), n_dom and the flag
     n_dom < 9; every used pseudo-unit on the calibration blocks, one group per mask (context O minus M_k, targets its
     used units), NaN where it does not count;
   * T on the test blocks from O.
   A (step, sensor) row counts where the sensor's reading is valid and at least one of its k_search = 30 nearest
   context sensors reports at that step. That is E7's rule for a prediction to exist (e7_common.StaticPredictions.ok:
   the rows of scp_pools and unit_residuals, the valid pairs of uk_e7.evaluate), so a deep backbone and the simple
   bases are calibrated and scored on the same rows and pairs; plan/E5_design.md 6.3 names the valid reading only, the
   neighbour clause is E7's (needed for the identity of 6.5). d1 of a pool row (OmniST's groups) is the distance to the
   nearest sensor of its context, all of the context whatever the readings at that step, as in E7's pools (pool b: the
   nearest other O sensor; pools a and c: the nearest unmasked O sensor of that block); phi likewise.
3. Methods, abs scores only, with the calls and seeds of uk_e7.run_deployment: scp_a, scp_b, scp_c (split conformal
   on the pools), omnist (pool a, five groups of d1), clustercp (pool a, k-means seed "e7-clustercp"), geocp_alg1 and
   geocp_atom (pool a; bandwidth by leave-one-sensor-out cross-validation on 5,000 residuals drawn with "e7-geocp-cv"),
   ours_m50, ours_m (k_u = 100), ours_m200, ours_pac and ours_pac_sep (Gamma). CP-MDA-radius, the norm scores and the
   xmech variants are not run.
4. Metrics: uk_e7.evaluate on all, calibratable and flagged targets.

The readings of T are used only to evaluate (and for the T MAE of train.csv, where KRG of E7 is scored on the same
pairs). Where KITS stops at the official `assert sub_entry_num > 0` (e5_kits.VirtualNodeError; AQI-36 with |T| <= 5,
plan/E5_design.md 5) the deployment goes to failures.csv with reason kits_virtual_nodes: not an error, and --resume
does not retry it. Any other failure (reason error) is retried by --resume.

Outputs in --out-dir (as code/uk_e7.py: every CSV is written to a .tmp file and renamed, deploy.csv last; rewritten
after every dataset x scheme block and, inside a block, after the first deployment that ends FLUSH_SECONDS or more
after the last write; --resume skips the deployments in deploy.csv and drops the rows of unfinished ones):
* metrics.csv (E7's columns; one row per deployment x method, predictor = the backbone, score abs), sites.csv (E7's
  columns without the CP-MDA and xmech ones: geometry, n_dom, flags, matching, a_0 on the test steps, valid pairs and
  cov__<backbone>__<method>__abs) and deploy.csv (E7's columns that apply, plus the block starts and the T MAE of the
  backbone, mae_<backbone>, and of KRG, mae_krg, on the same pairs), readable by uk_e7_report.read_group("cheap", ...);
* train.csv: per deployment the epochs run, the best epoch, the validation MAE on V (best and last), the training
  seconds, the adapter's training record, and the T MAE of the backbone and of KRG on the same test steps and pairs;
* config.json (settings, backbone configuration and graph rule, arguments, environment, sha256 of the inputs and of
  the code; a resumed run keeps it and writes config.resume_<time>.json); failures.csv if a deployment failed.

Run (from the project root; one process, BLAS and torch 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/e5_run.py --backbone ignnk --data-dir data --out-dir runs/e5_ignnk_$STAMP \
    --log-file logs/e5_ignnk_$STAMP.log --datasets aqi36 --deploy-start 0 --deploy-end 30 \
    > logs/e5_ignnk_$STAMP.out 2>&1 &
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import platform
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_info

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_ignnk as ei
import e5_kits as ek
import e7_common as ec
import e7_opponents as eop
import e7_ours as eo
import uk_e5_simple as simple
import uk_e7 as drv
from uk_core import neighbour_table, split_conformal_q
from uk_gate1 import Dataset, feature_transform, geometry, stable_seed, static_table

__all__ = [
    "BACKBONES",
    "METHODS",
    "REASON_VIRTUAL",
    "AdapterBackbone",
    "AdapterPredictor",
    "Backbone",
    "DeepResiduals",
    "Deployment",
    "E5Result",
    "GammaPrep",
    "GroupPredictor",
    "KrigFits",
    "deep_residuals",
    "deployment",
    "fit_krg",
    "halfwidths",
    "main",
    "make_backbone",
    "prepare_gamma",
    "run_deployment",
    "write_outputs",
]

logger = logging.getLogger(__name__)

BACKBONES = ("ignnk", "kits")
DATASETS = ("aqi36", "aqi437", "metr_la", "pems_bay")
SCHEMES = drv.SCHEMES
SCORE = "abs"
METHODS = ("scp_a", "omnist", "clustercp", "scp_b", "scp_c", "geocp_alg1", "geocp_atom", "ours_m50", "ours_m",
           "ours_m200", "ours_pac", "ours_pac_sep")  # the order of uk_e7.run_deployment (abs)
K_U_GRID = drv.K_U_GRID  # (50, 100, 200)
K_U_MAIN = drv.K_U_MAIN  # 100
GEOCP_CV_SAMPLES = drv.GEOCP_CV_SAMPLES
KEY = drv.KEY
FLUSH_SECONDS = drv.FLUSH_SECONDS  # 600 s
STAGES = ("train", "fit", "gamma_match", "calibratability", "geometry", "pools", "unit_residuals", "targets",
          "intervals", "evaluate", "total")
ENV_THREADS = drv.ENV_THREADS
CODE_FILES = ("e5_run.py", "uk_e5_simple.py", "e5_ignnk.py", "e5_kits.py", *drv.CODE_FILES)
FAILURES = (ValueError, RuntimeError, IndexError, np.linalg.LinAlgError)
REASON_VIRTUAL = "kits_virtual_nodes"
REASON_ERROR = "error"
TABLES = ("metrics", "sites", "train", "deploy")
HalfKey = tuple[str, str, str]  # (predictor, method, score)
NAN = float("nan")


# ----------------------------------------------------------------------------- backbones


class GroupPredictor(Protocol):
    """A trained backbone as the driver uses it (the adapters' predict_groups on a Dataset).

    Attributes:
        name: Predictor name in the outputs (the backbone).
        h: Window length (24).
    """

    name: str
    h: int

    def predict_groups(
        self, ds: Dataset, graph: np.ndarray, contexts: Sequence[np.ndarray], targets: Sequence[np.ndarray],
        blocks: np.ndarray | Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        """Per (context, target) group, (n_blocks, h, n_targets) predictions in the original units."""
        ...


class Backbone(Protocol):
    """Something that trains a GroupPredictor on one deployment.

    Attributes:
        name: Backbone name.
    """

    name: str

    def fit(self, ds: Dataset, dep: Deployment) -> tuple[GroupPredictor, dict[str, object]]:
        """Train on the deployment; return the predictor and its train.csv fields."""
        ...

    def describe(self) -> dict[str, object]:
        """Configuration for config.json."""
        ...


@dataclass(frozen=True)
class AdapterPredictor:
    """A trained official backbone (FittedIGNNK or FittedKITS) behind the adapter's predict_groups.

    Attributes:
        name: "ignnk" or "kits".
        model: The fitted model of the adapter.
        h: Window length of its configuration.
    """

    name: str
    model: ei.FittedIGNNK | ek.FittedKITS
    h: int

    def predict_groups(
        self, ds: Dataset, graph: np.ndarray, contexts: Sequence[np.ndarray], targets: Sequence[np.ndarray],
        blocks: np.ndarray | Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        """Batched predictions of the adapter (inputs outside the context are 0).

        Args:
            ds: Dataset (only the context readings are read).
            graph: Graph nodes (O and T).
            contexts: Per group, the input nodes.
            targets: Per group, the nodes returned.
            blocks: Block starts, one array for all groups or one per group.

        Returns:
            Per group, (n_blocks, h, n_targets) float64 predictions.
        """
        module = ei if self.name == "ignnk" else ek
        return module.predict_groups(self.model, ds.values, ds.valid, graph, contexts, targets, blocks)


@dataclass(frozen=True)
class AdapterBackbone:
    """An official backbone with its configuration and data-set graph (one per dataset).

    Attributes:
        name: "ignnk" or "kits".
        cfg: Official configuration (epochs possibly overridden).
        adj: (n, n) data-set-level W of the adapter.
        graph_info: The adapter's description of W.
    """

    name: str
    cfg: ei.IGNNKConfig | ek.KITSConfig
    adj: np.ndarray
    graph_info: dict[str, object]

    def fit(self, ds: Dataset, dep: Deployment) -> tuple[GroupPredictor, dict[str, object]]:
        """Train as the adapter's smoke() does (V, seeds, window; IGNNK n_mask = |T|, KITS n_total = |O| + |T|).

        Args:
            ds: Dataset (the adapters read only O inside the train window).
            dep: The deployment.

        Returns:
            (predictor, train.csv fields).

        Raises:
            e5_kits.VirtualNodeError: Where KITS's official assert fires.
            ValueError: On inconsistent inputs (from the adapter).
        """
        seed_val = stable_seed(f"e5-{self.name}-val", *dep.parts)
        seed = stable_seed(f"e5-{self.name}-train", *dep.parts)
        if self.name == "ignnk":
            val = ei.split_validation(dep.obs, self.cfg.val_node_frac, seed_val)
            fitted: ei.FittedIGNNK | ek.FittedKITS = ei.train_ignnk(
                ds.values, ds.valid, dep.obs, (0, dep.split), val, self.adj, self.cfg, seed, n_mask=int(dep.unobs.size))
        else:
            val = ek.split_validation(dep.obs, self.cfg.val_node_frac, seed_val)
            fitted = ek.train_kits(ds.values, ds.valid, dep.obs, (0, dep.split), val, self.adj, self.cfg, seed,
                                   n_total=int(dep.obs.size + dep.unobs.size), val_extra_nodes=dep.unobs)
        predictor = AdapterPredictor(name=self.name, model=fitted, h=int(self.cfg.h))
        return predictor, _train_fields(self.name, self.cfg, fitted)

    def describe(self) -> dict[str, object]:
        """Configuration, graph rule and the pinned official code, for config.json."""
        if self.name == "ignnk":
            official: dict[str, object] = {"commit": ei.IGNNK_COMMIT, "basic_structure.py": ei.IGNNK_MODEL_SHA256}
        else:
            official = {"commit": ek.KITS_COMMIT, "files_sha256": dict(ek.KITS_FILES)}
        return {"backbone": self.name, "config": dataclasses.asdict(self.cfg), "graph": self.graph_info,
                "official": official}


def make_backbone(name: str, data_dir: Path, dataset: str, epochs: int | None) -> AdapterBackbone:
    """The official backbone of a dataset: configuration, epochs override and W.

    Args:
        name: "ignnk" or "kits".
        data_dir: Project data directory.
        dataset: Dataset name.
        epochs: Epochs instead of the official number (tests), or None.

    Returns:
        The AdapterBackbone.

    Raises:
        ValueError: If the backbone is unknown or its window is not the block length.
    """
    if name == "ignnk":
        cfg: ei.IGNNKConfig | ek.KITSConfig = ei.official_config(dataset)
        adj, info = ei.dataset_adjacency(data_dir, dataset)
    elif name == "kits":
        cfg = ek.official_config(dataset)
        adj, info = ek.dataset_adjacency(data_dir, dataset, road="listed")
    else:
        raise ValueError(f"unknown backbone {name!r}")
    if epochs is not None:
        cfg = dataclasses.replace(cfg, epochs=int(epochs))
    if cfg.h != simple.BLOCK_H:
        raise ValueError(f"{name}: window {cfg.h} differs from the block length {simple.BLOCK_H}")
    return AdapterBackbone(name=name, cfg=cfg, adj=adj, graph_info=info)


def _train_fields(name: str, cfg: ei.IGNNKConfig | ek.KITSConfig, fitted: ei.FittedIGNNK | ek.FittedKITS
                  ) -> dict[str, object]:
    """train.csv fields of a fitted adapter model: epochs, best epoch, V MAE, seconds and the scalar record."""
    info = fitted.info
    secs = [float(r["seconds"]) for r in info.curve]
    out: dict[str, object] = {
        "backbone": name, "epochs_max": int(cfg.epochs), "epochs_run": int(info.epochs_run),
        "best_epoch": int(info.best_epoch), "best_val_mae": float(info.best_val_mae),
        "val_mae_last": float(info.curve[-1]["val_mae"]) if info.curve else NAN, "train_seconds": float(info.seconds),
        "sec_per_epoch": float(np.mean(secs)) if secs else NAN, "stop_reason": str(info.stop_reason),
        "n_val_nodes": int(fitted.val_nodes.size), "val_nodes": ";".join(str(int(v)) for v in fitted.val_nodes),
        "n_val_blocks": len(info.val_starts), "train_segment_end": int(info.train_segment[1]),
    }
    done = {"epochs_run", "best_epoch", "best_val_mae", "seconds", "stop_reason", "curve", "val_starts",
            "train_segment"}
    for key, value in dataclasses.asdict(info).items():
        if key not in done and isinstance(value, (bool, int, float, str)):
            out[key] = value
    return out


# ----------------------------------------------------------------------------- deployment, blocks, KRG fits


@dataclass(frozen=True)
class Deployment:
    """One deployment of E5 (the same for every backbone and for uk_e5_simple).

    Attributes:
        dataset: Dataset name.
        scheme: Hold-out scheme.
        index: Deployment index.
        unobs: T (sorted).
        obs: O (sorted).
        frac: Target hold-out fraction.
        k_clusters: k-means clusters of a cluster hold-out (-1 otherwise).
        split: First step of the evaluation window; the train window is [0, split).
        ts_train: E7's train times (LR, semivariogram and sigma floor of KRG).
        cal_blocks: Sorted starts of the calibration blocks.
        test_blocks: Sorted starts of the test blocks.
        ts_cal: Steps of the calibration blocks, block after block.
        ts_test: Steps of the test blocks, block after block.
        graph: Inference graph O and T (sorted).
    """

    dataset: str
    scheme: str
    index: int
    unobs: np.ndarray
    obs: np.ndarray
    frac: float
    k_clusters: int
    split: int
    ts_train: np.ndarray
    cal_blocks: np.ndarray
    test_blocks: np.ndarray
    ts_cal: np.ndarray
    ts_test: np.ndarray
    graph: np.ndarray

    @property
    def parts(self) -> tuple[str, str, int]:
        """(dataset, scheme, deployment), the parts of every seed."""
        return (self.dataset, self.scheme, self.index)


def deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config) -> Deployment:
    """T, O (E7's), the blocks and times (uk_e5_simple) and the inference graph of deployment i.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings.

    Returns:
        The Deployment.

    Raises:
        ValueError: If the scheme is unknown or too few blocks are usable.
    """
    unobs, obs, frac, kc = ec.deployment(ds, scheme, i, cfg)
    cal, test = simple.e5_blocks(ds, obs, scheme, i)
    return Deployment(
        dataset=ds.name, scheme=scheme, index=int(i), unobs=unobs, obs=obs, frac=float(frac), k_clusters=int(kc),
        split=simple.eval_split(ds), ts_train=simple.e7_train_times(ds, obs, scheme, i, cfg), cal_blocks=cal,
        test_blocks=test, ts_cal=simple.block_steps(cal).ravel(), ts_test=simple.block_steps(test).ravel(),
        graph=np.union1d(obs, unobs),
    )


@dataclass(frozen=True)
class KrigFits:
    """E7's fits of a deployment that KRG needs (to score KRG on the backbone's test pairs).

    Attributes:
        beta: LR coefficients (predict_static needs them).
        cov: Local semivariogram fit.
        vario: Its empirical semivariogram.
        eps: Floor of sigma_hat.
    """

    beta: np.ndarray
    cov: ec.CovParams
    vario: ec.EmpiricalVariogram
    eps: float


def fit_krg(ds: Dataset, dep: Deployment, cfg: ec.E7Config) -> KrigFits:
    """LR, local semivariogram and sigma floor on E7's train times, as uk_e7.run_deployment.

    Args:
        ds: Dataset.
        dep: The deployment.
        cfg: E7 settings.

    Returns:
        KrigFits.
    """
    beta = ec.train_lr(ds, dep.obs, dep.ts_train, cfg, dep.parts)
    ev = ec.empirical_variogram(ds, dep.obs, dep.ts_train, cfg, "local")
    return KrigFits(beta=beta, cov=ec.fit_semivariogram(ev, ds.name), vario=ev,
                    eps=ec.sigma_floor(ds, dep.obs, dep.ts_train, cfg))


# ----------------------------------------------------------------------------- Gamma, matching, calibratability


@dataclass(frozen=True)
class GammaPrep:
    """Gamma, the matching and the geometric diagnostics of a deployment (as uk_e7.run_deployment; no readings of T).

    Attributes:
        masks: The 250 static masks.
        units: The pseudo-units.
        tg: Geometry of the targets.
        mt: Matches at depth max(K_U_GRID).
        dk: D_k at k_u = 100.
        tau: Two-sided threshold.
        ok_two_m: D_k <= tau.
        ok_two_pac: ok_two_m and m >= 9.
        one: One-sided calibratability.
        sep_idx: Separated PAC units (-1 padded).
        m_sep: Their number per target.
        n_dom: Dominance count.
        flagged: n_dom < m_min (the flag of the metrics).
        need: Sorted ids of the used pseudo-units (Ours-M at depth 200, PAC, separated).
        m_rows: Rows (in need) of the Ours-M units of every target.
        pac_rows: Rows of the PAC units (-1 padded).
        sep_rows: Rows of the separated units (-1 padded).
        a0_m: Influence overlap of the Ours-M units on the test steps.
        a0_pac: Influence overlap of the PAC units on the test steps.
        bm: Block m*.
        sec: Seconds of gamma_match, calibratability and geometry.
    """

    masks: ec.GammaMasks
    units: ec.PseudoUnits
    tg: ec.SiteGeometry
    mt: eo.Matches
    dk: np.ndarray
    tau: float
    ok_two_m: np.ndarray
    ok_two_pac: np.ndarray
    one: eo.OneSidedCalib
    sep_idx: np.ndarray
    m_sep: np.ndarray
    n_dom: np.ndarray
    flagged: np.ndarray
    need: np.ndarray
    m_rows: np.ndarray
    pac_rows: np.ndarray
    sep_rows: np.ndarray
    a0_m: np.ndarray
    a0_pac: np.ndarray
    bm: eo.BlockMStar
    sec: dict[str, float]


def _rows(row_of: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Map pseudo-unit ids (-1 padded) to residual rows, keeping -1 (uk_e7._rows)."""
    return np.where(idx >= 0, row_of[np.maximum(idx, 0)], -1)


def prepare_gamma(ds: Dataset, dep: Deployment, cfg: ec.E7Config) -> GammaPrep:
    """Gamma, matching, calibratability and diagnostics with the calls and seeds of uk_e7.run_deployment.

    Args:
        ds: Dataset.
        dep: The deployment.
        cfg: E7 settings (k_u = 100).

    Returns:
        GammaPrep.
    """
    sec: dict[str, float] = {}
    obs, unobs, parts = dep.obs, dep.unobs, dep.parts
    t0 = time.perf_counter()
    masks = ec.gamma_masks(ds, obs, cfg, parts)
    units = ec.pseudo_units(ds, obs, masks, cfg)
    tg = ec.target_geometry(ds, obs, unobs, cfg)
    st = eo.Standardizer.fit(units.phi_sph)
    z_pool, z_t = st.transform(units.phi_sph), st.transform(tg.phi_sph)
    mt = eo.match_targets(z_t, z_pool, units.sensor, dataclasses.replace(cfg, k_u=max(K_U_GRID)))
    dk = mt.m_dist[:, cfg.k_u - 1].copy() if mt.m_dist.shape[1] >= cfg.k_u else np.full(unobs.size, np.inf)
    seed_tau = stable_seed("e7-tau", *parts)
    tau = eo.calib_threshold(z_pool, units.mask, cfg, seed_tau)
    ok_two_m, ok_two_pac = eo.calibratable_flags(dataclasses.replace(mt, dk=dk), tau, cfg)
    sep_idx, m_sep = eo.separated_pac(mt, units.sensor, unobs, ds.dist, ds.r_sph, cfg.m_max)
    sec["gamma_match"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    one = eo.calibratable_flags_onesided(z_t, z_pool, units.mask, mt.m, cfg, seed_tau)
    n_dom = drv.dominance_count(tg.phi_sph, units.phi_sph, units.sensor)
    sec["calibratability"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    need = np.unique(np.concatenate([mt.m_idx.ravel(), mt.pac_idx[mt.pac_idx >= 0], sep_idx[sep_idx >= 0]]))
    row_of = np.full(len(units), -1, dtype=int)
    row_of[need] = np.arange(need.size)
    a0_m = eo.influence_overlap(ds, obs, unobs, mt.m_idx[:, :K_U_MAIN], units.sensor, dep.ts_test, cfg)
    a0_pac = eo.influence_overlap(ds, obs, unobs, mt.pac_idx, units.sensor, dep.ts_test, cfg)
    bm = eo.block_mstar(ds, obs, unobs, masks, cfg, ds.r_sph)
    sec["geometry"] = time.perf_counter() - t0
    return GammaPrep(
        masks=masks, units=units, tg=tg, mt=mt, dk=dk, tau=tau, ok_two_m=ok_two_m, ok_two_pac=ok_two_pac, one=one,
        sep_idx=sep_idx, m_sep=m_sep, n_dom=n_dom, flagged=n_dom < cfg.m_min, need=need, m_rows=row_of[mt.m_idx],
        pac_rows=_rows(row_of, mt.pac_idx), sep_rows=_rows(row_of, sep_idx), a0_m=a0_m, a0_pac=a0_pac, bm=bm,
        sec=sec,
    )


# ----------------------------------------------------------------------------- residuals of the backbone


@dataclass(frozen=True)
class DeepResiduals:
    """What the calibrators need from the backbone.

    Attributes:
        pools: {"a", "b", "c": ResidualPool} with preds {backbone: (N,)}; sigma NaN (abs scores only).
        units: Residuals of the used pseudo-units (rows in GammaPrep.need order, columns ts_cal; float32, NaN where a
            row does not count); sigma NaN.
        pred_t: (n_test_steps, |T|) predictions of T.
        keep: (n_test_steps, |T|) valid test pairs (reading of T valid and a reporting neighbour in O).
        sec: Seconds of pools, unit_residuals and targets.
    """

    pools: dict[str, ec.ResidualPool]
    units: ec.UnitResiduals
    pred_t: np.ndarray
    keep: np.ndarray
    sec: dict[str, float]


def _neighbour_ok(ds: Dataset, targets: np.ndarray, context: np.ndarray, steps: np.ndarray, k_search: int
                  ) -> np.ndarray:
    """E7's prediction-exists rule: one of the k_search nearest context sensors reports (StaticPredictions.ok).

    Args:
        ds: Dataset.
        targets: (n_t,) sensors.
        context: Their context sensors.
        steps: (n_s,) steps.
        k_search: Nearest context sensors searched.

    Returns:
        (n_s, n_t) bool.
    """
    tab = neighbour_table(ds.dist, np.asarray(targets, dtype=int), np.asarray(context, dtype=int), k_search)
    return ds.valid[np.asarray(steps)[:, None, None], tab.idx[None, :, :]].any(axis=2)


def _as_steps(pred: np.ndarray, n_blocks: int, h: int, n_targets: int, what: str) -> np.ndarray:
    """(n_blocks, h, n_targets) predictions as (n_blocks h, n_targets) float64, block after block.

    Raises:
        RuntimeError: If the shape is not the expected one.
    """
    a = np.asarray(pred, dtype=np.float64)
    if a.shape != (n_blocks, h, n_targets):
        raise RuntimeError(f"{what}: predictions of shape {a.shape}, expected {(n_blocks, h, n_targets)}")
    return a.reshape(n_blocks * h, n_targets)


def _check_finite(pred: np.ndarray, keep: np.ndarray, what: str) -> None:
    """Raise RuntimeError if a prediction of a counted row is not finite (a diverged backbone)."""
    bad = keep & ~np.isfinite(pred)
    if bad.any():
        raise RuntimeError(f"{what}: {int(bad.sum())} non-finite predictions on counted rows")


def _make_pool(
    name: str, backbone: str, cols: dict[str, list[np.ndarray]], mask_size: int, road: bool
) -> ec.ResidualPool:
    """ResidualPool from per-block row pieces (abs scores only: sigma NaN)."""
    cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}
    geo_s = cat["geo_s"].reshape(-1, 3)
    geo_r = cat["geo_r"].reshape(-1, 3) if road else None
    y = cat["y"].astype(np.float64)
    return ec.ResidualPool(
        name=name, loc=cat["loc"].astype(np.int64), t=cat["t"].astype(np.int64), y=y,
        preds={backbone: cat["pred"].astype(np.float64)}, sigma=np.full(y.size, np.nan),
        phi_sph=feature_transform(geo_s), phi_road=None if geo_r is None else feature_transform(geo_r),
        d1=geo_s[:, 0].copy(), d1_road=None if geo_r is None else geo_r[:, 0].copy(), mask_size=mask_size,
    )


def _block_mask_pool(
    ds: Dataset, dep: Deployment, predictor: GroupPredictor, name: str, size: int, seed: int, cfg: ec.E7Config
) -> ec.ResidualPool:
    """Pool a or c: one fresh random mask of `size` O sensors per calibration block, predicted from the rest of O.

    Args:
        ds: Dataset.
        dep: The deployment.
        predictor: The trained backbone.
        name: "a" or "c".
        size: Masked sensors per block.
        seed: Generator seed (one draw per block, in block order).
        cfg: E7 settings (k_search).

    Returns:
        The pool; rows block by block, step by step, masked sensor by sensor.
    """
    obs, h, n_b = dep.obs, predictor.h, dep.cal_blocks.size
    rng = np.random.default_rng(seed)
    masks = [np.sort(rng.choice(obs, size=size, replace=False)) for _ in range(n_b)]
    contexts = [np.setdiff1d(obs, m, assume_unique=True) for m in masks]
    preds = predictor.predict_groups(ds, dep.graph, contexts, masks, [dep.cal_blocks[b : b + 1] for b in range(n_b)])
    road = ds.road is not None
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("loc", "t", "y", "pred", "geo_s", "geo_r")}
    for b in range(n_b):
        steps = dep.cal_blocks[b] + np.arange(h, dtype=np.int64)
        m, ctx = masks[b], contexts[b]
        keep = _neighbour_ok(ds, m, ctx, steps, cfg.k_search) & ds.valid[steps][:, m]
        pred = _as_steps(preds[b], 1, h, m.size, f"pool {name}")
        _check_finite(pred, keep, f"pool {name}")
        shape = keep.shape
        cols["loc"].append(np.broadcast_to(m[None, :], shape)[keep])
        cols["t"].append(np.broadcast_to(steps[:, None], shape)[keep])
        cols["y"].append(ds.values[steps][:, m][keep])
        cols["pred"].append(pred[keep])
        geo = geometry(ds.dist[np.ix_(m, ctx)], ds.r_sph)
        cols["geo_s"].append(np.broadcast_to(geo[None], shape + (3,))[keep])
        if road:
            geo_r = geometry(ds.road[np.ix_(m, ctx)], ds.r_road)
            cols["geo_r"].append(np.broadcast_to(geo_r[None], shape + (3,))[keep])
    return _make_pool(name, predictor.name, cols, size, road)


def _loo_pool(ds: Dataset, dep: Deployment, predictor: GroupPredictor, cfg: ec.E7Config) -> ec.ResidualPool:
    """Pool b: every O sensor predicted from all other O sensors on every calibration block (rows as e7 scp_pools).

    Args:
        ds: Dataset.
        dep: The deployment.
        predictor: The trained backbone.
        cfg: E7 settings (k_search).

    Returns:
        The pool; rows step by step, O sensor by O sensor (e7_common.scp_pools' order).
    """
    obs, ts, h = dep.obs, dep.ts_cal, predictor.h
    n_o = obs.size
    contexts = [np.delete(obs, j) for j in range(n_o)]
    preds = predictor.predict_groups(ds, dep.graph, contexts, [obs[j : j + 1] for j in range(n_o)], dep.cal_blocks)
    pred = np.concatenate([_as_steps(p, dep.cal_blocks.size, h, 1, "pool b") for p in preds], axis=1)
    tab = static_table(ds.dist, obs, cfg.k_search, exclude_self=True)
    keep = ds.valid[ts[:, None, None], tab.idx[None, :, :]].any(axis=2) & ds.valid[ts][:, obs]
    _check_finite(pred, keep, "pool b")
    shape = keep.shape
    road = ds.road is not None
    d_oo = ds.dist[np.ix_(obs, obs)].copy()
    np.fill_diagonal(d_oo, np.inf)
    cols: dict[str, list[np.ndarray]] = {
        "loc": [np.broadcast_to(obs[None, :], shape)[keep]], "t": [np.broadcast_to(ts[:, None], shape)[keep]],
        "y": [ds.values[ts][:, obs][keep]], "pred": [pred[keep]],
        "geo_s": [np.broadcast_to(geometry(d_oo, ds.r_sph)[None], shape + (3,))[keep]], "geo_r": [],
    }
    if road:
        r_oo = ds.road[np.ix_(obs, obs)].copy()
        np.fill_diagonal(r_oo, np.inf)
        cols["geo_r"].append(np.broadcast_to(geometry(r_oo, ds.r_road)[None], shape + (3,))[keep])
    return _make_pool("b", predictor.name, cols, 1, road)


def _unit_residuals(
    ds: Dataset, dep: Deployment, gp: GammaPrep, predictor: GroupPredictor, cfg: ec.E7Config
) -> ec.UnitResiduals:
    """Residuals of the used pseudo-units on the calibration blocks: one group per mask, context O minus M_k.

    Args:
        ds: Dataset.
        dep: The deployment.
        gp: Gamma and the used units.
        predictor: The trained backbone.
        cfg: E7 settings (k_search).

    Returns:
        UnitResiduals with rows in gp.need order (float32 as e7_common.unit_residuals, NaN where a row does not count).
    """
    ts, h = dep.ts_cal, predictor.h
    sensor_all, mask_all = ec.unit_index(gp.masks)
    uid = gp.need
    unit_mask = mask_all[uid]
    ks = np.unique(unit_mask)
    rows_of = [np.flatnonzero(unit_mask == k) for k in ks]
    contexts = [np.setdiff1d(dep.obs, gp.masks.masks[k], assume_unique=True) for k in ks]
    targets = [sensor_all[uid[r]] for r in rows_of]
    preds = predictor.predict_groups(ds, dep.graph, contexts, targets, dep.cal_blocks) if ks.size else []
    res = np.full((uid.size, ts.size), np.nan, dtype=np.float32)
    for g, rows in enumerate(rows_of):
        tgt = targets[g]
        pred = _as_steps(preds[g], dep.cal_blocks.size, h, tgt.size, "Gamma")
        keep = _neighbour_ok(ds, tgt, contexts[g], ts, cfg.k_search) & ds.valid[ts][:, tgt]
        _check_finite(pred, keep, "Gamma")
        res[rows] = np.where(keep, np.abs(ds.values[ts][:, tgt] - pred), np.nan).T
    return ec.UnitResiduals(residuals={predictor.name: res}, sigma=np.full(res.shape, np.nan, dtype=np.float32))


def deep_residuals(
    ds: Dataset, dep: Deployment, gp: GammaPrep, predictor: GroupPredictor, cfg: ec.E7Config
) -> DeepResiduals:
    """Pools a, b, c, the used pseudo-units and T, all predicted by the backbone (module docstring, item 2).

    Args:
        ds: Dataset.
        dep: The deployment.
        gp: Gamma and the used units.
        predictor: The trained backbone.
        cfg: E7 settings (k_search, mask fraction of pool a).

    Returns:
        DeepResiduals.

    Raises:
        ValueError: If the predictor's window is not the block length.
        RuntimeError: On predictions of a wrong shape or non-finite predictions of counted rows.
    """
    if predictor.h != simple.BLOCK_H:
        raise ValueError(f"{predictor.name}: window {predictor.h} differs from the block length {simple.BLOCK_H}")
    sec: dict[str, float] = {}
    n = ds.values.shape[1]
    obs, unobs = dep.obs, dep.unobs
    t0 = time.perf_counter()
    size_a = max(1, round(cfg.gate1.mask_frac * obs.size))
    size_c = max(1, round(unobs.size / n * obs.size))
    pools = {
        "a": _block_mask_pool(ds, dep, predictor, "a", size_a, stable_seed("e5-scp-a", *dep.parts), cfg),
        "b": _loo_pool(ds, dep, predictor, cfg),
        "c": _block_mask_pool(ds, dep, predictor, "c", size_c, stable_seed("e5-scp-c", *dep.parts), cfg),
    }
    sec["pools"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    units = _unit_residuals(ds, dep, gp, predictor, cfg)
    sec["unit_residuals"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = predictor.predict_groups(ds, dep.graph, [obs], [unobs], dep.test_blocks)
    pred_t = _as_steps(out[0], dep.test_blocks.size, predictor.h, unobs.size, "T")
    keep = _neighbour_ok(ds, unobs, obs, dep.ts_test, cfg.k_search) & ds.valid[dep.ts_test][:, unobs]
    _check_finite(pred_t, keep, "T")
    sec["targets"] = time.perf_counter() - t0
    return DeepResiduals(pools=pools, units=units, pred_t=pred_t, keep=keep, sec=sec)


# ----------------------------------------------------------------------------- calibrators


def halfwidths(
    ds: Dataset, dep: Deployment, gp: GammaPrep, res: DeepResiduals, name: str, cfg: ec.E7Config
) -> tuple[dict[HalfKey, np.ndarray], dict[HalfKey, float], dict[str, float]]:
    """Half-widths of every method (abs scores) with the calls and seeds of uk_e7.run_deployment.

    Args:
        ds: Dataset.
        dep: The deployment.
        gp: Gamma and the matching.
        res: Residuals of the backbone.
        name: Predictor name (the backbone).
        cfg: E7 settings.

    Returns:
        (q, seconds, bandwidths): q[(name, method, "abs")] is the (|T|,) half-width per target in METHODS order;
        the seconds of every method (its share of shared steps included); the GeoCP bandwidths and the grid unit.
    """
    obs, unobs, nt = dep.obs, dep.unobs, dep.unobs.size
    q: dict[HalfKey, np.ndarray] = {}
    sec_m: dict[HalfKey, float] = {}

    def put(method: str, value: np.ndarray | float, t_start: float, extra: float = 0.0) -> None:
        """Store one method's half-widths and its seconds since t_start plus its share of shared steps."""
        key = (name, method, SCORE)
        q[key] = np.broadcast_to(np.asarray(value, dtype=np.float64), (nt,)).copy()
        sec_m[key] = extra + time.perf_counter() - t_start

    pos_in_o = np.full(ds.dist.shape[0], -1, dtype=int)
    pos_in_o[obs] = np.arange(obs.size)
    pool_a = res.pools["a"]
    loc_a = pos_in_o[pool_a.loc]
    d_oo = ds.dist[np.ix_(obs, obs)]
    dist_to = ds.dist[np.ix_(unobs, obs)]
    nn_median = float(np.median((d_oo + np.diag(np.full(obs.size, np.inf))).min(axis=1)))
    cv_rng = np.random.default_rng(stable_seed("e7-geocp-cv", *dep.parts))
    cv_idx = np.sort(cv_rng.choice(len(pool_a), size=min(GEOCP_CV_SAMPLES, len(pool_a)), replace=False))
    seed_cl = stable_seed("e7-clustercp", *dep.parts) % 2**31
    s_pool = pool_a.scores(name, SCORE)
    t = time.perf_counter()
    put("scp_a", split_conformal_q(s_pool, cfg.alpha), t)
    t = time.perf_counter()
    put("omnist", eop.omnist_mondrian(s_pool, pool_a.d1, gp.tg.d1, cfg.alpha).half, t)
    t = time.perf_counter()
    put("clustercp", eop.cluster_cp(s_pool, loc_a, ds.xy[obs], ds.xy[unobs], cfg.alpha, seed=seed_cl).half, t)
    for pool in ("b", "c"):
        t = time.perf_counter()
        put(f"scp_{pool}", split_conformal_q(res.pools[pool].scores(name, SCORE), cfg.alpha), t)
    t = time.perf_counter()
    chosen, _grid = eop.geocp_select_bandwidth(s_pool[cv_idx], loc_a[cv_idx], d_oo, nn_median, cfg.alpha)
    t_cv = time.perf_counter() - t
    bandwidths: dict[str, float] = {"nn_median_km": nn_median}
    geo: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for method, variant, slot in (("geocp_alg1", "geocp", 0), ("geocp_atom", "geocp_atom", 1)):
        bw = chosen[variant]
        bandwidths[f"{variant}_bw_{name}"] = bw
        t = time.perf_counter()
        if bw not in geo:
            geo[bw] = eop.geocp_halfwidths(s_pool, loc_a, dist_to, bw, cfg.alpha)
        put(method, geo[bw][slot], t, extra=t_cv)
    t = time.perf_counter()
    s_units = np.sort(res.units.scores(name, SCORE), axis=1)  # NaN last; sorted rows pool faster, same q
    q_units = np.asarray(eo.needed_halfwidth(s_units, cfg.alpha), dtype=np.float64)
    t_prep = time.perf_counter() - t
    for k in K_U_GRID:
        t = time.perf_counter()
        put("ours_m" if k == K_U_MAIN else f"ours_m{k}", eo.ours_m_batch(s_units, gp.m_rows[:, :k], cfg.alpha), t,
            extra=t_prep)
    t = time.perf_counter()
    put("ours_pac", eo.ours_pac_batch(q_units, gp.pac_rows, cfg.delta), t, extra=t_prep)
    t = time.perf_counter()
    put("ours_pac_sep", eo.ours_pac_batch(q_units, gp.sep_rows, cfg.delta), t, extra=t_prep)
    return q, sec_m, bandwidths


# ----------------------------------------------------------------------------- one deployment


@dataclass(frozen=True)
class E5Result:
    """Outputs of one deployment, and its intermediate pieces (for the tests; the main loop keeps only the rows).

    Attributes:
        metrics: One dict per method (metrics.csv).
        sites: One row per target (sites.csv).
        deploy: The deployment row (deploy.csv).
        train: The train.csv row.
        q: Half-width per target of every (predictor, method, score).
        dep: The deployment.
        gamma: Gamma and the matching.
        residuals: The backbone's residuals and T predictions.
    """

    metrics: list[dict[str, object]]
    sites: pd.DataFrame
    deploy: dict[str, object]
    train: dict[str, object]
    q: dict[HalfKey, np.ndarray]
    dep: Deployment
    gamma: GammaPrep
    residuals: DeepResiduals


def _median(x: np.ndarray) -> float:
    """Median of the finite values (NaN if none)."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.median(x[np.isfinite(x)])) if np.isfinite(x).any() else NAN


def run_deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, backbone: Backbone) -> E5Result:
    """One deployment: train, residuals, every method, the metrics and the rows of the four tables.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings (k_u = 100).
        backbone: Trains the predictor (AdapterBackbone; a stub in the tests).

    Returns:
        E5Result.

    Raises:
        e5_kits.VirtualNodeError: Where KITS's official assert fires (before Gamma is built).
        ValueError, RuntimeError, IndexError, numpy.linalg.LinAlgError: On a failed step.
    """
    sec: dict[str, float] = {}
    t_all = time.perf_counter()
    load1 = os.getloadavg()[0]
    dep = deployment(ds, scheme, i, cfg)
    t0 = time.perf_counter()
    predictor, train = backbone.fit(ds, dep)
    sec["train"] = time.perf_counter() - t0
    name = predictor.name
    t0 = time.perf_counter()
    kf = fit_krg(ds, dep, cfg)
    sec["fit"] = time.perf_counter() - t0
    gp = prepare_gamma(ds, dep, cfg)
    sec.update(gp.sec)
    res = deep_residuals(ds, dep, gp, predictor, cfg)
    sec.update(res.sec)
    t0 = time.perf_counter()
    q, sec_m, bandwidths = halfwidths(ds, dep, gp, res, name, cfg)
    sec["intervals"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    unobs, keep = dep.unobs, res.keep
    y_t = ds.values[dep.ts_test][:, unobs]
    valid_t = ds.valid[dep.ts_test][:, unobs]
    abs_t = np.abs(y_t - res.pred_t)
    metrics: list[dict[str, object]] = []
    loc_cols: dict[str, np.ndarray] = {}
    for (p, method, score), qq in q.items():
        hw = np.broadcast_to(qq[None, :], keep.shape)
        m, loc_cov = drv.evaluate(abs_t, keep, hw, cfg.alpha, gp.flagged)
        metrics.append({"dataset": ds.name, "scheme": scheme, "deploy": i, "predictor": p, "method": method,
                        "score": score, **m, "q_median": float(np.median(qq)),
                        "share_targets_inf": float(np.mean(np.isinf(qq))), "sec_method": sec_m[(p, method, score)]})
        loc_cols[f"cov__{p}__{method}__{score}"] = loc_cov
    sp = ec.predict_static(ds, unobs, dep.obs, dep.ts_test, cfg, kf.beta, kf.cov, eps=kf.eps)
    if not np.array_equal(sp.ok & valid_t, keep):
        logger.warning("%s %s #%d: E7's valid test pairs differ from the driver's (%d / %d)", ds.name, scheme, i,
                       int((sp.ok & valid_t).sum()), int(keep.sum()))
    mae = float(abs_t[keep].mean()) if keep.any() else NAN
    mae_krg = float(np.abs(y_t - sp.preds["krg"])[keep].mean()) if keep.any() else NAN
    sec["evaluate"] = time.perf_counter() - t0
    sec["total"] = time.perf_counter() - t_all

    mt, tg, one = gp.mt, gp.tg, gp.one
    small = ec.MASK_TYPES.index("small")
    sites = pd.DataFrame({
        "dataset": ds.name, "scheme": scheme, "deploy": i, "sensor": unobs, "x_km": ds.xy[unobs, 0],
        "y_km": ds.xy[unobs, 1], "d1_km": tg.d1, "log_d1": tg.phi_sph[:, 0], "log_d5": tg.phi_sph[:, 1],
        "n_r": tg.phi_sph[:, 2], "n_dom": gp.n_dom, "flag": gp.flagged, "D1": mt.d1, "Dk": gp.dk,
        "flag_two_m": ~gp.ok_two_m, "flag_two_pac": ~gp.ok_two_pac, "D1_plus": one.d1_plus, "Dk_plus": one.dk_plus,
        "flag_tauplus_m": ~one.ok_m, "flag_tauplus_pac": ~one.ok_pac, "m": mt.m, "m_sep": gp.m_sep, "a0_m": gp.a0_m,
        "a0_pac": gp.a0_pac, "n_pairs": keep.sum(axis=0), **loc_cols,
    })
    ev = kf.vario
    deploy: dict[str, object] = {
        "dataset": ds.name, "scheme": scheme, "deploy": i, "n_sensors": int(ds.values.shape[1]),
        "n_unobserved": int(unobs.size), "n_observed": int(dep.obs.size), "frac_target": dep.frac,
        "k_clusters": dep.k_clusters, "n_cal_t": int(dep.ts_cal.size), "n_test_t": int(dep.ts_test.size),
        "n_cal_blocks": int(dep.cal_blocks.size), "n_test_blocks": int(dep.test_blocks.size),
        "blocks_cal": ";".join(str(int(b)) for b in dep.cal_blocks),
        "blocks_test": ";".join(str(int(b)) for b in dep.test_blocks), "n_test_pairs": int(keep.sum()),
        "sigma2": kf.cov.sigma2, "phi_km": kf.cov.phi_km, "tau2": kf.cov.tau2, "vario_max_lag": ev.max_lag,
        "vario_bins_kept": int(ev.h.size), "eps": kf.eps, **{f"n_pool_{k}": len(v) for k, v in res.pools.items()},
        "n_gamma": len(gp.masks), "n_units": len(gp.units), "n_units_used": int(gp.need.size),
        "n_small_units_used": int(np.sum(gp.units.mtype[gp.need] == small)), "k_u": cfg.k_u,
        "n_dom_median": float(np.median(gp.n_dom)), "n_flag": int(gp.flagged.sum()),
        "share_flag": float(np.mean(gp.flagged)), "tau": gp.tau, "dk_median": float(np.median(gp.dk)),
        "share_flag_two_m": float(np.mean(~gp.ok_two_m)), "share_flag_two_pac": float(np.mean(~gp.ok_two_pac)),
        "tau_plus": one.tau_plus, "dk_plus_median": float(np.median(one.dk_plus)),
        "share_flag_tauplus_m": float(np.mean(~one.ok_m)), "share_flag_tauplus_pac": float(np.mean(~one.ok_pac)),
        "m_median": float(np.median(mt.m)), "share_m_below_min": float(np.mean(mt.m < cfg.m_min)),
        "d_sep_km": ds.r_sph, "m_sep_median": float(np.median(gp.m_sep)),
        "share_m_sep_below_min": float(np.mean(gp.m_sep < cfg.m_min)), "a0_m_median": _median(gp.a0_m),
        "a0_pac_median": _median(gp.a0_pac), "block_m_star": gp.bm.m_star, "block_n_within_h": gp.bm.n_within_h,
        "block_nearest": gp.bm.nearest, **bandwidths, "variants": False, f"mae_{name}": mae, "mae_krg": mae_krg,
        "load1_start": load1, **{f"sec_{k}": sec.get(k, 0.0) for k in STAGES},
    }
    train_row: dict[str, object] = {"dataset": ds.name, "scheme": scheme, "deploy": i, **train, "mae_t": mae,
                                    "mae_t_krg": mae_krg, "n_pairs_t": int(keep.sum()),
                                    "n_pairs_t_valid": int(valid_t.sum())}

    def cov_of(method: str) -> float:
        return next(float(r["cov"]) for r in metrics if r["method"] == method)

    logger.info(
        "%s %s #%d %s |T|=%d |O|=%d flagged %d | cov SCP-a %.3f SCP-b %.3f GeoCP %.3f OmniST %.3f Ours-M %.3f "
        "PAC %.3f | T MAE %.3f (KRG %.3f) | %.1fs (train %.1f, pools %.1f, units %.1f)",
        ds.name, scheme, i, name, unobs.size, dep.obs.size, int(gp.flagged.sum()),
        *(cov_of(m) for m in ("scp_a", "scp_b", "geocp_alg1", "omnist", "ours_m", "ours_pac")), mae, mae_krg,
        sec["total"], sec["train"], sec["pools"], sec["unit_residuals"],
    )
    return E5Result(metrics=metrics, sites=sites, deploy=deploy, train=train_row, q=q, dep=dep, gamma=gp,
                    residuals=res)


# ----------------------------------------------------------------------------- outputs


def _write_csv(df: pd.DataFrame, path: Path, float_format: str | None = None) -> None:
    """Write df without index to path.tmp, then rename it to path (an interrupted write leaves the old file)."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, float_format=float_format)
    os.replace(tmp, path)


def write_outputs(
    out_dir: Path, frames: dict[str, list[pd.DataFrame]], failures: list[dict[str, object]]
) -> None:
    """Rewrite failures.csv, metrics.csv, sites.csv, train.csv and deploy.csv (last) from everything done so far.

    failures.csv is written when there is a failure or the file exists (so failures resolved by --resume leave it).

    Args:
        out_dir: Output directory.
        frames: {table: frames} for metrics, sites, train and deploy.
        failures: One dict per failed deployment.
    """
    path = out_dir / "failures.csv"
    if failures or path.exists():
        cols = ["dataset", "scheme", "deploy", "backbone", "reason", "error"]
        _write_csv(pd.DataFrame(failures) if failures else pd.DataFrame(columns=cols), path)
    for name in TABLES:  # deploy last: it marks what is done
        if frames[name]:
            _write_csv(pd.concat(frames[name], ignore_index=True), out_dir / f"{name}.csv",
                       float_format="%.6g" if name == "sites" else None)


def _sha256(path: Path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment(data_dir: Path, names: list[str]) -> dict[str, object]:
    """Versions, threads, environment variables and sha256 of the inputs (data and road csv) and of the code."""
    inputs: dict[str, str] = {}
    paths = [data_dir / "clean" / "aqi36.npz"] if any(n.startswith("aqi") for n in names) else []  # sigma of W
    for name in names:
        paths += [data_dir / "clean" / f"{name}.npz", data_dir / "clean" / f"{name}_road.npz"]
        if name in ek.ROAD_CSV:
            paths.append(data_dir.joinpath(*ek.ROAD_CSV[name]))
    for path in paths:
        if path.exists():
            inputs[str(path.relative_to(data_dir))] = _sha256(path)
    code_dir = Path(__file__).resolve().parent
    pools = [{k: d.get(k) for k in ("user_api", "internal_api", "num_threads", "version")} for d in threadpool_info()]
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "threadpools": pools, "env": {k: os.environ.get(k) for k in ENV_THREADS}, "input_sha256": inputs,
        "code_sha256": {f: _sha256(code_dir / f) for f in dict.fromkeys(CODE_FILES) if (code_dir / f).exists()},
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True, choices=DATASETS)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--deploy-start", type=int, default=0)
    parser.add_argument("--deploy-end", type=int, required=True, help="exclusive")
    parser.add_argument("--epochs", type=int, default=None, help="epochs instead of the official number (tests)")
    parser.add_argument("--threads", type=int, default=1, help="torch.set_num_threads (IGNNK always uses 1)")
    parser.add_argument("--resume", action="store_true",
                        help="allow an existing --out-dir; skip the deployments in deploy.csv and the kits_virtual_nodes "
                             "failures")
    args = parser.parse_args(argv)
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if not 0 <= args.deploy_start < args.deploy_end:
        parser.error("need 0 <= --deploy-start < --deploy-end")
    return args


def _key(row: dict[str, Any]) -> tuple[str, str, int]:
    """(dataset, scheme, deploy) of a row (a failure dict or a failures.csv record)."""
    return (str(row["dataset"]), str(row["scheme"]), int(row["deploy"]))


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, run every deployment with the backbone and rewrite the outputs (module docstring).

    Args:
        argv: Arguments (default sys.argv[1:]).
    """
    args = _parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    torch.set_num_threads(args.threads)
    cfg = dataclasses.replace(ec.E7Config(), k_u=K_U_MAIN)
    command = " ".join(f"{k}={os.environ.get(k)}" for k in ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    frames: dict[str, list[pd.DataFrame]] = {name: [] for name in TABLES}
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    skip: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        old_dep = pd.read_csv(args.out_dir / "deploy.csv")
        done = {(str(r.dataset), str(r.scheme), int(r.deploy)) for r in old_dep.itertuples()}
        for name in ("metrics", "sites", "train"):
            path = args.out_dir / f"{name}.csv"
            if path.exists():
                frames[name].append(drv.keep_done(pd.read_csv(path), done))
        frames["deploy"].append(old_dep)
    if args.resume and (args.out_dir / "failures.csv").exists():
        old_fail = pd.read_csv(args.out_dir / "failures.csv")
        for row in old_fail.to_dict("records"):
            if row.get("reason") == REASON_VIRTUAL and _key(row) not in done:
                failures.append(row)
                skip.add(_key(row))
    if args.resume:
        logger.info("resume: %d deployments done, %d kits_virtual_nodes failures skipped in %s", len(done), len(skip),
                    args.out_dir)
    backbones = {name: make_backbone(args.backbone, args.data_dir, name, args.epochs) for name in args.datasets}
    snapshot = {
        "config": dataclasses.asdict(cfg),
        "e5": {"design": "plan/E5_design.md section 6 (2026-11-10)", "backbone": args.backbone, "score": SCORE,
               "methods": list(METHODS), "block_h": simple.BLOCK_H, "n_cal_blocks": simple.N_CAL_BLOCKS,
               "n_test_blocks": simple.N_TEST_BLOCKS, "step_min_valid": simple.STEP_MIN_VALID,
               "block_min_steps": simple.BLOCK_MIN_STEPS, "k_u_grid": list(K_U_GRID), "k_u_main": K_U_MAIN,
               "n_dom_min": cfg.m_min, "geocp_cv_samples": GEOCP_CV_SAMPLES,
               "seeds": {"blocks": "e5-blocks", "pool_a": "e5-scp-a", "pool_c": "e5-scp-c",
                         "val": f"e5-{args.backbone}-val", "train": f"e5-{args.backbone}-train",
                         "reused": "e7-lr, e7-gamma, e7-gamma-kmeans, e7-tau, e7-geocp-cv, e7-clustercp"},
               "valid_row_rule": "reading valid and one of the k_search nearest context sensors reporting (E7's ok)",
               "d1_rule": "distance to the nearest context sensor, whatever the readings at that step (as E7)"},
        "backbones": {name: bb.describe() for name, bb in backbones.items()},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items()},
        "argv": sys.argv, "command": command, "environment": _environment(args.data_dir, args.datasets),
    }
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():  # only with --resume: keep the first run's snapshot
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(snapshot, indent=2, default=str))
    logger.info("E5 %s -> %s; datasets %s; schemes %s; deployments %d..%d; epochs %s", args.backbone, args.out_dir,
                args.datasets, args.schemes, args.deploy_start, args.deploy_end - 1,
                "official" if args.epochs is None else args.epochs)
    for name in args.datasets:
        ds = ec.load(args.data_dir, name, cfg)
        backbone = backbones[name]
        logger.info("%s loaded: steps=%d sensors=%d", name, *ds.values.shape)
        for scheme in args.schemes:
            last_write = time.monotonic()
            for i in range(args.deploy_start, args.deploy_end):
                key = (name, scheme, i)
                if key in done or key in skip:
                    continue
                try:
                    res = run_deployment(ds, scheme, i, cfg, backbone)
                except ek.VirtualNodeError as exc:
                    logger.warning("%s %s #%d: %s stopped at the official assert; recorded as %s (%s)", name, scheme, i,
                                   backbone.name, REASON_VIRTUAL, exc)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "backbone": backbone.name,
                                     "reason": REASON_VIRTUAL, "error": str(exc)})
                    skip.add(key)
                    continue
                except FAILURES as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "backbone": backbone.name,
                                     "reason": REASON_ERROR, "error": repr(exc)})
                    continue
                frames["metrics"].append(pd.DataFrame(res.metrics))
                frames["sites"].append(res.sites)
                frames["train"].append(pd.DataFrame([res.train]))
                frames["deploy"].append(pd.DataFrame([res.deploy]))
                done.add(key)
                failures = [f for f in failures if _key(f) not in done]
                if time.monotonic() - last_write >= FLUSH_SECONDS:
                    write_outputs(args.out_dir, frames, failures)
                    last_write = time.monotonic()
            write_outputs(args.out_dir, frames, failures)
        del ds
    logger.info("done: %d deployments, %d failures (%d %s) -> %s", len(done), len(failures),
                sum(f.get("reason") == REASON_VIRTUAL for f in failures), REASON_VIRTUAL, args.out_dir)


if __name__ == "__main__":
    main()
