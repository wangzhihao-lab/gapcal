"""E29: IGNNK as the predictor with the competitors that calibrate the predictor's residuals (plan/E28_E30_design.md 2).

Thin driver; no existing file is changed. Deployments, IGNNK set-up and seeds are those of E22 (plan/E20_design.md
3.1): AQS 2024 whole-state hold-outs (splits/e17_conf_y2024_fam, 46) and AURN 2024 whole-region hold-outs
(splits/e17_conf_aurn2024_fam, 12), code/e22_deep_conf.apply_patch (AQI training setting, W = exp(-d / 100 km)),
--fold-by mask. Per deployment:

1. E22 unchanged: code/e17_deep.run_deployment (inside e22_deep_conf.apply_patch) trains IGNNK once and writes its
   fourteen rows (GapCal = gam_t_global_f01, Split CP = loo_global_sc, ...). For the duration of the call three
   module attributes are wrapped (restored in finally) only to keep what they return or receive: e13_deep.train_backbone
   (the trained network), e13_deep.calibrate (geometry, time scheme, features, S_Gamma, S_LOO, abs_err, keep) and
   e12_ours.fit_scale (the raw-score scale of the e17 rows, the call with seed stable_seed("e12-gbm-raw", dataset,
   scheme, deployment, "ignnk")). Nothing they compute is changed, so the E22 rows are those of runs/e22_deep (the
   reproduction gate, `compare-e22`).
2. Extra forward passes of the same trained network (IGNNK is inductive: no retraining), all through
   e5_run.AdapterPredictor.predict_groups on the graph O and T, on E5's 24-step blocks (the TimeScheme of step 1):
   * pools a and c of E5 (e5_run._block_mask_pool, called as is: one fresh random round(0.2 |O|), resp.
     round(|T| / n |O|), subset of O per calibration block, seeds "e5-scp-a", "e5-scp-c"); sigma_hat of every pool
     row added here (E7's norm score: ddof-0 sd of the k = 5 nearest valid context readings among the k_search = 30
     nearest of that block's context, floored at eps = Geometry.eps; e7_common._static_sigma per block), the masks
     replayed from the same seed and the rows checked against the pool;
   * T on the test blocks from O (signed residuals for LSCP; their absolute values must equal E22's abs_err);
     sigma_hat of T (e7_common._static_sigma, context O, the test steps);
   * DM-Mask (uk_e7.cpmda_plan: radius levels = the 1/8..8/8 quantiles of d1(T, O), one mask per level and O sensor),
     each mask's own sensor from O minus the mask on CPMDA_BLOCKS = ceil(500 / 24) = 21 calibration blocks drawn
     with stable_seed("e29-cpmda-blocks", dataset, scheme, deployment) (E7 draws 500 calibration times; IGNNK predicts
     whole blocks, so whole blocks with about as many steps are drawn); uk_e7.cpmda_halfwidths;
   * LSCP-QR-D (uk_e7_heavy's lscp_jx_dist with HeavyConfig): training samples drawn by (sensor, calibration block)
     cell, not by (sensor, time) pair: the cells of O x calibration blocks with a counted leave-one-out pair, in a
     random order (seed stable_seed("e29-lscp-jx", dataset, scheme, deployment), also the forest seed), are taken
     until their counted pairs reach jx_n_train = 20,000; every counted pair of a taken cell is a sample (one
     forward window per cell and neighbour instead of one per pair). Response = signed leave-one-out residual of i
     (context O minus {i}); features = the double leave-one-out residuals (j from O minus {i, j}) of the first
     jx_k = 10 of the jx_k_search = 40 nearest other O sensors with a counted pair, plus their distances
     (uk_e7_heavy.double_loo_features' two passes and e7_opponents.neighbour_residual_features); a pair counts where
     the reading is valid and one of the k_search nearest sensors of the context reports (E7's rule). QRF with
     jx_n_trees = 100, leaves >= 10. Test features: the leave-one-out residuals of O on every test step (E7 used 500
     test times; here every test pair is scored, the same pairs as every other row).
3. Calibrators with the calls and seeds of uk_e7.run_deployment / uk_e7_heavy (predictor "ignnk"):
   scp_a and scp_a_norm (Split CP, random masks / Split CP (scaled)), scp_c (masks of the gap's share), geocp_alg1 and
   geocp_atom (bandwidth by leave-one-sensor-out CV on 5,000 pool-a residuals, "e7-geocp-cv"), clustercp and
   clustercp_norm ("e7-clustercp"), omnist and omnist_norm, condconf and condconf_norm (1,000 pool-a residuals
   stratified by time, "e7-condconf"), cpmda_radius (DM-Mask), lscp_jx_dist (LSCP-QR-D); and on the inputs of step 1
   with the expressions of code/e17_dev.py / code/e18_family.py: hcp_jk (HCP-R), gam_t_global_f01_gw (GapCal-RW),
   fam_pac_t (GapCal-R). Split CP (loo_global_sc) is E22's row. Norm half-widths are q sigma_hat_t(v)
   (e7_common.to_original_units). Every symmetric row is scored by e11_dev.evaluate on E22's abs_err and keep;
   LSCP-QR-D (asymmetric) by evaluate_interval (the same definitions on [pred + lo, pred + hi]).

Outputs (in --out-dir, as code/e17_deep.py: e10_local.write_outputs after every deployment, deploy.csv last; --resume
keeps the deployments of deploy.csv): targets.csv (e11_dev.TARGET_COLUMNS, base "ignnk", OUTPUT_VARIANTS: the 14 E22
rows then NEW_VARIANTS; kappa NaN for lscp_jx_dist), deploy.csv (E22's row plus the E29 records and seconds),
failures.csv, config.json (E22's snapshot under "e17deep", which code/e22_deep_conf.py check-graph reads, plus "e29").

Subcommands (from the project root; one process = one core):
    run          the driver (arguments of code/e17_deep.py run, --fold-by mask fixed by the job list);
    compare-e22  the gate: rows of GATE_VARIANTS (cov, width, is: relative difference <= 1e-9; n_pairs equal) of a
                 run against an E22 output directory; exit 0 when equal;
    check        one job's output: deployments, variants, row counts, failures, E22 rows against runs/e22_deep;
    make-jobs    the job list for cloud/run_pool_mem.py (58 jobs, one per deployment).
Run of one deployment (AURN 2024 #1000):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e29_ignnk_opp.py run --splits-dir splits/e17_conf_aurn2024_fam \
    --data-dir data_e17/aurn2024 --fold-by mask --out-dir runs/_e29_try_$STAMP --log-file runs/_e29_try_$STAMP/run.log \
    --datasets aurn_pm25 --schemes cluster --deploy-start 1000 --deploy-end 1001
Gate:
    .venv/bin/python -I code/e29_ignnk_opp.py compare-e22 --new runs/_e29_gate/aurn2024/aurn_pm25_cluster_1000_1001 \
    --old runs/e22_deep/aurn2024/aurn_pm25_cluster_1000_1001
Job list:
    .venv/bin/python -I code/e29_ignnk_opp.py make-jobs --out cloud_status/jobs_e29_ignnk_opp.txt

Backbone: `run` trains IGNNK through the E22 path (the gate needs it). The competitor layer
(residual_opponents) takes any e5_run.GroupPredictor (e5_run.AdapterPredictor wraps IGNNK and KITS) with an
e5_run.Deployment, eps, E22-style abs_err / keep and the leave-one-out counting rule, so another backbone can reuse it;
gamma_rows needs S_Gamma and the raw-score scale of the e17 rows.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import logging
import math
import shlex
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
for _p in (_CODE_DIR, _ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e5_ignnk as ei
import e5_run as e5r
import e7_common as ec
import e7_opponents as eop
import e7_ours as eo
import e10_local as e10
import e11_dev as e11
import e12_ours as e12
import e12_splits as es
import e13_deep as e13
import e17_deep as e17d
import e17_dev as e17
import e18_family as e18
import e22_deep_conf as edc
import uk_e5_simple as simple
import uk_e7 as drv
import uk_e7_heavy as heavy
from uk_core import neighbour_table, split_conformal_q
from uk_gate1 import Dataset, stable_seed, static_table

__all__ = ["BASE", "E22_VARIANTS", "GATE_VARIANTS", "LABELS", "NEW_VARIANTS", "OPP_VARIANTS", "OUTPUT_VARIANTS",
           "Captured", "Opponents", "capture_e22", "compare_e22", "e5_deployment", "evaluate_interval", "gamma_rows",
           "main", "residual_opponents", "run_deployment"]

logger = logging.getLogger(__name__)

BASE = "ignnk"
ALPHA = e11.ALPHA
NAN = float("nan")
E22_VARIANTS: tuple[str, ...] = tuple(e17d.OUTPUT_VARIANTS)
GATE_VARIANTS: tuple[str, ...] = ("gam_t_global_f01", "loo_global_sc")
GATE_COLUMNS: tuple[str, ...] = ("cov", "width", "is")
REL_TOL = 1e-9
# the opponents that calibrate the predictor's residuals (design 2), besides Split CP = loo_global_sc of E22
OPP_VARIANTS: tuple[str, ...] = ("scp_a_norm", "scp_a", "scp_c", "geocp_alg1", "geocp_atom", "clustercp",
                                 "clustercp_norm", "omnist", "omnist_norm", "condconf", "condconf_norm", "lscp_jx_dist",
                                 "cpmda_radius", "hcp_jk")
GAPCAL_VARIANTS: tuple[str, ...] = ("gam_t_global_f01_gw", "fam_pac_t")
NEW_VARIANTS: tuple[str, ...] = (*OPP_VARIANTS, *GAPCAL_VARIANTS)
OUTPUT_VARIANTS: tuple[str, ...] = (*E22_VARIANTS, *NEW_VARIANTS)
# paper names (supplement tab_tally.tex) and the code variant / score of the confirmation runs
LABELS: dict[str, tuple[str, str]] = {
    "gam_t_global_f01": ("GapCal", "gam_t_global_f01"),
    "loo_global_sc": ("Split CP", "scp_b/abs (here loo_global_sc of E22)"),
    "scp_a_norm": ("Split CP (scaled)", "scp_a/norm"),
    "scp_a": ("Split CP, random masks", "scp_a/abs"),
    "scp_c": ("Split CP, masks of the gap's share", "scp_c/abs"),
    "geocp_alg1": ("GeoCP", "geocp_alg1/abs"),
    "geocp_atom": ("GeoCP, weight at +inf", "geocp_atom/abs"),
    "clustercp": ("Cluster-aware CP", "clustercp/abs"),
    "clustercp_norm": ("Cluster-aware CP (scaled)", "clustercp/norm"),
    "omnist": ("OmniST-M", "omnist/abs"),
    "omnist_norm": ("OmniST-M (scaled)", "omnist/norm"),
    "condconf": ("Conditional CP", "condconf/abs"),
    "condconf_norm": ("Conditional CP (scaled)", "condconf/norm"),
    "lscp_jx_dist": ("LSCP-QR-D", "lscp_jx_dist/abs"),
    "cpmda_radius": ("DM-Mask", "cpmda_radius/abs"),
    "hcp_jk": ("HCP-R", "hcp_jk/abs"),
    "gam_t_global_f01_gw": ("GapCal-RW", "gam_t_global_f01_gw"),
    "fam_pac_t": ("GapCal-R", "fam_pac_t"),
}
HCFG = heavy.HeavyConfig()
CPMDA_BLOCKS = math.ceil(drv.CPMDA_TIMES / simple.BLOCK_H)  # 21 whole blocks for E7's 500 calibration times
GEOCP_CV_SAMPLES = drv.GEOCP_CV_SAMPLES
STAGES = ("pools", "targets", "simple_methods", "geocp", "condconf", "cpmda_fwd", "cpmda", "jx_fwd", "jx_test_fwd",
          "jx_fit", "gamma_rows", "evaluate", "total")
CODE_FILES = ("e29_ignnk_opp.py", "e5_run.py", "e7_opponents.py", "uk_e7.py", "uk_e7_heavy.py", "e18_family.py",
              "e22_deep_conf.py", *e17d.CODE_FILES)
TARGET_KEY = ["dataset", "scheme", "deploy", "sensor", "base", "variant"]
FOLD_BY = "mask"
SCHEME = "cluster"


# ----------------------------------------------------------------------------- capture of the E22 path


@dataclass(frozen=True)
class Captured:
    """What the E22 path of one deployment computed, kept for the extra rows.

    Attributes:
        model: The trained IGNNK (e13_deep.train_backbone's return value).
        geo: Geometry (e13_deep.calibrate's input).
        times: Time scheme (blocks).
        feats: Context features.
        scores: S_Gamma, S_LOO, abs_err, keep.
        raw: The raw-score scale of the e17 rows (e12_ours.fit_scale with seed "e12-gbm-raw").
    """

    model: ei.FittedIGNNK
    geo: e13.Geometry
    times: e13.TimeScheme
    feats: e13.Features
    scores: e13.BaseScores
    raw: e12.ScaleFit


@contextlib.contextmanager
def capture_e22(store: dict[str, list[object]]) -> Iterator[None]:
    """Keep the return values of e13_deep.train_backbone and e12_ours.fit_scale and the inputs of e13_deep.calibrate.

    Args:
        store: Filled with "model" (trained networks), "calibrate" ((geo, times, feats, scores) tuples) and "scale"
            ((seed, ScaleFit) pairs) in call order.

    Yields:
        None; the three attributes are restored on exit, also after an exception.
    """
    orig_train = e13.train_backbone
    orig_cal = e13.calibrate
    orig_scale = e12.fit_scale
    for k in ("model", "calibrate", "scale"):
        store.setdefault(k, [])

    def train_backbone(ds: Dataset, geo: e13.Geometry, bb: e13.Backbone) -> ei.FittedIGNNK:
        model = orig_train(ds, geo, bb)
        store["model"].append(model)
        return model

    def calibrate(ds: Dataset, geo: e13.Geometry, times: e13.TimeScheme, feats: e13.Features,
                  scores: e13.BaseScores, base: str) -> e13.Calibrated:
        store["calibrate"].append((geo, times, feats, scores))
        return orig_cal(ds, geo, times, feats, scores, base)

    def fit_scale(*args: object, **kwargs: object) -> e12.ScaleFit:
        res = orig_scale(*args, **kwargs)  # type: ignore[arg-type]
        seed = args[8] if len(args) > 8 else kwargs.get("seed")
        store["scale"].append((seed, res))
        return res

    e13.train_backbone = train_backbone
    e13.calibrate = calibrate
    e12.fit_scale = fit_scale
    try:
        yield
    finally:
        e13.train_backbone = orig_train
        e13.calibrate = orig_cal
        e12.fit_scale = orig_scale


def captured_of(store: dict[str, list[object]], key: tuple[str, str, int]) -> Captured:
    """The Captured of one deployment from a filled store.

    Raises:
        RuntimeError: If the network, the calibrate inputs or the raw-score scale were not seen exactly once.
    """
    name, sch, dep = key
    want = stable_seed("e12-gbm-raw", name, sch, dep, BASE)
    raws = [r for s, r in store["scale"] if s == want]
    if len(store["model"]) != 1 or len(store["calibrate"]) != 1 or len(raws) != 1:
        raise RuntimeError(f"{key}: captured {len(store['model'])} networks, {len(store['calibrate'])} calibrate "
                           f"inputs, {len(raws)} raw-score scales (expected one each)")
    geo, times, feats, scores = store["calibrate"][0]  # type: ignore[misc]
    return Captured(model=store["model"][0], geo=geo, times=times, feats=feats, scores=scores,  # type: ignore[arg-type]
                    raw=raws[0])  # type: ignore[arg-type]


def e5_deployment(ds: Dataset, geo: e13.Geometry, times: e13.TimeScheme) -> e5r.Deployment:
    """The e5_run.Deployment of an E13 geometry and block scheme (same T, O, blocks and steps).

    Raises:
        ValueError: If the time scheme is not the block scheme.
        RuntimeError: If e5_run.deployment would give other T, O or blocks.
    """
    if times.name != "blocks":
        raise ValueError("the IGNNK forward passes need the block scheme")
    name, scheme, i = geo.key
    dep = e5r.Deployment(dataset=name, scheme=scheme, index=int(i), unobs=geo.unobs, obs=geo.obs, frac=geo.frac,
                         k_clusters=geo.k_clusters, split=simple.eval_split(ds), ts_train=geo.ts_train,
                         cal_blocks=times.cal_blocks, test_blocks=times.test_blocks, ts_cal=times.ts_cal,
                         ts_test=times.ts_test, graph=np.union1d(geo.obs, geo.unobs))
    if not (np.array_equal(simple.block_steps(dep.cal_blocks).ravel(), dep.ts_cal)
            and np.array_equal(simple.block_steps(dep.test_blocks).ravel(), dep.ts_test)):
        raise RuntimeError(f"{geo.key}: block steps differ from the time scheme")
    return dep


# ----------------------------------------------------------------------------- forward passes of the trained network


def _replay_masks(obs: np.ndarray, size: int, seed: int, n_blocks: int) -> list[np.ndarray]:
    """The masks e5_run._block_mask_pool draws (same generator, one draw per block in block order)."""
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(obs, size=size, replace=False)) for _ in range(n_blocks)]


def pool_with_sigma(ds: Dataset, dep: e5r.Deployment, predictor: e5r.GroupPredictor, name: str, size: int, seed: int,
                    cfg: ec.E7Config, eps: float) -> ec.ResidualPool:
    """Pool a or c of e5_run._block_mask_pool (called as is) with sigma_hat of every row (E7's norm score).

    sigma_hat of a row (step t, masked sensor m of block b): ddof-0 sd of the k nearest valid readings among the
    k_search nearest sensors of the block's context O minus M_b, floored at eps (e7_common._static_sigma).

    Args:
        ds: Dataset.
        dep: The deployment.
        predictor: The trained backbone.
        name: "a" or "c".
        size: Masked sensors per block.
        seed: Generator seed of the masks.
        cfg: E7 settings.
        eps: Floor of sigma_hat.

    Returns:
        The pool of e5_run with sigma filled.

    Raises:
        RuntimeError: If the replayed rows differ from the pool's or a sigma_hat of a row is not finite.
    """
    pool = e5r._block_mask_pool(ds, dep, predictor, name, size, seed, cfg)
    h = predictor.h
    sig: list[np.ndarray] = []
    loc: list[np.ndarray] = []
    tt: list[np.ndarray] = []
    for b, m in enumerate(_replay_masks(dep.obs, size, seed, dep.cal_blocks.size)):
        ctx = np.setdiff1d(dep.obs, m, assume_unique=True)
        steps = dep.cal_blocks[b] + np.arange(h, dtype=np.int64)
        s, _knn = ec._static_sigma(ds, steps, neighbour_table(ds.dist, m, ctx, cfg.k_search), cfg, eps)
        keep = e5r._neighbour_ok(ds, m, ctx, steps, cfg.k_search) & ds.valid[steps][:, m]
        sig.append(s[keep])
        loc.append(np.broadcast_to(m[None, :], keep.shape)[keep])
        tt.append(np.broadcast_to(steps[:, None], keep.shape)[keep])
    sigma = np.concatenate(sig) if sig else np.zeros(0)
    if not (np.array_equal(np.concatenate(loc), pool.loc) and np.array_equal(np.concatenate(tt), pool.t)):
        raise RuntimeError(f"pool {name}: replayed masks give other rows than e5_run._block_mask_pool")
    if not np.isfinite(sigma).all():
        raise RuntimeError(f"pool {name}: non-finite sigma_hat on a counted row")
    return dataclasses.replace(pool, sigma=sigma.astype(np.float64))


def target_residuals(ds: Dataset, dep: e5r.Deployment, predictor: e5r.GroupPredictor, cfg: ec.E7Config, eps: float
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed residuals of T on the test blocks (from O), the counted pairs and sigma_hat of T.

    Returns:
        (resid (n_test, n_t) y - prediction, NaN where not counted; keep; sigma (n_test, n_t), NaN where not counted).
    """
    obs, unobs, h = dep.obs, dep.unobs, predictor.h
    out = predictor.predict_groups(ds, dep.graph, [obs], [unobs], dep.test_blocks)
    pred = e5r._as_steps(out[0], dep.test_blocks.size, h, unobs.size, "T")
    keep = e5r._neighbour_ok(ds, unobs, obs, dep.ts_test, cfg.k_search) & ds.valid[dep.ts_test][:, unobs]
    e5r._check_finite(pred, keep, "T")
    resid = np.where(keep, ds.values[dep.ts_test][:, unobs].astype(np.float64) - pred, np.nan)
    sigma, _knn = ec._static_sigma(ds, dep.ts_test, neighbour_table(ds.dist, unobs, obs, cfg.k_search), cfg, eps)
    return resid, keep, sigma


def loo_counted(ds: Dataset, obs: np.ndarray, ts: np.ndarray, cfg: ec.E7Config) -> np.ndarray:
    """(n_steps, |O|) counted leave-one-out pairs: reading valid and one of the k_search nearest other O sensors reports
    (e5_run._loo_pool's and e13_deep.mask_scores' rule)."""
    tab = static_table(ds.dist, obs, cfg.k_search, exclude_self=True)
    return ds.valid[ts[:, None, None], tab.idx[None, :, :]].any(axis=2) & ds.valid[ts][:, obs]


def loo_signed(ds: Dataset, dep: e5r.Deployment, predictor: e5r.GroupPredictor, blocks: np.ndarray,
               cfg: ec.E7Config) -> np.ndarray:
    """Signed leave-one-out residuals of every O sensor (context O minus {o}) on the given blocks.

    Returns:
        (n_blocks h, |O|) y - prediction, NaN where the pair does not count (loo_counted).
    """
    obs, h = dep.obs, predictor.h
    ts = simple.block_steps(blocks, h).ravel()
    preds = predictor.predict_groups(ds, dep.graph, [np.delete(obs, j) for j in range(obs.size)],
                                     [obs[j : j + 1] for j in range(obs.size)], blocks)
    pred = np.concatenate([e5r._as_steps(p, blocks.size, h, 1, "leave-one-out") for p in preds], axis=1)
    keep = loo_counted(ds, obs, ts, cfg)
    e5r._check_finite(pred, keep, "leave-one-out")
    return np.where(keep, ds.values[ts][:, obs].astype(np.float64) - pred, np.nan)


# ----------------------------------------------------------------------------- DM-Mask (CP-MDA-radius)


def cpmda_blocks(cal_blocks: np.ndarray, parts: tuple[object, ...], n_blocks: int = CPMDA_BLOCKS) -> np.ndarray:
    """CPMDA_BLOCKS calibration blocks (all if fewer), seed stable_seed("e29-cpmda-blocks", *parts), sorted."""
    rng = np.random.default_rng(stable_seed("e29-cpmda-blocks", *parts))
    pick = rng.choice(cal_blocks.size, size=min(n_blocks, cal_blocks.size), replace=False)
    return np.sort(np.asarray(cal_blocks)[pick])


def cpmda_scores(ds: Dataset, dep: e5r.Deployment, predictor: e5r.GroupPredictor, plan: drv.CpmdaPlan,
                 blocks: np.ndarray, cfg: ec.E7Config) -> np.ndarray:
    """Absolute residuals of every plan mask's own sensor from O minus the mask on the blocks.

    Returns:
        (n_masks, n_blocks h) float64 in plan mask order, NaN where the pair does not count (E7's rule).
    """
    h = predictor.h
    steps = simple.block_steps(blocks, h).ravel()
    contexts = [np.setdiff1d(dep.obs, m, assume_unique=True) for m in plan.masks.masks]
    targets = [np.array([j], dtype=int) for j in plan.own]
    preds = predictor.predict_groups(ds, dep.graph, contexts, targets, blocks) if targets else []
    out = np.full((len(targets), steps.size), np.nan)
    for k, (ctx, tgt) in enumerate(zip(contexts, targets, strict=True)):
        pred = e5r._as_steps(preds[k], blocks.size, h, 1, "DM-Mask")
        keep = e5r._neighbour_ok(ds, tgt, ctx, steps, cfg.k_search) & ds.valid[steps][:, tgt]
        e5r._check_finite(pred, keep, "DM-Mask")
        out[k] = np.where(keep, np.abs(ds.values[steps][:, tgt] - pred), np.nan)[:, 0]
    return out


# ----------------------------------------------------------------------------- LSCP-QR-D (lscp_jx_dist)


@dataclass(frozen=True)
class JXSamples:
    """Training samples of LSCP-QR-D drawn by (sensor, calibration block) cell.

    Attributes:
        tt: (n_s,) calibration column of every sample (time-major order, as np.nonzero).
        ss: (n_s,) O-local sensor.
        n_cells: Cells taken.
        n_eligible: Cells with a counted pair.
        seed: Seed of the cell order and of the forest.
    """

    tt: np.ndarray
    ss: np.ndarray
    n_cells: int
    n_eligible: int
    seed: int


def jx_samples(counted: np.ndarray, h: int, n_train: int, seed: int) -> JXSamples:
    """Cells of O x calibration blocks in a random order, taken until their counted pairs reach n_train.

    Args:
        counted: (n_cal, |O|) counted leave-one-out pairs (calibration columns block after block).
        h: Block length.
        n_train: Wanted samples (all cells when the counted pairs are fewer).
        seed: Seed of the order.

    Returns:
        JXSamples: every counted pair of a taken cell.

    Raises:
        ValueError: If n_cal is not a multiple of h or no pair counts.
    """
    n_cal, n_o = counted.shape
    if n_cal % h:
        raise ValueError(f"{n_cal} calibration columns are not whole blocks of {h}")
    per_cell = counted.reshape(n_cal // h, h, n_o).sum(axis=1)  # (n_blocks, |O|)
    cells = np.flatnonzero(per_cell.ravel() > 0)
    if not cells.size:
        raise ValueError("no counted leave-one-out pair")
    order = np.random.default_rng(seed).permutation(cells)
    cum = np.cumsum(per_cell.ravel()[order])
    n_take = int(np.searchsorted(cum, n_train, side="left")) + 1 if cum[-1] > n_train else order.size
    taken = np.zeros(per_cell.size, dtype=bool)
    taken[order[:n_take]] = True
    sel = counted & np.repeat(taken.reshape(per_cell.shape), h, axis=0)
    tt, ss = np.nonzero(sel)
    return JXSamples(tt=tt, ss=ss, n_cells=n_take, n_eligible=int(cells.size), seed=seed)


def _cell_residuals(ds: Dataset, dep: e5r.Deployment, predictor: e5r.GroupPredictor, ii: np.ndarray, jj: np.ndarray,
                    bb: np.ndarray, cfg: ec.E7Config) -> np.ndarray:
    """Signed residual of O sensor j on calibration block b from O minus {i, j} (minus {j} where i < 0).

    Args:
        ds: Dataset.
        dep: The deployment.
        predictor: The trained backbone.
        ii: (G,) O-local left-out sensor, -1 for none (leave-one-out).
        jj: (G,) O-local predicted sensor.
        bb: (G,) calibration block index.
        cfg: E7 settings (k_search).

    Returns:
        (G, h) y - prediction on the block's steps, NaN where the pair does not count (E7's rule for that context).
    """
    obs, h = dep.obs, predictor.h
    contexts = [np.delete(obs, [j] if i < 0 else [i, j]) for i, j in zip(ii.tolist(), jj.tolist(), strict=True)]
    targets = [obs[j : j + 1] for j in jj.tolist()]
    blocks = [dep.cal_blocks[b : b + 1] for b in bb.tolist()]
    preds = predictor.predict_groups(ds, dep.graph, contexts, targets, blocks) if contexts else []
    out = np.full((len(contexts), h), np.nan)
    for g, (ctx, tgt) in enumerate(zip(contexts, targets, strict=True)):
        steps = blocks[g][0] + np.arange(h, dtype=np.int64)
        pred = e5r._as_steps(preds[g], 1, h, 1, "LSCP cell")
        keep = e5r._neighbour_ok(ds, tgt, ctx, steps, cfg.k_search) & ds.valid[steps][:, tgt]
        e5r._check_finite(pred, keep, "LSCP cell")
        out[g] = np.where(keep, ds.values[steps][:, tgt] - pred, np.nan)[:, 0]
    return out


def jx_training(ds: Dataset, dep: e5r.Deployment, predictor: e5r.GroupPredictor, counted: np.ndarray,
                cfg: ec.E7Config, hcfg: heavy.HeavyConfig, seed: int) -> tuple[np.ndarray, np.ndarray, JXSamples,
                                                                                 dict[str, float]]:
    """Features (residuals then distances) and responses of the LSCP-QR-D training samples.

    The double leave-one-out features follow uk_e7_heavy.double_loo_features (two passes: the first jx_k + jx_extra
    candidates with a valid reading, then the rest only where fewer than jx_k are finite) with the residuals computed
    by the backbone, one forward window per (i, j, block).

    Returns:
        (x (n, 2 jx_k), y (n,), samples, record).

    Raises:
        ValueError: If no sample has a finite neighbour residual.
    """
    h, obs = predictor.h, dep.obs
    smp = jx_samples(counted, h, hcfg.jx_n_train, seed)
    blk = smp.tt // h
    cells, inv = np.unique(blk * obs.size + smp.ss, return_inverse=True)
    r_cell = _cell_residuals(ds, dep, predictor, np.full(cells.size, -1), cells % obs.size, cells // obs.size, cfg)
    y = r_cell[inv, smp.tt % h]
    if not np.isfinite(y).all():
        raise RuntimeError("LSCP: a sampled leave-one-out pair has no finite residual")
    nbr, dnb = eop.sorted_neighbours(ds.dist[np.ix_(obs, obs)], hcfg.jx_k_search, self_index=np.arange(obs.size))
    cand = nbr[smp.ss]
    t_abs = dep.ts_cal[smp.tt]
    valid_c = ds.valid[t_abs[:, None], obs[cand]]
    resid = np.full(cand.shape, np.nan)
    n_windows = 0

    def fill(sel: np.ndarray) -> None:
        nonlocal n_windows
        r, c = np.nonzero(sel)
        if not r.size:
            return
        i, j, b = smp.ss[r], cand[r, c], blk[r]
        key = (i.astype(np.int64) * obs.size + j) * dep.cal_blocks.size + b
        uk, kinv = np.unique(key, return_inverse=True)
        n_windows += int(uk.size)
        bu = uk % dep.cal_blocks.size
        ij = uk // dep.cal_blocks.size
        vals = _cell_residuals(ds, dep, predictor, ij // obs.size, ij % obs.size, bu, cfg)
        resid[r, c] = vals[kinv, smp.tt[r] % h]

    k = hcfg.jx_k
    first = valid_c & (np.cumsum(valid_c, axis=1) <= k + hcfg.jx_extra)
    fill(first)
    more = (np.isfinite(resid).sum(axis=1) < k) & (valid_c & ~first).any(axis=1)
    if more.any():
        fill(valid_c & ~first & more[:, None])
    rows = np.arange(cand.shape[0])
    slots = np.broadcast_to(np.arange(cand.shape[1]), cand.shape)
    feats, ok = eop.neighbour_residual_features(resid, rows, rows, slots, dnb[smp.ss], k, with_distance=True)
    if not ok.any():
        raise ValueError("no LSCP sample with a finite neighbour residual")
    rec = {"jx_n_samples": float(ok.sum()), "jx_n_drawn": float(smp.tt.size), "jx_n_cells": float(smp.n_cells),
           "jx_n_cells_eligible": float(smp.n_eligible), "jx_n_windows": float(n_windows + cells.size),
           "jx_seed": float(seed), "jx_second_pass": float(more.sum())}
    return feats[ok], y[ok], smp, rec


def evaluate_interval(resid: np.ndarray, keep: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = ALPHA
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-target coverage, width, interval score and pairs of [pred + lo, pred + hi] (uk_e7_heavy.evaluate per target).

    width = mean (hi - lo) over the counted pairs (inf if one is unbounded); is = mean of (hi - lo) + (2 / alpha)
    ((lo - r)_+ + (r - hi)_+) (NaN if one is unbounded): e11_dev.evaluate's definitions for symmetric intervals.

    Returns:
        (cov, width, is, n_pairs); NaN without a pair.

    Raises:
        ValueError: If a counted pair has a NaN bound.
    """
    keep = np.asarray(keep, dtype=bool)
    lo = np.broadcast_to(lo, keep.shape)
    hi = np.broadcast_to(hi, keep.shape)
    if np.any(keep & (np.isnan(lo) | np.isnan(hi))):
        raise ValueError("NaN interval bound at a counted pair")
    with np.errstate(invalid="ignore", over="ignore"):
        r = np.where(keep, resid, 0.0)
        lo_k, hi_k = np.where(keep, lo, 0.0), np.where(keep, hi, 0.0)
        covered = keep & (lo_k <= r) & (r <= hi_k)
        wd = np.where(keep, hi_k - lo_k, 0.0)
        isc = np.where(keep, wd + (2.0 / alpha) * (np.maximum(lo_k - r, 0.0) + np.maximum(r - hi_k, 0.0)), 0.0)
    n_pairs = keep.sum(axis=0)
    has = n_pairs > 0
    nn = np.maximum(n_pairs, 1)
    unb = (keep & ~np.isfinite(wd)).any(axis=0)
    cov = np.where(has, covered.sum(axis=0) / nn, np.nan)
    wsum = np.where(keep & np.isfinite(wd), wd, 0.0).sum(axis=0) / nn
    isum = np.where(keep & np.isfinite(isc), isc, 0.0).sum(axis=0) / nn
    width = np.where(has, np.where(unb, np.inf, wsum), np.nan)
    iscore = np.where(has & ~unb, isum, np.nan)
    return cov, width, iscore, n_pairs


# ----------------------------------------------------------------------------- the competitors


@dataclass(frozen=True)
class Opponents:
    """Half-widths of the competitors that calibrate the backbone's residuals (one deployment).

    Attributes:
        w: {variant: (n_t,) or (n_test, n_t) symmetric half-widths in the original units}.
        lo: {variant: (n_test, n_t) lower bound of y - prediction} (lscp_jx_dist).
        hi: {variant: (n_test, n_t) upper bound}.
        resid: (n_test, n_t) signed residuals of T (NaN where not counted).
        keep: (n_test, n_t) counted test pairs.
        record: deploy.csv fields.
        sec: Seconds per stage (STAGES).
    """

    w: dict[str, np.ndarray]
    lo: dict[str, np.ndarray]
    hi: dict[str, np.ndarray]
    resid: np.ndarray
    keep: np.ndarray
    record: dict[str, object]
    sec: dict[str, float]


def residual_opponents(ds: Dataset, dep: e5r.Deployment, predictor: e5r.GroupPredictor, eps: float,
                       cfg: ec.E7Config, hcfg: heavy.HeavyConfig = HCFG) -> Opponents:
    """Every competitor of OPP_VARIANTS except hcp_jk, with the calls and seeds of uk_e7 / uk_e7_heavy.

    Args:
        ds: Dataset.
        dep: The deployment (T, O, blocks).
        predictor: The trained backbone (any e5_run.GroupPredictor with the block length as window).
        eps: Floor of sigma_hat (e7_common.sigma_floor on E7's train times).
        cfg: E7 settings (alpha, k, k_search).
        hcfg: Settings of the expensive methods.

    Returns:
        Opponents.
    """
    sec = dict.fromkeys(STAGES, 0.0)
    parts = dep.parts
    obs, unobs, nt = dep.obs, dep.unobs, dep.unobs.size
    alpha, p = cfg.alpha, predictor.name
    rec: dict[str, object] = {}
    t0 = time.perf_counter()
    n = ds.values.shape[1]
    size_a = max(1, round(cfg.gate1.mask_frac * obs.size))
    size_c = max(1, round(unobs.size / n * obs.size))
    pool_a = pool_with_sigma(ds, dep, predictor, "a", size_a, stable_seed("e5-scp-a", *parts), cfg, eps)
    pool_c = pool_with_sigma(ds, dep, predictor, "c", size_c, stable_seed("e5-scp-c", *parts), cfg, eps)
    sec["pools"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    resid, keep, sig_t = target_residuals(ds, dep, predictor, cfg, eps)
    tg = ec.target_geometry(ds, obs, unobs, cfg)
    sec["targets"] = time.perf_counter() - t0

    q: dict[str, np.ndarray] = {}  # score-unit half-widths per target
    score_of: dict[str, str] = {}

    def put(var: str, value: np.ndarray | float, score: str) -> None:
        q[var] = np.broadcast_to(np.asarray(value, dtype=np.float64), (nt,)).copy()
        score_of[var] = score

    t0 = time.perf_counter()
    pos_in_o = np.full(ds.dist.shape[0], -1, dtype=int)
    pos_in_o[obs] = np.arange(obs.size)
    loc_a = pos_in_o[pool_a.loc]
    seed_cl = stable_seed("e7-clustercp", *parts) % 2**31
    for score, sfx in (("abs", ""), ("norm", "_norm")):
        s_pool = pool_a.scores(p, score)
        put(f"scp_a{sfx}", split_conformal_q(s_pool, alpha), score)
        put(f"omnist{sfx}", eop.omnist_mondrian(s_pool, pool_a.d1, tg.d1, alpha).half, score)
        put(f"clustercp{sfx}", eop.cluster_cp(s_pool, loc_a, ds.xy[obs], ds.xy[unobs], alpha, seed=seed_cl).half,
            score)
    put("scp_c", split_conformal_q(pool_c.scores(p, "abs"), alpha), "abs")
    sec["simple_methods"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    d_oo = ds.dist[np.ix_(obs, obs)]
    dist_to = ds.dist[np.ix_(unobs, obs)]
    nn_median = float(np.median((d_oo + np.diag(np.full(obs.size, np.inf))).min(axis=1)))
    cv_rng = np.random.default_rng(stable_seed("e7-geocp-cv", *parts))
    cv_idx = np.sort(cv_rng.choice(len(pool_a), size=min(GEOCP_CV_SAMPLES, len(pool_a)), replace=False))
    s_abs = pool_a.scores(p, "abs")
    chosen, _grid = eop.geocp_select_bandwidth(s_abs[cv_idx], loc_a[cv_idx], d_oo, nn_median, alpha)
    geo: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for var, variant, slot in (("geocp_alg1", "geocp", 0), ("geocp_atom", "geocp_atom", 1)):
        bw = chosen[variant]
        rec[f"{variant}_bw"] = bw
        if bw not in geo:
            geo[bw] = eop.geocp_halfwidths(s_abs, loc_a, dist_to, bw, alpha)
        put(var, geo[bw][slot], "abs")
    rec["nn_median_km"] = nn_median
    sec["geocp"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    pick = eop.stratified_time_sample(pool_a.t, hcfg.n_condconf,
                                      np.random.default_rng(stable_seed("e7-condconf", *parts)))
    phi_c, phi_t = eop.condconf_basis(pool_a.phi_sph[pick], tg.phi_sph)
    for score, sfx in (("abs", ""), ("norm", "_norm")):
        res = eop.condconf_thresholds(pool_a.scores(p, score)[pick], phi_c, phi_t, alpha)
        put(f"condconf{sfx}", res.threshold, score)
        rec[f"condconf{sfx}_n_lp_mean"] = float(res.n_lp.mean())
    rec["n_cal_condconf"] = int(pick.size)
    sec["condconf"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    plan = drv.cpmda_plan(ds, obs, tg.d1, cfg)
    blocks_mda = cpmda_blocks(dep.cal_blocks, parts)
    s_mda = cpmda_scores(ds, dep, predictor, plan, blocks_mda, cfg)
    sec["cpmda_fwd"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    q_mda, _q_lv, n_valid_mda = drv.cpmda_halfwidths(s_mda, plan, alpha)
    put("cpmda_radius", q_mda, "abs")
    rec.update({"cpmda_n_masks": len(plan.masks), "cpmda_n_levels": int(plan.levels.size),
                "cpmda_levels_km": ";".join(f"{x:.6g}" for x in plan.levels),
                "cpmda_n_valid": ";".join(str(int(x)) for x in n_valid_mda),
                "cpmda_n_skipped": ";".join(str(int(x)) for x in plan.n_skipped),
                "cpmda_blocks": ";".join(str(int(b)) for b in blocks_mda), "cpmda_n_steps": int(s_mda.shape[1])})
    sec["cpmda"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    counted = loo_counted(ds, obs, dep.ts_cal, cfg)
    seed_jx = stable_seed("e29-lscp-jx", *parts)
    x, y, _smp, rec_jx = jx_training(ds, dep, predictor, counted, cfg, hcfg, seed_jx)
    rec.update(rec_jx)
    sec["jx_fwd"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    resid_test = loo_signed(ds, dep, predictor, dep.test_blocks, cfg)
    sec["jx_test_fwd"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    qrf = eop.qrf_fit(x, y, seed_jx, n_trees=hcfg.jx_n_trees, min_samples_leaf=hcfg.jx_min_leaf)
    model = eop.LSCPJXModel(qrf=qrf, k=hcfg.jx_k, with_distance=True, k_search=hcfg.jx_k_search, n_train=int(y.size))
    pr = eop.lscp_jx_predict(model, resid_test, dist_to, alpha)
    rec.update({"jx_share_no_neighbour": float(np.mean(~pr.ok)), "jx_beta_mean": float(pr.beta.mean())})
    sec["jx_fit"] = time.perf_counter() - t0

    w = {var: (qq if score_of[var] == "abs" else ec.to_original_units(qq, sig_t, "norm")) for var, qq in q.items()}
    for var, qq in q.items():  # score units (abs: original units; norm: multiples of sigma_hat)
        rec[f"q_{var}_median"] = float(np.median(qq)) if qq.size else NAN
        rec[f"share_inf_{var}"] = float(np.mean(np.isinf(qq))) if qq.size else NAN
    rec.update({"n_pool_a": len(pool_a), "n_pool_c": len(pool_c), "pool_a_size": size_a, "pool_c_size": size_c})
    return Opponents(w=w, lo={"lscp_jx_dist": pr.lo}, hi={"lscp_jx_dist": pr.hi}, resid=resid, keep=keep, record=rec,
                     sec=sec)


def gamma_rows(geo: e13.Geometry, times: e13.TimeScheme, scores: e13.BaseScores, raw: e12.ScaleFit
               ) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """hcp_jk, gam_t_global_f01_gw (code/e17_dev.run_one) and fam_pac_t (code/e18_family.run_one) on the fam pool.

    Args:
        geo: Geometry (Gamma = the family pool of the split directory).
        times: Time scheme (H_cal).
        scores: S_Gamma.
        raw: The raw-score scale of the e17 rows (h_u on H_cal and h_t already floored at f_0.01).

    Returns:
        ({variant: half-widths}, deploy.csv fields).

    Raises:
        RuntimeError: If the masks do not give the pseudo-units of the geometry.
    """
    sensor_u, mask_u = ec.unit_index(geo.masks)
    if not np.array_equal(sensor_u, geo.unit_sensor):
        raise RuntimeError(f"{geo.key}: the masks do not give unit_sensor")
    n_masks = len(geo.masks)
    nt = geo.unobs.size
    ones = np.ones(nt)
    s_half = scores.s_gamma[:, times.h_cal].astype(np.float64)
    norm = s_half / raw.h_u
    q_hcp = e17.mask_weighted_q(s_half, mask_u, n_masks)
    q_gw = e17.mask_weighted_q(norm, mask_u, n_masks)
    qp_t, k_n, m_n = e18.pac_threshold(e18.mask_needed(e18.mask_sorted(norm, mask_u, n_masks)))
    w = {"hcp_jk": np.full(nt, q_hcp), "gam_t_global_f01_gw": (q_gw * ones)[None, :] * raw.h_t,
         "fam_pac_t": (qp_t * ones)[None, :] * raw.h_t}
    rec: dict[str, object] = {"q_hcp_jk": q_hcp, "q_gam_t_global_f01_gw": q_gw, "q_fam_pac_t": qp_t,
                              "fam_pac_K": k_n, "fam_pac_m": m_n,
                              "n_masks_valid": int(np.unique(mask_u[~np.isnan(s_half).all(axis=1)]).size)}
    return w, rec


# ----------------------------------------------------------------------------- one deployment


def _frame(geo: e13.Geometry, var: str, cov: np.ndarray, width: np.ndarray, isc: np.ndarray, n_pairs: np.ndarray,
           q0: np.ndarray, kappa: np.ndarray, m: float = NAN) -> pd.DataFrame:
    """targets.csv rows of one variant (e11_dev.TARGET_COLUMNS; mu NaN)."""
    name, sch, dep = geo.key
    nt = geo.unobs.size
    return pd.DataFrame({
        "dataset": name, "scheme": sch, "deploy": dep, "sensor": geo.unobs, "base": BASE, "variant": var,
        "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": q0, "kappa": kappa,
        "mu": np.full(nt, np.nan), "log_d1": geo.phi_t[:, 0], "n_dom": geo.n_dom, "flag": geo.flag,
        "m": np.full(nt, m),
    })[list(e11.TARGET_COLUMNS)]


def run_deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, bb: e13.Backbone, fold_by: str = FOLD_BY
                   ) -> tuple[pd.DataFrame, dict[str, object]]:
    """E22's rows (code/e17_deep.run_deployment, unchanged) and the rows of NEW_VARIANTS on the same network.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E11 settings.
        bb: IGNNK configuration and W of the dataset.
        fold_by: Folds of the raw-score scale (E22: "mask").

    Returns:
        (targets.csv rows: E22_VARIANTS then NEW_VARIANTS, deploy.csv row).

    Raises:
        RuntimeError: If a captured piece is missing or the backbone's test residuals or leave-one-out counting rule
            disagree with E22's inputs.
    """
    store: dict[str, list[object]] = {}
    with capture_e22(store):
        t22, row22 = e17d.run_deployment(ds, scheme, i, cfg, bb, fold_by)
    cap = captured_of(store, (ds.name, scheme, int(i)))
    t_all = time.perf_counter()
    geo, scores = cap.geo, cap.scores
    dep = e5_deployment(ds, geo, cap.times)
    if not np.array_equal(loo_counted(ds, dep.obs, dep.ts_cal, cfg), np.isfinite(scores.s_loo).T):
        raise RuntimeError(f"{geo.key}: the leave-one-out counting rule differs from S_LOO's pairs")
    predictor = e5r.AdapterPredictor(name=BASE, model=cap.model, h=int(cap.model.cfg.h))
    opp = residual_opponents(ds, dep, predictor, geo.eps, cfg)
    if not np.array_equal(opp.keep, scores.keep):
        raise RuntimeError(f"{geo.key}: counted test pairs differ from E22's keep")
    diff = np.abs(np.abs(opp.resid[opp.keep]) - scores.abs_err[scores.keep])
    max_diff = float(diff.max()) if diff.size else 0.0
    if max_diff > 1e-9 * max(1.0, float(np.nanmax(scores.abs_err)) if scores.keep.any() else 1.0):
        raise RuntimeError(f"{geo.key}: |test residuals| differ from E22's abs_err by up to {max_diff:g}")
    t0 = time.perf_counter()
    w_g, rec_g = gamma_rows(geo, cap.times, scores, cap.raw)
    sec = dict(opp.sec)
    sec["gamma_rows"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    q0 = np.asarray(eo.needed_halfwidth(scores.abs_err.T, ALPHA), dtype=np.float64)
    w = {**opp.w, **w_g}
    frames: list[pd.DataFrame] = []
    for var in NEW_VARIANTS:
        if var in opp.lo:
            cov, width, isc, n_pairs = evaluate_interval(opp.resid, scores.keep, opp.lo[var], opp.hi[var], ALPHA)
            kappa = np.full(geo.unobs.size, np.nan)
        else:
            cov, width, isc, n_pairs, kappa = e11.evaluate(scores.abs_err, scores.keep, w[var], ALPHA)
        m = float(rec_g["fam_pac_K"]) if var == "fam_pac_t" else NAN
        frames.append(_frame(geo, var, cov, width, isc, n_pairs, q0, kappa, m))
    sec["evaluate"] = time.perf_counter() - t0
    sec["total"] = time.perf_counter() - t_all
    new = pd.concat(frames, ignore_index=True)
    row: dict[str, object] = {**row22, **{f"e29_{k}": v for k, v in {**opp.record, **rec_g}.items()},
                              "e29_test_abs_err_max_diff": max_diff, **{f"sec_e29_{k}": v for k, v in sec.items()},
                              "peak_rss_mb_e29": e13._peak_rss_mb()}
    bits = []
    for var in ("gam_t_global_f01", "loo_global_sc", "scp_a_norm", "condconf", "lscp_jx_dist", "cpmda_radius",
                "hcp_jk"):
        sel = pd.concat([t22, new])
        sel = sel[sel["variant"] == var]
        tot = sel["n_pairs"].sum()
        bits.append(f"{var} {float((sel['cov'] * sel['n_pairs']).sum() / tot) if tot else NAN:.3f}")
    logger.info("%s %s #%d e29 | cov %s | %.1fs after e22 (pools %.1f, DM-Mask fwd %.1f, LSCP fwd %.1f + test %.1f, "
                "fit %.1f) | peak %.0f MB", ds.name, scheme, i, ", ".join(bits), sec["total"], sec["pools"],
                sec["cpmda_fwd"], sec["jx_fwd"], sec["jx_test_fwd"], sec["jx_fit"], row["peak_rss_mb_e29"])
    return pd.concat([t22, new], ignore_index=True)[list(e11.TARGET_COLUMNS)], row


# ----------------------------------------------------------------------------- run


def _sha256(path: Path) -> str:
    return e10._sha256(path)


def _snapshot(args: argparse.Namespace, cfg: ec.E7Config, backbones: dict[str, e13.Backbone]) -> dict[str, object]:
    """config.json: E22's snapshot (code/e17_deep._snapshot) plus the E29 settings, seeds and code sha256."""
    snap = e17d._snapshot(args, cfg, backbones)
    snap["e29"] = {
        "design": "plan/E28_E30_design.md 2", "base": BASE, "alpha": ALPHA, "output_variants": list(OUTPUT_VARIANTS),
        "e22_variants": list(E22_VARIANTS), "new_variants": list(NEW_VARIANTS), "labels": LABELS,
        "heavy_config": dataclasses.asdict(HCFG), "cpmda_blocks": CPMDA_BLOCKS, "geocp_cv_samples": GEOCP_CV_SAMPLES,
        "seeds": {"pool a": "stable_seed('e5-scp-a', dataset, scheme, deploy)",
                  "pool c": "stable_seed('e5-scp-c', dataset, scheme, deploy)",
                  "geocp cv": "stable_seed('e7-geocp-cv', ...)", "clustercp": "stable_seed('e7-clustercp', ...) % 2**31",
                  "condconf": "stable_seed('e7-condconf', ...)", "DM-Mask blocks": "stable_seed('e29-cpmda-blocks', ...)",
                  "LSCP cells and forest": "stable_seed('e29-lscp-jx', ...)"},
        "code_sha256": {f: _sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()},
        "backbone": args.backbone,
    }
    return snap


def _run(args: argparse.Namespace) -> None:
    """Body of the run subcommand (outputs and resume as code/e17_deep._run)."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    targets: list[pd.DataFrame] = []
    deploys: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        targets, deploys, failures, done = e10._resume_state(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    backbones = {name: e13.make_backbone(args.data_dir, name, args.epochs) for name in args.datasets}
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(_snapshot(args, cfg, backbones), indent=2, default=str))
    logger.info("E29 IGNNK + competitors -> %s; fold_by %s; datasets %s; deployments %d..%d; epochs %s; torch %d",
                args.out_dir, args.fold_by, args.datasets, args.deploy_start, args.deploy_end - 1,
                {n: b.cfg.epochs for n, b in backbones.items()}, torch.get_num_threads())
    for name in args.datasets:
        ds = e10.load_dataset(args.data_dir, name, cfg)
        for scheme in args.schemes:
            for i in range(args.deploy_start, args.deploy_end):
                if (name, scheme, i) in done:
                    continue
                try:
                    t_rows, d_row = run_deployment(ds, scheme, i, cfg, backbones[name], args.fold_by)
                except e13.FAILURES as exc:
                    logger.exception("%s %s #%d failed", name, scheme, i)
                    failures.append({"dataset": name, "scheme": scheme, "deploy": i, "error": repr(exc)})
                    e10.write_outputs(args.out_dir, targets, deploys, failures)
                    continue
                targets.append(t_rows)
                deploys.append(d_row)
                done.add((name, scheme, i))
                failures = [f for f in failures if (str(f["dataset"]), str(f["scheme"]), int(f["deploy"])) not in done]
                e10.write_outputs(args.out_dir, targets, deploys, failures)
        del ds
    logger.info("done: %d deployments, %d failures -> %s", len(done), len(failures), args.out_dir)


def _cmd_run(args: argparse.Namespace) -> int:
    """The run subcommand: frozen splits, the IGNNK set-up of E22, one thread everywhere."""
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    e13._thread_setup()
    restore = es.install(args.splits_dir)
    try:
        with edc.apply_patch(), threadpool_limits(limits=1):
            _run(args)
    finally:
        restore()
    return 0


# ----------------------------------------------------------------------------- gate and checks


def _rel_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b| / max(|a|, |b|) elementwise; 0 where both are equal (also both NaN or both the same infinity)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    with np.errstate(invalid="ignore", divide="ignore"):
        rd = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
    return np.where(same, 0.0, np.where(np.isnan(rd), np.inf, rd))


def compare_e22(new: Path, old: Path, variants: Sequence[str] = GATE_VARIANTS, tol: float = REL_TOL
                ) -> tuple[bool, list[str]]:
    """Rows of variants of an E29 output against an E22 output directory (the deployments of new).

    Equal: the same (dataset, scheme, deploy, sensor, variant) rows, n_pairs equal, and cov, width and is with a
    relative difference <= tol (NaN = NaN, inf = inf).

    Returns:
        (equal, report lines with the rows compared and the largest relative difference per variant and column).
    """
    a = pd.read_csv(new / "targets.csv")
    b = pd.read_csv(old / "targets.csv")
    deps = set(map(tuple, a[["dataset", "scheme", "deploy"]].to_numpy().tolist()))
    a = a[a["variant"].isin(variants)]
    in_new = np.array([tuple(r) in deps for r in b[["dataset", "scheme", "deploy"]].to_numpy().tolist()], dtype=bool)
    b = b[b["variant"].isin(variants).to_numpy() & in_new]
    key = TARGET_KEY
    head = f"variants {list(variants)}; columns {list(GATE_COLUMNS)} + n_pairs; tolerance relative {tol:g}"
    lines = [f"new {new}", f"old {old}", head, f"rows new {len(a)}, old {len(b)}"]
    if len(a) != len(b) or len(a) == 0:
        lines.append("DIFFERENT (row counts)")
        return False, lines
    m = a.merge(b, on=key, how="outer", suffixes=("_new", "_old"), indicator=True)
    if (m["_merge"] != "both").any():
        lines.append(f"DIFFERENT ({int((m['_merge'] != 'both').sum())} unmatched rows)")
        return False, lines
    ok = bool((m["n_pairs_new"] == m["n_pairs_old"]).all())
    if not ok:
        lines.append("n_pairs differ")
    for var in variants:
        sel = m[m["variant"] == var]
        parts = []
        for col in GATE_COLUMNS:
            rd = _rel_diff(sel[f"{col}_new"].to_numpy(), sel[f"{col}_old"].to_numpy())
            mx = float(rd.max()) if rd.size else 0.0
            ok &= mx <= tol
            parts.append(f"{col} max rel diff {mx:.3g}")
        cov_new = float((sel["cov_new"] * sel["n_pairs_new"]).sum() / sel["n_pairs_new"].sum())
        cov_old = float((sel["cov_old"] * sel["n_pairs_old"]).sum() / sel["n_pairs_old"].sum())
        lines.append(f"{var}: {len(sel)} rows; {'; '.join(parts)}; pooled coverage new {cov_new:.6f} old {cov_old:.6f}")
    lines.append("IDENTICAL" if ok else "DIFFERENT")
    return ok, lines


def _cmd_compare(args: argparse.Namespace) -> int:
    ok, lines = compare_e22(args.new, args.old, args.variants, args.tol)
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a") as fh:
            fh.write(text)
    return 0 if ok else 1


def check_dir(out_dir: Path, dataset: str, start: int, end: int, e22_dir: Path | None) -> list[str]:
    """Problems of one output directory (empty: fine): deployments, base, variants, row counts, failures, E22 rows."""
    probs: list[str] = []
    for f in ("deploy.csv", "targets.csv", "failures.csv", "config.json"):
        if not (out_dir / f).exists():
            probs.append(f"{out_dir}/{f} missing")
    if probs:
        return probs
    dep = pd.read_csv(out_dir / "deploy.csv")
    t = pd.read_csv(out_dir / "targets.csv")
    fail = pd.read_csv(out_dir / "failures.csv")
    want = list(range(start, end))
    got = sorted(int(d) for d in dep["deploy"])
    if got != want or set(dep["dataset"].astype(str)) != {dataset} or set(dep["scheme"].astype(str)) != {SCHEME}:
        probs.append(f"deploy.csv deployments {got} ({sorted(set(dep['dataset']))}), expected {want} of {dataset}")
    if len(fail):
        probs.append(f"failures.csv has {len(fail)} rows: {fail['error'].astype(str).str[:200].tolist()}")
    if set(t["base"].astype(str)) != {BASE}:
        probs.append(f"targets.csv bases {sorted(set(t['base'].astype(str)))}")
    extra = sorted(set(t["variant"].astype(str)) - set(OUTPUT_VARIANTS))
    if extra:
        probs.append(f"unknown variants {extra}")
    for r in dep.itertuples():
        sub = t[t["deploy"] == r.deploy]
        for v in OUTPUT_VARIANTS:
            s = sub[sub["variant"] == v]
            if len(s) != int(r.n_unobserved) or s["sensor"].nunique() != int(r.n_unobserved):
                probs.append(f"#{r.deploy} {v}: {len(s)} rows, n_unobserved {int(r.n_unobserved)}")
        if str(r.fold_by) != FOLD_BY:
            probs.append(f"#{r.deploy} fold_by {r.fold_by}")
    if e22_dir is not None:
        ok, lines = compare_e22(out_dir, e22_dir)
        if not ok:
            probs.append("E22 rows differ: " + " | ".join(lines[3:]))
    return probs


def _cmd_check(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="e29 check: %(message)s", stream=sys.stderr)
    probs = check_dir(args.out_dir, args.dataset, args.deploy_start, args.deploy_end, args.e22_dir)
    for p in probs:
        logger.error("%s", p)
    if not probs:
        logger.info("%s: complete; E22 rows %s", args.out_dir, "equal" if args.e22_dir else "not compared")
    return 1 if probs else 0


# ----------------------------------------------------------------------------- job list


def make_jobs(out_root: str = "runs/e29_ignnk_opp", log_stem: str = "e29_ignnk_opp", e22_root: str = "runs/e22_deep",
              limit_per_cell: int | None = None) -> list[str]:
    """Job-list lines (cloud/run_pool_mem.py): one deployment per job, AQS 2024 first, then AURN 2024.

    Each job: run (with ${POOL_RESUME:-}), check (against the E22 directory of the same block), and
    code/e22_deep_conf.py check-graph. Deployments come from the split directories (make_jobs_e22.cell_range).
    """
    import make_jobs_e22 as mj

    lines: list[str] = []
    for year in ("y2024", "aurn2024"):
        ds, data_dir, splits_dir = mj.CELLS[year]
        a, b = mj.cell_range(year)
        if limit_per_cell is not None:
            b = min(b, a + limit_per_cell)
        for d in range(a, b):
            block = f"{ds}_{SCHEME}_{d}_{d + 1}"
            out = f"{out_root.rstrip('/')}/{year}/{block}"
            rng = ["--deploy-start", str(d), "--deploy-end", str(d + 1)]
            run = [".venv/bin/python", "-I", "code/e29_ignnk_opp.py", "run", "--splits-dir", splits_dir, "--data-dir",
                   data_dir, "--fold-by", FOLD_BY, "--out-dir", out, "--log-file", f"logs/{log_stem}_{year}_{block}.log",
                   "--datasets", ds, "--schemes", SCHEME, *rng]
            check = [".venv/bin/python", "-I", "code/e29_ignnk_opp.py", "check", "--out-dir", out, "--dataset", ds,
                     *rng, "--e22-dir", f"{e22_root.rstrip('/')}/{year}/{block}"]
            graph = [".venv/bin/python", "-I", "code/e22_deep_conf.py", "check-graph", "--out-dir", out, "--dataset", ds]
            cmd = f"{shlex.join(run)} ${{POOL_RESUME:-}} && {shlex.join(check)} && {shlex.join(graph)}"
            lines.append(f"e29opp_{year}_{block}\te29opp_{ds}\t{cmd}")
    return lines


def _cmd_make_jobs(args: argparse.Namespace) -> int:
    lines = make_jobs(args.out_root, args.log_stem, args.e22_root, args.limit_per_cell)
    args.out.write_text("\n".join(lines) + "\n")
    sys.stdout.write(f"{len(lines)} jobs -> {args.out}\n")
    return 0


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="E22's IGNNK rows plus the competitors on the same network")
    run.add_argument("--splits-dir", type=Path, required=True)
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", required=True, choices=list(edc.DATASETS))
    run.add_argument("--schemes", nargs="+", default=[SCHEME], choices=list(e13.SCHEMES))
    run.add_argument("--deploy-start", type=int, required=True)
    run.add_argument("--deploy-end", type=int, required=True, help="exclusive")
    run.add_argument("--fold-by", choices=list(e17d.FOLD_BY), default=FOLD_BY)
    run.add_argument("--backbone", choices=["ignnk"], default="ignnk",
                     help="the E22 path trains IGNNK; residual_opponents itself takes any e5_run.GroupPredictor")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--epochs", type=int, default=None, help="epochs instead of the official 750 (smoke and timing)")
    run.set_defaults(func=_cmd_run)
    cmp = sub.add_parser("compare-e22", help="the gate: E29 rows against an E22 output directory")
    cmp.add_argument("--new", type=Path, required=True)
    cmp.add_argument("--old", type=Path, required=True)
    cmp.add_argument("--variants", nargs="+", default=list(GATE_VARIANTS))
    cmp.add_argument("--tol", type=float, default=REL_TOL)
    cmp.add_argument("--out", type=Path, default=None)
    cmp.set_defaults(func=_cmd_compare)
    chk = sub.add_parser("check", help="one output directory: completeness and E22 rows")
    chk.add_argument("--out-dir", type=Path, required=True)
    chk.add_argument("--dataset", required=True, choices=list(edc.DATASETS))
    chk.add_argument("--deploy-start", type=int, required=True)
    chk.add_argument("--deploy-end", type=int, required=True)
    chk.add_argument("--e22-dir", type=Path, default=None)
    chk.set_defaults(func=_cmd_check)
    mk = sub.add_parser("make-jobs", help="job list for cloud/run_pool_mem.py")
    mk.add_argument("--out", type=Path, required=True)
    mk.add_argument("--out-root", default="runs/e29_ignnk_opp")
    mk.add_argument("--log-stem", default="e29_ignnk_opp")
    mk.add_argument("--e22-root", default="runs/e22_deep")
    mk.add_argument("--limit-per-cell", type=int, default=None)
    mk.set_defaults(func=_cmd_make_jobs)
    args = parser.parse_args(argv)
    if args.command == "run" and args.deploy_end <= args.deploy_start:
        parser.error("--deploy-end must exceed --deploy-start")
    return args


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the subcommand.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status (compare-e22 and check: 0 equal / complete, 1 otherwise).
    """
    args = _parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
