"""E17 on the IGNNK base: the time-scale rows of code/e17_dev.py (f01 and the target-side floors) next to E13-C.

Specification: plan/E17_design.md section 2.1 (the pools geo and fam, the O family) and section 3 ("IGNNK supplementary run": the
deployments of E13-C, plan/E13_design.md section 8). Thin driver; no existing file is changed.

Per deployment, everything of code/e13_deep.py run is reused unchanged: e13_deep.run_deployment is called as is
(geometry, E5's 24-step blocks with whole-block halves, IGNNK trained once, the three groups of forward passes, the
context features and e13_deep.calibrate with its six variants). Its calibrate is wrapped for the duration of the call
(module attribute, restored in finally) only to keep the inputs it receives: geometry, time scheme, features and the
four base inputs S_Gamma, S_LOO, abs_err, keep. So the six reference rows (loo_global_sc, loo_t_sc, gamma_global, g,
gam_nt_global, t_gbm) and the E13 part of the deploy.csv row are exactly what e13_deep.py writes.

Added on these inputs (e17_widths; base "ignnk"), with the algorithm of e17_dev.run_one:
* the time scale on the raw scores: e12_ours.fit_scale(S_Gamma, feats_u, log d1, eps, folds, H_fit, H_cal, x_t, seed,
  default_rng(seed)), seed = stable_seed("e12-gbm-raw", dataset, scheme, deployment, base) (as e12_ours.ablation and
  e17_dev); it returns h_u, h_t floored at f_0.01, the 1% quantile of the finite pseudo-unit predictions on H_cal;
* folds (--fold-by): "sensor" (default) = the sensor folds of t_gbm, e11_dev.sensor_folds(unique unit sensors,
  n_sensors, N_FOLDS, default_rng(stable_seed("e11-gbm", dataset, scheme, deployment, base)))[unit_sensor], the first
  draw of that generator, i.e. the unit_fold that e13_deep.calibrate and e11_dev.run_deployment use (e17_dev reads it
  from run_deployment's extra[base]["unit_fold"]); "mask" = e17_dev.mask_folds(mask of every pseudo-unit, n_masks,
  N_FOLDS, stable_seed("e17-fold-mask", dataset, scheme, deployment)) (the administrative pool);
* gam_t_global_f01, gam_t_match_f01: half-width q h_t with q the global (all pseudo-units) or matched (geo.m_idx, the
  first 100 of depth 200) unit-weighted conformal quantile of S_Gamma[:, H_cal] / h_u (e12_ours.scaled_halfwidths);
* O family, phi in e17_dev.O_PHIS = (0.25, 0.50, 0.75): gam_t_<cal>_oXX = q of f01 times max(h_t, f_phi), f_phi the
  phi quantile of the floored unit predictions (e17_dev.floor_quantile); every O half-width is checked pointwise to
  be >= the f01 half-width (e17_dev.check_not_narrower; RuntimeError, the deployment goes to failures.csv).
The S family (both sides floored at phi > 0.01) is not computed (not asked for the IGNNK rows).

Outputs (in --out-dir; written as e10_local.write_outputs after every deployment, deploy.csv last; --resume keeps the
deployments of deploy.csv and refuses an output written with another --fold-by): targets.csv (e11_dev.TARGET_COLUMNS,
base "ignnk", OUTPUT_VARIANTS = the eight e17 rows and the six e13 rows; mu NaN for the e17 rows), deploy.csv (the row
of e13_deep.run_deployment plus fold_by, n_pseudo_units, the raw GBM sizes, h_floor_raw_ignnk, h_floor_fXX_ignnk for
phi in e17_dev.PHIS (f_0.01 and the O floors), the floored shares, q_gam_t_global_f01_ignnk, sec_e17_* and
peak_rss_mb_e17), failures.csv, config.json. `compare --new --old` compares the shared rows (the six e13 variants) of
targets.csv and the shared columns of deploy.csv with an e13_deep output directory as written (text), timing and
memory columns excluded.

Run (from the project root; one process = one core; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e17_deep.py run --splits-dir splits/cloud_c9i_20261111 --data-dir data \
    --out-dir runs/_e17_deep_try_$STAMP --log-file runs/_e17_deep_try_$STAMP/run.log \
    --datasets aqi36 --schemes cluster --deploy-start 30 --deploy-end 31
    (administrative pool: --splits-dir splits/admin_fam_20261112 --fold-by mask --datasets aqi437 --schemes cluster
    --deploy-start 1000 --deploy-end 1001)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import platform
import shlex
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_info, threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_common as ec
import e7_ours as eo
import e10_local as e10
import e11_dev as e11
import e12_ours as e12
import e12_splits as es
import e13_deep as e13
import e17_dev as e17
from uk_gate1 import Dataset, stable_seed

__all__ = ["BASE", "E13_VARIANTS", "E17_VARIANTS", "FOLD_BY", "OUTPUT_VARIANTS", "Captured", "E17Widths",
           "compare_dirs", "e17_widths", "main", "run_deployment", "unit_folds"]

logger = logging.getLogger(__name__)

BASE = "ignnk"
ALPHA = e11.ALPHA
# literals (cloud/check_chunk_e17deep.py reads them with ast, without importing torch); tests check them against
# e17_dev.o_variants and e13_deep.VARIANTS
E17_VARIANTS = ("gam_t_global_f01", "gam_t_match_f01", "gam_t_global_o25", "gam_t_match_o25", "gam_t_global_o50",
                "gam_t_match_o50", "gam_t_global_o75", "gam_t_match_o75")
E13_VARIANTS = ("loo_global_sc", "loo_t_sc", "gamma_global", "g", "gam_nt_global", "t_gbm")
OUTPUT_VARIANTS: tuple[str, ...] = (*E17_VARIANTS, *E13_VARIANTS)
FOLD_BY: tuple[str, ...] = e17.FOLD_BY
FLOOR_PHIS: tuple[float, ...] = (e11.FLOOR_Q, *e17.O_PHIS)
E17_STAGES = ("gbm_raw", "variants", "total")
CODE_FILES = ("e17_deep.py", "e17_dev.py", *e13.CODE_FILES)
TARGET_KEY = ["dataset", "scheme", "deploy", "sensor", "base", "variant"]
DEPLOY_KEY = ["dataset", "scheme", "deploy"]
NOT_COMPARED = ("sec_", "load1", "peak_rss_mb")
NAN = float("nan")


# ----------------------------------------------------------------------------- the e17 rows on given inputs


@dataclass(frozen=True)
class Captured:
    """The inputs e13_deep.calibrate received for one deployment."""

    geo: e13.Geometry
    times: e13.TimeScheme
    feats: e13.Features
    scores: e13.BaseScores


@dataclass(frozen=True)
class E17Widths:
    """The e17 rows of one deployment and base.

    Attributes:
        targets: targets.csv rows of E17_VARIANTS.
        w: {variant: (n_test, n_t) half-widths}.
        record: deploy.csv fields (suffix _<base>) and fold_by, n_pseudo_units.
        sec: Seconds of gbm_raw and variants.
    """

    targets: pd.DataFrame
    w: dict[str, np.ndarray]
    record: dict[str, object]
    sec: dict[str, float]


def unit_folds(geo: e13.Geometry, n_sens: int, base: str, fold_by: str) -> np.ndarray:
    """Fold of every pseudo-unit for the raw-score scale.

    Args:
        geo: Geometry (key, masks, unit_sensor).
        n_sens: Sensors of the dataset.
        base: Base name (last part of the sensor-fold seed).
        fold_by: "sensor" (the folds of t_gbm) or "mask" (e17_dev.mask_folds).

    Returns:
        (N_u,) folds 0..N_FOLDS-1 (sensor folds may hold -1 for units without a fold, as e11_dev.sensor_folds).

    Raises:
        ValueError: If fold_by is unknown or there are fewer masks than folds (mask).
        RuntimeError: If the masks do not give geo.unit_sensor.
    """
    name, sch, dep = geo.key
    if fold_by == "sensor":
        rng = np.random.default_rng(stable_seed("e11-gbm", name, sch, dep, base))
        return e11.sensor_folds(np.unique(geo.unit_sensor), n_sens, e11.N_FOLDS, rng)[geo.unit_sensor]
    if fold_by != "mask":
        raise ValueError(f"unknown fold_by {fold_by!r}")
    sensor_u, mask_u = ec.unit_index(geo.masks)
    if not np.array_equal(sensor_u, geo.unit_sensor):
        raise RuntimeError(f"{geo.key}: the masks do not give unit_sensor")
    return e17.mask_folds(mask_u, len(geo.masks), e11.N_FOLDS, stable_seed("e17-fold-mask", name, sch, dep))


def e17_widths(ds: Dataset, cap: Captured, base: str = BASE, fold_by: str = "sensor") -> E17Widths:
    """gam_t_<cal>_f01 and gam_t_<cal>_oXX of one deployment and base from the calibration inputs (no backbone).

    The computations of e17_dev.run_one (lines 284-332) on the inputs of e13_deep.calibrate: the raw-score scale
    e12_ours.fit_scale, f_phi = e17_dev.floor_quantile, half-widths e12_ours.scaled_halfwidths, evaluation
    e11_dev.evaluate; q0 as e13_deep.calibrate.

    Args:
        ds: Dataset (dist only).
        cap: Geometry, times, features and the four base inputs.
        base: Base name (outputs and the last part of the seeds).
        fold_by: Folds of the scale: "sensor" or "mask".

    Returns:
        E17Widths.

    Raises:
        ValueError: If fold_by is unknown, a GBM fold has no training rows, or a floor quantile cannot be taken.
        RuntimeError: If a floor is not positive or an O half-width is below its f01 half-width.
    """
    geo, times, feats, scores = cap.geo, cap.times, cap.feats, cap.scores
    name, sch, dep = geo.key
    nt = geo.unobs.size
    s = scores.s_gamma
    sec = dict.fromkeys(("gbm_raw", "variants"), 0.0)
    t0 = time.perf_counter()
    fold = unit_folds(geo, ds.dist.shape[0], base, fold_by)
    seed_raw = stable_seed("e12-gbm-raw", name, sch, dep, base)
    raw = e12.fit_scale(s, feats.feats_u, feats.log_d1_u, geo.eps, fold, times.h_fit, times.h_cal, feats.x_t, seed_raw,
                        np.random.default_rng(seed_raw))
    sec["gbm_raw"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    s_half = s[:, times.h_cal].astype(np.float64)
    ones = np.ones(nt)
    fin_u = np.isfinite(raw.h_u)
    w: dict[str, np.ndarray] = {}
    record: dict[str, object] = {"fold_by": fold_by, "n_pseudo_units": int(geo.unit_sensor.size)}
    for phi in FLOOR_PHIS:
        xx = e17.phi_tag(phi)
        f = e17.floor_quantile(raw.h_u, raw.floor, phi)
        if not (math.isfinite(f) and f > 0):
            raise RuntimeError(f"floor f_{xx} = {f} is not positive")
        h_t = e17.raise_floor(raw.h_t, f)
        if math.isclose(phi, e11.FLOOR_Q):
            h_u = e17.raise_floor(raw.h_u, f)
            w["gam_t_global_f01"] = e12.scaled_halfwidths(s_half, h_u, None, ones, h_t)
            w["gam_t_match_f01"] = e12.scaled_halfwidths(s_half, h_u, geo.m_idx, ones, h_t)
            record[f"q_gam_t_global_f01_{base}"] = e12.global_q(s_half / h_u)
        else:  # target side only: scores and q of f01 (raw.h_u as is), h_t raised to f_phi
            for cal, idx in (("global", None), ("match", geo.m_idx)):
                w_o = e12.scaled_halfwidths(s_half, raw.h_u, idx, ones, h_t)
                e17.check_not_narrower(w_o, w[f"gam_t_{cal}_f01"], f"{geo.key} {base} gam_t_{cal}_o{xx}")
                w[f"gam_t_{cal}_o{xx}"] = w_o
        record.update({
            f"h_floor_f{xx}_{base}": f,
            f"floored_u_f{xx}_{base}": float(np.mean(raw.h_u[fin_u] <= f)) if fin_u.any() else NAN,
            f"floored_t_f{xx}_{base}": float(np.mean(raw.h_t <= f)) if raw.h_t.size else NAN,
        })
    q0 = np.asarray(eo.needed_halfwidth(scores.abs_err.T, ALPHA), dtype=np.float64)
    frames: list[pd.DataFrame] = []
    for var in E17_VARIANTS:
        cov, width, isc, n_pairs, kappa = e11.evaluate(scores.abs_err, scores.keep, w[var], ALPHA)
        frames.append(pd.DataFrame({
            "dataset": name, "scheme": sch, "deploy": dep, "sensor": geo.unobs, "base": base, "variant": var,
            "cov": cov, "width": width, "is": isc, "n_pairs": n_pairs, "q0": q0, "kappa": kappa,
            "mu": np.full(nt, np.nan), "log_d1": geo.phi_t[:, 0], "n_dom": geo.n_dom, "flag": geo.flag,
            "m": np.full(nt, np.nan),
        }))
    sec["variants"] = time.perf_counter() - t0
    record.update({f"n_gbm_raw_{base}": raw.n_samples, f"n_gbm_raw_valid_{base}": raw.n_valid,
                   f"gbm_raw_iter_{base}": raw.n_iter, f"h_floor_raw_{base}": raw.floor})
    targets = pd.concat(frames, ignore_index=True)[list(e11.TARGET_COLUMNS)]
    return E17Widths(targets=targets, w=w, record=record, sec=sec)


# ----------------------------------------------------------------------------- one deployment


def run_deployment(ds: Dataset, scheme: str, i: int, cfg: ec.E7Config, bb: e13.Backbone, fold_by: str = "sensor"
                   ) -> tuple[pd.DataFrame, dict[str, object]]:
    """e13_deep.run_deployment unchanged, then the e17 rows on the inputs its calibrate received.

    Args:
        ds: Dataset.
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E11 settings.
        bb: IGNNK configuration and W of the dataset.
        fold_by: Folds of the raw-score scale.

    Returns:
        (targets.csv rows: E17_VARIANTS then E13_VARIANTS, deploy.csv row).

    Raises:
        RuntimeError: If calibrate was not called exactly once, or as e17_widths.
        ValueError: As e17_widths.
    """
    if fold_by not in FOLD_BY:
        raise ValueError(f"unknown fold_by {fold_by!r}")
    seen: list[Captured] = []
    original: Callable[..., e13.Calibrated] = e13.calibrate

    def keep_inputs(ds_: Dataset, geo: e13.Geometry, times: e13.TimeScheme, feats: e13.Features,
                    scores: e13.BaseScores, base: str) -> e13.Calibrated:
        seen.append(Captured(geo=geo, times=times, feats=feats, scores=scores))
        return original(ds_, geo, times, feats, scores, base)

    e13.calibrate = keep_inputs
    try:
        t13, row13 = e13.run_deployment(ds, scheme, i, cfg, bb)
    finally:
        e13.calibrate = original
    if len(seen) != 1:
        raise RuntimeError(f"e13_deep.calibrate was called {len(seen)} times")
    t_all = time.perf_counter()
    res = e17_widths(ds, seen[0], BASE, fold_by)
    sec = {**res.sec, "total": time.perf_counter() - t_all}
    row: dict[str, object] = {**row13, **res.record, **{f"sec_e17_{k}": v for k, v in sec.items()},
                              "peak_rss_mb_e17": e13._peak_rss_mb()}
    bits = []
    for var in ("gam_t_global_f01", "gam_t_match_f01", "gam_t_global_o50"):
        sel = res.targets[res.targets["variant"] == var]
        tot = sel["n_pairs"].sum()
        bits.append(f"{var} {float((sel['cov'] * sel['n_pairs']).sum() / tot) if tot else NAN:.3f}")
    logger.info("%s %s #%d e17 fold_by %s | cov %s | %.1fs after e13 (gbm raw %.1f) | peak %.0f MB", ds.name,
                scheme, i, fold_by, ", ".join(bits), sec["total"], sec["gbm_raw"], row["peak_rss_mb_e17"])
    out = pd.concat([res.targets, t13], ignore_index=True)[list(e11.TARGET_COLUMNS)]
    return out, row


# ----------------------------------------------------------------------------- run


def _snapshot(args: argparse.Namespace, cfg: ec.E7Config, backbones: dict[str, e13.Backbone]) -> dict[str, object]:
    """config.json: design, settings, seeds, external file, splits, code sha256, command, environment."""
    command = " ".join(f"{k}={os.environ.get(k)}" for k in e11.ENV_THREADS if os.environ.get(k) is not None)
    command = f"{command} {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    env = e10._environment(args.data_dir, args.datasets)
    env["code_sha256"] = {f: e10._sha256(_CODE_DIR / f) for f in CODE_FILES if (_CODE_DIR / f).exists()}
    env["thread_pools"] = ", ".join(f"{d.get('internal_api')}:{d.get('num_threads')}" for d in threadpool_info())
    env.update({"torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(), "machine": platform.machine()})
    return {
        "config": dataclasses.asdict(cfg),
        "e17deep": {
            "design": "plan/E17_design.md 2.1 and 3 (IGNNK); plan/E13_design.md 8", "base": BASE, "alpha": ALPHA,
            "output_variants": list(OUTPUT_VARIANTS), "e17_variants": list(E17_VARIANTS),
            "e13_variants": list(E13_VARIANTS), "floor_phis": list(FLOOR_PHIS), "fold_by": args.fold_by,
            "fold_rule": ("sensor: e11_dev.sensor_folds(unique unit sensors, n_sensors, N_FOLDS, default_rng("
                          "stable_seed('e11-gbm', dataset, scheme, deploy, 'ignnk')))[unit_sensor] (t_gbm's folds)"
                          if args.fold_by == "sensor" else
                          "mask: e17_dev.mask_folds, seed stable_seed('e17-fold-mask', dataset, scheme, deploy)"),
            "floor_rule": "f_phi = numpy linear quantile of the finite pseudo-unit predictions on H_cal; f01: h_u, h_t "
                          "floored at f_0.01 (ScaleFit.floor); O: h_t = max(h_t, f_phi), q of f01",
            "seeds": [f"stable_seed('e12-gbm-raw', dataset, scheme, deploy, '{BASE}') (raw-score scale)",
                      "stable_seed('e17-fold-mask', dataset, scheme, deploy) (fold_by mask)",
                      "e13_deep.run_deployment seeds unchanged"],
            "gbm": e11.GBM_PARAMS, "gbm_max_samples": e11.GBM_MAX_SAMPLES, "n_folds": e11.N_FOLDS,
            "ignnk": {name: {"config": dataclasses.asdict(b.cfg), "graph": b.graph_info}
                      for name, b in backbones.items()},
            "external": e13._external_files(), "splits": e13._splits_summary(Path(args.splits_dir), args.datasets)},
        "args": {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
                 for k, v in vars(args).items() if k != "func"},
        "argv": sys.argv, "command": command, "environment": env,
    }


def _run(args: argparse.Namespace) -> None:
    """Body of the run subcommand (outputs and resume as e13_deep._run)."""
    cfg = dataclasses.replace(ec.E7Config(), k_u=e11.K_U)
    targets: list[pd.DataFrame] = []
    deploys: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    done: set[tuple[str, str, int]] = set()
    if args.resume and (args.out_dir / "deploy.csv").exists():
        old = pd.read_csv(args.out_dir / "deploy.csv", usecols=lambda col: col == "fold_by")
        if "fold_by" in old and set(old["fold_by"].astype(str)) - {args.fold_by}:
            raise SystemExit(f"{args.out_dir}: deploy.csv was written with fold_by {sorted(set(old['fold_by']))}, "
                             f"not {args.fold_by}")
        targets, deploys, failures, done = e10._resume_state(args.out_dir)
        logger.info("resume: %d deployments already in %s", len(done), args.out_dir)
    backbones = {name: e13.make_backbone(args.data_dir, name, args.epochs) for name in args.datasets}
    cfg_path = args.out_dir / "config.json"
    if cfg_path.exists():
        cfg_path = args.out_dir / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(_snapshot(args, cfg, backbones), indent=2, default=str))
    logger.info("E17 IGNNK -> %s; fold_by %s; datasets %s; schemes %s; deployments %d..%d; epochs %s; torch %d",
                args.out_dir, args.fold_by, args.datasets, args.schemes, args.deploy_start, args.deploy_end - 1,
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
    """The run subcommand: frozen splits, one thread everywhere, deployment after deployment."""
    args.out_dir.mkdir(parents=True, exist_ok=args.resume)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file), logging.StreamHandler()], force=True)
    e13._thread_setup()
    restore = es.install(args.splits_dir)
    try:
        with threadpool_limits(limits=1):
            _run(args)
    finally:
        restore()
    return 0


# ----------------------------------------------------------------------------- compare


def _read_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def compare_dirs(new: Path, old: Path, variants: Sequence[str] = E13_VARIANTS) -> dict[str, dict[str, object]]:
    """Compare an e17_deep output directory with an e13_deep one as written (text).

    targets.csv: the rows of variants, restricted to the deployments of new; deploy.csv: the columns present in
    both, timing and memory columns (NOT_COMPARED prefixes) excluded.

    Returns:
        {file: rows_new, rows_old, rows_diff (-1 if the keys differ), cells_diff, cols_compared, cols_diff}.
    """
    out: dict[str, dict[str, object]] = {}
    for fname, key in (("targets.csv", TARGET_KEY), ("deploy.csv", DEPLOY_KEY)):
        a, b = _read_text(new / fname), _read_text(old / fname)
        if fname == "targets.csv":
            a, b = a[a["variant"].isin(variants)], b[b["variant"].isin(variants)]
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


def _cmd_compare(args: argparse.Namespace) -> int:
    res = compare_dirs(args.new, args.old)
    lines = [f"new {args.new}", f"old {args.old}", f"variants {list(E13_VARIANTS)}"]
    for fname, r in res.items():
        lines.append(f"{fname}: rows new {r['rows_new']}, rows old {r['rows_old']}, columns compared "
                     f"{r['cols_compared']}, differing rows {r['rows_diff']}, differing cells {r['cells_diff']}"
                     + (f", differing columns {r['cols_diff']}" if r["cols_diff"] else ""))
    same = all(r["rows_diff"] == 0 and int(str(r["rows_new"])) > 0 for r in res.values())
    lines.append("IDENTICAL" if same else "DIFFERENT")
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if args.out is not None:
        with args.out.open("a") as fh:
            fh.write(text)
    return 0 if same else 1


# ----------------------------------------------------------------------------- main


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="IGNNK, the six e13 variants and the e17 rows on the frozen splits")
    run.add_argument("--splits-dir", type=Path, required=True, help="directory of e12_splits.py dump files")
    run.add_argument("--data-dir", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--log-file", type=Path, required=True)
    run.add_argument("--datasets", nargs="+", required=True, choices=list(e13.DATASETS))
    run.add_argument("--schemes", nargs="+", default=list(e13.SCHEMES), choices=list(e13.SCHEMES))
    run.add_argument("--deploy-start", type=int, required=True)
    run.add_argument("--deploy-end", type=int, required=True, help="exclusive")
    run.add_argument("--fold-by", choices=list(FOLD_BY), default="sensor",
                     help="folds of the raw-score scale: by sensor (t_gbm's folds, default) or by mask of Gamma")
    run.add_argument("--resume", action="store_true",
                     help="allow an existing --out-dir and skip the deployments already in its deploy.csv")
    run.add_argument("--epochs", type=int, default=None, help="epochs instead of the official 750 (tests)")
    run.set_defaults(func=_cmd_run)
    cmp = sub.add_parser("compare", help="compare the six e13 rows and deploy.csv with an e13_deep output directory")
    cmp.add_argument("--new", type=Path, required=True)
    cmp.add_argument("--old", type=Path, required=True)
    cmp.add_argument("--out", type=Path, default=None)
    cmp.set_defaults(func=_cmd_compare)
    args = parser.parse_args(argv)
    if args.command == "run" and args.deploy_end <= args.deploy_start:
        parser.error("--deploy-end must exceed --deploy-start")
    return args


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the subcommand.

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status (compare: 0 identical, 1 different).
    """
    args = _parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
