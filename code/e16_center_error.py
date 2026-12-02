"""E16: point-prediction error of the interval centres at the hidden sensors (SW family vs the KRG / LR predictors).

SW and GSCP centre their intervals on their own per-time kriging mean; the other methods centre on the KRG or LR
predictor. This script measures how far apart the centres are. For every deployment it rebuilds the E12 heavy
deployment context (code/uk_e7_heavy.py DeployContext on the frozen splits of e12_splits.install, the same
uk_e6.register(), E7Config() and HeavyConfig() as code/e12_opponents.py heavy), runs the snapshot methods
sw_snap_global, sw_snap_local and gscp_snap_global with the same per-time 2:1 split and the same e7_opponents calls as
uk_e7_heavy.run_snap (sLSCP and the naive split are not run: they do not change these three), and builds the KRG and
LR predictions of the same context (ctx.targets). On the same valid (time, target) pairs ctx.keep (the `keep` of every
snapshot MethodResult and the pair set of mae_lr / mae_krg in the e12_cheap and e12_heavy deploy.csv) it reports
MAE = mean |y - centre| and RMSE of each centre. The interval metrics of the three snapshot methods (hv.evaluate) and
the MAE of KRG / LR are compared with runs/e12_heavy (metrics.csv, deploy.csv) and runs/e12_cheap (deploy.csv) of the
same deployment (relative tolerance REL_TOL; exact matches are counted too).

Outputs in --out-dir: deploy.csv (one row per deployment; rewritten after each, so a rerun skips what is in it),
failures.csv (if any), summary.md (per cell: mean MAE / RMSE of every centre; geometric mean and t 95% interval of the
per-deployment MAE ratios sw_snap_global / krg and / lr, e13_admin_report.geo_interval), config.json, e16.log,
DONE (finish time and deployment count) or FAILED (reason).

Default range: aqi36, aqi437, aqs_pm25, aurn_pm25, nrel_al x cluster, isolated x the first 10 deployments of the report
set (30-39; aqs_pm25 10-19). --deploy-start / --deploy-end override the range for all datasets. --workers N runs N
single-thread processes (multiprocessing pool, the parent writes); --workers 1 runs in this process.

Run (from the project root):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I code/e16_center_error.py --data-dir data --splits-dir splits/cloud_c9i_20261111 \
    --out-dir runs/e16_center_error_$STAMP --workers 2
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import functools
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import platform
import re
import resource
import shlex
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_common as ec
import e12_splits
import uk_e6
import uk_e7_heavy as hv

__all__ = ["CENTRES", "PREDICTORS", "build_tasks", "cell_summary", "centre_errors", "deployment_row", "load_done",
           "main", "pending", "rel_diff"]

logger = logging.getLogger(__name__)

NETWORKS = ("aqi36", "aqi437", "aqs_pm25", "aurn_pm25", "nrel_al")
SCHEMES = ("cluster", "isolated")
REPORT_START = {"aqi36": 30, "aqi437": 30, "aqs_pm25": 10, "aurn_pm25": 30, "nrel_al": 30}
N_DEPLOY = 10
CENTRES = ("sw_snap_global", "sw_snap_local", "gscp_snap_global")
PREDICTORS = ("krg", "lr")
CHECK_METRICS = ("n_test_pairs", "cov", "width", "is_mean", "width_finite", "is_finite")
KEY = ["dataset", "scheme", "deploy"]
# The E12 runs were made on Linux x86_64; the kriging solves differ from macOS arm64 in about the 8th significant
# digit (aqi36 cluster #30: max relative difference 1.8e-8, while the macOS dry run of the same E12 driver,
# runs/_e12_dryrun_20261111_064757, is bit-identical to this script). Exact matches are counted separately.
REL_TOL = 1e-6
_BLOCK_RE = re.compile(r"^(?P<ds>.+)_(?P<scheme>random|cluster|isolated)_(?P<a>\d+)_(?P<b>\d+)$")
_TASK_ERRORS = (ValueError, RuntimeError, KeyError, FloatingPointError, MemoryError)
CODE_FILES = ("e16_center_error.py", "uk_e7_heavy.py", "e7_opponents.py", "e7_common.py", "e7_ours.py", "e12_splits.py",
              "e12_opponents.py", "uk_e6.py", "uk_e7.py", "uk_gate1.py", "uk_core.py", "e10_local.py",
              "e13_admin_report.py", "uk_e7_report.py")


# ----------------------------------------------------------------------------- pure pieces (tested)


def centre_errors(resid: np.ndarray, keep: np.ndarray) -> tuple[int, float, float]:
    """Number of valid pairs, MAE and RMSE of y - centre over the valid pairs.

    Args:
        resid: (n_times, n_targets) signed y - centre (anything, NaN included, where keep is False).
        keep: (n_times, n_targets) valid pairs.

    Returns:
        (n, mae, rmse); mae and rmse NaN when n = 0.

    Raises:
        ValueError: If a valid pair has a non-finite residual or the shapes differ.
    """
    resid, keep = np.asarray(resid, dtype=np.float64), np.asarray(keep, dtype=bool)
    if resid.shape != keep.shape:
        raise ValueError(f"shape {resid.shape} != keep {keep.shape}")
    r = resid[keep]
    if not np.all(np.isfinite(r)):
        raise ValueError("non-finite residual at a valid pair")
    if r.size == 0:
        return 0, float("nan"), float("nan")
    return int(r.size), float(np.abs(r).mean()), float(np.sqrt(np.mean(r * r)))


def rel_diff(a: float, b: float) -> float:
    """|a - b| / |b| (0 if both are equal, inf if exactly one is non-finite or b = 0 != a)."""
    a, b = float(a), float(b)
    if a == b or (math.isnan(a) and math.isnan(b)):
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)) or b == 0.0:
        return float("inf")
    return abs(a - b) / abs(b)


def build_tasks(datasets: Iterable[str], schemes: Iterable[str], start: int | None, end: int | None
                ) -> list[tuple[str, str, int]]:
    """(dataset, scheme, deploy) of the run: the report-set default per dataset unless start / end are given."""
    out = []
    for d in datasets:
        a = REPORT_START[d] if start is None else start
        b = a + N_DEPLOY if end is None else end
        out.extend((d, s, i) for s in schemes for i in range(a, b))
    return out


def load_done(out_dir: Path) -> pd.DataFrame:
    """Rows of an existing deploy.csv (empty frame if none)."""
    p = out_dir / "deploy.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=KEY)


def pending(tasks: list[tuple[str, str, int]], done: pd.DataFrame) -> list[tuple[str, str, int]]:
    """Tasks whose (dataset, scheme, deploy) is not in done."""
    have = set(zip(done["dataset"].astype(str), done["scheme"].astype(str), done["deploy"].astype(int)))
    return [t for t in tasks if t not in have]


def cell_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, scheme): mean MAE / RMSE of every centre and the paired MAE ratios.

    The ratio of a deployment is mae_sw_snap_global / mae_<p> of the same row; geometric mean and t 95% interval of
    the log ratios (e13_admin_report.geo_interval; rows with a non-finite or non-positive ratio are dropped there).

    Args:
        df: deploy.csv rows.

    Returns:
        Frame with dataset, scheme, n_deploy, mae_<c>, rmse_<c> and ratio_sw_global_<p>_{gm,lo,hi,n}.
    """
    import e13_admin_report as ear  # heavy import, only needed here

    rows = []
    for (d, s), g in df.groupby(["dataset", "scheme"], sort=False):
        row: dict[str, Any] = {"dataset": d, "scheme": s, "n_deploy": len(g)}
        for c in (*CENTRES, *PREDICTORS):
            row[f"mae_{c}"] = float(g[f"mae_{c}"].mean())
            row[f"rmse_{c}"] = float(g[f"rmse_{c}"].mean())
        for p in PREDICTORS:
            iv = ear.geo_interval((g["mae_sw_snap_global"] / g[f"mae_{p}"]).to_numpy())
            row.update({f"ratio_sw_global_{p}_gm": iv.mean, f"ratio_sw_global_{p}_lo": iv.lo,
                        f"ratio_sw_global_{p}_hi": iv.hi, f"ratio_sw_global_{p}_n": iv.n})
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- one deployment


def deployment_row(ds: Any, scheme: str, i: int, cfg: ec.E7Config, hcfg: hv.HeavyConfig) -> dict[str, Any]:
    """MAE / RMSE of the three snapshot centres and of KRG / LR, and the snapshot interval metrics, of one deployment.

    Args:
        ds: Dataset (ec.load, splits installed).
        scheme: Hold-out scheme.
        i: Deployment index.
        cfg: E7 settings (E7Config(), as the heavy driver).
        hcfg: Heavy settings.

    Returns:
        One deploy.csv row.
    """
    t0 = time.perf_counter()
    ctx = hv.DeployContext(ds, scheme, i, cfg, hcfg, use_sp=True)
    geom_l, geom_g = ctx.geom("local"), ctx.geom("global")
    # eta only enters sLSCP, which is not run here
    fns = {m: f for m, f in hv._snap_fns(geom_l, geom_g, cfg.alpha, float("nan")).items() if m in CENTRES}
    shape = (ctx.ts_test.size, ctx.unobs.size)
    centre = {m: np.zeros(shape) for m in fns}
    half = {m: np.zeros(shape) for m in fns}
    for r, t in enumerate(ctx.ts_test):
        fit, cal = hv.snapshot_split(ctx.ds, ctx.obs, ctx.parts, int(t))
        z = ctx.ds.values[t, ctx.obs]
        for m, fn in fns.items():
            iv = fn(z, fit, cal)
            centre[m][r], half[m][r] = iv.center, iv.half
    sec_snap = time.perf_counter() - t0
    keep = ctx.keep
    preds = ctx.targets.preds
    row: dict[str, Any] = {"dataset": ds.name, "scheme": scheme, "deploy": i, "n_unobserved": int(ctx.unobs.size),
                           "n_observed": int(ctx.obs.size), "n_test_t": int(ctx.ts_test.size)}
    n_pairs = None
    no_flag = np.zeros(ctx.unobs.size, dtype=bool)
    for m in CENTRES:
        resid = ctx.y_t - centre[m]
        n, mae, rmse = centre_errors(resid, keep)
        n_pairs = n
        row[f"mae_{m}"], row[f"rmse_{m}"] = mae, rmse
        met, _ = hv.evaluate(hv.MethodResult.symmetric(m, "gp", "abs", resid, half[m], keep, 0.0), no_flag, cfg.alpha)
        row.update({f"{m}__{k}": met[k] for k in CHECK_METRICS})
    for p in PREDICTORS:
        n, mae, rmse = centre_errors(ctx.y_t - preds[p], keep)
        row[f"mae_{p}"], row[f"rmse_{p}"] = mae, rmse
    row["n_pairs"] = n_pairs
    row["sec_snap"] = sec_snap
    row["sec_total"] = time.perf_counter() - t0
    row["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)
    row["pid"] = os.getpid()
    return row


# ----------------------------------------------------------------------------- workers


@functools.lru_cache(maxsize=1)
def _dataset(data_dir: str, name: str) -> Any:
    """Loaded dataset (one kept per process; tasks are ordered by dataset)."""
    return ec.load(data_dir, name, ec.E7Config())


def _init(splits_dir: str) -> None:
    """Process setup of code/e12_opponents.py heavy: frozen splits and the E6 datasets."""
    e12_splits.install(splits_dir)
    uk_e6.register()


def _work(args: tuple[str, str, str, int]) -> dict[str, Any]:
    """One task; returns {"row": ...} or {"error": ...}."""
    data_dir, d, s, i = args
    try:
        return {"row": deployment_row(_dataset(data_dir, d), s, i, ec.E7Config(), hv.HeavyConfig())}
    except _TASK_ERRORS as exc:
        logger.exception("%s %s #%d failed", d, s, i)
        return {"error": {"dataset": d, "scheme": s, "deploy": i, "error": repr(exc)}}


# ----------------------------------------------------------------------------- checks against E12


class _Reference:
    """E12 heavy (metrics.csv, deploy.csv) and cheap (deploy.csv) values of a deployment."""

    def __init__(self, heavy_dir: Path, cheap_dir: Path) -> None:
        self.blocks = {k: self._index(p) for k, p in (("heavy", heavy_dir), ("cheap", cheap_dir))}

    @staticmethod
    def _index(root: Path) -> list[tuple[str, str, int, int, Path]]:
        if not root.is_dir():
            return []
        out = []
        for p in sorted(root.iterdir()):
            mt = _BLOCK_RE.match(p.name)
            if mt and p.is_dir():
                out.append((mt["ds"], mt["scheme"], int(mt["a"]), int(mt["b"]), p))
        return out

    @staticmethod
    @functools.lru_cache(maxsize=64)
    def _csv(path: Path) -> pd.DataFrame | None:
        return pd.read_csv(path) if path.exists() else None

    def rows(self, kind: str, file: str, d: str, s: str, i: int) -> pd.DataFrame | None:
        """Rows of <file> of the first block of kind that holds the deployment, or None."""
        for bd, bs, a, b, p in self.blocks[kind]:
            if bd == d and bs == s and a <= i < b:
                df = self._csv(p / file)
                if df is None:
                    continue
                sel = df[(df["dataset"] == d) & (df["scheme"] == s) & (df["deploy"] == i)]
                if len(sel):
                    return sel
        return None

    def check(self, row: dict[str, Any]) -> dict[str, Any]:
        """Comparison columns of a computed row: max relative difference, exact count, match flag."""
        d, s, i = row["dataset"], row["scheme"], int(row["deploy"])
        out: dict[str, Any] = {}
        hm = self.rows("heavy", "metrics.csv", d, s, i)
        hd = self.rows("heavy", "deploy.csv", d, s, i)
        diffs: list[float] = []
        exact3: list[bool] = []  # cov, width, is_mean bit for bit (the columns of the acceptance check)
        if hm is not None:
            for m in CENTRES:
                r = hm[(hm["method"] == m) & (hm["predictor"] == "gp")]
                if len(r) != 1:
                    diffs.append(float("inf"))
                    exact3.append(False)
                    continue
                diffs.extend(rel_diff(row[f"{m}__{k}"], r.iloc[0][k]) for k in CHECK_METRICS)
                exact3.extend(rel_diff(row[f"{m}__{k}"], r.iloc[0][k]) == 0.0 for k in ("cov", "width", "is_mean"))
        out["heavy_exact_cov_width_is"] = bool(exact3) and all(exact3)
        out["heavy_found"] = hm is not None
        out["heavy_n_values"] = len(diffs)
        out["heavy_n_exact"] = int(sum(x == 0.0 for x in diffs))
        out["heavy_max_rel"] = max(diffs) if diffs else float("nan")
        out["heavy_match"] = bool(diffs) and max(diffs) <= REL_TOL
        for kind, dep in (("heavy", hd), ("cheap", self.rows("cheap", "deploy.csv", d, s, i))):
            vals = [] if dep is None else [rel_diff(row[f"mae_{p}"], dep.iloc[0][f"mae_{p}"]) for p in PREDICTORS]
            if dep is not None:
                vals.append(rel_diff(row["n_pairs"], dep.iloc[0]["n_test_pairs"]))
                out.update({f"{kind}_mae_{p}": float(dep.iloc[0][f"mae_{p}"]) for p in PREDICTORS})
            out[f"{kind}_mae_max_rel"] = max(vals) if vals else float("nan")
            out[f"{kind}_mae_match"] = bool(vals) and max(vals) <= REL_TOL
        return out


# ----------------------------------------------------------------------------- outputs


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _config(args: argparse.Namespace, tasks: list[tuple[str, str, int]]) -> dict[str, Any]:
    import e12_opponents
    import scipy
    import sklearn
    return {
        "argv": sys.argv, "command": " ".join(f"{k}={os.environ[k]}" for k in hv.ENV_THREADS if k in os.environ)
        + f" {shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv),
        "args": {k: str(v) for k, v in vars(args).items()}, "n_tasks": len(tasks), "tasks": tasks,
        "centres": CENTRES, "predictors": PREDICTORS, "rel_tol": REL_TOL,
        "e7_config": dataclasses.asdict(ec.E7Config()), "heavy_config": dataclasses.asdict(hv.HeavyConfig()),
        "code_sha256": {f: _sha256(_CODE_DIR / f) for f in CODE_FILES},
        "data_sha256": {d: _sha256(Path(args.data_dir) / "clean" / f"{d}.npz") for d in args.datasets},
        "splits": e12_opponents.splits_summary(Path(args.splits_dir)),
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__},
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }


def _fmt(x: float, digits: int = 4) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}g}"


_CHECK_TEXT = {
    "heavy_exact_cov_width_is": "snapshot cov, width, is_mean bit-identical to e12_heavy metrics.csv (no tolerance)",
    "heavy_match": "snapshot cov/width/is_mean/width_finite/is_finite/n_test_pairs = e12_heavy metrics.csv",
    "heavy_mae_match": "KRG/LR MAE and pairs = e12_heavy deploy.csv",
    "cheap_mae_match": "KRG/LR MAE and pairs = e12_cheap deploy.csv",
}


def write_summary(out_dir: Path, df: pd.DataFrame) -> None:
    """summary.md from deploy.csv rows (per-cell means and ratios, plus the E12 check counts)."""
    cs = cell_summary(df)
    cols = [*CENTRES, *PREDICTORS]
    lines = ["# E16 centre error (MAE at the hidden sensors, valid test pairs)", "",
             (f"{len(df)} deployments. Ratio = per-deployment MAE(sw_snap_global) / MAE(predictor); geometric mean "
              "[t 95% interval of the log ratios] (e13_admin_report.geo_interval)."), "",
             "| dataset | scheme | n | " + " | ".join(f"MAE {c}" for c in cols)
             + " | SW-g / KRG | SW-g / LR |", "|" + "---|" * (3 + len(cols) + 2)]
    for _, r in cs.iterrows():
        rat = [f"{_fmt(r[f'ratio_sw_global_{p}_gm'])} [{_fmt(r[f'ratio_sw_global_{p}_lo'])}, "
               f"{_fmt(r[f'ratio_sw_global_{p}_hi'])}]" for p in PREDICTORS]
        lines.append(f"| {r.dataset} | {r.scheme} | {r.n_deploy} | "
                     + " | ".join(_fmt(r[f"mae_{c}"]) for c in cols) + " | " + " | ".join(rat) + " |")
    lines += ["", "RMSE (mean over deployments):", "", "| dataset | scheme | " + " | ".join(cols) + " |",
              "|" + "---|" * (2 + len(cols))]
    lines += [f"| {r.dataset} | {r.scheme} | " + " | ".join(_fmt(r[f"rmse_{c}"]) for c in cols) + " |"
              for _, r in cs.iterrows()]
    lines += ["", f"Checks against E12 (relative tolerance {REL_TOL:g}):", ""]
    for col, what in _CHECK_TEXT.items():
        if col in df:
            lines.append(f"- {what}: {int(df[col].astype(bool).sum())} of {len(df)}")
    if "heavy_n_exact" in df:
        lines.append(f"- exactly equal snapshot values: {int(df['heavy_n_exact'].sum())} of "
                     f"{int(df['heavy_n_values'].sum())}; max relative difference {df['heavy_max_rel'].max():.3g}")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    write_tex(out_dir, cs, len(df))


_TEX_NAMES = {"aqi36": "AQI-36", "aqi437": "AQI-437", "aqs_pm25": "AQS", "aurn_pm25": "AURN", "nrel_al": "NREL-AL",
              "metr_la": "METR-LA", "pems_bay": "PEMS-BAY"}
_TEX_SCHEMES = {"random": "Random", "cluster": "Cluster", "isolated": "Isolated"}


def write_tex(out_dir: Path, cs: pd.DataFrame, n_deploy: int) -> None:
    """tab_center.tex (a tabular for the supplementary material) from the cell summary.

    Columns: network, hold-out, deployments, MAE of the SW centre (global variogram), of KRG and of LR, and the
    paired ratios SW / KRG and SW / LR (geometric mean with the t 95% interval of the log ratios).

    Args:
        out_dir: Output directory.
        cs: cell_summary rows.
        n_deploy: Number of deployments in deploy.csv (header comment).
    """
    def num(x: float) -> str:
        return f"{x:.3g}" if abs(x) < 100 else f"{x:.1f}"

    lines = [f"% generated by code/e16_center_error.py from deploy.csv ({n_deploy} deployments); see summary.md",
             r"\begin{tabular}{@{}llrrrrll@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{Mean absolute error} & \multicolumn{2}{c}{Ratio [95\% CI]} \\",
             r"\cmidrule(lr){4-6} \cmidrule(lr){7-8}",
             r"Network & Hold-out & $n$ & SW & KRG & LR & SW / KRG & SW / LR \\", r"\midrule"]
    prev = None
    for _, r in cs.iterrows():
        name = _TEX_NAMES.get(str(r.dataset), str(r.dataset))
        rat = [f"{r[f'ratio_sw_global_{p}_gm']:.3f} [{r[f'ratio_sw_global_{p}_lo']:.3f}, "
               f"{r[f'ratio_sw_global_{p}_hi']:.3f}]" for p in PREDICTORS]
        lines.append(f"{name if name != prev else ''} & {_TEX_SCHEMES.get(str(r.scheme), str(r.scheme))} & "
                     f"{int(r.n_deploy)} & {num(r['mae_sw_snap_global'])} & {num(r['mae_krg'])} & "
                     f"{num(r['mae_lr'])} & {rat[0]} & {rat[1]} \\\\ % {r.dataset} {r.scheme}")
        prev = name
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "tab_center.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, run the pending deployments, write deploy.csv after each, then summary.md and DONE."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--log-file", type=Path)
    ap.add_argument("--datasets", nargs="+", default=list(NETWORKS), choices=list(REPORT_START))
    ap.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(hv.SCHEMES))
    ap.add_argument("--deploy-start", type=int)
    ap.add_argument("--deploy-end", type=int, help="exclusive")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--heavy-dir", type=Path, default=Path("runs/e12_heavy"))
    ap.add_argument("--cheap-dir", type=Path, default=Path("runs/e12_cheap"))
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for f in ("DONE", "FAILED"):
        (out / f).unlink(missing_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(processName)s %(message)s",
                        handlers=[logging.FileHandler(args.log_file or out / "e16.log"), logging.StreamHandler()])
    try:
        _run(args, out)
    except BaseException as exc:
        (out / "FAILED").write_text(f"{dt.datetime.now().isoformat(timespec='seconds')}\n{exc!r}\n")
        logger.exception("run failed")
        raise


def _run(args: argparse.Namespace, out: Path) -> None:
    """The body of main (FAILED is written by main on an exception)."""
    tasks = build_tasks(args.datasets, args.schemes, args.deploy_start, args.deploy_end)
    cfg_path = out / "config.json"
    if cfg_path.exists():
        cfg_path = out / f"config.resume_{time.strftime('%Y%m%d_%H%M%S')}.json"
    cfg_path.write_text(json.dumps(_config(args, tasks), indent=2, default=str))
    done = load_done(out)
    todo = pending(tasks, done)
    rows = done.to_dict("records")
    failures: list[dict[str, Any]] = []
    ref = _Reference(args.heavy_dir, args.cheap_dir)
    logger.info("E16 -> %s: %d tasks, %d already done, %d to run, %d workers", out, len(tasks), len(tasks) - len(todo),
                len(todo), args.workers)
    work = [(args.data_dir, d, s, i) for d, s, i in todo]
    if args.workers <= 1:
        _init(args.splits_dir)
        results: Iterable[dict[str, Any]] = map(_work, work)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args.splits_dir,))
        results = pool.imap_unordered(_work, work, chunksize=1)
    try:
        for res in results:
            if "error" in res:
                failures.append(res["error"])
                _write_csv(pd.DataFrame(failures), out / "failures.csv")
                continue
            row = {**res["row"], **ref.check(res["row"])}
            rows.append(row)
            _write_csv(pd.DataFrame(rows), out / "deploy.csv")
            logger.info("%s %s #%d pairs=%d MAE sw_g %.4g sw_l %.4g gscp %.4g krg %.4g lr %.4g | heavy %s (max rel "
                        "%.2g) cheap %s | %.1fs %.0f MB", row["dataset"], row["scheme"], row["deploy"], row["n_pairs"],
                        row["mae_sw_snap_global"], row["mae_sw_snap_local"], row["mae_gscp_snap_global"],
                        row["mae_krg"], row["mae_lr"], row["heavy_match"], row["heavy_max_rel"],
                        row["cheap_mae_match"], row["sec_total"], row["maxrss_mb"])
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    df = pd.DataFrame(rows)
    if len(df):
        write_summary(out, df)
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    if failures:
        (out / "FAILED").write_text(f"{stamp}\n{len(failures)} failed deployments (failures.csv): "
                                    + "; ".join(f"{f['dataset']} {f['scheme']} #{f['deploy']}: {f['error']}"
                                                for f in failures) + "\n")
        logger.error("%d failures", len(failures))
    else:
        (out / "DONE").write_text(f"{stamp}\n{len(df)} deployments in deploy.csv ({len(tasks)} planned)\n")
        logger.info("done: %d deployments -> %s", len(df), out)


if __name__ == "__main__":
    main()
