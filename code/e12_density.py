"""E12 density: how much denser the calibration units of the leave-one-out pool are than the targets of a gap.

Geometry only (no predictions, no readings): for every E12 ours deployment (cloud/make_jobs.E12_OURS_RANGES, three
schemes, frozen splits of splits/cloud_c9i_20261111 read with e12_splits.load_splits; O = all sensors minus T) the
script builds two pools and the target configurations with the functions the method uses:

* leave-one-out pool: e12_ours.loo_masks(O) (one mask {o} per o in O), units by e7_common.pseudo_units;
* Gamma: the stored full pool of the deployment (250 masks), units by e7_common.pseudo_units;
* targets: e7_common.target_geometry(ds, O, T) (context O), as e7_assumptions.prepare_deployment builds phi_t.

Configurations are phi_sph = (log d1, log d5, n_r) (spherical distances, also on the road datasets, as the
matching of prepare_deployment). Sparse order z = phi * uk_e7.SPARSE_SIGN = (log d1, log d5, -n_r); unit u is at
least as sparse as target v when z_u >= z_v in every component (ties count, uk_e7.dominance_count). Per target:

* loo_share_d1 / gam_share_d1: share of the pool's units with log d1 >= log d1(v) (the clamped log of
  feature_transform, the first component of z);
* loo_share_dom / gam_share_dom: share of the pool's units with z_u >= z_v componentwise.

Shares count units (pool rows), not distinct sensors. The pool d1 quantiles (P50, P90, max of the leave-one-out
units' d1 in km, np.percentile with linear interpolation) are computed per deployment; "above_loo_p90" is d1(v) >
the deployment's P90. The target log d1 is checked against runs/e11_full/*/targets.csv and
runs/e12_ours/*/targets.csv (same dataset, scheme, deployment, sensor). The coverage of the E12 ablation rows
loo_t_sc and t_gbm (bases krg, lr) is read from runs/e12_ours/*/targets.csv; deployment-level pooled coverage is
e11_dev.per_deploy_metrics; target-level coverage is the targets.csv column cov, pair-weighted by n_pairs over the
targets with n_pairs > 0, and the local share is cov >= e10_local.LOC_LEVEL - LOC_TOL.

Outputs: the report (--out, default evidence/E12_density.md) and a small cache in --cache-dir (targets_density.csv,
deploy_density.csv; default runs/_e12_density_<timestamp>). --from-cache DIR rebuilds the report from a cache.

Run (from the project root; one process, every thread pool limited to 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I code/e12_density.py --out evidence/E12_density.md
"""

from __future__ import annotations

import argparse
import logging
import re
import shlex
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
for _p in (_CODE_DIR, _ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e7_common as ec
import e10_local as e10
import e11_dev as e11
import e12_ours as e12o
import e12_splits as es
from make_jobs import E12_OURS_RANGES
from uk_e7 import SPARSE_SIGN

__all__ = ["BINS", "ENV_DATASETS", "SCHEMES", "VARIANTS", "DeployDensity", "deployment_density", "main", "shares"]

logger = logging.getLogger(__name__)

SCHEMES: tuple[str, ...] = ("random", "cluster", "isolated")
VARIANTS: tuple[str, ...] = ("loo_t_sc", "t_gbm")
BASES: tuple[str, ...] = ("krg", "lr")
ENV_DATASETS: tuple[str, ...] = ("aqi36", "aqi437", "aurn_pm25", "nrel_al", "aqs_pm25")
MECH_SCHEMES: tuple[str, ...] = ("cluster", "isolated")
# (label, lower bound exclusive or None for "= 0", upper bound inclusive or None for open)
BINS: tuple[tuple[str, float | None, float | None], ...] = (
    ("= 0", None, 0.0), ("(0, 0.02]", 0.0, 0.02), ("(0.02, 0.1]", 0.02, 0.1), ("(0.1, 0.3]", 0.1, 0.3),
    ("> 0.3", 0.3, None),
)
SMALL_SHARE = 0.05
LOC_THRESH = e10.LOC_LEVEL - e10.LOC_TOL
KEY = ["dataset", "scheme", "deploy", "sensor"]
SHARE_COLS = ("loo_share_d1", "loo_share_dom", "gam_share_d1", "gam_share_dom")
_DIR_RE = re.compile(r"^(?P<name>.+)_(?P<scheme>random|cluster|isolated)_(?P<a>\d+)_(?P<b>\d+)$")
_CHUNK = 64


# ----------------------------------------------------------------------------- geometry


def shares(phi_t: np.ndarray, phi_u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per target: share of units with log d1 >= log d1(v), and share with z_u >= z_v componentwise.

    Args:
        phi_t: (n_t, 3) raw target configurations (log d1, log d5, n_r).
        phi_u: (N_u, 3) raw unit configurations.

    Returns:
        (share_d1, share_dom), each (n_t,) float; NaN when the pool is empty.
    """
    zt = np.asarray(phi_t, dtype=np.float64) * SPARSE_SIGN
    zu = np.asarray(phi_u, dtype=np.float64) * SPARSE_SIGN
    n_t, n_u = zt.shape[0], zu.shape[0]
    if n_u == 0:
        return np.full(n_t, np.nan), np.full(n_t, np.nan)
    s_d1 = (zu[None, :, 0] >= zt[:, None, 0]).mean(axis=1)
    s_dom = np.empty(n_t, dtype=np.float64)
    for c0 in range(0, n_t, _CHUNK):
        ge = zu[None, :, :] >= zt[c0:c0 + _CHUNK, None, :]
        s_dom[c0:c0 + _CHUNK] = ge.all(axis=2).mean(axis=1)
    return s_d1.astype(np.float64), s_dom


@dataclass(frozen=True)
class DeployDensity:
    """Geometry of one deployment.

    Attributes:
        targets: One row per target: sensor, d1 (km), log_d1, log_d5, n_r, the four shares, above_loo_p90.
        stats: n_obs, n_targets, n_loo, n_gam, loo_d1_p50, loo_d1_p90, loo_d1_max (km), gam_d1_p50 (km).
    """

    targets: pd.DataFrame
    stats: dict[str, float]


def deployment_density(ds: Any, obs: np.ndarray, unobs: np.ndarray, gamma: ec.GammaMasks,
                       cfg: ec.E7Config) -> DeployDensity:
    """Leave-one-out and Gamma densities against the targets of one deployment.

    Args:
        ds: Dataset (only dist, r_sph and road are read).
        obs: Observed sensors O (sorted).
        unobs: Targets T.
        gamma: The deployment's pool Gamma.
        cfg: E7 settings (passed through to the geometry functions).

    Returns:
        DeployDensity.
    """
    obs = np.asarray(obs, dtype=int)
    u_loo = ec.pseudo_units(ds, obs, e12o.loo_masks(obs), cfg)
    u_gam = ec.pseudo_units(ds, obs, gamma, cfg)
    tg = ec.target_geometry(ds, obs, np.asarray(unobs, dtype=int), cfg)
    l_d1, l_dom = shares(tg.phi_sph, u_loo.phi_sph)
    g_d1, g_dom = shares(tg.phi_sph, u_gam.phi_sph)
    p50, p90 = (float(v) for v in np.percentile(u_loo.d1, [50, 90]))
    t = pd.DataFrame({
        "sensor": tg.sensor.astype(int), "d1": tg.d1, "log_d1": tg.phi_sph[:, 0], "log_d5": tg.phi_sph[:, 1],
        "n_r": tg.phi_sph[:, 2], "loo_share_d1": l_d1, "loo_share_dom": l_dom, "gam_share_d1": g_d1,
        "gam_share_dom": g_dom, "above_loo_p90": tg.d1 > p90,
    })
    stats = {"n_obs": float(obs.size), "n_targets": float(tg.sensor.size), "n_loo": float(len(u_loo)),
             "n_gam": float(len(u_gam)), "loo_d1_p50": p50, "loo_d1_p90": p90, "loo_d1_max": float(u_loo.d1.max()),
             "gam_d1_p50": float(np.median(u_gam.d1)) if len(u_gam) else float("nan")}
    return DeployDensity(targets=t, stats=stats)


def compute_geometry(data_dir: Path, splits_dir: Path, datasets: list[str],
                     limit: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Geometry of every E12 ours deployment of the datasets.

    Args:
        data_dir: The data directory.
        splits_dir: The frozen splits directory.
        datasets: Datasets (keys of E12_OURS_RANGES).
        limit: First N deployments of every cell only (None: all).

    Returns:
        (targets, deploys): target rows with KEY columns; one row per deployment with the stats.

    Raises:
        KeyError: If a deployment of the range is missing from the splits.
    """
    cfg = es.cfg_e11()
    t_rows: list[pd.DataFrame] = []
    d_rows: list[dict[str, Any]] = []
    for name in datasets:
        a, b = E12_OURS_RANGES[name]
        if limit is not None:
            b = min(b, a + limit)
        ds = e10.load_dataset(data_dir, name, cfg)
        splits = es.load_splits(splits_dir, [name])
        n_all = ds.values.shape[1]
        for scheme in SCHEMES:
            t0 = time.perf_counter()
            recs = splits[(name, scheme)]
            for i in range(a, b):
                rec = recs[i]
                if rec["n_sensors"] != n_all:
                    raise RuntimeError(f"{name}: stored n_sensors {rec['n_sensors']} != {n_all}")
                unobs = rec["T"].astype(int)
                obs = np.setdiff1d(np.arange(n_all), unobs, assume_unique=True)
                dd = deployment_density(ds, obs, unobs, rec["full"], cfg)
                tt = dd.targets
                tt.insert(0, "deploy", i)
                tt.insert(0, "scheme", scheme)
                tt.insert(0, "dataset", name)
                t_rows.append(tt)
                d_rows.append({"dataset": name, "scheme": scheme, "deploy": i, **dd.stats})
            logger.info("%s %s: %d deployments in %.1f s", name, scheme, b - a, time.perf_counter() - t0)
        del ds
    return pd.concat(t_rows, ignore_index=True), pd.DataFrame(d_rows)


# ----------------------------------------------------------------------------- results


def _run_dirs(root: Path, datasets: list[str]) -> list[Path]:
    """Chunk directories <dataset>_<scheme>_<a>_<b> of a run root overlapping E12_OURS_RANGES."""
    out = []
    for p in sorted(root.iterdir()):
        m = _DIR_RE.match(p.name)
        if m is None or not p.is_dir() or m["name"] not in datasets or not (p / "targets.csv").exists():
            continue
        a, b = E12_OURS_RANGES[m["name"]]
        if int(m["a"]) < b and int(m["b"]) > a:
            out.append(p)
    return out


def read_targets(root: Path, datasets: list[str], usecols: list[str] | None = None,
                 variants: tuple[str, ...] | None = None) -> pd.DataFrame:
    """targets.csv rows of the chunks of a run root (optionally only some variants).

    Args:
        root: Run root (runs/e12_ours or runs/e11_full).
        datasets: Datasets to read.
        usecols: Columns to read (None: all).
        variants: Keep only these variants (None: all).

    Returns:
        The concatenated rows, restricted to the deployments of E12_OURS_RANGES.
    """
    parts = []
    for p in _run_dirs(root, datasets):
        t = pd.read_csv(p / "targets.csv", usecols=usecols)
        if variants is not None:
            t = t[t["variant"].isin(variants)]
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    lo = t["dataset"].map(lambda n: E12_OURS_RANGES[n][0])
    hi = t["dataset"].map(lambda n: E12_OURS_RANGES[n][1])
    return t[(t["deploy"] >= lo) & (t["deploy"] < hi)].reset_index(drop=True)


def check_log_d1(geo: pd.DataFrame, ref: pd.DataFrame, atol: float = 1e-9) -> dict[str, float]:
    """Compare the computed target log d1 with a targets.csv (one value per target).

    Returns:
        n_geo, n_ref (distinct targets), n_missing (geometry targets absent from ref), n_extra (ref targets of the
        computed deployments absent from geometry), n_multi (ref targets with more than one log_d1), n_mismatch
        (|diff| > atol), max_abs_diff.
    """
    r = ref[KEY + ["log_d1"]].drop_duplicates()
    n_multi = int((r.groupby(KEY).size() > 1).sum())
    r = r.drop_duplicates(KEY)
    deps = geo[["dataset", "scheme", "deploy"]].drop_duplicates()
    r = r.merge(deps, on=["dataset", "scheme", "deploy"])
    m = geo[KEY + ["log_d1"]].merge(r, on=KEY, how="outer", suffixes=("", "_ref"), indicator=True)
    both = m[m["_merge"] == "both"]
    diff = np.abs(both["log_d1"].to_numpy() - both["log_d1_ref"].to_numpy())
    return {"n_geo": float(len(geo)), "n_ref": float(len(r)), "n_missing": float((m["_merge"] == "left_only").sum()),
            "n_extra": float((m["_merge"] == "right_only").sum()), "n_multi": float(n_multi),
            "n_mismatch": float((diff > atol).sum()), "max_abs_diff": float(diff.max()) if diff.size else float("nan")}


# ----------------------------------------------------------------------------- summaries


def cell_summary(geo: pd.DataFrame, dep: pd.DataFrame) -> pd.DataFrame:
    """Section-2 numbers per dataset x scheme."""
    rows = []
    for (name, scheme), g in geo.groupby(["dataset", "scheme"], sort=False):
        d = dep[(dep["dataset"] == name) & (dep["scheme"] == scheme)]
        row: dict[str, Any] = {"dataset": name, "scheme": scheme, "n_dep": len(d), "n_tgt": len(g),
                               "tgt_d1_med": float(g["d1"].median()), "loo_d1_p50": float(d["loo_d1_p50"].median()),
                               "loo_d1_p90": float(d["loo_d1_p90"].median()),
                               "loo_d1_max": float(d["loo_d1_max"].median()),
                               "gt_loo_p90": float(g["above_loo_p90"].mean())}
        for c in SHARE_COLS:
            row[f"{c}_med"] = float(g[c].median())
            row[f"{c}_lt05"] = float((g[c] < SMALL_SHARE).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_by_cell(res: pd.DataFrame) -> pd.DataFrame:
    """Section-3 numbers: mean deployment-level coverage of loo_t_sc and t_gbm per cell and base, and the paired
    difference loo_t_sc - t_gbm (deployments with both)."""
    pdm = e11.per_deploy_metrics(res)
    rows = []
    for (name, scheme, base), g in pdm.groupby(["dataset", "scheme", "base"], sort=False):
        a = g[g["variant"] == "loo_t_sc"].set_index("deploy")["cov"]
        b = g[g["variant"] == "t_gbm"].set_index("deploy")["cov"]
        common = a.index.intersection(b.index)
        rows.append({"dataset": name, "scheme": scheme, "base": base, "n_dep": len(common),
                     "cov_loo_t_sc": float(a.mean()), "cov_t_gbm": float(b.mean()),
                     "diff": float((a[common] - b[common]).mean()) if len(common) else float("nan")})
    return pd.DataFrame(rows)


def share_bin(x: pd.Series) -> pd.Series:
    """Bin label of every share (BINS)."""
    out = pd.Series(pd.NA, index=x.index, dtype=object)
    for label, lo, hi in BINS:
        if lo is None:
            sel = x == 0.0
        elif hi is None:
            sel = x > lo
        else:
            sel = (x > lo) & (x <= hi)
        out[sel] = label
    return out


def mechanism_table(geo: pd.DataFrame, res: pd.DataFrame, share: str) -> pd.DataFrame:
    """Section-4 numbers: targets of ENV_DATASETS x MECH_SCHEMES binned by a share; per base and variant the
    pair-weighted target coverage and the share of targets with coverage >= LOC_THRESH (targets with n_pairs > 0)."""
    g = geo[geo["dataset"].isin(ENV_DATASETS) & geo["scheme"].isin(MECH_SCHEMES)].copy()
    g["bin"] = share_bin(g[share])
    r = res[["dataset", "scheme", "deploy", "sensor", "base", "variant", "cov", "n_pairs"]]
    m = g[KEY + ["bin"]].merge(r, on=KEY, how="left")
    rows = []
    for base in BASES:
        for label, _lo, _hi in BINS:
            gb = g[g["bin"] == label]
            row: dict[str, Any] = {"base": base, "bin": label, "n_tgt": len(gb)}
            for var in VARIANTS:
                s = m[(m["bin"] == label) & (m["base"] == base) & (m["variant"] == var) & (m["n_pairs"] > 0)]
                n = s["n_pairs"].to_numpy(dtype=np.float64)
                c = s["cov"].to_numpy(dtype=np.float64)
                row[f"n_{var}"] = len(s)
                row[f"cov_{var}"] = float((c * n).sum() / n.sum()) if n.sum() else float("nan")
                row[f"loc_{var}"] = float(np.mean(c >= LOC_THRESH)) if len(s) else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report


def _md(df: pd.DataFrame, fmt: dict[str, str]) -> str:
    """Markdown table; fmt maps a column to a format spec ('pct' gives a percentage with one decimal)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v, f = r[c], fmt.get(c)
            if f is None or isinstance(v, str) or pd.isna(v):
                cells.append(str(v))
            elif f == "pct":
                cells.append(f"{100.0 * float(v):.1f}")
            elif f == "pp":
                cells.append(f"{100.0 * float(v):+.1f}")
            else:
                cells.append(format(float(v), f))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out: Path, header: list[str], checks: dict[str, dict[str, float]], cells: pd.DataFrame,
                 cov: pd.DataFrame, mech: dict[str, pd.DataFrame]) -> None:
    """Write the markdown report."""
    s = ["# E12 density: leave-one-out pool vs Gamma vs targets (geometry only)", "", *header, ""]
    s += ["## 0. log d1 check (computed target log d1 vs targets.csv)", "",
          "| ref | n_geo | n_ref | n_missing | n_extra | n_multi | n_mismatch (> 1e-9) | max_abs_diff |",
          "|---|---|---|---|---|---|---|---|"]
    for k, c in checks.items():
        s.append(f"| {k} | {c['n_geo']:.0f} | {c['n_ref']:.0f} | {c['n_missing']:.0f} | {c['n_extra']:.0f} | "
                 f"{c['n_multi']:.0f} | {c['n_mismatch']:.0f} | {c['max_abs_diff']:.3g} |")
    s += ["", "## 1. Per cell: densities (d1 in km; shares are proportions of pool units)", ""]
    f2 = {"tgt_d1_med": ".2f", "loo_d1_p50": ".2f", "loo_d1_p90": ".2f", "loo_d1_max": ".2f", "gt_loo_p90": ".3f",
          **{f"{c}_{x}": ".3f" for c in SHARE_COLS for x in ("med", "lt05")}}
    s += [_md(cells, f2), ""]
    s += [("Columns: n_dep deployments, n_tgt targets; tgt_d1_med median target d1 over the cell's targets; "
          "loo_d1_p50 / p90 / max: per deployment over the leave-one-out units, then median over deployments; "
          "gt_loo_p90 share of targets with d1 > their deployment's loo_d1_p90; <share>_med median over targets; "
          "<share>_lt05 share of targets with that share < 0.05."), ""]
    s += ["## 2. Per cell: deployment-level coverage (%) of loo_t_sc and t_gbm (e11_dev.per_deploy_metrics)", ""]
    s += [_md(cov, {"cov_loo_t_sc": "pct", "cov_t_gbm": "pct", "diff": "pp"}), ""]
    s += [("cov_*: mean over deployments of the pooled coverage; diff: mean over the n_dep paired deployments of "
          "loo_t_sc - t_gbm, percentage points."), ""]
    for i, (share, tab) in enumerate(mech.items(), start=3):
        s += [f"## {i}. Targets of {', '.join(ENV_DATASETS)} x {', '.join(MECH_SCHEMES)} binned by {share}", ""]
        s += [_md(tab, {f"{p}_{v}": "pct" for p in ("cov", "loc") for v in VARIANTS}), ""]
        s += [("n_tgt targets in the bin; n_<variant> targets with n_pairs > 0 for that base and variant; cov_*: "
              "pair-weighted mean target coverage (%); loc_*: share (%) of those targets with coverage >= 90%."), ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(s), encoding="utf-8")


# ----------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 on success, 3 when the log d1 check finds a mismatch or a missing target.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--splits-dir", type=Path, default=Path("splits/cloud_c9i_20261111"))
    ap.add_argument("--e12-dir", type=Path, default=Path("runs/e12_ours"))
    ap.add_argument("--e11-dir", type=Path, default=Path("runs/e11_full"))
    ap.add_argument("--out", type=Path, default=Path("evidence/E12_density.md"))
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--from-cache", type=Path, default=None, help="rebuild the report from a cache directory")
    ap.add_argument("--datasets", nargs="+", default=list(E12_OURS_RANGES))
    ap.add_argument("--limit-per-cell", type=int, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t_start = time.perf_counter()
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with threadpool_limits(limits=1):
        if args.from_cache is not None:
            geo = pd.read_csv(args.from_cache / "targets_density.csv")
            dep = pd.read_csv(args.from_cache / "deploy_density.csv")
            cache = args.from_cache
        else:
            geo, dep = compute_geometry(args.data_dir, args.splits_dir, args.datasets, args.limit_per_cell)
            cache = args.cache_dir or Path(f"runs/_e12_density_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            cache.mkdir(parents=True, exist_ok=True)
            geo.to_csv(cache / "targets_density.csv", index=False)
            dep.to_csv(cache / "deploy_density.csv", index=False)
        sec_geo = time.perf_counter() - t_start
        datasets = sorted(set(geo["dataset"]))
        res = read_targets(args.e12_dir, datasets, list(e11.TARGET_COLUMNS), VARIANTS)
        res = res.merge(geo[["dataset", "scheme", "deploy"]].drop_duplicates(), on=["dataset", "scheme", "deploy"])
        ref11 = read_targets(args.e11_dir, datasets, KEY + ["log_d1"])
        checks = {"runs/e11_full": check_log_d1(geo, ref11), "runs/e12_ours (loo_t_sc, t_gbm)": check_log_d1(geo, res)}
        order = {n: k for k, n in enumerate(E12_OURS_RANGES)}
        sorder = {s: k for k, s in enumerate(SCHEMES)}
        cells = cell_summary(geo, dep)
        cells = cells.sort_values(["dataset", "scheme"], key=lambda c: c.map({**order, **sorder})).reset_index(drop=True)
        cov = coverage_by_cell(res)
        cov = cov.sort_values(["dataset", "scheme", "base"],
                              key=lambda c: c.map({**order, **sorder, "krg": 0, "lr": 1})).reset_index(drop=True)
        mech = {s: mechanism_table(geo, res, s) for s in ("loo_share_dom", "gam_share_dom")}
    sec = time.perf_counter() - t_start
    cmd = " ".join(shlex.quote(a) for a in (sys.argv if argv is None else ["code/e12_density.py", *argv]))
    header = [
        f"- Generated: {started} (wall {sec:.0f} s; geometry {sec_geo:.0f} s).",
        f"- Command: `{cmd}`",
        (f"- Read: splits {args.splits_dir}, data {args.data_dir}, results {args.e12_dir}/*/targets.csv (variants "
        f"{', '.join(VARIANTS)}; bases {', '.join(BASES)}), log d1 reference {args.e11_dir}/*/targets.csv; "
        f"cache {cache} (targets_density.csv, deploy_density.csv)."),
        "- Deployments: cloud/make_jobs.E12_OURS_RANGES (" + ", ".join(f"{n} {a}-{b - 1}" for n, (a, b) in
                                                            E12_OURS_RANGES.items() if n in datasets) +
        f"), schemes {', '.join(SCHEMES)}" + (f", first {args.limit_per_cell} per cell only" if args.limit_per_cell
                                               else "") + ". O = all sensors minus T.",
        ("- Geometry: e7_common.pseudo_units (leave-one-out pool e12_ours.loo_masks(O); Gamma = stored full pool), "
        "e7_common.target_geometry (context O); phi_sph = (log d1, log d5, n_r), spherical distances on every "
        "dataset; z = (log d1, log d5, -n_r)."),
        ("- Shares per target: *_share_d1 = share of pool units with log d1 >= log d1(v); *_share_dom = share of pool "
        "units with z_u >= z_v in every component (ties count). Shares count pool units (rows), not distinct sensors."),
        ("- Coverage: deployment level e11_dev.per_deploy_metrics (pooled over valid pairs); target level targets.csv "
        "cov weighted by n_pairs, targets with n_pairs > 0."),
    ]
    write_report(args.out, header, checks, cells, cov, mech)
    logger.info("wrote %s in %.1f s", args.out, sec)
    bad = any(c["n_mismatch"] > 0 or c["n_missing"] > 0 for c in checks.values())
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
