"""E12 DI baseline: does the dissimilarity index of Meyer & Pebesma (2021) rank coverage loss as well as delta?

Reads stored outputs and coordinates only (no experiment, no fit, no tuned parameter). Same deployments as
e12_deficit_index (cloud/make_jobs.E12_OURS_RANGES, three schemes, frozen splits; O = all sensors minus T) and the
same outcome: the coverage of variant loo_global_sc in runs/e12_ours/*/targets.csv.

Indices per target v of a deployment (the feature space is the geographic position; no covariates):

* di = d1(v) / dbar: d1(v) = spherical distance (km, uk_gate1.load_dataset's haversine ds.dist, the distance of
  e12_deficit_index) to the nearest observed sensor; dbar = mean of the |O| (|O| - 1) / 2 pairwise spherical
  distances among the observed sensors (Meyer & Pebesma 2021, arXiv:2005.07939v1 section 2.4: DI_k = d_k / dbar,
  "dbar the average of all pairwise distances between the n training data"; standardisation and importance
  weighting of sections 2.1-2.2 do not apply to a single geographic feature space and are not used);
* log_di = log max(d1, 1e-3) - log dbar (the 1e-3 km floor of uk_gate1.feature_transform);
* rel_di = log max(d1(v), 1e-3) - mean over o in O of log max(d1_O\\{o}(o), 1e-3) (the leave-one-out units of
  e12_ours.loo_masks; no slope);
* delta_d1 = b1 (z_v1 - zbar_LOO,1) and delta = b . (z_v - zbar_LOO): e12_deficit_index.add_indices (columns
  delta_loo_d1, delta_loo), slopes b of runs/e12_ours/*/deploy.csv per base (krg, lr), standardised geometry from
  the e12_deficit_index cache.

Tables: (1) Spearman across cells (dataset x scheme) of the cell mean index and the gap 0.9 - coverage; (2)
Spearman across deployments of the deployment mean index and the pooled deployment coverage
(e11_dev.per_deploy_metrics), per network and pooled; (3) target deciles of each index (e12_deficit_index.decile_labels
via decile_table) with the pair-weighted coverage; (4) a summary.

Run (from the project root; one process, every thread pool limited to 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I code/e12_di_baseline.py report \
    --cache runs/_e12_deficit_20261111_224951 --out evidence/E12_di_baseline.md --csv evidence/E12_di_baseline.csv
"""

from __future__ import annotations

import argparse
import logging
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

import e10_local as e10
import e11_dev as e11
import e12_deficit_index as edi
import e12_density as ed
import e12_splits as es
from make_jobs import E12_OURS_RANGES

__all__ = ["DeployDI", "deployment_di", "main", "monotone_down", "summary_table"]

logger = logging.getLogger(__name__)

VARIANT = "loo_global_sc"
LOG_FLOOR_KM = 1e-3
INDEX_COLS: tuple[str, ...] = ("di", "log_di", "rel_di", "delta_d1", "delta")
INDEX_NAMES: dict[str, str] = {"di": "DI", "log_di": "log DI", "rel_di": "relative DI", "delta_d1": "Delta (d1 only)",
                               "delta": "Delta"}
ENV = edi.ENV_DATASETS
KEY = edi.KEY
DKEY = edi.DKEY
BASES = edi.BASES


# ----------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class DeployDI:
    """Geometric indices of one deployment.

    Attributes:
        d1: (n_t,) distance (km) from every target to its nearest observed sensor.
        dbar: Mean pairwise distance (km) among the observed sensors.
        di: (n_t,) d1 / dbar.
        log_di: (n_t,) log max(d1, floor) - log dbar.
        rel_di: (n_t,) log max(d1, floor) - mean_o log max(d1_loo(o), floor).
        mean_loo_logd1: Mean over o in O of log max(distance from o to its nearest other observed sensor, floor).
    """

    d1: np.ndarray
    dbar: float
    di: np.ndarray
    log_di: np.ndarray
    rel_di: np.ndarray
    mean_loo_logd1: float


def deployment_di(dist: np.ndarray, obs: np.ndarray, unobs: np.ndarray, floor: float = LOG_FLOOR_KM) -> DeployDI:
    """DI, log DI and relative DI of the targets of one deployment.

    Args:
        dist: (n, n) symmetric distance matrix (km) of all sensors.
        obs: Observed sensors O (at least two).
        unobs: Targets T.
        floor: Floor (km) inside the logarithms (uk_gate1.feature_transform uses 1e-3).

    Returns:
        DeployDI.

    Raises:
        ValueError: If fewer than two sensors are observed.
    """
    obs = np.asarray(obs, dtype=int)
    unobs = np.asarray(unobs, dtype=int)
    if obs.size < 2:
        raise ValueError("DI needs at least two observed sensors")
    d_to = np.asarray(dist, dtype=np.float64)[np.ix_(unobs, obs)]
    d_oo = np.asarray(dist, dtype=np.float64)[np.ix_(obs, obs)]
    d1 = d_to.min(axis=1)
    iu = np.triu_indices(obs.size, k=1)
    dbar = float(d_oo[iu].mean())
    off = d_oo.copy()
    np.fill_diagonal(off, np.inf)
    loo = np.log(np.maximum(off.min(axis=1), floor))
    log_d1 = np.log(np.maximum(d1, floor))
    m_loo = float(loo.mean())
    return DeployDI(d1=d1, dbar=dbar, di=d1 / dbar, log_di=log_d1 - np.log(dbar), rel_di=log_d1 - m_loo,
                    mean_loo_logd1=m_loo)


def compute_di(data_dir: Path, splits_dir: Path, datasets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DI geometry of every E12 ours deployment.

    Returns:
        (targets with KEY, d1, di, log_di, rel_di; deployments with DKEY, n_obs, n_tgt, dbar, mean_loo_logd1).

    Raises:
        RuntimeError: If a stored n_sensors differs from the dataset.
    """
    cfg = es.cfg_e11()
    t_rows: list[pd.DataFrame] = []
    d_rows: list[dict[str, Any]] = []
    for name in datasets:
        a, b = E12_OURS_RANGES[name]
        ds = e10.load_dataset(data_dir, name, cfg)
        splits = es.load_splits(splits_dir, [name])
        n_all = ds.values.shape[1]
        for scheme in edi.SCHEMES:
            for i in range(a, b):
                rec = splits[(name, scheme)][i]
                if rec["n_sensors"] != n_all:
                    raise RuntimeError(f"{name}: stored n_sensors {rec['n_sensors']} != {n_all}")
                unobs = rec["T"].astype(int)
                obs = np.setdiff1d(np.arange(n_all), unobs, assume_unique=True)
                g = deployment_di(ds.dist, obs, unobs)
                t_rows.append(pd.DataFrame({"dataset": name, "scheme": scheme, "deploy": i, "sensor": unobs,
                                            "d1": g.d1, "di": g.di, "log_di": g.log_di, "rel_di": g.rel_di}))
                d_rows.append({"dataset": name, "scheme": scheme, "deploy": i, "n_obs": int(obs.size),
                               "n_tgt": int(unobs.size), "dbar": g.dbar, "mean_loo_logd1": g.mean_loo_logd1})
        logger.info("%s: DI geometry of %d deployments", name, 3 * (b - a))
        del ds
    return pd.concat(t_rows, ignore_index=True), pd.DataFrame(d_rows)


def di_checks(dt: pd.DataFrame, dd: pd.DataFrame, geo: pd.DataFrame, gdep: pd.DataFrame) -> dict[str, float]:
    """Compare the DI geometry with the e12_deficit_index cache.

    Returns:
        n_tgt_di, n_tgt_cache, n_unmatched, max |log max(d1, floor) - cache log_d1|, max |mean_loo_logd1 -
        (zl1 std1 + mean1)|, n_dep, n_d1_below_floor.
    """
    m = dt.merge(geo[[*KEY, "log_d1"]], on=KEY, how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    md = dd.merge(gdep[[*DKEY, "zl1", "std1", "mean1"]], on=DKEY, how="inner")
    return {"n_tgt_di": float(len(dt)), "n_tgt_cache": float(len(geo)),
            "n_unmatched": float((m["_merge"] != "both").sum()),
            "max_logd1_diff": float(np.abs(np.log(np.maximum(both["d1"], LOG_FLOOR_KM)) - both["log_d1"]).max()),
            "max_loo_diff": float(np.abs(md["mean_loo_logd1"] - (md["zl1"] * md["std1"] + md["mean1"])).max()),
            "n_dep": float(len(md)), "n_d1_below_floor": float((dt["d1"] < LOG_FLOOR_KM).sum())}


# ----------------------------------------------------------------------------- tables


def deploy_table(t: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """Per deployment x base: mean of every index over the targets and the pooled VARIANT coverage."""
    di = t.groupby([*DKEY, "base"], sort=False)[list(INDEX_COLS)].mean().reset_index()
    pdm = e11.per_deploy_metrics(res[res["variant"] == VARIANT])
    cov = pdm[[*DKEY, "base", "cov"]]
    return di.merge(cov, on=[*DKEY, "base"], how="left")


def cell_table(dt: pd.DataFrame) -> pd.DataFrame:
    """Per dataset x scheme x base: mean over deployments of the indices and of the coverage; gap = 0.9 - cov."""
    c = dt.groupby(["dataset", "scheme", "base"], sort=False).agg(
        n_dep=("deploy", "size"), **{i: (i, "mean") for i in INDEX_COLS}, cov=("cov", "mean")).reset_index()
    c["gap"] = edi.NOMINAL - c["cov"]
    order = {**{n: k for k, n in enumerate(E12_OURS_RANGES)}, **{s: k for k, s in enumerate(edi.SCHEMES)},
             **{b: k for k, b in enumerate(BASES)}}
    return c.sort_values(["base", "dataset", "scheme"], key=lambda s: s.map(order)).reset_index(drop=True)


def cell_spearman(cells: pd.DataFrame) -> pd.DataFrame:
    """Spearman(cell mean index, gap) over the 15 environmental cells and over all 21 cells."""
    rows = []
    for label, sel in (("15 env cells", cells["dataset"].isin(ENV)), ("21 cells", cells["dataset"].notna())):
        for base in BASES:
            g = cells[sel & (cells["base"] == base)]
            for ix in INDEX_COLS:
                rho, p, n = edi.spearman(g[ix].to_numpy(), g["gap"].to_numpy())
                rows.append({"level": "cell", "set": label, "index": ix, "base": base, "n": n, "rho": rho, "p": p})
    return pd.DataFrame(rows)


def deploy_spearman(dt: pd.DataFrame) -> pd.DataFrame:
    """Spearman(deployment mean index, deployment coverage) per network, pooled over ENV and over all networks."""
    groups = [(n, dt[dt["dataset"] == n]) for n in E12_OURS_RANGES if (dt["dataset"] == n).any()]
    groups += [("5 env pooled", dt[dt["dataset"].isin(ENV)]), ("7 pooled", dt)]
    rows = []
    for label, g in groups:
        for base in BASES:
            gb = g[g["base"] == base]
            for ix in INDEX_COLS:
                rho, p, n = edi.spearman(gb[ix].to_numpy(), gb["cov"].to_numpy())
                rows.append({"level": "deploy", "set": label, "index": ix, "base": base, "n": n, "rho": rho, "p": p})
    return pd.DataFrame(rows)


def monotone_down(y: np.ndarray) -> tuple[bool, int]:
    """Whether y is non-increasing, and the number of steps k with y[k+1] > y[k].

    Args:
        y: Values in order.

    Returns:
        (non-increasing, number of rises).
    """
    rises = int((np.diff(np.asarray(y, dtype=np.float64)) > 0).sum())
    return rises == 0, rises


def decile_tables(t: pd.DataFrame, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Target deciles of every index (e12_deficit_index.decile_table) and their per-index statistics.

    Args:
        t: Targets x base with the indices and the wide outcomes of e12_deficit_index.outcomes.
        label: Name of the target set.

    Returns:
        (deciles: set, index, base, decile, n_tgt, lo, hi, cov; stats: set, index, base, monotone, rises,
        cov_first, cov_last, first_minus_last, rho, p).
    """
    dec_rows, st_rows = [], []
    for ix in INDEX_COLS:
        d = edi.decile_table(t, ix)
        d = d[["base", "decile", "n_tgt", "lo", "hi", f"cov_{VARIANT}"]].rename(columns={f"cov_{VARIANT}": "cov"})
        d.insert(0, "index", ix)
        d.insert(0, "set", label)
        dec_rows.append(d)
        for base in BASES:
            g = d[d["base"] == base].sort_values("decile")
            cov = g["cov"].to_numpy()
            mono, rises = monotone_down(cov)
            rho, p, _n = edi.spearman(g["decile"].to_numpy(dtype=np.float64), cov)
            st_rows.append({"level": "decile", "set": label, "index": ix, "base": base, "monotone": mono,
                            "rises": rises, "cov_first": cov[0], "cov_last": cov[-1],
                            "first_minus_last": cov[0] - cov[-1], "rho": rho, "p": p})
    return pd.concat(dec_rows, ignore_index=True), pd.DataFrame(st_rows)


# ----------------------------------------------------------------------------- summary and report


def summary_table(csp: pd.DataFrame, dsp: pd.DataFrame, dst: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Five indices x base: the numbers of the three levels.

    Args:
        csp: cell_spearman output.
        dsp: deploy_spearman output.
        dst: decile statistics (decile_tables, all sets).
        scope: "env" (15 cells, 5 networks, 5 env deciles) or "all" (21 cells, 7 networks, 7-network deciles).

    Returns:
        index, base, cell_rho, deploy_rho_pooled, deploy_rho_min, deploy_rho_max, dec_monotone, dec_rises,
        dec_first_minus_last, dec_rho.
    """
    cset, pset, dset = (("15 env cells", "5 env pooled", "5 env") if scope == "env"
                        else ("21 cells", "7 pooled", "7 networks"))
    nets = list(ENV) if scope == "env" else list(E12_OURS_RANGES)
    rows = []
    for base in BASES:
        for ix in INDEX_COLS:
            c = csp[(csp["set"] == cset) & (csp["index"] == ix) & (csp["base"] == base)]["rho"].iloc[0]
            dp = dsp[(dsp["index"] == ix) & (dsp["base"] == base)]
            per = dp[dp["set"].isin(nets)]["rho"]
            s = dst[(dst["set"] == dset) & (dst["index"] == ix) & (dst["base"] == base)].iloc[0]
            rows.append({"index": ix, "base": base, "cell_rho": c,
                         "deploy_rho_pooled": dp[dp["set"] == pset]["rho"].iloc[0],
                         "deploy_rho_min": per.min(), "deploy_rho_max": per.max(),
                         "dec_monotone": bool(s["monotone"]), "dec_rises": int(s["rises"]),
                         "dec_first_minus_last": s["first_minus_last"], "dec_rho": s["rho"]})
    return pd.DataFrame(rows)


# Strength in the direction "larger index -> more coverage lost": sign applied to each summary column.
STRENGTH: dict[str, tuple[str, float]] = {
    "cell_rho": ("cell level, Spearman(index, gap)", 1.0),
    "deploy_rho_pooled": ("deployment level pooled, -Spearman(index, coverage)", -1.0),
    "dec_first_minus_last": ("target deciles, coverage decile 1 - decile 10 (pp)", 100.0),
    "dec_rho": ("target deciles, -Spearman(decile number, coverage)", -1.0),
}


def fact_lines(summ: pd.DataFrame, scope_label: str) -> list[str]:
    """Report lines: per level and base, the index with the largest strength, the runner-up and Delta."""
    out = []
    for col, (what, sign) in STRENGTH.items():
        for base in BASES:
            g = summ[summ["base"] == base].copy()
            g["s"] = sign * g[col]
            g = g.sort_values("s", ascending=False).reset_index(drop=True)
            top, nxt = g.iloc[0], g.iloc[1]
            dlt = float(g[g["index"] == "delta"]["s"].iloc[0])
            order = ", ".join(f"{INDEX_NAMES[r['index']]} {r['s']:+.3f}" for _, r in g.iterrows())
            out.append(f"- {scope_label}, {what}, base {base}: highest {INDEX_NAMES[top['index']]} "
                       f"{top['s']:+.3f}; next {INDEX_NAMES[nxt['index']]} {nxt['s']:+.3f} (difference "
                       f"{top['s'] - nxt['s']:.3f}); Delta {dlt:+.3f}. Order: {order}.")
    for base in BASES:
        g = summ[summ["base"] == base]
        mono = [INDEX_NAMES[i] for i, m in zip(g["index"], g["dec_monotone"], strict=True) if m]
        out.append(f"- {scope_label}, base {base}: deciles non-increasing from 1 to 10 for "
                   f"{', '.join(mono) if mono else 'none'}; rises per index: "
                   + ", ".join(f"{INDEX_NAMES[i]} {r}" for i, r in zip(g["index"], g["dec_rises"], strict=True)) + ".")
    return out


def _sp_wide(df: pd.DataFrame, sets: list[str]) -> pd.DataFrame:
    """set x base rows, one rho column per index."""
    w = df[df["set"].isin(sets)].pivot_table(index=["set", "base"], columns="index", values="rho", sort=False)
    n = df[df["set"].isin(sets)].groupby(["set", "base"], sort=False)["n"].first()
    w = w[list(INDEX_COLS)].rename(columns=INDEX_NAMES).reset_index()
    w.insert(2, "n", n.reindex(pd.MultiIndex.from_frame(w[["set", "base"]])).to_numpy())
    return w


def write_report(out: Path, header: list[str], checks: dict[str, float], cells: pd.DataFrame, csp: pd.DataFrame,
                 dsp: pd.DataFrame, dec: pd.DataFrame, dst: pd.DataFrame, s_env: pd.DataFrame,
                 s_all: pd.DataFrame) -> None:
    """Write the markdown report."""
    rho = {c: "+.3f" for c in INDEX_NAMES.values()}
    s = [("# E12 DI baseline: dissimilarity index (Meyer & Pebesma 2021) vs Delta for the coverage loss of "
          f"{VARIANT}"), "", *header, ""]
    s += ["## 0. Checks", "",
          (f"- Targets: DI geometry {checks['n_tgt_di']:.0f}, e12_deficit_index cache {checks['n_tgt_cache']:.0f}, "
           f"unmatched {checks['n_unmatched']:.0f}; max |log max(d1, 1e-3) - cache log_d1| "
           f"{checks['max_logd1_diff']:.2e}."),
          (f"- Deployments {checks['n_dep']:.0f}: max |mean leave-one-out log d1 - (zl1 std1 + mean1) of the cache| "
           f"{checks['max_loo_diff']:.2e}."),
          f"- Targets with d1 < 1e-3 km (log floor applies, DI = d1 / dbar unfloored): {checks['n_d1_below_floor']:.0f}.",
          ""]
    cfmt = {**{i: "+.4f" for i in INDEX_COLS}, "cov": "pct", "gap": "pp"}
    s += ["## 1. Cell level: Spearman across cells of the cell mean index and the gap 0.9 - coverage", "",
          ed._md(_sp_wide(csp, ["15 env cells", "21 cells"]), rho), ""]
    for base in BASES:
        s += [f"### Cells, base {base}", "", ed._md(cells[cells["base"] == base].drop(columns=["base"]), cfmt), ""]
    s += [("Cell index: mean over the cell's deployments of the deployment mean over targets; cov: mean over the "
           f"deployments of the pooled {VARIANT} coverage (%); gap = 90 - cov (percentage points)."), ""]
    sets = [n for n in E12_OURS_RANGES] + ["5 env pooled", "7 pooled"]
    s += [("## 2. Deployment level: Spearman across deployments of the deployment mean index and the deployment "
           f"coverage of {VARIANT}"), "", ed._md(_sp_wide(dsp, sets), rho), ""]
    s += ["## 3. Target deciles (each index cut into its own deciles; decile 10 = largest index)", ""]
    for label in ("5 env", "7 networks"):
        st = dst[dst["set"] == label]
        s += [f"### {label}: statistics", "",
              ed._md(st.drop(columns=["level", "set"]).assign(index=st["index"].map(INDEX_NAMES)),
                     {"cov_first": "pct", "cov_last": "pct", "first_minus_last": "pp", "rho": "+.3f", "p": ".2g"}),
              ""]
        w = dec[dec["set"] == label].pivot_table(index=["base", "decile"], columns="index", values="cov", sort=False)
        w = w[list(INDEX_COLS)].rename(columns=INDEX_NAMES).reset_index()
        s += [f"### {label}: pair-weighted {VARIANT} coverage (%) per decile", "",
              ed._md(w, {c: "pct" for c in INDEX_NAMES.values()}), ""]
    s += [("Deciles: e12_deficit_index.decile_labels (np.quantile edges, right-closed) over all targets of the set "
           "and base; coverage pair-weighted over targets with n_pairs > 0 (e12_deficit_index.decile_table). rises: "
           "steps k -> k+1 with higher coverage; rho, p: Spearman(decile number, coverage) over the ten deciles."),
          ""]
    sfmt = {"cell_rho": "+.3f", "deploy_rho_pooled": "+.3f", "deploy_rho_min": "+.3f", "deploy_rho_max": "+.3f",
            "dec_first_minus_last": "pp", "dec_rho": "+.3f"}
    for label, summ, note in (("five environmental networks (15 cells, 5 networks pooled, 5 env deciles)", s_env,
                               "deploy_rho_min/max over the five networks"),
                              ("with the traffic networks (21 cells, 7 networks pooled, 7-network deciles)", s_all,
                               "deploy_rho_min/max over the seven networks")):
        s += [f"## 4. Summary, {label}", "",
              ed._md(summ.assign(index=summ["index"].map(INDEX_NAMES)), sfmt), "",
              (f"cell_rho: Spearman(cell mean index, gap); deploy_rho_pooled: Spearman(deployment mean index, "
               f"coverage); {note}; dec_*: deciles (first_minus_last in percentage points)."), ""]
    s += ["## 5. Facts", "",
          ("Strength is signed so that a larger value means a larger index goes with more coverage lost: cell "
           "rho as is, deployment rho and decile rho negated, decile 1 minus decile 10 coverage in pp."), ""]
    s += fact_lines(s_env, "5 env") + fact_lines(s_all, "with traffic")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(s) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- main


def report(args: argparse.Namespace) -> int:
    """Run the analysis and write the report and the CSV.

    Returns:
        0, or 3 when the geometry does not match the e12_deficit_index cache.
    """
    t_start = time.perf_counter()
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with threadpool_limits(limits=1):
        geo = pd.read_csv(args.cache / "geometry_targets.csv")
        gdep = pd.read_csv(args.cache / "geometry_deploy.csv")
        datasets = sorted(set(geo["dataset"]), key=list(E12_OURS_RANGES).index)
        dtg, ddep = compute_di(args.data_dir, args.splits_dir, datasets)
        checks = di_checks(dtg, ddep, geo, gdep)
        slopes = edi.read_deploy(args.e12_dir, datasets)
        res = ed.read_targets(args.e12_dir, datasets, list(e11.TARGET_COLUMNS), edi.VARIANTS)
        res = res.merge(gdep[DKEY], on=DKEY)
        idx = edi.add_indices(geo, gdep, slopes).rename(columns={"delta_loo": "delta", "delta_loo_d1": "delta_d1"})
        idx = idx[[*KEY, "base", "delta", "delta_d1"]].merge(dtg.drop(columns=["d1"]), on=KEY, how="left")
        t = idx.merge(edi.outcomes(res), on=[*KEY, "base"], how="left")
        dt = deploy_table(t, res)
        cells = cell_table(dt)
        csp = cell_spearman(cells)
        dsp = deploy_spearman(dt)
        dec_e, dst_e = decile_tables(t[t["dataset"].isin(ENV)], "5 env")
        dec_a, dst_a = decile_tables(t, "7 networks")
        dec = pd.concat([dec_e, dec_a], ignore_index=True)
        dst = pd.concat([dst_e, dst_a], ignore_index=True)
        s_env = summary_table(csp, dsp, dst, "env")
        s_all = summary_table(csp, dsp, dst, "all")
    sec = time.perf_counter() - t_start
    cmd = " ".join(shlex.quote(a) for a in ["code/e12_di_baseline.py", *args.argv])
    n_tgt_env = int(geo["dataset"].isin(ENV).sum())
    n_dep_env = int(gdep["dataset"].isin(ENV).sum())
    header = [
        f"- Generated: {started} (wall {sec:.0f} s).",
        f"- Command: `{cmd}`",
        (f"- Read: splits {args.splits_dir} and data {args.data_dir} (coordinates: ds.dist), cache {args.cache} "
         f"(geometry_targets.csv, geometry_deploy.csv of e12_deficit_index), {args.e12_dir}/*/deploy.csv (slopes), "
         f"{args.e12_dir}/*/targets.csv (variants {', '.join(edi.VARIANTS)}; outcome {VARIANT})."),
        "- Deployments: cloud/make_jobs.E12_OURS_RANGES (" + ", ".join(
            f"{n} {a}-{b - 1}" for n, (a, b) in E12_OURS_RANGES.items() if n in datasets) +
        f"), schemes {', '.join(edi.SCHEMES)}: {len(gdep)} deployments, {len(geo)} targets; five environmental "
        f"networks ({', '.join(ENV)}): {n_dep_env} deployments, {n_tgt_env} targets.",
        ("- DI (Meyer & Pebesma 2021, arXiv:2005.07939v1 section 2.4, PDF p.4: \"DI_k = d_k / dbar with dbar the "
         "average of all pairwise distances between the n training data\"; d_k the distance to the nearest "
         "training point, section 2.3): here the feature space is the geographic position, d_k = spherical "
         "distance (km, ds.dist) from target k to the nearest observed sensor, dbar = mean of the |O|(|O|-1)/2 "
         "pairwise spherical distances among the observed sensors of the deployment. Sections 2.1-2.2 "
         "(standardisation, importance weights) are not applied: one feature space, no covariates."),
        ("- log DI = log max(d1, 1e-3 km) - log dbar; relative DI = log max(d1, 1e-3) - mean over o in O of "
         "log max(distance from o to the nearest other observed sensor, 1e-3) (leave-one-out units, no slope); "
         "Delta (d1 only) = b1 (z_v1 - zbar_LOO,1); Delta = b . (z_v - zbar_LOO) (e12_deficit_index delta_loo_d1, "
         "delta_loo). DI, log DI and relative DI do not depend on the base; Delta does (slopes per base)."),
        "- No fit and no parameter: Spearman correlations, decile means and their differences only.",
    ]
    write_report(args.out, header, checks, cells, csp, dsp, dec, dst, s_env, s_all)
    long = pd.concat([csp, dsp, dst, s_env.assign(level="summary", set="env"),
                      s_all.assign(level="summary", set="all")], ignore_index=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(args.csv, index=False)
    logger.info("wrote %s and %s in %.1f s", args.out, args.csv, sec)
    bad = checks["n_unmatched"] > 0 or checks["max_logd1_diff"] > 1e-9 or checks["max_loo_diff"] > 1e-8
    return 3 if bad else 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point (subcommand report)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="compute the tables and write the report")
    r.add_argument("--data-dir", type=Path, default=Path("data"))
    r.add_argument("--splits-dir", type=Path, default=Path("splits/cloud_c9i_20261111"))
    r.add_argument("--e12-dir", type=Path, default=Path("runs/e12_ours"))
    r.add_argument("--cache", type=Path, default=Path("runs/_e12_deficit_20261111_224951"))
    r.add_argument("--out", type=Path, default=Path("evidence/E12_di_baseline.md"))
    r.add_argument("--csv", type=Path, default=Path("evidence/E12_di_baseline.csv"))
    args = ap.parse_args(argv)
    args.argv = argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return report(args)


if __name__ == "__main__":
    sys.exit(main())
