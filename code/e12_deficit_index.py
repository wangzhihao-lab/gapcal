"""E12 deficit index: does a label-free index predict how much coverage the leave-one-out pool loses in a gap?

Reads stored outputs and geometry only (no experiment, no prediction). For every E12 ours deployment
(cloud/make_jobs.E12_OURS_RANGES, three schemes, frozen splits read with e12_splits.load_splits; O = all sensors
minus T) and base b in (krg, lr):

* the standardisation of e11_dev.run_deployment: eo.Standardizer fitted on the configurations phi_sph = (log d1,
  log d5, n_r) of the pseudo-units of the stored Gamma (e7_common.pseudo_units, as prepare_deployment builds
  prep.phi_u; geometry only, every pseudo-unit of every mask, no data-based exclusion);
* z_v of every target (e7_common.target_geometry, context O), z-bar_LOO = mean z of the leave-one-out units
  (e12_ours.loo_masks(O), one unit per o in O), z-bar_Gamma = mean z of the Gamma units (0 by construction);
* the slopes b = (b1, b2, b3)_<base> of the difficulty model from runs/e12_ours/*/deploy.csv.

Indices per target: delta_loo = b . (z_v - z-bar_LOO); delta_gam = b . (z_v - z-bar_Gamma); the one-component
versions delta_loo_d1 = b1 (z_v1 - z-bar_LOO,1) and delta_gam_d1 = b1 (z_v1 - z-bar_Gamma,1).

Outcomes from runs/e12_ours/*/targets.csv, variants loo_global_sc, loo_t_sc, gam_nt_global, t_gbm: log kappa per
target (targets with n_pairs > 0), target coverage cov (pair-weighted), the share of targets with cov >=
e10_local.LOC_LEVEL - LOC_TOL, and the deployment-level pooled coverage of e11_dev.per_deploy_metrics.

Outputs: the report (--out), evidence/E12_deficit_index_cells.csv, evidence/E12_deficit_index_deciles.csv and a
small cache in runs/_e12_deficit_<timestamp>/ (geometry_targets.csv, geometry_deploy.csv); --from-cache DIR
rebuilds everything from a cache. --check-prepare runs e7_assumptions.prepare_deployment on a few deployments and
compares its phi_u, phi_t and standardisation with the geometry-only reconstruction.

Run (from the project root; one process, every thread pool limited to 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I code/e12_deficit_index.py \
    --out evidence/E12_deficit_index.md --check-prepare aqi36:cluster:30 aqi36:isolated:31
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
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
for _p in (_CODE_DIR, _ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e7_common as ec
import e7_ours as eo
import e10_local as e10
import e11_dev as e11
import e12_density as ed
import e12_ours as e12o
import e12_splits as es
from make_jobs import E12_OURS_RANGES

__all__ = ["DeployZ", "decile_labels", "delta_d1", "delta_index", "deployment_z", "main", "spearman"]

logger = logging.getLogger(__name__)

SCHEMES: tuple[str, ...] = ("random", "cluster", "isolated")
BASES: tuple[str, ...] = ("krg", "lr")
VARIANTS: tuple[str, ...] = ("loo_global_sc", "loo_t_sc", "gam_nt_global", "t_gbm")
GAP_VARIANTS: tuple[str, ...] = ("loo_global_sc", "loo_t_sc")
ENV_DATASETS: tuple[str, ...] = ("aqi36", "aqi437", "aurn_pm25", "nrel_al", "aqs_pm25")
INDICES: tuple[str, ...] = ("delta_loo", "delta_loo_d1", "delta_gam", "delta_gam_d1")
LOC_THRESH = e10.LOC_LEVEL - e10.LOC_TOL
NOMINAL = 0.9
N_DECILES = 10
KEY = ["dataset", "scheme", "deploy", "sensor"]
DKEY = ["dataset", "scheme", "deploy"]


# ----------------------------------------------------------------------------- index


def delta_index(z_t: np.ndarray, zbar: np.ndarray, b: np.ndarray) -> np.ndarray:
    """b . (z_v - zbar) for every target.

    Args:
        z_t: (n_t, 3) standardised target configurations.
        zbar: (3,) mean standardised configuration of a pool.
        b: (3,) slopes of the difficulty model.

    Returns:
        (n_t,) index.
    """
    return (np.asarray(z_t, dtype=np.float64) - np.asarray(zbar, dtype=np.float64)) @ np.asarray(b, dtype=np.float64)


def delta_d1(z_t: np.ndarray, zbar: np.ndarray, b: np.ndarray) -> np.ndarray:
    """b1 (z_v1 - zbar_1): the index with the log d1 component only."""
    z = np.asarray(z_t, dtype=np.float64)
    return float(b[0]) * (z[:, 0] - float(zbar[0]))


def decile_labels(x: np.ndarray, n_bins: int = N_DECILES) -> tuple[np.ndarray, np.ndarray]:
    """Quantile bins with right-closed intervals (pd.qcut convention).

    Edges are np.quantile(x, k / n_bins) (linear interpolation). Bin 0 is [edge0, edge1], bin k > 0 is
    (edge_k, edge_{k+1}]: a value equal to an inner edge goes to the lower bin.

    Args:
        x: (n,) finite values.
        n_bins: Number of bins.

    Returns:
        (labels in 0..n_bins-1, edges of length n_bins + 1).
    """
    x = np.asarray(x, dtype=np.float64)
    edges = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    labels = np.searchsorted(edges[1:-1], x, side="left")
    return labels.astype(int), edges


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """Spearman rho, two-sided p and n over the pairs where neither value is NaN (+-inf is kept and ranked)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = ~np.isnan(x) & ~np.isnan(y)
    n = int(ok.sum())
    if n < 3:
        return float("nan"), float("nan"), n
    r = spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue), n


# ----------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class DeployZ:
    """Standardised geometry of one deployment.

    Attributes:
        phi_u: (N_u, 3) raw Gamma unit configurations (what prepare_deployment calls phi_u).
        phi_t: (n_t, 3) raw target configurations.
        z_t: (n_t, 3) standardised targets.
        mean: (3,) Standardizer mean (fitted on phi_u).
        std: (3,) Standardizer standard deviation.
        zbar_loo: (3,) mean standardised leave-one-out unit.
        zbar_gam: (3,) mean standardised Gamma unit (0 up to rounding).
        n_loo: Leave-one-out units (= |O|).
    """

    phi_u: np.ndarray
    phi_t: np.ndarray
    z_t: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    zbar_loo: np.ndarray
    zbar_gam: np.ndarray
    n_loo: int


def deployment_z(ds: Any, obs: np.ndarray, unobs: np.ndarray, gamma: ec.GammaMasks, cfg: ec.E7Config) -> DeployZ:
    """Standardisation of run_deployment rebuilt from geometry, and the pool means.

    Args:
        ds: Dataset (dist, r_sph, road are read).
        obs: Observed sensors O (sorted).
        unobs: Targets T.
        gamma: The deployment's stored pool Gamma.
        cfg: E7 settings (passed through).

    Returns:
        DeployZ.
    """
    obs = np.asarray(obs, dtype=int)
    u_gam = ec.pseudo_units(ds, obs, gamma, cfg)
    u_loo = ec.pseudo_units(ds, obs, e12o.loo_masks(obs), cfg)
    tg = ec.target_geometry(ds, obs, np.asarray(unobs, dtype=int), cfg)
    st = eo.Standardizer.fit(u_gam.phi_sph)
    return DeployZ(phi_u=u_gam.phi_sph, phi_t=tg.phi_sph, z_t=st.transform(tg.phi_sph), mean=st.mean, std=st.std,
                   zbar_loo=st.transform(u_loo.phi_sph).mean(axis=0),
                   zbar_gam=st.transform(u_gam.phi_sph).mean(axis=0), n_loo=len(u_loo))


def compute_geometry(data_dir: Path, splits_dir: Path, datasets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardised targets and pool means of every E12 ours deployment.

    Returns:
        (targets with KEY, log_d1, z1..z3; deployments with DKEY, n_gam, n_loo, mean1..3, std1..3, zl1..3, zg1..3).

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
        for scheme in SCHEMES:
            t0 = time.perf_counter()
            for i in range(a, b):
                rec = splits[(name, scheme)][i]
                if rec["n_sensors"] != n_all:
                    raise RuntimeError(f"{name}: stored n_sensors {rec['n_sensors']} != {n_all}")
                unobs = rec["T"].astype(int)
                obs = np.setdiff1d(np.arange(n_all), unobs, assume_unique=True)
                dz = deployment_z(ds, obs, unobs, rec["full"], cfg)
                t_rows.append(pd.DataFrame({"dataset": name, "scheme": scheme, "deploy": i, "sensor": unobs,
                                            "log_d1": dz.phi_t[:, 0], "z1": dz.z_t[:, 0], "z2": dz.z_t[:, 1],
                                            "z3": dz.z_t[:, 2]}))
                row: dict[str, Any] = {"dataset": name, "scheme": scheme, "deploy": i, "n_gam": len(dz.phi_u),
                                       "n_loo": dz.n_loo}
                for j in range(3):
                    row.update({f"mean{j + 1}": dz.mean[j], f"std{j + 1}": dz.std[j], f"zl{j + 1}": dz.zbar_loo[j],
                                f"zg{j + 1}": dz.zbar_gam[j]})
                d_rows.append(row)
            logger.info("%s %s: %d deployments in %.1f s", name, scheme, b - a, time.perf_counter() - t0)
        del ds
    return pd.concat(t_rows, ignore_index=True), pd.DataFrame(d_rows)


def check_prepare(data_dir: Path, splits_dir: Path, keys: list[tuple[str, str, int]]) -> list[dict[str, Any]]:
    """Run prepare_deployment on a few deployments and compare with the geometry-only reconstruction.

    Returns:
        One dict per deployment: n_units (prep, geometry), phi_u_equal, phi_t_equal, max |mean diff|, max |std diff|,
        max |z_u diff| (prep.z_u vs geometry standardisation of the geometry phi_u), seconds.
    """
    import e7_assumptions as ea

    cfg = es.cfg_e11()
    out = []
    restore = es.install(splits_dir)
    try:
        for name, scheme, i in keys:
            ds = e10.load_dataset(data_dir, name, cfg)
            t0 = time.perf_counter()
            prep = ea.prepare_deployment(ds, scheme, i, cfg)
            sec = time.perf_counter() - t0
            rec = es.load_splits(splits_dir, [name])[(name, scheme)][i]
            unobs = rec["T"].astype(int)
            obs = np.setdiff1d(np.arange(ds.values.shape[1]), unobs, assume_unique=True)
            dz = deployment_z(ds, obs, unobs, rec["full"], cfg)
            st_p = eo.Standardizer.fit(prep.phi_u)
            same_shape = prep.phi_u.shape == dz.phi_u.shape
            z_mine = (dz.phi_u - dz.mean) / dz.std
            out.append({"deploy": f"{name} {scheme} #{i}", "n_units_prep": int(prep.phi_u.shape[0]),
                        "n_units_geo": int(dz.phi_u.shape[0]),
                        "phi_u_equal": bool(same_shape and np.array_equal(prep.phi_u, dz.phi_u)),
                        "phi_t_equal": bool(np.array_equal(prep.phi_t, dz.phi_t)),
                        "max_mean_diff": float(np.max(np.abs(st_p.mean - dz.mean))),
                        "max_std_diff": float(np.max(np.abs(st_p.std - dz.std))),
                        "max_z_u_diff": float(np.max(np.abs(prep.z_u - z_mine))) if same_shape else float("nan"),
                        "sec": sec})
            del ds
    finally:
        restore()
    return out


# ----------------------------------------------------------------------------- slopes, outcomes, index


def read_deploy(root: Path, datasets: list[str]) -> pd.DataFrame:
    """Slopes and unit counts of runs/e12_ours/*/deploy.csv within E12_OURS_RANGES."""
    cols = [*DKEY, "n_units", "n_observed", "n_loo_units", *[f"b{j}_{b}" for b in BASES for j in (1, 2, 3)]]
    parts = [pd.read_csv(p / "deploy.csv", usecols=cols) for p in ed._run_dirs(root, datasets)
             if (p / "deploy.csv").exists()]
    d = pd.concat(parts, ignore_index=True)
    lo = d["dataset"].map(lambda n: E12_OURS_RANGES[n][0])
    hi = d["dataset"].map(lambda n: E12_OURS_RANGES[n][1])
    return d[(d["deploy"] >= lo) & (d["deploy"] < hi)].drop_duplicates(DKEY).reset_index(drop=True)


def add_indices(geo: pd.DataFrame, gdep: pd.DataFrame, slopes: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per target x base with the four indices."""
    m = geo.merge(gdep, on=DKEY, how="left").merge(slopes, on=DKEY, how="inner")
    z = m[["z1", "z2", "z3"]].to_numpy()
    zl = m[["zl1", "zl2", "zl3"]].to_numpy()
    zg = m[["zg1", "zg2", "zg3"]].to_numpy()
    frames = []
    for base in BASES:
        b = m[[f"b1_{base}", f"b2_{base}", f"b3_{base}"]].to_numpy()
        f = m[KEY].copy()
        f["base"] = base
        f["delta_loo"] = ((z - zl) * b).sum(axis=1)
        f["delta_loo_d1"] = b[:, 0] * (z[:, 0] - zl[:, 0])
        f["delta_gam"] = ((z - zg) * b).sum(axis=1)
        f["delta_gam_d1"] = b[:, 0] * (z[:, 0] - zg[:, 0])
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def outcomes(res: pd.DataFrame) -> pd.DataFrame:
    """Wide target outcomes: per KEY x base the cov, log kappa (NaN without pairs) and n_pairs of every variant."""
    r = res.copy()
    with np.errstate(divide="ignore"):
        r["logk"] = np.where(r["n_pairs"] > 0, np.log(r["kappa"].astype(np.float64)), np.nan)
    r["cov"] = np.where(r["n_pairs"] > 0, r["cov"], np.nan)
    r = r.drop_duplicates([*KEY, "base", "variant"])
    w = r.set_index([*KEY, "base", "variant"])[["cov", "logk", "n_pairs"]].unstack("variant")
    w.columns = [f"{a}_{v}" for a, v in w.columns]
    return w.reset_index()


# ----------------------------------------------------------------------------- tables


def decile_table(t: pd.DataFrame, index: str) -> pd.DataFrame:
    """Section-1 deciles of an index over the targets of t, per base."""
    rows = []
    for base in BASES:
        g = t[t["base"] == base]
        lab, edges = decile_labels(g[index].to_numpy())
        for k in range(N_DECILES):
            s = g[lab == k]
            row: dict[str, Any] = {"index": index, "base": base, "decile": k + 1, "n_tgt": len(s),
                                   "lo": edges[k], "hi": edges[k + 1], "mean": float(s[index].mean())}
            for v in VARIANTS:
                has = s[f"n_pairs_{v}"] > 0
                n = s.loc[has, f"n_pairs_{v}"].to_numpy(dtype=np.float64)
                c = s.loc[has, f"cov_{v}"].to_numpy(dtype=np.float64)
                row[f"logk_med_{v}"] = float(np.median(s.loc[has, f"logk_{v}"])) if has.any() else float("nan")
                row[f"cov_{v}"] = float((c * n).sum() / n.sum()) if n.sum() else float("nan")
                row[f"loc_{v}"] = float(np.mean(c >= LOC_THRESH)) if has.any() else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def target_spearman(t: pd.DataFrame) -> pd.DataFrame:
    """Section-1 Spearman(index, log kappa): pooled over ENV_DATASETS and within each dataset."""
    rows = []
    groups = [("5 env pooled", t[t["dataset"].isin(ENV_DATASETS)])]
    groups += [(n, t[t["dataset"] == n]) for n in E12_OURS_RANGES if (t["dataset"] == n).any()]
    for label, g in groups:
        for index in ("delta_loo", "delta_gam"):
            for base in BASES:
                gb = g[g["base"] == base]
                row: dict[str, Any] = {"set": label, "index": index, "base": base}
                for v in VARIANTS:
                    rho, _p, n = spearman(gb[index].to_numpy(), gb[f"logk_{v}"].to_numpy())
                    row[f"rho_{v}"] = rho
                    row["n"] = n
                rows.append(row)
    return pd.DataFrame(rows)


def deploy_table(t: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    """Per deployment x base: mean of every index over the targets and the pooled coverage of every variant."""
    di = t.groupby([*DKEY, "base"], sort=False)[list(INDICES)].mean().reset_index()
    pdm = e11.per_deploy_metrics(res)
    cov = pdm.set_index([*DKEY, "base", "variant"])["cov"].unstack("variant")
    cov.columns = [f"cov_{c}" for c in cov.columns]
    cov = cov.reset_index()
    return di.merge(cov, on=[*DKEY, "base"], how="left")


def deploy_spearman(dt: pd.DataFrame) -> pd.DataFrame:
    """Section-2 Spearman(deployment mean index, deployment coverage): per dataset and pooled over ENV_DATASETS."""
    rows = []
    groups = [(n, dt[dt["dataset"] == n]) for n in E12_OURS_RANGES if (dt["dataset"] == n).any()]
    groups.append(("5 env pooled", dt[dt["dataset"].isin(ENV_DATASETS)]))
    for label, g in groups:
        for index in ("delta_loo", "delta_gam"):
            for base in BASES:
                gb = g[g["base"] == base]
                row: dict[str, Any] = {"set": label, "index": index, "base": base}
                for v in VARIANTS:
                    rho, _p, n = spearman(gb[index].to_numpy(), gb[f"cov_{v}"].to_numpy())
                    row[f"rho_{v}"] = rho
                    row["n"] = n
                rows.append(row)
    return pd.DataFrame(rows)


def cell_table(dt: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Section-3 cells: means over the deployments of the cell, gaps 0.9 - coverage."""
    order = {n: k for k, n in enumerate(E12_OURS_RANGES)}
    rows = []
    for (name, scheme, base), g in dt.groupby(["dataset", "scheme", "base"], sort=False):
        row: dict[str, Any] = {"dataset": name, "scheme": scheme, "base": base, "n_dep": len(g),
                               "n_tgt": int(((t["dataset"] == name) & (t["scheme"] == scheme)
                                             & (t["base"] == base)).sum())}
        for index in INDICES:
            row[index] = float(g[index].mean())
        for v in VARIANTS:
            row[f"cov_{v}"] = float(g[f"cov_{v}"].mean())
        for v in GAP_VARIANTS:
            row[f"gap_{v}"] = NOMINAL - row[f"cov_{v}"]
        rows.append(row)
    c = pd.DataFrame(rows)
    key = {**order, **{s: k for k, s in enumerate(SCHEMES)}, "krg": 0, "lr": 1}
    return c.sort_values(["base", "dataset", "scheme"], key=lambda s: s.map(key)).reset_index(drop=True)


def cell_spearman(cells: pd.DataFrame) -> pd.DataFrame:
    """Section-3/4 Spearman across cells of every index with the gaps and the other coverages."""
    rows = []
    for label, sel in (("15 env cells", cells["dataset"].isin(ENV_DATASETS)), ("21 cells", cells["dataset"].notna())):
        for index in INDICES:
            for base in BASES:
                g = cells[sel & (cells["base"] == base)]
                row: dict[str, Any] = {"set": label, "index": index, "base": base, "n": len(g)}
                for v in GAP_VARIANTS:
                    row[f"rho_gap_{v}"] = spearman(g[index].to_numpy(), g[f"gap_{v}"].to_numpy())[0]
                for v in VARIANTS:
                    if v not in GAP_VARIANTS:
                        row[f"rho_cov_{v}"] = spearman(g[index].to_numpy(), g[f"cov_{v}"].to_numpy())[0]
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report


def geometry_checks(geo: pd.DataFrame, gdep: pd.DataFrame, slopes: pd.DataFrame, res: pd.DataFrame) -> list[str]:
    """Report lines: unit counts vs deploy.csv, log d1 vs targets.csv, |z-bar_Gamma|, slope coverage."""
    m = gdep.merge(slopes, on=DKEY, how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    n_u = int((both["n_gam"] != both["n_units"]).sum())
    n_l = int((both["n_loo"] != both["n_loo_units"]).sum())
    n_o = int((both["n_loo"] != both["n_observed"]).sum())
    zg = float(np.abs(gdep[["zg1", "zg2", "zg3"]].to_numpy()).max())
    ck = ed.check_log_d1(geo, res)
    nan_b = int(slopes[[f"b{j}_{b}" for b in BASES for j in (1, 2, 3)]].isna().any(axis=1).sum())
    npv = res.groupby([*KEY, "base"])["n_pairs"].agg(["min", "max", "size"])
    n_np = int((npv["min"] != npv["max"]).sum())
    n_sz = int((npv["size"] != len(VARIANTS)).sum())
    return [
        (f"- Deployments: geometry {len(gdep)}, deploy.csv {len(slopes)}, matched {len(both)}; geometry only "
        f"{int((m['_merge'] == 'left_only').sum())}, deploy.csv only {int((m['_merge'] == 'right_only').sum())}; "
        f"deploy.csv rows with a NaN slope: {nan_b}."),
        (f"- Gamma units: geometry n_gam != deploy.csv n_units in {n_u} deployments; leave-one-out units != "
        f"n_loo_units in {n_l}; != n_observed in {n_o}."),
        f"- max |z-bar_Gamma| over deployments and components: {zg:.2e} (0 by construction).",
        (f"- targets.csv: target x base with n_pairs differing across the four variants: {n_np}; with a number of "
        f"variant rows other than {len(VARIANTS)}: {n_sz} (of {len(npv)})."),
        (f"- Target log d1 vs runs/e12_ours targets.csv: n_geo {ck['n_geo']:.0f}, n_ref {ck['n_ref']:.0f}, missing "
        f"{ck['n_missing']:.0f}, extra {ck['n_extra']:.0f}, mismatch (> 1e-9) {ck['n_mismatch']:.0f}, max |diff| "
        f"{ck['max_abs_diff']:.3g}."),
    ]


def _fmt_sp(df: pd.DataFrame) -> str:
    first = [c for c in ("set", "index", "base", "n") if c in df.columns]
    df = df[first + [c for c in df.columns if c not in first]]
    return ed._md(df, {c: "+.3f" for c in df.columns if c.startswith("rho")})


def write_report(out: Path, header: list[str], checks: list[str], prep_checks: list[dict[str, Any]],
                 dec: pd.DataFrame, tsp: pd.DataFrame, dsp: pd.DataFrame, cells: pd.DataFrame,
                 csp: pd.DataFrame) -> None:
    """Write the markdown report (tables only)."""
    s = ["# E12 deficit index: label-free index vs coverage lost by the leave-one-out pool", "", *header, ""]
    s += ["## 0. Checks", "", *checks, ""]
    if prep_checks:
        s += ["prepare_deployment vs geometry-only reconstruction (splits installed with e12_splits.install):", "",
              _md_records(prep_checks), ""]
    vfmt = {f"{p}_{v}": "pct" for p in ("cov", "loc") for v in VARIANTS}
    lfmt = {f"logk_med_{v}": "+.3f" for v in VARIANTS}
    for index in ("delta_loo", "delta_gam"):
        for base in BASES:
            d = dec[(dec["index"] == index) & (dec["base"] == base)].drop(columns=["index"])
            s += [f"## 1. Target deciles of {index}, base {base} ({', '.join(ENV_DATASETS)}, all schemes)", ""]
            s += [ed._md(d, {"lo": "+.3f", "hi": "+.3f", "mean": "+.3f", **lfmt, **vfmt}), ""]
    s += [("Deciles: np.quantile edges (lo, hi), right-closed (a value on an inner edge goes to the lower decile). "
           "n_tgt all targets of the decile; logk_med_* median log kappa over targets with n_pairs > 0; cov_* "
           "pair-weighted target coverage (%); loc_* share (%) of targets with n_pairs > 0 and cov >= 90%."), ""]
    s += ["## 1b. Target-level Spearman(index, log kappa)", "", _fmt_sp(tsp), "",
          ("n: targets with n_pairs > 0 (n_pairs of a target and base is the same in the four variants; checked "
           "in section 0)."), ""]
    s += ["## 2. Deployment-level Spearman(mean index over targets, pooled coverage e11_dev.per_deploy_metrics)", "",
          _fmt_sp(dsp), ""]
    cfmt = {**{i: "+.3f" for i in INDICES}, **{f"cov_{v}": "pct" for v in VARIANTS},
            **{f"gap_{v}": "pp" for v in GAP_VARIANTS}}
    for base in BASES:
        s += [f"## 3. Cells (dataset x scheme), base {base}", "",
              ed._md(cells[cells["base"] == base].drop(columns=["base"]), cfmt), ""]
    s += [("Indices: mean over the cell's deployments of the deployment mean over targets; cov_*: mean over "
           "deployments of the pooled coverage (%); gap_* = 90 - cov_* (percentage points)."), ""]
    s += ["## 3b/4. Spearman across cells (delta_loo / delta_gam: three components; *_d1: log d1 only)", "",
          _fmt_sp(csp), ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(s), encoding="utf-8")


def _md_records(recs: list[dict[str, Any]]) -> str:
    df = pd.DataFrame(recs)
    return ed._md(df, {"max_mean_diff": ".2e", "max_std_diff": ".2e", "max_z_u_diff": ".2e", "sec": ".1f"})


# ----------------------------------------------------------------------------- main


def _parse_key(text: str) -> tuple[str, str, int]:
    name, scheme, i = text.split(":")
    return name, scheme, int(i)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 on success, 3 when a geometry check fails (unit counts, log d1, prepare_deployment).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--splits-dir", type=Path, default=Path("splits/cloud_c9i_20261111"))
    ap.add_argument("--e12-dir", type=Path, default=Path("runs/e12_ours"))
    ap.add_argument("--out", type=Path, default=Path("evidence/E12_deficit_index.md"))
    ap.add_argument("--cells-csv", type=Path, default=Path("evidence/E12_deficit_index_cells.csv"))
    ap.add_argument("--deciles-csv", type=Path, default=Path("evidence/E12_deficit_index_deciles.csv"))
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--from-cache", type=Path, default=None)
    ap.add_argument("--datasets", nargs="+", default=list(E12_OURS_RANGES))
    ap.add_argument("--check-prepare", nargs="*", default=[], help="dataset:scheme:deploy to run prepare_deployment")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t_start = time.perf_counter()
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with threadpool_limits(limits=1):
        prep_checks = check_prepare(args.data_dir, args.splits_dir, [_parse_key(k) for k in args.check_prepare])
        if args.from_cache is not None:
            geo = pd.read_csv(args.from_cache / "geometry_targets.csv")
            gdep = pd.read_csv(args.from_cache / "geometry_deploy.csv")
            cache = args.from_cache
        else:
            geo, gdep = compute_geometry(args.data_dir, args.splits_dir, args.datasets)
            cache = args.cache_dir or Path(f"runs/_e12_deficit_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            cache.mkdir(parents=True, exist_ok=True)
            geo.to_csv(cache / "geometry_targets.csv", index=False)
            gdep.to_csv(cache / "geometry_deploy.csv", index=False)
        sec_geo = time.perf_counter() - t_start
        datasets = sorted(set(geo["dataset"]), key=list(E12_OURS_RANGES).index)
        slopes = read_deploy(args.e12_dir, datasets)
        res = ed.read_targets(args.e12_dir, datasets, list(e11.TARGET_COLUMNS), VARIANTS)
        res = res.merge(gdep[DKEY], on=DKEY)
        checks = geometry_checks(geo, gdep, slopes, res)
        idx = add_indices(geo, gdep, slopes)
        t = idx.merge(outcomes(res), on=[*KEY, "base"], how="left")
        env = t[t["dataset"].isin(ENV_DATASETS)]
        dec = pd.concat([decile_table(env, i) for i in ("delta_loo", "delta_gam")], ignore_index=True)
        tsp = target_spearman(t)
        dt = deploy_table(t, res)
        dsp = deploy_spearman(dt)
        cells = cell_table(dt, t)
        csp = cell_spearman(cells)
    sec = time.perf_counter() - t_start
    cmd = " ".join(shlex.quote(a) for a in (sys.argv if argv is None else ["code/e12_deficit_index.py", *argv]))
    header = [
        f"- Generated: {started} (wall {sec:.0f} s; prepare check + geometry {sec_geo:.0f} s).",
        f"- Command: `{cmd}`",
        (f"- Read: splits {args.splits_dir}, data {args.data_dir} (coordinates only, plus the full data for the "
         f"prepare_deployment check), {args.e12_dir}/*/deploy.csv (b1..b3 per base, n_units, n_loo_units), "
         f"{args.e12_dir}/*/targets.csv (variants {', '.join(VARIANTS)}); cache {cache}."),
        "- Deployments: cloud/make_jobs.E12_OURS_RANGES (" + ", ".join(
            f"{n} {a}-{b - 1}" for n, (a, b) in E12_OURS_RANGES.items() if n in datasets) +
        f"), schemes {', '.join(SCHEMES)}; O = all sensors minus T.",
        ("- phi_u (e7_assumptions.prepare_deployment): phi_u = e7_common.pseudo_units(ds, O, Gamma).phi_sph with "
         "Gamma = e7_common.gamma_masks(ds, O, cfg, key), replaced by the stored full pool under e12_splits.install. "
         "pseudo_units reads only ds.dist / ds.r_sph (one unit per masked sensor of every mask, all masks, no "
         "readings); the units are not filtered by data validity. Data validity enters only the difficulty fit "
         "(e10_local.fit_difficulty keeps units with a finite log Q), whose slopes are read from deploy.csv. "
         "The standardisation eo.Standardizer.fit(prep.phi_u) is therefore rebuilt exactly from geometry."),
        ("- z = (phi_sph - mean) / std with the Standardizer fitted on the Gamma units; components (log d1, log d5, "
         "n_r), unsigned. delta_loo = b.(z_v - mean z of the leave-one-out units); delta_gam = b.(z_v - mean z of the "
         "Gamma units) = b.z_v; *_d1 = b1 (z_v1 - zbar_1). b = (b1, b2, b3)_<base> of deploy.csv."),
        ("- log kappa: natural log of targets.csv kappa (needed / given half-width), targets with n_pairs > 0. "
         f"Local threshold cov >= e10_local.LOC_LEVEL - LOC_TOL = {LOC_THRESH:.12g}."),
    ]
    write_report(args.out, header, checks, prep_checks, dec, tsp, dsp, cells, csp)
    cells.to_csv(args.cells_csv, index=False)
    dec.to_csv(args.deciles_csv, index=False)
    logger.info("wrote %s, %s, %s in %.1f s", args.out, args.cells_csv, args.deciles_csv, sec)
    bad = any("mismatch (> 1e-9) 0," not in c for c in checks if c.startswith("- Target log d1"))
    bad = bad or any(not (r["phi_u_equal"] and r["phi_t_equal"]) for r in prep_checks)
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
