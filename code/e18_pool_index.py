"""E18 pool index: density deficit of the administrative-gap targets relative to three calibration pools.

Geometry only (coordinates and splits; no prediction, no calibration, no network). For every administrative
deployment (dataset d, deployment i; hold-out name "cluster", deployments from 1000; O = all sensors minus T) of four
scopes (2023: data, AQS 2024, AQS 2022, AURN 2024) and base b in (krg, lr):

1. Standardiser: e12_deficit_index.deployment_z(ds, O, T, Gamma_geo, cfg), Gamma_geo the "full" pool of the geometric
   (Gamma) admin splits; its mean / std are those of the existing index (fitted on the Gamma pseudo-units). It also
   gives z_v of every target, z-bar_LOO (leave-one-out units of O) and z-bar_geo (0 by construction).
2. z-bar_fam: e7_common.pseudo_units(ds, O, Gamma_fam, cfg).phi_sph of the same deployment's "full" pool of the
   administrative (fam) splits (code/e17_fampool.py: the other administrative units held out whole), transformed with
   the standardiser of step 1, averaged. T and n_sensors (hence O) of the two splits files must be equal.
3. Slopes b: e13_admin_predict.median_slopes of runs/e12_ours/*/deploy.csv (e12_deficit_index.read_deploy over the
   five environmental networks of 2023, as e13_admin_predict.e12_training), per network and base. The confirmation
   scopes use the same 2023 slopes; no output of a confirmation year is read.
4. Per target: delta_v(P) = b . (z_v - z-bar_P), P in {loo, geo, fam} (e13_admin_predict.target_delta with the pool
   mean in place of z-bar_LOO); per deployment: mean, median, P90 (e13_admin_predict.deploy_summary).

Outputs: --out-csv (one row per scope x dataset x deployment x base) and --out (definitions, summary tables, checks;
no interpretation). Self-check: the leave-one-out deployment mean equals delta_mean of evidence/E13_admin_predictions.csv
(2023) and evidence/E17_conf_predictions_{y2024,y2022,aurn2024}.csv (written with float_format %.6f).

Run (from the project root; one process, every thread pool limited to 1 thread):
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    MKL_NUM_THREADS=1 .venv/bin/python -I code/e18_pool_index.py

"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
import time
from collections.abc import Callable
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
import e7_ours as eo
import e10_local as e10
import e12_deficit_index as edi
import e12_density as ed
import e12_splits as es
import e13_admin_predict as eap
import uk_e7_report as er

__all__ = ["POOLS", "SCOPES", "PoolZ", "Scope", "deploy_table", "main", "paired_table", "pool_z", "scope_geometry",
           "self_check", "summary_table"]

logger = logging.getLogger(__name__)

POOLS: tuple[str, ...] = ("loo", "geo", "fam")
BASES: tuple[str, ...] = eap.BASES
SCHEME = eap.ADMIN_SCHEME
DKEY = edi.DKEY


@dataclass(frozen=True)
class Scope:
    """One block of administrative deployments.

    Attributes:
        label: Scope label (2023, AQS 2024, ...).
        data_dir: Data directory (clean/<dataset>.npz; coordinates are read).
        geo_dir: Geometric (Gamma) admin splits directory.
        fam_dir: Administrative-pool (fam) splits directory.
        datasets: Datasets of the scope.
        ref_csv: Prediction CSV whose delta_mean is the leave-one-out index (self-check).
    """

    label: str
    data_dir: Path
    geo_dir: Path
    fam_dir: Path
    datasets: tuple[str, ...]
    ref_csv: Path


SCOPES: tuple[Scope, ...] = (
    Scope("2023", Path("data"), Path("splits/admin_20261111"), Path("splits/admin_fam_20261112"),
          ("aqi437", "aqs_pm25", "aurn_pm25"), Path("evidence/E13_admin_predictions.csv")),
    Scope("AQS 2024", Path("data_e17/y2024"), Path("splits/e17_conf_y2024_admin"), Path("splits/e17_conf_y2024_fam"),
          ("aqs_pm25",), Path("evidence/E17_conf_predictions_y2024.csv")),
    Scope("AQS 2022", Path("data_e17/y2022"), Path("splits/e17_conf_y2022_admin"), Path("splits/e17_conf_y2022_fam"),
          ("aqs_pm25",), Path("evidence/E17_conf_predictions_y2022.csv")),
    Scope("AURN 2024", Path("data_e17/aurn2024"), Path("splits/e17_conf_aurn2024_admin"),
          Path("splits/e17_conf_aurn2024_fam"), ("aurn_pm25",), Path("evidence/E17_conf_predictions_aurn2024.csv")),
)


# ----------------------------------------------------------------------------- geometry


@dataclass(frozen=True)
class PoolZ:
    """Standardised geometry of one deployment with the three pool means.

    Attributes:
        dz: e12_deficit_index.DeployZ (standardiser fitted on the Gamma_geo units; z_t, zbar_loo, zbar_gam).
        zbar_fam: (3,) mean standardised fam pseudo-unit.
        n_geo: Gamma_geo pseudo-units.
        n_fam: fam pseudo-units.
    """

    dz: edi.DeployZ
    zbar_fam: np.ndarray
    n_geo: int
    n_fam: int


def pool_z(ds: Any, obs: np.ndarray, unobs: np.ndarray, gamma_geo: ec.GammaMasks, gamma_fam: ec.GammaMasks,
           cfg: ec.E7Config) -> PoolZ:
    """Pool means of one deployment in the standardisation of the Gamma_geo pool.

    Args:
        ds: Dataset (dist, r_sph, road are read).
        obs: Observed sensors O (sorted).
        unobs: Targets T.
        gamma_geo: Stored geometric pool ("full" of the Gamma splits).
        gamma_fam: Stored administrative pool ("full" of the fam splits).
        cfg: E7 settings.

    Returns:
        PoolZ.
    """
    dz = edi.deployment_z(ds, obs, unobs, gamma_geo, cfg)
    u_fam = ec.pseudo_units(ds, np.asarray(obs, dtype=int), gamma_fam, cfg)
    st = eo.Standardizer(mean=dz.mean, std=dz.std)
    return PoolZ(dz=dz, zbar_fam=st.transform(u_fam.phi_sph).mean(axis=0), n_geo=len(dz.phi_u),
                 n_fam=int(u_fam.phi_sph.shape[0]))


def scope_geometry(scope: Scope, loader: Callable[[Path, str], Any] | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Targets and pool means of every administrative deployment of a scope.

    Args:
        scope: The scope.
        loader: (data_dir, dataset) -> Dataset; default e10_local.load_dataset with e12_splits.cfg_e11().

    Returns:
        (targets: DKEY, sensor, z1..z3; deployments: DKEY, n_tgt, n_loo, n_geo, n_fam, zl1..3, zg1..3, zf1..3).

    Raises:
        RuntimeError: If the two splits directories disagree (deployments, T, n_sensors) or n_sensors differs from
            the dataset.
    """
    cfg = es.cfg_e11()
    load = loader or (lambda d, n: e10.load_dataset(d, n, cfg))
    t_rows: list[pd.DataFrame] = []
    d_rows: list[dict[str, Any]] = []
    for name in scope.datasets:
        ds = load(scope.data_dir, name)
        geo = es.load_splits(scope.geo_dir, [name]).get((name, SCHEME), {})
        fam = es.load_splits(scope.fam_dir, [name]).get((name, SCHEME), {})
        if not geo or sorted(geo) != sorted(fam):
            raise RuntimeError(f"{scope.label} {name}: deployments differ ({len(geo)} geo, {len(fam)} fam)")
        n_all = int(np.asarray(ds.dist).shape[0])
        t0 = time.perf_counter()
        for i in sorted(geo):
            rg, rf = geo[i], fam[i]
            if rg["n_sensors"] != n_all or rf["n_sensors"] != n_all:
                raise RuntimeError(f"{scope.label} {name} #{i}: n_sensors {rg['n_sensors']}/{rf['n_sensors']} "
                                   f"vs {n_all}")
            if not np.array_equal(rg["T"], rf["T"]):
                raise RuntimeError(f"{scope.label} {name} #{i}: T differs between {scope.geo_dir} and "
                                   f"{scope.fam_dir}")
            unobs = rg["T"].astype(int)
            obs = np.setdiff1d(np.arange(n_all), unobs, assume_unique=True)
            pz = pool_z(ds, obs, unobs, rg["full"], rf["full"], cfg)
            dz = pz.dz
            t_rows.append(pd.DataFrame({"dataset": name, "scheme": SCHEME, "deploy": i, "sensor": unobs,
                                        "z1": dz.z_t[:, 0], "z2": dz.z_t[:, 1], "z3": dz.z_t[:, 2]}))
            row: dict[str, Any] = {"dataset": name, "scheme": SCHEME, "deploy": i, "n_tgt": int(unobs.size),
                                   "n_loo": dz.n_loo, "n_geo": pz.n_geo, "n_fam": pz.n_fam}
            for j in range(3):
                row.update({f"zl{j + 1}": dz.zbar_loo[j], f"zg{j + 1}": dz.zbar_gam[j],
                            f"zf{j + 1}": pz.zbar_fam[j], f"zt{j + 1}": float(dz.z_t[:, j].mean())})
            d_rows.append(row)
        logger.info("%s %s: %d deployments in %.1f s", scope.label, name, len(geo), time.perf_counter() - t0)
        del ds
    return pd.concat(t_rows, ignore_index=True), pd.DataFrame(d_rows)


# ----------------------------------------------------------------------------- index


_ZCOL = {"loo": "zl", "geo": "zg", "fam": "zf"}


def deploy_table(geo: pd.DataFrame, gdep: pd.DataFrame, med: pd.DataFrame) -> pd.DataFrame:
    """Per deployment and base: counts, pool means, target mean z, slopes and the three indices' mean/median/P90.

    Args:
        geo: Targets of one scope (DKEY, sensor, z1..z3).
        gdep: Deployments of the scope (scope_geometry).
        med: e13_admin_predict.median_slopes output.

    Returns:
        DKEY, base, n_tgt, n_loo, n_geo, n_fam, b1..b3, zt*, zl*, zg*, zf*, <pool>_mean/_median/_p90.
    """
    out = gdep.merge(pd.DataFrame({"base": list(BASES)}), how="cross")
    out = out.merge(med[["dataset", "base", "b1", "b2", "b3"]], on=["dataset", "base"], how="left")
    for pool in POOLS:
        c = _ZCOL[pool]
        g = gdep[DKEY].copy()
        for j in (1, 2, 3):
            g[f"zl{j}"] = gdep[f"{c}{j}"]
        s = eap.deploy_summary(eap.target_delta(geo, g, med))
        s = s[[*DKEY, "base", "delta_mean", "delta_median", "delta_p90"]].rename(
            columns={"delta_mean": f"{pool}_mean", "delta_median": f"{pool}_median", "delta_p90": f"{pool}_p90"})
        out = out.merge(s, on=[*DKEY, "base"], how="left")
    return out


def _interval_text(x: np.ndarray, digits: int = 3) -> str:
    iv = er.t_interval(x)
    return f"{iv.mean:+.{digits}f} [{iv.lo:+.{digits}f}, {iv.hi:+.{digits}f}]"


def summary_table(tab: pd.DataFrame) -> pd.DataFrame:
    """Per scope x dataset x base: n_dep and, per pool, the cross-deployment mean [t 95% CI], median, min, max and
    share (%) of deployments with a positive deployment mean index."""
    rows = []
    for (label, name, base), g in tab.groupby(["label", "dataset", "base"], sort=False):
        row: dict[str, Any] = {"label": label, "dataset": name, "base": base, "n_dep": len(g)}
        for pool in POOLS:
            x = g[f"{pool}_mean"].to_numpy(dtype=np.float64)
            row.update({f"{pool} mean [95% CI]": _interval_text(x), f"{pool} median": float(np.median(x)),
                        f"{pool} min": float(x.min()), f"{pool} max": float(x.max()),
                        f"{pool} >0 (%)": float(np.mean(x > 0))})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_table(tab: pd.DataFrame) -> pd.DataFrame:
    """Per scope x dataset x base: deployment-paired fam_mean - loo_mean, mean [t 95% CI], median, min, max."""
    rows = []
    for (label, name, base), g in tab.groupby(["label", "dataset", "base"], sort=False):
        d = (g["fam_mean"] - g["loo_mean"]).to_numpy(dtype=np.float64)
        rows.append({"label": label, "dataset": name, "base": base, "n_dep": len(g),
                     "fam - loo mean [95% CI]": _interval_text(d), "median": float(np.median(d)),
                     "min": float(d.min()), "max": float(d.max())})
    return pd.DataFrame(rows)


def self_check(tab: pd.DataFrame, ref: pd.DataFrame) -> dict[str, float]:
    """Compare loo_mean (and n_tgt) of one scope with delta_mean (n_targets) of the reference prediction CSV.

    Returns:
        n_mine, n_ref, n_matched, max_abs_diff, n_tgt_mismatch.
    """
    r = ref[["dataset", "deploy", "base", "delta_mean", "n_targets"]].rename(
        columns={"delta_mean": "ref_delta_mean", "n_targets": "ref_n_targets"})
    m = tab.merge(r, on=["dataset", "deploy", "base"], how="inner")
    d = (m["loo_mean"] - m["ref_delta_mean"]).abs()
    return {"n_mine": float(len(tab)), "n_ref": float(len(ref)), "n_matched": float(len(m)),
            "max_abs_diff": float(d.max()) if len(m) else float("nan"),
            "n_tgt_mismatch": float((m["n_tgt"] != m["ref_n_targets"]).sum())}


# ----------------------------------------------------------------------------- report and main


def _units(scope: Scope) -> pd.DataFrame:
    a = pd.read_csv(scope.geo_dir / "admin_units.csv", dtype={"unit_id": str})
    b = pd.read_csv(scope.fam_dir / "admin_units.csv", dtype={"unit_id": str})
    if not a.equals(b):
        raise RuntimeError(f"{scope.label}: admin_units.csv differs between {scope.geo_dir} and {scope.fam_dir}")
    return a[a["dataset"].isin(scope.datasets)]


def run(scopes: tuple[Scope, ...], e12_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str], bool]:
    """All scopes: the per-deployment table, the slopes, the check lines and whether every check passed.

    A scope passes when every row is matched in the reference, max |loo_mean - delta_mean| <= 1e-6 (the reference
    has six decimals) and the target and leave-one-out counts agree with admin_units.csv.
    """
    med = eap.median_slopes(edi.read_deploy(e12_dir, list(eap.ENV)))
    tabs, checks, ok = [], [], True
    for sc in scopes:
        geo, gdep = scope_geometry(sc)
        units = _units(sc)
        t = deploy_table(geo, gdep, med).merge(units[["dataset", "deploy", "unit_type", "unit_id", "n_targets",
                                                      "n_observed"]], on=["dataset", "deploy"], how="left")
        t.insert(0, "label", sc.label)
        ref = pd.read_csv(sc.ref_csv, dtype={"unit_id": str})
        ck = self_check(t, ref[ref["dataset"].isin(sc.datasets)])
        n_u = len(units)
        bad_u = int((t["n_tgt"] != t["n_targets"]).sum() + (t["n_loo"] != t["n_observed"]).sum())
        zg = float(np.abs(gdep[["zg1", "zg2", "zg3"]].to_numpy()).max())
        checks.append(f"- {sc.label}: loo_mean vs {sc.ref_csv} delta_mean: rows here {ck['n_mine']:.0f}, in the "
                      f"reference {ck['n_ref']:.0f}, matched {ck['n_matched']:.0f}, max |diff| "
                      f"{ck['max_abs_diff']:.2e} (reference written with %.6f), n_tgt mismatches "
                      f"{ck['n_tgt_mismatch']:.0f}; admin_units.csv units {n_u}, rows with n_tgt != n_targets or "
                      f"n_loo != n_observed {bad_u}; max |z-bar_geo| {zg:.1e}.")
        ok = ok and ck["n_matched"] == ck["n_mine"] == ck["n_ref"] and ck["max_abs_diff"] <= 1e-6 \
            and ck["n_tgt_mismatch"] == 0 and bad_u == 0
        tabs.append(t.drop(columns=["scheme", "n_targets", "n_observed"]))
    tab = pd.concat(tabs, ignore_index=True)
    first = ["label", "dataset", "deploy", "unit_type", "unit_id", "base"]
    return tab[first + [c for c in tab.columns if c not in first]], med, checks, ok


def write_report(out: Path, header: list[str], checks: list[str], med: pd.DataFrame, summ: pd.DataFrame,
                 paired: pd.DataFrame) -> None:
    """Markdown report: definitions, checks, slopes, summary tables (numbers only)."""
    num = {c: "+.3f" for c in summ.columns if c.endswith(("median", "min", "max"))}
    num.update({c: "pct" for c in summ.columns if c.endswith(">0 (%)")})
    s = ["# E18 pool index: density deficit of administrative-gap targets relative to three pools", "", *header, "",
         "## 0. Checks", "", *checks, "",
         "## 1. Slopes b (2023 E12, component-wise median per network and base)", "",
         ed._md(med[med["dataset"].isin(["aqi437", "aqs_pm25", "aurn_pm25"])],
                {"b1": "+.5f", "b2": "+.5f", "b3": "+.5f"}), "",
         "## 2. Deployment mean index per pool", "", ed._md(summ, num), "",
         ("Per pool P: the deployment mean index is the mean over the deployment's targets of b . (z_v - z-bar_P); "
          "'mean [95% CI]' is its mean over deployments with the t 95% interval (uk_e7_report.t_interval); median, "
          "min, max over deployments; '>0 (%)' the share of deployments whose mean index is > 0."), "",
         "## 3. Paired difference fam - loo of the deployment mean index", "",
         ed._md(paired, {"median": "+.3f", "min": "+.3f", "max": "+.3f"}), ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(s), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 on success, 3 when the leave-one-out self-check fails (max |diff| > 1e-6, missing rows or n_tgt mismatch).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--e12-dir", type=Path, default=Path("runs/e12_ours"))
    ap.add_argument("--out", type=Path, default=Path("evidence/E18_pool_index.md"))
    ap.add_argument("--out-csv", type=Path, default=Path("evidence/E18_pool_index.csv"))
    ap.add_argument("--scopes", nargs="+", default=[s.label for s in SCOPES])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for p in (args.out, args.out_csv):
        if p.exists() and not args.overwrite:
            logger.error("%s exists; use --overwrite", p)
            return 2
    scopes = tuple(s for s in SCOPES if s.label in set(args.scopes))
    t0 = time.perf_counter()
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with threadpool_limits(limits=1):
        tab, med, checks, ok = run(scopes, args.e12_dir)
    summ, paired = summary_table(tab), paired_table(tab)
    tab.to_csv(args.out_csv, index=False, float_format="%.6f")
    cmd = " ".join(shlex.quote(a) for a in (sys.argv if argv is None else ["code/e18_pool_index.py", *argv]))
    header = [
        f"- Generated: {started} (wall {time.perf_counter() - t0:.0f} s); command `{cmd}`.",
        "- Read: coordinates of " + "; ".join(
            f"{s.label}: data {s.data_dir}, Gamma splits {s.geo_dir}, fam splits {s.fam_dir} ({', '.join(s.datasets)})"
            for s in scopes) + f"; slopes {args.e12_dir}/*/deploy.csv (2023 E12); self-check references "
        + ", ".join(str(s.ref_csv) for s in scopes) + ". No prediction or calibration was run.",
        ("- Deployments: every deployment of the Gamma splits (hold-out name 'cluster', from 1000), O = all sensors "
         "minus T; T and n_sensors equal in the fam splits (checked)."),
        ("- Standardiser: e12_deficit_index.deployment_z (e7_ours.Standardizer fitted on the configurations "
         "(log d1, log d5, n_r) of the Gamma pseudo-units, e7_common.pseudo_units). z-bar_loo: mean standardised "
         "leave-one-out unit of O; z-bar_geo: mean standardised Gamma unit (0 by construction); z-bar_fam: mean of the "
         "fam pseudo-units (e7_common.pseudo_units on the fam 'full' pool) standardised with the same mean and std."),
        ("- Slopes: e13_admin_predict.median_slopes of the 2023 E12 deploy.csv (five environmental networks, three "
         "schemes pooled), per network and base; the same b for every scope."),
        ("- Index: delta_v(P) = b . (z_v - z-bar_P) per target (e13_admin_predict.target_delta); per deployment "
         "mean, median, P90 (np.quantile, linear; e13_admin_predict.deploy_summary)."),
        (f"- CSV {args.out_csv}: one row per scope x dataset x deployment x base: n_tgt, n_loo, n_geo, n_fam "
         "(pseudo-units), b1..b3, zt1..3 (mean z of the targets), zl/zg/zf1..3 (z-bar of loo / geo / fam), "
         "<pool>_mean/_median/_p90."),
    ]
    write_report(args.out, header, checks, med, summ, paired)
    logger.info("wrote %s, %s", args.out, args.out_csv)
    if not ok:
        logger.error("self-check failed; see section 0 of %s", args.out)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
