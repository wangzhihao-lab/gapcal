"""E13-B pre-registration: predict the coverage of the administrative deployments from label-free geometry.

plan/E13_design.md sections 2, 7 and 9. Written before any result of the administrative deployments exists; reads
stored E12 outputs and geometry only (no experiment, no cloud machine).

Subcommand ``predict`` (default outputs evidence/E13_admin_predictions.{md,csv,sha256}):

* Geometry of every administrative deployment (splits/admin_20261111, hold-out name "cluster", deployments from
  1000; O = all sensors minus T) as in code/e12_deficit_index.py: e12_deficit_index.deployment_z with the stored
  Gamma ("full"), i.e. the Standardizer fitted on the configurations of the Gamma pseudo-units, z of every target
  and z-bar_LOO of the leave-one-out units.
* Slopes: the administrative deployments have not been run, so b = (b1, b2, b3)_<base> is the component-wise
  median of the slopes of runs/e12_ours/*/deploy.csv over every E12 deployment of the same network
  (cloud/make_jobs.E12_OURS_RANGES, schemes random, cluster, isolated pooled), per base krg / lr.
* Target index delta = b_med . (z_v - z-bar_LOO); per deployment mean, median, P90 (np.quantile, linear) and the
  share of targets with delta > DELTA_THRESH.
* Prediction rules, fitted on E12 only (deployment coverage = e11_dev.per_deploy_metrics on runs/e12_ours
  targets.csv):
  - loo_global_sc (= SCP-b) and loo_t_sc: least-squares line cov = a + s * x with x the deployment mean of delta
    computed with the same median-slope rule, per network and base over its E12 deployments (three schemes), and a
    second version fitted on the five environmental networks pooled. Prediction clipped to [0, 1].
  - gam_nt_global and t_gbm: the mean coverage of the network's E12 cluster deployments (a constant), per base.
  - 80% prediction interval: [pred + r_0.1, pred + r_0.9], r_p the np.quantile (linear interpolation) of the
    fitted residuals y - (a + s x) over the training deployments (constant rule: y - mean); clipped to [0, 1].

Subcommand ``compare`` (later, once runs exist): reads targets.csv under --runs (and scp_b of metrics.csv under
--cheap), deployment coverage by e11_dev.per_deploy_metrics, and writes per-deployment predicted vs actual,
Spearman rho, mean absolute error and the share inside the 80% interval.

Run (from the project root; one process, every thread pool limited to 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I code/e13_admin_predict.py predict
    (later: .venv/bin/python -I code/e13_admin_predict.py compare --runs runs/e13_admin/ours \
    --cheap runs/e13_admin/cheap)
"""

from __future__ import annotations

import argparse
import hashlib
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
import e12_deficit_opponents as edo
import e12_density as ed
import e12_splits as es
import uk_e7_report as er

__all__ = ["LineFit", "admin_geometry", "compare_table", "const_fit", "deploy_summary", "fit_line", "main",
           "median_slopes", "predict", "summarise_compare", "target_delta"]

logger = logging.getLogger(__name__)

ADMIN_DATASETS: tuple[str, ...] = ("aqi437", "aqs_pm25", "aurn_pm25")
ENV: tuple[str, ...] = edi.ENV_DATASETS
BASES: tuple[str, ...] = edi.BASES
VARIANTS: tuple[str, ...] = edi.VARIANTS
LINE_VARIANTS: tuple[str, ...] = edi.GAP_VARIANTS  # loo_global_sc, loo_t_sc
CONST_VARIANTS: tuple[str, ...] = ("gam_nt_global", "t_gbm")
CONST_SCHEME = "cluster"
ADMIN_SCHEME = "cluster"
ADMIN_BASE = 1000
DELTA_THRESH = 0.4
PI_LO, PI_HI = 0.1, 0.9
DKEY = edi.DKEY
CHEAP_METHOD = "scp_b"
CHEAP_AS = "loo_global_sc"


# ----------------------------------------------------------------------------- rules


@dataclass(frozen=True)
class LineFit:
    """A fitted prediction rule cov = intercept + slope * x with residual quantiles.

    Attributes:
        intercept: a.
        slope: s (0 for a constant rule).
        r2: Coefficient of determination on the training deployments (NaN for a constant rule).
        n: Training deployments.
        r_lo: PI_LO quantile of the residuals y - (a + s x).
        r_hi: PI_HI quantile of the residuals.
        x_min: Smallest training x (NaN for a constant rule).
        x_max: Largest training x.
    """

    intercept: float
    slope: float
    r2: float
    n: int
    r_lo: float
    r_hi: float
    x_min: float
    x_max: float


def fit_line(x: np.ndarray, y: np.ndarray) -> LineFit:
    """Least-squares line y = a + s x (e12_deficit_opponents.linfit) and its residual quantiles.

    Args:
        x: Training predictor values.
        y: Training outcomes (pairs with a non-finite value are dropped).

    Returns:
        LineFit; NaN fields below 3 pairs or without spread in x.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    s, a, r2, n = edo.linfit(x, y)
    ok = np.isfinite(x) & np.isfinite(y)
    if not np.isfinite(s):
        return LineFit(float("nan"), float("nan"), float("nan"), n, float("nan"), float("nan"), float("nan"),
                       float("nan"))
    res = y[ok] - (a + s * x[ok])
    return LineFit(a, s, r2, n, float(np.quantile(res, PI_LO)), float(np.quantile(res, PI_HI)),
                   float(x[ok].min()), float(x[ok].max()))


def const_fit(y: np.ndarray) -> LineFit:
    """Constant rule: prediction = mean of y, residuals y - mean."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return LineFit(float("nan"), 0.0, float("nan"), 0, float("nan"), float("nan"), float("nan"), float("nan"))
    m = float(y.mean())
    res = y - m
    return LineFit(m, 0.0, float("nan"), int(y.size), float(np.quantile(res, PI_LO)), float(np.quantile(res, PI_HI)),
                   float("nan"), float("nan"))


def apply_rule(fit: LineFit, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prediction and 80% interval of a rule at x, each clipped to [0, 1].

    Returns:
        (pred, lo, hi).
    """
    x = np.asarray(x, dtype=np.float64)
    raw = fit.intercept + fit.slope * x
    return (np.clip(raw, 0.0, 1.0), np.clip(raw + fit.r_lo, 0.0, 1.0), np.clip(raw + fit.r_hi, 0.0, 1.0))


# ----------------------------------------------------------------------------- index


def median_slopes(slopes: pd.DataFrame) -> pd.DataFrame:
    """Component-wise median slope per network and base over all its deployments of slopes.

    Args:
        slopes: deploy.csv rows (dataset, scheme, deploy, b1_krg..b3_lr).

    Returns:
        dataset, base, n_dep, b1, b2, b3.
    """
    rows = []
    for name, g in slopes.groupby("dataset", sort=False):
        for base in BASES:
            row: dict[str, Any] = {"dataset": name, "base": base, "n_dep": len(g)}
            for j in (1, 2, 3):
                row[f"b{j}"] = float(np.median(g[f"b{j}_{base}"].to_numpy(dtype=np.float64)))
            rows.append(row)
    return pd.DataFrame(rows)


def target_delta(geo: pd.DataFrame, gdep: pd.DataFrame, med: pd.DataFrame) -> pd.DataFrame:
    """Target index with the network median slopes: one row per target and base.

    Args:
        geo: Targets (DKEY, sensor, z1..z3).
        gdep: Deployments (DKEY, zl1..zl3).
        med: median_slopes output.

    Returns:
        DKEY, sensor, base, delta.
    """
    m = geo.merge(gdep[[*DKEY, "zl1", "zl2", "zl3"]], on=DKEY, how="left")
    z = m[["z1", "z2", "z3"]].to_numpy(dtype=np.float64)
    zl = m[["zl1", "zl2", "zl3"]].to_numpy(dtype=np.float64)
    frames = []
    for base in BASES:
        bm = m[["dataset"]].merge(med[med["base"] == base][["dataset", "b1", "b2", "b3"]], on="dataset", how="left")
        b = bm[["b1", "b2", "b3"]].to_numpy(dtype=np.float64)
        f = m[[*DKEY, "sensor"]].copy()
        f["base"] = base
        f["delta"] = ((z - zl) * b).sum(axis=1)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def deploy_summary(t: pd.DataFrame, col: str = "delta") -> pd.DataFrame:
    """Per deployment and base: mean, median, P90 of the target index and the share above DELTA_THRESH."""
    def agg(g: pd.Series) -> pd.Series:
        v = g.to_numpy(dtype=np.float64)
        return pd.Series({"n_tgt": v.size, "delta_mean": float(v.mean()), "delta_median": float(np.median(v)),
                          "delta_p90": float(np.quantile(v, 0.9)), "share_gt": float(np.mean(v > DELTA_THRESH))})
    out = t.groupby([*DKEY, "base"], sort=False)[col].apply(agg).unstack()
    out["n_tgt"] = out["n_tgt"].astype(int)
    return out.reset_index()


def admin_geometry(data_dir: Path, splits_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardised targets and pool means of every administrative deployment (geometry only).

    Returns:
        (targets: DKEY, sensor, log_d1, z1..z3; deployments: DKEY, n_gam, n_loo, zl1..zl3, zg1..zg3).

    Raises:
        RuntimeError: If a stored n_sensors differs from the dataset or a deployment is below ADMIN_BASE.
    """
    cfg = es.cfg_e11()
    t_rows: list[pd.DataFrame] = []
    d_rows: list[dict[str, Any]] = []
    for name in ADMIN_DATASETS:
        ds = e10.load_dataset(data_dir, name, cfg)
        recs = es.load_splits(splits_dir, [name])[(name, ADMIN_SCHEME)]
        n_all = ds.values.shape[1]
        t0 = time.perf_counter()
        for i in sorted(recs):
            rec = recs[i]
            if rec["n_sensors"] != n_all or i < ADMIN_BASE:
                raise RuntimeError(f"{name} #{i}: n_sensors {rec['n_sensors']} vs {n_all}, or below {ADMIN_BASE}")
            unobs = rec["T"].astype(int)
            obs = np.setdiff1d(np.arange(n_all), unobs, assume_unique=True)
            dz = edi.deployment_z(ds, obs, unobs, rec["full"], cfg)
            t_rows.append(pd.DataFrame({"dataset": name, "scheme": ADMIN_SCHEME, "deploy": i, "sensor": unobs,
                                        "log_d1": dz.phi_t[:, 0], "z1": dz.z_t[:, 0], "z2": dz.z_t[:, 1],
                                        "z3": dz.z_t[:, 2]}))
            row: dict[str, Any] = {"dataset": name, "scheme": ADMIN_SCHEME, "deploy": i, "n_gam": len(dz.phi_u),
                                   "n_loo": dz.n_loo}
            for j in range(3):
                row.update({f"zl{j + 1}": dz.zbar_loo[j], f"zg{j + 1}": dz.zbar_gam[j]})
            d_rows.append(row)
        logger.info("%s: %d administrative deployments in %.1f s", name, len(recs), time.perf_counter() - t0)
        del ds
    return pd.concat(t_rows, ignore_index=True), pd.DataFrame(d_rows)


# ----------------------------------------------------------------------------- E12 training data and rules


def e12_training(cache: Path, e12_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """E12 deployment table of the environmental networks: x (median-slope and own-slope) and coverage per variant.

    Returns:
        (train: DKEY, base, delta_mean (median slopes), delta_own (deploy.csv slopes), cov_<variant>;
         med: median_slopes; slopes: deploy.csv rows).
    """
    geo = pd.read_csv(cache / "geometry_targets.csv")
    gdep = pd.read_csv(cache / "geometry_deploy.csv")
    geo, gdep = geo[geo["dataset"].isin(ENV)], gdep[gdep["dataset"].isin(ENV)]
    slopes = edi.read_deploy(e12_dir, list(ENV))
    med = median_slopes(slopes)
    dep = deploy_summary(target_delta(geo, gdep, med))[[*DKEY, "base", "delta_mean"]]
    own = edi.add_indices(geo, gdep, slopes).groupby([*DKEY, "base"], sort=False)["delta_loo"].mean()
    dep = dep.merge(own.rename("delta_own").reset_index(), on=[*DKEY, "base"], how="left")
    res = ed.read_targets(e12_dir, list(ENV), list(e11.TARGET_COLUMNS), VARIANTS)
    pdm = e11.per_deploy_metrics(res)
    cov = pdm.set_index([*DKEY, "base", "variant"])["cov"].unstack("variant")
    cov.columns = [f"cov_{c}" for c in cov.columns]
    train = dep.merge(cov.reset_index(), on=[*DKEY, "base"], how="inner")
    return train, med, slopes


def fit_rules(train: pd.DataFrame) -> pd.DataFrame:
    """Every prediction rule: one row per variant x rule x network (or '5 env') x base, fields of LineFit.

    Rules: 'line' (x = median-slope delta_mean; per network and over the five environmental networks pooled),
    'line_own_b' (x = deploy.csv-slope delta, reference only, per network), 'const' (mean of the network's E12
    cluster deployments).
    """
    rows = []
    for base in BASES:
        tb = train[train["base"] == base]
        for v in LINE_VARIANTS:
            for name in [*ADMIN_DATASETS, "5 env"]:
                g = tb if name == "5 env" else tb[tb["dataset"] == name]
                y = g[f"cov_{v}"].to_numpy()
                rows.append({"variant": v, "rule": "line", "fit_on": name, "base": base,
                             **fit_line(g["delta_mean"].to_numpy(), y).__dict__})
                if name != "5 env":
                    rows.append({"variant": v, "rule": "line_own_b", "fit_on": name, "base": base,
                                 **fit_line(g["delta_own"].to_numpy(), y).__dict__})
        for v in CONST_VARIANTS:
            for name in ADMIN_DATASETS:
                g = tb[(tb["dataset"] == name) & (tb["scheme"] == CONST_SCHEME)]
                rows.append({"variant": v, "rule": "const", "fit_on": f"{name} {CONST_SCHEME}", "base": base,
                             **const_fit(g[f"cov_{v}"].to_numpy()).__dict__})
    return pd.DataFrame(rows)


def _rule(rules: pd.DataFrame, variant: str, rule: str, fit_on: str, base: str) -> LineFit:
    r = rules[(rules["variant"] == variant) & (rules["rule"] == rule) & (rules["fit_on"] == fit_on)
              & (rules["base"] == base)]
    if len(r) != 1:
        raise KeyError(f"rule {variant} {rule} {fit_on} {base}: {len(r)} rows")
    return LineFit(**{k: r.iloc[0][k] for k in LineFit.__dataclass_fields__})


def predict(adm: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Predicted coverage and 80% interval of every administrative deployment and base.

    Args:
        adm: deploy_summary of the administrative deployments (DKEY, base, delta_mean, ...).
        rules: fit_rules output.

    Returns:
        adm with pred_/lo_/hi_<variant> (network rules) and pred_pool_/lo_pool_/hi_pool_<variant> (line variants,
        five-network rule).
    """
    out = adm.copy()
    for col in [f"{p}_{v}" for v in VARIANTS for p in ("pred", "lo", "hi")] + \
               [f"{p}_pool_{v}" for v in LINE_VARIANTS for p in ("pred", "lo", "hi")]:
        out[col] = np.nan
    for (name, base), idx in out.groupby(["dataset", "base"], sort=False).groups.items():
        x = out.loc[idx, "delta_mean"].to_numpy(dtype=np.float64)
        for v in VARIANTS:
            fit = (_rule(rules, v, "line", name, base) if v in LINE_VARIANTS
                   else _rule(rules, v, "const", f"{name} {CONST_SCHEME}", base))
            p, lo, hi = apply_rule(fit, x)
            out.loc[idx, [f"pred_{v}", f"lo_{v}", f"hi_{v}"]] = np.column_stack([p, lo, hi])
        for v in LINE_VARIANTS:
            p, lo, hi = apply_rule(_rule(rules, v, "line", "5 env", base), x)
            out.loc[idx, [f"pred_pool_{v}", f"lo_pool_{v}", f"hi_pool_{v}"]] = np.column_stack([p, lo, hi])
    return out


# ----------------------------------------------------------------------------- compare


def prediction_long(pred: pd.DataFrame) -> pd.DataFrame:
    """Predictions CSV to long form: dataset, deploy, unit_type, unit_id, base, variant, version, pred, lo, hi."""
    keep = ["dataset", "deploy", "unit_type", "unit_id", "base"]
    parts = []
    for v in VARIANTS:
        parts.append(pred[keep].assign(variant=v, version="network", pred=pred[f"pred_{v}"], lo=pred[f"lo_{v}"],
                                       hi=pred[f"hi_{v}"]))
    for v in LINE_VARIANTS:
        parts.append(pred[keep].assign(variant=v, version="5 env", pred=pred[f"pred_pool_{v}"],
                                       lo=pred[f"lo_pool_{v}"], hi=pred[f"hi_pool_{v}"]))
    return pd.concat(parts, ignore_index=True)


def read_actual_ours(runs: Path) -> pd.DataFrame:
    """Deployment coverage of the four variants in every targets.csv under runs (administrative deployments only).

    Returns:
        dataset, deploy, base, variant, cov.
    """
    parts = []
    for p in sorted(runs.rglob("targets.csv")):
        t = pd.read_csv(p, usecols=list(e11.TARGET_COLUMNS))
        parts.append(t[t["dataset"].isin(ADMIN_DATASETS) & (t["scheme"] == ADMIN_SCHEME)
                       & (t["deploy"] >= ADMIN_BASE) & t["variant"].isin(VARIANTS)])
    if not parts:
        return pd.DataFrame(columns=["dataset", "deploy", "base", "variant", "cov"])
    t = pd.concat(parts, ignore_index=True).drop_duplicates([*edi.KEY, "base", "variant"])
    pdm = e11.per_deploy_metrics(t)
    return pdm[["dataset", "deploy", "base", "variant", "cov"]]


def read_actual_cheap(cheap: Path) -> pd.DataFrame:
    """Deployment coverage of scp_b (predictors krg, lr) in metrics.csv under cheap, labelled variant 'scp_b'."""
    dirs, _skipped = er.discover_run_dirs([cheap])
    parts = []
    for d in dirs:
        m = er._read_csv(d / "metrics.csv", er.METRIC_KEY, usecols=lambda c: c in [*er.METRIC_KEY, "cov"])
        if m.empty:
            continue
        parts.append(m[(m["method"] == CHEAP_METHOD) & m["predictor"].isin(list(BASES))
                       & m["dataset"].isin(ADMIN_DATASETS) & (m["deploy"] >= ADMIN_BASE)])
    if not parts:
        return pd.DataFrame(columns=["dataset", "deploy", "base", "variant", "cov"])
    m = er.merge_frames(parts, er.METRIC_KEY, "cheap metrics.csv")
    return pd.DataFrame({"dataset": m["dataset"], "deploy": m["deploy"].astype(np.int64), "base": m["predictor"],
                         "variant": CHEAP_METHOD, "cov": m["cov"]})


def compare_table(long_pred: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Per-deployment predicted vs actual (inner join); actual scp_b is matched to the loo_global_sc prediction.

    Returns:
        long_pred columns (variant = the actual's variant) + actual, err = pred - actual, inside (lo <= actual <= hi).
    """
    lp = long_pred
    if (actual["variant"] == CHEAP_METHOD).any():
        lp = pd.concat([lp, lp[lp["variant"] == CHEAP_AS].assign(variant=CHEAP_METHOD)], ignore_index=True)
    m = lp.merge(actual.rename(columns={"cov": "actual"}), on=["dataset", "deploy", "base", "variant"], how="inner")
    m["err"] = m["pred"] - m["actual"]
    m["inside"] = (m["actual"] >= m["lo"]) & (m["actual"] <= m["hi"])
    return m


def summarise_compare(tab: pd.DataFrame) -> pd.DataFrame:
    """Per dataset (and 'all') x base x variant x version: n, Spearman rho(pred, actual), MAE, share inside, means."""
    rows = []
    groups = [(n, tab[tab["dataset"] == n]) for n in ADMIN_DATASETS if (tab["dataset"] == n).any()]
    groups.append(("all", tab))
    for label, g in groups:
        for (base, v, ver), s in g.groupby(["base", "variant", "version"], sort=False):
            ok = s["pred"].notna() & s["actual"].notna()
            s = s[ok]
            rho, _p, n = edi.spearman(s["pred"].to_numpy(), s["actual"].to_numpy())
            rows.append({"set": label, "base": base, "variant": v, "version": ver, "n": n, "rho": rho,
                         "mae": float(s["err"].abs().mean()) if n else float("nan"),
                         "inside": float(s["inside"].mean()) if n else float("nan"),
                         "pred_mean": float(s["pred"].mean()) if n else float("nan"),
                         "actual_mean": float(s["actual"].mean()) if n else float("nan")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cmd(argv: list[str] | None) -> str:
    return " ".join(shlex.quote(a) for a in (sys.argv if argv is None else ["code/e13_admin_predict.py", *argv]))


def build_checks(adm_geo: pd.DataFrame, adm_dep: pd.DataFrame, units: pd.DataFrame, train: pd.DataFrame,
                 scp_b: pd.DataFrame) -> list[str]:
    """Report lines: target counts vs admin_units.csv, LOO units vs |O|, E12 deployments, scp_b vs loo_global_sc."""
    n_t = adm_geo.groupby(["dataset", "deploy"]).size().rename("n_geo").reset_index()
    m = units.merge(n_t, on=["dataset", "deploy"], how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    u2 = units.merge(adm_dep[["dataset", "deploy", "n_loo"]], on=["dataset", "deploy"], how="inner")
    lines = [
        (f"- Administrative deployments: geometry {len(n_t)}, admin_units.csv {len(units)}, matched {len(both)}; "
         f"n_targets differs in {int((both['n_targets'] != both['n_geo']).sum())}; leave-one-out units != "
         f"n_observed in {int((u2['n_loo'] != u2['n_observed']).sum())}."),
        "- E12 training deployments (per base): " + ", ".join(
            f"{n} {int(((train['dataset'] == n) & (train['base'] == BASES[0])).sum())}" for n in ENV) + ".",
    ]
    if not scp_b.empty:
        j = scp_b.merge(train[[*DKEY, "base", f"cov_{CHEAP_AS}"]], on=[*DKEY, "base"], how="inner")
        d = (j["cov"] - j[f"cov_{CHEAP_AS}"]).abs()
        lines.append(f"- E12 runs/e12_cheap scp_b vs runs/e12_ours {CHEAP_AS} deployment coverage (krg, lr): matched "
                     f"{len(j)}, max |diff| {d.max():.2e}, mean |diff| {d.mean():.2e}.")
    return lines


def _fmt_rules(rules: pd.DataFrame) -> str:
    f = {"intercept": ".4f", "slope": "+.4f", "r2": ".3f", "r_lo": "+.4f", "r_hi": "+.4f", "x_min": "+.3f",
         "x_max": "+.3f"}
    return ed._md(rules, f)


def summary_lines(pred: pd.DataFrame, name: str) -> list[str]:
    """Per-dataset section: threshold counts per base and version; lowest and highest five units (KRG network rule)."""
    p = pred[pred["dataset"] == name]
    s = [f"### {name}", ""]
    rows = []
    for base in BASES:
        b = p[p["base"] == base]
        for ver, pre in (("network", "pred_"), ("5 env", "pred_pool_")):
            g, t = b[f"{pre}loo_global_sc"], b[f"{pre}loo_t_sc"]
            rows.append({"base": base, "rule": ver, "n_dep": len(b), "scp_b_lt85": int((g < 0.85).sum()),
                         "scp_b_lt80": int((g < 0.80).sum()), "loo_t_sc_lt87": int((t < 0.87).sum()),
                         "mean_scp_b": float(g.mean()), "mean_loo_t_sc": float(t.mean()),
                         "mean_gam_nt_global": float(b["pred_gam_nt_global"].mean()),
                         "mean_t_gbm": float(b["pred_t_gbm"].mean())})
    s += [ed._md(pd.DataFrame(rows), {c: "pct" for c in rows[0] if c.startswith("mean_")}), ""]
    k = p[p["base"] == BASES[0]].set_index("deploy")
    lr = p[p["base"] == BASES[1]].set_index("deploy")
    t = pd.DataFrame({"deploy": k.index, "unit_type": k["unit_type"], "unit_id": k["unit_id"],
                      "n_targets": k["n_targets"], "delta_mean_krg": k["delta_mean"],
                      "share_gt_krg": k["share_gt"], "scp_b_krg": k["pred_loo_global_sc"],
                      "scp_b_lo_krg": k["lo_loo_global_sc"], "scp_b_hi_krg": k["hi_loo_global_sc"],
                      "loo_t_sc_krg": k["pred_loo_t_sc"], "scp_b_lr": lr.loc[k.index, "pred_loo_global_sc"],
                      "loo_t_sc_lr": lr.loc[k.index, "pred_loo_t_sc"]}).reset_index(drop=True)
    t = t.sort_values(["scp_b_krg", "deploy"])
    fmt = {"delta_mean_krg": "+.3f", "share_gt_krg": "pct",
           **{c: "pct" for c in t.columns if c.startswith(("scp_b", "loo_t"))}}
    s += ["Lowest 5 (predicted SCP-b, KRG, network rule):", "", ed._md(t.head(5), fmt), "",
          "Highest 5:", "", ed._md(t.tail(5).iloc[::-1], fmt), ""]
    return s


def delta_lines(pred: pd.DataFrame, rules: pd.DataFrame) -> list[str]:
    """Distribution of the deployment mean index per dataset and base, and how many lie outside the E12 x range."""
    rows = []
    for name in ADMIN_DATASETS:
        for base in BASES:
            p = pred[(pred["dataset"] == name) & (pred["base"] == base)]
            fit = _rule(rules, "loo_global_sc", "line", name, base)
            x = p["delta_mean"]
            rows.append({"dataset": name, "base": base, "n_dep": len(p), "min": x.min(), "median": x.median(),
                         "max": x.max(), "mean_p90": p["delta_p90"].mean(), "mean_share_gt": p["share_gt"].mean(),
                         "e12_x_min": fit.x_min, "e12_x_max": fit.x_max,
                         "n_below_e12": int((x < fit.x_min).sum()), "n_above_e12": int((x > fit.x_max).sum())})
    f = {c: "+.3f" for c in ("min", "median", "max", "mean_p90", "e12_x_min", "e12_x_max")}
    return [ed._md(pd.DataFrame(rows), {**f, "mean_share_gt": "pct"}), ""]


def write_predict_report(out: Path, header: list[str], checks: list[str], med: pd.DataFrame, rules: pd.DataFrame,
                         pred: pd.DataFrame) -> None:
    """Write the markdown pre-registration report (tables only)."""
    s = ["# E13-B administrative gaps: coverage predicted before any result", "", *header, "",
         "## 0. Checks", "", *checks, "",
         "## 1. Median slopes b_med (E12 deployments of the network, three schemes pooled)", "",
         ed._md(med[med["dataset"].isin(ADMIN_DATASETS)], {"b1": "+.5f", "b2": "+.5f", "b3": "+.5f"}), "",
         "## 2. Prediction rules (fitted on E12 only; coverage as a fraction)", "", _fmt_rules(rules), "",
         ("rule line: cov = intercept + slope * x, x = deployment mean of b_med . (z_v - z-bar_LOO); fit_on a network "
          "(three schemes) or the five environmental networks pooled. line_own_b: the same with the deploy.csv slopes "
          "of every E12 deployment (reference, not used to predict). const: intercept = mean coverage of the "
          f"network's E12 {CONST_SCHEME} deployments. r_lo, r_hi: np.quantile (linear) at {PI_LO}, {PI_HI} of the "
          "training residuals; 80% interval [pred + r_lo, pred + r_hi]; prediction and bounds clipped to [0, 1]. "
          "x_min, x_max: training range of x."), "",
         "## 3. Index of the administrative deployments", "", *delta_lines(pred, rules),
         (f"min/median/max over deployments of delta_mean; mean_p90 mean of the deployment P90; mean_share_gt mean "
          f"share (%) of targets with delta > {DELTA_THRESH}; n_below/above_e12: deployments outside the E12 x range "
          "of the network rule (loo_global_sc)."), "",
         "## 4. Predicted coverage per dataset", "",
         ("Counts: deployments with predicted SCP-b (loo_global_sc) below 85% / 80% and loo_t_sc below 87%; means of "
          "the predicted coverage (%). Unit tables: coverage in %."), ""]
    for name in ADMIN_DATASETS:
        s += summary_lines(pred, name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(s), encoding="utf-8")


# ----------------------------------------------------------------------------- main


def run_predict(args: argparse.Namespace, argv: list[str] | None) -> int:
    """predict subcommand."""
    t0 = time.perf_counter()
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for p in (args.out, args.out_csv, args.sha_file):
        if p.exists() and not args.overwrite:
            raise FileExistsError(f"{p} exists; refusing to overwrite a pre-registration (use --overwrite)")
    with threadpool_limits(limits=1):
        adm_geo, adm_dep = admin_geometry(args.data_dir, args.splits_dir)
        sec_geo = time.perf_counter() - t0
        train, med, _slopes = e12_training(args.cache, args.e12_dir)
        rules = fit_rules(train)
        adm = deploy_summary(target_delta(adm_geo, adm_dep, med))
        units = pd.read_csv(args.splits_dir / "admin_units.csv", dtype={"unit_id": str})
        adm = adm.merge(units[["dataset", "deploy", "unit_type", "unit_id", "n_targets"]], on=["dataset", "deploy"],
                        how="left")
        pred = predict(adm, rules)
        scp_b = edo.read_opponents([args.e12_cheap], "cheap", [CHEAP_METHOD]) if args.e12_cheap.exists() \
            else pd.DataFrame()
        if not scp_b.empty:
            scp_b = scp_b[scp_b["predictor"].isin(list(BASES)) & (scp_b["score"] == "abs")]
        checks = build_checks(adm_geo, adm_dep, units, train, scp_b)
    cols = ["dataset", "deploy", "unit_type", "unit_id", "n_targets", "base", "delta_mean", "delta_median",
            "delta_p90", "share_gt"]
    cols += [f"{p}_{v}" for v in VARIANTS for p in ("pred", "lo", "hi")]
    cols += [f"{p}_pool_{v}" for v in LINE_VARIANTS for p in ("pred", "lo", "hi")]
    pred = pred[cols].rename(columns={"share_gt": f"share_delta_gt_{DELTA_THRESH}"})
    pred.to_csv(args.out_csv, index=False, float_format="%.6f")
    pred_r = pred.rename(columns={f"share_delta_gt_{DELTA_THRESH}": "share_gt"})
    sec = time.perf_counter() - t0
    header = [
        f"- Generated: {started} (wall {sec:.0f} s; administrative geometry {sec_geo:.0f} s).",
        f"- Command: `{_cmd(argv)}`",
        ("- **This file was written before any result of the administrative deployments existed** "
         "(runs/e13_admin did not exist and was not read). Not read either: the cloud dry-run outputs in "
         "runs/_e13_dryrun_20261111_225529 (administrative deployments aqi437 #1000, aurn_pm25 #1000-1001 of a "
         "dry run); this script reads no file under runs/ other than --cache, --e12-dir and --e12-cheap."),
        (f"- Read: administrative splits {args.splits_dir} (Gamma 'full', T; admin_units.csv), data {args.data_dir} "
         f"(coordinates only), E12 geometry cache {args.cache} (geometry_targets.csv, geometry_deploy.csv), "
         f"{args.e12_dir}/*/deploy.csv (b1..b3 per base), {args.e12_dir}/*/targets.csv (variants "
         f"{', '.join(VARIANTS)}; deployment coverage e11_dev.per_deploy_metrics), {args.e12_cheap} metrics.csv "
         f"(scp_b, check only). E12 deployments: cloud/make_jobs.E12_OURS_RANGES, schemes random, cluster, isolated, "
         f"networks {', '.join(ENV)}."),
        ("- Geometry: e12_deficit_index.deployment_z (Standardizer on the Gamma pseudo-unit configurations (log d1, "
         "log d5, n_r); z of the targets; z-bar_LOO mean z of the leave-one-out units of O); O = all sensors minus T."),
        (f"- Index: delta = b_med . (z_v - z-bar_LOO), b_med the component-wise median over the network's E12 "
         f"deployments per base. Per deployment: mean, median, P90 (np.quantile, linear), share > {DELTA_THRESH}."),
        f"- Outputs: {args.out_csv} (one row per deployment x base), {args.sha_file}.",
    ]
    write_predict_report(args.out, header, checks, med, rules, pred_r)
    lines = [f"{_sha256(p)}  {p}" for p in (args.out, args.out_csv)]
    args.sha_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("wrote %s, %s, %s in %.1f s", args.out, args.out_csv, args.sha_file, sec)
    return 0


def run_compare(args: argparse.Namespace, argv: list[str] | None) -> int:
    """compare subcommand: predicted vs actual coverage of the administrative deployments."""
    pred = pd.read_csv(args.pred_csv, dtype={"unit_id": str})
    actual = read_actual_ours(args.runs)
    if args.cheap is not None:
        actual = pd.concat([actual, read_actual_cheap(args.cheap)], ignore_index=True)
    if actual.empty:
        logger.error("no administrative deployment found under %s", args.runs)
        return 2
    tab = compare_table(prediction_long(pred), actual)
    summ = summarise_compare(tab)
    pct = {c: "pct" for c in ("pred", "lo", "hi", "actual", "inside", "pred_mean", "actual_mean")}
    s = ["# E13-B administrative gaps: predicted vs actual coverage", "",
         f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}; command `{_cmd(argv)}`.",
         f"- Predictions: {args.pred_csv} (sha256 {_sha256(args.pred_csv)}); actual: {args.runs}"
         + (f", {args.cheap} ({CHEAP_METHOD} vs the {CHEAP_AS} prediction)" if args.cheap else "") + ".",
         ("- rho: Spearman(pred, actual) over deployments; mae: mean absolute pred - actual (fraction); inside: "
          "share of deployments with lo <= actual <= hi (%)."), "",
         "## Summary", "", ed._md(summ, {"rho": "+.3f", "mae": ".4f", **pct}), "",
         "## Per deployment", "",
         ed._md(tab.sort_values(["dataset", "variant", "version", "base", "deploy"]),
                {"err": "+.4f", **pct}), ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(s), encoding="utf-8")
    tab.to_csv(args.out_csv, index=False, float_format="%.6f")
    logger.info("wrote %s, %s", args.out, args.out_csv)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0 on success, 2 when compare finds no administrative deployment.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="pre-register the predictions")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--splits-dir", type=Path, default=Path("splits/admin_20261111"))
    p.add_argument("--cache", type=Path, default=Path("runs/_e12_deficit_20261111_224951"))
    p.add_argument("--e12-dir", type=Path, default=Path("runs/e12_ours"))
    p.add_argument("--e12-cheap", type=Path, default=Path("runs/e12_cheap"))
    p.add_argument("--out", type=Path, default=Path("evidence/E13_admin_predictions.md"))
    p.add_argument("--out-csv", type=Path, default=Path("evidence/E13_admin_predictions.csv"))
    p.add_argument("--sha-file", type=Path, default=Path("evidence/E13_admin_predictions.sha256"))
    p.add_argument("--overwrite", action="store_true")
    c = sub.add_parser("compare", help="predicted vs actual, once the administrative runs exist")
    c.add_argument("--runs", type=Path, required=True)
    c.add_argument("--cheap", type=Path, default=None)
    c.add_argument("--pred-csv", type=Path, default=Path("evidence/E13_admin_predictions.csv"))
    c.add_argument("--out", type=Path, default=Path("evidence/E13_admin_compare.md"))
    c.add_argument("--out-csv", type=Path, default=Path("evidence/E13_admin_compare.csv"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return run_predict(args, argv) if args.cmd == "predict" else run_compare(args, argv)


if __name__ == "__main__":
    sys.exit(main())
