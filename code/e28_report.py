"""E28 report: the two numbers of contribution 1 with the radius R halved and doubled (plan/E28_E30_design.md 1).

Reads the outputs of code/e28_rsens.py (--runs) and stored results that do not depend on R; computes every number
here; writes evidence/E28_rsens.md, .csv and .sha256 (--out). No interpretation beyond naming the branch of the
pre-written reading (design 1, items 1-3) the numbers fall in, with the rule quoted.

* Gate (design 1, "reproduction gate"): b refitted at R0 against the frozen b of runs/e12_ours/*/deploy.csv, per deployment
  and base, relative difference <= --gate-rtol (design value 1e-9). When it fails, the report gives the numbers and
  states that the variants are not read.
* (i) For every factor f: per Class I row (CLASS_I: the rows behind "0.86 to 0.91", paper/sections/01_intro.tex
  source note of contribution 1: the Class I rows with the kriging predictor and LSCP-QR with the linear predictor),
  Spearman over the 15 environmental cells between the cell mean density deficit and the coverage loss 90 - cell
  mean coverage (e12_deficit_opponents.cell_table / cell_stats, rho_cell_env), both over the subsample deployments
  only. Deployment deficit: mean over its targets of b(f) . (z_v(f) - z-bar_LOO(f)) with the deployment's own b(f)
  (delta_mean of the d_ files; e12_deficit_opponents.deploy_delta). Coverage: deployment pooled coverage of
  runs/e12_cheap, runs/e12_heavy metrics.csv (e12_deficit_opponents.read_opponents), independent of R.
* (ii) For every factor f, the rule of code/e17_conf_predict.py (e13_admin_predict functions) on the subsample:
  b_med(f) = component-wise median of b(f) over the AQS subsample deployments (three hold-outs pooled), training
  x = deployment mean of b_med(f) . (z_v(f) - z-bar_LOO(f)), y = coverage of loo_global_sc (Split CP; runs/e12_ours
  targets.csv, e11_dev.per_deploy_metrics), least-squares line (fit_line), prediction clipped to [0, 1] for every
  held-out state of AQS 2024 and 2022 (geometry of e28_rsens admin_<year>.csv); Spearman with the realized coverage
  of loo_global_sc in runs/e17_conf/y<year>/ours read as paper/figures/fig_rq2.py reads it
  (e17_conf_report.load_year, rows_of).
* Reference checks: the code path of (i) on all E12 deployments with the frozen b and the stored geometry cache
  (runs/_e12_deficit_20261111_224951, geometry input only) against evidence/E12_deficit_opponents_cells.csv; the
  code path of (ii) with the frozen inputs (all 60 AQS deployments) against evidence/E17_conf_predictions_y<year>.csv
  and the P8 rows of evidence/E17_conf_report.csv; the f = 1 geometry of the subsample against the cache.

Run (from the project root; one process; a few minutes):
    .venv/bin/python -I code/e28_report.py --runs runs/e28_rsens --out evidence/E28_rsens.md

"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shlex
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
for _p in (_CODE_DIR, _ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_dev as e11
import e12_deficit_index as edi
import e12_deficit_opponents as edo
import e12_density as ed
import e13_admin_predict as eap
import e17_conf_report as ecr
import e28_rsens as er28

__all__ = ["CLASS_I", "class_i_rho", "main", "predict_states", "read_runs", "realized"]

logger = logging.getLogger(__name__)

# (method, score, predictor = base): the Class I rows of contribution 1 (krg rows 0.857-0.911, LSCP-QR lr 0.871).
CLASS_I: tuple[tuple[str, str, str], ...] = (
    ("scp_a", "abs", "krg"), ("scp_a", "norm", "krg"), ("scp_b", "abs", "krg"), ("scp_c", "abs", "krg"),
    ("geocp_alg1", "abs", "krg"), ("clustercp", "abs", "krg"), ("clustercp", "norm", "krg"), ("lscp_jx", "abs", "lr"),
)
CHEAP_METHODS: tuple[str, ...] = ("scp_a", "scp_b", "scp_c", "geocp_alg1", "clustercp")
HEAVY_METHODS: tuple[str, ...] = ("lscp_jx",)
FULL_RANGE = (0.857, 0.911)  # rounded full-set values of the paper (evidence/E12_deficit_opponents.md section 1)
P8_REF = {("2024", "krg"): 0.76404563675609, ("2022", "krg"): 0.7317883477838102,
          ("2024", "lr"): 0.792291088498304, ("2022", "lr"): 0.7465359371201685}
DKEY = ["dataset", "scheme", "deploy"]
OKEY = edo.OKEY
AQS = "aqs_pm25"
SCP_B = "loo_global_sc"
READ_TOL = 0.05   # design 1 items 1 and 2
P8_MIN = 0.6      # design 1 item 2 (E8 pre-registered threshold)
PRED_TOL = 5e-7 * (1 + 1e-6)  # half a unit of the sixth decimal (the prediction CSVs carry six decimals)
YEARS: tuple[str, ...] = er28.ADMIN_YEARS


# ----------------------------------------------------------------------------- reading


def read_runs(runs: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Outputs of e28_rsens run.

    Returns:
        (deployment rows of the d_ files, target rows of the t_ files, admin targets per year, admin deployments per
        year).

    Raises:
        FileNotFoundError: If the directory holds no d_ file.
    """
    dfiles = sorted(runs.glob("d_*.csv"))
    if not dfiles:
        raise FileNotFoundError(f"no d_*.csv in {runs}")
    dep = pd.concat([pd.read_csv(p) for p in dfiles], ignore_index=True)
    tgt = pd.concat([pd.read_csv(p) for p in sorted(runs.glob("t_*.csv"))], ignore_index=True)
    adm_t = {y: pd.read_csv(runs / f"admin_{y}.csv") for y in YEARS if (runs / f"admin_{y}.csv").exists()}
    adm_d = {y: pd.read_csv(runs / f"admin_{y}_deploy.csv") for y in YEARS
             if (runs / f"admin_{y}_deploy.csv").exists()}
    return dep, tgt, adm_t, adm_d


def read_class_i_cov(cheap: Path, heavy: Path) -> pd.DataFrame:
    """Deployment coverage of the CLASS_I rows (read_opponents layout: OKEY + DKEY + cov, inf)."""
    parts = [edo.read_opponents([cheap], "cheap", CHEAP_METHODS), edo.read_opponents([heavy], "heavy", HEAVY_METHODS)]
    m = pd.concat(parts, ignore_index=True)
    keep = pd.Series(False, index=m.index)
    for method, score, pred in CLASS_I:
        keep |= (m["method"] == method) & (m["score"] == score) & (m["predictor"] == pred) & (m["base"] == pred)
    return m[keep].reset_index(drop=True)


def realized(frozen: dict[str, Any], runs_e17: Path, year: str, base: str) -> pd.DataFrame:
    """Realized coverage of Split CP (loo_global_sc, group ours) per held-out state, as paper/figures/fig_rq2.py.

    Returns:
        deploy, cov.
    """
    m = ecr.MStar(**{k: frozen["mstar"][k] for k in ("pool", "variant", "synth_variant", "synth_source")})
    fy = {y["year"]: y for y in frozen["years"]}
    yd = ecr.load_year(fy[year], ["ours"], m, runs_e17, {})
    return ecr.rows_of(yd.frame, "admin", base, "ours", SCP_B)[["deploy", "cov"]].reset_index(drop=True)


# ----------------------------------------------------------------------------- (i)


def class_i_rho(cov: pd.DataFrame, delta: pd.DataFrame, keys: set[tuple[str, str, int]] | None
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """rho_cell_env of every CLASS_I row (e12_deficit_opponents.cell_table and cell_stats).

    Args:
        cov: read_class_i_cov output.
        delta: DKEY + base + delta (deployment mean deficit).
        keys: Deployments to keep (None: all).

    Returns:
        (OKEY + rho_cell_env, n_cell_env, slope_pp, cov_env and n_dep (deployments in the 15 cells); the cells).
    """
    m = edo.attach_delta(cov, delta)
    if keys is not None:
        k = list(zip(m["dataset"], m["scheme"], m["deploy"].astype(int), strict=True))
        m = m[[x in keys for x in k]]
    m = m[m["dataset"].isin(list(er28.ENV))]
    cells = edo.cell_table(m)
    st = edo.cell_stats(cells)
    n_dep = m.groupby(OKEY, sort=False).size().rename("n_dep").reset_index()
    return st.merge(n_dep, on=OKEY, how="left"), cells


def _row_label(method: str, score: str, pred: str) -> str:
    return f"{method} / {score} / {pred}"


# ----------------------------------------------------------------------------- (ii)


def predict_states(slopes: pd.DataFrame, geo: pd.DataFrame, gdep: pd.DataFrame, cov_train: pd.DataFrame,
                   adm_geo: pd.DataFrame, adm_dep: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The rule of e17_conf_predict.py (network line, AQS) on given training deployments.

    Args:
        slopes: DKEY + b1_krg .. b3_lr of the training deployments.
        geo: Training targets (DKEY, sensor, z1..z3).
        gdep: Training deployments (DKEY, zl1..zl3).
        cov_train: DKEY + base + cov (loo_global_sc) of the training deployments.
        adm_geo: Held-out state targets (DKEY, sensor, z1..z3).
        adm_dep: Held-out state deployments (DKEY, zl1..zl3).

    Returns:
        (predictions: deploy, base, delta_mean, pred; median slopes; line per base: base, intercept, slope, n, r2).
    """
    med = eap.median_slopes(slopes)
    train = eap.deploy_summary(eap.target_delta(geo, gdep, med))[[*DKEY, "base", "delta_mean"]]
    train = train.merge(cov_train, on=[*DKEY, "base"], how="inner")
    adm = eap.deploy_summary(eap.target_delta(adm_geo, adm_dep, med))[[*DKEY, "base", "delta_mean"]]
    preds, lines = [], []
    for base in eap.BASES:
        tb = train[train["base"] == base]
        fit = eap.fit_line(tb["delta_mean"].to_numpy(), tb["cov"].to_numpy())
        lines.append({"base": base, "intercept": fit.intercept, "slope": fit.slope, "n": fit.n, "r2": fit.r2})
        ab = adm[adm["base"] == base].copy()
        ab["pred"] = eap.apply_rule(fit, ab["delta_mean"].to_numpy())[0]
        preds.append(ab[["deploy", "base", "delta_mean", "pred"]])
    return pd.concat(preds, ignore_index=True), med, pd.DataFrame(lines)


def rho_states(pred: pd.DataFrame, real: pd.DataFrame) -> tuple[float, int, float, float]:
    """Spearman of predicted and realized coverage over the states with both finite: (rho, n, mean pred, mean cov)."""
    j = pred[["deploy", "pred"]].merge(real, on="deploy", how="inner")
    j = j[np.isfinite(j["pred"].to_numpy(dtype=float)) & np.isfinite(j["cov"].to_numpy(dtype=float))]
    rho, _p, n = edi.spearman(j["pred"].to_numpy(), j["cov"].to_numpy())
    return rho, n, float(j["pred"].mean()), float(j["cov"].mean())


def _slopes_wide(dep: pd.DataFrame, factor: float) -> pd.DataFrame:
    """DKEY + b1_krg .. b3_lr of the d_ rows at one factor."""
    d = dep[dep["factor"] == factor]
    w = d.pivot_table(index=DKEY, columns="base", values=["b1", "b2", "b3"], sort=False)
    w.columns = [f"{c}_{b}" for c, b in w.columns]
    return w.reset_index()


def scp_cov(e12_dir: Path, keys: set[tuple[str, str, int]] | None) -> pd.DataFrame:
    """Deployment coverage of loo_global_sc on AQS (runs/e12_ours, e11_dev.per_deploy_metrics): DKEY + base + cov."""
    res = ed.read_targets(e12_dir, [AQS], list(e11.TARGET_COLUMNS), (SCP_B,))
    pdm = e11.per_deploy_metrics(res)
    out = pdm[[*DKEY, "base", "cov"]].copy()
    out["deploy"] = out["deploy"].astype(int)
    if keys is not None:
        out = out[[(a, b, int(c)) in keys for a, b, c in zip(out["dataset"], out["scheme"], out["deploy"],
                                                            strict=True)]]
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------- report pieces


class Out:
    """Markdown lines and long csv rows of the report."""

    def __init__(self) -> None:
        self.md: list[str] = []
        self.rows: list[dict[str, Any]] = []

    def add(self, section: str, factor: float | str, item: str, base: str, metric: str, value: Any) -> None:
        """One csv row."""
        self.rows.append({"section": section, "factor": factor, "item": item, "base": base, "metric": metric,
                          "value": value})


def _f(x: float, d: int = 3) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _e(x: float) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.2e}"


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def gate_section(o: Out, dep: pd.DataFrame, rtol: float) -> bool:
    """Gate table (b at R0 against the frozen b, per base); returns whether every row passes."""
    g = dep[dep["factor"] == 1.0].copy()
    for j in (1, 2, 3):
        if f"rel{j}" not in g:
            g[f"rel{j}"] = np.nan
    g["max_rel"] = g[["rel1", "rel2", "rel3"]].max(axis=1, skipna=False)
    ok_all = bool(len(g)) and bool((g["max_rel"] <= rtol).all())
    o.md += ["## 1. Reproduction gate: b refitted at R0 against the frozen b (runs/e12_ours/*/deploy.csv)", "",
             f"Criterion (design section 1): for every subsample deployment, every predictor and every component of b, relative difference ≤ {rtol:g}.", ""]
    rows = []
    for base, gb in g.groupby("base", sort=False):
        n_bad = int((~(gb["max_rel"] <= rtol)).sum())
        rows.append([base, len(gb), _e(float(gb["max_rel"].median())), _e(float(gb["max_rel"].max())), n_bad,
                     "pass" if n_bad == 0 else "fail"])
        o.add("gate", 1.0, "all", str(base), "n_deploy", len(gb))
        o.add("gate", 1.0, "all", str(base), "max_rel", float(gb["max_rel"].max()))
        o.add("gate", 1.0, "all", str(base), "n_above_rtol", n_bad)
    o.md += _table(["predictor", "deployments", "median relative difference", "largest relative difference", f"deployments above {rtol:g}", "result"], rows)
    worst = g.sort_values("max_rel", ascending=False).head(6)
    o.md += ["The 6 rows with the largest relative difference (b refitted at R0, and frozen; the covariance parameters of KRG were refitted here):", ""]
    o.md += _table(["deployment", "predictor", "b1", "b1 frozen", "b2", "b2 frozen", "b3", "b3 frozen", "largest relative difference"],
                   [[f"{r.dataset} {r.scheme} #{r.deploy}", r.base, f"{r.b1:.10g}", f"{r.b1_frozen:.10g}",
                     f"{r.b2:.10g}", f"{r.b2_frozen:.10g}", f"{r.b3:.10g}", f"{r.b3_frozen:.10g}", _e(r.max_rel)]
                    for r in worst.itertuples()])
    o.md += [f"Reproduction gate: **{'pass' if ok_all else 'fail'}**.", ""]
    o.add("gate", 1.0, "all", "all", "pass", ok_all)
    return ok_all


def reference_i(o: Out, cov: pd.DataFrame, cache: Path, e12_dir: Path, ref_cells: Path
                ) -> tuple[pd.DataFrame, bool]:
    """(i) on all E12 deployments with the frozen b and the cache, checked against the stored cell table.

    Returns:
        (cell_stats of the CLASS_I rows, whether the check passed).
    """
    delta = edo.deploy_delta(cache, e12_dir)
    st, cells = class_i_rho(cov, delta, None)
    ref = pd.read_csv(ref_cells)
    j = cells.merge(ref[[*OKEY, "dataset", "scheme", "delta", "cov"]], on=[*OKEY, "dataset", "scheme"],
                    suffixes=("", "_ref"), how="left")
    d_delta = float(np.nanmax(np.abs(j["delta"] - j["delta_ref"])))
    d_cov = float(np.nanmax(np.abs(j["cov"] - j["cov_ref"])))
    lo, hi = float(st["rho_cell_env"].min()), float(st["rho_cell_env"].max())
    ok = (round(lo, 3), round(hi, 3)) == FULL_RANGE and int(j["delta_ref"].isna().sum()) == 0
    o.md += ["### 2.1 The code path of (i) recomputed with all frozen inputs", "",
             (f"- All E12 deployments, the frozen b, the geometry cache {cache} (geometry input only): {len(st)} Class I rows, "
             f"rank correlations over the 15 cells {_f(lo)} to {_f(hi)} (source in the paper: {FULL_RANGE[0]} to {FULL_RANGE[1]})."),
             (f"- Cell by cell against {ref_cells.name}: {len(j)} cells, {int(j['delta_ref'].isna().sum())} missing; "
             f"largest difference of the cell mean deficit {_e(d_delta)}, of the cell mean coverage {_e(d_cov)}. Result: {'consistent' if ok else 'inconsistent'}."), ""]
    o.add("check", 1.0, "i_full", "all", "rho_min", lo)
    o.add("check", 1.0, "i_full", "all", "rho_max", hi)
    o.add("check", 1.0, "i_full", "all", "max_abs_diff_cell_delta", d_delta)
    o.add("check", 1.0, "i_full", "all", "max_abs_diff_cell_cov", d_cov)
    o.add("check", 1.0, "i_full", "all", "pass", ok)
    return st, ok


def reference_ii(o: Out, frozen: dict[str, Any], runs_e17: Path, cache: Path, e12_dir: Path,
                 adm_t: dict[str, pd.DataFrame], adm_d: dict[str, pd.DataFrame],
                 real: dict[tuple[str, str], pd.DataFrame]) -> bool:
    """(ii) with the frozen predictions (P8 rho) and the code path with the frozen inputs (prediction CSVs)."""
    ok = True
    rows = []
    geo = pd.read_csv(cache / "geometry_targets.csv")
    gdep = pd.read_csv(cache / "geometry_deploy.csv")
    geo, gdep = geo[geo["dataset"] == AQS], gdep[gdep["dataset"] == AQS]
    slopes = edi.read_deploy(e12_dir, [AQS])
    cov_train = scp_cov(e12_dir, None)
    fy = {y["year"]: y for y in frozen["years"]}
    for year in YEARS:
        fp = pd.read_csv(_ROOT / fy[year]["predictions"], dtype={"unit_id": str})
        mine = None
        ok &= year in adm_t
        if year in adm_t:
            at = adm_t[year][adm_t[year]["factor"] == 1.0]
            ad = adm_d[year][adm_d[year]["factor"] == 1.0]
            mine, _med, _lines = predict_states(slopes, geo, gdep, cov_train, at, ad)
        for base in eap.BASES:
            f = fp[fp["base"] == base][["deploy", "delta_mean", f"pred_{SCP_B}"]].rename(columns={f"pred_{SCP_B}": "pred"})
            rho, n, _mp, _mc = rho_states(f, real[(year, base)])
            d_rho = abs(rho - P8_REF[(year, base)])
            d_pred = d_dm = float("nan")
            if mine is not None:
                jj = f.merge(mine[mine["base"] == base], on="deploy", suffixes=("_ref", ""), how="outer")
                d_pred = float(np.nanmax(np.abs(jj["pred"] - jj["pred_ref"])))
                d_dm = float(np.nanmax(np.abs(jj["delta_mean"] - jj["delta_mean_ref"])))
                ok &= bool(jj[["pred", "pred_ref"]].notna().all().all()) and d_pred <= PRED_TOL and d_dm <= PRED_TOL
            ok &= d_rho <= 1e-12
            rows.append([year, base, n, _f(rho, 4), _e(d_rho), _e(d_pred), _e(d_dm)])
            o.add("check", 1.0, f"ii_{year}", base, "rho_frozen_predictions", rho)
            o.add("check", 1.0, f"ii_{year}", base, "max_abs_diff_pred", d_pred)
            o.add("check", 1.0, f"ii_{year}", base, "max_abs_diff_delta_mean", d_dm)
    o.md += ["### 2.2 The code path of (ii) recomputed with the frozen inputs", "",
             ("The rank correlation of the frozen predictions (evidence/E17_conf_predictions_y<year>.csv) with the realized coverage must equal the P8 row (difference ≤ 1e-12); "
             f"the predictions recomputed here from the frozen b and geometry cache of all 60 AQS deployments and the state geometry at R0 must differ from the frozen CSV (six decimals) by ≤ {PRED_TOL:g}."), ""]
    o.md += _table(["year", "predictor", "states", "rank correlation of the frozen predictions", "difference from P8", "largest difference of the recomputed predictions", "largest difference of the recomputed deficits"], rows)
    o.md += [f"Result: {'consistent' if ok else 'inconsistent'}.", ""]
    o.add("check", 1.0, "ii_frozen", "all", "pass", ok)
    return ok


def geometry_check(o: Out, dep: pd.DataFrame, tgt: pd.DataFrame, cache: Path) -> None:
    """f = 1 geometry of the subsample against the cache (z of the targets, z-bar_LOO)."""
    geo = pd.read_csv(cache / "geometry_targets.csv")
    gdep = pd.read_csv(cache / "geometry_deploy.csv")
    t1 = tgt[tgt["factor"] == 1.0].merge(geo, on=[*DKEY, "sensor"], suffixes=("", "_c"), how="left")
    dz = float(np.nanmax(np.abs(t1[["z1", "z2", "z3"]].to_numpy() - t1[["z1_c", "z2_c", "z3_c"]].to_numpy())))
    d1 = dep[(dep["factor"] == 1.0) & (dep["base"] == "krg")].merge(gdep, on=DKEY, suffixes=("", "_c"), how="left")
    dl = float(np.nanmax(np.abs(d1[["zl1", "zl2", "zl3"]].to_numpy() - d1[["zl1_c", "zl2_c", "zl3_c"]].to_numpy())))
    miss = int(t1["z1_c"].isna().sum())
    o.md += ["### 2.3 Geometry of the subsample deployments at R0 against the cache", "",
             f"- Largest difference of the target z {_e(dz)} ({len(t1)} targets, {miss} missing from the cache); largest difference of z̄_LOO {_e(dl)}.", ""]
    o.add("check", 1.0, "geometry", "all", "max_abs_diff_z", dz)
    o.add("check", 1.0, "geometry", "all", "max_abs_diff_zl", dl)


def section_i(o: Out, dep: pd.DataFrame, cov: pd.DataFrame, full: pd.DataFrame, keys: set[tuple[str, str, int]],
              factors: Sequence[float]) -> dict[float, pd.Series]:
    """(i) per factor on the subsample; returns {factor: rho_cell_env per CLASS_I row label}."""
    out: dict[float, pd.Series] = {}
    for f in factors:
        d = dep[dep["factor"] == f][[*DKEY, "base", "delta_mean"]].rename(columns={"delta_mean": "delta"})
        st, _cells = class_i_rho(cov, d, keys)
        st["label"] = [_row_label(m, s, p) for m, s, p in zip(st["method"], st["score"], st["predictor"], strict=True)]
        out[f] = st.set_index("label")["rho_cell_env"]
        for r in st.itertuples():
            o.add("i", f, r.label, r.base, "rho_cell_env", r.rho_cell_env)
            o.add("i", f, r.label, r.base, "n_cell_env", r.n_cell_env)
            o.add("i", f, r.label, r.base, "n_dep", r.n_dep)
            o.add("i", f, r.label, r.base, "slope_pp", r.slope_pp)
    full = full.copy()
    full["label"] = [_row_label(m, s, p) for m, s, p in zip(full["method"], full["score"], full["predictor"],
                                                             strict=True)]
    fr = full.set_index("label")["rho_cell_env"]
    labels = [_row_label(*c) for c in CLASS_I]
    head = ["Class I row", "all (R0)", *[f"subsample {f:g}·R0" for f in factors]]
    rows = [[lab, _f(fr.get(lab, np.nan)), *[_f(out[f].get(lab, np.nan)) for f in factors]] for lab in labels]
    rows.append(["smallest", _f(fr.reindex(labels).min()), *[_f(out[f].reindex(labels).min()) for f in factors]])
    rows.append(["largest", _f(fr.reindex(labels).max()), *[_f(out[f].reindex(labels).max()) for f in factors]])
    n_cells = {float(f): len(out[f]) for f in factors}
    o.md += ["## 3. (i) Rank correlation, over the 15 environmental cells, of the cell mean density deficit with the coverage loss of each Class I method", "",
             ("Coverage loss = 90 − mean coverage of the deployments in the cell "
             "(metrics.csv of runs/e12_cheap and runs/e12_heavy, independent of R); cell "
             "mean deficit = mean of the deployment mean deficits of the same "
             "deployments, each computed with the b refitted for that deployment at that "
             "R. The subsample columns use the subsample deployments only; the column "
             "all (R0) is every E12 deployment with the frozen b (section 2.1)."), ""]
    o.md += _table(head, rows)
    o.md += [f"Class I rows per factor: {n_cells}.", ""]
    for f in factors:
        o.add("i", f, "min", "all", "rho_cell_env", float(out[f].reindex(labels).min()))
        o.add("i", f, "max", "all", "rho_cell_env", float(out[f].reindex(labels).max()))
    return out


def section_ii(o: Out, dep: pd.DataFrame, tgt: pd.DataFrame, adm_t: dict[str, pd.DataFrame],
               adm_d: dict[str, pd.DataFrame], real: dict[tuple[str, str], pd.DataFrame], e12_dir: Path,
               keys: set[tuple[str, str, int]], factors: Sequence[float]) -> dict[tuple[float, str, str], float]:
    """(ii) per factor on the AQS subsample; returns {(factor, year, base): rho}."""
    aqs_keys = {k for k in keys if k[0] == AQS}
    cov_train = scp_cov(e12_dir, aqs_keys)
    da = dep[dep["dataset"] == AQS]
    ta = tgt[tgt["dataset"] == AQS]
    res: dict[tuple[float, str, str], float] = {}
    rows, mrows = [], []
    for f in factors:
        slopes = _slopes_wide(da, f)
        geo = ta[ta["factor"] == f][[*DKEY, "sensor", "z1", "z2", "z3"]]
        gdep = da[(da["factor"] == f) & (da["base"] == "krg")][[*DKEY, "zl1", "zl2", "zl3"]]
        for year in YEARS:
            if year not in adm_t:
                continue
            at = adm_t[year][adm_t[year]["factor"] == f]
            ad = adm_d[year][adm_d[year]["factor"] == f]
            pred, med, lines = predict_states(slopes, geo, gdep, cov_train, at, ad)
            for base in eap.BASES:
                rho, n, mp, mc = rho_states(pred[pred["base"] == base], real[(year, base)])
                ln = lines[lines["base"] == base].iloc[0]
                res[(f, year, base)] = rho
                rows.append([f"{f:g}·R0", year, base, n, _f(rho), _f(100 * mp, 1), _f(100 * mc, 1),
                             _f(100 * ln["slope"], 1), int(ln["n"])])
                for k, v in (("rho", rho), ("n_states", n), ("mean_pred", mp), ("mean_realized", mc),
                             ("line_slope", ln["slope"]), ("line_intercept", ln["intercept"]), ("n_train", ln["n"])):
                    o.add("ii", f, year, base, k, v)
        for r in med.itertuples():
            mrows.append([f"{f:g}·R0", r.base, r.n_dep, _f(r.b1, 4), _f(r.b2, 4), _f(r.b3, 4)])
            for j in (1, 2, 3):
                o.add("ii", f, "median_slope", r.base, f"b{j}", getattr(r, f"b{j}"))
    o.md += ["## 4. (ii) Held-out states of AQS 2024 and 2022: rank correlation of the predictions refitted on the subsample deployments with the rule of e17_conf_predict.py and the realized coverage", "",
             ("Realized coverage: loo_global_sc (Split CP) of "
             "runs/e17_conf/y<year>/ours, read as fig_rq2.py reads it; the prediction "
             "line is fitted on the AQS subsample deployments only (the three "
             "hold-outs together)."), ""]
    o.md += _table(["R", "year", "predictor", "states", "rank correlation", "mean prediction %", "mean realized %", "slope of the line (points per unit deficit)", "training deployments"],
                   rows)
    o.md += ["Median slope b_med (AQS subsample deployments):", ""]
    o.md += _table(["R", "predictor", "deployments", "b1", "b2", "b3"], mrows)
    return res


# ----------------------------------------------------------------------------- reading and main

RULE_1 = ("First check whether (i) at R0 on the subsample differs "
          "from the full-sample 0.86–0.91 by at most 0.05. If it "
          "differs by more, the subsample is not representative: "
          "for the authors to decide; enlarge the subsample and "
          "read again, without reading the variants directly.")
RULE_2 = ("Does not change with R: at R0/2 and 2R0 the smallest value of (i) is "
          "not below the smallest at R0 (same subsample) minus 0.05, and (ii) "
          "is ≥ 0.6 in both years (the threshold of the preregistration of E8). "
          "→ Section VII-C gets one sentence 'with R halved or doubled the rank "
          "correlations are … (post hoc; supplementary material)', the "
          "supplementary material a short paragraph and a small table; "
          "contribution 1 is not changed.")
RULE_3 = ("Changes with R: item 2 does not hold. → Written as "
          "it is into Section VII-C and the supplementary "
          "material; whether contribution 1 gets a condition "
          "(a narrower claim) is, with the numbers, for the "
          "authors to decide; contribution 1 is not changed "
          "before that.")


def reading(o: Out, ok_gate: bool, ok_checks: bool, n_missing: int, full: pd.DataFrame,
            sub_i: dict[float, pd.Series], ii: dict[tuple[float, str, str], float], factors: Sequence[float]) -> str:
    """Section 5: the numbers of design 1 items 1-2 and the branch they fall in (or why none is named)."""
    labels = [_row_label(*c) for c in CLASS_I]
    full = full.copy()
    full["label"] = [_row_label(m, s, p) for m, s, p in zip(full["method"], full["score"], full["predictor"],
                                                             strict=True)]
    fr = full.set_index("label")["rho_cell_env"].reindex(labels)
    r0 = sub_i[1.0].reindex(labels)
    d_lo, d_hi = abs(float(r0.min() - fr.min())), abs(float(r0.max() - fr.max()))
    d_row = float((r0 - fr).abs().max())
    item1_ends = d_lo <= READ_TOL and d_hi <= READ_TOL
    item1_rows = d_row <= READ_TOL
    var = [f for f in factors if f != 1.0]
    mins = {f: float(sub_i[f].reindex(labels).min()) for f in factors}
    cond_i = all(mins[f] >= mins[1.0] - READ_TOL for f in var)
    cond_ii = {b: all(ii.get((f, y, b), np.nan) >= P8_MIN for f in var for y in YEARS) for b in eap.BASES}
    o.md += ["## 5. Reading (design section 1, written before the run)", "",
             f"- Item 1: {RULE_1}",
             (f"  - Subsample at R0: smallest {_f(float(r0.min()))}, largest {_f(float(r0.max()))}; all: smallest {_f(float(fr.min()))}, "
             f"largest {_f(float(fr.max()))}; differences at the two ends {_f(d_lo)}, {_f(d_hi)}; largest row difference {_f(d_row)}."),
             f"  - Compared at the ends: {'does not exceed' if item1_ends else 'exceeds'} 0.05; compared row by row: {'does not exceed' if item1_rows else 'exceeds'} 0.05.",
             f"- Item 2: {RULE_2}",
             *[f"  - (i) smallest value at {f:g}·R0: {_f(mins[f])}; threshold, smallest at R0 minus 0.05 = {_f(mins[1.0] - READ_TOL)}: "
               f"{'met' if mins[f] >= mins[1.0] - READ_TOL else 'not met'}." for f in var],
             *[f"  - (ii) {b}: " + ", ".join(f"{f:g}·R0 {y} {_f(ii.get((f, y, b), np.nan))}" for f in var
                                             for y in YEARS) + f"; both years ≥ {P8_MIN}: {'yes' if cond_ii[b] else 'no'}."
               for b in eap.BASES],
             f"- Item 3: {RULE_3}", ""]
    o.add("reading", "all", "item1", "all", "abs_diff_min_end", d_lo)
    o.add("reading", "all", "item1", "all", "abs_diff_max_end", d_hi)
    o.add("reading", "all", "item1", "all", "max_abs_diff_row", d_row)
    o.add("reading", "all", "item2", "all", "cond_i", cond_i)
    for b in eap.BASES:
        o.add("reading", "all", "item2", b, "cond_ii", cond_ii[b])
    if n_missing:
        branch = f"No branch: {n_missing} subsample deployments missing."
    elif not ok_gate:
        branch = "No branch: the reproduction gate fails (section 1); design section 1: 'if it does not agree, stop first, for the authors to decide'."
    elif not ok_checks:
        branch = "No branch: a reference recomputation is inconsistent (section 2)."
    elif not (item1_ends and item1_rows):
        both = "both comparisons exceed it" if not (item1_ends or item1_rows) else "the two comparisons disagree (above); which one applies is for the authors to decide"
        branch = f"Falls under item 1: the subsample is not representative ({both})."
    elif cond_i and cond_ii["krg"]:
        branch = "Falls under item 2 (does not change with R), (ii) with the KRG predictor (the one behind 0.76 and 0.73 in the paper)." + (
            "" if cond_ii["lr"] else " With the LR predictor, (ii) is not ≥ 0.6 (above).")
    else:
        branch = "Falls under item 3 (changes with R), (ii) with the KRG predictor (the one behind 0.76 and 0.73 in the paper)."
    o.md += [f"**Conclusion: {branch}**", ""]
    o.add("reading", "all", "branch", "all", "text", branch)
    return branch


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, default=_ROOT / "evidence" / "E28_rsens.md")
    p.add_argument("--cheap", type=Path, default=_ROOT / "runs" / "e12_cheap")
    p.add_argument("--heavy", type=Path, default=_ROOT / "runs" / "e12_heavy")
    p.add_argument("--e12-dir", type=Path, default=_ROOT / "runs" / "e12_ours")
    p.add_argument("--cache", type=Path, default=_ROOT / "runs" / "_e12_deficit_20261111_224951")
    p.add_argument("--ref-cells", type=Path, default=_ROOT / "evidence" / "E12_deficit_opponents_cells.csv")
    p.add_argument("--frozen", type=Path, default=_ROOT / "evidence" / "E17_frozen.json")
    p.add_argument("--e17-runs", type=Path, default=_ROOT / "runs" / "e17_conf")
    p.add_argument("--per-cell", type=int, default=er28.PER_CELL)
    p.add_argument("--keys", nargs="*", default=None, help="dataset:scheme:deploy (overrides the subsample; smoke)")
    p.add_argument("--gate-rtol", type=float, default=er28.GATE_RTOL)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point: exit 0 when the report is written (whatever the branch), 1 if an output exists already."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_csv, out_sha = args.out.with_suffix(".csv"), args.out.with_suffix(".sha256")
    if not args.overwrite and any(p.exists() for p in (args.out, out_csv, out_sha)):
        logger.error("%s (or its csv / sha256) exists; --overwrite to replace", args.out)
        return 1
    t0 = time.perf_counter()
    keys_l = [tuple(k.split(":")) for k in args.keys] if args.keys else er28.subsample(args.per_cell)
    keys = {(str(a), str(b), int(c)) for a, b, c in keys_l}
    dep, tgt, adm_t, adm_d = read_runs(args.runs)
    dep["deploy"] = dep["deploy"].astype(int)
    tgt["deploy"] = tgt["deploy"].astype(int)
    have = set(zip(dep["dataset"], dep["scheme"], dep["deploy"], strict=True))
    missing = sorted(keys - have)
    dep = dep[[k in keys for k in zip(dep["dataset"], dep["scheme"], dep["deploy"], strict=True)]]
    tgt = tgt[[k in keys for k in zip(tgt["dataset"], tgt["scheme"], tgt["deploy"], strict=True)]]
    factors = sorted(dep["factor"].unique())
    frozen = json.loads(args.frozen.read_text())
    real = {(y, b): realized(frozen, args.e17_runs, y, b) for y in YEARS for b in eap.BASES}
    cov = read_class_i_cov(args.cheap, args.heavy)
    command = f"{shlex.quote(sys.executable)} -I " + " ".join(shlex.quote(a) for a in sys.argv)
    o = Out()
    cells_txt = "; ".join(f"{n} {s}: {sorted(k[2] for k in keys if k[0] == n and k[1] == s)}"
                         for n in er28.ENV for s in er28.SCHEMES if any(k[0] == n and k[1] == s for k in keys))
    r_rows = []
    for n, g in dep[dep["base"] == "krg"].groupby("dataset", sort=False):
        r_rows.append([n, *[_f(float(g[g["factor"] == f]["r_km"].median()), 2) for f in factors],
                       *[_f(float(g[g["factor"] == f]["share_nr0_targets"].mean()), 3) for f in factors]])
    for y, d in adm_d.items():
        r_rows.append([f"AQS {y} (states)", *[_f(float(d[d["factor"] == f]["r_km"].median()), 2) for f in factors],
                       *[_f(float(d[d["factor"] == f]["share_nr0_targets"].mean()), 3) for f in factors]])
    o.md += ["# E28: the radius R of the diagnostic halved and doubled (plan/E28_E30_design.md section 1; post hoc)", "",
             f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}; command: `{command}`",
             (f"- Inputs: {args.runs} (outputs of e28_rsens.py); coverage: {args.cheap}, {args.heavy} (metrics.csv), "
             f"{args.e12_dir} (loo_global_sc, the frozen b), {args.e17_runs} (realized coverage per state, through {args.frozen.name}); "
             f"the geometry cache {args.cache} is used only for the reference recomputations of section 2."),
             f"- Subsample (design section 1: the {args.per_cell} deployments with the smallest numbers of each cell): {cells_txt}.",
             f"- {len(keys)} subsample deployments, {len(keys) - len(missing)} in the results, {len(missing)} missing"
             + (f": {missing[:10]}" if missing else "") + ".",
             f"- Factors: {[float(f) for f in factors]}; Class I rows: {[_row_label(*c) for c in CLASS_I]}.", "",
             "R of each network (km, median) and the share of targets with n_R = 0:", ""]
    o.md += _table(["network", *[f"R {f:g}·R0" for f in factors], *[f"n_R=0 {f:g}·R0" for f in factors]], r_rows)
    ok_gate = gate_section(o, dep, args.gate_rtol)
    o.md += ["## 2. Reference recomputations (code paths that do not depend on R)", ""]
    full, ok_i = reference_i(o, cov, args.cache, args.e12_dir, args.ref_cells)
    ok_ii = reference_ii(o, frozen, args.e17_runs, args.cache, args.e12_dir, adm_t, adm_d, real)
    geometry_check(o, dep, tgt, args.cache)
    ok_checks = ok_i and ok_ii
    sub_i = section_i(o, dep, cov, full, keys, factors)
    ii = section_ii(o, dep, tgt, adm_t, adm_d, real, args.e12_dir, keys, factors)
    branch = reading(o, ok_gate, ok_checks, len(missing), full, sub_i, ii, factors)
    o.md += [f"(Took {time.perf_counter() - t0:.0f} s.)", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(o.md))
    pd.DataFrame(o.rows).to_csv(out_csv, index=False, float_format="%.10g")
    out_sha.write_text("".join(f"{_sha256(p)}  {p.name}\n" for p in (args.out, out_csv)))
    logger.info("wrote %s, %s, %s; %s", args.out, out_csv, out_sha, branch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
