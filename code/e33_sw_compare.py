"""E33: our SW, GSCP, sLSCP and naive-split code on Sen & Saha's (2026) own fold inputs, station by station.

Reads the export of ``code/e33_export.R`` (their PM2.5 random folds, run through their own functions: fitting,
calibration and test monitors in their order, forest predictions and residuals, covariance parameters, their
intervals) and recomputes every interval with the unchanged functions of ``code/e7_opponents.py``. No existing
file is changed. What the harness adapts, and why:

* Steps 1-2 of their Algorithm 1 (the mean model). Our ``_residuals`` takes the fitting-set mean; theirs is a
  ranger forest (out-of-bag residuals on the fitting set). ``author_residuals`` swaps ``e7_opponents._residuals``
  for the duration of a call so that it returns f = 0 and the author's residuals (passed as ``z``); every later
  step (whitening, threshold, kriging of the target, interval) is our code. Their forest prediction at the test
  monitor is added to our centre afterwards.
* Covariance parameterisation. BRISC (SW): C(d) = sigma2 exp(-phi d) + tau2 1{same monitor}, so our range is
  phi_km = 1 / phi; d is the Euclidean distance between their unit-square coordinates (Albers km / 4547), used
  as given (our code's "km" is only a unit name). GSCP and LSCP use the scp package's covariance: nugget I +
  partial sill * geoR::matern(d, range, smoothness), smoothness fitted per fold; the harness builds a
  ``SnapshotGeometry`` with that Matern kernel (``geor_matern``, checked against geoR on a grid) in k_oo / k_to;
  its ``cov.phi_km`` field is then nominal (the core reads only k_oo, k_to, cov.tau2 and c00).
* Our relative diagonal jitter 1e-9 c00 (``_JITTER``) has no counterpart in their code; every SW and GSCP
  comparison is also run with ``jitter(0.0)`` to show how much of the difference it accounts for.
* LSCP: ours is sLSCP (Mao (12)(13)) with eta = 0.40 on their scale; their threshold rule differs (see
  plan/E33_sw_repro.md); its numbers are reported, not required to agree.

Subcommands:
  compare  --export DIR --out DIR [--plan-a CSV]   per-station comparison of all four methods; writes
                                       per_station.csv, summary.json, summary.md; with --plan-a also checks that
                                       the traced export equals the untraced run of their script.
  table4   --ours DIR --author DIR --out FILE.json   Table 4 rows (random folds pooled, whole-state averaged
                                       over regions) of two Real_data_results directories, and their per-station
                                       agreement.
  fixture  --export DIR --fold K --out DIR   small test fixture (one fold, SW and GSCP) for
                                       code/tests/test_e33_sw_compare.py.

Run (project root, BLAS one thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    MKL_NUM_THREADS=1 PYTHONHASHSEED=0 .venv/bin/python -I code/e33_sw_compare.py compare \
    --export runs/e33_sw_repro/export --out runs/e33_sw_repro/compare
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import logging
import math
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import gamma as gamma_fn
from scipy.special import kv

_CODE_DIR = Path(__file__).resolve().parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

import e7_opponents as eo

__all__ = [
    "ALPHA",
    "LSCP_H",
    "METHODS",
    "author_residuals",
    "fold_arrays",
    "geor_matern",
    "jitter",
    "load_points",
    "load_theta",
    "method_fold",
    "pooled_table",
]

logger = logging.getLogger(__name__)

ALPHA = 0.10
LSCP_H = 0.40  # their LSCP bandwidth, unit-square scale
METHODS: tuple[str, ...] = ("naive", "gscp_rf_oob", "lscp_rf_oob", "w_fc")


# ----------------------------------------------------------------------------- reading the export


def load_points(path: Path | str) -> pd.DataFrame:
    """Read a points_<method>.csv of the export (17-digit numbers; pandas 3's default parser is exact, checked).

    Args:
        path: CSV file (plain or .gz).

    Returns:
        DataFrame with one row per fitting, calibration and test monitor of every fold exported.
    """
    return pd.read_csv(path, keep_default_na=True)


def load_theta(path: Path | str) -> pd.DataFrame:
    """Read a theta_<method>.csv of the export (one row per fold)."""
    return pd.read_csv(path)


def fold_arrays(pts: pd.DataFrame, fold: int) -> dict[str, np.ndarray]:
    """Arrays of one fold in the order the method used them.

    Args:
        pts: Output of ``load_points``.
        fold: Fold number.

    Returns:
        Dict with s_obs (fit then cal coordinates), s_tgt, r (fit then cal residuals), n_fit, n_cal, and the
        test columns y, pred, lower, upper, krig_m, krig_v, centre, scale, station; score (cal).

    Raises:
        ValueError: If positions are not 1..n within a role.
    """
    p = pts[pts["fold"] == fold]
    parts = {}
    for role in ("fit", "cal", "test"):
        q = p[p["role"] == role].sort_values("pos")
        if not np.array_equal(q["pos"].to_numpy(), np.arange(1, len(q) + 1)):
            raise ValueError(f"fold {fold} {role}: positions are not 1..n")
        parts[role] = q
    f, c, t = parts["fit"], parts["cal"], parts["test"]
    out: dict[str, np.ndarray] = {
        "s_obs": np.vstack([f[["s1", "s2"]].to_numpy(float), c[["s1", "s2"]].to_numpy(float)]),
        "s_tgt": t[["s1", "s2"]].to_numpy(float),
        "r": np.concatenate([f["resid"].to_numpy(float), c["resid"].to_numpy(float)]),
        "n_fit": np.array(len(f)),
        "n_cal": np.array(len(c)),
        "score": c["score"].to_numpy(float),
        "station": t["station"].to_numpy(str),
    }
    for col in ("y", "pred", "lower", "upper", "krig_m", "krig_v", "centre", "scale", "covered", "width"):
        out[col] = t[col].to_numpy(float)
    return out


# ----------------------------------------------------------------------------- adapters (no change to our code)


def _author_residuals_impl(z: np.ndarray, fit_idx: np.ndarray, cal_idx: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Stand-in for ``e7_opponents._residuals``: z already holds the author's residuals; f = 0."""
    zf = np.asarray(z, dtype=float)[fit_idx]
    zc = np.asarray(z, dtype=float)[cal_idx]
    if fit_idx.size == 0 or not (np.all(np.isfinite(zf)) and np.all(np.isfinite(zc))):
        raise ValueError("empty fitting set or non-finite residual")
    return 0.0, zf, zc


@contextlib.contextmanager
def author_residuals() -> Iterator[None]:
    """Within the block, our snapshot functions take z as the author's residuals (mean model = their forest)."""
    orig = eo._residuals
    eo._residuals = _author_residuals_impl
    try:
        yield
    finally:
        eo._residuals = orig


@contextlib.contextmanager
def jitter(value: float) -> Iterator[None]:
    """Within the block, our relative diagonal jitter is ``value`` instead of 1e-9."""
    orig = eo._JITTER
    eo._JITTER = value
    try:
        yield
    finally:
        eo._JITTER = orig


def geor_matern(u: np.ndarray, phi: float, kappa: float) -> np.ndarray:
    """geoR::matern: 2^(1-kappa) / Gamma(kappa) (u/phi)^kappa K_kappa(u/phi); 1 at u = 0; 0 beyond 600 phi.

    Args:
        u: Distances (any shape).
        phi: Range.
        kappa: Smoothness.

    Returns:
        Matern correlation, same shape as u.
    """
    u = np.asarray(u, dtype=float)
    out = np.ones_like(u)
    pos = u > 0
    x = u[pos] / phi
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        out[pos] = (2.0 ** (-(kappa - 1.0)) / gamma_fn(kappa)) * x**kappa * kv(kappa, x)
    out[u > 600.0 * phi] = 0.0
    return out


def _geometry_exp(a: dict[str, np.ndarray], th: pd.Series) -> eo.SnapshotGeometry:
    """SW geometry: BRISC parameters, C = sigma2 exp(-phi d) + tau2 on the diagonal -> phi_km = 1 / phi."""
    d_oo = cdist(a["s_obs"], a["s_obs"])
    d_to = cdist(a["s_tgt"], a["s_obs"])
    cov = eo.CovParams(sigma2=float(th["sigma2"]), phi_km=1.0 / float(th["phi"]), tau2=float(th["tau2"]))
    return eo.snapshot_geometry(d_oo, d_to, cov)


def _geometry_matern(a: dict[str, np.ndarray], th: pd.Series) -> eo.SnapshotGeometry:
    """GSCP/LSCP geometry: scp's mat_cov = nugget I + psill matern(d, range, smooth)."""
    d_oo = cdist(a["s_obs"], a["s_obs"])
    d_to = cdist(a["s_tgt"], a["s_obs"])
    rng_, sm, ps, nug = float(th["range"]), float(th["smooth"]), float(th["psill"]), float(th["nugget"])
    return eo.SnapshotGeometry(
        dist_oo=d_oo, dist_to=d_to, cov=eo.CovParams(sigma2=ps, phi_km=rng_, tau2=nug),
        k_oo=ps * geor_matern(d_oo, rng_, sm), k_to=ps * geor_matern(d_to, rng_, sm), c00=nug + ps,
    )


# ----------------------------------------------------------------------------- one method on one fold


def method_fold(method: str, a: dict[str, np.ndarray], th: pd.Series, jit: float | None = None,
                th_exp: pd.Series | None = None) -> dict[str, np.ndarray]:
    """Our intervals for one fold of one method on the author's inputs.

    The intervals come from the public functions (``sw_snapshot``, ``gscp_snapshot``, ``slscp_snapshot``,
    ``naive_snapshot``); the kriging mean and variance of the test monitors from ``_snapshot_core``, the function
    those call, on the same inputs.

    Args:
        method: One of METHODS.
        a: ``fold_arrays`` of the method's points.
        th: The fold's row of the method's theta table.
        jit: Relative diagonal jitter; None keeps ours (1e-9).
        th_exp: For GSCP/LSCP only: a row of the SW theta table; the exponential BRISC covariance is then used
            instead of their Matern one (the variant "one working covariance for SW, GSCP and sLSCP", as in E7).

    Returns:
        Dict with lower, upper, centre, half, q (per test monitor; inf where unbounded), krig_m, krig_v (NaN for
        naive), score (signed whitened residuals for SW, standardised scores for GSCP/LSCP, raw residuals for
        naive; calibration order).

    Raises:
        ValueError: For an unknown method.
    """
    nf, nc = int(a["n_fit"]), int(a["n_cal"])
    n_t = len(a["y"])
    fit_idx, cal_idx = np.arange(nf), np.arange(nf, nf + nc)
    z = a["r"]
    nan = np.full(n_t, np.nan)
    ctx = jitter(jit) if jit is not None else contextlib.nullcontext()
    with author_residuals(), ctx:
        if method == "w_fc":
            geom = _geometry_exp(a, th)
            iv = eo.sw_snapshot(z, fit_idx, cal_idx, geom, ALPHA)
            core = eo._snapshot_core(z, fit_idx, cal_idx, geom, want_sw=True, want_gscp=False, want_targets=True)
            score, km, kvv = core.e_cal, core.sw_mu, core.sw_nu
        elif method in ("gscp_rf_oob", "lscp_rf_oob"):
            geom = _geometry_matern(a, th) if th_exp is None else _geometry_exp(a, th_exp)
            if method == "gscp_rf_oob":
                iv = eo.gscp_snapshot(z, fit_idx, cal_idx, geom, ALPHA)
            else:
                iv = eo.slscp_snapshot(z, fit_idx, cal_idx, geom, ALPHA, eta_km=LSCP_H)
            core = eo._snapshot_core(z, fit_idx, cal_idx, geom, want_sw=False, want_gscp=True, want_targets=True)
            score, km, kvv = core.g_score, core.g_mu, core.g_nu
        elif method == "naive":
            geom = eo.SnapshotGeometry(dist_oo=np.zeros((nf + nc, nf + nc)), dist_to=np.zeros((n_t, nf + nc)),
                                       cov=eo.CovParams(1.0, 1.0, 0.0), k_oo=np.zeros((nf + nc, nf + nc)),
                                       k_to=np.zeros((n_t, nf + nc)), c00=1.0)  # only the target count is read
            # naive split reads only the calibration residuals; the export has none for the fitting set
            z = np.where(np.arange(nf + nc) < nf, 0.0, z)
            iv = eo.naive_snapshot(z, fit_idx, cal_idx, geom, ALPHA)
            score, km, kvv = z[cal_idx].copy(), nan, nan
        else:
            raise ValueError(f"unknown method {method}")
    sd = np.ones(n_t) if method == "naive" else np.sqrt(kvv)
    with np.errstate(invalid="ignore"):
        q = np.where(np.isinf(iv.half), np.inf, iv.half / sd)
    centre = a["pred"] + iv.center  # their forest prediction at the test monitor + our kriging mean (0 for naive)
    return {"lower": centre - iv.half, "upper": centre + iv.half, "centre": centre, "half": iv.half, "q": q,
            "krig_m": km, "krig_v": kvv, "score": score}


# ----------------------------------------------------------------------------- comparisons


def _maxabs(x: np.ndarray, y: np.ndarray) -> float:
    """Largest |x - y| over entries where both are finite; inf if finiteness differs anywhere."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not np.array_equal(np.isfinite(x), np.isfinite(y)):
        return math.inf
    m = np.isfinite(x)
    return float(np.max(np.abs(x[m] - y[m]))) if m.any() else 0.0


def pooled_table(per_station: pd.DataFrame, cov_col: str, width_col: str) -> dict[str, dict[str, float]]:
    """Coverage and mean width pooled over all folds, per method (Table 4, random folds).

    Args:
        per_station: One row per method and test monitor.
        cov_col: Column of 0/1 coverage.
        width_col: Column of widths (inf for an unbounded interval).

    Returns:
        {method: {coverage, mean_width, n, n_unbounded}}; mean_width over all rows as their Table_4.R (inf if any
        interval is unbounded).
    """
    out = {}
    for m, g in per_station.groupby("method", sort=False):
        w = g[width_col].to_numpy(float)
        out[str(m)] = {"coverage": float(g[cov_col].mean()), "mean_width": float(np.mean(w)), "n": len(g),
                       "n_unbounded": int(np.sum(~np.isfinite(w)))}
    return out


def compare(export: Path, out: Path, plan_a: Path | None = None) -> dict[str, object]:
    """Run every method on every exported fold and compare with the author's intervals.

    Args:
        export: Directory written by code/e33_export.R.
        out: Output directory (created).
        plan_a: Optional random_folds.csv of the untraced run of their Real_data_analysis.R in the same
            environment; the export's run_one rows must equal it (the trace hooks change nothing).

    Returns:
        The summary dict also written to summary.json.
    """
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    summ: dict[str, object] = {"export": str(export), "methods": {}}
    for meth in METHODS:
        pts = load_points(export / f"points_{meth}.csv")
        tht = load_theta(export / f"theta_{meth}.csv")
        agg: dict[str, float] = {}
        for _, th in tht.iterrows():
            k = int(th["fold"])
            a = fold_arrays(pts, k)
            ours = method_fold(meth, a, th)
            ours0 = method_fold(meth, a, th, jit=0.0) if meth != "naive" else ours
            r_q = (a["upper"] - a["lower"]) / 2.0 / (a["scale"] if meth != "naive" else 1.0)
            r_krig_v = a["krig_v"]
            score_r = a["score"]
            for key, (x, y) in {
                "lower": (ours["lower"], a["lower"]), "upper": (ours["upper"], a["upper"]),
                "lower_jit0": (ours0["lower"], a["lower"]), "upper_jit0": (ours0["upper"], a["upper"]),
                "score": (ours["score"], score_r), "score_jit0": (ours0["score"], score_r),
                "q": (ours["q"], r_q), "krig_m": (ours["krig_m"], a["krig_m"]),
                "krig_v": (ours["krig_v"], r_krig_v), "krig_m_jit0": (ours0["krig_m"], a["krig_m"]),
            }.items():
                if meth == "naive" and key.startswith("krig"):
                    continue
                agg[key] = max(agg.get(key, 0.0), _maxabs(x, y))
            y_t = a["y"]
            cov_py = ((y_t >= ours["lower"]) & (y_t <= ours["upper"])).astype(int)
            rows.append(pd.DataFrame({
                "fold": k, "method": meth, "station": a["station"], "y": y_t,
                "lower_r": a["lower"], "upper_r": a["upper"], "covered_r": a["covered"].astype(int),
                "width_r": a["width"], "lower_py": ours["lower"], "upper_py": ours["upper"],
                "lower_py_jit0": ours0["lower"], "upper_py_jit0": ours0["upper"],
                "covered_py": cov_py, "width_py": ours["upper"] - ours["lower"], "q_r": r_q, "q_py": ours["q"],
                "q_py_jit0": ours0["q"],
            }))
        summ["methods"][meth] = {"max_abs_diff": agg, "n_folds": len(tht)}
    ps = pd.concat(rows, ignore_index=True)
    ps.to_csv(out / "per_station.csv", index=False, float_format="%.17g")
    tab_r = pooled_table(ps, "covered_r", "width_r")
    tab_py = pooled_table(ps, "covered_py", "width_py")
    for meth in METHODS:
        g = ps[ps["method"] == meth]
        summ["methods"][meth].update({
            "author": tab_r[meth], "ours": tab_py[meth],
            "n_covered_disagree": int((g["covered_r"] != g["covered_py"]).sum()),
            "n_q_equal_1e-9_jit0": int(np.sum(np.isclose(g["q_r"], g["q_py_jit0"], rtol=0, atol=1e-9)
                                              | (np.isinf(g["q_r"]) & np.isinf(g["q_py_jit0"])))),
            "n_test": len(g),
        })
    mc = pd.read_csv(export / "matern_check.csv")
    th_g = load_theta(export / "theta_gscp_rf_oob.csv").set_index("fold")
    rel = [abs(geor_matern(np.array([r.u]), th_g.loc[r.fold, "range"], th_g.loc[r.fold, "smooth"])[0] - r.matern)
           / max(abs(r.matern), 1e-300) for r in mc.itertuples()]
    summ["matern_max_rel_diff"] = float(max(rel))
    summ["smoothness_range"] = [float(th_g["smooth"].min()), float(th_g["smooth"].max())]
    summ["variants"] = shared_cov_variant(export)
    if plan_a is not None:
        pa = pd.read_csv(plan_a)
        same = {}
        for meth in METHODS:
            ro = pd.read_csv(export / f"run_one_{meth}.csv")
            pm = pa[pa["method"] == meth]
            # write.csv in their script keeps 15 significant digits: widths agree to 1e-14 relative
            same[meth] = bool(len(ro) == len(pm) and (ro["station"].to_numpy() == pm["station"].to_numpy()).all()
                              and (ro["covered"].to_numpy() == pm["covered"].to_numpy()).all()
                              and np.allclose(ro["width"].to_numpy(), pm["width"].to_numpy(), rtol=1e-14, atol=0))
        summ["export_equals_untraced_run_15_digits"] = same
    (out / "summary.json").write_text(json.dumps(summ, indent=2, allow_nan=True))
    _write_summary_md(summ, out / "summary.md")
    return summ


def shared_cov_variant(export: Path) -> dict[str, dict[str, float]]:
    """GSCP and sLSCP (eta 0.40) with SW's exponential BRISC covariance instead of their Matern fit.

    Not a reproduction: E7 uses one working covariance for SW, GSCP and sLSCP, Sen's code a Matern fit (scp's
    get_theta) for GSCP and LSCP. Same folds, forest residuals and calibration sets as the comparison.

    Args:
        export: Export directory.

    Returns:
        {name: {coverage, mean_width, n}} pooled over all folds.
    """
    pts = load_points(export / "points_gscp_rf_oob.csv")
    th_g = load_theta(export / "theta_gscp_rf_oob.csv").set_index("fold")
    th_w = load_theta(export / "theta_w_fc.csv").set_index("fold")
    acc: dict[str, list[np.ndarray]] = {"gscp_sw_cov": [], "lscp_sw_cov": []}
    wid: dict[str, list[np.ndarray]] = {"gscp_sw_cov": [], "lscp_sw_cov": []}
    for k in th_g.index:
        a = fold_arrays(pts, int(k))
        for name, meth in (("gscp_sw_cov", "gscp_rf_oob"), ("lscp_sw_cov", "lscp_rf_oob")):
            o = method_fold(meth, a, th_g.loc[k], th_exp=th_w.loc[k])
            acc[name].append((a["y"] >= o["lower"]) & (a["y"] <= o["upper"]))
            wid[name].append(o["upper"] - o["lower"])
    return {n: {"coverage": float(np.mean(np.concatenate(acc[n]))), "mean_width": float(np.mean(np.concatenate(wid[n]))),
                "n": int(np.concatenate(acc[n]).size)} for n in acc}


def _write_summary_md(summ: dict[str, object], path: Path) -> None:
    """Markdown table of the comparison summary."""
    header = ("| method | cov R | width R | cov ours | width ours | max abs diff lower / upper | same, jitter 0 | "
              "max diff score | covered disagree |")
    lines = [header, "|---|---|---|---|---|---|---|---|---|"]
    for meth, d in summ["methods"].items():  # type: ignore[union-attr]
        md = d["max_abs_diff"]
        lines.append(f"| {meth} | {d['author']['coverage']:.4f} | {d['author']['mean_width']:.4f} | "
                     f"{d['ours']['coverage']:.4f} | {d['ours']['mean_width']:.4f} | "
                     f"{md['lower']:.3g} / {md['upper']:.3g} | {md['lower_jit0']:.3g} / {md['upper_jit0']:.3g} | "
                     f"{md['score']:.3g} | {d['n_covered_disagree']} of {d['n_test']} |")
    lines.append(f"\nMatern check (ours vs geoR::matern), largest relative difference: {summ['matern_max_rel_diff']:.3g}")
    for name, v in summ.get("variants", {}).items():  # type: ignore[union-attr]
        lines.append(f"\nVariant {name} (not a reproduction): coverage {v['coverage']:.4f}, mean width {v['mean_width']:.4f}")
    path.write_text("\n".join(lines) + "\n")


def table4(ours: Path, author: Path) -> dict[str, object]:
    """Table 4 rows of two Real_data_results directories and their per-station agreement.

    Args:
        ours: Our run of Real_data_analysis.R (Real_data_results directory).
        author: The authors' stored Real_data_results directory.

    Returns:
        Dict with, per scheme and method, coverage and mean width of both, and agreement counts.
    """
    res: dict[str, object] = {}
    for name, key in (("random_folds", "fold"), ("whole_state", "state")):
        a = pd.read_csv(author / f"{name}.csv")
        o = pd.read_csv(ours / f"{name}.csv")
        same_rows = bool(len(a) == len(o) and (a[[key, "method", "station"]].to_numpy()
                                               == o[[key, "method", "station"]].to_numpy()).all())
        sch: dict[str, object] = {"same_rows_in_same_order": same_rows}
        for meth in METHODS:
            ga, go = a[a["method"] == meth], o[o["method"] == meth]
            if name == "random_folds":
                ca, wa, co, wo = ga["covered"].mean(), ga["width"].mean(), go["covered"].mean(), go["width"].mean()
            else:  # equal weight per region, as their Table_4.R
                ra = ga.groupby(key)[["covered", "width"]].mean()
                ro = go.groupby(key)[["covered", "width"]].mean()
                ca, wa, co, wo = ra["covered"].mean(), ra["width"].mean(), ro["covered"].mean(), ro["width"].mean()
            d = {"author": [round(float(ca), 6), round(float(wa), 6)], "ours": [round(float(co), 6), round(float(wo), 6)]}
            if same_rows:
                d["n_covered_disagree"] = int((ga["covered"].to_numpy() != go["covered"].to_numpy()).sum())
                d["max_abs_width_diff"] = float(np.max(np.abs(ga["width"].to_numpy() - go["width"].to_numpy())))
                d["median_abs_width_diff"] = float(np.median(np.abs(ga["width"].to_numpy() - go["width"].to_numpy())))
                d["n"] = len(ga)
            sch[meth] = d
        res[name] = sch
    return res


def write_fixture(export: Path, fold: int, out: Path) -> None:
    """Copy one fold of the SW and GSCP export and of the Matern check (exact text rows) into a test fixture.

    Args:
        export: Export directory.
        fold: Fold to keep.
        out: Fixture directory (created).
    """
    out.mkdir(parents=True, exist_ok=True)
    for meth in ("w_fc", "gscp_rf_oob"):
        for kind in ("points", "theta"):
            src = (export / f"{kind}_{meth}.csv").read_text().splitlines()
            keep = [src[0]] + [ln for ln in src[1:] if ln.split(",", 1)[0] == str(fold)]
            if kind == "points":
                with gzip.open(out / f"{kind}_{meth}_fold{fold}.csv.gz", "wt", compresslevel=9) as fh:
                    fh.write("\n".join(keep) + "\n")
            else:
                (out / f"{kind}_{meth}_fold{fold}.csv").write_text("\n".join(keep) + "\n")
    src = (export / "matern_check.csv").read_text().splitlines()
    keep = [src[0]] + [ln for ln in src[1:] if ln.split(",", 1)[0] == str(fold)]
    (out / f"matern_check_fold{fold}.csv").write_text("\n".join(keep) + "\n")


def main(argv: list[str] | None = None) -> int:
    """Command line entry point (see module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--export", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--plan-a", type=Path, default=None, help="random_folds.csv of the untraced run")
    t = sub.add_parser("table4")
    t.add_argument("--ours", type=Path, required=True)
    t.add_argument("--author", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("fixture")
    f.add_argument("--export", type=Path, required=True)
    f.add_argument("--fold", type=int, default=1)
    f.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run: dict[str, Callable[[], object]] = {
        "compare": lambda: compare(args.export, args.out, args.plan_a),
        "table4": lambda: table4(args.ours, args.author),
        "fixture": lambda: write_fixture(args.export, args.fold, args.out),
    }
    res = run[args.cmd]()
    if args.cmd == "table4":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2))
    if res is not None:
        logger.info("%s", json.dumps(res, indent=1, allow_nan=True)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
