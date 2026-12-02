"""E13-D: check the four predictions D1-D4 of plan/E13_design.md 10.1 against the 95% run (no experiment).

Written before any full 95% result exists; the predictions and their pass bounds are copied from 10.1 and are not
parameters. Subcommand ``check`` reads stored outputs only:

* 90%: --a10-ours (runs/e12_ours targets.csv and deploy.csv), --a10-cheap / --a10-heavy (metrics.csv);
* 95%: --a05-root (runs/e13_alpha/<driver>/<block> of cloud/make_jobs.py --phase e13_alpha; --a05-ours / --a05-cheap /
  --a05-heavy override the three driver directories);
* geometry: --cache-dir (alias --cache), the cache of code/e12_deficit_index.py (geometry_targets.csv,
  geometry_deploy.csv).

The batch is cloud/make_jobs.E13_ALPHA_RANGES x E13_ALPHA_DATASETS x three hold-outs (the deployments of the 95% run).
A deployment counts where it is present in the files read; the report lists what is missing and marks an item
"incomplete" when any of its deployments is missing.

How the parts of 10.1 that do not spell everything out are read (the plainest reading; listed again in the report):

R1  D1 index: delta_loo of e12_deficit_index.add_indices (b . (z_v - z-bar_LOO)) with the slopes b of the 90% run
    (runs/e12_ours deploy.csv), the index of sections 7 and 9; the same delta for both levels, so that the two curves
    share one axis. The 95% run's own slopes are not used.
R2  D1 deciles: e12_deficit_index.decile_labels on the delta of every target of the batch deployments (five networks,
    three hold-outs) that has an SCP-b (loo_global_sc) row at both levels, per base; decile delta = mean delta of its
    targets (all targets); decile coverage = pair-weighted target coverage over its targets with n_pairs > 0
    (e12_deficit_index.decile_table), at 90% (C90 nodes) and at 95% (measured).
R3  C90: linear interpolation between the ten (delta mean, 90% coverage) nodes sorted by delta. No extrapolation on
    either side: a shifted value below the lowest node (the case written in 10.1) or above the highest node (only
    possible if gamma < 0) gives no prediction and the decile is not counted.
R4  gamma: per batch deployment and base, log(width_95 / width_90) of loo_global_sc (one width per deployment; the
    median over the deployment's targets is taken, they are equal, the report counts deployments where they are not);
    gamma = np.median over the deployments with a non-NaN value (+-inf kept). One gamma per base, all five networks.
R5  Errors in percentage points, error = predicted - measured; mean absolute error and mean signed error over the
    counted deciles. Pass: at least one counted decile, MAE <= 2.0 and |mean signed error| <= 1.5 (inclusive, raw
    values, no rounding). Naive rule: 95% - (90% - C90(delta_j)) = measured 90% decile coverage + 5 points; its
    errors over the same counted deciles; "shift <= naive" compares the two MAEs. KRG decides; LR is reported only.
R6  D2 class: scp_a, scp_b, scp_c, geocp_alg1, clustercp, lscp_jx (10.1 D2 / section 9 class 1; names as in
    code/e12_deficit_opponents.py), every score and predictor (krg, lr) that appears in the 95% output. Cells
    aqi437 cluster and aqs_pm25 cluster. A row is in range when 76% <= mean coverage <= 88%; the prediction holds when
    every row present is in range.
R7  D3: gam_nt_global, cells {aqi36, aqi437, aurn_pm25, aqs_pm25} x {random, cluster, isolated} x {krg, lr};
    nominal = e13_alpha_report.summarize at alpha 0.05 (mean >= 94% and t 95% CI upper >= 95%, at least 2
    deployments). A cell without rows counts as not nominal. Tiers of 10.1: >= 22, 20-21, < 20. NREL-AL isolated:
    listed per base, the prediction "still not nominal" holds when it is not nominal on both bases.
R8  D4: SW-snap = sw_snap_local and sw_snap_global (predictor gp, own centre, listed once), every score present; in
    range when 93% <= mean <= 97%; holds when every row is. loo_t_sc per base (krg, lr): holds when the row is not
    nominal at 95% and 86% <= mean <= 93%; holds overall when every row does.
R9  90% columns of the tables (same deployments as the 95% row) are information only.

Outputs: --out (markdown) and the same name with .csv (one long table, column item).

Run (from the project root; one process, every thread pool 1 thread):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I code/e13_alpha_predcheck.py check \
    --a10-ours runs/e12_ours --a10-cheap runs/e12_cheap --a10-heavy runs/e12_heavy --a05-root runs/e13_alpha \
    --cache-dir runs/_e12_deficit_20261111_224951 --out evidence/E13_alpha_predcheck.md
"""

from __future__ import annotations

import argparse
import logging
import re
import shlex
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_CODE_DIR = Path(__file__).resolve().parent
_ROOT = _CODE_DIR.parent
for _p in (_CODE_DIR, _ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e11_vs_opponents as vo
import e12_deficit_index as edi
import e13_alpha_report as ear
import uk_e7_report as er
from make_jobs import E13_ALPHA_DATASETS, E13_ALPHA_RANGES, make_e13_alpha_jobs

__all__ = ["block_status", "d1_errors", "d1_table", "d1_verdict", "d3_tier", "decile_curve", "expected_deploys",
           "gamma_median", "in_range", "main", "polyline"]

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------- 10.1, copied (not parameters)

ALPHA_A05 = 0.05
ALPHA_A10 = 0.10
LEVEL_95 = 0.95
LEVEL_90 = 0.90
N_DECILES = 10
D1_MAE_MAX_PP = 2.0
D1_BIAS_MAX_PP = 1.5
SCPB = "loo_global_sc"  # SCP-b
LOOT = "loo_t_sc"
MAIN = "gam_nt_global"
CLASS1: tuple[str, ...] = ("scp_a", "scp_b", "scp_c", "geocp_alg1", "clustercp", "lscp_jx")
GAP_CELLS: tuple[tuple[str, str], ...] = (("aqi437", "cluster"), ("aqs_pm25", "cluster"))
D2_RANGE = (0.76, 0.88)
D3_DATASETS: tuple[str, ...] = ("aqi36", "aqi437", "aurn_pm25", "aqs_pm25")
D3_EXTRA: tuple[str, str] = ("nrel_al", "isolated")
D3_PASS = 22
D3_MID = 20
SW_SNAP: tuple[str, ...] = ("sw_snap_local", "sw_snap_global")
D4_SW_RANGE = (0.93, 0.97)
D4_LOOT_RANGE = (0.86, 0.93)

SCHEMES: tuple[str, ...] = ("random", "cluster", "isolated")
BASES: tuple[str, ...] = ("krg", "lr")
DRIVERS: tuple[str, ...] = ("ours", "cheap", "heavy")
DKEY = ["dataset", "scheme", "deploy"]
KEY = ["dataset", "scheme", "deploy", "sensor"]
OURS_VARIANTS: tuple[str, ...] = (SCPB, LOOT, MAIN)
OWN_CENTRE = vo.SNAP_PREDICTOR  # "gp"
EPS = 1e-12
_DIR_RE = re.compile(r"^(?P<name>.+)_(?P<scheme>random|cluster|isolated)_(?P<a>\d+)_(?P<b>\d+)$")


# ----------------------------------------------------------------------------- D1 pieces (pure)


def decile_curve(delta: np.ndarray, cov90: np.ndarray, n90: np.ndarray, cov95: np.ndarray, n95: np.ndarray,
                 n_bins: int = N_DECILES) -> pd.DataFrame:
    """Deciles of the target index with the pair-weighted coverage at both levels (reading R2).

    Args:
        delta: (n,) target index.
        cov90: (n,) target coverage at 90%.
        n90: (n,) valid pairs at 90%.
        cov95: (n,) target coverage at 95%.
        n95: (n,) valid pairs at 95%.
        n_bins: Number of bins.

    Returns:
        One row per bin: decile (1..n_bins), n_tgt, lo, hi, delta_mean, cov90, cov95 (NaN where a bin has no pairs).
    """
    delta = np.asarray(delta, dtype=np.float64)
    lab, edges = edi.decile_labels(delta, n_bins)
    rows = []
    for k in range(n_bins):
        s = lab == k
        row: dict[str, Any] = {"decile": k + 1, "n_tgt": int(s.sum()), "lo": float(edges[k]),
                               "hi": float(edges[k + 1]),
                               "delta_mean": float(delta[s].mean()) if s.any() else float("nan")}
        for name, c, n in (("cov90", cov90, n90), ("cov95", cov95, n95)):
            c = np.asarray(c, dtype=np.float64)[s]
            n = np.asarray(n, dtype=np.float64)[s]
            ok = (n > 0) & np.isfinite(c)
            row[name] = float((c[ok] * n[ok]).sum() / n[ok].sum()) if n[ok].sum() > 0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def polyline(xs: np.ndarray, ys: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Piecewise-linear curve through the finite nodes, NaN outside [min node, max node] (reading R3).

    Args:
        xs: Node abscissae.
        ys: Node values.
        x: Points.

    Returns:
        Interpolated values (NaN outside the node range or without nodes).
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    ok = np.isfinite(xs) & np.isfinite(ys)
    if not ok.any():
        return np.full(x.shape, np.nan)
    order = np.argsort(xs[ok], kind="stable")
    nx, ny = xs[ok][order], ys[ok][order]
    out = np.interp(x, nx, ny)
    out[~np.isfinite(x) | (x < nx[0]) | (x > nx[-1])] = np.nan
    return out


def gamma_median(log_ratio: np.ndarray) -> tuple[float, int]:
    """Median of the per-deployment log width ratios, NaN dropped, +-inf kept (reading R4).

    Returns:
        (gamma, number of deployments used); NaN, 0 without any.
    """
    v = np.asarray(log_ratio, dtype=np.float64)
    v = v[~np.isnan(v)]
    return (float(np.median(v)), int(v.size)) if v.size else (float("nan"), 0)


def d1_table(curve: pd.DataFrame, gamma: float) -> pd.DataFrame:
    """Shift-law and naive predictions per decile (10.1 D1; readings R3, R5).

    Args:
        curve: decile_curve output.
        gamma: The shift.

    Returns:
        curve plus delta_shift, pred_shift, counted, err_shift_pp, pred_naive, err_naive_pp.
    """
    t = curve.copy()
    t["delta_shift"] = t["delta_mean"] - gamma
    t["pred_shift"] = polyline(t["delta_mean"].to_numpy(), t["cov90"].to_numpy(), t["delta_shift"].to_numpy())
    t["counted"] = np.isfinite(t["pred_shift"]) & np.isfinite(t["cov95"])
    t["err_shift_pp"] = 100.0 * (t["pred_shift"] - t["cov95"])
    t["pred_naive"] = LEVEL_95 - (LEVEL_90 - t["cov90"])
    t["err_naive_pp"] = 100.0 * (t["pred_naive"] - t["cov95"])
    return t


def d1_errors(tab: pd.DataFrame) -> dict[str, float]:
    """MAE and mean signed error (pp) of both rules over the counted deciles.

    Returns:
        n_counted, mae_shift, bias_shift, mae_naive, bias_naive (NaN without counted deciles).
    """
    c = tab[tab["counted"].astype(bool)]
    nan = float("nan")
    if c.empty:
        return {"n_counted": 0.0, "mae_shift": nan, "bias_shift": nan, "mae_naive": nan, "bias_naive": nan}
    return {"n_counted": float(len(c)), "mae_shift": float(c["err_shift_pp"].abs().mean()),
            "bias_shift": float(c["err_shift_pp"].mean()), "mae_naive": float(c["err_naive_pp"].abs().mean()),
            "bias_naive": float(c["err_naive_pp"].mean())}


def d1_verdict(err: dict[str, float]) -> tuple[str, str]:
    """(pass verdict, shift-vs-naive) of 10.1 D1.

    Returns:
        ("counts as passed" / "did not pass" / "undetermined (no parts counted)", "yes" / "no" / "cannot be compared").
    """
    if err["n_counted"] < 1:
        return "undetermined (no parts counted)", "cannot be compared"
    ok = err["mae_shift"] <= D1_MAE_MAX_PP + EPS and abs(err["bias_shift"]) <= D1_BIAS_MAX_PP + EPS
    better = "yes" if err["mae_shift"] <= err["mae_naive"] + EPS else "no"
    return ("counts as passed" if ok else "did not pass"), better


def d3_tier(n_nominal: int) -> str:
    """The three outcomes of 10.1 D3 for the number of nominal cells out of 24."""
    if n_nominal >= D3_PASS:
        return f"≥ {D3_PASS} cells: prediction holds"
    if n_nominal >= D3_MID:
        return f"{D3_MID}–{D3_PASS - 1} cells: into the table, stating which cells fail; the claim is unchanged"
    return f"fewer than {D3_MID} cells: the claim is limited to 90%; the 95% results go into the table as they are"


def in_range(x: float, bounds: tuple[float, float]) -> bool:
    """lo <= x <= hi (inclusive, raw value); False for NaN."""
    return bool(np.isfinite(x) and bounds[0] - EPS <= x <= bounds[1] + EPS)


# ----------------------------------------------------------------------------- batch and missing blocks


def expected_deploys(datasets: Sequence[str] = E13_ALPHA_DATASETS) -> pd.DataFrame:
    """Every (dataset, scheme, deploy) of the 95% run (E13_ALPHA_RANGES, three hold-outs)."""
    rows = [(n, s, d) for n in datasets for s in SCHEMES for d in range(*E13_ALPHA_RANGES[n])]
    return pd.DataFrame(rows, columns=DKEY)


def _keys(df: pd.DataFrame) -> set[tuple[str, str, int]]:
    if df.empty:
        return set()
    return {(str(a), str(b), int(c)) for a, b, c in df[DKEY].drop_duplicates().itertuples(index=False)}


def block_status(present: dict[str, set[tuple[str, str, int]]]) -> pd.DataFrame:
    """Blocks of make_jobs --phase e13_alpha with fewer deployments present than they hold.

    Args:
        present: driver -> deployments present in the files read (whatever the directory names).

    Returns:
        driver, block, n_expected, n_present for the blocks that are missing or partial.
    """
    rows = []
    for j in make_e13_alpha_jobs():
        want = {(j.dataset, j.scheme, d) for d in range(j.start, j.end)}
        n = len(want & present.get(j.driver, set()))
        if n < len(want):
            rows.append({"driver": j.driver, "block": j.block, "n_expected": len(want), "n_present": n})
    cols = ["driver", "block", "n_expected", "n_present"]
    out = pd.DataFrame(rows, columns=cols)
    if out.empty:
        return out
    rank = {d: k for k, d in enumerate(DRIVERS)}
    return out.sort_values(["driver", "block"], key=lambda c: c.map(rank) if c.name == "driver" else c,
                           ignore_index=True)


# ----------------------------------------------------------------------------- reading


def chunk_dirs(root: Path, need: str, cells: Sequence[tuple[str, str]] | None = None) -> list[Path]:
    """Output directories under root (root itself or its immediate subdirectories) that hold the file need.

    A subdirectory named <dataset>_<scheme>_<a>_<b> is skipped when its dataset is outside the batch, its range does
    not overlap E13_ALPHA_RANGES, or (cells given) its dataset and scheme are not one of the cells; other names are
    kept (their rows are filtered later).

    Args:
        root: Output directory or parent.
        need: File that marks an output directory (targets.csv or metrics.csv).
        cells: Optional (dataset, scheme) filter.

    Returns:
        Sorted directories.
    """
    if (root / need).is_file():
        return [root]
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.iterdir()):
        if not (p.is_dir() and (p / need).is_file()):
            continue
        m = _DIR_RE.match(p.name)
        if m is not None:
            name, scheme = m["name"], m["scheme"]
            if name not in E13_ALPHA_RANGES:
                continue
            a, b = E13_ALPHA_RANGES[name]
            if not (int(m["a"]) < b and int(m["b"]) > a):
                continue
            if cells is not None and (name, scheme) not in set(cells):
                continue
        out.append(p)
    return out


def _restrict(df: pd.DataFrame, batch: pd.DataFrame) -> pd.DataFrame:
    """Rows whose deployment is in batch (DKEY)."""
    if df.empty:
        return df
    df = df.assign(deploy=df["deploy"].astype(np.int64), dataset=df["dataset"].astype(str),
                   scheme=df["scheme"].astype(str))
    return df.merge(batch[DKEY], on=DKEY, how="inner")


def read_ours(root: Path, batch: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    """targets.csv rows of OURS_VARIANTS and the slopes of deploy.csv, restricted to the batch.

    Returns:
        (targets, slopes DKEY + b{1,2,3}_{krg,lr}, directories read); a deployment found twice keeps the first.
    """
    dirs = chunk_dirs(root, "targets.csv")
    tabs, deps = [], []
    bcols = [f"b{j}_{b}" for b in BASES for j in (1, 2, 3)]
    for d in dirs:
        t = pd.read_csv(d / "targets.csv")
        tabs.append(_restrict(t[t["variant"].isin(OURS_VARIANTS)], batch))
        if (d / "deploy.csv").is_file():
            dep = pd.read_csv(d / "deploy.csv", usecols=lambda c: c in {*DKEY, *bcols})
            deps.append(_restrict(dep, batch))
    t = pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame(columns=[*KEY, "base", "variant"])
    t = t.drop_duplicates([*KEY, "base", "variant"]).reset_index(drop=True)
    dep = pd.concat(deps, ignore_index=True) if deps else pd.DataFrame(columns=[*DKEY, *bcols])
    return t, dep.drop_duplicates(DKEY).reset_index(drop=True), dirs


def read_opp(root: Path, kind: str, batch: pd.DataFrame,
             cells: Sequence[tuple[str, str]] | None = None) -> tuple[pd.DataFrame, list[Path]]:
    """Per-deployment rows (e11_vs_opponents.opponent_frame) of one opponent driver, restricted to the batch.

    A gp row (own centre) is kept once, with base "gp".

    Returns:
        (rows in vo.COLUMNS, directories read).
    """
    dirs = chunk_dirs(root, "metrics.csv", cells)
    if not dirs:
        return pd.DataFrame(columns=vo.COLUMNS), dirs
    g = er.read_group(kind, dirs)
    if g.metrics.empty:
        return pd.DataFrame(columns=vo.COLUMNS), dirs
    f = vo.opponent_frame(g.metrics, "e7" if kind == "cheap" else "heavy")
    f = f[~((f["predictor"] == OWN_CENTRE) & (f["base"] != BASES[0]))].copy()
    f.loc[f["predictor"] == OWN_CENTRE, "base"] = OWN_CENTRE
    return _restrict(f, batch).reset_index(drop=True), dirs


# ----------------------------------------------------------------------------- items


def d1_inputs(geo: pd.DataFrame, gdep: pd.DataFrame, slopes90: pd.DataFrame, t90: pd.DataFrame,
              t95: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Target table (KEY, base, delta, cov/n at both levels) and per-deployment widths of SCP-b (readings R1, R2, R4).

    Returns:
        (targets, widths DKEY + base, w90, w95, log_ratio, checks lines).
    """
    idx = edi.add_indices(geo, gdep, slopes90)[[*KEY, "base", "delta_loo"]].rename(columns={"delta_loo": "delta"})
    cols = [*KEY, "base", "cov", "n_pairs", "width"]
    a = t90[t90["variant"] == SCPB][cols]
    b = t95[t95["variant"] == SCPB][cols]
    m = idx.merge(a, on=[*KEY, "base"], how="inner").merge(b, on=[*KEY, "base"], how="inner", suffixes=("90", "95"))
    n90 = len(idx.merge(a[[*KEY, "base"]]))
    chk = [(f"- D1 targets (one row per predictor): with Δ {len(idx)}, of these with a 90% SCP-b row {n90}, with "
            f"both levels {len(m)} (these are the ones that enter the deciles).")]
    w = []
    for lv, src in (("90", a), ("95", b)):
        src = src.merge(m[[*DKEY, "base"]].drop_duplicates(), on=[*DKEY, "base"])
        g = src.groupby([*DKEY, "base"], sort=False)["width"]
        s = g.median().rename(f"w{lv}").to_frame()
        s[f"nconst{lv}"] = g.nunique(dropna=False) > 1
        w.append(s)
    wd = w[0].join(w[1], how="inner").reset_index()
    with np.errstate(divide="ignore", invalid="ignore"):
        wd["log_ratio"] = np.log(wd["w95"].to_numpy(dtype=np.float64) / wd["w90"].to_numpy(dtype=np.float64))
    n_nc = int((wd["nconst90"] | wd["nconst95"]).sum())
    chk.append(f"- SCP-b width: {len(wd)} deployment × predictor pairs, of which {n_nc} with unequal target widths "
               f"within the deployment (median taken); log ratio ±inf in {int(np.isinf(wd['log_ratio']).sum())}, NaN "
               f"in {int(np.isnan(wd['log_ratio']).sum())}.")
    return m, wd.drop(columns=["nconst90", "nconst95"]), chk


def run_d1(m: pd.DataFrame, wd: pd.DataFrame, base: str) -> tuple[pd.DataFrame, dict[str, float], int]:
    """D1 for one base.

    Returns:
        (decile table, errors plus gamma and n_gamma, number of deployments).
    """
    g = m[m["base"] == base]
    w = wd[wd["base"] == base]
    gamma, n_g = gamma_median(w["log_ratio"].to_numpy())
    if g.empty:
        return pd.DataFrame(), {"gamma": gamma, "n_gamma": float(n_g), **d1_errors(pd.DataFrame({"counted": []}))}, 0
    curve = decile_curve(g["delta"].to_numpy(), g["cov90"].to_numpy(), g["n_pairs90"].to_numpy(),
                         g["cov95"].to_numpy(), g["n_pairs95"].to_numpy())
    tab = d1_table(curve, gamma)
    err = {"gamma": gamma, "n_gamma": float(n_g), **d1_errors(tab)}
    return tab, err, len(g[DKEY].drop_duplicates())


def _summ(rows: pd.DataFrame, m: vo.Method, alpha: float) -> ear.AlphaSummary | None:
    return ear.summarize(rows, m, alpha) if len(rows) else None


def cell_rows(f95: pd.DataFrame, f90: pd.DataFrame, cells: Sequence[tuple[str, str]], methods: Sequence[str],
              item: str, n_expected: dict[tuple[str, str], int]) -> tuple[pd.DataFrame, list[str]]:
    """One row per method x score x predictor present at 95% in each cell (D2, D4).

    Returns:
        (rows: item, dataset, scheme, base, method, score, predictor, n_dep, n_expected, cov95, lo95, hi95,
        nominal95, inf95, cov90, n90, complete; names of methods absent from a cell).
    """
    out, absent = [], []
    for ds, sc in cells:
        s95 = f95[(f95["dataset"] == ds) & (f95["scheme"] == sc) & f95["method"].isin(list(methods))]
        s90 = f90[(f90["dataset"] == ds) & (f90["scheme"] == sc)]
        absent += [f"{ds} {sc}: {x}" for x in methods if x not in set(s95["method"])]
        for mth in vo.methods_of(s95):
            r95 = vo.rows_of(s95, mth)
            base = str(r95["base"].iloc[0])
            s = _summ(r95, mth, ALPHA_A05)
            r90 = vo.rows_of(s90[s90["base"] == base], mth)
            r90 = r90[r90["deploy"].isin(r95["deploy"])]
            s9 = _summ(r90, mth, ALPHA_A10)
            ne = n_expected[(ds, sc)]
            out.append({"item": item, "dataset": ds, "scheme": sc, "base": base, "method": mth.method,
                        "score": mth.score, "predictor": mth.predictor, "n_dep": s.n if s else 0, "n_expected": ne,
                        "cov95": s.cov.mean if s else np.nan, "lo95": s.cov.lo if s else np.nan,
                        "hi95": s.cov.hi if s else np.nan, "nominal95": bool(s.nominal) if s else False,
                        "inf95": s.inf if s else np.nan,
                        "cov90": s9.cov.mean if s9 else np.nan, "n90": s9.n if s9 else 0,
                        "complete": bool(s is not None and s.n >= ne)})
    return pd.DataFrame(out), absent


def run_d3(f95: pd.DataFrame, f90: pd.DataFrame, n_expected: dict[tuple[str, str], int]) -> pd.DataFrame:
    """gam_nt_global in the 24 cells and NREL-AL isolated (fixed cells; a cell without rows is listed with n 0)."""
    m = vo.Method("e11", MAIN, "abs", "")
    cells = [(d, s) for d in D3_DATASETS for s in SCHEMES] + [D3_EXTRA]
    out = []
    for ds, sc in cells:
        for base in BASES:
            mb = vo.Method("e11", MAIN, "abs", base)
            sub = f95[(f95["dataset"] == ds) & (f95["scheme"] == sc)]
            r95 = vo.rows_of(sub, mb)
            s = _summ(r95, mb, ALPHA_A05)
            sub9 = f90[(f90["dataset"] == ds) & (f90["scheme"] == sc)]
            r90 = vo.rows_of(sub9, mb)
            r90 = r90[r90["deploy"].isin(r95["deploy"])]
            s9 = _summ(r90, mb, ALPHA_A10)
            ne = n_expected.get((ds, sc), 0)
            out.append({"item": "D3" if ds in D3_DATASETS else "D3-NREL", "dataset": ds, "scheme": sc, "base": base,
                        "method": m.method, "n_dep": s.n if s else 0, "n_expected": ne,
                        "cov95": s.cov.mean if s else np.nan, "lo95": s.cov.lo if s else np.nan,
                        "hi95": s.cov.hi if s else np.nan, "nominal95": bool(s.nominal) if s else False,
                        "inf95": s.inf if s else np.nan,
                        "cov90": s9.cov.mean if s9 else np.nan, "n90": s9.n if s9 else 0,
                        "complete": bool(s is not None and s.n >= ne)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- report


def _pct(x: float) -> str:
    return "—" if not np.isfinite(x) else f"{100.0 * x:.1f}"


def _f(x: float, spec: str = "+.2f") -> str:
    return "—" if not np.isfinite(x) else format(x, spec)


def _md(df: pd.DataFrame, fmt: dict[str, str]) -> str:
    """Markdown table; fmt: column -> 'pct', 'bool' or a format spec."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v, f = r[c], fmt.get(c)
            if f == "bool":
                cells.append("yes" if bool(v) else "no")
            elif f is None or isinstance(v, str) or pd.isna(v):
                cells.append("—" if (not isinstance(v, str) and pd.isna(v)) else str(v))
            elif f == "pct":
                cells.append(_pct(float(v)))
            else:
                cells.append(format(float(v), f))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


ROW_FMT = {"cov95": "pct", "lo95": "pct", "hi95": "pct", "inf95": "pct", "cov90": "pct", "nominal95": "bool", "complete": "bool"}
D1_FMT = {"lo": "+.3f", "hi": "+.3f", "delta_mean": "+.3f", "cov90": "pct", "cov95": "pct", "delta_shift": "+.3f",
          "pred_shift": "pct", "counted": "bool", "err_shift_pp": "+.2f", "pred_naive": "pct", "err_naive_pp": "+.2f"}


def _incomplete(flag: bool) -> str:
    return " (incomplete)" if flag else ""


def d1_lines(base: str, tab: pd.DataFrame, err: dict[str, float], n_dep: int, n_exp: int, judge: bool) -> list[str]:
    """Markdown of D1 for one base."""
    head = f"### D1 · {base.upper()} predictor" + (" (for the verdict)" if judge else " (report only, not judged)")
    s = [head, "",
         (f"- Deployments {n_dep} / {n_exp}{_incomplete(n_dep < n_exp)}; γ = median over deployments of log(95% "
          f"width / 90% width) = {_f(err['gamma'], '.4f')} ({int(err['n_gamma'])} deployments)."),
         (f"- Parts counted {int(err['n_counted'])}: shift-law mean absolute error {_f(err['mae_shift'], '.2f')} percentage points, mean signed "
          f"error {_f(err['bias_shift'])}; naive rule mean absolute error {_f(err['mae_naive'], '.2f')}, signed {_f(err['bias_naive'])}.")]
    if judge:
        v, better = d1_verdict(err)
        s.append(f"- **Verdict: {v}**{_incomplete(n_dep < n_exp)} (bounds: mean absolute error ≤ {D1_MAE_MAX_PP} and mean "
                 f"signed error within ±{D1_BIAS_MAX_PP}); shift-law error not larger than the naive rule: **{better}**.")
    if not tab.empty:
        s += ["", _md(tab, D1_FMT)]
    return [*s, ""]


def range_verdict(rows: pd.DataFrame, bounds: tuple[float, float]) -> tuple[str, list[str]]:
    """Every row in bounds? (verdict, rows outside)."""
    if rows.empty:
        return "undetermined (no result)", []
    ok = rows["cov95"].map(lambda x: in_range(float(x), bounds))
    bad = [f"{r.method} · {r.score} · {r.base} ({r.dataset} {r.scheme}) {_pct(r.cov95)}%" for r in
           rows[~ok].itertuples(index=False)]
    return ("holds" if not bad else "fails"), bad


def build_report(ctx: dict[str, Any]) -> tuple[list[str], pd.DataFrame]:
    """Markdown lines and the long CSV table."""
    s = ["# E13-D predictions against outcomes (D1–D4 of plan/E13_design.md 10.1)", "", *ctx["header"], "", "## 0. What was read, what is missing", "",
         *ctx["read"], "", *ctx["checks"], ""]
    blocks = ctx["blocks"]
    if blocks.empty:
        s += ["- Missing blocks: none (all blocks of make_jobs --phase e13_alpha are present).", ""]
    else:
        s += [f"- Missing or incomplete blocks: {len(blocks)} (n_present = number of deployments read):", "", _md(blocks, {}), ""]
    s += ["## 1. Conclusions", "", *ctx["verdicts"], ""]
    s += ["## 2. D1 shift law (SCP-b = `loo_global_sc`)", ""]
    for base in BASES:
        tab, err, n_dep = ctx["d1"][base]
        s += d1_lines(base, tab, err, n_dep, ctx["n_batch"], base == BASES[0])
    s += [("Columns: bounds lo, hi of the Δ deciles (right-closed), mean Δ, "
           "log-weighted target coverage at 90% and 95% (%), Δ_j − γ, shift-law "
           "prediction C90(Δ_j − γ) (not extrapolated beyond the ends of the "
           "polyline, not counted), error = prediction − measured (percentage "
           "points), naive prediction 95% − (90% − C90(Δ_j))."), ""]
    for title, key in (("## 3. D2 magnitude (residual pooling or weighting class, nominal 95%, expected 76–88%)", "d2"),
                       ("## 4. D3 main method `gam_nt_global` (95% criterion: mean ≥ 94% and t-interval upper end ≥ 95%)", "d3"),
                       ("## 5. D4 SW-snap (expected 93–97%)", "d4sw"),
                       ("## 6. D4 `loo_t_sc` (expected not nominal, 86–93%)", "d4lt")):
        df = ctx[key]
        s += [title, "", _md(df.drop(columns=["item"]), ROW_FMT) if len(df) else "No result.", ""]
    s += [("Table columns: n_dep number of deployments at 95%, n_expected number of deployments expected in this cell; "
           "cov95, lo95, hi95 mean of the pooled deployment coverage at 95% and its t 95% interval; nominal95 by the 95% "
           "criterion; inf95 mean over deployments of the unbounded pairs at 95% (our variants: pairs of unbounded targets) "
           "(%, unbounded counts as covering); cov90, n90 mean of the same deployments at 90% (reference only); complete "
           "whether the deployments are complete."), ""]
    s += ["## 7. Readings (where 10.1 is not explicit, the plainest reading is taken)", "", *[f"- {r}" for r in READINGS], ""]
    s += ["## Appendix: directories read", "", *ctx["dirs"], ""]
    parts = []
    for base in BASES:
        tab, err, _n = ctx["d1"][base]
        if len(tab):
            parts.append(tab.assign(item="D1", base=base, gamma=err["gamma"]))
    parts += [ctx[k] for k in ("d2", "d3", "d4sw", "d4lt") if len(ctx[k])]
    csv = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
    if len(csv):
        csv = csv[["item", *[c for c in csv.columns if c != "item"]]]
    return s, csv


def _readings(doc: str) -> tuple[str, ...]:
    """The readings R1..R9 of the module docstring, one string each (wrapped lines joined)."""
    out: list[str] = []
    for line in doc.split("\n"):
        s = line.strip()
        if re.match(r"^R\d\s", s):
            out.append(s)
        elif out and s and line.startswith("    ") and not out[-1].endswith("\n"):
            out[-1] += " " + s
        elif out and not s:
            out[-1] += "\n"
    return tuple(" ".join(x.split()) for x in out)


READINGS: tuple[str, ...] = _readings(__doc__ or "")


def verdict_lines(ctx: dict[str, Any]) -> list[str]:
    """The four conclusions."""
    out = []
    _tab, err, n_dep = ctx["d1"]["krg"]
    v, better = d1_verdict(err)
    out.append(f"- **D1 (KRG): {v}**{_incomplete(n_dep < ctx['n_batch'])}; mean absolute error {_f(err['mae_shift'], '.2f')}, signed "
               f"{_f(err['bias_shift'])} percentage points ({int(err['n_counted'])} parts counted, γ = {_f(err['gamma'], '.4f')}); shift-law "
               f"error not larger than the naive rule ({_f(err['mae_naive'], '.2f')}): {better}. LR is report only, not judged; see section 2.")
    d2 = ctx["d2"]
    v2, bad2 = range_verdict(d2, D2_RANGE)
    inc2 = bool(len(d2) and not d2["complete"].all()) or bool(ctx["d2_absent"])
    n_in = int(d2["cov95"].map(lambda x: in_range(float(x), D2_RANGE)).sum()) if len(d2) else 0
    out.append(f"- **D2: {v2}**{_incomplete(inc2)}; {n_in} / {len(d2)} rows within 76–88%"
               + (f"; outside: {'; '.join(bad2)}" if bad2 else "") +
               (f"; not in the output of this run: {', '.join(ctx['d2_absent'])}" if ctx["d2_absent"] else "") + ".")
    d3 = ctx["d3"]
    main = d3[d3["item"] == "D3"]
    n_nom = int(main["nominal95"].sum())
    fails = [f"{r.dataset} {r.scheme} {r.base}" for r in main[~main["nominal95"]].itertuples(index=False)]
    inc3 = bool(not main["complete"].all())
    out.append(f"- **D3: {n_nom} / {len(main)} cells nominal → {d3_tier(n_nom)}**{_incomplete(inc3)}"
               + (f"; cells not nominal: {', '.join(fails)}" if fails else "") + ".")
    nrel = d3[d3["item"] == "D3-NREL"]
    nn = [f"{r.base} {'nominal' if r.nominal95 else 'not nominal'} ({_pct(r.cov95)}%)" for r in nrel.itertuples(index=False)]
    if nrel.empty or not nrel["n_dep"].gt(0).all():
        hold_txt = "undetermined (missing results)"
    else:
        hold_txt = "holds" if not nrel["nominal95"].any() else "fails"
    out.append(f"- D3 addendum: NREL-AL isolated {', '.join(nn)} → 'still not nominal' "
               f"{hold_txt}{_incomplete(bool(not nrel['complete'].all()))}.")
    sw = ctx["d4sw"]
    v4, bad4 = range_verdict(sw, D4_SW_RANGE)
    out.append(f"- **D4 SW-snap: {v4}**{_incomplete(bool(len(sw) and not sw['complete'].all()) or bool(ctx['sw_absent']))}"
               + (f"; outside 93–97%: {'; '.join(bad4)}" if bad4 else "")
               + (f"; not in the output of this run: {', '.join(ctx['sw_absent'])}" if ctx["sw_absent"] else "") + ".")
    lt = ctx["d4lt"]
    if lt.empty:
        out.append("- **D4 `loo_t_sc`: undetermined (no result)**.")
    else:
        ok = lt.apply(lambda r: (not r["nominal95"]) and in_range(float(r["cov95"]), D4_LOOT_RANGE), axis=1)
        bad = [f"{r.base} ({r.dataset} {r.scheme}) {_pct(r.cov95)}%{', nominal' if r.nominal95 else ''}"
               for r in lt[~ok].itertuples(index=False)]
        out.append(f"- **D4 `loo_t_sc`: {'holds' if ok.all() else 'fails'}**{_incomplete(not lt['complete'].all())}"
                   + (f"; not as predicted: {'; '.join(bad)}" if bad else "") + ".")
    return out


# ----------------------------------------------------------------------------- main


def _missing_lines(label: str, expected: set[tuple[str, str, int]], present: set[tuple[str, str, int]]) -> str:
    miss = sorted(expected - present)
    if not miss:
        return f"- {label}: {len(expected & present)} / {len(expected)} deployments, complete."
    by: dict[tuple[str, str], list[int]] = {}
    for d, s, i in miss:
        by.setdefault((d, s), []).append(i)
    txt = "; ".join(f"{d} {s} {len(v)} ({v[0]}–{v[-1]})" for (d, s), v in by.items())
    return f"- {label}: {len(expected & present)} / {len(expected)} deployments; {len(miss)} missing: {txt}."


def run_check(args: argparse.Namespace, argv: list[str] | None) -> int:
    """The check subcommand.

    Returns:
        0 (the verdicts are in the report).
    """
    t0 = time.perf_counter()
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    batch = expected_deploys()
    exp = _keys(batch)
    a05 = {d: getattr(args, f"a05_{d}") or args.a05_root / d for d in DRIVERS}
    t90, slopes90, dirs90 = read_ours(args.a10_ours, batch)
    t95, _s95, dirs95 = read_ours(a05["ours"], batch)
    opp95, opp90, dirs_o = [], [], {}
    for kind in ("cheap", "heavy"):
        f, d = read_opp(a05[kind], kind, batch)
        opp95.append(f)
        dirs_o[f"95% {kind}"] = (a05[kind], d)
        f, d = read_opp(getattr(args, f"a10_{kind}"), kind, batch, GAP_CELLS)
        opp90.append(f)
        dirs_o[f"90% {kind}"] = (getattr(args, f"a10_{kind}"), d)
    present = {"ours": _keys(t95), "cheap": _keys(opp95[0]), "heavy": _keys(opp95[1])}
    blocks = block_status(present)
    geo = _restrict(pd.read_csv(args.cache_dir / "geometry_targets.csv"), batch)
    gdep = _restrict(pd.read_csv(args.cache_dir / "geometry_deploy.csv"), batch)
    m, wd, chk = d1_inputs(geo, gdep, slopes90, t90, t95)
    d1 = {b: run_d1(m, wd, b) for b in BASES}
    f95_ours = vo.e11_frame(t95, OURS_VARIANTS)
    f90_ours = vo.e11_frame(t90, OURS_VARIANTS)
    f95_opp = pd.concat([f for f in opp95 if len(f)], ignore_index=True) if any(len(f) for f in opp95) \
        else pd.DataFrame(columns=vo.COLUMNS)
    f90_opp = pd.concat([f for f in opp90 if len(f)], ignore_index=True) if any(len(f) for f in opp90) \
        else pd.DataFrame(columns=vo.COLUMNS)
    n_exp = {(str(a), str(b)): int(n) for (a, b), n in batch.groupby(["dataset", "scheme"]).size().items()}
    d2, d2_absent = cell_rows(f95_opp, f90_opp, GAP_CELLS, CLASS1, "D2", n_exp)
    d4sw, sw_absent = cell_rows(f95_opp, f90_opp, GAP_CELLS, SW_SNAP, "D4-SW", n_exp)
    d4lt, _lt_absent = cell_rows(f95_ours, f90_ours, GAP_CELLS, (LOOT,), "D4-loo_t_sc", n_exp)
    d3 = run_d3(f95_ours, f90_ours, n_exp)
    cmd = " ".join(shlex.quote(a) for a in (sys.argv if argv is None else ["code/e13_alpha_predcheck.py", *argv]))
    ctx: dict[str, Any] = {
        "header": [f"- Generated: {started} (took {time.perf_counter() - t0:.0f} s).", f"- Command: `{cmd}`",
                   "- The predictions and bounds are fixed as written in `plan/E13_design.md` 10.1; the script has no adjustable choices; readings in section 7."],
        "read": [(f"- 90% ours: `{args.a10_ours}` ({len(dirs90)} directories, {', '.join(OURS_VARIANTS)} of "
                  f"targets.csv, slopes of deploy.csv); 95% ours: `{a05['ours']}` ({len(dirs95)} directories)."),
                 *[(f"- {k}: `{p}` ({len(d)} directories, metrics.csv)"
                    + (", only aqi437, aqs_pm25 cluster read" if k.startswith("90") else "") + ".")
                   for k, (p, d) in dirs_o.items()],
                 f"- Geometric cache: `{args.cache_dir}` (geometry_targets.csv, geometry_deploy.csv).",
                 ("- This batch of deployments: make_jobs.E13_ALPHA_RANGES (" + ", ".join(f"{n} {a}–{b - 1}" for n, (a, b) in
                                                                   E13_ALPHA_RANGES.items())
                  + f") × three hold-outs, {len(exp)} in all."),
                 _missing_lines("95% ours", exp, present["ours"]), _missing_lines("95% cheap group", exp, present["cheap"]),
                 _missing_lines("95% heavy group (snap, jx)", exp, present["heavy"]),
                 _missing_lines("90% ours (same batch)", exp, _keys(t90)),
                 _missing_lines("geometric cache (same batch)", exp, _keys(gdep))],
        "checks": chk, "blocks": blocks, "n_batch": len(exp), "d1": d1, "d2": d2, "d2_absent": d2_absent,
        "d3": d3, "d4sw": d4sw, "sw_absent": sw_absent, "d4lt": d4lt,
        "dirs": [f"- {lab}: " + ", ".join(p.name for p in d) for lab, d in
                 (("90% ours", dirs90), ("95% ours", dirs95), *((k, d) for k, (_p, d) in dirs_o.items()))],
    }
    ctx["verdicts"] = verdict_lines(ctx)
    lines, csv = build_report(ctx)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv.to_csv(args.out.with_suffix(".csv"), index=False)
    logger.info("wrote %s and %s in %.1f s", args.out, args.out.with_suffix(".csv"), time.perf_counter() - t0)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point (subcommand check).

    Args:
        argv: Arguments (default sys.argv[1:]).

    Returns:
        Exit status.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="D1-D4 of plan/E13_design.md 10.1")
    c.add_argument("--a10-ours", type=Path, default=Path("runs/e12_ours"))
    c.add_argument("--a10-cheap", type=Path, default=Path("runs/e12_cheap"))
    c.add_argument("--a10-heavy", type=Path, default=Path("runs/e12_heavy"))
    c.add_argument("--a05-root", type=Path, default=Path("runs/e13_alpha"))
    for d in DRIVERS:
        c.add_argument(f"--a05-{d}", type=Path, default=None, help=f"default <a05-root>/{d}")
    c.add_argument("--cache-dir", "--cache", dest="cache_dir", type=Path,
                   default=Path("runs/_e12_deficit_20261111_224951"))
    c.add_argument("--out", type=Path, default=Path("evidence/E13_alpha_predcheck.md"))
    args = ap.parse_args(argv)
    return run_check(args, argv)


if __name__ == "__main__":
    sys.exit(main())
