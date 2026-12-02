"""E12 deficit index vs every opponent: does the label-free index predict the coverage gap of each method?

Reads stored outputs only (no experiment, no geometry is recomputed):
* the cache of code/e12_deficit_index.py (geometry_targets.csv, geometry_deploy.csv) and the slopes of
  runs/e12_ours/*/deploy.csv, combined by e12_deficit_index.add_indices into delta_loo = b.(z_v - z-bar_LOO) per target
  and base; the deployment index is the simple mean over the deployment's targets (as in e12_deficit_index);
* runs/e12_cheap and runs/e12_heavy metrics.csv (columns dataset, scheme, deploy, predictor, method, score, cov,
  share_pairs_inf only), merged with uk_e7_report.merge_frames; cov is the deployment pooled coverage;
* runs/e12_ours targets.csv of gam_nt_global, t_gbm, loo_global_sc, loo_t_sc, deployment coverage by
  e11_dev.per_deploy_metrics.

Deployments: cloud/make_jobs.E12_OURS_RANGES (those of the cache). Bases krg and lr; an opponent with its own centre
(predictor gp, the SW family) is paired with the index of both bases and listed under each. Opponents: OPPONENTS.

Outputs: the report (--out) and the cell table (--cells-csv; one row per opponent x base x dataset x scheme).

Run (from the project root; one process):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -I code/e12_deficit_opponents.py \
    --out evidence/E12_deficit_opponents.md --cells-csv evidence/E12_deficit_opponents_cells.csv
"""

from __future__ import annotations

import argparse
import logging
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

import e11_dev as e11
import e12_deficit_index as edi
import e12_density as ed
import uk_e7_report as er
from make_jobs import E12_OURS_RANGES

__all__ = ["OPPONENTS", "attach_delta", "bin_table", "cell_stats", "cell_table", "deploy_stats", "inf_flags",
           "linfit", "main", "read_opponents"]

logger = logging.getLogger(__name__)

CHEAP: tuple[str, ...] = ("scp_a", "scp_b", "scp_c", "geocp_alg1", "geocp_atom", "omnist", "clustercp", "cpmda_radius")
HEAVY: tuple[str, ...] = ("condconf", "lscp_jx", "lscp_jx_dist", "sw_snap_local", "sw_snap_global", "gscp_snap_global",
                          "slscp_snap_global", "naive_snap", "sw_pool_local")
OPPONENTS: tuple[str, ...] = (*CHEAP, *HEAVY)
OURS: tuple[str, ...] = ("gam_nt_global", "t_gbm", "loo_global_sc", "loo_t_sc")
BASES: tuple[str, ...] = edi.BASES
OWN_CENTRE = er.SNAP_PREDICTOR  # "gp"
ENV: tuple[str, ...] = edi.ENV_DATASETS
DATASETS: tuple[str, ...] = tuple(E12_OURS_RANGES)
SCHEMES: tuple[str, ...] = edi.SCHEMES
DKEY = edi.DKEY
OKEY = ["group", "method", "score", "predictor", "base"]
METRIC_COLS = [*er.METRIC_KEY, "cov", "share_pairs_inf"]
NOMINAL = edi.NOMINAL
INF_FLAG = 0.05
N_BINS = 5


# ----------------------------------------------------------------------------- reading


def _in_ranges(df: pd.DataFrame) -> pd.Series:
    """Rows whose deployment lies in E12_OURS_RANGES."""
    lo = df["dataset"].map(lambda n: E12_OURS_RANGES.get(n, (0, 0))[0])
    hi = df["dataset"].map(lambda n: E12_OURS_RANGES.get(n, (0, 0))[1])
    return (df["deploy"] >= lo) & (df["deploy"] < hi)


def read_opponents(roots: Sequence[Path], group: str, methods: Sequence[str]) -> pd.DataFrame:
    """Deployment rows of the opponents in metrics.csv under the given roots.

    Args:
        roots: Output directories or their parents.
        group: Label (cheap / heavy).
        methods: Methods to keep.

    Returns:
        OKEY + DKEY + cov, inf (share_pairs_inf); predictors krg, lr and gp; a gp row appears once per base.
    """
    dirs, _skipped = er.discover_run_dirs([Path(r) for r in roots])
    parts = []
    for d in dirs:
        m = er._read_csv(d / "metrics.csv", er.METRIC_KEY, usecols=lambda c: c in METRIC_COLS)
        if m.empty:
            continue
        m = m[m["method"].isin(list(methods)) & m["predictor"].isin([*BASES, OWN_CENTRE])]
        parts.append(m[_in_ranges(m)])
    logger.info("%s: %d directories read", group, len(dirs))
    if not parts:
        return pd.DataFrame(columns=[*OKEY, *DKEY, "cov", "inf"])
    m = er.merge_frames(parts, er.METRIC_KEY, f"{group} metrics.csv").rename(columns={"share_pairs_inf": "inf"})
    m["group"] = group
    own = m[m["predictor"] != OWN_CENTRE].assign(base=lambda d: d["predictor"])
    gp = [m[m["predictor"] == OWN_CENTRE].assign(base=b) for b in BASES]
    out = pd.concat([own, *gp], ignore_index=True)
    return out[[*OKEY, *DKEY, "cov", "inf"]].reset_index(drop=True)


def read_ours(e12_dir: Path, datasets: list[str]) -> pd.DataFrame:
    """Deployment coverage of OURS (e11_dev.per_deploy_metrics) in the layout of read_opponents (inf: share of targets)."""
    res = ed.read_targets(e12_dir, datasets, list(e11.TARGET_COLUMNS), OURS)
    pdm = e11.per_deploy_metrics(res)
    return pd.DataFrame({"group": "ours", "method": pdm["variant"], "score": "abs", "predictor": pdm["base"],
                         "base": pdm["base"], "dataset": pdm["dataset"], "scheme": pdm["scheme"],
                         "deploy": pdm["deploy"].astype(np.int64), "cov": pdm["cov"], "inf": pdm["inf"]})


def deploy_delta(cache: Path, e12_dir: Path) -> pd.DataFrame:
    """Deployment mean of delta_loo per base from the e12_deficit_index cache.

    Returns:
        DKEY + base, delta, n_tgt.
    """
    geo = pd.read_csv(cache / "geometry_targets.csv")
    gdep = pd.read_csv(cache / "geometry_deploy.csv")
    datasets = [n for n in DATASETS if (geo["dataset"] == n).any()]
    slopes = edi.read_deploy(e12_dir, datasets)
    idx = edi.add_indices(geo, gdep, slopes)
    g = idx.groupby([*DKEY, "base"], sort=False)["delta_loo"].agg(["mean", "size"]).reset_index()
    return g.rename(columns={"mean": "delta", "size": "n_tgt"})


# ----------------------------------------------------------------------------- statistics


def linfit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, int]:
    """Least-squares line y = a + s x over the pairs where neither value is NaN.

    Returns:
        (slope s, intercept a, R^2, n); NaN below 3 pairs or without spread in x.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, n = x[ok], y[ok], int(ok.sum())
    sxx = float(((x - x.mean()) ** 2).sum()) if n else 0.0
    if n < 3 or sxx == 0.0:
        return float("nan"), float("nan"), float("nan"), n
    s = float(((x - x.mean()) * (y - y.mean())).sum() / sxx)
    a = float(y.mean() - s * x.mean())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - a - s * x) ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    return s, a, r2, n


def attach_delta(frame: pd.DataFrame, delta: pd.DataFrame) -> pd.DataFrame:
    """Inner join of deployment rows with the deployment index (on DKEY + base)."""
    return frame.merge(delta[[*DKEY, "base", "delta"]], on=[*DKEY, "base"], how="inner")


def deploy_stats(m: pd.DataFrame) -> pd.DataFrame:
    """Spearman(deployment delta, deployment cov) pooled over ENV and within every dataset, per OKEY."""
    rows = []
    for k, g in m.groupby(OKEY, sort=False):
        row: dict[str, Any] = dict(zip(OKEY, k, strict=True))
        env = g[g["dataset"].isin(ENV)]
        row["rho_dep_env"], _p, row["n_dep_env"] = edi.spearman(env["delta"].to_numpy(), env["cov"].to_numpy())
        for n in DATASETS:
            s = g[g["dataset"] == n]
            row[f"rho_{n}"], _p, row[f"n_{n}"] = edi.spearman(s["delta"].to_numpy(), s["cov"].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def cell_table(m: pd.DataFrame) -> pd.DataFrame:
    """Per OKEY x dataset x scheme: deployments, mean delta, mean cov, gap 90 - cov (pp), mean inf."""
    g = m.groupby([*OKEY, "dataset", "scheme"], sort=False)
    c = g.agg(n_dep=("cov", "size"), delta=("delta", "mean"), cov=("cov", "mean"), inf=("inf", "mean")).reset_index()
    c["gap_pp"] = 100.0 * (NOMINAL - c["cov"])
    order = {**{n: k for k, n in enumerate(DATASETS)}, **{s: k for k, s in enumerate(SCHEMES)}}
    return c.sort_values([*OKEY, "dataset", "scheme"], key=lambda s: s.map(order) if s.name in ("dataset", "scheme")
                         else s).reset_index(drop=True)


def cell_stats(cells: pd.DataFrame) -> pd.DataFrame:
    """Across cells per OKEY: Spearman(delta, gap) over the ENV cells and over all cells; line gap_pp ~ delta (ENV)."""
    rows = []
    for k, g in cells.groupby(OKEY, sort=False):
        row: dict[str, Any] = dict(zip(OKEY, k, strict=True))
        env = g[g["dataset"].isin(ENV)]
        row["rho_cell_env"], _p, row["n_cell_env"] = edi.spearman(env["delta"].to_numpy(), env["gap_pp"].to_numpy())
        row["rho_cell_all"], _p, row["n_cell_all"] = edi.spearman(g["delta"].to_numpy(), g["gap_pp"].to_numpy())
        row["slope_pp"], row["icpt_pp"], row["r2"], _n = linfit(env["delta"].to_numpy(), env["gap_pp"].to_numpy())
        row["cov_env"] = float(env["cov"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def inf_flags(m: pd.DataFrame, limit: float = INF_FLAG) -> pd.DataFrame:
    """Deployment mean of inf (share of unbounded pairs) over the ENV deployments and all deployments; flag > limit."""
    env = m[m["dataset"].isin(ENV)].groupby(OKEY, sort=False)["inf"].mean().rename("inf_env")
    alls = m.groupby(OKEY, sort=False)["inf"].mean().rename("inf_all")
    f = pd.concat([env, alls], axis=1).reset_index()
    f["unbounded"] = (f["inf_env"] > limit) | (f["inf_all"] > limit)
    return f


def bin_table(m: pd.DataFrame, delta: pd.DataFrame, n_bins: int = N_BINS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean deployment coverage per equal-frequency bin of the deployment index (ENV deployments, per base).

    The bins are cut once per base on all ENV deployments of delta (e12_deficit_index.decile_labels convention) and
    shared by every method; a method missing a deployment just has fewer deployments in that bin.

    Returns:
        (wide table OKEY + cov_1..cov_k + n_1..n_k, edges per base: base, bin, lo, hi, n, delta_mean).
    """
    env = delta[delta["dataset"].isin(ENV)].copy()
    labs, edges = [], []
    for base in BASES:
        e = env[env["base"] == base].copy()
        if e.empty:
            continue
        lab, ed_ = edi.decile_labels(e["delta"].to_numpy(), n_bins)
        e["bin"] = lab + 1
        labs.append(e)
        for k in range(n_bins):
            s = e[e["bin"] == k + 1]
            edges.append({"base": base, "bin": k + 1, "lo": ed_[k], "hi": ed_[k + 1], "n": len(s),
                          "delta_mean": float(s["delta"].mean())})
    lab = pd.concat(labs, ignore_index=True)[[*DKEY, "base", "bin"]]
    j = m[m["dataset"].isin(ENV)].merge(lab, on=[*DKEY, "base"], how="inner")
    agg = j.groupby([*OKEY, "bin"], sort=False)["cov"].agg(["mean", "size"]).reset_index()
    w = agg.pivot_table(index=OKEY, columns="bin", values=["mean", "size"], sort=False)
    w.columns = [f"{'cov' if a == 'mean' else 'n'}_{int(b)}" for a, b in w.columns]
    cols = [f"cov_{k}" for k in range(1, n_bins + 1)] + [f"n_{k}" for k in range(1, n_bins + 1)]
    w = w.reindex(columns=cols).reset_index()
    return w, pd.DataFrame(edges)


# ----------------------------------------------------------------------------- report


def _label(df: pd.DataFrame) -> pd.Series:
    return df["method"] + " / " + df["score"] + " / " + df["predictor"]


def _summary(cs: pd.DataFrame, ds: pd.DataFrame, fl: pd.DataFrame) -> pd.DataFrame:
    s = cs.merge(ds[[*OKEY, "rho_dep_env", "n_dep_env"]], on=OKEY).merge(fl, on=OKEY)
    s.insert(0, "opponent", _label(s))
    s["unbounded"] = np.where(s["unbounded"], "yes", "")
    keep = ["opponent", "group", "base", "rho_cell_env", "n_cell_env", "rho_cell_all", "n_cell_all", "slope_pp", "r2",
            "rho_dep_env", "n_dep_env", "cov_env", "inf_env", "inf_all", "unbounded"]
    return s[keep]


SUM_FMT = {"rho_cell_env": "+.3f", "rho_cell_all": "+.3f", "slope_pp": "+.2f", "r2": ".3f", "rho_dep_env": "+.3f",
           "cov_env": "pct", "inf_env": "pct", "inf_all": "pct"}


def _md(df: pd.DataFrame, fmt: dict[str, str]) -> str:
    out = df.copy()
    for c in out.columns:
        if c in ("n", "bin") or c.startswith("n_"):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else str(int(v)))
    return ed._md(out, fmt)


def checks(delta: pd.DataFrame, opp: pd.DataFrame, ours: pd.DataFrame, cells_ref: Path | None) -> list[str]:
    """Report lines: deployments per opponent, delta vs the cell table of e12_deficit_index, loo_global_sc vs scp_b."""
    lines = []
    n_exp = delta.groupby("base").size().to_dict()
    lines.append(f"- Deployments with an index: {n_exp} (per base).")
    cnt = opp.groupby(OKEY, sort=False).size().reset_index(name="n")
    for g, s in cnt.groupby("group", sort=False):
        full = s[s["n"] == s["base"].map(n_exp)]
        part = s[s["n"] != s["base"].map(n_exp)]
        lines.append(f"- {g}: {len(s)} opponent rows (method x score x predictor x base); all deployments "
                     f"{len(full)}; fewer: " + ("; ".join(f"{a} / {b} / {c} / {d} {n}" for _g, a, b, c, d, n in
                                                         part.itertuples(index=False)) or "none") + ".")
    absent = sorted(set(OPPONENTS) - set(opp["method"]))
    lines.append(f"- Opponents without any row in range: {', '.join(absent) or 'none'}.")
    if cells_ref is not None and cells_ref.is_file():
        ref = pd.read_csv(cells_ref)[["dataset", "scheme", "base", "delta_loo"]]
        mine = delta.groupby(["dataset", "scheme", "base"])["delta"].mean().reset_index()
        j = ref.merge(mine, on=["dataset", "scheme", "base"])
        lines.append(f"- Cell mean delta vs {cells_ref}: {len(j)} cells matched, max |diff| "
                     f"{float(np.abs(j['delta'] - j['delta_loo']).max()):.2e}.")
    a = ours[ours["method"] == "loo_global_sc"][[*DKEY, "base", "cov"]]
    b = opp[(opp["method"] == "scp_b") & (opp["score"] == "abs")][[*DKEY, "base", "cov"]]
    j = a.merge(b, on=[*DKEY, "base"], suffixes=("_o", "_b"))
    if len(j):
        lines.append(f"- loo_global_sc vs scp_b / abs deployment cov: {len(j)} pairs, max |diff| "
                     f"{float(np.abs(j['cov_o'] - j['cov_b']).max()):.2e}.")
    return lines


def write_report(out: Path, header: list[str], chk: list[str], summ: pd.DataFrame, ref: pd.DataFrame,
                 ds: pd.DataFrame, bins: pd.DataFrame, edges: pd.DataFrame, fl: pd.DataFrame) -> None:
    """Write the markdown report (tables only)."""
    s = ["# E12 deficit index vs every opponent: Spearman with the coverage gap", "", *header, "", "## 0. Checks", "",
         *chk, ""]
    s += ["## 1. All opponents, sorted by the Spearman across the 15 environment cells", "", _md(summ, SUM_FMT), "",
          ("rho_cell_env / rho_cell_all: Spearman(cell mean delta, cell gap) over the environment cells / all cells; "
           "gap = 90 - mean deployment cov (pp). slope_pp, r2: least squares gap_pp = a + slope_pp * delta over the "
           "environment cells. rho_dep_env: Spearman(deployment delta, deployment cov) pooled over the 5 environment "
           "networks (negative: higher delta, lower coverage). cov_env: mean deployment cov over the environment "
           "deployments. inf_env / inf_all: deployment mean of share_pairs_inf; unbounded = yes when either > 5% "
           "(unbounded pairs count as covered)."), ""]
    s += ["Reference rows (runs/e12_ours, e11_dev.per_deploy_metrics; inf = share of targets with q = inf):", "",
          _md(ref, SUM_FMT), ""]
    dfmt = {c: "+.3f" for c in ds.columns if c.startswith("rho")}
    rank = {m: k for k, m in enumerate(OPPONENTS)}
    dd = ds.assign(_b=ds["base"].map(BASES.index), _m=ds["method"].map(rank)).sort_values(
        ["_b", "_m", "score", "predictor"]).drop(columns=["_b", "_m"])
    dd.insert(0, "opponent", _label(dd))
    dd = dd.drop(columns=["method", "score", "predictor"])
    s += ["## 2. Deployment level: Spearman(deployment delta, deployment cov)", "", _md(dd, dfmt), ""]
    bfmt = {f"cov_{k}": "pct" for k in range(1, N_BINS + 1)}
    flag = fl.set_index(OKEY)["unbounded"]
    for base in BASES:
        e = edges[edges["base"] == base].drop(columns=["base"])
        b = bins[bins["base"] == base].copy()
        b["unbounded"] = [("yes" if flag.get(tuple(r), False) else "") for r in b[OKEY].itertuples(index=False)]
        b.insert(0, "method_row", _label(b))
        b = b.drop(columns=["method", "score", "predictor", "base"])
        s += [f"## 3. Bins of the deployment delta, base {base} (5 environment networks, equal frequency)", "",
              _md(e, {"lo": "+.3f", "hi": "+.3f", "delta_mean": "+.3f"}), "", _md(b, bfmt), ""]
    s += [("Bins: np.quantile edges over all environment deployments of the base, right-closed (a value on an inner "
           "edge goes to the lower bin); cov_k: mean deployment cov (%) of the method in bin k; n_k its deployments."),
          ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(s), encoding="utf-8")


# ----------------------------------------------------------------------------- main


def _sort_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["rho_cell_env", "opponent", "base"], ascending=[False, True, True],
                          na_position="last").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        0.
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--cache-dir", type=Path, default=Path("runs/_e12_deficit_20261111_224951"))
    ap.add_argument("--e12-dir", type=Path, default=Path("runs/e12_ours"))
    ap.add_argument("--cheap", type=Path, nargs="+", default=[Path("runs/e12_cheap")])
    ap.add_argument("--heavy", type=Path, nargs="+", default=[Path("runs/e12_heavy")])
    ap.add_argument("--cells-ref", type=Path, default=Path("evidence/E12_deficit_index_cells.csv"))
    ap.add_argument("--out", type=Path, default=Path("evidence/E12_deficit_opponents.md"))
    ap.add_argument("--cells-csv", type=Path, default=Path("evidence/E12_deficit_opponents_cells.csv"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t0 = time.perf_counter()
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    delta = deploy_delta(args.cache_dir, args.e12_dir)
    datasets = [n for n in DATASETS if (delta["dataset"] == n).any()]
    opp = pd.concat([read_opponents(args.cheap, "cheap", CHEAP), read_opponents(args.heavy, "heavy", HEAVY)],
                    ignore_index=True)
    ours = read_ours(args.e12_dir, datasets)
    chk = checks(delta, opp, ours, args.cells_ref)
    rows = {}
    for name, frame in (("opp", opp), ("ours", ours)):
        m = attach_delta(frame, delta)
        cells = cell_table(m)
        ds = deploy_stats(m)
        fl = inf_flags(m)
        bins, edges = bin_table(m, delta)
        rows[name] = (m, cells, ds, fl, bins, edges)
    _m, cells, ds, fl, bins_o, edges = rows["opp"]
    summ = _sort_summary(_summary(cell_stats(cells), ds, fl))
    _mo, cells_r, ds_r, fl_r, bins_r, _e = rows["ours"]
    ref = _sort_summary(_summary(cell_stats(cells_r), ds_r, fl_r))
    bins = pd.concat([bins_r, bins_o], ignore_index=True)
    sec = time.perf_counter() - t0
    cmd = " ".join(shlex.quote(a) for a in (sys.argv if argv is None else ["code/e12_deficit_opponents.py", *argv]))
    header = [
        f"- Generated: {started} (wall {sec:.0f} s).",
        f"- Command: `{cmd}`",
        (f"- Read: cache {args.cache_dir} (geometry_targets.csv, geometry_deploy.csv) + {args.e12_dir}/*/deploy.csv "
         f"slopes -> delta_loo per target (e12_deficit_index.add_indices); {', '.join(map(str, args.cheap))} and "
         f"{', '.join(map(str, args.heavy))} metrics.csv (cov, share_pairs_inf); {args.e12_dir}/*/targets.csv of "
         f"{', '.join(OURS)} (e11_dev.per_deploy_metrics)."),
        "- Deployments: cloud/make_jobs.E12_OURS_RANGES (" + ", ".join(
            f"{n} {a}-{b - 1}" for n, (a, b) in E12_OURS_RANGES.items()) + f"), schemes {', '.join(SCHEMES)}.",
        ("- delta = deployment mean over targets of delta_loo = b.(z_v - z-bar_LOO) with b of the base (krg or lr). "
         "Opponents with predictor gp (own centre) are paired with the delta of each base and listed under both. "
         "Only predictors krg, lr and gp are used."),
        f"- Opponents: cheap {', '.join(CHEAP)}; heavy {', '.join(HEAVY)}.",
        (f"- Environment networks: {', '.join(ENV)} (15 cells); all cells add metr_la and pems_bay (21). cov is the "
         "deployment pooled coverage of metrics.csv; cell cov = mean over the cell's deployments; cell delta = mean "
         "deployment delta over the same deployments."),
    ]
    write_report(args.out, header, chk, summ, ref, ds, bins, edges, pd.concat([fl, fl_r], ignore_index=True))
    cells_out = pd.concat([cells, cells_r], ignore_index=True)
    cells_out.insert(0, "opponent", _label(cells_out))
    args.cells_csv.parent.mkdir(parents=True, exist_ok=True)
    cells_out.to_csv(args.cells_csv, index=False)
    logger.info("wrote %s, %s in %.1f s", args.out, args.cells_csv, sec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
