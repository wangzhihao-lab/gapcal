"""RQ6 tables of the paper (location level and cost) from the stored E12 outputs (read only; no experiment is run).

Inputs: --ours, --cheap, --heavy as code/paper_tables.py (read by paper_tables.load_inputs, ablation subset only:
aqi36, aqi437, aurn_pm25, nrel_al 30-79, aqs_pm25 10-29, metr_la, pems_bay 20-69; three hold-outs); --status-dir is
the cloud_status directory of cloud/run_pool_mem.py (mem.tsv, read by e12_report.mem_rows).

Location table (definitions of the existing implementations, imported):
* Per deployment the location share is loc_all of e11_vs_opponents.e11_frame (our variants, e10_local.deploy_metrics
  through e11_dev.per_deploy_metrics) or opponent_frame (share_loc90 of metrics.csv): among the targets with at least
  one valid test pair, the share whose time coverage (covered valid pairs / valid pairs) is >= 0.9 - 1e-12. Targets
  without a valid pair are not in the denominator. An unbounded interval covers every pair (|e| <= inf), so a target
  with an unbounded interval counts as reaching 90%.
* Cell value = mean over the deployments of the cell (each deployment weight 1, finite values; er.t_interval), as
  e12_report.location_rows; it is not the share of the pooled targets. The build checks it against
  e12_report.cell_summaries / location_rows on the same deployments (build.log, last section).
* Width of a deployment: column width of the same frames (ours: valid-pair weighted mean of 2w over the bounded
  targets with a pair; opponents: width_finite, mean 2h over the finite pairs). Unbounded targets of pac_n are left
  out of the width. Ratio = per-deployment width / width of gam_nt_global (same dataset, hold-out, base;
  e11_vs_opponents.paired_ratio), geometric mean (e13_admin_report.geo_interval); deployments whose target set
  differs between --ours and the opponent runs (paper_tables.opponent_exclusions) are left out of the opponents'
  pairing.
* Unbounded targets: per deployment the share of the targets with a pair whose width is infinite (column inf of
  e11_dev.per_deploy_metrics), mean over deployments; the pooled count is in location.csv.

Cost table (one row per dataset; median over the subset deployments of the three hold-outs; one process, every thread
pool limited to one thread on the cloud machine; GapCal numbers cover both bases, KRG and LR, computed in one run):
* GapCal calibration = pool + scale + quantile of e12_ours deploy.csv: pool = sec_gamma + sec_prep_gamma_match +
  sec_prep_unit_residuals_e7 + sec_prep_unit_residuals_rest + sec_prep_halfwidths (pseudo-deployments Gamma, their
  residuals and scores; gamma_match also holds the matching of the E7 variants); scale = sec_features + sec_model +
  sec_gbm (location difficulty and time factor); quantile = sec_e12_variants (all nine E12 variants and their
  evaluation: an upper bound). Not counted: sec_prep_fit (base fit), sec_prep_targets (base predictions at the
  targets and Q0), sec_prep_dominance, sec_match, sec_level, sec_variants, sec_e12_loo_*, sec_e12_gbm_*.
* Split CP = sec_pools of the cheap deploy.csv (the three per-time pools a, b, c with all four predictors: an upper
  bound of pool b) + sec_method of scp_b, abs, KRG (metrics.csv); base fit and target predictions not counted.
* SW = sec_method of sw_snap_global (heavy metrics.csv: its own kriging centre and interval at every test time used);
  the shared global semivariogram fit (sec_setup_cov_global) is in cost.csv, not in the table.
* Peak memory = largest max_rss_mb of the job class (ours_<dataset>) in mem.tsv (e12_report.mem_rows), GiB; one job
  is a block of deployments with all 23 variants on both bases.

Outputs (in --out-dir): location.csv, tab_location.tex (KRG), tab_location_lr.tex (LR), tab_location_other.tex (the
other five networks, KRG), cost.csv, tab_cost.tex,
build.log. Each .tex is a bare booktabs tabular; its first line is a comment with the command and the time.

Run (from the project root):
    .venv/bin/python -I code/paper_tables_rq6.py build --ours runs/e12_ours \
    --cheap runs/e12_cheap --heavy runs/e12_heavy --status-dir cloud_status \
    --out-dir runs/_paper_rq6_dev_$(date +%Y%m%d_%H%M%S)

"""

from __future__ import annotations

import argparse
import logging
import math
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
for _p in (CODE_DIR, ROOT / "cloud"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import e10_local as e10
import e11_dev as e11
import e11_vs_opponents as vo
import e12_report as e12r
import paper_tables as pt
import uk_e7_report as er
from e13_admin_report import geo_interval

__all__ = [
    "COST_COLUMNS",
    "GAPCAL_STAGES",
    "LOC_COLUMNS",
    "LOC_ROWS",
    "build",
    "cost_summary",
    "e12_check",
    "location_frame",
    "location_summary",
    "main",
    "median_or_nan",
    "render_cost",
    "render_location",
]

logger = logging.getLogger(__name__)

NAN = float("nan")
REF = pt.REF  # gam_nt_global
PAC = vo.FROZEN_PAC  # pac_n
LOC_LEVEL = e10.LOC_LEVEL - e10.LOC_TOL
LOC_ROWS: tuple[pt.RowSpec, ...] = (
    pt.RowSpec("scp_b", "Split CP", 1, "e7", "scp_b", "abs", "base"),
    pt.RowSpec("sw", "SW", 1, "heavy", "sw_snap_global", "abs", "gp"),
    pt.RowSpec("gapcal", r"\GapCal{}", 2, "e11", REF, "abs", "base"),
    pt.RowSpec("gapcal_l", r"\GapCal{}-L", 2, "e11", PAC, "abs", "base"),
)
LOC_DATASETS = ("aqi437", "aqs_pm25")  # columns of the location table: the two large networks (the rest: location.csv)
GAPCAL_STAGES: dict[str, tuple[str, ...]] = {
    "pool": ("sec_gamma", "sec_prep_gamma_match", "sec_prep_unit_residuals_e7", "sec_prep_unit_residuals_rest",
             "sec_prep_halfwidths"),
    "scale": ("sec_features", "sec_model", "sec_gbm"),
    "quantile": ("sec_e12_variants",),
}
NOT_COUNTED = ("sec_prep_fit", "sec_prep_targets", "sec_prep_dominance", "sec_match", "sec_level", "sec_variants",
               "sec_e12_loo_res", "sec_e12_loo_feat", "sec_e12_gbm_raw", "sec_e12_gbm_loo")
SPLITCP_POOLS = "sec_pools"
SW_SETUP = "sec_setup_cov_global"
LOC_COLUMNS = ["dataset", "scheme", "base", "row", "source", "method", "score", "predictor", "n_deploy", "n_expected",
               "n_targets", "loc_mean", "loc_lo", "loc_hi", "loc_ge90", "cov_mean", "cov_lo", "cov_hi", "width_mean",
               "width_ratio_gm", "width_ratio_lo", "width_ratio_hi", "width_ratio_n", "width_ratio_excluded",
               "inf_targets_mean", "n_inf_targets", "n_inf_covered_lt90", "inf_pairs_mean", "e12_check"]
COST_COLUMNS = ["dataset", "scheme", "n_sensors", "gapcal_n_deploy", "gapcal_pool_sec", "gapcal_scale_sec",
                "gapcal_quantile_sec", "gapcal_total_sec", "gapcal_total_min", "gapcal_not_counted_sec",
                "gapcal_run_total_sec", "gapcal_peak_gib", "gapcal_mem_jobs", "splitcp_n_deploy", "splitcp_pools_sec",
                "splitcp_method_krg_sec", "splitcp_method_lr_sec", "splitcp_total_sec", "splitcp_total_min",
                "cheap_peak_gib", "sw_n_deploy", "sw_method_sec", "sw_total_min", "sw_setup_cov_global_sec",
                "sw_test_times_median", "heavy_peak_gib"]


# ----------------------------------------------------------------------------- location level


def _method(spec: pt.RowSpec, base: str) -> vo.Method:
    """The frame method of a table row on one base (SW: its own kriging centre, predictor gp)."""
    return vo.Method(spec.source, spec.method, spec.score, vo.SNAP_PREDICTOR if spec.pred == "gp" else base)


def location_frame(inp: pt.Inputs) -> pd.DataFrame:
    """Per-deployment rows (vo.COLUMNS) of gam_nt_global, pac_n, scp_b (cheap) and sw_snap_global (heavy)."""
    parts = []
    if len(inp.targets):
        parts.append(vo.e11_frame(inp.targets, [REF, PAC]))
    for g, src in ((inp.cheap, "e7"), (inp.heavy, "heavy")):
        if g.metrics.empty:
            continue
        f = vo.opponent_frame(g.metrics, src)
        want = [s.method for s in LOC_ROWS if s.source == src]
        parts.append(f[f["method"].isin(want)])
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=vo.COLUMNS)
    out = pd.concat(parts, ignore_index=True)
    out["deploy"] = out["deploy"].astype(np.int64)
    return out


def _ours_target_stats(t: pd.DataFrame) -> dict[tuple[str, str, str, str], tuple[int, int, int, float]]:
    """(dataset, scheme, base, variant) -> (targets with a pair, unbounded among them, unbounded with a time coverage
    below 90%, mean over deployments of the unbounded-target share (e11_dev.per_deploy_metrics column inf))."""
    t = t[t["variant"].isin([REF, PAC])]
    if t.empty:
        return {}
    pdm = e11.per_deploy_metrics(t)
    inf_mean = {(str(a), str(b), str(c), str(d)): e10._mean(g["inf"]) for (a, b, c, d), g in
                pdm.groupby(["dataset", "scheme", "base", "variant"], sort=False)}
    has = t[t["n_pairs"].to_numpy(dtype=np.float64) > 0]
    out: dict[tuple[str, str, str, str], tuple[int, int, int, float]] = {}
    for (a, b, c, d), g in has.groupby(["dataset", "scheme", "base", "variant"], sort=False):
        unb = ~np.isfinite(g["width"].to_numpy(dtype=np.float64))
        low = g["cov"].to_numpy(dtype=np.float64) < LOC_LEVEL
        k = (str(a), str(b), str(c), str(d))
        out[k] = (len(g), int(unb.sum()), int((unb & low).sum()), inf_mean.get(k, NAN))
    return out


def _opp_target_counts(groups: Sequence[er.GroupData]) -> dict[tuple[str, str, str, str, str], int]:
    """(dataset, scheme, predictor, method, score) -> sum of n_targets (targets with a valid pair) of metrics.csv."""
    out: dict[tuple[str, str, str, str, str], int] = {}
    for g in groups:
        m = g.metrics
        if m.empty or "n_targets" not in m.columns:
            continue
        s = m.groupby(["dataset", "scheme", "predictor", "method", "score"], sort=False)["n_targets"].sum()
        for k, v in s.items():
            out[tuple(map(str, k))] = int(v)  # type: ignore[index]
    return out


def location_summary(frame: pd.DataFrame, inp: pt.Inputs, excl: frozenset[tuple[str, str, int]]) -> pd.DataFrame:
    """One row per dataset x scheme x base x LOC_ROWS row (LOC_COLUMNS; e12_check left empty).

    Args:
        frame: location_frame rows.
        inp: The inputs (target counts and unbounded targets).
        excl: Deployments left out of the opponents' pairing.

    Returns:
        The summary; rows without a result are kept with n_deploy 0.
    """
    ours = _ours_target_stats(inp.targets)
    opp = _opp_target_counts([inp.cheap, inp.heavy])
    rows: list[dict[str, object]] = []
    for ds in pt.DATASETS:
        n_exp = pt.SUBSET[ds][1] - pt.SUBSET[ds][0]
        for scheme in pt.SCHEMES:
            ex = frozenset(d for a, b, d in excl if (a, b) == (ds, scheme))
            for base in pt.BASES:
                cell = vo._cell_frame(frame, ds, scheme, base) if len(frame) else frame
                ref = vo.rows_of(cell, vo.Method("e11", REF, "abs", base)) if len(cell) else cell
                for spec in LOC_ROWS:
                    m = _method(spec, base)
                    r = vo.rows_of(cell, m) if len(cell) else cell
                    loc = er.t_interval(r["loc_all"].to_numpy(dtype=np.float64)) if len(r) else er.t_interval([])
                    cov = er.t_interval(r["cov"].to_numpy(dtype=np.float64)) if len(r) else er.t_interval([])
                    use = ref if spec.source == "e11" or not ex else ref[~ref["deploy"].astype(int).isin(list(ex))]
                    n_ex = 0 if spec.source == "e11" else len(
                        set(ref["deploy"].astype(int)) & set(r["deploy"].astype(int)) & set(ex)) if len(r) else 0
                    gi = geo_interval(vo.paired_ratio(r, use, "width")) if len(r) and len(use) else er.t_interval([])
                    if spec.source == "e11":
                        n_t, n_inf, n_inf_low, inf_m = ours.get((ds, scheme, base, spec.method), (0, 0, 0, NAN))
                    else:
                        n_t, n_inf, n_inf_low, inf_m = opp.get((ds, scheme, m.predictor, m.method, m.score), 0), \
                            NAN, NAN, NAN
                    rows.append({
                        "dataset": ds, "scheme": scheme, "base": base, "row": spec.key, "source": spec.source,
                        "method": spec.method, "score": spec.score, "predictor": m.predictor,
                        "n_deploy": int(r["deploy"].nunique()) if len(r) else 0, "n_expected": n_exp,
                        "n_targets": n_t, "loc_mean": loc.mean, "loc_lo": loc.lo, "loc_hi": loc.hi,
                        "loc_ge90": bool(math.isfinite(loc.mean) and loc.mean >= LOC_LEVEL), "cov_mean": cov.mean,
                        "cov_lo": cov.lo, "cov_hi": cov.hi,
                        "width_mean": e10._mean(r["width"]) if len(r) else NAN,
                        "width_ratio_gm": 1.0 if spec.method == REF and len(r) else gi.mean,
                        "width_ratio_lo": NAN if spec.method == REF else gi.lo,
                        "width_ratio_hi": NAN if spec.method == REF else gi.hi,
                        "width_ratio_n": gi.n, "width_ratio_excluded": n_ex, "inf_targets_mean": inf_m,
                        "n_inf_targets": n_inf, "n_inf_covered_lt90": n_inf_low,
                        "inf_pairs_mean": e10._mean(r["inf_pairs"]) if len(r) else NAN, "e12_check": ""})
    return pd.DataFrame(rows, columns=LOC_COLUMNS)


def e12_check(inp: pt.Inputs, summary: pd.DataFrame, excl: frozenset[tuple[str, str, int]],
              n_test: dict[tuple[str, str, int], float]) -> tuple[pd.DataFrame, list[str], int]:
    """Compare the location shares of summary with e12_report on the same deployments.

    The frame is rebuilt the way e12_report.write_report builds it (vo.e11_frame of gam_nt_global and pac_n, the
    opponents kept by vo._keep_opponents); per cell e12_report.cell_summaries gives MethodSummary.loc (all four rows,
    compared exactly) and e12_report.location_rows the displayed "location share %" string (pac_n, scp_b, sw_snap_global,
    compared with the same formatting of summary).

    Args:
        inp: The inputs.
        summary: location_summary rows.
        excl: Deployments left out of the opponents' pairing.
        n_test: Test times per deployment of the cheap group.

    Returns:
        (summary with e12_check filled: "same", "differs", "not in e12_report" or "" for rows without a result;
        log lines; number of differences).
    """
    empty = pd.DataFrame(columns=vo.COLUMNS)
    parts = [vo.e11_frame(inp.targets, [PAC, REF]) if len(inp.targets) else empty,
             vo._keep_opponents(vo.opponent_frame(inp.cheap.metrics, "e7"), "e7") if not inp.cheap.metrics.empty
             else empty,
             vo._keep_opponents(vo.opponent_frame(inp.heavy.metrics, "heavy"), "heavy") if not inp.heavy.metrics.empty
             else empty]
    parts = [p for p in parts if len(p)]
    frame = pd.concat(parts, ignore_index=True) if parts else empty
    out = summary.copy()
    lines: list[str] = []
    n_bad = 0
    for c in (vo._cells(frame) if len(frame) else []):
        cf = vo._cell_frame(frame, *c)
        ex = vo._cell_excluded(excl, c)
        sums = {s.method: s for s in e12r.cell_summaries(cf, n_test, ex)}
        shown = {str(r[0]): str(r[3]) for r in e12r.location_rows(cf, list(sums.values()), ex, {}, c)}
        for spec in LOC_ROWS:
            m = _method(spec, c[2])
            sel = ((out["dataset"] == c[0]) & (out["scheme"] == c[1]) & (out["base"] == c[2])
                   & (out["row"] == spec.key))
            if not sel.any() or int(out.loc[sel, "n_deploy"].iloc[0]) == 0:
                continue
            mine = out.loc[sel].iloc[0]
            s = sums.get(m)
            if s is None:
                out.loc[sel, "e12_check"] = "not in e12_report"
                n_bad += 1
                lines.append(f"{c} {spec.key}: no MethodSummary in e12_report.cell_summaries")
                continue
            same_float = (s.loc == float(mine["loc_mean"])) or (math.isnan(s.loc) and math.isnan(mine["loc_mean"]))
            txt_mine = e10._mean_ci(er.Interval(float(mine["loc_mean"]), float(mine["loc_lo"]),
                                                float(mine["loc_hi"]), int(s.n)), 100.0, 1)
            txt_e12 = shown.get(m.label())
            same_txt = txt_e12 is None or txt_e12 == txt_mine
            ok = same_float and same_txt
            out.loc[sel, "e12_check"] = "same" if ok else "differs"
            n_bad += int(not ok)
            lines.append(f"{pt.DS_NAMES[c[0]]} {c[1]} {c[2]} | {spec.key} | mine {float(mine['loc_mean']):.12g} | "
                         f"e12 MethodSummary.loc {s.loc:.12g} | location_rows "
                         f"{txt_e12 if txt_e12 is not None else '(row not shown by location_rows)'} | mine {txt_mine}"
                         f" | {'same' if ok else 'DIFFERS'}")
    return out, lines, n_bad


def _loc_tex(row: pd.Series | None) -> str:
    """Location share in % (one decimal), bold when the unrounded mean is >= 90%; -- without a result."""
    if row is None or int(row["n_deploy"]) == 0 or not pt._fin(row["loc_mean"]):
        return "--"
    s = f"{100.0 * float(row['loc_mean']):.1f}"
    return rf"\textbf{{{s}}}" if bool(row["loc_ge90"]) else s


def _ratio_tex(row: pd.Series | None) -> str:
    """Width ratio to GapCal (two decimals); -- without a result."""
    if row is None or int(row["n_deploy"]) == 0 or not pt._fin(row["width_ratio_gm"]):
        return "--"
    return f"{float(row['width_ratio_gm']):.2f}"


def _pick(summary: pd.DataFrame, ds: str, scheme: str, base: str, key: str) -> pd.Series | None:
    sel = summary[(summary["dataset"] == ds) & (summary["scheme"] == scheme) & (summary["base"] == base)
                  & (summary["row"] == key)]
    return None if sel.empty else sel.iloc[0]


def render_location(summary: pd.DataFrame, base: str, table: str, datasets: Sequence[str] = LOC_DATASETS
                    ) -> pt.Rendered:
    """Location table: LOC_ROWS and a row of pac_n's unbounded-target share; columns dataset x (cluster, isolated)
    x (location share %, width ratio to GapCal).

    Args:
        summary: location_summary rows.
        base: Base of the table.
        table: File name (log).
        datasets: Column datasets in order.

    Returns:
        The table.
    """
    schemes = pt.GAP_SCHEMES
    k = len(schemes)
    n = 2 * k * len(datasets)
    out = pt.Rendered([rf"\begin{{tabular}}{{@{{}}l*{{{n}}}{{r}}@{{}}}}", r"\toprule"])
    out.lines.append(" & " + " & ".join(rf"\multicolumn{{{2 * k}}}{{c}}{{{pt.DS_NAMES[d]}}}" for d in datasets)
                     + r" \\")
    out.lines.append(" ".join(rf"\cmidrule(lr){{{2 + 2 * k * i}-{1 + 2 * k * (i + 1)}}}" for i in range(len(datasets))))
    out.lines.append(" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{pt.SCHEME_NAMES[s]}}}"
                                        for _d in datasets for s in schemes) + r" \\")
    out.lines.append(" ".join(rf"\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(k * len(datasets))))
    out.lines += [r"Method & " + " & ".join([r"Loc.\,\%", "Width"] * k * len(datasets)) + r" \\", r"\midrule"]
    prev = None
    for spec in LOC_ROWS:
        if prev is not None and spec.cls != prev:
            out.lines.append(r"\midrule")
        prev = spec.cls
        vals = []
        for d in datasets:
            for s in schemes:
                row = _pick(summary, d, s, base, spec.key)
                vals += [_loc_tex(row), _ratio_tex(row)]
                if row is None or int(row["n_deploy"]) == 0:
                    out.problems.append(f"{table}: {spec.key} (`{spec.method}`) has no result on {pt.DS_NAMES[d]} {s} · {base}, written as --")
                    out.log.append(f"{table} | {spec.key} | {pt.DS_NAMES[d]} {s} | base {base} | no result")
                    continue
                if int(row["n_deploy"]) < int(row["n_expected"]):
                    out.problems.append(f"{table}: {spec.key} on {pt.DS_NAMES[d]} {s} · {base} has only "
                                        f"{int(row['n_deploy'])}/{int(row['n_expected'])} deployments")
                out.log.append(
                    f"{table} | {spec.key} (`{spec.method}` · {spec.score} · {row['predictor']}, input {spec.source}) "
                    f"| {pt.DS_NAMES[d]} {s} | base {base} | deployments {int(row['n_deploy'])}/"
                    f"{int(row['n_expected'])} | targets {int(row['n_targets'])} | loc % {100 * row['loc_mean']:.3f} "
                    f"[{100 * row['loc_lo']:.3f}, {100 * row['loc_hi']:.3f}] | width ratio "
                    f"{row['width_ratio_gm']:.4f} [{row['width_ratio_lo']:.4f}, {row['width_ratio_hi']:.4f}] pairs "
                    f"{int(row['width_ratio_n'])} excluded {int(row['width_ratio_excluded'])} | e12 check "
                    f"{row['e12_check'] or '-'}")
        out.lines.append(f"{spec.label} & " + " & ".join(vals) + rf" \\ % {spec.method} {spec.score}")
    vals = []
    for d in datasets:
        for s in schemes:
            row = _pick(summary, d, s, base, "gapcal_l")
            ok = row is not None and int(row["n_deploy"]) > 0 and pt._fin(row["inf_targets_mean"])
            vals.append(rf"\multicolumn{{2}}{{c}}{{{100.0 * float(row['inf_targets_mean']):.1f}}}" if ok and row is
                        not None else r"\multicolumn{2}{c}{--}")
            if ok and row is not None:
                out.log.append(f"{table} | gapcal_l unbounded | {pt.DS_NAMES[d]} {s} | base {base} | mean share "
                               f"{100 * float(row['inf_targets_mean']):.3f}% | pooled {int(row['n_inf_targets'])}/"
                               f"{int(row['n_targets'])} targets | unbounded with time coverage < 90%: "
                               f"{int(row['n_inf_covered_lt90'])}")
    if all(v == r"\multicolumn{2}{c}{0.0}" for v in vals):
        # every cell is zero: the row is left out of the table and stated in the text and in the log
        out.log.append(f"{table} | gapcal_l unbounded | row left out: 0.0% in every cell")
        out.comments.append(f"% {PAC}: no unbounded target in any cell of this table")
    else:
        out.lines.append(r"\quad unbounded targets (\%) & " + " & ".join(vals) + rf" \\ % {PAC} inf_targets_mean")
    out.lines += [r"\bottomrule", r"\end{tabular}"]
    return out


# ----------------------------------------------------------------------------- cost


def median_or_nan(x: Sequence[float] | np.ndarray | pd.Series) -> float:
    """Median of the finite values (NaN if none)."""
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else NAN


def _stage_sum(df: pd.DataFrame, cols: Sequence[str], missing: set[str]) -> np.ndarray:
    """Per-row sum of the columns (a missing column is recorded and makes the sum NaN)."""
    out = np.zeros(len(df))
    for c in cols:
        if c not in df.columns:
            missing.add(c)
            return np.full(len(df), NAN)
        out = out + pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
    return out


def _mem_peaks(status_dir: Path | None) -> tuple[dict[str, tuple[float, int]], str]:
    """class -> (largest peak GiB, jobs) from e12_report.mem_rows; and a note on the source."""
    if status_dir is None:
        return {}, "no --status-dir"
    path = Path(status_dir) / "mem.tsv"
    res = e12r.mem_rows(path)
    if res is None:
        return {}, f"{path} missing or unreadable"
    peaks: dict[str, tuple[float, int]] = {}
    for r in res[0]:
        cls = str(r[0]).strip("`")
        try:
            peaks[cls] = (float(r[5]), int(r[1]))
        except (TypeError, ValueError):
            peaks[cls] = (NAN, int(r[1]))
    return peaks, f"{path} ({len(res[0])} classes, {len(res[1])} failed attempts)"


def _method_secs(metrics: pd.DataFrame, method: str, predictor: str, score: str = "abs") -> pd.DataFrame:
    """Key columns, sec_method (and n_test_times_used when present) of one method row per deployment."""
    cols = ["dataset", "scheme", "deploy", "sec_method"]
    if metrics.empty or "sec_method" not in metrics.columns:
        return pd.DataFrame(columns=cols)
    m = metrics[(metrics["method"] == method) & (metrics["predictor"] == predictor) & (metrics["score"] == score)]
    keep = cols + (["n_test_times_used"] if "n_test_times_used" in m.columns else [])
    return m[keep].drop_duplicates(pt.KEY).reset_index(drop=True)


def cost_summary(inp: pt.Inputs, peaks: dict[str, tuple[float, int]]) -> tuple[pd.DataFrame, list[str]]:
    """One row per dataset x (all, random, cluster, isolated) (COST_COLUMNS); medians over the subset deployments.

    Args:
        inp: The inputs.
        peaks: class -> (largest peak GiB, jobs) of mem.tsv.

    Returns:
        (rows, problems).
    """
    problems: list[str] = []
    missing: set[str] = set()
    od = inp.ours_deploy.copy()
    if len(od):
        for name, cols in GAPCAL_STAGES.items():
            od[f"_{name}"] = _stage_sum(od, cols, missing)
        od["_total"] = od["_pool"] + od["_scale"] + od["_quantile"]
        od["_not"] = _stage_sum(od, NOT_COUNTED, missing)
        od["_run"] = _stage_sum(od, ("sec_total", "sec_e12_total"), missing)
        od["_sensors"] = _stage_sum(od, ("n_observed", "n_unobserved"), missing)
    cd = inp.cheap.deploy.copy()
    scp_k = _method_secs(inp.cheap.metrics, "scp_b", "krg").rename(columns={"sec_method": "_m_krg"})
    scp_l = _method_secs(inp.cheap.metrics, "scp_b", "lr").rename(columns={"sec_method": "_m_lr"})
    if len(cd):
        if SPLITCP_POOLS not in cd.columns:
            missing.add(f"cheap {SPLITCP_POOLS}")
            cd[SPLITCP_POOLS] = NAN
        cd = cd.merge(scp_k[[*pt.KEY, "_m_krg"]], on=pt.KEY, how="left").merge(
            scp_l[[*pt.KEY, "_m_lr"]], on=pt.KEY, how="left")
        cd["_total"] = pd.to_numeric(cd[SPLITCP_POOLS], errors="coerce") + cd["_m_krg"]
    sw = _method_secs(inp.heavy.metrics, "sw_snap_global", vo.SNAP_PREDICTOR)
    hd = inp.heavy.deploy
    if len(sw) and len(hd) and SW_SETUP in hd.columns:
        sw = sw.merge(hd[[*pt.KEY, SW_SETUP]], on=pt.KEY, how="left")
    elif len(sw):
        missing.add(f"heavy {SW_SETUP}")
        sw[SW_SETUP] = NAN
    if missing:
        problems.append("cost: missing columns " + ", ".join(sorted(missing)) + " (the corresponding cells are written --)")
    rows: list[dict[str, object]] = []
    for ds in pt.DATASETS:
        g_cls, c_cls, h_cls = (peaks.get(f"{k}_{ds}", (NAN, 0)) for k in ("ours", "cheap", "heavy"))
        for scheme in ("all", *pt.SCHEMES):
            def sel(df: pd.DataFrame, d: str = ds, s: str = scheme) -> pd.DataFrame:
                if df.empty:
                    return df
                m = df["dataset"] == d
                return df[m if s == "all" else m & (df["scheme"] == s)]
            o, c, w = sel(od), sel(cd), sel(sw)
            sensors = sorted({int(x) for x in o["_sensors"] if np.isfinite(x)}) if len(o) else []
            if len(sensors) > 1 and scheme == "all":
                problems.append(f"cost: {pt.DS_NAMES[ds]}: numbers of sensors inconsistent across deployments: {sensors}")
            tot = median_or_nan(o["_total"]) if len(o) else NAN
            ctot = median_or_nan(c["_total"]) if len(c) else NAN
            wsec = median_or_nan(w["sec_method"]) if len(w) else NAN
            rows.append({
                "dataset": ds, "scheme": scheme, "n_sensors": sensors[0] if sensors else NAN,
                "gapcal_n_deploy": len(o), "gapcal_pool_sec": median_or_nan(o["_pool"]) if len(o) else NAN,
                "gapcal_scale_sec": median_or_nan(o["_scale"]) if len(o) else NAN,
                "gapcal_quantile_sec": median_or_nan(o["_quantile"]) if len(o) else NAN,
                "gapcal_total_sec": tot, "gapcal_total_min": tot / 60.0,
                "gapcal_not_counted_sec": median_or_nan(o["_not"]) if len(o) else NAN,
                "gapcal_run_total_sec": median_or_nan(o["_run"]) if len(o) else NAN,
                "gapcal_peak_gib": g_cls[0], "gapcal_mem_jobs": g_cls[1],
                "splitcp_n_deploy": int(c["_m_krg"].notna().sum()) if len(c) else 0,
                "splitcp_pools_sec": median_or_nan(pd.to_numeric(c[SPLITCP_POOLS], errors="coerce")) if len(c) else NAN,
                "splitcp_method_krg_sec": median_or_nan(c["_m_krg"]) if len(c) else NAN,
                "splitcp_method_lr_sec": median_or_nan(c["_m_lr"]) if len(c) else NAN,
                "splitcp_total_sec": ctot, "splitcp_total_min": ctot / 60.0, "cheap_peak_gib": c_cls[0],
                "sw_n_deploy": len(w), "sw_method_sec": wsec, "sw_total_min": wsec / 60.0,
                "sw_setup_cov_global_sec": median_or_nan(w[SW_SETUP]) if len(w) else NAN,
                "sw_test_times_median": median_or_nan(w["n_test_times_used"]) if len(w) and
                "n_test_times_used" in w.columns else NAN,
                "heavy_peak_gib": h_cls[0]})
    return pd.DataFrame(rows, columns=COST_COLUMNS), problems


def _num(x: object, digits: int) -> str:
    """Fixed decimals; a positive value that rounds to zero is written $<$0.0..1; -- if not finite."""
    if not pt._fin(x):
        return "--"
    v = float(x)  # type: ignore[arg-type]
    if 0.0 < v < 0.5 * 10.0 ** -digits:
        return rf"$<${10.0 ** -digits:.{digits}f}"
    return f"{v:.{digits}f}"


def render_cost(cost: pd.DataFrame, table: str = "tab_cost.tex") -> pt.Rendered:
    """Cost table: one row per dataset (scheme "all" rows of cost_summary)."""
    out = pt.Rendered([r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
                       r" & & \multicolumn{2}{c}{\GapCal{}} & Split CP & SW \\", r"\cmidrule(lr){3-4}",
                       (r"Network & Sensors & Calib.\ (min) & Peak mem.\ (GiB) & Calib.\ (min) & "
                        r"Calib.\ (min) \\"), r"\midrule"])
    for ds in pt.DATASETS:
        sel = cost[(cost["dataset"] == ds) & (cost["scheme"] == "all")]
        r = sel.iloc[0] if len(sel) else None
        if r is None:
            out.lines.append(f"{pt.DS_NAMES[ds]} & -- & -- & -- & -- & -- \\\\ % {ds}")
            out.problems.append(f"{table}: {pt.DS_NAMES[ds]} has no timing at all")
            continue
        vals = [str(int(r["n_sensors"])) if pt._fin(r["n_sensors"]) else "--", _num(r["gapcal_total_min"], 2),
                _num(r["gapcal_peak_gib"], 2), _num(r["splitcp_total_min"], 2), _num(r["sw_total_min"], 2)]
        out.lines.append(f"{pt.DS_NAMES[ds]} & " + " & ".join(vals) + rf" \\ % {ds}")
        for col, what in (("gapcal_total_min", "GapCal calibration time"), ("gapcal_peak_gib", "GapCal peak memory"),
                          ("splitcp_total_min", "Split CP time"), ("sw_total_min", "SW time")):
            if not pt._fin(r[col]):
                out.problems.append(f"{table}: {pt.DS_NAMES[ds]}, {what} could not be measured, written as --")
        out.log.append(
            f"{table} | {pt.DS_NAMES[ds]} | sensors {r['n_sensors']} | GapCal deployments {int(r['gapcal_n_deploy'])}"
            f" median sec pool {r['gapcal_pool_sec']:.2f} scale {r['gapcal_scale_sec']:.2f} quantile (upper bound) "
            f"{r['gapcal_quantile_sec']:.2f} total {r['gapcal_total_sec']:.2f} (not counted {r['gapcal_not_counted_sec']:.2f}"
            f", whole run {r['gapcal_run_total_sec']:.2f}) | peak {r['gapcal_peak_gib']} GiB over "
            f"{int(r['gapcal_mem_jobs'])} ours jobs | Split CP deployments {int(r['splitcp_n_deploy'])} pools "
            f"{r['splitcp_pools_sec']:.3f} + scp_b krg {r['splitcp_method_krg_sec']:.5f} = {r['splitcp_total_sec']:.3f}"
            f" sec | SW deployments {int(r['sw_n_deploy'])} sec_method {r['sw_method_sec']:.3f} (setup cov global "
            f"{r['sw_setup_cov_global_sec']:.3f}, test times {r['sw_test_times_median']})")
    out.lines += [r"\bottomrule", r"\end{tabular}"]
    return out


# ----------------------------------------------------------------------------- build


@dataclass
class Built:
    """Everything build writes (for tests)."""

    location: pd.DataFrame
    cost: pd.DataFrame
    tables: dict[str, pt.Rendered] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    check_lines: list[str] = field(default_factory=list)
    n_check_bad: int = 0


def _head(command: str, stamp: str, n_problems: int) -> list[str]:
    head = [f"% generated {stamp} by: {command}"]
    if n_problems:
        head.append(f"% INCOMPLETE INPUT: {n_problems} completeness problems, listed at the top of build.log")
    return head


def compute(inp: pt.Inputs, status_dir: Path | None) -> tuple[Built, str]:
    """Location summary (checked against e12_report), cost summary, the three tables and the problems.

    Returns:
        (Built, note on mem.tsv).
    """
    excl = pt.opponent_exclusions(inp)
    n_test: dict[tuple[str, str, int], float] = {}
    d = inp.cheap.deploy
    if not d.empty and "n_test_t" in d.columns:
        n_test = {(str(a), str(b), int(c)): float(n) for a, b, c, n in
                  zip(d["dataset"], d["scheme"], d["deploy"], d["n_test_t"], strict=True)}
    frame = location_frame(inp)
    loc = location_summary(frame, inp, excl)
    loc, check_lines, n_bad = e12_check(inp, loc, excl, n_test)
    peaks, mem_note = _mem_peaks(status_dir)
    cost, cost_problems = cost_summary(inp, peaks)
    tabs = {"tab_location.tex": render_location(loc, "krg", "tab_location.tex"),
            "tab_location_lr.tex": render_location(loc, "lr", "tab_location_lr.tex"),
            # supplementary material: the other five networks (gap hold-outs), kriging predictor
            "tab_location_other.tex": render_location(
                loc, "krg", "tab_location_other.tex",
                datasets=("aqi36", "aurn_pm25", "nrel_al", "metr_la", "pems_bay")),
            "tab_cost.tex": render_cost(cost)}
    problems = pt.completeness(inp, pd.DataFrame(), excl, frozenset())
    problems += cost_problems
    for t in tabs.values():
        problems += t.problems
    if n_bad:
        problems.append(f"cells where the location share does not match e12_report: {n_bad} (see the last section of build.log)")
    if not peaks:
        problems.append(f"peak memory: {mem_note}")
    unb = loc[(loc["row"] == "gapcal_l") & (loc["n_inf_covered_lt90"].fillna(0) > 0)]
    for r in unb.itertuples(index=False):
        problems.append(f"`pac_n` {pt.DS_NAMES[r.dataset]} {r.scheme} {r.base}: {int(r.n_inf_covered_lt90)} "
                        f"unbounded targets with time coverage below 90% (should not happen)")
    return Built(loc, cost, tabs, problems, check_lines, n_bad), mem_note


def build(inp: pt.Inputs, out_dir: Path, command: str, status_dir: Path | None) -> int:
    """Write location.csv, cost.csv, tab_location.tex, tab_location_lr.tex, tab_cost.tex and build.log.

    Args:
        inp: The inputs.
        out_dir: Output directory (created).
        command: Command line recorded in the files.
        status_dir: cloud_status directory with mem.tsv (None: peak memory not reported).

    Returns:
        0 complete; 1 written with problems; 2 no location result at all.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    b, mem_note = compute(inp, status_dir)
    b.location.to_csv(out_dir / "location.csv", index=False, float_format="%.6g")
    b.cost.to_csv(out_dir / "cost.csv", index=False, float_format="%.6g")
    for name, t in b.tables.items():
        (out_dir / name).write_text("\n".join([*_head(command, stamp, len(b.problems)), *t.lines]) + "\n")
    roots = {k: ", ".join(v) or "-" for k, v in inp.roots.items()}
    deps = {"ours": inp.ours_deploy, "cheap": inp.cheap.deploy, "heavy": inp.heavy.deploy}
    dirs_of = {"ours": inp.ours_dirs, "cheap": inp.cheap.dirs, "heavy": inp.heavy.dirs}
    lines = [f"# paper_tables_rq6.py build log ({stamp})", f"command: {command}", "",
             f"## Completeness problems: {len(b.problems)}" + ("" if b.problems else " (complete)"), "",
             *(f"{i + 1}. {s}" for i, s in enumerate(b.problems)), "", "## Definitions", "",
             ("- Location share of a deployment: loc_all (e11_vs_opponents frames) = among the targets with >= 1 valid "
              "test pair, the share with time coverage >= 90%; targets without a pair are not counted; an unbounded "
              "interval covers every pair, so an unbounded target counts as reaching 90%. Cell value: mean over the "
              "deployments (each weight 1), not pooled over targets. Bold: unrounded mean >= 90%."),
             ("- Width ratio: per deployment width / width of gam_nt_global on the same base (unbounded targets left "
              "out of both widths), geometric mean over the paired deployments; opponents' deployments whose target "
              "set differs from --ours are left out (column width_ratio_excluded)."),
             ("- Unbounded targets (pac_n): mean over deployments of the share of targets with a pair and infinite "
              "width (inf of e11_dev.per_deploy_metrics); pooled count in location.csv (n_inf_targets / n_targets)."),
             ("- GapCal calibration seconds: pool = " + " + ".join(GAPCAL_STAGES["pool"]) + "; scale = "
              + " + ".join(GAPCAL_STAGES["scale"]) + "; quantile = sec_e12_variants (nine E12 variants with their "
              "evaluation, an upper bound); both bases in one run. Not counted: " + ", ".join(NOT_COUNTED) + "."),
             ("- Split CP seconds: sec_pools (cheap deploy.csv; pools a, b, c, four predictors: upper bound of pool b) "
              "+ sec_method of scp_b abs KRG (cheap metrics.csv). Base fit (sec_fit) and target predictions "
              "(sec_targets) not counted."),
             ("- SW seconds: sec_method of sw_snap_global, predictor gp (heavy metrics.csv): its own kriging centre "
              "and interval at every test time used (n_test_times_used); the shared global semivariogram fit "
              f"({SW_SETUP}) is in cost.csv only."),
             f"- Peak memory: largest max_rss_mb of the class ours_<dataset> (cheap_, heavy_ in cost.csv), GiB; {mem_note}.",
             "- Timing medians are over the subset deployments of the three hold-outs (cost.csv also per hold-out).",
             "", "## Inputs", ""]
    for name in ("ours", "cheap", "heavy"):
        lines.append(f"- {name}: roots {roots.get(name, '-')}; {len(dirs_of[name])} block directories read; "
                     f"deployments in the subset {len(e12r._keys(deps[name]))}")
    if inp.dropped:
        lines.append("- rows outside the ablation subset (not used): "
                     + "; ".join(f"{k} {v}" for k, v in inp.dropped.items()))
    lines += ["", "## Blocks per input, dataset and hold-out (overlapping the subset)", ""]
    for name, dirs in (("ours", inp.ours_dirs), ("cheap", inp.cheap.dirs), ("heavy", inp.heavy.dirs)):
        lines += pt._block_lines(name, dirs)
    lines += ["", "## Numbers per table", ""]
    for name, t in b.tables.items():
        lines += [f"### {name}", "", *t.log, ""]
    lines += ["## Check against e12_report (same deployments)", "",
              ("MethodSummary.loc of e12_report.cell_summaries compared exactly with loc_mean; the 'location share %' "
               "string of e12_report.location_rows (pac_n and opponents only) compared with the same formatting of "
               f"location.csv. Differences: {b.n_check_bad}."), "", *b.check_lines, ""]
    (out_dir / "build.log").write_text("\n".join(lines) + "\n")
    logger.info("wrote %s (%d location rows, %d problems, %d check differences)", out_dir, len(b.location),
                len(b.problems), b.n_check_bad)
    if int(b.location["n_deploy"].sum()) == 0:
        return 2
    return 1 if b.problems else 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        The exit code of build (0 complete, 1 written with problems, 2 no result).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="location.csv, cost.csv, the RQ6 tables and build.log")
    p.add_argument("--ours", type=Path, nargs="+", required=True)
    p.add_argument("--cheap", type=Path, nargs="+", required=True)
    p.add_argument("--heavy", type=Path, nargs="+", required=True)
    p.add_argument("--status-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/paper_tables_rq6.py", *(argv if argv is not None else sys.argv[1:])])
    inp = pt.load_inputs(args.ours, args.cheap, args.heavy, None)
    return build(inp, args.out_dir, command, args.status_dir)


if __name__ == "__main__":
    sys.exit(main())
