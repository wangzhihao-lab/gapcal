"""Paper tables of the experiments section from the stored E12 outputs (read only; no experiment is run).

Inputs (one directory per block, or their parent; several paths allowed):
* --ours: code/e12_ours.py output (targets.csv, deploy.csv, failures.csv): GapCal (gam_nt_global), the 14 E11
  variants and the 9 ablation variants.
* --cheap, --heavy: code/e12_opponents.py cheap / heavy output (metrics.csv, sites.csv, deploy.csv).
* --e15 (optional): code/e15_loo_scale.py output; its rows loo_d1_sc, loo_n_sc, loo_nt_sc join the ablation table
  and cells.csv (its loo_global_sc / loo_t_sc rows are not used: those come from --ours).

Only the deployments of the ablation subset are used (cloud/make_jobs.py E12_OURS_RANGES: aqi36, aqi437,
aurn_pm25, nrel_al 30-79, aqs_pm25 10-29, metr_la, pems_bay 20-69; three hold-outs), for every method, so that the
opponents are paired with GapCal deployment by deployment.

Every statistic comes from the existing implementations, imported (same footing as code/e13_admin_report.py,
code/e15_report.py, code/e13_deep_report.py): per-deployment rows by e11_vs_opponents.e11_frame (our variants,
through e11_dev.per_deploy_metrics) and e11_vs_opponents.opponent_frame (gp rows repeated under both bases); per
method e11_vs_opponents.summarize_method (deployments, share below 85% = e11_dev.LOW_DEPLOY, width, interval score,
unbounded pairs); nominal by e12_report._nominal_or_none (e11_dev._nominal: mean >= 89% and t 95% CI upper >= 90%);
paired interval-score ratio method / gam_nt_global (same dataset, hold-out and base) by
e11_vs_opponents.paired_ratio, summarised by e13_admin_report.geo_interval (geometric mean, t 95% interval of the log
ratios exponentiated) and judged against 1 by e12_report.verdict. Deployments whose target set differs between
--ours and the opponent runs (e11_vs_opponents.target_set_check) are left out of the opponents' pairing; E15
deployments whose target set differs from gam_nt_global are left out of the E15 rows' pairing. A ratio above 1 means
the method is worse than GapCal.

Outputs (in --out-dir): cells.csv (every dataset x hold-out x base x method x score), tab_main.tex (KRG; five
environmental networks x cluster, isolated), tab_main_lr.tex (LR), tab_random.tex (KRG, random hold-out),
tab_best.tex (best nominal published approach per cell vs GapCal), tab_best_all.tex and tab_best_all_lr.tex (best
nominal competitor over every configuration that was run, KRG and LR; the tables used in the paper),
tab_ablation.tex, tab_traffic.tex (METR-LA,
PEMS-BAY x three hold-outs, KRG), build.log (completeness problems first, then where every number comes from).
Each .tex is a bare booktabs tabular (no table environment, no caption); its first comment line flags an incomplete
input, the next one gives the command and the time. The paper defines \\GapCal.

Run (from the project root; reads several hundred directories):
    .venv/bin/python -I code/paper_tables.py build --ours runs/e12_ours \
    --cheap runs/e12_cheap --heavy runs/e12_heavy --out-dir runs/_paper_tables_dev_$(date +%Y%m%d_%H%M%S)

"""

from __future__ import annotations

import argparse
import logging
import math
import re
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
import uk_e7_report as er
from e13_admin_report import geo_interval
from make_jobs import E12_OURS_RANGES

__all__ = [
    "ABL_ROWS",
    "COMPETITOR_LABELS",
    "EXTRA_PUBLISHED",
    "MAIN_ROWS",
    "SUBSET",
    "AblRow",
    "Inputs",
    "RowSpec",
    "best_competitor",
    "best_published",
    "build",
    "build_frame",
    "completeness",
    "cov_tex",
    "in_subset",
    "load_inputs",
    "lookup",
    "main",
    "render_ablation",
    "render_best",
    "render_best_all",
    "render_grid",
    "summarize_cells",
]

logger = logging.getLogger(__name__)

NAN = float("nan")
SUBSET: dict[str, tuple[int, int]] = dict(E12_OURS_RANGES)
SCHEMES = ("random", "cluster", "isolated")
BASES = e11.BASES  # ("krg", "lr")
REF = "gam_nt_global"
E15_NEW = ("loo_d1_sc", "loo_n_sc", "loo_nt_sc")
KEY = ["dataset", "scheme", "deploy"]
ENV = ("aqi36", "aqi437", "aqs_pm25", "aurn_pm25", "nrel_al")  # column order of the paper tables
AQ = ("aqi36", "aqi437", "aqs_pm25", "aurn_pm25")
TRAFFIC = ("metr_la", "pems_bay")
DATASETS = (*ENV, *TRAFFIC)
DS_NAMES = {"aqi36": "AQI-36", "aqi437": "AQI-437", "aqs_pm25": "AQS", "aurn_pm25": "AURN", "nrel_al": "NREL-AL",
            "metr_la": "METR-LA", "pems_bay": "PEMS-BAY"}
SCHEME_NAMES = {"random": "Random", "cluster": "Cluster", "isolated": "Isolated"}
BASE_NAMES = {"krg": "KRG", "lr": "LR"}
GAP_SCHEMES = ("cluster", "isolated")
INPUTS = ("ours", "e15", "cheap", "heavy")
BLOCK_RE = re.compile(r"^(?P<ds>.+)_(?P<scheme>random|cluster|isolated)_(?P<a>\d+)_(?P<b>\d+)$")
TAB_FILES = ("tab_main.tex", "tab_main_lr.tex", "tab_random.tex", "tab_best.tex", "tab_ablation.tex",
             "tab_traffic.tex")


@dataclass(frozen=True)
class RowSpec:
    """One method row of the paper tables.

    Attributes:
        key: Short key (log).
        label: LaTeX row label.
        cls: Group (1 split / cluster / local, 2 conditional, 3 model-variance and mask, 4 ours); a rule between groups.
        source: Frame source: "e7" (cheap group), "heavy" or "e11" (ours).
        method: Code name.
        score: "abs" or "norm".
        pred: "base" (predictor = the table's base), "gp" (own kriging centre) or "lr" (only the LR base exists).
        published: Candidate of the best-published table.
    """

    key: str
    label: str
    cls: int
    source: str
    method: str
    score: str
    pred: str
    published: bool = True


MAIN_ROWS: tuple[RowSpec, ...] = (
    RowSpec("scp_b", "Split CP", 1, "e7", "scp_b", "abs", "base"),
    RowSpec("scp_a_norm", "Split CP (scaled)", 1, "e7", "scp_a", "norm", "base"),
    RowSpec("geocp", "GeoCP", 1, "e7", "geocp_alg1", "abs", "base"),
    RowSpec("clustercp", "Cluster-aware CP", 1, "e7", "clustercp", "abs", "base"),
    RowSpec("jx", "LSCP-QR", 1, "heavy", "lscp_jx", "abs", "lr"),
    RowSpec("omnist", "OmniST-M", 2, "e7", "omnist", "abs", "base"),
    RowSpec("condconf", "Conditional CP", 2, "heavy", "condconf", "abs", "base"),
    RowSpec("sw", "SW", 3, "heavy", "sw_snap_global", "abs", "gp"),
    RowSpec("gscp", "GSCP", 3, "heavy", "gscp_snap_global", "abs", "gp"),
    RowSpec("cpmda", r"DM-Mask$^{\dagger}$", 3, "e7", "cpmda_radius", "abs", "base", published=False),
    RowSpec("loo_t_sc", "Split CP, adaptive scale", 4, "e11", "loo_t_sc", "abs", "base", published=False),
    RowSpec("gapcal", r"\GapCal{}", 4, "e11", REF, "abs", "base", published=False),
)
EXTRA_PUBLISHED: tuple[RowSpec, ...] = (RowSpec("slscp", "sLSCP", 3, "heavy", "slscp_snap_global", "abs", "gp"),)
LR_MARK = r"$^{\ast}$"
# Every competitor configuration that was run (method, score) -> label; the candidates of the best-competitor table.
COMPETITOR_LABELS: dict[tuple[str, str], str] = {
    ("scp_a", "abs"): "Split CP", ("scp_b", "abs"): "Split CP", ("scp_c", "abs"): "Split CP",
    ("scp_a", "norm"): "Split CP (scaled)",
    ("geocp_alg1", "abs"): "GeoCP", ("geocp_atom", "abs"): "GeoCP",
    ("clustercp", "abs"): "Cluster-aware CP", ("clustercp", "norm"): "Cluster-aware CP (scaled)",
    ("omnist", "abs"): "OmniST-M", ("omnist", "norm"): "OmniST-M (scaled)",
    ("condconf", "abs"): "Conditional CP", ("condconf", "norm"): "Conditional CP (scaled)",
    ("lscp_jx", "abs"): "LSCP-QR", ("lscp_jx_dist", "abs"): r"LSCP-QR-D$^{\dagger}$",
    ("sw_snap_global", "abs"): "SW", ("sw_snap_local", "abs"): "SW (local)",
    ("sw_pool_local", "abs"): "SW (pooled)", ("gscp_snap_global", "abs"): "GSCP",
    ("slscp_snap_global", "abs"): "sLSCP", ("naive_snap", "abs"): "Kriging interval",
    ("cpmda_radius", "abs"): r"DM-Mask$^{\dagger}$",
}
OWN_PREFIXES = ("ours_", "fx_")  # our own variants and hybrid controls in the competitor outputs: not candidates
OWN_SUFFIXES = ("_jxsub",)


@dataclass(frozen=True)
class AblRow:
    """One row of the ablation table (variant code name and its pool / scale / matching)."""

    variant: str
    pool: str
    scale: str
    matching: str
    name: str = ""


ABL_ROWS: tuple[AblRow, ...] = (
    AblRow("loo_global_sc", "LOO", "none", "no", "Split CP"),
    AblRow("loo_d1_sc", "LOO", "distance", "no"),
    AblRow("loo_n_sc", "LOO", "location", "no"),
    AblRow("loo_t_sc", "LOO", "time", "no", "Split CP, adapt."),
    AblRow("loo_nt_sc", "LOO", r"loc.\ + time", "no"),
    AblRow("gamma_global", "PD", "none", "no"),
    AblRow("g", "PD", "none", "yes"),
    AblRow("gam_t_global", "PD", "time", "no"),
    AblRow("gam_t_match", "PD", "time", "yes"),
    AblRow("n_match", "PD", "location", "yes"),
    AblRow(REF, "PD", r"loc.\ + time", "no", r"\GapCal{}"),
    AblRow("t_gbm", "PD", r"loc.\ + time", "yes", "Frozen"),
)
ABL_COV_CELLS = (("aqi437", "cluster"), ("aqs_pm25", "cluster"))


# ----------------------------------------------------------------------------- reading


def in_subset(dataset: pd.Series, deploy: pd.Series, ranges: dict[str, tuple[int, int]] | None = None) -> np.ndarray:
    """Rows inside the ablation subset (start <= deploy < end of the dataset's range; other datasets out).

    Args:
        dataset: Dataset names.
        deploy: Deployment numbers.
        ranges: Ranges per dataset (default SUBSET).

    Returns:
        Boolean mask.
    """
    rg = SUBSET if ranges is None else ranges
    names = dataset.astype(str).to_numpy()
    deps = deploy.astype(np.int64).to_numpy()
    out = np.zeros(len(names), dtype=bool)
    for name, (a, b) in rg.items():
        sel = names == name
        out[sel] = (deps[sel] >= a) & (deps[sel] < b)
    return out


def restrict(df: pd.DataFrame | None, what: str, dropped: dict[str, int]) -> pd.DataFrame:
    """Rows of df inside the subset; the number of other rows is recorded under what."""
    if df is None or df.empty or not set(KEY) <= set(df.columns):
        return pd.DataFrame(columns=KEY) if df is None else df
    keep = in_subset(df["dataset"], df["deploy"])
    if (~keep).any():
        dropped[what] = dropped.get(what, 0) + int((~keep).sum())
    out = df[keep].reset_index(drop=True)
    out["deploy"] = out["deploy"].astype(np.int64)
    return out


def expected_keys(datasets: Sequence[str] = DATASETS, schemes: Sequence[str] = SCHEMES
                  ) -> set[tuple[str, str, int]]:
    """(dataset, scheme, deploy) of the ablation subset."""
    return {(d, s, i) for d in datasets for s in schemes for i in range(*SUBSET[d])}


@dataclass
class Inputs:
    """The four inputs restricted to the ablation subset."""

    targets: pd.DataFrame
    ours_deploy: pd.DataFrame
    ours_fail: pd.DataFrame
    ours_dirs: tuple[Path, ...]
    cheap: er.GroupData
    heavy: er.GroupData
    e15_targets: pd.DataFrame | None = None
    e15_deploy: pd.DataFrame | None = None
    e15_fail: pd.DataFrame | None = None
    e15_dirs: tuple[Path, ...] = ()
    roots: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)


def _load_runs(paths: Sequence[Path], name: str, dropped: dict[str, int]
               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[Path, ...]]:
    try:
        t, dep, fails, dirs = e10.load_runs([Path(p) for p in paths])
    except FileNotFoundError as exc:
        logger.warning("%s", exc)
        return (pd.DataFrame(columns=list(e11.TARGET_COLUMNS)), pd.DataFrame(columns=KEY),
                pd.DataFrame(columns=[*KEY, "error"]), ())
    return (restrict(t, f"{name} targets.csv", dropped), restrict(dep, f"{name} deploy.csv", dropped),
            restrict(fails, f"{name} failures.csv", dropped), tuple(dirs))


def _group(kind: str, paths: Sequence[Path], dropped: dict[str, int]) -> er.GroupData:
    g = er.read_group(kind, [Path(p) for p in paths]) if paths else er.GroupData(kind=kind)
    return er.GroupData(kind=g.kind, dirs=g.dirs, skipped=g.skipped,
                        metrics=restrict(g.metrics, f"{kind} metrics.csv", dropped),
                        sites=restrict(g.sites, f"{kind} sites.csv", dropped),
                        deploy=restrict(g.deploy, f"{kind} deploy.csv", dropped),
                        failures=restrict(g.failures, f"{kind} failures.csv", dropped), configs=g.configs)


def load_inputs(ours: Sequence[Path], cheap: Sequence[Path], heavy: Sequence[Path],
                e15: Sequence[Path] | None) -> Inputs:
    """Read every input and keep the ablation subset.

    Args:
        ours: --ours directories or parents.
        cheap: --cheap directories or parents.
        heavy: --heavy directories or parents.
        e15: --e15 directories or parents (None: not given).

    Returns:
        The inputs; the E15 targets keep only E15_NEW.
    """
    dropped: dict[str, int] = {}
    t, dep, fails, dirs = _load_runs(ours, "ours", dropped)
    inp = Inputs(t, dep, fails, dirs, _group("cheap", cheap, dropped), _group("heavy", heavy, dropped),
                 roots={"ours": tuple(map(str, ours)), "cheap": tuple(map(str, cheap)),
                        "heavy": tuple(map(str, heavy)), "e15": tuple(map(str, e15 or ()))},
                 dropped=dropped)
    if e15:
        t5, d5, f5, dirs5 = _load_runs(e15, "e15", dropped)
        if len(t5):
            t5 = t5[t5["variant"].isin(list(E15_NEW))].reset_index(drop=True)
        inp.e15_targets, inp.e15_deploy, inp.e15_fail, inp.e15_dirs = t5, d5, f5, dirs5
    return inp


def build_frame(inp: Inputs) -> pd.DataFrame:
    """Per-deployment rows (vo.COLUMNS plus column input) of every method of the four inputs."""
    parts = []
    if len(inp.targets):
        parts.append(vo.e11_frame(inp.targets, sorted(set(inp.targets["variant"].astype(str)))).assign(input="ours"))
    if inp.e15_targets is not None and len(inp.e15_targets):
        parts.append(vo.e11_frame(inp.e15_targets, list(E15_NEW)).assign(input="e15"))
    if not inp.cheap.metrics.empty:
        parts.append(vo.opponent_frame(inp.cheap.metrics, "e7").assign(input="cheap"))
    if not inp.heavy.metrics.empty:
        parts.append(vo.opponent_frame(inp.heavy.metrics, "heavy").assign(input="heavy"))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=[*vo.COLUMNS, "input"])
    out = pd.concat(parts, ignore_index=True)
    out["deploy"] = out["deploy"].astype(np.int64)
    return out


# ----------------------------------------------------------------------------- pairing exclusions


def opponent_exclusions(inp: Inputs) -> frozenset[tuple[str, str, int]]:
    """Deployments whose target set differs between --ours and the opponent runs (vo.target_set_check)."""
    if inp.targets.empty:
        return frozenset()
    ts = vo.target_set_check(inp.targets, [inp.cheap.sites, inp.heavy.sites])
    return frozenset((str(a), str(b), int(c)) for a, b, c, s in
                     zip(ts["dataset"], ts["scheme"], ts["deploy"], ts["same"], strict=True) if not s)


def _sensor_sets(t: pd.DataFrame) -> dict[tuple[str, str, int, str, str], frozenset[int]]:
    if t is None or t.empty:
        return {}
    g = t.groupby(["dataset", "scheme", "deploy", "base", "variant"], sort=False)["sensor"]
    return {(str(k[0]), str(k[1]), int(k[2]), str(k[3]), str(k[4])): frozenset(int(x) for x in v) for k, v in g}


def e15_exclusions(inp: Inputs) -> frozenset[tuple[str, str, int]]:
    """E15 deployments whose target set (any base, any E15 row) differs from gam_nt_global of --ours."""
    if inp.e15_targets is None or inp.e15_targets.empty:
        return frozenset()
    s15, s12 = _sensor_sets(inp.e15_targets), _sensor_sets(inp.targets)
    bad = set()
    for (a, b, c, base, _v), s in s15.items():
        ref = s12.get((a, b, c, base, REF))
        if ref is None or ref != s:
            bad.add((a, b, c))
    return frozenset(bad)


# ----------------------------------------------------------------------------- summaries

CELL_COLUMNS = ["dataset", "scheme", "base", "input", "source", "kind", "method", "score", "predictor", "n_deploy",
                "n_expected", "n_cov_nonfinite", "cov_mean", "cov_lo", "cov_hi", "nominal", "below85", "width",
                "is_mean", "inf_pairs", "ratio_gm", "ratio_lo", "ratio_hi", "ratio_n", "ratio_excluded",
                "ratio_verdict", "n_times_median", "fewer_test_times"]


def _yn(v: bool | None) -> str:
    return "too_few" if v is None else ("yes" if v else "no")


def summarize_cells(frame: pd.DataFrame, n_test: dict[tuple[str, str, int], float] | None = None,
                    excl_opp: frozenset[tuple[str, str, int]] = frozenset(),
                    excl_e15: frozenset[tuple[str, str, int]] = frozenset()) -> pd.DataFrame:
    """One row per dataset x scheme x base x method (CELL_COLUMNS).

    Args:
        frame: build_frame rows.
        n_test: Test times per deployment of the cheap group (vo.summarize_method's fewer-test-times flag).
        excl_opp: Deployments left out of the pairing of every opponent row.
        excl_e15: Deployments left out of the pairing of the E15 rows.

    Returns:
        The summary; nominal is yes / no / too_few (fewer than 2 deployments); the ratio is method / gam_nt_global.
    """
    rows: list[dict[str, object]] = []
    n_test = n_test or {}
    if frame.empty:
        return pd.DataFrame(columns=CELL_COLUMNS)
    inputs = {(str(s), str(m)): str(i) for s, m, i in
              frame[["source", "method", "input"]].drop_duplicates().itertuples(index=False)}
    for ds in e10._order(frame["dataset"].astype(str).tolist(), DATASETS):
        f_ds = frame[frame["dataset"] == ds]
        for scheme in e10._order(f_ds["scheme"].astype(str).tolist(), SCHEMES):
            f_s = f_ds[f_ds["scheme"] == scheme]
            n_exp = (SUBSET[ds][1] - SUBSET[ds][0]) if ds in SUBSET else 0
            for base in e10._order(f_s["base"].astype(str).tolist(), BASES):
                cell = f_s[f_s["base"] == base]
                ref = vo.rows_of(cell, vo.Method("e11", REF, "abs", base))
                for m in e12r._methods(cell):
                    r = vo.rows_of(cell, m)
                    inp = inputs.get((m.source, m.method), "")
                    excl = excl_opp if m.source != "e11" else (excl_e15 if inp == "e15" else frozenset())
                    ex = frozenset(d for a, b, d in excl if a == ds and b == scheme)
                    s = vo.summarize_method(r, m, ref, n_test, ex)
                    nom, iv = e12r._nominal_or_none(r)
                    use = ref[~ref["deploy"].astype(int).isin(list(ex))] if ex else ref
                    n_ex = len(set(ref["deploy"].astype(int)) & set(r["deploy"].astype(int)) & set(ex))
                    gi = geo_interval(vo.paired_ratio(r, use, "is")) if len(use) else er.t_interval([])
                    covs = r["cov"].to_numpy(dtype=np.float64)
                    rows.append({"dataset": ds, "scheme": scheme, "base": base, "input": inp, "source": m.source,
                                 "kind": m.kind, "method": m.method, "score": m.score, "predictor": m.predictor,
                                 "n_deploy": s.n, "n_expected": n_exp,
                                 "n_cov_nonfinite": int(np.sum(~np.isfinite(covs))), "cov_mean": iv.mean,
                                 "cov_lo": iv.lo, "cov_hi": iv.hi, "nominal": _yn(nom), "below85": s.below85,
                                 "width": s.width, "is_mean": s.isc, "inf_pairs": s.inf, "ratio_gm": gi.mean,
                                 "ratio_lo": gi.lo, "ratio_hi": gi.hi, "ratio_n": gi.n, "ratio_excluded": n_ex,
                                 "ratio_verdict": e12r.verdict(gi, 1.0), "n_times_median": s.n_times,
                                 "fewer_test_times": s.other_times})
    return pd.DataFrame(rows, columns=CELL_COLUMNS)


def lookup(cells: pd.DataFrame, dataset: str, scheme: str, base: str, spec: RowSpec) -> tuple[pd.Series | None, str]:
    """The cells.csv row of a table row in one cell, and the base it was taken from.

    An LR-only row (pred "lr") is taken from the LR base whatever the table's base.
    """
    used = "lr" if spec.pred == "lr" else base
    pred = {"base": used, "gp": vo.SNAP_PREDICTOR, "lr": "lr"}[spec.pred]
    if cells.empty:
        return None, used
    sel = cells[(cells["dataset"] == dataset) & (cells["scheme"] == scheme) & (cells["base"] == used)
                & (cells["source"] == spec.source) & (cells["method"] == spec.method)
                & (cells["score"] == spec.score) & (cells["predictor"] == pred)]
    return (None if sel.empty else sel.iloc[0]), used


def variant_row(cells: pd.DataFrame, dataset: str, scheme: str, base: str, variant: str) -> pd.Series | None:
    """The cells.csv row of one of our variants (source e11, score abs, predictor = base)."""
    return lookup(cells, dataset, scheme, base, RowSpec(variant, variant, 4, "e11", variant, "abs", "base"))[0]


# ----------------------------------------------------------------------------- LaTeX formatting


def _fin(x: object) -> bool:
    try:
        return math.isfinite(float(x))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def cov_tex(row: pd.Series | None) -> str:
    """Mean coverage in % with one decimal, bold when nominal; -- without a result."""
    if row is None or not _fin(row["cov_mean"]):
        return "--"
    s = f"{100.0 * float(row['cov_mean']):.1f}"
    return rf"\textbf{{{s}}}" if row["nominal"] == "yes" else s


def ratio_tex(row: pd.Series | None, is_ref: bool = False, ci: bool = False) -> str:
    """Geometric-mean interval-score ratio with two decimals (1.00 for GapCal itself), optionally with its CI."""
    if row is None:
        return "--"
    if is_ref:
        return "1.00"
    if not _fin(row["ratio_gm"]):
        return "--"
    s = f"{float(row['ratio_gm']):.2f}"
    if ci:
        s += (f" [{float(row['ratio_lo']):.2f}, {float(row['ratio_hi']):.2f}]" if _fin(row["ratio_lo"])
              else " [--]")
    return s


def pct0(x: object) -> str:
    """Share in % without decimals (-- if not finite)."""
    return f"{100.0 * float(x):.0f}" if _fin(x) else "--"  # type: ignore[arg-type]


def _is_ref(spec: RowSpec) -> bool:
    return spec.source == "e11" and spec.method == REF


@dataclass
class Rendered:
    """A table: LaTeX lines (without the head comments), log lines, problems, closing comment lines."""

    lines: list[str]
    log: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)


def _entry(table: str, key: str, ds: str, scheme: str, used: str, row: pd.Series | None) -> str:
    if row is None:
        return f"{table} | {key} | {DS_NAMES.get(ds, ds)} {scheme} | base {used} | no result"
    cov = (f"{100 * float(row['cov_mean']):.2f} [{100 * float(row['cov_lo']):.2f}, {100 * float(row['cov_hi']):.2f}]"
           if _fin(row["cov_lo"]) else f"{100 * float(row['cov_mean']):.2f} [--]")
    return (f"{table} | {key} | {DS_NAMES.get(ds, ds)} {scheme} | base {used} | input {row['input']} "
            f"(blocks: [{row['input']} {ds} {scheme}]) | deployments {int(row['n_deploy'])}/{int(row['n_expected'])} "
            f"| cov {cov} nominal {row['nominal']} | <85% {pct0(row['below85'])} | IS ratio "
            f"{ratio_tex(row, ci=True)} pairs {int(row['ratio_n'])} excluded {int(row['ratio_excluded'])}")


def render_grid(cells: pd.DataFrame, base: str, datasets: Sequence[str], schemes: Sequence[str], table: str
                ) -> Rendered:
    """Main-table layout: rows MAIN_ROWS, columns dataset x scheme x (coverage, ratio).

    Args:
        cells: summarize_cells rows.
        base: Base of the table.
        datasets: Column datasets in order.
        schemes: Hold-outs per dataset in order.
        table: File name (log).

    Returns:
        The table; an LR-only row in a non-LR table carries LR_MARK and the LR numbers (ratio against LR GapCal).
    """
    k = len(schemes)
    out = Rendered([rf"\begin{{tabular}}{{@{{}}l*{{{2 * k * len(datasets)}}}{{r}}@{{}}}}", r"\toprule"])
    out.lines.append(" & " + " & ".join(rf"\multicolumn{{{2 * k}}}{{c}}{{{DS_NAMES.get(d, d)}}}" for d in datasets)
                     + r" \\")
    out.lines.append(" ".join(rf"\cmidrule(lr){{{2 + 2 * k * i}-{1 + 2 * k * (i + 1)}}}" for i in range(len(datasets))))
    if k > 1:
        out.lines.append(" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SCHEME_NAMES[s]}}}"
                                            for _d in datasets for s in schemes) + r" \\")
        out.lines.append(" ".join(rf"\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(k * len(datasets))))
    out.lines += ["Method & " + " & ".join(["Cov.", "Ratio"] * k * len(datasets)) + r" \\", r"\midrule"]
    prev = None
    for spec in MAIN_ROWS:
        if prev is not None and spec.cls != prev:
            out.lines.append(r"\midrule")
        prev = spec.cls
        label = spec.label + (LR_MARK if spec.pred == "lr" and base != "lr" else "")
        vals = []
        for d in datasets:
            for s in schemes:
                row, used = lookup(cells, d, s, base, spec)
                vals += [cov_tex(row), ratio_tex(row, _is_ref(spec))]
                out.log.append(_entry(table, spec.key, d, s, used, row))
                if row is None:
                    out.problems.append(f"{table}: {spec.key} (`{spec.method}` · {spec.score}) has no result on "
                                        f"{DS_NAMES.get(d, d)} {s} · {used}, written as --")
        out.lines.append(f"{label} & " + " & ".join(vals) + rf" \\ % {spec.method} {spec.score}")
    out.lines += [r"\bottomrule", r"\end{tabular}"]
    return out


def best_published(cells: pd.DataFrame, dataset: str, scheme: str, base: str
                   ) -> tuple[RowSpec, pd.Series] | None:
    """Nominal published approach with the smallest mean interval score in one cell (None if none is nominal).

    Candidates: the published rows of MAIN_ROWS (DM-Mask excluded) and EXTRA_PUBLISHED that have a result on this
    base (an LR-only method is not a candidate in a KRG cell); as e11_vs_opponents.cell_verdict, a candidate needs a
    finite mean interval score and at most INF_SHARE_MAX unbounded pairs.
    """
    best: tuple[RowSpec, pd.Series] | None = None
    for spec in (*(r for r in MAIN_ROWS if r.published), *EXTRA_PUBLISHED):
        row, used = lookup(cells, dataset, scheme, base, spec)
        if row is None or used != base or row["nominal"] != "yes" or not _fin(row["is_mean"]):
            continue
        if _fin(row["inf_pairs"]) and float(row["inf_pairs"]) > vo.INF_SHARE_MAX:
            continue
        if best is None or float(row["is_mean"]) < float(best[1]["is_mean"]):
            best = (spec, row)
    return best


def _verdict_class(row: pd.Series) -> str:
    v = str(row["ratio_verdict"])
    return {"significantly larger": "above", "significantly smaller": "below", "not significant": "contains"}.get(v, "too_few")


def render_best(cells: pd.DataFrame, table: str = "tab_best.tex") -> Rendered:
    """Best nominal published approach vs GapCal on the 20 cells (ENV x cluster, isolated x KRG, LR)."""
    out = Rendered([r"\begin{tabular}{@{}llllrrlrlr@{}}", r"\toprule",
                    (r" & & & \multicolumn{4}{c}{Best nominal published approach} & "
                     r"\multicolumn{3}{c}{\GapCal{}} \\"),
                    r"\cmidrule(lr){4-7} \cmidrule(lr){8-10}",
                    (r"Network & Hold-out & Base & Method & Cov. & $<$85\% & Ratio [95\% CI] & Cov. & Nominal & "
                     r"$<$85\% \\"), r"\midrule"])
    gap = RowSpec("gapcal", r"\GapCal{}", 4, "e11", REF, "abs", "base", published=False)
    tally = {"all": {"nominal": 0, "n": 0, "above": 0, "below": 0, "contains": 0, "too_few": 0, "none": 0},
             "aq": {"nominal": 0, "n": 0, "above": 0, "below": 0, "contains": 0, "too_few": 0, "none": 0}}
    for i, d in enumerate(ENV):
        if i:
            out.lines.append(r"\midrule")
        first = True
        for s in GAP_SCHEMES:
            for b in BASES:
                g, _u = lookup(cells, d, s, b, gap)
                bp = best_published(cells, d, s, b)
                net = DS_NAMES.get(d, d) if first else ""
                first = False
                if g is None:
                    out.problems.append(f"{table}: {DS_NAMES.get(d, d)} {s} · {b} has no GapCal result")
                gcols = [cov_tex(g), ("yes" if g is not None and g["nominal"] == "yes" else
                                      "--" if g is None else "no"), pct0(g["below85"]) if g is not None else "--"]
                if bp is None:
                    bcols = ["none", "--", "--", "--"]
                else:
                    spec, r = bp
                    bcols = [spec.label, cov_tex(r), pct0(r["below85"]), ratio_tex(r, ci=True)]
                out.lines.append(f"{net} & {SCHEME_NAMES[s]} & {BASE_NAMES[b]} & " + " & ".join([*bcols, *gcols])
                                 + rf" \\ % {d} {s} {b}" + (f" best={bp[0].method}" if bp else " best=none"))
                for scope in ("all", "aq") if d in AQ else ("all",):
                    t = tally[scope]
                    t["n"] += 1
                    t["nominal"] += int(g is not None and g["nominal"] == "yes")
                    t["none" if bp is None else _verdict_class(bp[1])] += 1
                out.log.append(_entry(table, "gapcal", d, s, b, g))
                out.log.append(_entry(table, f"best={bp[0].key}" if bp else "best=none", d, s, b,
                                      bp[1] if bp else None))
    out.lines += [r"\bottomrule", r"\end{tabular}"]
    for scope, name in (("all", "all 20 cells"), ("aq", "the 16 cells of the four air-quality networks")):
        t = tally[scope]
        out.comments.append(f"% {name}: GapCal nominal in {t['nominal']}/{t['n']}; ratio best/GapCal 95% CI above 1 "
                            f"(GapCal significantly better) {t['above']}, below 1 {t['below']}, contains 1 "
                            f"{t['contains']}, fewer than 2 pairs {t['too_few']}, no nominal published approach "
                            f"{t['none']}")
    return out


def best_competitor(cells: pd.DataFrame, dataset: str, scheme: str, base: str
                    ) -> tuple[str, pd.Series] | None:
    """Nominal competitor configuration with the smallest mean interval score in one cell (None if none is nominal).

    Candidates: every row of the competitor outputs (sources "e7" and "heavy") of this cell and base whose
    (method, score) is in COMPETITOR_LABELS, our adaptations included; rows of our own variants and hybrid controls
    (OWN_PREFIXES, OWN_SUFFIXES) are not candidates. As in best_published, a candidate needs the nominal verdict, a
    finite mean interval score and at most INF_SHARE_MAX unbounded pairs.

    Raises:
        KeyError: If the competitor outputs hold a configuration that is neither labelled nor one of our own.
    """
    sub = cells[(cells["dataset"] == dataset) & (cells["scheme"] == scheme) & (cells["base"] == base)
                & cells["source"].isin(["e7", "heavy"])]
    best: tuple[str, pd.Series] | None = None
    for _, row in sub.iterrows():
        method, score = str(row["method"]), str(row["score"])
        if method.startswith(OWN_PREFIXES) or method.endswith(OWN_SUFFIXES):
            continue
        if (method, score) not in COMPETITOR_LABELS:
            raise KeyError(f"competitor configuration without a label: {method} / {score}")
        if row["nominal"] != "yes" or not _fin(row["is_mean"]):
            continue
        if _fin(row["inf_pairs"]) and float(row["inf_pairs"]) > vo.INF_SHARE_MAX:
            continue
        if best is None or float(row["is_mean"]) < float(best[1]["is_mean"]):
            best = (COMPETITOR_LABELS[(method, score)], row)
    return best


def render_best_all(cells: pd.DataFrame, base: str, table: str) -> Rendered:
    """Best nominal competitor configuration vs GapCal on the 10 gap cells of one base (ENV x cluster, isolated)."""
    out = Rendered([r"\begin{tabular}{@{}lllrrlrr@{}}", r"\toprule",
                    r" & & \multicolumn{4}{c}{Best nominal competitor} & \multicolumn{2}{c}{\GapCal{}} \\",
                    r"\cmidrule(lr){3-6} \cmidrule(lr){7-8}",
                    r"Network & Hold-out & Method & Cov. & $<$85 & Ratio [95\% CI] & Cov. & $<$85 \\", r"\midrule"])
    gap = RowSpec("gapcal", r"\GapCal{}", 4, "e11", REF, "abs", "base", published=False)
    tally = {k: {"nominal": 0, "n": 0, "above": 0, "below": 0, "contains": 0, "too_few": 0, "none": 0}
             for k in ("all", "aq")}
    for i, d in enumerate(ENV):
        if i:
            out.lines.append(r"\addlinespace[2pt]")
        for j, sch in enumerate(GAP_SCHEMES):
            g, _u = lookup(cells, d, sch, base, gap)
            bc = best_competitor(cells, d, sch, base)
            if g is None:
                out.problems.append(f"{table}: {DS_NAMES.get(d, d)} {sch} · {base} has no GapCal result")
            gcols = [cov_tex(g), pct0(g["below85"]) if g is not None else "--"]
            bcols = (["none", "--", "--", "--"] if bc is None else
                     [bc[0], cov_tex(bc[1]), pct0(bc[1]["below85"]), ratio_tex(bc[1], ci=True)])
            out.lines.append(f"{DS_NAMES.get(d, d) if j == 0 else ''} & {SCHEME_NAMES[sch]} & "
                             + " & ".join([*bcols, *gcols]) + rf" \\ % {d} {sch} {base}"
                             + (f" best={bc[1]['method']}/{bc[1]['score']}" if bc else " best=none"))
            for scope in ("all", "aq") if d in AQ else ("all",):
                t = tally[scope]
                t["n"] += 1
                t["nominal"] += int(g is not None and g["nominal"] == "yes")
                t["none" if bc is None else _verdict_class(bc[1])] += 1
            out.log.append(_entry(table, "gapcal", d, sch, base, g))
            out.log.append(_entry(table, f"best={bc[1]['method']}/{bc[1]['score']}" if bc else "best=none", d, sch,
                                  base, bc[1] if bc else None))
    out.lines += [r"\bottomrule", r"\end{tabular}"]
    for scope, name in (("all", f"the 10 cells, base {base}"), ("aq", f"the 8 air-quality cells, base {base}")):
        t = tally[scope]
        out.comments.append(f"% {name}: GapCal nominal in {t['nominal']}/{t['n']}; a competitor is nominal in "
                            f"{t['n'] - t['none']}; ratio best/GapCal 95% CI above 1 (GapCal significantly better) "
                            f"{t['above']}, below 1 {t['below']}, contains 1 {t['contains']}, fewer than 2 pairs "
                            f"{t['too_few']}")
    return out


def render_ablation(cells: pd.DataFrame, have_e15: bool, table: str = "tab_ablation.tex") -> Rendered:
    """Ablation table: ABL_ROWS (E15 rows only with --e15) on the 15 environmental cells.

    Columns: nominal cells out of those with a result (KRG, LR); for the two large contiguous gaps (ABL_COV_CELLS,
    KRG) the coverage, and for the first of them also the share of deployments below 85% and the interval-score
    ratio to GapCal; the median ratio over the cells (KRG).
    """
    out = Rendered([r"\begin{tabular}{@{}llllrrrrrrr@{}}", r"\toprule",
                    (r" & & & & \multicolumn{2}{c}{Nominal} & \multicolumn{3}{c}{AQI-437, cluster} & AQS & "
                     r"Median \\"),
                    r"\cmidrule(lr){5-6} \cmidrule(lr){7-9}",
                    (r" & Pool & Scale & Match & KRG & LR & Cov. & $<$85 & Ratio & Cov. & ratio \\"),
                    r"\midrule"])
    env_cells = [(d, s) for d in ENV for s in SCHEMES]
    (d0, s0), (d1, s1) = ABL_COV_CELLS
    prev_pool = None
    for ar in ABL_ROWS:
        if ar.variant in E15_NEW and not have_e15:
            out.log.append(f"{table} | {ar.variant} | left out: --e15 not given")
            continue
        if prev_pool is not None and ar.pool != prev_pool:
            out.lines.append(r"\midrule")
        pool = ar.pool if ar.pool != prev_pool else ""
        prev_pool = ar.pool
        noms = []
        for b in BASES:
            rs = [variant_row(cells, d, s, b, ar.variant) for d, s in env_cells]
            have = [r for r in rs if r is not None]
            k = sum(1 for r in have if r["nominal"] == "yes")
            noms.append(f"{k}/{len(have)}" if have else "--")
            for (d, s), r in zip(env_cells, rs, strict=True):
                out.log.append(_entry(table, ar.variant, d, s, b, r))
            if len(have) < len(env_cells):
                miss = [f"{DS_NAMES[d]} {s}" for (d, s), r in zip(env_cells, rs, strict=True) if r is None]
                out.problems.append(f"{table}: `{ar.variant}` · {b} has no result in {len(miss)}/15 environment cells ("
                                    + ", ".join(miss) + ")")
        r0 = variant_row(cells, d0, s0, "krg", ar.variant)
        r1 = variant_row(cells, d1, s1, "krg", ar.variant)
        krg = [variant_row(cells, d, s, "krg", ar.variant) for d, s in env_cells]
        krg = [r for r in krg if r is not None]
        is_ref = ar.variant == REF
        if is_ref:
            med = "1.00" if krg else "--"
        else:
            rat = [float(r["ratio_gm"]) for r in krg if _fin(r["ratio_gm"])]
            med = f"{float(np.median(rat)):.2f}" if rat else "--"
        cols = [*noms, cov_tex(r0), pct0(r0["below85"]) if r0 is not None else "--", ratio_tex(r0, is_ref=is_ref),
                cov_tex(r1), med]
        out.lines.append(f"{ar.name} & {pool} & {ar.scale} & {ar.matching} & " + " & ".join(cols)
                         + rf" \\ % {ar.variant}")
    out.lines += [r"\bottomrule", r"\end{tabular}"]
    return out


# ----------------------------------------------------------------------------- completeness and provenance


def _missing_lines(group: str, have: set[tuple[str, str, int]], want: set[tuple[str, str, int]]) -> list[str]:
    per: dict[tuple[str, str], list[int]] = {}
    for d, s, i in want - have:
        per.setdefault((d, s), []).append(i)
    tot: dict[tuple[str, str], int] = {}
    for d, s, _i in want:
        tot[(d, s)] = tot.get((d, s), 0) + 1
    return [f"`{group}` · {DS_NAMES.get(d, d)} {s}: {len(v)}/{tot[(d, s)]} deployment(s) missing ({e12r._ranges(v)})"
            for (d, s), v in sorted(per.items(), key=lambda kv: (DATASETS.index(kv[0][0]) if kv[0][0] in DATASETS
                                                                 else 99, SCHEMES.index(kv[0][1])))]


def e15_expected() -> set[tuple[str, str, int]]:
    """(dataset, scheme, deploy) of the E15 job list (e15_report.expected_deploys), inside the subset."""
    from e15_report import expected_deploys
    return {(d, s, i) for (d, s), v in expected_deploys().items() for i in v
            if d in SUBSET and SUBSET[d][0] <= i < SUBSET[d][1]}


def completeness(inp: Inputs, cells: pd.DataFrame, excl_opp: frozenset[tuple[str, str, int]],
                 excl_e15: frozenset[tuple[str, str, int]]) -> list[str]:
    """Every completeness problem of the inputs, one line each (empty: complete).

    Missing deployments per input against the subset (E15: its job list), failures, deployments of --ours lacking
    some of the 23 variants, heavy deployments lacking a method group, every cells.csv row with fewer deployments
    than the subset has or with a non-finite deployment coverage, and the deployments left out of the pairing.
    """
    issues: list[str] = []
    want = expected_keys()
    groups = [("ours", e12r._keys(inp.ours_deploy), want), ("cheap", e12r._keys(inp.cheap.deploy), want),
              ("heavy", e12r._keys(inp.heavy.deploy), want)]
    if inp.e15_deploy is not None:
        groups.append(("e15", e12r._keys(inp.e15_deploy), e15_expected()))
    for name, have, w in groups:
        issues += _missing_lines(name, have, w)
    for name, f, dep in (("ours", inp.ours_fail, inp.ours_deploy), ("cheap", inp.cheap.failures, inp.cheap.deploy),
                         ("heavy", inp.heavy.failures, inp.heavy.deploy), ("e15", inp.e15_fail, inp.e15_deploy)):
        if f is None or f.empty:
            continue
        done = e12r._keys(dep) if dep is not None else set()
        for k in sorted(e12r._keys(f) - done):
            issues.append(f"`{name}` failures.csv: {DS_NAMES.get(k[0], k[0])} {k[1]} No. {k[2]} failed and has no result")
    for k, miss in sorted(e12r._incomplete_abl(inp.targets).items()):
        issues.append(f"`ours` {DS_NAMES.get(k[0], k[0])} {k[1]} No. {k[2]} missing variants: {', '.join(sorted(miss))}")
    for k, miss in sorted(e12r._incomplete_heavy(inp.heavy.deploy).items()):
        issues.append(f"`heavy` {DS_NAMES.get(k[0], k[0])} {k[1]} No. {k[2]} missing method groups: {', '.join(sorted(miss))}")
    if len(cells):
        short = cells[(cells["n_deploy"] < cells["n_expected"]) | (cells["n_cov_nonfinite"] > 0)]
        if len(short):
            per: dict[tuple[str, str, str], list[str]] = {}
            for r in short.itertuples(index=False):
                lab = f"`{r.method}` · {r.score} · {r.predictor} ({r.input})"
                txt = f"{BASE_NAMES.get(r.base, r.base)} {r.n_deploy}/{r.n_expected}"
                if r.n_cov_nonfinite:
                    txt += f" (coverage non-finite {r.n_cov_nonfinite} times)"
                per.setdefault((r.dataset, r.scheme, lab), []).append(txt)
            for (d, s, lab), v in per.items():
                issues.append(f"fewer deployments than the ablation subset: {DS_NAMES.get(d, d)} {s} {lab}: {', '.join(v)}")
    for name, ex in (("competitors (target set differs from --ours)", excl_opp), ("E15 (target set differs from gam_nt_global)", excl_e15)):
        if ex:
            per2: dict[tuple[str, str], list[int]] = {}
            for d, s, i in ex:
                per2.setdefault((d, s), []).append(i)
            issues += [f"deployments excluded from the pairing, {name}: {DS_NAMES.get(d, d)} {s} {e12r._ranges(v)}"
                       for (d, s), v in sorted(per2.items())]
    return issues


def _block_lines(name: str, dirs: Sequence[Path]) -> list[str]:
    """Blocks of one input per dataset x scheme that overlap the subset (from the block directory names)."""
    per: dict[tuple[str, str], list[str]] = {}
    other: list[str] = []
    for p in dirs:
        m = BLOCK_RE.match(Path(p).name)
        if not m:
            other.append(str(p))
            continue
        d, s, a, b = m["ds"], m["scheme"], int(m["a"]), int(m["b"])
        if d in SUBSET and a < SUBSET[d][1] and b > SUBSET[d][0]:
            per.setdefault((d, s), []).append(Path(p).name)
    lines = [f"[{name} {d} {s}] {len(v)} blocks: {', '.join(sorted(v, key=lambda x: int(x.split('_')[-2])))}"
             for (d, s), v in sorted(per.items())]
    if other:
        lines.append(f"[{name}] directories whose name is not <dataset>_<scheme>_<start>_<end>: {', '.join(other)}")
    return lines


def _tex_head(n_problems: int, command: str, stamp: str) -> list[str]:
    head = [f"% INCOMPLETE INPUT: {n_problems} completeness problems, listed at the top of build.log"] \
        if n_problems else []
    return [*head, f"% generated {stamp} by: {command}"]


# ----------------------------------------------------------------------------- build


def build(inp: Inputs, out_dir: Path, command: str) -> int:
    """Write cells.csv, the eight .tex files and build.log.

    Args:
        inp: The inputs.
        out_dir: Output directory (created).
        command: Command line recorded in the files.

    Returns:
        0 complete; 1 written with completeness problems; 2 no result at all.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    frame = build_frame(inp)
    excl_opp, excl_e15 = opponent_exclusions(inp), e15_exclusions(inp)
    n_test: dict[tuple[str, str, int], float] = {}
    d = inp.cheap.deploy
    if not d.empty and "n_test_t" in d.columns:
        n_test = {(str(a), str(b), int(c)): float(n) for a, b, c, n in
                  zip(d["dataset"], d["scheme"], d["deploy"], d["n_test_t"], strict=True)}
    cells = summarize_cells(frame, n_test, excl_opp, excl_e15)
    cells.to_csv(out_dir / "cells.csv", index=False, float_format="%.6g")
    have_e15 = inp.e15_targets is not None and len(inp.e15_targets) > 0
    tabs = {"tab_main.tex": render_grid(cells, "krg", ENV, GAP_SCHEMES, "tab_main.tex"),
            "tab_main_lr.tex": render_grid(cells, "lr", ENV, GAP_SCHEMES, "tab_main_lr.tex"),
            "tab_random.tex": render_grid(cells, "krg", ENV, ("random",), "tab_random.tex"),
            "tab_best.tex": render_best(cells),
            "tab_best_all.tex": render_best_all(cells, "krg", "tab_best_all.tex"),
            "tab_best_all_lr.tex": render_best_all(cells, "lr", "tab_best_all_lr.tex"),
            "tab_ablation.tex": render_ablation(cells, have_e15),
            "tab_traffic.tex": render_grid(cells, "krg", TRAFFIC, SCHEMES, "tab_traffic.tex")}
    problems = completeness(inp, cells, excl_opp, excl_e15)
    for t in tabs.values():
        problems += t.problems
    for name, t in tabs.items():
        (out_dir / name).write_text("\n".join([*_tex_head(len(problems), command, stamp), *t.lines, *t.comments])
                                    + "\n")
    notes = [f"- E15: {'given, ' + str(len(inp.e15_dirs)) + ' blocks' if inp.e15_deploy is not None else '--e15 not given'}"
             + ("; the ablation table has the three E15 rows" if have_e15 else "; the ablation table omits the three rows loo_d1_sc, loo_n_sc, loo_nt_sc")]
    if inp.dropped:
        notes.append("- Rows outside the ablation subset that are not in the tables: " + "; ".join(f"{k} {v} row(s)" for k, v in inp.dropped.items()))
    skipped = [*inp.cheap.skipped, *inp.heavy.skipped]
    if skipped:
        notes.append("- Skipped directories: " + ", ".join(skipped))
    if len(cells):
        few = cells[cells["fewer_test_times"].astype(bool)]
        for (src, m, sc, pr), g in few.groupby(["source", "method", "score", "predictor"], sort=False):
            notes.append(f"- Methods with fewer than all test times (not missing): `{m}` · {sc} · {pr} "
                         f"({src}), median test times {float(g['n_times_median'].median()):.0f}, {len(g)} cells")
    lines = [f"# paper_tables.py build log ({stamp})", f"command: {command}", "",
             f"## Completeness problems: {len(problems)}" + ("" if problems else " (complete)"), "",
             *(f"{i + 1}. {s}" for i, s in enumerate(problems)), "", "## Notes", "", *notes, "",
             "## Inputs", ""]
    deps = {"ours": inp.ours_deploy, "cheap": inp.cheap.deploy, "heavy": inp.heavy.deploy, "e15": inp.e15_deploy}
    dirs_of = {"ours": inp.ours_dirs, "cheap": inp.cheap.dirs, "heavy": inp.heavy.dirs, "e15": inp.e15_dirs}
    for name in INPUTS:
        dep = deps[name]
        n_dep = len(e12r._keys(dep)) if dep is not None else 0
        lines.append(f"- {name}: roots {', '.join(inp.roots.get(name, ())) or '-'}; {len(dirs_of[name])} block "
                     f"directories read; deployments in the subset {n_dep}")
    lines += ["", "## Blocks per input, dataset and hold-out (overlapping the subset)", ""]
    for name, dirs in (("ours", inp.ours_dirs), ("cheap", inp.cheap.dirs), ("heavy", inp.heavy.dirs),
                       ("e15", inp.e15_dirs)):
        lines += _block_lines(name, dirs)
    lines += ["", "## Numbers per table (table | row | cell | base | input | deployments | coverage % | ratio)", ""]
    for name, t in tabs.items():
        lines += [f"### {name}", "", *t.log, *t.comments, ""]
    (out_dir / "build.log").write_text("\n".join(lines) + "\n")
    logger.info("wrote %s (%d cells.csv rows, %d problems)", out_dir, len(cells), len(problems))
    if cells.empty:
        return 2
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Returns:
        The exit code of build (0 complete, 1 written with problems, 2 no result).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="cells.csv, the paper tables and build.log")
    p.add_argument("--ours", type=Path, nargs="+", required=True)
    p.add_argument("--cheap", type=Path, nargs="+", required=True)
    p.add_argument("--heavy", type=Path, nargs="+", required=True)
    p.add_argument("--e15", type=Path, nargs="+", default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    command = shlex.join(["code/paper_tables.py", *(argv if argv is not None else sys.argv[1:])])
    inp = load_inputs(args.ours, args.cheap, args.heavy, args.e15)
    return build(inp, args.out_dir, command)


if __name__ == "__main__":
    sys.exit(main())
